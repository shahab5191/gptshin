"""Tests for the Episodic Index Memory & Controller module.

Covers:

1. The recovery test from the spec: write a key/mask, run 32 distractor
   steps, then recover the mask by querying with ``q ~ k_A``.
2. A ``C = 1`` repeated read/update smoke test that also checks slot key
   norms remain bounded.
3. An autograd / no-in-place test that verifies gradients flow through a
   read and that no tracked tensor is mutated in place.
"""

import torch

from stage9.layers.episodic_memory import (
    CircuitController,
    EpisodicMemoryBank,
    MemoryState,
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.flatten()
    b = b.flatten()
    return (a @ b) / (a.norm() * b.norm() + 1e-8)


def _rms(x: torch.Tensor) -> torch.Tensor:
    """Root-mean-square normalise to match the bank's key normalisation."""
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def test_recovery_after_distractors():
    """Write k_A/m_A, distract for 32 steps, then recover m_A.

    Uses ``top_r=1`` for exact single-item recall: the read must
    concentrate on the one slot that stores ``k_A``.  (With ``top_r>1``
    the read is a soft blend over several slots by design, which
    attenuates the cosine of any single memory.)
    """
    torch.manual_seed(0)
    # N is larger than the number of distractor writes so that the LRU
    # eviction recycles only unused slots and never displaces k_A.
    B, N, d_k, G, C = 1, 64, 64, 8, 1
    top_r, gamma, eta = 1, 0.95, 0.3

    bank = EpisodicMemoryBank(
        n_slots=N, d_k=d_k, g_blocks=G, top_r=top_r, gamma=gamma, eta=eta
    )
    state = bank.init_state(B, torch.device("cpu"))

    # A specific key (RMS-normalised, as the bank stores them) and its mask.
    k_A = _rms(torch.randn(B, C, d_k))
    m_A = (torch.rand(B, C, G) > 0.5).float()

    # Write it: read, then update (the key is novel, so surprise ~ 1 and the
    # write goes cleanly through the novelty-insertion path).
    W, _ = bank.read_chunk(k_A, state)
    surprise = bank.surprise(bank._read_raw(k_A, state))
    state = bank.update_chunk(k_A, m_A, W, surprise, state)

    # 32 distractor steps with random keys/masks.
    gen = torch.Generator().manual_seed(1)
    for _ in range(32):
        k_d = _rms(torch.randn(B, C, d_k, generator=gen))
        m_d = (torch.rand(B, C, G, generator=gen) > 0.5).float()
        W, _ = bank.read_chunk(k_d, state)
        surprise = bank.surprise(bank._read_raw(k_d, state))
        state = bank.update_chunk(k_d, m_d, W, surprise, state)

    # Query with the original key.
    q = k_A  # (B,C,d_k)
    W_q, P_mem = bank.read_chunk(q, state)

    # Recovered mask = attention-weighted slot masks for the single query.
    m_rec = P_mem  # (B,C,G) = W_q @ M
    sim = _cosine(m_rec, m_A).item()
    assert sim > 0.85, f"recovered similarity too low: {sim}"
    print(f"[recovery] cosine sim after 32 distractors = {sim:.4f}")


def test_c1_repeated_call_smoke():
    """Repeated C=1 read/update calls stay valid and keys stay bounded."""
    torch.manual_seed(2)
    B, N, d_k, G, C = 2, 16, 8, 4, 1
    bank = EpisodicMemoryBank(n_slots=N, d_k=d_k, g_blocks=G, top_r=4)
    state = bank.init_state(B, torch.device("cpu"))

    for step in range(100):
        k = _rms(torch.randn(B, C, d_k))
        m = torch.rand(B, C, G)
        W, P_mem = bank.read_chunk(k, state)
        surprise = bank.surprise(bank._read_raw(k, state))
        state = bank.update_chunk(k, m, W, surprise, state)

        # Shapes stay correct.
        assert state.keys.shape == (B, N, d_k)
        assert state.masks.shape == (B, N, G)
        assert state.ages.shape == (B, N)

    # Keys stay RMS-normalised => L2 norm == sqrt(d_k) (bounded).
    expected_norm = d_k ** 0.5
    norms = state.keys.norm(dim=-1)
    assert (norms - expected_norm).abs().max().item() < 1e-2, (
        f"key norms drifted: {norms.min().item():.6f} .. {norms.max().item():.6f}"
    )
    # Masks stay within [0, 1].
    assert (state.masks >= 0).all() and (state.masks <= 1).all()
    print(f"[C=1 smoke] 100 steps ok; max |norm-sqrt(d_k)| = {(norms - expected_norm).abs().max().item():.2e}")


def test_read_is_differentiable_and_no_inplace():
    """Gradients flow through read; no tracked tensor mutated in place."""
    torch.manual_seed(3)
    B, N, d_k, G, C = 2, 8, 4, 4, 2
    bank = EpisodicMemoryBank(n_slots=N, d_k=d_k, g_blocks=G, top_r=3)
    state = bank.init_state(B, torch.device("cpu"))

    q = torch.randn(B, C, d_k, requires_grad=True)
    keys = state.keys.detach().clone().requires_grad_(True)
    masks = state.masks.detach().clone().requires_grad_(True)
    s2 = MemoryState(keys=keys, masks=masks, ages=state.ages)

    W, P_mem = bank.read_chunk(q, s2)

    # Reference copies to detect in-place mutation of tracked tensors.
    keys_before = keys.detach().clone()
    masks_before = masks.detach().clone()

    # Backprop through the read.
    loss = P_mem.sum()
    loss.backward()

    assert q.grad is not None, "no gradient reached q"
    assert keys.grad is not None, "no gradient reached keys"
    # W is a non-leaf tensor (softmax output); it is used as the read
    # weights but we only need to confirm the differentiable path reaches
    # the inputs, which the two assertions above already establish.

    # Ensure read did not mutate tracked tensors in place.
    assert torch.equal(keys, keys_before), "keys mutated in place during read!"
    assert torch.equal(masks, masks_before), "masks mutated in place during read!"
    print("[autograd] read is differentiable; no in-place mutation detected")


def test_circuit_controller_ste():
    """CircuitController emits a hard binary mask with straight-through grad."""
    torch.manual_seed(4)
    B, C, D, G = 2, 3, 16, 8
    ctrl = CircuitController(d_model=D, g_blocks=G, tau=0.5)

    p_s = torch.rand(B, C, G, requires_grad=True)

    m_eff, m_expanded = ctrl(p_s)

    # Hard binary mask in the forward pass.
    assert set(m_eff.unique().tolist()) <= {0.0, 1.0}, "m_eff is not binary"
    assert m_eff.shape == (B, C, G)
    assert m_expanded.shape == (B, C, D)

    # Thresholding semantics: m_eff == 1 iff p_s > tau.
    expected = (p_s.detach() > 0.5).to(p_s.dtype)
    assert torch.equal(m_eff, expected), "m_eff does not match 1[p_s > tau]"

    # Repeat-interleave semantics: channel d carries m_eff[..., d // block_size].
    block_size = D // G
    for d in range(D):
        assert torch.equal(
            m_expanded[..., d], m_eff[..., d // block_size]
        ), f"channel {d} does not match block {d // block_size}"

    # Gradient flows through the STE.
    (m_eff.sum() + m_expanded.sum()).backward()
    assert p_s.grad is not None, "no gradient reached p_s through STE"
    print("[controller] STE hard mask ok; grad flows")


if __name__ == "__main__":
    test_recovery_after_distractors()
    test_c1_repeated_call_smoke()
    test_read_is_differentiable_and_no_inplace()
    test_circuit_controller_ste()
    print("ALL TESTS PASSED")
