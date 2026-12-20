"""CPU reference / algebraic prototype for matrix-parallel EIGRN-Human (Stage 9).

This file accompanies ``stage9/ideas/math_matrix_parallel.md``.  It is a
*read-only* consumer of the Stage 9 model (nothing under ``stage9/src`` is
modified) and verifies, on tiny CPU configs, that the matrix / tensor-
contraction reformulations in the note are algebraically equivalent to the
reference implementation.

Tests
-----
1. Recurrence reformulations:
   - full lower-triangular operator form
   - blockwise prefix-product (chunked transfer) form
   - chunkwise dual GEMM form (batched C x C @ C x 1 contractions)
   - identity with ``parallel_scan`` / naive sequential recurrence
2. Fused token projections (one GEMM for W_u,W_a,W_q,W_k,W_c,W_beta) and
   fusable controller / STE / coactivate mask algebra.
3. Episodic read: ``Q K^T / sqrt(d_k) + slot_bias`` with precomputed temporal
   bias, thresholded softmax, surprise, and one augmented ``W @ [M | K]``
   contraction.
4. Episodic write: augmented reinforcement GEMM ``W_r^T @ [write_mask | k_in]``
   and vectorized top-k / LRU scatter (no Python loop over candidates).
5. End-to-end tiny ``EIGRNBlock.forward`` equivalence with a single-read,
   single-full-sequence-scan, vectorized-write variant, for the full m5 flag
   set (temporal_memory, read_threshold, write_topk>1, write_threshold,
   coactivate).

Run with::

    PYTHONPATH=stage9/src ../eigrn/.venv/bin/python \
        stage9/ideas/math_matrix_parallel_proto.py
"""

from __future__ import annotations

import copy
import math
from typing import List, Tuple

import torch
import torch.nn.functional as F

from stage9.layers.episodic_memory import (
    CircuitController,
    EpisodicMemoryBank,
    MemoryState,
    _rms_norm as _mem_rms_norm,
)
from stage9.models.eigrn import (
    EIGRNBlock,
    EIGRNConfig,
    _cosine,
    _rms_norm as _model_rms_norm,
)
from stage9.ops.associative_scan import _naive_sequential, parallel_scan
from stage9.ops.fused_scan import fused_scan

# --------------------------------------------------------------------------- #
# 1. Recurrence: lower-triangular operator / blockwise / chunkwise dual GEMM
# --------------------------------------------------------------------------- #


def recurrence_lower_triangular(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """Exact lower-triangular operator form of ``h_t = a_t h_{t-1} + b_t``.

    For each (b, d) channel:
        P_t = prod_{j=0..t} a_j
        L[t, s] = P_t / P_s   for s <= t  (unit lower-triangular)
        H_t = P_t h0 + sum_{s<=t} L[t,s] b_s

    ``L`` is diagonal in the feature dimension D (each channel has its own
    transfer matrix), so this is a batched lower-triangular matvec per (B,D).
    Computed here in float64 for the cumulative ratio to isolate algebra from
    fp32 underflow.
    """
    B, T, D = a.shape
    a64 = a.double()
    P = torch.cumprod(a64, dim=1)  # (B,T,D)
    # Broadcast L: (B,T,T,D)? too big generally, but fine for tiny tests.
    tri = torch.tril(torch.ones(T, T, dtype=torch.bool))  # s <= t
    ratio = P[:, :, None, :] / P[:, None, :, :]  # (B,T,T,D): [b,t,s,d]
    L = torch.where(tri[None, :, :, None], ratio, torch.zeros_like(ratio))
    H = torch.einsum("btsd,bsd->btd", L, b.double()) + P * h0.double()[:, None, :]
    return H.to(a.dtype)


def recurrence_blockwise_prefix_product(
    a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Block-by-block transfer form: local lower-triangular solve + carry.

    Each chunk computes local zero-initial-state states and local product
    ``A_c = prod a``; the carry is updated as ``h_end = A_c * h_start + B_c``.
    Algebraically identical to the full recurrence (no division version).
    """
    B, T, D = a.shape
    out = []
    h = h0.clone()
    for c0 in range(0, T, chunk):
        c1 = min(c0 + chunk, T)
        ac, bc = a[:, c0:c1], b[:, c0:c1]
        # local lower-triangular operator for this chunk only
        C = c1 - c0
        # construct using recursion over t (small C) to avoid division
        L = torch.zeros(B, C, C, D, dtype=a.dtype, device=a.device)
        for t in range(C):
            L[:, t, t, :] = 1.0
            for s in range(t):
                # prod_{j=s+1..t} a_j
                prod = torch.ones(B, D, dtype=a.dtype, device=a.device)
                for j in range(s + 1, t + 1):
                    prod = prod * ac[:, j]
                L[:, t, s, :] = prod
        Hc = torch.einsum("btsd,bsd->btd", L, bc) + torch.cumprod(ac, dim=1) * h[:, None, :]
        out.append(Hc)
        h = Hc[:, -1]
    return torch.cat(out, dim=1)


def recurrence_chunk_dual_gemm(
    a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Chunkwise dual form expressed as batched GEMMs.

    Within a chunk of length C:
      P_t = prod_{j=0..t} a_j  (per channel)
      c_s = b_s / P_s          (scaled inputs; fp64 here for stability)
      local = L @ c  where L[t,s] = 1[s<=t]  (shared unit lower-triangular)
      H_t = P_t * (h_start + local_t)

    The contraction ``L @ c`` is written as a batched matmul of shape
    ``(B*D, C, C) @ (B*D, C, 1)`` (per-channel transfer matrix), and the
    inter-chunk carry is an associative scan over S = ceil(T/C) steps.
    """
    B, T, D = a.shape
    a64, b64, h64 = a.double(), b.double(), h0.double()
    S = (T + chunk - 1) // chunk
    A_chunk = torch.ones(B, S, D, dtype=torch.float64, device=a.device)
    B_chunk = torch.zeros(B, S, D, dtype=torch.float64, device=a.device)
    out_chunks: List[torch.Tensor] = []
    # First compute per-chunk operator + local final state (zero h_start).
    L_cache = []
    P_cache = []
    c_cache = []
    for s in range(S):
        c0, c1 = s * chunk, min((s + 1) * chunk, T)
        ac, bc = a64[:, c0:c1], b64[:, c0:c1]
        C = c1 - c0
        P = torch.cumprod(ac, dim=1)  # (B,C,D)
        # unit lower-triangular (shared across channels!), so L @ c is a
        # genuine dense shared GEMM over channel dim after reshaping.
        L = torch.tril(torch.ones(C, C, dtype=torch.float64, device=a.device))
        c = bc / P  # (B,C,D)
        # (B*D, C, C) @ (B*D, C, 1) -- per-channel matmul
        c_mat = c.permute(0, 2, 1).reshape(B * D, C, 1)  # (B*D,C,1)
        Lb = L.expand(B * D, C, C)
        local = torch.bmm(Lb, c_mat).reshape(B, D, C).permute(0, 2, 1)  # (B,C,D)
        B_chunk[:, s] = (P * local)[:, -1]
        A_chunk[:, s] = P[:, -1]
        L_cache.append(L)
        P_cache.append(P)
        c_cache.append(c)
    # Cross-chunk associative scan over S chunk operators (S is tiny).
    A_pref, B_pref = _hillis_steele_scan_simple(A_chunk, B_chunk)
    # apply carry: h_start_s = A_pref_{s-1} h0 + B_pref_{s-1}
    h_starts = torch.zeros_like(A_chunk)
    h_starts[:, 0] = h64
    if S > 1:
        h_starts[:, 1:] = A_pref[:, :-1] * h64[:, None, :] + B_pref[:, :-1]
    for s in range(S):
        c0, c1 = s * chunk, min((s + 1) * chunk, T)
        P, L, c = P_cache[s], L_cache[s], c_cache[s]
        C = c1 - c0
        c_mat = c.permute(0, 2, 1).reshape(B * D, C, 1)
        local = torch.bmm(L.expand(B * D, C, C), c_mat).reshape(B, D, C).permute(0, 2, 1)
        Hc = P * (h_starts[:, s : s + 1, :] + local)
        out_chunks.append(Hc)
    return torch.cat(out_chunks, dim=1).to(a.dtype)


def _hillis_steele_scan_simple(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inclusive prefix scan of chunk operators (a,b) over dim=1."""
    A, Bb = a, b
    T = a.shape[1]
    offset = 1
    while offset < T:
        A_new = torch.cat([A[:, :offset], A[:, offset:] * A[:, :-offset]], dim=1)
        B_new = torch.cat(
            [Bb[:, :offset], A[:, offset:] * Bb[:, :-offset] + Bb[:, offset:]], dim=1
        )
        A, Bb = A_new, B_new
        offset *= 2
    return A, Bb


def test_recurrence() -> None:
    torch.manual_seed(0)
    B, T, D = 2, 12, 5
    # moderately close to 1 so the full-T cumulative product ratio stays well
    # conditioned in the small test; the production note recommends blockwise
    # / scan forms for the real underflow-prone gates.
    a = torch.empty(B, T, D).uniform_(0.80, 0.99)
    b = torch.randn(B, T, D)
    h0 = torch.randn(B, D)
    ref = _naive_sequential(a, b, h0)
    ps = parallel_scan(a, b, h0)
    torch.testing.assert_close(ps, ref, atol=1e-5, rtol=1e-5)
    tri = recurrence_lower_triangular(a, b, h0)
    torch.testing.assert_close(tri, ref, atol=1e-2, rtol=1e-2)  # fp64 ratio then cast
    for chunk in (3, 4, 5):
        blk = recurrence_blockwise_prefix_product(a, b, h0, chunk)
        torch.testing.assert_close(blk, ref, atol=1e-5, rtol=1e-5)
        dual = recurrence_chunk_dual_gemm(a, b, h0, chunk)
        torch.testing.assert_close(dual, ref, atol=1e-2, rtol=1e-2)
    print("[1] recurrence forms: scan / lower-triangular / blockwise / chunk-dual-GEMM OK")


# --------------------------------------------------------------------------- #
# 2. Fused projections, controller / STE / coactivate algebra
# --------------------------------------------------------------------------- #


def fused_token_projections(
    block: EIGRNBlock, z: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One GEMM replacing the six per-token projection linears."""
    D, G, d_k = block.d_model, block.cfg.g_blocks, block.d_k
    W_all = torch.cat(
        [
            block.W_u.weight,
            block.W_a.weight,
            block.W_q.weight,
            block.W_k.weight,
            block.W_c.weight,
            block.W_beta.weight,
        ],
        dim=0,
    )  # (2D + 2d_k + 2G, D)
    b_all = torch.cat(
        [
            torch.zeros(D, dtype=z.dtype, device=z.device),
            torch.zeros(D, dtype=z.dtype, device=z.device),
            torch.zeros(d_k, dtype=z.dtype, device=z.device),
            torch.zeros(d_k, dtype=z.dtype, device=z.device),
            block.W_c.bias,
            block.W_beta.bias,
        ],
        dim=0,
    )
    y = F.linear(z, W_all, b_all)
    U, a_l, q_l, k_l, c_l, beta_l = torch.split(
        y, [D, D, d_k, d_k, G, G], dim=-1
    )
    U = U
    A = torch.sigmoid(a_l)
    Q = _model_rms_norm(q_l)
    K = _model_rms_norm(k_l)
    Pt = torch.sigmoid(c_l)
    beta = torch.sigmoid(beta_l)
    return U, A, Q, K, Pt, beta


def test_projections_and_controller() -> None:
    torch.manual_seed(1)
    cfg = EIGRNConfig(
        vocab_size=64,
        d_model=32,
        g_blocks=8,
        n_slots=16,
        d_k=16,
        top_r=2,
        n_layers=1,
        chunk_size=4,
        temporal_memory=True,
        read_threshold=0.5,
        write_topk=3,
        write_threshold=0.3,
        coactivate=True,
        use_fused_scan=False,
        use_fused_memory=False,
    )
    block = EIGRNBlock(cfg)
    B, T, D = 2, 7, cfg.d_model
    z = torch.randn(B, T, D)
    with torch.no_grad():
        ref = (
            block.W_u(z),
            torch.sigmoid(block.W_a(z)),
            _model_rms_norm(block.W_q(z)),
            _model_rms_norm(block.W_k(z)),
            torch.sigmoid(block.W_c(z)),
            torch.sigmoid(block.W_beta(z)),
        )
        got = fused_token_projections(block, z)
    for i, (r, g) in enumerate(zip(ref, got)):
        torch.testing.assert_close(g, r, atol=1e-5, rtol=1e-5)
    print("[2a] fused 6-projection single GEMM matches separate linears")

    # Controller STE + view-based expand matches repeat_interleave exactly,
    # including gradients w.r.t. the soft probability.
    p1 = torch.rand(B, T, cfg.g_blocks, requires_grad=True)
    p2 = p1.detach().clone().requires_grad_(True)
    ctrl = CircuitController(D, cfg.g_blocks, tau=cfg.tau)
    m1, exp1 = ctrl(p1)
    hard2 = (p2 > cfg.tau).to(p2.dtype)
    m2 = hard2 + (p2 - p2.detach())
    bs = D // cfg.g_blocks
    exp2 = m2.unsqueeze(-1).expand(B, T, cfg.g_blocks, bs).reshape(B, T, D)
    torch.testing.assert_close(m1, m2)
    torch.testing.assert_close(exp1, exp2)
    (m1.sum() + exp1.sum() + (p1 * 0.5).sum()).backward()
    (m2.sum() + exp2.sum() + (p2 * 0.5).sum()).backward()
    torch.testing.assert_close(p1.grad, p2.grad)
    print("[2b] controller STE + view/broadcast expand matches repeat_interleave (fwd+grad)")

    # Coactivate combined mask algebra (G-block masks constant within each block):
    #   U * m_tok + gain * (U * m_mem) == U * (m_tok + gain * m_mem)
    U = torch.randn(B, T, D)
    mt_g = torch.randint(0, 2, (B, T, cfg.g_blocks)).float()
    mm_g = torch.randint(0, 2, (B, T, cfg.g_blocks)).float()
    mt = mt_g.repeat_interleave(bs, dim=-1)
    mm = mm_g.repeat_interleave(bs, dim=-1)
    gain = torch.rand(B, T, 1)
    lhs = U * mt + gain * (U * mm)
    rhs = U * (mt + gain * mm)
    torch.testing.assert_close(lhs, rhs, atol=1e-6, rtol=1e-6)
    # Broadcast-expanded masks applied in (B,T,G,b) layout need no D-copy.
    U_g = U.reshape(B, T, cfg.g_blocks, bs)
    comb = U_g * (mt_g.unsqueeze(-1) + gain.unsqueeze(-1) * mm_g.unsqueeze(-1))
    torch.testing.assert_close(comb.reshape(B, T, D), lhs, atol=1e-6, rtol=1e-6)
    print("[2c] coactivate additive masks fold into one broadcast elementwise multiply")


# --------------------------------------------------------------------------- #
# 3. Episodic read as dense contractions
# --------------------------------------------------------------------------- #


def threshold_softmax(logits: torch.Tensor, threshold: float | None) -> torch.Tensor:
    """Explicit thresholded softmax (same branch as ``top_r_weights``)."""
    if threshold is not None:
        neg_inf = torch.full_like(logits, float("-inf"))
        masked = torch.where(logits >= threshold, logits, neg_inf)
        any_on = masked.isfinite().any(dim=-1, keepdim=True)
        safe = torch.where(any_on, masked, torch.zeros_like(masked))
        return torch.softmax(safe, dim=-1)
    # top-r fallback (not used by m5, kept for completeness)
    raise NotImplementedError


def vectorized_read(
    bank: EpisodicMemoryBank, q: torch.Tensor, state: MemoryState
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (logits, W, P_mem, surprise, K_matched) using only dense ops."""
    B, C, d_k = q.shape
    N = state.keys.shape[1]
    # Single dense Q K^T batched GEMM + per-slot bias (age + precomputed time).
    sim = torch.bmm(q, state.keys.transpose(1, 2)) * (d_k ** -0.5)  # (B,C,N)
    slot_bias = -bank.lambda_age * state.ages  # (B,N)
    if bank.temporal and state.timestamps is not None:
        t_now = bank.step_counter.float()
        dt = (t_now - state.timestamps).clamp(min=0.0, max=1e6)  # (B,N)
        feat = torch.log1p(dt).unsqueeze(-1)  # (B,N,1)
        time_score = torch.tanh(bank.phi(feat).squeeze(-1)) * 4.0  # (B,N)
        slot_bias = slot_bias + time_score
    logits = sim + slot_bias[:, None, :]  # (B,C,N), bias broadcast over C
    W = threshold_softmax(logits, bank.read_threshold)  # (B,C,N)
    # Augmented value GEMM: [M | K] -> [P_mem | K_matched] in one bmm.
    V = torch.cat([state.masks, state.keys], dim=-1)  # (B,N,G+d_k)
    out = torch.bmm(W, V)  # (B,C,G+d_k)
    G = state.masks.shape[-1]
    P_mem, K_matched = out[..., :G], out[..., G:]
    m = logits.max(dim=-1).values
    lse = torch.logsumexp(logits, dim=-1)
    surprise = 1.0 - torch.exp(m - lse)
    return logits, W, P_mem, surprise, K_matched


def test_read() -> None:
    torch.manual_seed(2)
    B, C, N, d_k, G = 2, 5, 16, 8, 4
    for temporal in (False, True):
        bank = EpisodicMemoryBank(
            n_slots=N,
            d_k=d_k,
            g_blocks=G,
            top_r=2,
            temporal=temporal,
            read_threshold=0.5,
            write_topk=3,
            write_threshold=0.3,
            chunk_size=C,
        )
        state = bank.init_state(B, torch.device("cpu"))
        # give non-trivial masks/ages/timestamps
        state = MemoryState(
            keys=_mem_rms_norm(torch.randn(B, N, d_k)),
            masks=torch.rand(B, N, G),
            ages=torch.rand(B, N) * 10,
            timestamps=torch.rand(B, N) * 5 if temporal else None,
        )
        bank.step_counter.fill_(3)
        q = _model_rms_norm(torch.randn(B, C, d_k))

        with torch.no_grad():
            logits_ref = bank._read_raw(q, state)
            W_ref, P_ref = bank.read_chunk(q, state)
            sur_ref = bank.surprise(logits_ref)
            K_ref = torch.einsum("bcn,bnd->bcd", W_ref, state.keys)
            logits, W, P_mem, surprise, K_matched = vectorized_read(bank, q, state)

        torch.testing.assert_close(logits, logits_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(W, W_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(P_mem, P_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(surprise, sur_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(K_matched, K_ref, atol=1e-5, rtol=1e-5)

    # Explicitly check both threshold branches (some pass / all below -> uniform).
    for all_below in (False, True):
        logits = torch.randn(B, C, N) * 0.1 + (0.0 if all_below else 1.0)
        bank = EpisodicMemoryBank(N, d_k, G, 2, read_threshold=0.5)
        torch.testing.assert_close(
            threshold_softmax(logits, bank.read_threshold),
            bank.top_r_weights(logits),
            atol=1e-6,
            rtol=1e-6,
        )
    print("[3] episodic read: single QK^T + slot bias, threshold softmax, surprise, W@[M|K] OK")


# --------------------------------------------------------------------------- #
# 4. Episodic write: augmented reinforcement GEMM + vectorized scatter
# --------------------------------------------------------------------------- #


def vectorized_update_chunk(
    bank: EpisodicMemoryBank,
    k_in: torch.Tensor,
    write_mask: torch.Tensor,
    attn_weights: torch.Tensor,
    surprise: torch.Tensor,
    state: MemoryState,
) -> MemoryState:
    """Exact vectorized equivalent of ``EpisodicMemoryBank.update_chunk``."""
    K, M, age = state.keys, state.masks, state.ages
    B, C, d_k = k_in.shape
    N = bank.n_slots
    G = bank.g_blocks
    gC = bank.gamma ** C
    ts = state.timestamps

    M_dec = gC * M
    age_next = age + C
    W = attn_weights
    w_slot = W.sum(dim=1)
    reinforce = (1.0 - surprise).clamp(0.0, 1.0)

    # One augmented GEMM for dM and dK: (B,N,C) @ (B,C,G+d_k) -> (B,N,G+d_k).
    W_r = W * reinforce.unsqueeze(-1)  # (B,C,N)
    X = torch.cat([write_mask, k_in], dim=-1)  # (B,C,G+d_k)
    dV = torch.bmm(W_r.transpose(1, 2), X)  # (B,N,G+d_k)
    dM, dK = dV[..., :G], dV[..., G:]

    M_upd = (M_dec + bank.eta * dM).clamp(0.0, 1.0)
    K_upd = _mem_rms_norm(K + bank.eta * dK)

    hit = w_slot > bank.eps_hit
    age_next = torch.where(hit, torch.zeros_like(age_next), age_next)

    keys, masks, ages, timestamps = K_upd, M_upd, age_next, ts
    if C > 0:
        b_idx = torch.arange(B, device=k_in.device)
        if bank.write_topk > 1 or bank.write_threshold > 0.0:
            kk = min(bank.write_topk, surprise.shape[1])
            top_vals, cand_idx = torch.topk(surprise, kk, dim=1)
            keep_mask = top_vals > bank.write_threshold
        else:
            cand_idx = surprise.argmax(dim=1, keepdim=True)
            if bank.write_threshold > 0.0:
                keep_mask = surprise.gather(1, cand_idx) > bank.write_threshold
            else:
                keep_mask = torch.ones_like(cand_idx, dtype=torch.bool)

        n_cand = cand_idx.shape[1]
        oldest = torch.topk(ages, n_cand, dim=1, largest=True).indices  # (B,n_cand)
        t_now = bank.step_counter.float() + 1.0

        # Gather candidate vectors and evicted slot contents.
        k_star = _mem_rms_norm(k_in[b_idx[:, None], cand_idx])  # (B,n_cand,d_k)
        m_star = write_mask[b_idx[:, None], cand_idx]  # (B,n_cand,G)
        old_keys = keys[b_idx[:, None], oldest]  # (B,n_cand,d_k)
        old_masks = masks[b_idx[:, None], oldest]
        old_ages = ages[b_idx[:, None], oldest]
        keep3 = keep_mask.unsqueeze(-1)
        new_keys = torch.where(keep3, k_star, old_keys)
        new_masks = torch.where(keep3, m_star, old_masks)
        new_ages = torch.where(keep_mask, torch.zeros_like(old_ages), old_ages)

        flat_idx = (b_idx[:, None] * N + oldest).reshape(-1)  # unique per batch
        keys = keys.reshape(B * N, d_k).clone().index_put(
            (flat_idx,), new_keys.reshape(-1, d_k).to(keys.dtype)
        ).reshape(B, N, d_k)
        masks = masks.reshape(B * N, G).clone().index_put(
            (flat_idx,), new_masks.reshape(-1, G).to(masks.dtype)
        ).reshape(B, N, G)
        ages = ages.reshape(B * N).clone().index_put(
            (flat_idx,), new_ages.reshape(-1).to(ages.dtype)
        ).reshape(B, N)
        if timestamps is not None:
            old_ts = timestamps[b_idx[:, None], oldest]
            new_ts = torch.where(keep_mask, torch.full_like(old_ts, t_now), old_ts)
            timestamps = timestamps.reshape(B * N).clone().index_put(
                (flat_idx,), new_ts.reshape(-1).to(timestamps.dtype)
            ).reshape(B, N)

    bank.step_counter += 1
    return MemoryState(keys=keys, masks=masks, ages=ages, timestamps=timestamps)


def test_update() -> None:
    torch.manual_seed(3)
    for write_topk, write_threshold in ((1, 0.0), (3, 0.3)):
        B, C, N, d_k, G = 2, 5, 16, 8, 4
        bank_ref = EpisodicMemoryBank(
            N,
            d_k,
            G,
            2,
            temporal=True,
            read_threshold=0.5,
            write_topk=write_topk,
            write_threshold=write_threshold,
            chunk_size=C,
        )
        bank_vec = copy.deepcopy(bank_ref)
        state = MemoryState(
            keys=_mem_rms_norm(torch.randn(B, N, d_k)),
            masks=torch.rand(B, N, G),
            ages=torch.rand(B, N) * 10,
            timestamps=torch.rand(B, N) * 5,
        )
        bank_ref.step_counter.fill_(2)
        bank_vec.step_counter.fill_(2)
        k_in = _mem_rms_norm(torch.randn(B, C, d_k))
        write_mask = torch.rand(B, C, G)
        W = torch.softmax(torch.randn(B, C, N), dim=-1)
        surprise = torch.rand(B, C)

        out_ref = bank_ref.update_chunk(k_in, write_mask, W, surprise, state)
        out_vec = vectorized_update_chunk(bank_vec, k_in, write_mask, W, surprise, state)
        for field in ("keys", "masks", "ages", "timestamps"):
            torch.testing.assert_close(
                getattr(out_vec, field), getattr(out_ref, field), atol=1e-5, rtol=1e-5
            )
        assert int(bank_ref.step_counter) == int(bank_vec.step_counter)
    print("[4] episodic write: augmented dM/dK GEMM + single vectorized top-k/LRU scatter OK")


# --------------------------------------------------------------------------- #
# 5. End-to-end tiny EIGRNBlock equivalence (m5 flags, single-read variant)
# --------------------------------------------------------------------------- #


def matmul_native_block_forward(
    block: EIGRNBlock,
    x: torch.Tensor,
    h0: torch.Tensor,
    mem0: MemoryState,
) -> Tuple[torch.Tensor, torch.Tensor, MemoryState, object]:
    """Exact matmul-native reordering of ``EIGRNBlock.forward`` for m5.

    Changes vs reference (all algebraically exact):
      * one fused projection GEMM for W_u/W_a/W_q/W_k/W_c/W_beta
      * read logits computed once per chunk; W, surprise, P_mem, K_matched
        all derived from that one logits tensor (no duplicate _read_raw)
      * P_mem and K_matched in one augmented ``W @ [M | K]`` bmm
      * memory update with one augmented ``W_r^T @ [write_mask | k_in]`` bmm
        and vectorized single-shot scatter (no per-candidate Python loop)
      * gating pass over chunks first, then ONE full-sequence parallel scan
        (h recurrence is independent of the memory state evolution, so the
        per-chunk scan + carried h can be hoisted out of the chunk loop)
    """
    from stage9.models.eigrn import _BlockStats

    B, T, D = x.shape
    C = block.chunk_size
    S = (T + C - 1) // C
    z = block.norm1(x)

    U, A, Q, K_in, Pt, beta = fused_token_projections(block, z)

    mem = mem0
    h = h0
    b_parts: List[torch.Tensor] = []
    p_soft_parts: List[torch.Tensor] = []
    m_eff_parts: List[torch.Tensor] = []
    cos_parts: List[torch.Tensor] = []
    conf_parts: List[torch.Tensor] = []

    for s in range(S):
        c0, c1 = s * C, min((s + 1) * C, T)
        U_s, A_s, Q_s, K_s = U[:, c0:c1], A[:, c0:c1], Q[:, c0:c1], K_in[:, c0:c1]
        Pt_s, beta_s = Pt[:, c0:c1], beta[:, c0:c1]

        if block.use_memory:
            _, W_s, P_mem_s, surprise_s, K_matched = vectorized_read(
                block.memory, Q_s, mem
            )
        else:
            W_s = None
            P_mem_s = torch.zeros_like(Pt_s)
            surprise_s = torch.ones(Pt_s.shape[0], Pt_s.shape[1])
            K_matched = None

        P_s = beta_s * Pt_s + (1.0 - beta_s) * P_mem_s
        if block.dense:
            m_eff_s = torch.ones_like(P_s)
            m_tilde_s = torch.ones_like(U_s)
        else:
            m_eff_s, m_tilde_s = block.controller(P_s)

        if block.coactivate and block.use_memory:
            _, m_tok_exp = block.controller(Pt_s)
            _, m_mem_exp = block.controller(P_mem_s)
            conf_s_here = (1.0 - surprise_s).clamp(0.0, 1.0)
            gain = conf_s_here.unsqueeze(-1)
            U_tilde_s = U_s * (m_tok_exp + gain * m_mem_exp)
        else:
            U_tilde_s = U_s * m_tilde_s
        b_s = (1.0 - A_s) * U_tilde_s
        b_parts.append(b_s)

        if block.use_memory:
            cos_s = _cosine(Q_s, K_matched)
            conf_s = 1.0 - surprise_s
        else:
            cos_s = torch.zeros(Pt_s.shape[0], Pt_s.shape[1])
            conf_s = torch.zeros_like(cos_s)

        if block.use_memory:
            write_mask = Pt_s if block.coactivate else P_s
            mem = vectorized_update_chunk(
                block.memory, K_s, write_mask, W_s, surprise_s, mem
            )
            mem = mem.detach()

        p_soft_parts.append(P_s)
        m_eff_parts.append(m_eff_s)
        cos_parts.append(cos_s)
        conf_parts.append(conf_s)

    # One global scan over the full T (same as chunked scan + carry).
    b_all = torch.cat(b_parts, dim=1)  # (B,T,D)
    scan_fn = fused_scan if getattr(block, "use_fused_scan", False) else parallel_scan
    H_all = scan_fn(A, b_all, h0)  # (B,T,D)
    h_last = H_all[:, -1]
    stats = _BlockStats(
        p_soft=torch.cat(p_soft_parts, dim=1),
        m_eff=torch.cat(m_eff_parts, dim=1),
        cos=torch.cat(cos_parts, dim=1),
        conf=torch.cat(conf_parts, dim=1),
    )
    y = x + H_all
    y = y + block._ffn(block.norm2(y))
    return y, h_last, mem, stats


def test_block_end_to_end() -> None:
    torch.manual_seed(4)
    cfg = EIGRNConfig(
        vocab_size=64,
        d_model=32,
        g_blocks=8,
        n_slots=16,
        d_k=16,
        top_r=2,
        n_layers=1,
        chunk_size=4,
        temporal_memory=True,
        read_threshold=0.5,
        write_topk=3,
        write_threshold=0.3,
        coactivate=True,
        use_fused_scan=False,
        use_fused_memory=False,
    )
    block_ref = EIGRNBlock(cfg)
    block_vec = copy.deepcopy(block_ref)
    B, T, D = 2, 12, cfg.d_model
    x = torch.randn(B, T, D)
    h0 = torch.randn(B, D)

    # Same initial memory state for both paths.
    state = block_ref.memory.init_state(B, torch.device("cpu"))
    state = MemoryState(
        keys=state.keys.clone(),
        masks=torch.rand(B, cfg.n_slots, cfg.g_blocks),  # non-zero masks on purpose
        ages=torch.arange(cfg.n_slots, dtype=torch.float32).expand(B, -1).clone(),
        timestamps=torch.full((B, cfg.n_slots), -1e6),
    )
    state_ref = state
    state_vec = copy.deepcopy(state)
    block_ref.memory.step_counter.fill_(0)
    block_vec.memory.step_counter.fill_(0)

    with torch.no_grad():
        y_ref, h_ref, mem_ref, st_ref = block_ref.forward(x, h0, state_ref)
        y_vec, h_vec, mem_vec, st_vec = matmul_native_block_forward(
            block_vec, x, h0, state_vec
        )

    torch.testing.assert_close(y_vec, y_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(h_vec, h_ref, atol=1e-4, rtol=1e-4)
    for field in ("keys", "masks", "ages", "timestamps"):
        torch.testing.assert_close(
            getattr(mem_vec, field), getattr(mem_ref, field), atol=1e-4, rtol=1e-4
        )
    for field in ("p_soft", "m_eff", "cos", "conf"):
        torch.testing.assert_close(
            getattr(st_vec, field), getattr(st_ref, field), atol=1e-4, rtol=1e-4
        )
    assert int(block_ref.memory.step_counter) == int(block_vec.memory.step_counter)

    # Gradient equivalence on a small scalar loss (memory write outputs are
    # detached across chunks by design, so the loss sees the read/gating path,
    # recurrence and FFN; those are all exercised here).
    block_ref.zero_grad(set_to_none=True)
    block_vec.zero_grad(set_to_none=True)
    x1 = x.clone().requires_grad_(True)
    h1 = h0.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    h2 = h0.clone().requires_grad_(True)
    block_ref.memory.step_counter.fill_(0)
    block_vec.memory.step_counter.fill_(0)
    y1, hh1, _, st1 = block_ref.forward(x1, h1, copy.deepcopy(state))
    loss1 = y1.pow(2).mean() + 0.01 * st1.p_soft.mean() + 0.01 * (st1.cos * st1.conf).mean()
    loss1.backward()
    y2, hh2, _, st2 = matmul_native_block_forward(block_vec, x2, h2, copy.deepcopy(state))
    loss2 = y2.pow(2).mean() + 0.01 * st2.p_soft.mean() + 0.01 * (st2.cos * st2.conf).mean()
    loss2.backward()
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(h2.grad, h1.grad, atol=1e-4, rtol=1e-4)
    for name in ("W_u", "W_a", "W_q", "W_k", "W_c", "W_beta", "w_gate", "w_up", "w_down"):
        p_ref = getattr(block_ref, name)
        p_vec = getattr(block_vec, name)
        if p_ref.weight.grad is not None:
            torch.testing.assert_close(p_vec.weight.grad, p_ref.weight.grad, atol=1e-4, rtol=1e-4)
    print("[5] end-to-end tiny m5 EIGRNBlock: matmul-native variant matches reference (fwd+grad)")


def main() -> None:
    torch.manual_seed(0)
    test_recurrence()
    test_projections_and_controller()
    test_read()
    test_update()
    test_block_end_to_end()
    print("ALL MATRIX-EQUIVALENCE CHECKS PASSED")


if __name__ == "__main__":
    main()
