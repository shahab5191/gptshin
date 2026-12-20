"""Fused episodic-memory read + update for EIGRN.

This module provides a single-call, Triton-accelerated replacement for one
chunk of the :class:`~stage9.layers.episodic_memory.EpisodicMemoryBank`
read/write cycle.  The reference implementation in
``stage9/layers/episodic_memory.py`` performs the per-chunk work as a sequence
of pure-PyTorch ops dispatched from Python:

* ``q @ K^T / sqrt(d_k) - lambda_age * age``                  (read logits)
* top-``r`` sparse softmax over ``N`` slots                    (``W``)
* ``W @ M``                                                    (``P_mem``)
* ``surprise = 1 - max softmax(logits)``
* mask decay + age advance
* ``W^T (k_in, m_eff)`` reinforcement einsums
* clamp / RMS-norm / LRU scatter update

Each of those is a separate kernel launch with Python dispatch overhead.  The
high-value, low-risk fusion implemented here is:

* **One Triton matmul kernel** that computes ``logits = q @ K^T / sqrt(d_k)
  - lambda_age * age`` directly out of the query and key buffers, fusing the
  scaling and the recency penalty into the accumulation (so no intermediate
  ``(B, C, N)`` sim tensor is ever materialised or the age-penalty broadcast
  applied as a second pass).  It is registered through a custom autograd
  :class:`torch.autograd.Function` so gradients flow back to ``q``.

* A single Python entry point :func:`fused_read_update` that does the *entire*
  chunk (read + surprise + update + LRU insert) in one call, so downstream
  callers dispatch once per chunk instead of ~6 times.

The top-``r`` softmax, argmax surprise, hit masking, RMS-norm and LRU scatter
are deliberately kept as PyTorch ops: they involve ``topk`` + scatter +
non-differentiable ``argmax`` which are correctness-sensitive and error-prone
to reimplement, and they are *not* the dispatch bottleneck (the matmul is).
Everything in this module is numerically identical to the reference
(i.e. within ``~1e-5`` fp32) — verified by an exhaustive comparison script.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

__all__ = ["fused_read_update", "fused_logits"]

_EPS = 1e-6

# Triton is an optional accelerator; the fallback path mirrors the reference
# numerics exactly in pure PyTorch (useful for CPU / no-Triton environments).
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - import guard
    _HAS_TRITON = False

# --------------------------------------------------------------------------- #
# Triton kernel: fused read logits  (q @ K^T / sqrt(d_k) - lambda_age * age)
# --------------------------------------------------------------------------- #

if _HAS_TRITON:

    @triton.jit
    def _qk_logits_kernel(
        q_ptr,          # (B, C, d_k)  fp32
        k_ptr,          # (B, N, d_k)  fp32 (RMS-normalised)
        age_ptr,        # (B, N)       fp32
        out_ptr,        # (B, C, N)    fp32
        B,
        C,
        N,
        d_k: tl.constexpr,
        inv_sqrt_dk,    # 1 / sqrt(d_k)
        lambda_age,     # recency penalty scale
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_n = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)     # rows of q
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)     # cols of K
        offs_k = tl.arange(0, BLOCK_K)                        # contraction dim

        # Query tile (BLOCK_C, BLOCK_K)
        q_base = q_ptr + pid_b * C * d_k
        q_ptrs = q_base + offs_c[:, None] * d_k + offs_k[None, :]

        # Key tile (BLOCK_K, BLOCK_N): K is (B, N, d_k) so element (n, k)
        k_base = k_ptr + pid_b * N * d_k
        k_ptrs = k_base + offs_n[None, :] * d_k + offs_k[:, None]

        # Accumulator
        acc = tl.zeros((BLOCK_C, BLOCK_N), dtype=tl.float32)

        # Age penalty: lambda_age * age[b, n]  (only valid where offs_n < N)
        age_ptrs = age_ptr + pid_b * N + offs_n
        age_vals = tl.load(age_ptrs, mask=offs_n < N, other=0.0)
        penalty = age_vals[None, :] * lambda_age

        # The contraction mask must be computed against the *global* column
        # index (offs_k + iteration * BLOCK_K), not the local offs_k, else the
        # final, partially-filled tile reads out-of-bounds columns when d_k is
        # not a multiple of BLOCK_K.
        for i in range(0, d_k, BLOCK_K):
            k_col = i + offs_k  # global contraction column index
            q_mask = (offs_c[:, None] < C) & (k_col[None, :] < d_k)
            k_mask = (offs_n[None, :] < N) & (k_col[:, None] < d_k)
            q_tile = tl.load(q_ptrs, mask=q_mask, other=0.0)
            k_tile = tl.load(k_ptrs, mask=k_mask, other=0.0)
            # ieee / no-tf32: must match torch's fp32 matmul exactly (torch
            # matmul TF32 is disabled by default); Triton's tl.dot otherwise
            # uses TF32 for fp32 inputs, introducing ~1e-3 error.
            acc = tl.dot(q_tile, k_tile, acc, input_precision="ieee")
            q_ptrs += BLOCK_K
            k_ptrs += BLOCK_K

        acc = acc * inv_sqrt_dk - penalty

        out_base = out_ptr + pid_b * C * N
        out_ptrs = out_base + offs_c[:, None] * N + offs_n[None, :]
        out_mask = (offs_c[:, None] < C) & (offs_n[None, :] < N)
        tl.store(out_ptrs, acc, mask=out_mask)


if _HAS_TRITON:

    class _FusedLogitsFunction(torch.autograd.Function):
        """Autograd wrapper around the fused read-logits Triton kernel.

        Make ``logits = q @ K^T / sqrt(d_k) - lambda_age * age`` differentiable
        w.r.t. ``q`` (the queries).  ``keys`` and ``ages`` are persistent memory
        state and are treated as leaf/detached inputs, mirroring the reference
        where ``state`` is carried detached across chunks.

        Backward: ``dL/dq = dL/dlogits @ K / sqrt(d_k)`` (the age penalty is
        constant w.r.t. ``q``), computed with a plain PyTorch ``bmm`` for
        robustness and exact match with the reference autograd.
        """

        @staticmethod
        def forward(ctx, q, keys, ages, d_k, lambda_age):
            B, C, _ = q.shape
            N = keys.shape[1]

            q = q.contiguous()
            keys = keys.contiguous()
            ages = ages.contiguous()

            out = torch.empty((B, C, N), device=q.device, dtype=torch.float32)

            BLOCK_C = 16
            BLOCK_N = 32
            BLOCK_K = 32
            grid = (B, triton.cdiv(C, BLOCK_C), triton.cdiv(N, BLOCK_N))
            _qk_logits_kernel[grid](
                q,
                keys,
                ages,
                out,
                B,
                C,
                N,
                d_k,
                1.0 / (d_k ** 0.5),
                float(lambda_age),
                BLOCK_C=BLOCK_C,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )
            ctx.save_for_backward(keys)
            ctx.d_k = d_k
            return out

        @staticmethod
        def backward(ctx, grad_out):
            (keys,) = ctx.saved_tensors
            d_k = ctx.d_k
            # dL/dq = grad_out @ K / sqrt(d_k)
            grad_q = torch.bmm(grad_out, keys) / (d_k ** 0.5)
            return grad_q, None, None, None, None


def fused_logits(
    q: Tensor,
    keys: Tensor,
    ages: Tensor,
    *,
    d_k: int,
    lambda_age: float,
) -> Tensor:
    """Fused ``logits = q @ K^T / sqrt(d_k) - lambda_age * age``.

    Parameters
    ----------
    q : Tensor (B, C, d_k)
    keys : Tensor (B, N, d_k)  RMS-normalised slot keys.
    ages : Tensor (B, N)
        Slot recency counters (float).

    Returns
    -------
    Tensor (B, C, N)
        Read logits, numerically identical to the reference ``_read_raw``.
    """
    B, C, _ = q.shape
    N = keys.shape[1]

    if not _HAS_TRITON or not q.is_cuda:
        # Exact PyTorch fallback (mirrors reference numerics).
        sim = torch.einsum("bcd,bnd->bcn", q, keys) / (d_k ** 0.5)
        return sim - lambda_age * ages[:, None, :]

    return _FusedLogitsFunction.apply(q, keys, ages, d_k, lambda_age)


# --------------------------------------------------------------------------- #
# PyTorch helper ops (correctness-sensitive parts, kept identical to reference)
# --------------------------------------------------------------------------- #


def _rms_norm(x: Tensor, eps: float = _EPS) -> Tensor:
    """Root-mean-square normalisation (unit RMS), identical to the reference."""
    return x / (x.pow(2).mean(-1, keepdim=True).add(eps)).sqrt()


def _top_r_softmax(logits: Tensor, top_r: int) -> Tensor:
    """Sparse top-``r`` softmax, identical to :meth:`EpisodicMemoryBank.top_r_weights`."""
    B, C, N = logits.shape
    k = min(top_r, N)
    vals, _ = torch.topk(logits, k, dim=-1)
    keep = vals[..., -1:]
    masked = torch.where(
        logits >= keep, logits, torch.full_like(logits, float("-inf"))
    )
    return torch.softmax(masked, dim=-1)


# --------------------------------------------------------------------------- #
# Single fused entry point
# --------------------------------------------------------------------------- #


def fused_read_update(
    q: Tensor,
    k_in: Tensor,
    m_eff: Tensor,
    state: Tuple[Tensor, Tensor, Tensor],
    *,
    n_slots: int,
    d_k: int,
    g_blocks: int,
    top_r: int,
    gamma: float,
    eta: float,
    lambda_age: float,
    eps_hit: float,
) -> Tuple[Tensor, Tensor, Tensor, Tuple[Tensor, Tensor, Tensor]]:
    """One fused read + update of the episodic memory bank.

    Numerically identical to the reference :class:`EpisodicMemoryBank`
    ``read_chunk`` / ``surprise`` / ``update_chunk`` sequence for one chunk.

    Parameters
    ----------
    q : Tensor (B, C, d_k)
        Queries.
    k_in : Tensor (B, C, d_k)
        Chunk keys to write.
    m_eff : Tensor (B, C, G)
        Chunk STE masks to write.
    state : tuple
        ``(keys (B, N, d_k), masks (B, N, G), ages (B, N))``.
    n_slots, d_k, g_blocks, top_r, gamma, eta, lambda_age, eps_hit :
        Bank hyper-parameters (see ``EpisodicMemoryBank``).

    Returns
    -------
    W : Tensor (B, C, N)
        Sparse top-``r`` read weights (differentiable w.r.t. ``q``).
    P_mem : Tensor (B, C, G)
        Retrieved masks ``W @ M`` (differentiable w.r.t. ``q``).
    surprise : Tensor (B, C)
        Per-token surprise ``1 - max softmax(logits)``.
    new_state : tuple
        ``(keys, masks, ages)`` — detached carryable state for the next chunk.
    """
    keys, masks, ages = state

    B, C, _ = q.shape
    N = keys.shape[1]

    # ---- READ ----------------------------------------------------------- #
    logits = fused_logits(q, keys, ages, d_k=d_k, lambda_age=lambda_age)  # (B,C,N)
    W = _top_r_softmax(logits, top_r)  # (B,C,N)
    P_mem = torch.einsum("bcn,bng->bcg", W, masks)  # (B,C,G)

    probs = torch.softmax(logits, dim=-1)  # (B,C,N)
    surprise = 1.0 - probs.max(dim=-1).values  # (B,C)

    # ---- UPDATE --------------------------------------------------------- #
    gC = gamma ** C
    M_dec = gC * masks  # (B,N,G)
    age_next = ages + C  # (B,N)

    w_slot = W.sum(dim=1)  # (B,N)
    reinforce = (1.0 - surprise).clamp(0.0, 1.0)  # (B,C)
    dM = torch.einsum("bcn,bcg,bc->bng", W, m_eff, reinforce)  # (B,N,G)
    dK = torch.einsum("bcn,bcd,bc->bnd", W, k_in, reinforce)  # (B,N,d_k)

    M_upd = (M_dec + eta * dM).clamp(0.0, 1.0)  # (B,N,G)
    K_upd = _rms_norm(keys + eta * dK)  # (B,N,d_k)

    hit = w_slot > eps_hit  # (B,N)
    age_next = torch.where(hit, torch.zeros_like(age_next), age_next)

    new_keys = K_upd
    new_masks = M_upd
    new_ages = age_next

    # ---- Novelty insertion (LRU overwrite) ------------------------------ #
    if C > 0:
        cand_idx = surprise.argmax(dim=1)  # (B,)
        b_idx = torch.arange(B, device=q.device)
        k_star = _rms_norm(k_in[b_idx, cand_idx])  # (B,d_k)
        m_star = m_eff[b_idx, cand_idx]  # (B,G)

        # Note: eviction uses the *advanced* age (age_next with hits reset to
        # zero), exactly like the reference ``update_chunk`` which rebinds
        # ``ages = age_next`` before computing ``argmax(age)``.
        oldest = new_ages.argmax(dim=1)  # (B,)
        new_keys = new_keys.clone()
        new_masks = new_masks.clone()
        new_ages = new_ages.clone()

        new_keys = new_keys.index_put((b_idx, oldest), k_star.to(new_keys.dtype))
        new_masks = new_masks.index_put((b_idx, oldest), m_star.to(new_masks.dtype))
        new_ages = new_ages.index_put(
            (b_idx, oldest), torch.zeros_like(new_ages[b_idx, oldest])
        )

    # ---- Detach carried state (matches reference carry policy) ---------- #
    new_state = (
        new_keys.detach(),
        new_masks.detach(),
        new_ages.detach(),
    )

    return W, P_mem, surprise, new_state
