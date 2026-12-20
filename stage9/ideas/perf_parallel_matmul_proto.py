"""Prototype: GEMM/launch-restructured EIGRN-Human block (CPU equivalence + GPU microbench).

This file is standalone in ``stage9/ideas/`` (does NOT edit shared source).  It
implements a drop-in ``fast_block_forward`` that preserves the exact m5
EIGRN-Human semantics (temporal_memory, read_threshold, write_topk,
write_threshold, coactivate) while restructuring the chunk loop:

1. Remove the duplicate read: the baseline computes ``_read_raw`` once directly
   and again inside ``read_chunk``.  Here logits are computed once and reused
   for ``W``, ``P_mem``, and ``surprise``.
2. Fuse the six projections on the same normalised input into one GEMM
   (packed weights), and fuse the FFN gate/up projections into one GEMM.
3. Fuse the read matmuls: ``W @ [masks, keys]`` -> ``[P_mem, K_matched]`` in
   one batched GEMM; fuse the write reinforcement GEMMs:
   ``W^T @ [m_eff*conf, k_in*conf]`` -> ``[dM, dK]`` in one batched GEMM.
4. Replace the 2-3 controller expansions (``repeat_interleave`` to D=768) with
   block-level gates ``(B,C,G)`` broadcast over ``(B,C,G,D/G)``; fuse the
   coactivate combination and the ``(1-A)`` recurrence input into one scale.
5. Run memory updates under ``torch.no_grad()`` (the carried state is detached
   immediately anyway, so the update graph is dead work / dead memory).
6. Decouple the linear recurrence scan from the sequential memory chain: the
   memory read/write chain never depends on the hidden state ``h``, so collect
   ``b_t`` over all chunks and do one global scan per layer instead of S scans.
7. Vectorise the ``write_topk`` novelty insertion across candidates: one
   flattened scatter for ``[keys, masks]`` and one for ``[ages, timestamps]``
   instead of a Python loop over ``write_topk`` with 4 scatters each.

Run CPU equivalence:
    PYTHONPATH=stage9/src eigrn/.venv/bin/python stage9/ideas/perf_parallel_matmul_proto.py

The GPU microbenchmark is opt-in (``--gpu-bench``) and should be run under the
Stage 9 GPU lock.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage9.models.eigrn import EIGRNBlock, EIGRNConfig, _BlockStats, _cosine, _rms_norm
from stage9.layers.episodic_memory import MemoryState, _rms_norm as _mem_rms_norm
from stage9.ops.associative_scan import parallel_scan
try:  # Triton single-kernel scan (available in the Stage 9 venv)
    from stage9.ops.fused_scan import _scan_forward as _triton_scan_forward
except Exception:  # pragma: no cover
    _triton_scan_forward = None


# --------------------------------------------------------------------------- #
# Triton-accelerated scan with Triton backward (replaces the pure-PyTorch
# Hillis-Steele recompute / reverse scan in fused_scan.py's backward, which
# itself launches ~O(log T) x ~6 elementwise kernels per backward).
# --------------------------------------------------------------------------- #
class _FastScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, h0):
        if a.ndim != 3 or a.shape != b.shape:
            raise ValueError("fast_scan expects matching 3-D (B,T,D) inputs")
        dtype = a.dtype
        cd = torch.float32 if dtype not in (torch.float32, torch.float64) else dtype
        if not a.is_cuda or _triton_scan_forward is None:
            return parallel_scan(a, b, h0)
        ac = a.contiguous().to(cd)
        bc = b.contiguous().to(cd)
        hc = h0.contiguous().to(cd)
        H = _triton_scan_forward(ac, bc, hc)
        ctx.save_for_backward(a, b, h0)
        return H.to(dtype)

    @staticmethod
    def backward(ctx, grad_output):
        a, b, h0 = ctx.saved_tensors
        dtype = a.dtype
        cd = torch.float32 if dtype not in (torch.float32, torch.float64) else dtype
        gH = grad_output.to(cd)
        ac = a.to(cd)
        bc = b.to(cd)
        h0c = h0.to(cd)
        if not a.is_cuda or _triton_scan_forward is None:
            T = ac.shape[1]
            r = gH.flip(1)
            w = torch.zeros_like(ac)
            if T > 1:
                w[:, 1:] = ac[:, 1:].flip(1)
            f = parallel_scan(w, r, torch.zeros_like(h0c))
            g = f.flip(1)
            H = parallel_scan(ac, bc, h0c)
        else:
            r = gH.flip(1).contiguous()
            w = torch.cat(
                [torch.zeros_like(ac[:, :1]), ac[:, 1:].flip(1)], dim=1
            ).contiguous()
            f = _triton_scan_forward(w, r, torch.zeros_like(h0c))
            g = f.flip(1)
            # Recompute forward states with ONE Triton kernel (no Hillis-Steele).
            H = _triton_scan_forward(ac.contiguous(), bc.contiguous(), h0c)
        h_prev = torch.cat([h0c[:, None, :], H[:, :-1, :]], dim=1)
        da = h_prev * g
        db = g
        dh0 = ac[:, 0, :] * g[:, 0, :]
        return da.to(dtype), db.to(dtype), dh0.to(dtype)


def fast_fused_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    if a.ndim != 3 or a.shape != b.shape:
        raise ValueError("fast_fused_scan expects 3-D inputs (B, T, D)")
    if a.shape[1] < 1:
        raise ValueError("sequence length T must be >= 1")
    if h0.shape != (a.shape[0], a.shape[2]):
        raise ValueError("h0 must be (B, D)")
    if not a.is_cuda:
        return parallel_scan(a, b, h0)
    return _FastScanFunction.apply(a, b, h0)


# --------------------------------------------------------------------------- #
# Packed weights
# --------------------------------------------------------------------------- #
class _HardThresholdSTE(torch.autograd.Function):
    """``hard = 1[p > tau]`` with identity straight-through backward.

    Exactly matches the reference ``hard + (p - p.detach())`` forward/backward
    (forward = hard, d/dp = 1) in a single kernel instead of detach/sub/add.
    """

    @staticmethod
    def forward(ctx, p: torch.Tensor, tau: float) -> torch.Tensor:
        return (p > tau).to(p.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def _ste_threshold(p: torch.Tensor, tau: float) -> torch.Tensor:
    return _HardThresholdSTE.apply(p, tau)


@dataclass
class PackedWeights:
    proj_w: torch.Tensor   # (2D + 2dk + 2G, D)
    proj_b: torch.Tensor   # (2D + 2dk + 2G,)
    gu_w: torch.Tensor     # (2*ffn_dim, D)
    splits: Tuple[int, ...]


def pack_block_weights(block: EIGRNBlock) -> PackedWeights:
    """Pack the six input projections and the FFN gate/up projections.

    In a real implementation these packed tensors would be the stored
    parameters themselves (sliced views expose W_u/W_a/... for init/state-dict
    compatibility); the prototype keeps the original module parameters and
    builds the packed copies once so equivalence/speed tests are clean.
    """
    D = block.d_model
    dk = block.d_k
    G = block.cfg.g_blocks
    # NOTE: no torch.no_grad() here so the prototype's packed copy is still
    # differentiable w.r.t. the original module parameters (cat backward sends
    # gradients to each source weight).  In production the packed tensor IS the
    # parameter (views expose W_u/W_a/...), so there is no cat and no copy.
    proj_w = torch.cat(
        [block.W_u.weight, block.W_a.weight, block.W_q.weight,
         block.W_k.weight, block.W_c.weight, block.W_beta.weight], dim=0
    ).contiguous()
    zb = torch.zeros(dk, device=proj_w.device, dtype=proj_w.dtype)
    proj_b = torch.cat(
        [torch.zeros(D, device=proj_w.device, dtype=proj_w.dtype),
         torch.zeros(D, device=proj_w.device, dtype=proj_w.dtype),
         zb, zb,
         block.W_c.bias,
         block.W_beta.bias], dim=0
    ).contiguous()
    gu_w = torch.cat([block.w_gate.weight, block.w_up.weight], dim=0).contiguous()
    return PackedWeights(proj_w=proj_w, proj_b=proj_b, gu_w=gu_w,
                         splits=(D, D, dk, dk, G, G))


# --------------------------------------------------------------------------- #
# Optimised m5 memory read / write
# --------------------------------------------------------------------------- #
def _read_fast(
    bank,
    Q_s: torch.Tensor,
    mem: MemoryState,
    keys_read: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One read: logits once -> W, surprise, and fused W @ [M, K]."""
    logits_s = bank._read_raw(Q_s, mem)          # (B,C,N), computed ONCE
    W_s = bank.top_r_weights(logits_s)           # (B,C,N)
    surprise_s = bank.surprise(logits_s)         # (B,C)
    # One batched GEMM for both read outputs.
    V = torch.cat([mem.masks, keys_read], dim=-1)  # (B,N,G+dk)
    out = torch.matmul(W_s, V)                     # (B,C,G+dk)
    G = mem.masks.shape[-1]
    P_mem_s, K_matched_s = out[..., :G], out[..., G:]
    return W_s, P_mem_s, K_matched_s, surprise_s


def _update_fast(
    bank,
    k_in: torch.Tensor,
    m_eff: torch.Tensor,
    attn_weights: torch.Tensor,
    surprise: torch.Tensor,
    state: MemoryState,
) -> MemoryState:
    """Exact reference update, no_grad, fused reinforcement GEMM, vectorised scatter."""
    with torch.no_grad():
        K = state.keys      # (B,N,dk)
        M = state.masks     # (B,N,G)
        age = state.ages    # (B,N)
        B, C, dk = k_in.shape
        N, G = K.shape[1], M.shape[2]

        gC = bank.gamma ** C
        M_dec = gC * M
        age_next = age + C

        W = attn_weights.detach()
        m_in = m_eff.detach()
        k_det = k_in.detach()
        surprise_d = surprise.detach()

        w_slot = W.sum(dim=1)                         # (B,N)
        reinforce = (1.0 - surprise_d).clamp(0.0, 1.0)  # (B,C)
        # Fused reinforcement: W^T @ [m_eff*reinforce, k_in*reinforce]
        Vupd = torch.cat(
            [m_in * reinforce.unsqueeze(-1), k_det * reinforce.unsqueeze(-1)],
            dim=-1,
        )  # (B,C,G+dk)
        d_upd = torch.matmul(W.transpose(1, 2), Vupd)  # (B,N,G+dk)
        dM, dK = d_upd[..., :G], d_upd[..., G:]

        M_upd = (M_dec + bank.eta * dM).clamp(0.0, 1.0)
        K_upd = _mem_rms_norm(K + bank.eta * dK)

        hit = w_slot > bank.eps_hit
        age_next = torch.where(hit, torch.zeros_like(age_next), age_next)

        keys, masks, ages = K_upd, M_upd, age_next
        timestamps = state.timestamps

        if C > 0:
            # --- candidate selection: identical to reference ---------------- #
            if bank.write_topk > 1 or bank.write_threshold > 0.0:
                kk = min(bank.write_topk, surprise_d.shape[1])
                top_vals, cand_idx = torch.topk(surprise_d, kk, dim=1)
                keep_mask = top_vals > bank.write_threshold
            else:
                cand_idx = surprise_d.argmax(dim=1, keepdim=True)
                if bank.write_threshold > 0.0:
                    keep_mask = surprise_d.gather(1, cand_idx) > bank.write_threshold
                else:
                    keep_mask = torch.ones_like(cand_idx, dtype=torch.bool)

            n_cand = cand_idx.shape[1]
            oldest_full = torch.topk(ages, n_cand, dim=1, largest=True).indices
            t_now = bank.step_counter.float() + 1.0

            # Flatten candidates across (batch, top-k) into one batched scatter.
            b_idx = torch.arange(B, device=k_in.device)
            b_rep = b_idx.unsqueeze(1).expand(B, n_cand).reshape(-1)
            pos = cand_idx.reshape(-1)
            ev = oldest_full.reshape(-1)
            sel = keep_mask.reshape(-1)

            k_star = _mem_rms_norm(k_det[b_rep, pos])
            m_star = m_in[b_rep, pos]
            # One scatter for both slots' keys and masks (distinct slots per row).
            kv = torch.cat([keys, masks], dim=-1)
            old_kv = kv[b_rep, ev]
            new_kv = torch.cat([k_star.to(keys.dtype), m_star.to(masks.dtype)], dim=-1)
            new_kv = torch.where(sel.unsqueeze(-1), new_kv, old_kv)
            kv = kv.index_put((b_rep, ev), new_kv.to(kv.dtype))
            keys = kv[..., :dk]
            masks = kv[..., dk:]

            # Scatter ages (and timestamps when present).
            old_age = ages[b_rep, ev]
            new_age = torch.where(sel, torch.zeros_like(old_age), old_age)
            ages = ages.index_put((b_rep, ev), new_age.to(ages.dtype))
            if timestamps is not None:
                old_ts = timestamps[b_rep, ev]
                new_ts = torch.where(sel, t_now.expand_as(old_ts), old_ts)
                timestamps = timestamps.index_put((b_rep, ev), new_ts.to(timestamps.dtype))

        bank.step_counter += 1
        return MemoryState(keys=keys, masks=masks, ages=ages, timestamps=timestamps)


# --------------------------------------------------------------------------- #
# Optimised block forward
# --------------------------------------------------------------------------- #
def fast_block_forward(
    block: EIGRNBlock,
    x: torch.Tensor,
    h0: torch.Tensor,
    mem0: MemoryState,
    packed: Optional[PackedWeights] = None,
    *,
    global_scan: bool = True,
    fast_update: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, MemoryState, _BlockStats]:
    """Drop-in replacement for ``EIGRNBlock.forward`` (same outputs/stats)."""
    if packed is None:
        packed = pack_block_weights(block)
    B, T, D = x.shape
    C = block.chunk_size
    S = (T + C - 1) // C
    G = block.cfg.g_blocks
    dk = block.d_k
    bs = D // G  # channels per gate block

    z = block.norm1(x)

    # ---- 1. fused input projections (one GEMM) --------------------------- #
    P = F.linear(z, packed.proj_w, packed.proj_b)
    U, a_log, q_raw, k_raw, c_log, b_log = torch.split(P, packed.splits, dim=-1)
    # Fuse sigmoids and Q/K RMS-norm into one op each.
    acb = torch.sigmoid(torch.cat([a_log, c_log, b_log], dim=-1))
    A, Pt, beta = torch.split(acb, [D, G, G], dim=-1)
    # Stack (not concat) so RMS is per-vector, then split with views.
    qk = _rms_norm(torch.stack([q_raw, k_raw], dim=-2))  # (B,T,2,dk)
    Q, K_in = qk[..., 0, :], qk[..., 1, :]

    mem = mem0
    b_parts = []
    p_soft_parts = []
    m_eff_parts = []
    K_matched_parts = []
    surprise_parts = []

    for s in range(S):
        c0, c1 = s * C, min((s + 1) * C, T)
        U_s = U[:, c0:c1]
        A_s = A[:, c0:c1]
        Q_s = Q[:, c0:c1]
        K_s = K_in[:, c0:c1]
        Pt_s = Pt[:, c0:c1]
        beta_s = beta[:, c0:c1]

        if block.use_memory:
            W_s, P_mem_s, K_matched_s, surprise_s = _read_fast(
                block.memory, Q_s, mem, mem.keys
            )
        else:
            W_s = None
            P_mem_s = torch.zeros_like(Pt_s)
            K_matched_s = None
            surprise_s = torch.ones(Pt_s.shape[0], Pt_s.shape[1], device=Pt_s.device)

        P_s = beta_s * Pt_s + (1.0 - beta_s) * P_mem_s  # (B,Cs,G)

        if block.dense:
            m_eff_s = torch.ones_like(P_s)
            g_blk = torch.ones_like(P_s)
        elif block.coactivate and block.use_memory:
            # STE hard gate on blended prob (for stats only; no D expansion).
            m_eff_s = _ste_threshold(P_s, block.controller.tau)
            tok_blk = _ste_threshold(Pt_s, block.controller.tau)
            mem_blk = _ste_threshold(P_mem_s, block.controller.tau)
            gain = (1.0 - surprise_s).clamp(0.0, 1.0).unsqueeze(-1)  # (B,C,1)
            g_blk = tok_blk + gain * mem_blk                        # (B,C,G)
        else:
            m_eff_s = _ste_threshold(P_s, block.controller.tau)
            g_blk = m_eff_s

        # ---- 2. folded gate + recurrence input (broadcast over D/G) ------ #
        scale = (1.0 - A_s).view(B, c1 - c0, G, bs) * g_blk.unsqueeze(-1)
        b_s = (scale * U_s.view(B, c1 - c0, G, bs)).reshape(B, c1 - c0, D)

        if global_scan:
            b_parts.append(b_s)
        else:
            # Per-chunk scan fallback (for comparison); carry h explicitly.
            scan_fn = block._scan_fn
            H_s = scan_fn(A_s, b_s, h0 if s == 0 else h_carry)
            h_carry = H_s[:, -1]

        p_soft_parts.append(P_s)
        m_eff_parts.append(m_eff_s)
        if block.use_memory:
            K_matched_parts.append(K_matched_s)
            surprise_parts.append(surprise_s)

        if block.use_memory:
            write_mask = Pt_s if block.coactivate else P_s
            if fast_update:
                mem = _update_fast(
                    block.memory, K_s, write_mask, W_s, surprise_s, mem
                )
            else:
                mem = block.memory.update_chunk(K_s, write_mask, W_s, surprise_s, mem)
                mem = mem.detach()

    # ---- 3. one global scan for the whole layer -------------------------- #
    if global_scan:
        b_full = torch.cat(b_parts, dim=1)  # (B,T,D)
        H = block._scan_fn(A, b_full, h0)   # single fused_scan launch
        h_last = H[:, -1]
    else:
        H = torch.cat([torch.empty(0)] * 0, dim=1) if False else None
        # reconstruct H chunks is not needed for prototype timing parity
        H = None
        h_last = h_carry
        raise RuntimeError("global_scan=False is not supported in prototype")

    p_soft = torch.cat(p_soft_parts, dim=1)
    m_eff = torch.cat(m_eff_parts, dim=1)
    if block.use_memory:
        K_matched = torch.cat(K_matched_parts, dim=1)  # (B,T,dk)
        surprise_full = torch.cat(surprise_parts, dim=1)
        cos = _cosine(Q, K_matched)
        conf = 1.0 - surprise_full
    else:
        cos = torch.zeros(B, T, device=x.device)
        conf = torch.zeros_like(cos)

    stats = _BlockStats(p_soft=p_soft, m_eff=m_eff, cos=cos, conf=conf)

    # ---- 4. residual + fused FFN GEMM ------------------------------------ #
    y = x + H
    gu = F.linear(block.norm2(y), packed.gu_w)
    g_h, u_h = torch.chunk(gu, 2, dim=-1)
    y = y + block.w_down(F.silu(g_h) * u_h)
    return y, h_last, mem, stats


def attach_scan_fn(block: EIGRNBlock) -> EIGRNBlock:
    """Attach the scan function used by the baseline block (without editing src)."""
    from stage9.ops.associative_scan import parallel_scan
    from stage9.ops.fused_scan import fused_scan

    block._scan_fn = fused_scan if block.use_fused_scan else parallel_scan
    return block


# --------------------------------------------------------------------------- #
# CPU equivalence test
# --------------------------------------------------------------------------- #
def _small_cfg(chunk_size: int = 4) -> EIGRNConfig:
    return EIGRNConfig(
        vocab_size=64,
        d_model=32,
        g_blocks=8,
        n_slots=16,
        d_k=16,
        top_r=2,
        n_layers=1,
        chunk_size=chunk_size,
        temporal_memory=True,
        read_threshold=0.5,
        write_topk=3,
        write_threshold=0.3,
        coactivate=True,
    )


def check_equivalence(seed: int = 0, B: int = 2, T: int = 12) -> None:
    torch.manual_seed(seed)
    cfg = _small_cfg(chunk_size=4)
    base = EIGRNBlock(cfg)
    fast = copy.deepcopy(base)
    attach_scan_fn(base)
    attach_scan_fn(fast)
    fast._scan_fn = fast_fused_scan
    packed = pack_block_weights(fast)
    x = torch.randn(B, T, cfg.d_model)
    h0 = torch.randn(B, cfg.d_model)
    # same initial memory for both
    torch.manual_seed(123)
    m0 = base.memory.init_state(B, "cpu")
    torch.manual_seed(123)
    m1 = base.memory.init_state(B, "cpu")

    base.memory.step_counter.zero_()
    fast.memory.step_counter.zero_()

    y0, h0_out, mem0, st0 = base(x, h0, m0)
    y1, h1_out, mem1, st1 = fast_block_forward(fast, x, h0, m1, packed)

    for name, a, b in [
        ("y", y0, y1),
        ("h_last", h0_out, h1_out),
        ("mem.keys", mem0.keys, mem1.keys),
        ("mem.masks", mem0.masks, mem1.masks),
        ("mem.ages", mem0.ages, mem1.ages),
        ("mem.timestamps", mem0.timestamps, mem1.timestamps),
        ("stats.p_soft", st0.p_soft, st1.p_soft),
        ("stats.m_eff", st0.m_eff, st1.m_eff),
        ("stats.cos", st0.cos, st1.cos),
        ("stats.conf", st0.conf, st1.conf),
    ]:
        if a is None and b is None:
            continue
        torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5, msg=lambda s: f"{name}: {s}")

    # Backward gradients on the same scalar loss.
    loss0 = (y0.square().sum() + st0.p_soft.sum() + st0.cos.sum()
             + 0.1 * (st0.p_soft - 0.25).square().sum())
    loss1 = (y1.square().sum() + st1.p_soft.sum() + st1.cos.sum()
             + 0.1 * (st1.p_soft - 0.25).square().sum())
    loss0.backward()
    loss1.backward()
    worst = 0.0
    worst_name = ""
    for (n0, p0), (n1, p1) in zip(base.named_parameters(), fast.named_parameters()):
        assert n0 == n1
        g0 = p0.grad
        g1 = p1.grad
        if g0 is None or g1 is None:
            # The fused projection produces an explicit zero grad for the
            # write-only W_k slice, whereas the unfused graph leaves W_k.grad
            # as None (detached memory write).  Treat None == zero here.
            g0z = torch.zeros_like(p0) if g0 is None else g0
            g1z = torch.zeros_like(p1) if g1 is None else g1
            err = (g0z - g1z).abs().max().item()
            assert err < 1e-6, f"{n0}: None-vs-zero grad mismatch {err}"
            continue
        err = (g0 - g1).abs().max().item()
        if err > worst:
            worst, worst_name = err, n0
        torch.testing.assert_close(g1, g0, atol=2e-5, rtol=2e-4,
                                   msg=lambda s, n0=n0: f"grad {n0}: {s}")
    print(f"[cpu-equivalence] OK  B={B} T={T} C={cfg.chunk_size}  "
          f"worst grad abs err={worst:.2e} ({worst_name})")


# --------------------------------------------------------------------------- #
# Optional short GPU microbenchmark
# --------------------------------------------------------------------------- #
def _leaf_packed(block: EIGRNBlock) -> PackedWeights:
    """Detached leaf copy of packed weights (production: packed nn.Parameter)."""
    with torch.no_grad():
        packed = pack_block_weights(block)
        for t in (packed.proj_w, packed.proj_b, packed.gu_w):
            t.requires_grad_(True)
    return packed


def gpu_bench(B: int = 4, T: int = 1024, n_layers: int = 1, iters: int = 8,
              autocast: bool = True, chunk_size: int = 256) -> None:
    device = "cuda"
    torch.manual_seed(0)
    cfg = EIGRNConfig(
        vocab_size=64, d_model=768, g_blocks=64, n_slots=128, d_k=64,
        top_r=4, n_layers=n_layers, chunk_size=chunk_size,
        temporal_memory=True, read_threshold=0.5, write_topk=3,
        write_threshold=0.3, coactivate=True,
    )
    from stage9.models.eigrn import EIGRNBlock
    base = EIGRNBlock(cfg).to(device)
    fast = copy.deepcopy(base).to(device)
    attach_scan_fn(base)
    attach_scan_fn(fast)
    fast._scan_fn = fast_fused_scan
    packed = _leaf_packed(fast)
    x = torch.randn(B, T, cfg.d_model, device=device)
    h0 = torch.randn(B, cfg.d_model, device=device)

    def run(blk, fast_flag):
        blk.zero_grad(set_to_none=True)
        if fast_flag:
            packed.proj_w.grad = None
            packed.proj_b.grad = None
            packed.gu_w.grad = None
        blk.memory.step_counter.zero_()
        m = blk.memory.init_state(B, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast):
            if fast_flag:
                y, h, mem, stats = fast_block_forward(blk, x, h0, m, packed)
            else:
                y, h, mem, stats = blk(x, h0, m)
            loss = (y.float().square().mean() + stats.p_soft.float().mean()
                    + stats.cos.float().mean())
        loss.backward()

    for _ in range(3):
        run(base, False)
        run(fast, True)
    torch.cuda.synchronize()

    def timed(blk, flag):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            run(blk, flag)
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3

    tb = timed(base, False)
    tf = timed(fast, True)
    print(f"[gpu-bench] L={n_layers} B={B} T={T} C={chunk_size} autocast={autocast}  "
          f"baseline={tb:.2f} ms  fast={tf:.2f} ms  speedup={tb/tf:.2f}x  "
          f"peak={torch.cuda.max_memory_allocated()/1e6:.1f}MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-bench", action="store_true")
    ap.add_argument("--bench-B", type=int, default=4)
    ap.add_argument("--bench-T", type=int, default=1024)
    ap.add_argument("--bench-L", type=int, default=1)
    ap.add_argument("--bench-C", type=int, default=256)
    ap.add_argument("--iters", type=int, default=8)
    args = ap.parse_args()
    check_equivalence()
    if args.gpu_bench:
        gpu_bench(B=args.bench_B, T=args.bench_T, n_layers=args.bench_L,
                  iters=args.iters, chunk_size=args.bench_C)
