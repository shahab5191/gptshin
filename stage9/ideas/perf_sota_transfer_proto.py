"""Prototype kernels / transfer experiments for Stage 9 SOTA-transfer plan.

This file is a *standalone* research prototype. It does not modify shared
Stage 9 source. It contains:

1. A chunked parallel-scan Triton implementation for the EIGRN diagonal
   recurrence (forward + exact reverse-suffix backward), parallelised over
   time chunks (grid B * S * D-blocks) instead of running one low-occupancy
   whole-sequence program or the per-chunk Python loop in EIGRNBlock.
2. An exact, vectorized/hoisted re-implementation of the m5 EIGRNBlock forward
   path (memory reads/writes still carry state across chunks, but the
   recurrence scan is hoisted out of the chunk loop, the duplicated QK^T read
   is removed, update einsums are merged, LRU top-k insertion is vectorized,
   and STE gate expansion is done without materialising three (B,T,D) masks).
3. Micro-benchmarks + equivalence checks for both.

Usage (always through the GPU lock for GPU runs):
    PYTHONPATH=stage9/src ../eigrn/.venv/bin/python \
        stage9/ideas/perf_sota_transfer_proto.py --selftest
    python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
        env PYTHONPATH=stage9/src ../eigrn/.venv/bin/python \
        stage9/ideas/perf_sota_transfer_proto.py --bench-all
"""

from __future__ import annotations

import argparse
import math
import time
import types
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage9.models.eigrn import EIGRN, EIGRNBlock, EIGRNConfig, _cosine, _rms_norm
from stage9.layers.episodic_memory import MemoryState
from stage9.ops.associative_scan import parallel_scan
from stage9.ops.fused_scan import fused_scan

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


# =========================================================================== #
# 1. Chunk-parallel scan for h_t = a_t * h_{t-1} + b_t
# =========================================================================== #
if HAS_TRITON:

    @triton.jit
    def _scan_combine(aL, bL, aR, bR):
        # left applied before right: (aL,bL) . (aR,bR) = (aL*aR, aR*bL + bR)
        return aL * aR, aR * bL + bR

    @triton.jit
    def _local_chunk_scan_kernel(
        a_ptr,
        b_ptr,
        Apref_ptr,
        Bpref_ptr,
        Atot_ptr,
        Btot_ptr,
        T,
        S,
        D,
        sa_b,
        sa_t,
        sa_d,
        sb_b,
        sb_t,
        sb_d,
        so_b,
        so_t,
        so_d,
        st_b,
        st_s,
        st_d,
        CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
        REV: tl.constexpr,
    ):
        """Local inclusive scan on each chunk, in parallel over (B, S, Dblk).

        Forward (REV=False): chunk s covers t = s*CHUNK + l, l=0..CHUNK-1.
        Reverse (REV=True): chunk s covers t = T-1-(s*CHUNK+l), i.e. it scans
        t downward. For REV, the gate loaded at position t is a[t+1] (other=1
        at the T-1 boundary), which is exactly the adjoint recurrence
        g_t = dH_t + a_{t+1} g_{t+1} together with b=dH.
        """
        pid_s = tl.program_id(0)
        pid_b = tl.program_id(1)
        pid_d = tl.program_id(2)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = offs_d < D
        offs_l = tl.arange(0, CHUNK)
        base = pid_s * CHUNK + offs_l
        tmask = base < T

        if REV:
            offs_t = T - 1 - base
            a_t = offs_t + 1
            a_mask = tmask & (a_t < T)
        else:
            offs_t = base
            a_t = offs_t
            a_mask = tmask

        load_mask = tmask[:, None] & dmask[None, :]
        a_load_mask = a_mask[:, None] & dmask[None, :]

        a_ptrs = a_ptr + pid_b * sa_b + a_t[:, None] * sa_t + offs_d[None, :] * sa_d
        b_ptrs = b_ptr + pid_b * sb_b + offs_t[:, None] * sb_t + offs_d[None, :] * sb_d
        a_vals = tl.load(a_ptrs, mask=a_load_mask, other=1.0)
        b_vals = tl.load(b_ptrs, mask=load_mask, other=0.0)

        A_loc, B_loc = tl.associative_scan((a_vals, b_vals), 0, _scan_combine)

        o_mask = tmask[:, None] & dmask[None, :]
        o_ptrs_A = Apref_ptr + pid_b * so_b + offs_t[:, None] * so_t + offs_d[None, :] * so_d
        o_ptrs_B = Bpref_ptr + pid_b * so_b + offs_t[:, None] * so_t + offs_d[None, :] * so_d
        tl.store(o_ptrs_A, A_loc, mask=o_mask)
        tl.store(o_ptrs_B, B_loc, mask=o_mask)

        # Padding rows are identity (a=1,b=0), so the last row of the local scan
        # is the composed operator of the chunk even for a partial final chunk.
        last = tl.arange(0, CHUNK) == (CHUNK - 1)
        A_tot = tl.sum(tl.where(last[:, None], A_loc, 0.0), axis=0)
        B_tot = tl.sum(tl.where(last[:, None], B_loc, 0.0), axis=0)
        st_base = pid_b * st_b + pid_s * st_s
        tl.store(Atot_ptr + st_base + offs_d * st_d, A_tot, mask=dmask)
        tl.store(Btot_ptr + st_base + offs_d * st_d, B_tot, mask=dmask)

    @triton.jit
    def _carry_prefix_kernel(
        Atot_ptr,
        Btot_ptr,
        carryA_ptr,
        carryB_ptr,
        h0_ptr,
        S,
        D,
        st_b,
        st_s,
        st_d,
        sc_b,
        sc_s,
        sc_d,
        sh0_b,
        sh0_d,
        BLOCK_D: tl.constexpr,
    ):
        """Sequential scan across the S chunk summaries; grid (B, Dblk).

        Stores the *carry into* each chunk: h_in_s = A_excl_s*h0 + B_excl_s.
        For S <= 128 and tiny D-blocks this loop is negligible.
        """
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = offs_d < D
        h0 = tl.load(h0_ptr + pid_b * sh0_b + offs_d * sh0_d, mask=dmask, other=0.0)
        A_c = tl.full((BLOCK_D,), 1.0, tl.float32)
        B_c = tl.full((BLOCK_D,), 0.0, tl.float32)
        for s in range(0, S):
            st = pid_b * st_b + s * st_s + offs_d * st_d
            At = tl.load(Atot_ptr + st, mask=dmask, other=1.0)
            Bt = tl.load(Btot_ptr + st, mask=dmask, other=0.0)
            # carry into chunk s is (A_c, B_c) applied to h0
            sc = pid_b * sc_b + s * sc_s + offs_d * sc_d
            tl.store(carryA_ptr + sc, A_c, mask=dmask)
            tl.store(carryB_ptr + sc, B_c, mask=dmask)
            B_c = At * B_c + Bt
            A_c = At * A_c

    @triton.jit
    def _apply_carry_kernel(
        Apref_ptr,
        Bpref_ptr,
        carryA_ptr,
        carryB_ptr,
        h0_ptr,
        out_ptr,
        T,
        D,
        sa_b,
        sa_t,
        sa_d,
        sc_b,
        sc_s,
        sc_d,
        sh0_b,
        sh0_d,
        so_b,
        so_t,
        so_d,
        CHUNK: tl.constexpr,
        BLOCK_D: tl.constexpr,
        REV: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_b = tl.program_id(1)
        pid_d = tl.program_id(2)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = offs_d < D
        offs_l = tl.arange(0, CHUNK)
        base = pid_s * CHUNK + offs_l
        tmask = base < T
        if REV:
            offs_t = T - 1 - base
        else:
            offs_t = base
        h0 = tl.load(h0_ptr + pid_b * sh0_b + offs_d * sh0_d, mask=dmask, other=0.0)
        sc = pid_b * sc_b + pid_s * sc_s + offs_d * sc_d
        Ac = tl.load(carryA_ptr + sc, mask=dmask, other=1.0)
        Bc = tl.load(carryB_ptr + sc, mask=dmask, other=0.0)
        h_in = Ac * h0 + Bc
        mask = tmask[:, None] & dmask[None, :]
        idx = pid_b * sa_b + offs_t[:, None] * sa_t + offs_d[None, :] * sa_d
        Ap = tl.load(Apref_ptr + idx, mask=mask, other=1.0)
        Bp = tl.load(Bpref_ptr + idx, mask=mask, other=0.0)
        H = Ap * h_in[None, :] + Bp
        oidx = pid_b * so_b + offs_t[:, None] * so_t + offs_d[None, :] * so_d
        tl.store(out_ptr + oidx, H, mask=mask)

    def _chunked_scan_forward(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor,
                              chunk: int = 64, BLOCK_D: int = 32,
                              reverse: bool = False) -> torch.Tensor:
        B, T, D = a.shape
        S = (T + chunk - 1) // chunk
        a = a.contiguous(); b = b.contiguous(); h0 = h0.contiguous()
        Apref = torch.empty((B, T, D), device=a.device, dtype=torch.float32)
        Bpref = torch.empty_like(Apref)
        Atot = torch.empty((B, S, D), device=a.device, dtype=torch.float32)
        Btot = torch.empty_like(Atot)
        carryA = torch.empty((B, S, D), device=a.device, dtype=torch.float32)
        carryB = torch.empty_like(carryA)
        out = torch.empty((B, T, D), device=a.device, dtype=torch.float32)

        grid_local = (S, B, triton.cdiv(D, BLOCK_D))
        _local_chunk_scan_kernel[grid_local](
            a, b, Apref, Bpref, Atot, Btot,
            T, S, D,
            a.stride(0), a.stride(1), a.stride(2),
            b.stride(0), b.stride(1), b.stride(2),
            Apref.stride(0), Apref.stride(1), Apref.stride(2),
            Atot.stride(0), Atot.stride(1), Atot.stride(2),
            CHUNK=chunk, BLOCK_D=BLOCK_D, REV=reverse, num_warps=4,
        )
        grid_bd = (B, triton.cdiv(D, BLOCK_D))
        _carry_prefix_kernel[grid_bd](
            Atot, Btot, carryA, carryB, h0,
            S, D,
            Atot.stride(0), Atot.stride(1), Atot.stride(2),
            carryA.stride(0), carryA.stride(1), carryA.stride(2),
            h0.stride(0), h0.stride(1),
            BLOCK_D=BLOCK_D, num_warps=4,
        )
        grid_apply = (S, B, triton.cdiv(D, BLOCK_D))
        _apply_carry_kernel[grid_apply](
            Apref, Bpref, carryA, carryB, h0, out,
            T, D,
            Apref.stride(0), Apref.stride(1), Apref.stride(2),
            carryA.stride(0), carryA.stride(1), carryA.stride(2),
            h0.stride(0), h0.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            CHUNK=chunk, BLOCK_D=BLOCK_D, REV=reverse, num_warps=4,
        )
        return out


class _ChunkedScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, h0, chunk):
        if not a.is_cuda:
            return parallel_scan(a, b, h0)
        dtype = a.dtype
        a32 = a.to(torch.float32)
        b32 = b.to(torch.float32)
        h032 = h0.to(torch.float32)
        H = _chunked_scan_forward(a32, b32, h032, chunk=chunk, reverse=False)
        ctx.save_for_backward(a32, b32, h032, H)
        ctx.dtype = dtype
        return H.to(dtype)

    @staticmethod
    def backward(ctx, grad_output):
        a, b, h0, H = ctx.saved_tensors
        dtype = ctx.dtype
        gH = grad_output.to(torch.float32).contiguous()
        # Reverse suffix scan: g_t = gH_t + a_{t+1} g_{t+1}
        g = _chunked_scan_forward(
            a, gH, torch.zeros_like(h0), chunk=64, reverse=True
        )
        h_prev = torch.cat([h0[:, None, :], H[:, :-1, :]], dim=1)
        da = h_prev * g
        db = g
        dh0 = a[:, 0, :] * g[:, 0, :]
        return da.to(dtype), db.to(dtype), dh0.to(dtype), None


def chunked_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor,
                 chunk: int = 64) -> torch.Tensor:
    if not a.is_cuda or not HAS_TRITON:
        return parallel_scan(a, b, h0)
    return _ChunkedScanFunction.apply(a, b, h0, chunk)


# =========================================================================== #
# 2. Exact vectorized m5 memory bank read/update
# =========================================================================== #
def _ste(p: torch.Tensor, tau: float) -> torch.Tensor:
    hard = (p > tau).to(p.dtype)
    return hard + (p - p.detach())


def _opt_read_logits(q, state: MemoryState, bank):
    keys = state.keys
    # bmm vs einsum: q (B,C,d_k) x keys^T (B,d_k,N)
    logits = torch.bmm(q, keys.transpose(1, 2)) * (bank.d_k ** -0.5)
    logits = logits - bank.lambda_age * state.ages[:, None, :]
    if bank.temporal and state.timestamps is not None:
        t_now = bank.step_counter.float()
        ts = state.timestamps[:, None, :]
        dt = (t_now - ts).clamp(min=0.0, max=1e6)
        feat = torch.log1p(dt).unsqueeze(-1)
        time_score = bank.phi(feat).squeeze(-1)  # (B,1,N)
        logits = logits + torch.tanh(time_score) * 4.0
    return logits


def _opt_topr_weights(logits, bank):
    B, C, N = logits.shape
    if bank.read_threshold is not None:
        below = logits < bank.read_threshold
        any_on = (~below).any(dim=-1, keepdim=True)
        masked = logits.masked_fill(below, float("-inf"))
        safe = torch.where(any_on, masked, torch.zeros_like(masked))
        return torch.softmax(safe, dim=-1)
    k = min(bank.top_r, N)
    vals, _ = torch.topk(logits, k, dim=-1)
    keep = vals[..., -1:]
    masked = logits.masked_fill(logits < keep, float("-inf"))
    return torch.softmax(masked, dim=-1)


def _opt_surprise(logits):
    m = logits.max(dim=-1).values
    lse = torch.logsumexp(logits, dim=-1)
    return 1.0 - torch.exp(m - lse)


def _opt_update_memory(bank, k_in, m_eff, W, surprise, state: MemoryState) -> MemoryState:
    """Exact vectorized equivalent of EpisodicMemoryBank.update_chunk.

    Key changes vs reference:
      * W*reinforce is formed once and both reinforcement contractions are
        batched (here two bmm calls; can concat for one wider GEMM);
      * top-k novelty insertion is a single masked scatter per tensor instead
        of a Python loop over n_cand candidates with repeated clones;
      * no device->host syncs.
    """
    keys, masks, ages = state.keys, state.masks, state.ages
    timestamps = state.timestamps
    B, C, _ = k_in.shape
    N, G, d_k = bank.n_slots, bank.g_blocks, bank.d_k
    device = k_in.device

    gC = bank.gamma ** C
    M_dec = gC * masks
    age_next = ages + C

    w_slot = W.sum(dim=1)  # (B,N)
    reinforce = (1.0 - surprise).clamp(0.0, 1.0)
    WE = W * reinforce.unsqueeze(-1)  # (B,C,N)
    WE_T = WE.transpose(1, 2)

    # one wide bmm over [m_eff, k_in]
    vals = torch.cat([m_eff, k_in], dim=-1)  # (B,C,G+d_k)
    upd = torch.bmm(WE_T, vals)  # (B,N,G+d_k)
    dM = upd[..., :G]
    dK = upd[..., G:]

    M_upd = (M_dec + bank.eta * dM).clamp(0.0, 1.0)
    K_upd = _rms_norm(keys + bank.eta * dK)

    hit = w_slot > bank.eps_hit
    age_next = torch.where(hit, torch.zeros_like(age_next), age_next)

    keys_new, masks_new, ages_new = K_upd, M_upd, age_next
    ts_new = timestamps

    if C > 0:
        if bank.write_topk > 1 or bank.write_threshold > 0.0:
            kk = min(bank.write_topk, C)
            top_vals, top_idx = torch.topk(surprise, kk, dim=1)
            keep = top_vals > bank.write_threshold
        else:
            top_idx = surprise.argmax(dim=1, keepdim=True)
            if bank.write_threshold > 0.0:
                keep = surprise.gather(1, top_idx) > bank.write_threshold
            else:
                keep = torch.ones_like(top_idx, dtype=torch.bool)
        n_cand = top_idx.shape[1]
        if n_cand == 1:
            sel = keep[:, 0]
            pos = top_idx[:, 0]
            b_idx = torch.arange(B, device=device)
            k_star = _rms_norm(k_in[b_idx, pos])
            m_star = m_eff[b_idx, pos]
            evict = torch.topk(ages_new, 1, dim=1, largest=True).indices[:, 0]
            k_val = torch.where(sel[:, None], k_star, keys_new[b_idx, evict])
            m_val = torch.where(sel[:, None], m_star, masks_new[b_idx, evict])
            a_val = torch.where(sel, torch.zeros_like(ages_new[b_idx, evict]), ages_new[b_idx, evict])
            keys_new = keys_new.index_put((b_idx, evict), k_val.to(keys_new.dtype))
            masks_new = masks_new.index_put((b_idx, evict), m_val.to(masks_new.dtype))
            ages_new = ages_new.index_put((b_idx, evict), a_val)
            if ts_new is not None:
                t_now = bank.step_counter.float() + 1.0
                t_val = torch.where(sel, t_now, ts_new[b_idx, evict])
                ts_new = ts_new.index_put((b_idx, evict), t_val.to(ts_new.dtype))
        else:
            # vectorized multi-slot eviction: all candidates at once
            b_idx = torch.arange(B, device=device)
            keep_f = keep.to(k_in.dtype)
            # gather candidate token values: (B,k,d/G)
            k_star = _rms_norm(k_in[b_idx[:, None], top_idx])  # (B,k,d_k)
            m_star = m_eff[b_idx[:, None], top_idx]  # (B,k,G)
            oldest = torch.topk(ages_new, n_cand, dim=1, largest=True).indices  # (B,k)
            old_k = keys_new[b_idx[:, None], oldest]
            old_m = masks_new[b_idx[:, None], oldest]
            k_val = old_k + keep_f[..., None] * (k_star - old_k)
            m_val = old_m + keep_f[..., None] * (m_star - old_m)
            bi = b_idx[:, None].expand_as(oldest)
            keys_new = keys_new.index_put((bi, oldest), k_val.to(keys_new.dtype))
            masks_new = masks_new.index_put((bi, oldest), m_val.to(masks_new.dtype))
            old_age = ages_new[bi, oldest]
            ages_new = ages_new.index_put((bi, oldest), old_age * (1.0 - keep_f))
            if ts_new is not None:
                t_now = bank.step_counter.float() + 1.0
                old_ts = ts_new[bi, oldest]
                new_ts = old_ts + keep_f * (t_now - old_ts)
                ts_new = ts_new.index_put((bi, oldest), new_ts.to(ts_new.dtype))

    bank.step_counter += 1
    return MemoryState(keys=keys_new, masks=masks_new, ages=ages_new, timestamps=ts_new)


def _apply_block_factor(U: torch.Tensor, factor: torch.Tensor, G: int) -> torch.Tensor:
    """U * repeat_interleave(factor) without materialising the D-wide mask."""
    B, T, D = U.shape
    bs = D // G
    return (U.view(B, T, G, bs) * factor.unsqueeze(-1)).view(B, T, D)


def _opt_block_forward(
    block: EIGRNBlock,
    x: torch.Tensor,
    h0: torch.Tensor,
    mem0: MemoryState,
    scan: str = "chunked",
    compute_aux: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, MemoryState, object]:
    """Exact-hoisted equivalent of EIGRNBlock.forward (all m5 flags supported).

    Differences (all mathematically equivalent except documented fp rounding):
      - memory phase loop does no recurrence work; recurrence is one global scan
        over (B,T,D) instead of S per-chunk scans;
      - read logits computed once with bmm (reference m5 path computes QK^T
        twice: once in _read_raw and once inside read_chunk);
      - gate fusion / STE masks over full (B,T,G), multiplied in reshaped
        (B,T,G,block_size) view instead of three repeat_interleave (B,T,D);
      - memory update vectorized and einsums merged; LRU scatter vectorized.
    """
    cfg = block.cfg
    B, T, D = x.shape
    C = block.chunk_size
    S = (T + C - 1) // C
    G = cfg.g_blocks
    d_k = cfg.d_k

    z = block.norm1(x)
    U = block.W_u(z)
    A = torch.sigmoid(block.W_a(z))
    Q = _rms_norm(block.W_q(z))
    K_in = _rms_norm(block.W_k(z))
    P_tok = torch.sigmoid(block.W_c(z))
    beta = torch.sigmoid(block.W_beta(z))

    mem = mem0
    P_mem_parts, P_s_parts, surp_parts = [], [], []
    cos_parts, conf_parts = [], []
    use_mem = block.use_memory

    if use_mem:
        bank = block.memory
        for s in range(S):
            c0, c1 = s * C, min((s + 1) * C, T)
            Q_s = Q[:, c0:c1]
            K_s = K_in[:, c0:c1]
            Pt_s = P_tok[:, c0:c1]
            beta_s = beta[:, c0:c1]
            logits_s = _opt_read_logits(Q_s, mem, bank)
            W_s = _opt_topr_weights(logits_s, bank)
            P_mem_s = torch.bmm(W_s, mem.masks)
            surprise_s = _opt_surprise(logits_s)
            P_s = beta_s * Pt_s + (1.0 - beta_s) * P_mem_s
            if compute_aux:
                K_matched = torch.bmm(W_s, mem.keys)
                cos_s = _cosine(Q_s, K_matched)
                conf_s = 1.0 - surprise_s
            else:
                cos_s = torch.zeros(B, c1 - c0, device=x.device, dtype=Q_s.dtype)
                conf_s = torch.zeros_like(cos_s)
            write_mask = Pt_s if block.coactivate else P_s
            mem = _opt_update_memory(bank, K_s, write_mask, W_s, surprise_s, mem)
            mem = mem.detach()
            P_mem_parts.append(P_mem_s)
            P_s_parts.append(P_s)
            surp_parts.append(surprise_s)
            cos_parts.append(cos_s)
            conf_parts.append(conf_s)
        P_mem = torch.cat(P_mem_parts, dim=1)
        P_s = torch.cat(P_s_parts, dim=1)
        surprise = torch.cat(surp_parts, dim=1)
        cos = torch.cat(cos_parts, dim=1)
        conf = torch.cat(conf_parts, dim=1)
    else:
        P_mem = torch.zeros_like(P_tok)
        P_s = beta * P_tok
        surprise = torch.ones(P_tok.shape[:2], device=x.device, dtype=P_tok.dtype)
        cos = torch.zeros(P_tok.shape[:2], device=x.device, dtype=P_tok.dtype)
        conf = torch.zeros_like(cos)

    tau = block.controller.tau
    if block.dense:
        m_eff = torch.ones_like(P_s)
        factor = torch.ones_like(P_s)
    elif block.coactivate and use_mem:
        m_eff = _ste(P_s, tau)  # for stats.sparsity only
        m_tok = _ste(P_tok, tau)
        m_mem = _ste(P_mem, tau)
        gain = (1.0 - surprise).clamp(0.0, 1.0).unsqueeze(-1)
        factor = m_tok + gain * m_mem
    else:
        m_eff = _ste(P_s, tau)
        factor = m_eff

    U_tilde = _apply_block_factor(U, factor, G)
    b = (1.0 - A) * U_tilde
    if scan == "chunked":
        H = chunked_scan(A, b, h0, chunk=64)
    elif scan == "fused_full":
        H = fused_scan(A, b, h0)
    else:
        H = parallel_scan(A, b, h0)
    h_last = H[:, -1]
    if not compute_aux and not use_mem:
        pass

    from stage9.models.eigrn import _BlockStats
    stats = _BlockStats(p_soft=P_s, m_eff=m_eff, cos=cos, conf=conf)

    y = x + H
    if block.grad_checkpointing and block.training:
        from torch.utils.checkpoint import checkpoint as _checkpoint
        y = y + _checkpoint(block._ffn, block.norm2(y), use_reentrant=False)
    else:
        y = y + block._ffn(block.norm2(y))
    return y, h_last, mem, stats


# =========================================================================== #
# 3. Verification + benchmarks
# =========================================================================== #
def _small_cfg(**kw) -> EIGRNConfig:
    base = dict(
        vocab_size=64, d_model=32, g_blocks=8, d_k=16, n_slots=16, top_r=2,
        n_layers=2, chunk_size=4,
        temporal_memory=True, read_threshold=0.5, write_topk=3,
        write_threshold=0.3, coactivate=True,
    )
    base.update(kw)
    return EIGRNConfig(**base)


def selftest(device: str = "cpu"):
    print(f"[selftest] device={device}")
    torch.manual_seed(0)
    # --- scan equivalence (small, CPU fallback path or GPU Triton) ----------
    if device == "cuda" and HAS_TRITON:
        B, T, D = 2, 137, 33
        a = torch.rand(B, T, D, device=device) * 0.9 + 0.05
        b = torch.randn(B, T, D, device=device)
        h0 = torch.randn(B, D, device=device)
        ref = parallel_scan(a, b, h0)
        got = chunked_scan(a, b, h0, chunk=32)
        print("  scan fwd max|diff| =", (ref - got).abs().max().item())
        assert torch.allclose(ref, got, atol=1e-4, rtol=1e-4)
        # backward
        aw = a.clone().requires_grad_(True); bw = b.clone().requires_grad_(True); hw = h0.clone().requires_grad_(True)
        av = a.clone().requires_grad_(True); bv = b.clone().requires_grad_(True); hv = h0.clone().requires_grad_(True)
        wr = torch.randn_like(ref)
        out_r = parallel_scan(aw, bw, hw)
        out_v = chunked_scan(av, bv, hv, chunk=32)
        gr = torch.autograd.grad(out_r, (aw, bw, hw), grad_outputs=wr)
        gv = torch.autograd.grad(out_v, (av, bv, hv), grad_outputs=wr)
        for name, x, yv in [("da", gr[0], gv[0]), ("db", gr[1], gv[1]), ("dh0", gr[2], gv[2])]:
            d = (x - yv).abs().max().item()
            print(f"  scan {name} max|diff| = {d:.3e}")
            assert d < 1e-3, name
    # --- block equivalence --------------------------------------------------
    torch.manual_seed(0)
    cfg = _small_cfg()
    block = EIGRNBlock(cfg).to(device)
    block.eval()
    B, T = 2, 13
    x = torch.randn(B, T, cfg.d_model, device=device)
    h0 = torch.randn(B, cfg.d_model, device=device)
    # same memory initial state for both paths
    torch.manual_seed(123)
    mem0 = block.memory.init_state(B, torch.device(device))
    block.memory.step_counter.zero_()
    y_ref, h_ref, mem_ref, st_ref = block(x, h0, mem0)
    torch.manual_seed(123)
    mem0b = block.memory.init_state(B, torch.device(device))
    block.memory.step_counter.zero_()
    y_opt, h_opt, mem_opt, st_opt = _opt_block_forward(block, x, h0, mem0b, scan="fused_full", compute_aux=True)
    print("  block y max|diff| =", (y_ref - y_opt).abs().max().item())
    print("  block h max|diff| =", (h_ref - h_opt).abs().max().item())
    print("  mem keys max|diff| =", (mem_ref.keys - mem_opt.keys).abs().max().item())
    print("  mem masks max|diff| =", (mem_ref.masks - mem_opt.masks).abs().max().item())
    print("  mem ages max|diff| =", (mem_ref.ages - mem_opt.ages).abs().max().item())
    print("  stats cos max|diff| =", (st_ref.cos - st_opt.cos).abs().max().item())
    assert torch.allclose(y_ref, y_opt, atol=2e-4, rtol=2e-4)
    assert torch.allclose(mem_ref.keys, mem_opt.keys, atol=2e-4, rtol=2e-4)
    assert torch.allclose(mem_ref.masks, mem_opt.masks, atol=2e-4, rtol=2e-4)
    print("[selftest] OK")


def _bench_time(fn, warmup=2, reps=5, cuda=True):
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
        evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for (s, e) in evs:
            s.record(); fn(); e.record()
        torch.cuda.synchronize()
        ts = [s.elapsed_time(e) for s, e in evs]
    else:
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2], min(ts)


def bench_scan(B=4, T=2048, D=768, chunk=256, reps=5):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for bench-scan")
    device = "cuda"
    torch.manual_seed(0)
    a = (torch.rand(B, T, D, device=device) * 0.9 + 0.05)
    b = torch.randn(B, T, D, device=device)
    h0 = torch.randn(B, D, device=device)
    w = torch.randn(B, T, D, device=device)

    def run_per_chunk():
        # exact current EIGRN pattern: S per-chunk fused_scan calls
        aa = a.clone().requires_grad_(True); bb = b.clone().requires_grad_(True); hh = h0.clone().requires_grad_(True)
        h = hh; outs = []
        S = (T + chunk - 1) // chunk
        for s in range(S):
            c0, c1 = s * chunk, min((s + 1) * chunk, T)
            H = fused_scan(aa[:, c0:c1], bb[:, c0:c1], h)
            h = H[:, -1]
            outs.append(H)
        out = torch.cat(outs, dim=1)
        loss = (out * w).sum()
        loss.backward()
        return out, (aa.grad, bb.grad, hh.grad)

    def run_full_fused():
        aa = a.clone().requires_grad_(True); bb = b.clone().requires_grad_(True); hh = h0.clone().requires_grad_(True)
        out = fused_scan(aa, bb, hh)
        loss = (out * w).sum(); loss.backward()
        return out, (aa.grad, bb.grad, hh.grad)

    def make_chunked(ch):
        def f():
            aa = a.clone().requires_grad_(True); bb = b.clone().requires_grad_(True); hh = h0.clone().requires_grad_(True)
            out = chunked_scan(aa, bb, hh, chunk=ch)
            loss = (out * w).sum(); loss.backward()
            return out, (aa.grad, bb.grad, hh.grad)
        return f

    results = {}
    ref_out, ref_grads = run_full_fused()
    for name, fn in [
        ("per_chunk_scan(C=%d)" % chunk, run_per_chunk),
        ("full_fused_scan", run_full_fused),
        ("chunked_triton(C=64)", make_chunked(64)),
        ("chunked_triton(C=128)", make_chunked(128)),
    ]:
        out, grads = fn()
        # compare to full_fused reference for sanity
        max_dy = (out - ref_out).abs().max().item()
        max_da = max((g - gr).abs().max().item() for g, gr in zip(grads, ref_grads))
        med, mn = _bench_time(fn, warmup=1, reps=reps)
        results[name] = (med, mn, max_dy, max_da)
        print(f"  {name:26s} fwd+bwd median={med:8.2f} ms min={mn:8.2f} ms  max|dy|={max_dy:.2e} max|dg|={max_da:.2e}")
    # report tokens/s and relative speedup
    base_ms = results["per_chunk_scan(C=%d)" % chunk][0]
    for name, (med, mn, *_ ) in results.items():
        print(f"    {name:26s} speedup vs per-chunk = {base_ms/med:5.2f}x  ({B*T/(med/1e3):12,.0f} tok/s)")
    return results


def make_m5_block(chunk_size=256, d_model=768, g_blocks=64, d_k=64, n_slots=128,
                  top_r=4, layers=1) -> EIGRNBlock:
    cfg = EIGRNConfig(
        vocab_size=256, d_model=d_model, n_layers=layers, g_blocks=g_blocks,
        d_k=d_k, n_slots=n_slots, top_r=top_r, chunk_size=chunk_size,
        use_memory=True, temporal_memory=True, read_threshold=0.5,
        write_topk=3, write_threshold=0.3, coactivate=True,
    )
    return EIGRNBlock(cfg)


def bench_memory(B=2, T=2048, chunk_size=256, reps=5, compute_aux=True, device="cuda"):
    torch.manual_seed(0)
    block = make_m5_block(chunk_size=chunk_size).to(device)
    block.train()
    x = torch.randn(B, T, block.d_model, device=device)
    h0 = torch.randn(B, block.d_model, device=device)

    def init_mem():
        torch.manual_seed(7)
        block.memory.step_counter.zero_()
        return block.memory.init_state(B, torch.device(device))

    def run_ref():
        xin = x.clone().requires_grad_(True)
        mem = init_mem()
        y, h, m, st = block(xin, h0, mem)
        loss = y.square().sum() + st.p_soft.square().sum() * 0.01
        loss.backward()
        return y.detach(), xin.grad.detach()

    def run_opt(scan="chunked"):
        xin = x.clone().requires_grad_(True)
        mem = init_mem()
        y, h, m, st = _opt_block_forward(block, xin, h0, mem, scan=scan, compute_aux=compute_aux)
        loss = y.square().sum() + st.p_soft.square().sum() * 0.01
        loss.backward()
        return y.detach(), xin.grad.detach()

    block.zero_grad(set_to_none=True)
    y_ref, gx_ref = run_ref()
    block.zero_grad(set_to_none=True)
    y_opt, gx_opt = run_opt("chunked")
    block.zero_grad(set_to_none=True)
    y_fused, gx_fused = run_opt("fused_full")
    print(f"  [memory+block B={B} T={T} C={chunk_size} aux={compute_aux}]")
    print(f"    y  max|diff| opt={float((y_ref-y_opt).abs().max()):.2e} fused={float((y_ref-y_fused).abs().max()):.2e}")
    print(f"    gx max|diff| opt={float((gx_ref-gx_opt).abs().max()):.2e} fused={float((gx_ref-gx_fused).abs().max()):.2e}")

    out = {}
    for name, fn in [
        ("reference block", run_ref),
        ("opt block (chunked scan)", run_opt),
        ("opt block (fused_scan full)", lambda: run_opt("fused_full")),
    ]:
        med, mn = _bench_time(fn, warmup=1, reps=reps)
        out[name] = med
        print(f"    {name:30s} fwd+bwd median={med:8.2f} ms min={mn:8.2f} ms")
    base = out["reference block"]
    for name, med in out.items():
        print(f"    {name:30s} speedup={base/med:5.2f}x  {B*T/(med/1e3):12,.0f} tok/s")
    return out


def bench_full(B=1, T=1024, n_layers=16, steps=3, device="cuda"):
    """End-to-end m5 forward+backward: reference vs opt block monkeypatch."""
    torch.manual_seed(0)
    cfg = EIGRNConfig(
        vocab_size=16384, d_model=768, n_layers=n_layers, g_blocks=64, d_k=64,
        n_slots=128, top_r=4, chunk_size=256, use_memory=True,
        temporal_memory=True, read_threshold=0.5, write_topk=3,
        write_threshold=0.3, coactivate=True,
    )
    model = EIGRN(cfg).to(device).train()
    ids = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    tgt = torch.randint(0, cfg.vocab_size, (B, T), device=device)

    def reset_counter():
        for b in model.blocks:
            b.memory.step_counter.zero_()

    def fwd_bwd():
        reset_counter()
        model.zero_grad(set_to_none=True)
        # seed RNG identically per call so reference / opt see the same random
        # initial slot keys (init_state uses torch.randn on each forward)
        torch.manual_seed(12345)
        logits, aux = model.forward_train(ids, tgt)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        loss.backward()
        return float(loss.detach())

    # reference
    for _ in range(1):
        loss_ref = fwd_bwd()
    if device == "cuda":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            fwd_bwd()
        torch.cuda.synchronize()
        dt_ref = (time.perf_counter() - t0) / steps
    print(f"  full m5 ref  L={n_layers} B={B} T={T}: {dt_ref*1e3:.1f} ms fwd+bwd  {B*T/dt_ref:,.0f} tok/s")

    # monkeypatch blocks to opt forward
    orig_forwards = []
    for b in model.blocks:
        orig_forwards.append(b.forward)
        b.forward = types.MethodType(
            lambda self, x, h0, mem0: _opt_block_forward(self, x, h0, mem0, scan="chunked", compute_aux=True),
            b,
        )
    loss_opt = fwd_bwd()
    for b, f in zip(model.blocks, orig_forwards):
        b.forward = f
    if device == "cuda":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            fwd_bwd()
        torch.cuda.synchronize()
        dt_ref_again = (time.perf_counter() - t0) / steps
    print(f"  (reference recheck {dt_ref_again*1e3:.1f} ms)")

    # time opt
    for b in model.blocks:
        b.forward = types.MethodType(
            lambda self, x, h0, mem0: _opt_block_forward(self, x, h0, mem0, scan="chunked", compute_aux=True),
            b,
        )
    for _ in range(1):
        loss_opt2 = fwd_bwd()
    if device == "cuda":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            fwd_bwd()
        torch.cuda.synchronize()
        dt_opt = (time.perf_counter() - t0) / steps
    for b, f in zip(model.blocks, orig_forwards):
        b.forward = f
    print(f"  full m5 opt  L={n_layers} B={B} T={T}: {dt_opt*1e3:.1f} ms fwd+bwd  {B*T/dt_opt:,.0f} tok/s  speedup={dt_ref/dt_opt:.2f}x  loss diff={abs(loss_ref-loss_opt2):.3e}")
    return dt_ref, dt_opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench-scan", action="store_true")
    ap.add_argument("--bench-memory", action="store_true")
    ap.add_argument("--bench-full", action="store_true")
    ap.add_argument("--bench-all", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()
    do_all = args.bench_all
    if args.selftest or not any([args.bench_scan, args.bench_memory, args.bench_full, do_all]):
        selftest(args.device)
    if args.bench_scan or do_all:
        print("\n=== scan benchmark ===")
        bench_scan(B=args.B, T=args.T, D=768, chunk=args.chunk)
    if args.bench_memory or do_all:
        print("\n=== block (memory m5) benchmark ===")
        bench_memory(B=2, T=args.T, chunk_size=args.chunk, compute_aux=True)
        bench_memory(B=2, T=args.T, chunk_size=args.chunk, compute_aux=False)
    if args.bench_full or do_all:
        print("\n=== full model benchmark ===")
        bench_full(B=args.B if args.B != 4 else 1, T=args.T if args.T != 2048 else 1024,
                   n_layers=16, steps=3)


if __name__ == "__main__":
    main()
