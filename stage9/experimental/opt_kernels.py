"""Prototype fused Triton kernels for EIGRN-Human (m5) Stage 9.

Self-contained, *out-of-tree* prototype (does not import or modify stage9/src
except for optional equivalence tests in ``__main__``):

1. ``fused_read_m5`` — one Triton kernel per chunk computing
   ``logits = Q K^T / sqrt(d_k) - lambda_age*age + time_score``,
   thresholded / top-r-free graded softmax ``W`` and ``surprise``.
   Custom autograd backward fuses the softmax/surprise Jacobian and ``dQ``.

2. ``fused_write_m5`` — forward-only (memory state is detached every chunk, so
   the write graph is dead in autograd).  Two Triton kernels replace the
   decay / reinforcement einsums / RMSNorm / LRU scatter chain:
     * ``_write_contract_kernel`` computes ``dM``, ``dK``, ``w_slot`` and hit-
       reset ages in one matmul launch.
     * ``_write_update_kernel`` fuses decay, clamp, RMS-norm, age reset,
       top-k novelty insertion and timestamping into one elementwise launch.
   Two tiny 1-D ``torch.topk`` calls select surprise candidates and LRU slots.

3. ``fused_scan_triton`` — parallel linear recurrence with a Triton forward
   *and* a Triton backward (reverse suffix scan) kernel.  Replaces the
   reference backward's PyTorch Hillis–Steele O(log T) unrolled scan
   (which emits ~100 kernels/call and is the single largest training
   bottleneck in m5).

4. ``temporal_score_fast`` — rewrite of the temporal ``phi(log1p(dt))`` MLP
   (currently two tiny K=1 ``Linear`` GEMMs on a 4 D tensor) as a broadcast
   elementwise expression (autograd-friendly, compile-friendly).

5. ``coactivate_gate_fast`` — reshape-based m5 co-activation gate that avoids
   materialising three ``(B,C,D)`` repeated masks per chunk.

GPU tests / benchmarks::

    python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
        env PYTHONPATH=stage9/src eigrn/.venv/bin/python \
        stage9/ideas/perf_kernels_proto.py --test --bench

The Triton kernels fall back to exact PyTorch implementations on CPU.
"""

from __future__ import annotations

import argparse
import time
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:  # Triton is optional (CPU-only environments)
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False

_EPS = 1e-6


def _autocast_bf16(device: torch.device) -> bool:
    """True when PyTorch bf16 autocast is active for ``device``.

    The reference model's matmuls/einsums are autocast-eligible: even fp32
    operands are cast to bf16 inside the op, so fused kernels must emulate the
    bf16 operand rounding + bf16 output rounding whenever autocast is active.
    """
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    try:
        return bool(
            torch.is_autocast_enabled(dev_type)
            and torch.get_autocast_dtype(dev_type) == torch.bfloat16
        )
    except Exception:  # pragma: no cover - very old/new torch API mismatch
        return bool(torch.is_autocast_enabled())


# =========================================================================== #
# 1. Fused m5 read: logits + thresholded softmax + surprise (fwd + Triton bwd)
# =========================================================================== #
if _HAS_TRITON:

    @triton.jit
    def _m5_read_fwd_kernel(
        q_ptr,          # (B, C, dk)
        k_ptr,          # (B, N, dk)
        age_ptr,        # (B, N)
        tscore_ptr,     # (B, N)  temporal phi score (precomputed; broadcast over C)
        w_ptr,          # (B, C, N) out
        surp_ptr,       # (B, C) out
        logits_ptr,     # (B, C, N) saved fp32
        rowmax_ptr,     # (B, C) saved
        sumexp_ptr,     # (B, C) saved
        anykept_ptr,    # (B, C) int8 saved
        B, C, N,
        d_k: tl.constexpr,
        sqrt_dk,
        lambda_age,
        threshold_ptr,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BF16: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        m_c = offs_c < C
        m_n = offs_n < N
        m_k = offs_k < d_k

        # Q tile (BC, BK), K tile (BK, BN) -> logits (BC, BN)
        q_ptrs = (q_ptr + pid_b * C * d_k
                  + offs_c[:, None] * d_k + offs_k[None, :])
        q_tile = tl.load(q_ptrs, mask=m_c[:, None] & m_k[None, :], other=0.0)

        k_ptrs = (k_ptr + pid_b * N * d_k
                  + offs_n[None, :] * d_k + offs_k[:, None])
        k_tile = tl.load(k_ptrs, mask=m_n[None, :] & m_k[:, None], other=0.0)

        if BF16:
            # Match torch.einsum under autocast: bf16 operands -> fp32 accum
            # -> bf16 output, then bf16 division by sqrt(d_k).
            sim = tl.dot(q_tile.to(tl.bfloat16), k_tile.to(tl.bfloat16))
            sim = sim.to(tl.bfloat16).to(tl.float32)
            sim = (sim / sqrt_dk).to(tl.bfloat16).to(tl.float32)
        else:
            sim = tl.dot(q_tile.to(tl.float32), k_tile.to(tl.float32), input_precision="ieee") / sqrt_dk
        logits = sim

        age_pen = tl.load(age_ptr + pid_b * N + offs_n, mask=m_n, other=0.0).to(tl.float32)
        tscore = tl.load(tscore_ptr + pid_b * N + offs_n, mask=m_n, other=0.0).to(tl.float32)
        # age_ptr holds pre-scaled lambda_age * ages (computed in PyTorch) so
        # the subtraction/add round separately like the reference ops (avoids
        # Triton fusing the multiply into an FMA and changing fp32 rounding).
        logits = logits - age_pen[None, :] + tscore[None, :]

        NEG_INF = -1.0e30
        valid = m_n[None, :]
        logits_m = tl.where(valid, logits, NEG_INF)

        # Raw surprise = 1 - max softmax(logits) = 1 - 1 / sum_n exp(l_n - max)
        row_max = tl.max(logits_m, axis=1)
        p_unnorm = tl.exp(logits_m - row_max[:, None])
        sum_exp = tl.sum(p_unnorm, axis=1)  # (BC,)
        lse = row_max + tl.log(sum_exp)
        surprise = 1.0 - tl.exp(row_max - lse)

        # Thresholded read softmax: keep logits >= threshold; if none keep,
        # reference softmax(0) -> uniform 1/N.
        theta = tl.load(threshold_ptr).to(tl.float32)
        kept = valid & (logits >= theta)
        kept_f = kept.to(tl.float32)
        kept_max = tl.max(tl.where(kept, logits, NEG_INF), axis=1)
        any_kept = tl.sum(kept_f, axis=1) > 0.0
        kept_max_safe = tl.where(any_kept, kept_max, 0.0)
        w_unnorm = tl.where(kept, tl.exp(logits - kept_max_safe[:, None]), 0.0)
        w_sum = tl.sum(w_unnorm, axis=1)
        w_kept = w_unnorm / tl.where(w_sum > 0.0, w_sum, 1.0)[:, None]
        uniform = 1.0 / N
        w_uniform = tl.where(valid, uniform, 0.0)
        W = tl.where(any_kept[:, None], w_kept, w_uniform)

        out_w_ptrs = (w_ptr + pid_b * C * N
                      + offs_c[:, None] * N + offs_n[None, :])
        out_mask = m_c[:, None] & m_n[None, :]
        tl.store(out_w_ptrs, W, mask=out_mask)
        tl.store(logits_ptr + pid_b * C * N + offs_c[:, None] * N + offs_n[None, :],
                 logits, mask=out_mask)
        tl.store(surp_ptr + pid_b * C + offs_c, surprise, mask=m_c)
        tl.store(rowmax_ptr + pid_b * C + offs_c, row_max, mask=m_c)
        tl.store(sumexp_ptr + pid_b * C + offs_c, sum_exp, mask=m_c)
        tl.store(anykept_ptr + pid_b * C + offs_c, any_kept.to(tl.int8), mask=m_c)


    @triton.jit
    def _m5_read_bwd_kernel(
        k_ptr,          # (B, N, dk)
        logits_ptr,     # (B, C, N)
        w_ptr,          # (B, C, N)
        rowmax_ptr,     # (B, C)
        sumexp_ptr,     # (B, C)
        anykept_ptr,    # (B, C)
        gw_ptr,         # (B, C, N)  dL/dW
        gs_ptr,         # (B, C)     dL/dsurprise
        gq_ptr,         # (B, C, dk) out
        gt_ptr,         # (B, N)     out (atomic accumulate)
        gth_ptr,        # (B, grid_c) partial dL/dthreshold out
        B, C, N,
        d_k: tl.constexpr,
        sqrt_dk,
        threshold_ptr,
        ste_temp,
        grid_c,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BF16: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_c = offs_c < C
        m_n = offs_n < N
        m_k = offs_k < d_k

        in_mask = m_c[:, None] & m_n[None, :]
        logits = tl.load(logits_ptr + pid_b * C * N + offs_c[:, None] * N + offs_n[None, :],
                         mask=in_mask, other=-1.0e30).to(tl.float32)
        W = tl.load(w_ptr + pid_b * C * N + offs_c[:, None] * N + offs_n[None, :],
                    mask=in_mask, other=0.0).to(tl.float32)
        gW = tl.load(gw_ptr + pid_b * C * N + offs_c[:, None] * N + offs_n[None, :],
                     mask=in_mask, other=0.0).to(tl.float32)
        gS = tl.load(gs_ptr + pid_b * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        row_max = tl.load(rowmax_ptr + pid_b * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        sum_exp = tl.load(sumexp_ptr + pid_b * C + offs_c, mask=m_c, other=1.0).to(tl.float32)
        any_kept = tl.load(anykept_ptr + pid_b * C + offs_c, mask=m_c, other=0).to(tl.int32) > 0

        valid = m_n[None, :]
        theta = tl.load(threshold_ptr).to(tl.float32)
        kept = valid & (logits >= theta)

        # --- thresholded-softmax Jacobian ---
        dot_gW_W = tl.sum(gW * W, axis=1)  # (BC,)
        gW_part = tl.where(kept, W * (gW - dot_gW_W[:, None]), 0.0)
        gW_part = tl.where(any_kept[:, None], gW_part, 0.0)

        # --- surprise = 1 - pmax, pmax = exp(rowmax - lse) ---
        lse = row_max + tl.log(sum_exp)
        p_raw = tl.exp(logits - lse[:, None])
        pmax = tl.exp(row_max - lse)
        is_max = (logits == row_max[:, None]).to(tl.float32)
        # d surprise / d logit_i = pmax * (p_raw_i - 1[i == argmax])
        gS_part = gS[:, None] * pmax[:, None] * (p_raw - is_max)
        gS_part = tl.where(valid, gS_part, 0.0)

        g_logits = gW_part + gS_part

        # grad_q = g_logits @ K / sqrt(dk)
        k_ptrs = (k_ptr + pid_b * N * d_k
                  + offs_n[:, None] * d_k + offs_k[None, :])
        k_tile = tl.load(k_ptrs, mask=m_n[:, None] & m_k[None, :], other=0.0)
        if BF16:
            # Reference autograd casts the logits grad to bf16 at the fp32
            # slot-bias add, divides by sqrt(dk) in bf16, then bf16 matmul
            # whose output is bf16-rounded (then cast back to fp32 for q).
            g_sim = g_logits.to(tl.bfloat16).to(tl.float32)
            g_sim = (g_sim / sqrt_dk).to(tl.bfloat16)
            gq = tl.dot(g_sim, k_tile.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)
        else:
            gq = tl.dot(g_logits.to(tl.float32), k_tile.to(tl.float32), input_precision="ieee") / sqrt_dk
        tl.store(gq_ptr + pid_b * C * d_k + offs_c[:, None] * d_k + offs_k[None, :],
                 gq, mask=m_c[:, None] & m_k[None, :])

        # grad_time_score[b, n] = sum_c g_logits[b, c, n]
        gt = tl.sum(tl.where(valid, g_logits, 0.0), axis=0)  # (BN,)
        tl.atomic_add(gt_ptr + pid_b * N + offs_n, gt, mask=m_n)

        # --- straight-through threshold gradient ------------------------- #
        # Surrogate: W_s = softmax(L_det + logsigmoid((L_det - theta)/T)),
        # dW_s/dtheta = W_s * (a - <a>_Ws), a = -(1/T)*(1 - sigmoid(.)/).
        # dL/dtheta = sum_{b,c,n} gW * dW_s/dtheta.
        valid2 = m_c[:, None] & m_n[None, :]
        la = (logits - theta) / ste_temp
        # stable log_sigmoid(la)
        logs = tl.where(
            la >= 0.0,
            -tl.log(1.0 + tl.exp(-la)),
            la - tl.log(1.0 + tl.exp(la)),
        )
        score_s = tl.where(valid2, logits + logs, -1.0e30)
        mx_s = tl.max(score_s, axis=1)
        ws_un = tl.exp(score_s - mx_s[:, None])
        ws_den = tl.sum(ws_un, axis=1)
        Ws = ws_un / tl.where(ws_den > 0.0, ws_den, 1.0)[:, None]
        # sigmoid(la) (stable: exp overflow -> inf -> 1/inf = 0)
        sig = 1.0 / (1.0 + tl.exp(-la))
        a = -((1.0 - sig) / ste_temp)
        a = tl.where(valid2, a, 0.0)
        dot_g = tl.sum(gW * Ws, axis=1)
        dth_rows = tl.sum(Ws * (gW - dot_g[:, None]) * a, axis=1)
        dth_local = tl.sum(dth_rows, axis=0)
        tl.store(
            gth_ptr + pid_b * grid_c + pid_c,
            dth_local,
        )


    class _FusedReadM5Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, keys, ages, time_score, threshold, lambda_age, threshold_temp, bf16):
            B, C, dk = q.shape
            N = keys.shape[1]
            q = q.contiguous()
            keys = keys.contiguous()
            # Pre-scale ages in PyTorch (matches reference age_penalty rounding).
            ages = (ages * float(lambda_age)).contiguous()
            time_score = time_score.contiguous()
            threshold = threshold.contiguous()

            W = torch.empty((B, C, N), device=q.device, dtype=torch.float32)
            surprise = torch.empty((B, C), device=q.device, dtype=torch.float32)
            logits = torch.empty((B, C, N), device=q.device, dtype=torch.float32)
            row_max = torch.empty((B, C), device=q.device, dtype=torch.float32)
            sum_exp = torch.empty((B, C), device=q.device, dtype=torch.float32)
            any_kept = torch.empty((B, C), device=q.device, dtype=torch.int8)

            BLOCK_C = 16
            BLOCK_N = triton.next_power_of_2(N)
            BLOCK_K = max(16, triton.next_power_of_2(dk))
            grid = (B, triton.cdiv(C, BLOCK_C))
            bf16 = bool(bf16) or (q.dtype == torch.bfloat16) or (keys.dtype == torch.bfloat16)
            _m5_read_fwd_kernel[grid](
                q, keys, ages, time_score, W, surprise, logits, row_max, sum_exp, any_kept,
                B, C, N, dk,
                float(dk ** 0.5), float(lambda_age), threshold,
                BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                BF16=bf16,
                num_warps=4,
            )
            ctx.save_for_backward(keys, logits, W, row_max, sum_exp, any_kept, threshold)
            ctx.dk = dk
            ctx.threshold_temp = float(threshold_temp)
            ctx.q_dtype = q.dtype
            ctx.ts_dtype = time_score.dtype
            ctx.bf16 = bf16
            return W, surprise

        @staticmethod
        def backward(ctx, grad_W, grad_surprise):
            keys, logits, W, row_max, sum_exp, any_kept, threshold = ctx.saved_tensors
            B, C, N = logits.shape
            dk = ctx.dk
            if grad_W is None:
                grad_W = torch.zeros_like(W)
            if grad_surprise is None:
                grad_surprise = torch.zeros((B, C), device=logits.device, dtype=torch.float32)
            grad_W = grad_W.contiguous()
            grad_surprise = grad_surprise.contiguous()

            gq = torch.empty((B, C, dk), device=logits.device, dtype=torch.float32)
            gt = torch.zeros((B, N), device=logits.device, dtype=torch.float32)

            BLOCK_C = 16
            BLOCK_N = triton.next_power_of_2(N)
            BLOCK_K = max(16, triton.next_power_of_2(dk))
            grid_c = triton.cdiv(C, BLOCK_C)
            grid = (B, grid_c)
            dtheta_partial = torch.zeros(
                (B, grid_c), device=logits.device, dtype=torch.float32
            )
            _m5_read_bwd_kernel[grid](
                keys, logits, W, row_max, sum_exp, any_kept,
                grad_W, grad_surprise, gq, gt, dtheta_partial,
                B, C, N, dk,
                float(dk ** 0.5), threshold, ctx.threshold_temp, grid_c,
                BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                BF16=ctx.bf16,
                num_warps=4,
            )
            dtheta = dtheta_partial.sum().to(
                device=threshold.device, dtype=threshold.dtype
            )
            return (
                gq.to(ctx.q_dtype), None, None, gt.to(ctx.ts_dtype),
                dtheta, None, None, None,
            )


    @triton.jit
    def _m5_logits_fwd_kernel(
        q_ptr, k_ptr, age_ptr, tscore_ptr, out_ptr,
        B, C, N,
        d_k: tl.constexpr,
        sqrt_dk,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BF16: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_c = offs_c < C
        m_n = offs_n < N
        m_k = offs_k < d_k
        q_ptrs = (q_ptr + pid_b * C * d_k
                  + offs_c[:, None] * d_k + offs_k[None, :])
        q_tile = tl.load(q_ptrs, mask=m_c[:, None] & m_k[None, :], other=0.0)
        k_ptrs = (k_ptr + pid_b * N * d_k
                  + offs_n[None, :] * d_k + offs_k[:, None])
        k_tile = tl.load(k_ptrs, mask=m_n[None, :] & m_k[:, None], other=0.0)
        if BF16:
            sim = tl.dot(q_tile.to(tl.bfloat16), k_tile.to(tl.bfloat16))
            sim = sim.to(tl.bfloat16).to(tl.float32)
            sim = (sim / sqrt_dk).to(tl.bfloat16).to(tl.float32)
        else:
            sim = tl.dot(q_tile.to(tl.float32), k_tile.to(tl.float32), input_precision="ieee") / sqrt_dk
        age_pen = tl.load(age_ptr + pid_b * N + offs_n, mask=m_n, other=0.0).to(tl.float32)
        tscore = tl.load(tscore_ptr + pid_b * N + offs_n, mask=m_n, other=0.0).to(tl.float32)
        logits = sim - age_pen[None, :] + tscore[None, :]
        tl.store(out_ptr + pid_b * C * N + offs_c[:, None] * N + offs_n[None, :],
                 logits, mask=m_c[:, None] & m_n[None, :])

    @triton.jit
    def _m5_logits_bwd_kernel(
        k_ptr, gl_ptr, gq_ptr,
        B, C, N,
        d_k: tl.constexpr,
        sqrt_dk,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BF16: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        m_c = offs_c < C
        m_n = offs_n < N
        m_k = offs_k < d_k
        in_mask = m_c[:, None] & m_n[None, :]
        gl = tl.load(gl_ptr + pid_b * C * N + offs_c[:, None] * N + offs_n[None, :],
                     mask=in_mask, other=0.0).to(tl.float32)
        k_ptrs = (k_ptr + pid_b * N * d_k
                  + offs_n[:, None] * d_k + offs_k[None, :])
        k_tile = tl.load(k_ptrs, mask=m_n[:, None] & m_k[None, :], other=0.0)
        if BF16:
            g_sim = gl.to(tl.bfloat16).to(tl.float32)
            g_sim = (g_sim / sqrt_dk).to(tl.bfloat16)
            gq = tl.dot(g_sim, k_tile.to(tl.bfloat16)).to(tl.bfloat16).to(tl.float32)
        else:
            gq = tl.dot(gl.to(tl.float32), k_tile.to(tl.float32), input_precision="ieee") / sqrt_dk
        tl.store(gq_ptr + pid_b * C * d_k + offs_c[:, None] * d_k + offs_k[None, :],
                 gq, mask=m_c[:, None] & m_k[None, :])

    class _FusedLogitsM5Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, keys, ages, time_score, lambda_age, bf16):
            B, C, dk = q.shape
            N = keys.shape[1]
            q = q.contiguous()
            keys = keys.contiguous()
            age_scaled = (ages * float(lambda_age)).to(torch.float32).contiguous()
            time_score = time_score.contiguous()
            bf16 = bool(bf16) or q.dtype == torch.bfloat16 or keys.dtype == torch.bfloat16
            logits = torch.empty((B, C, N), device=q.device, dtype=torch.float32)
            BLOCK_C = 16
            BLOCK_N = triton.next_power_of_2(N)
            BLOCK_K = max(16, triton.next_power_of_2(dk))
            grid = (B, triton.cdiv(C, BLOCK_C))
            _m5_logits_fwd_kernel[grid](
                q, keys, age_scaled, time_score, logits,
                B, C, N, dk, float(dk ** 0.5),
                BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                BF16=bf16, num_warps=4,
            )
            ctx.save_for_backward(keys)
            ctx.dk = dk
            ctx.q_dtype = q.dtype
            ctx.ts_dtype = time_score.dtype
            ctx.bf16 = bf16
            ctx.sqrt_dk = float(dk ** 0.5)
            return logits

        @staticmethod
        def backward(ctx, grad_logits):
            (keys,) = ctx.saved_tensors
            grad_logits = grad_logits.contiguous()
            if ctx.bf16:
                # Match reference einsum-autograd rounding exactly and use
                # PyTorch's own bf16 bmm (same cuBLAS reduction order as the
                # reference backward; a Triton tl.dot differed by ~1 fp32 ulp
                # which flipped rare bf16 gradient roundings and accumulated
                # during training).
                g_sim = (grad_logits.to(torch.bfloat16) / ctx.sqrt_dk)
                gq = torch.bmm(g_sim, keys.to(torch.bfloat16))
            else:
                gq = torch.bmm(grad_logits, keys) / ctx.sqrt_dk
            gt = grad_logits.sum(dim=1).to(ctx.ts_dtype)
            return gq.to(ctx.q_dtype), None, None, gt, None, None

else:  # pragma: no cover
    _FusedLogitsM5Function = None  # type: ignore


def _threshold_weights(
    logits: torch.Tensor,
    threshold,
    ste_temp: float = 0.1,
    use_ste: bool = False,
) -> torch.Tensor:
    """CPU/reference equivalent of the kernel's thresholded softmax (+ STE)."""
    masked = torch.where(
        logits >= threshold, logits, torch.full_like(logits, float("-inf"))
    )
    any_on = masked.isfinite().any(dim=-1, keepdim=True)
    safe = torch.where(any_on, masked, torch.zeros_like(masked))
    W_hard = torch.softmax(safe, dim=-1)
    if use_ste:
        L = logits.detach()
        log_s = torch.nn.functional.logsigmoid((L - threshold) / ste_temp)
        W_s = torch.softmax(L + log_s, dim=-1)
        return W_hard + (W_s - W_s.detach())
    return W_hard


def fused_read_m5(
    q: torch.Tensor,
    keys: torch.Tensor,
    ages: torch.Tensor,
    time_score: torch.Tensor,
    *,
    threshold: float | torch.Tensor = 0.5,
    lambda_age: float = 1e-3,
    threshold_temp: float = 0.1,
    time_score_w: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused m5 read logits + thresholded softmax + surprise.

    Returns ``(W, surprise)`` with shapes ``(B,C,N)`` and ``(B,C)``.
    Differentiable w.r.t. ``q``, ``time_score`` and (when ``threshold`` is a
    tensor) the threshold scalar via the straight-through surrogate.
    """
    if not _HAS_TRITON or not q.is_cuda:
        dk = q.shape[-1]
        def _logits(ts):
            lg = torch.einsum("bcd,bnd->bcn", q.float(), keys.float()) / (dk ** 0.5)
            return lg - lambda_age * ages[:, None, :].float() + ts[:, None, :].float()
        logits_s = _logits(time_score)
        logits_w = logits_s if time_score_w is None else _logits(time_score_w)
        use_ste = (
            torch.is_tensor(threshold)
            and threshold.requires_grad
            and torch.is_grad_enabled()
        )
        W = _threshold_weights(logits_w, threshold, threshold_temp, use_ste=use_ste)
        m = logits_s.max(dim=-1).values
        lse = torch.logsumexp(logits_s, dim=-1)
        surprise = 1.0 - torch.exp(m - lse)
        return W, surprise
    if not torch.is_tensor(threshold):
        threshold = torch.tensor(float(threshold), device=q.device, dtype=torch.float32)
    elif threshold.device != q.device:
        threshold = threshold.to(q.device)
    ac_bf16 = _autocast_bf16(q.device)
    logits_s = _FusedLogitsM5Function.apply(
        q, keys, ages, time_score, float(lambda_age), ac_bf16,
    )
    if time_score_w is None:
        logits_w = logits_s
    else:
        logits_w = _FusedLogitsM5Function.apply(
            q, keys, ages, time_score_w, float(lambda_age), ac_bf16,
        )
    # Compute thresholded softmax (with optional STE) and surprise in PyTorch
    # using the exact same operations as the reference.  W comes from the
    # second logits path (like reference read_chunk) and surprise from the
    # first, keeping both forward values and backward rounding identical.
    threshold_spec = threshold
    use_ste = (
        torch.is_tensor(threshold)
        and torch.is_grad_enabled()
        and threshold.requires_grad
    )
    if use_ste:
        masked = torch.where(
            logits_w >= threshold_spec,
            logits_w,
            torch.full_like(logits_w, float("-inf")),
        )
        any_on = masked.isfinite().any(dim=-1, keepdim=True)
        safe = torch.where(any_on, masked, torch.zeros_like(masked))
        W_hard = torch.softmax(safe, dim=-1)
        L = logits_w.detach()
        log_s = F.logsigmoid((L - threshold_spec) / threshold_temp)
        W_s = torch.softmax(L + log_s, dim=-1)
        W = W_hard + (W_s - W_s.detach())
    else:
        if torch.is_tensor(threshold_spec):
            thr = threshold_spec.detach()
        else:
            thr = float(threshold_spec)
        masked = torch.where(
            logits_w >= thr, logits_w, torch.full_like(logits_w, float("-inf"))
        )
        any_on = masked.isfinite().any(dim=-1, keepdim=True)
        safe = torch.where(any_on, masked, torch.zeros_like(masked))
        W = torch.softmax(safe, dim=-1)
    m = logits_s.max(dim=-1).values
    lse = torch.logsumexp(logits_s, dim=-1)
    surprise = 1.0 - torch.exp(m - lse)
    return W, surprise


# =========================================================================== #
# 2. Fused m5 write (forward-only: state is detached by the model every chunk)
# =========================================================================== #
if _HAS_TRITON:

    @triton.jit
    def _write_contract_kernel(
        w_ptr,          # (B, C, N)
        wmask_ptr,      # (B, C, G)   write_mask (P_tok under coactivate)
        kin_ptr,        # (B, C, dk)
        surp_ptr,       # (B, C)
        ages_ptr,       # (B, N)
        dm_ptr,         # (B, N, G) out
        dk_ptr,         # (B, N, dk) out
        wslot_ptr,      # (B, N) out
        agehit_ptr,     # (B, N) out
        B, N, C_float,
        C: tl.constexpr,
        g_blocks: tl.constexpr,
        d_k: tl.constexpr,
        eps_hit,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BF16: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_g = tl.arange(0, BLOCK_G)
        offs_k = tl.arange(0, BLOCK_K)
        m_n = offs_n < N
        m_g = offs_g < g_blocks
        m_k = offs_k < d_k

        acc_dm = tl.zeros((BLOCK_N, BLOCK_G), dtype=tl.float32)
        acc_dk = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        acc_ws = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for c0 in tl.static_range(0, C, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            m_c = offs_c < C
            # W tile transposed -> (BN, BC)
            w_tile = tl.load(
                w_ptr + pid_b * C * N + offs_c[None, :] * N + offs_n[:, None],
                mask=m_n[:, None] & m_c[None, :], other=0.0,
            ).to(tl.float32)
            reinf = tl.load(surp_ptr + pid_b * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
            reinf = tl.minimum(tl.maximum(1.0 - reinf, 0.0), 1.0)

            m_raw = tl.load(
                wmask_ptr + (pid_b * C + offs_c[:, None]) * g_blocks + offs_g[None, :],
                mask=m_c[:, None] & m_g[None, :], other=0.0,
            ).to(tl.float32)

            k_raw = tl.load(
                kin_ptr + (pid_b * C + offs_c[:, None]) * d_k + offs_k[None, :],
                mask=m_c[:, None] & m_k[None, :], other=0.0,
            ).to(tl.float32)

            if BF16:
                # Reference ``torch.einsum("bcn,bcg,bc->bng", W, m, reinforce)``
                # under bf16 autocast casts all operands to bf16 and contracts
                # ``(W * reinforce)`` in bf16 (rounded) against ``m`` / ``k``.
                w_bf = w_tile.to(tl.bfloat16)
                r_bf = reinf.to(tl.bfloat16)
                wr = (w_bf.to(tl.float32) * r_bf[None, :].to(tl.float32)).to(tl.bfloat16)
                acc_dm += tl.dot(wr, m_raw.to(tl.bfloat16))
                acc_dk += tl.dot(wr, k_raw.to(tl.bfloat16))
            else:
                m_tile = m_raw * reinf[:, None]
                k_tile = k_raw * reinf[:, None]
                acc_dm += tl.dot(w_tile, m_tile, input_precision="ieee")
                acc_dk += tl.dot(w_tile, k_tile, input_precision="ieee")
            acc_ws += tl.sum(w_tile, axis=1)

        out_nm = m_n[:, None]
        if BF16:
            acc_dm = acc_dm.to(tl.bfloat16).to(tl.float32)
            acc_dk = acc_dk.to(tl.bfloat16).to(tl.float32)
        tl.store(dm_ptr + (pid_b * N + offs_n[:, None]) * g_blocks + offs_g[None, :],
                 acc_dm, mask=out_nm & m_g[None, :])
        tl.store(dk_ptr + (pid_b * N + offs_n[:, None]) * d_k + offs_k[None, :],
                 acc_dk, mask=out_nm & m_k[None, :])
        tl.store(wslot_ptr + pid_b * N + offs_n, acc_ws, mask=m_n)

        ages = tl.load(ages_ptr + pid_b * N + offs_n, mask=m_n, other=0.0).to(tl.float32)
        age_next = ages + C_float
        hit = acc_ws > eps_hit
        age_next = tl.where(hit, 0.0, age_next)
        tl.store(agehit_ptr + pid_b * N + offs_n, age_next, mask=m_n)


    @triton.jit
    def _write_update_kernel(
        keys_ptr,       # (B, N, dk)
        masks_ptr,      # (B, N, G)
        agehit_ptr,     # (B, N)
        ts_ptr,         # (B, N) or dummy
        kin_ptr,        # (B, C, dk)
        wmask_ptr,      # (B, C, G)
        dm_ptr,         # (B, N, G)
        dk_ptr,         # (B, N, dk)
        candpos_ptr,    # (B, NCAND) int64
        keep_ptr,       # (B, NCAND) int32
        evict_ptr,      # (B, NCAND) int64
        new_keys_ptr,   # (B, N, dk)
        new_masks_ptr,  # (B, N, G)
        new_age_ptr,    # (B, N)
        new_ts_ptr,     # (B, N)
        B, N,
        C: tl.constexpr,
        g_blocks: tl.constexpr,
        d_k: tl.constexpr,
        gamma_C,
        eta,
        t_now,
        NCAND: tl.constexpr,
        HAS_TS: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BF16: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_g = tl.arange(0, BLOCK_G)
        offs_k = tl.arange(0, BLOCK_K)
        m_g = offs_g < g_blocks
        m_k = offs_k < d_k
        idx = pid_b * N + pid_n

        # Decay + reinforce update for masks.
        m_old = tl.load(masks_ptr + idx * g_blocks + offs_g, mask=m_g, other=0.0).to(tl.float32)
        dm = tl.load(dm_ptr + idx * g_blocks + offs_g, mask=m_g, other=0.0).to(tl.float32)
        if BF16:
            # ``eta * dM`` is a Python-float times bf16 tensor -> bf16 rounded
            # before the fp32 addition (matches reference update_chunk).
            dm = (eta * dm).to(tl.bfloat16).to(tl.float32)
        m = m_old * gamma_C + eta * dm if not BF16 else m_old * gamma_C + dm
        m = tl.minimum(tl.maximum(m, 0.0), 1.0)

        # RMS-normalised key update.
        k_old = tl.load(keys_ptr + idx * d_k + offs_k, mask=m_k, other=0.0).to(tl.float32)
        dkv = tl.load(dk_ptr + idx * d_k + offs_k, mask=m_k, other=0.0).to(tl.float32)
        if BF16:
            dkv = (eta * dkv).to(tl.bfloat16).to(tl.float32)
            k = k_old + dkv
        else:
            k = k_old + eta * dkv
        # RMS normalisation is applied in PyTorch after the kernel (see
        # _write_m5_cuda) so the reduction order matches reference _rms_norm
        # bit-for-bit (Triton tl.sum differs by ~1 fp32 ulp).

        age = tl.load(agehit_ptr + idx)
        if HAS_TS:
            ts = tl.load(ts_ptr + idx)

        # Novelty insertion: overwrite the selected LRU slots with the top-k
        # surprising token of the chunk (kept candidates only).
        for j in tl.static_range(0, NCAND):
            ev = tl.load(evict_ptr + pid_b * NCAND + j)
            kp = tl.load(keep_ptr + pid_b * NCAND + j)
            pos = tl.load(candpos_ptr + pid_b * NCAND + j)
            match = (ev == pid_n) & (kp != 0)
            # candidate key / mask (masked to zero unless this slot is evicted)
            kc = tl.load(kin_ptr + (pid_b * C + pos) * d_k + offs_k,
                         mask=m_k & match, other=0.0).to(tl.float32)
            mc = tl.load(wmask_ptr + (pid_b * C + pos) * g_blocks + offs_g,
                         mask=m_g & match, other=0.0).to(tl.float32)
            k = tl.where(match, kc, k)
            m = tl.where(match, mc, m)
            age = tl.where(match, 0.0, age)
            if HAS_TS:
                ts = tl.where(match, t_now, ts)

        tl.store(new_masks_ptr + idx * g_blocks + offs_g, m, mask=m_g)
        tl.store(new_keys_ptr + idx * d_k + offs_k, k, mask=m_k)
        tl.store(new_age_ptr + idx, age)
        if HAS_TS:
            tl.store(new_ts_ptr + idx, ts)


if _HAS_TRITON:

    def _write_m5_cuda(
        keys: torch.Tensor,
        masks: torch.Tensor,
        ages: torch.Tensor,
        timestamps: Optional[torch.Tensor],
        k_in: torch.Tensor,
        write_mask: torch.Tensor,
        W: torch.Tensor,
        surprise: torch.Tensor,
        *,
        gamma: float,
        eta: float,
        eps_hit: float,
        write_topk: int,
        write_threshold: float,
        t_now: float,
    ):
        B, C, dk = k_in.shape
        N = keys.shape[1]
        G = masks.shape[2]
        C_float = float(C)
        gamma_C = gamma ** C
        BLOCK_N = 16
        BLOCK_C = 32
        BLOCK_G = max(16, triton.next_power_of_2(G))
        BLOCK_K = max(16, triton.next_power_of_2(dk))

        ac_bf16 = _autocast_bf16(keys.device)
        bf16 = (
            ac_bf16
            or k_in.dtype == torch.bfloat16
            or write_mask.dtype == torch.bfloat16
            or W.dtype == torch.bfloat16
            or keys.dtype == torch.bfloat16
        )
        if ac_bf16:
            # Match the reference update_chunk's 3-operand einsums exactly:
            # under bf16 autocast torch.einsum casts all three operands to
            # bf16, multiplies the first/third operand in bf16, and runs a
            # bf16 GEMM whose accumulation order differs by up to 1 bf16 ulp
            # from a Triton tl.dot contract (which flipped hard read/gate
            # thresholds in later chunks).  Calling torch.einsum here keeps
            # the exact same cuBLAS kernel/reduction as the reference.
            reinforce = (1.0 - surprise).clamp(0.0, 1.0)
            dM = torch.einsum("bcn,bcg,bc->bng", W, write_mask, reinforce)
            dK = torch.einsum("bcn,bcd,bc->bnd", W, k_in, reinforce)
            wslot = W.sum(dim=1)
            age_next = ages + C_float
            hit = wslot > float(eps_hit)
            age_hit = torch.where(hit, torch.zeros_like(age_next), age_next)
        else:
            dM = torch.empty((B, N, G), device=keys.device, dtype=torch.float32)
            dK = torch.empty((B, N, dk), device=keys.device, dtype=torch.float32)
            wslot = torch.empty((B, N), device=keys.device, dtype=torch.float32)
            age_hit = torch.empty((B, N), device=keys.device, dtype=torch.float32)
            grid1 = (B, triton.cdiv(N, BLOCK_N))
            _write_contract_kernel[grid1](
                W.contiguous(), write_mask.contiguous(), k_in.contiguous(),
                surprise.contiguous(), ages.contiguous(),
                dM, dK, wslot, age_hit,
                B, N, C_float,
                C=C, g_blocks=G, d_k=dk, eps_hit=float(eps_hit),
                BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, BLOCK_G=BLOCK_G, BLOCK_K=BLOCK_K,
                BF16=bf16,
                num_warps=4,
            )

        kk = min(write_topk, C)
        top_vals, cand_pos = torch.topk(surprise, kk, dim=1)
        if write_threshold > 0.0:
            keep = (top_vals > write_threshold).to(torch.int32).contiguous()
        else:
            keep = torch.ones_like(cand_pos, dtype=torch.int32).contiguous()
        evict = torch.topk(age_hit, kk, dim=1, largest=True).indices.contiguous()
        cand_pos_i = cand_pos.to(torch.int64).contiguous()

        new_keys = torch.empty_like(keys)
        new_masks = torch.empty_like(masks)
        new_ages = torch.empty_like(ages)
        has_ts = timestamps is not None
        new_ts = torch.empty_like(timestamps) if has_ts else torch.empty_like(ages)
        ts_in = timestamps.contiguous() if has_ts else ages

        grid2 = (B, N)
        _write_update_kernel[grid2](
            keys.contiguous(), masks.contiguous(), age_hit.contiguous(), ts_in,
            k_in.contiguous(), write_mask.contiguous(), dM.contiguous(), dK.contiguous(),
            cand_pos_i, keep, evict,
            new_keys, new_masks, new_ages, new_ts,
            B, N,
            C=C, g_blocks=G, d_k=dk,
            gamma_C=gamma_C, eta=float(eta), t_now=float(t_now),
            NCAND=kk, HAS_TS=has_ts,
            BLOCK_G=BLOCK_G, BLOCK_K=BLOCK_K, BF16=bf16,
            num_warps=4,
        )
        # Apply the reference _rms_norm formula/reduction order in PyTorch.
        new_keys = new_keys / (new_keys.pow(2).mean(-1, keepdim=True).add(_EPS)).sqrt()
        return new_keys, new_masks, new_ages, (new_ts if has_ts else None)


def fused_write_m5(
    keys: torch.Tensor,
    masks: torch.Tensor,
    ages: torch.Tensor,
    timestamps: Optional[torch.Tensor],
    k_in: torch.Tensor,
    write_mask: torch.Tensor,
    W: torch.Tensor,
    surprise: torch.Tensor,
    *,
    gamma: float = 0.95,
    eta: float = 0.3,
    eps_hit: float = 1e-3,
    write_topk: int = 3,
    write_threshold: float = 0.3,
    t_now: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused m5 memory write (decay + reinforce + RMSNorm + LRU scatter).

    Must be called under ``torch.no_grad()``: the model detaches the carried
    ``MemoryState`` at every chunk boundary, so no gradient ever flows through
    this path.  Numerically matches ``EpisodicMemoryBank.update_chunk`` for the
    m5 flags (temporal / write_topk>1 / write_threshold>0).
    """
    if not _HAS_TRITON or not keys.is_cuda:
        return _write_m5_reference(
            keys, masks, ages, timestamps, k_in, write_mask, W, surprise,
            gamma=gamma, eta=eta, eps_hit=eps_hit, write_topk=write_topk,
            write_threshold=write_threshold, t_now=t_now,
        )
    with torch.no_grad():
        new_keys, new_masks, new_ages, new_ts = _write_m5_cuda(
            keys.detach(), masks.detach(), ages.detach(),
            timestamps.detach() if timestamps is not None else None,
            k_in.detach(), write_mask.detach(), W.detach(), surprise.detach(),
            gamma=gamma, eta=eta, eps_hit=eps_hit, write_topk=write_topk,
            write_threshold=write_threshold, t_now=t_now,
        )
    return new_keys.detach(), new_masks.detach(), new_ages.detach(), (
        new_ts.detach() if new_ts is not None else None
    )


@torch.no_grad()
def _write_m5_reference(
    keys, masks, ages, timestamps, k_in, write_mask, W, surprise,
    *, gamma, eta, eps_hit, write_topk, write_threshold, t_now,
):
    """Exact CPU/reference fallback mirroring ``EpisodicMemoryBank.update_chunk``."""
    B, C, dk = k_in.shape
    N = keys.shape[1]
    G = masks.shape[2]
    gC = gamma ** C

    M_dec = gC * masks
    age_next = ages + C
    w_slot = W.sum(dim=1)
    reinforce = (1.0 - surprise).clamp(0.0, 1.0)
    dM = torch.einsum("bcn,bcg,bc->bng", W, write_mask, reinforce)
    dK = torch.einsum("bcn,bcd,bc->bnd", W, k_in, reinforce)
    M_upd = (M_dec + eta * dM).clamp(0.0, 1.0)
    K_upd = (keys + eta * dK)
    K_upd = K_upd / (K_upd.pow(2).mean(-1, keepdim=True).add(_EPS)).sqrt()
    hit = w_slot > eps_hit
    age_next = torch.where(hit, torch.zeros_like(age_next), age_next)

    kk = min(write_topk, C)
    top_vals, top_idx = torch.topk(surprise, kk, dim=1)
    keep_mask = top_vals > write_threshold
    oldest = torch.topk(age_next, kk, dim=1, largest=True).indices
    b_idx = torch.arange(B, device=keys.device)
    keys_o = K_upd.clone()
    masks_o = M_upd.clone()
    ages_o = age_next.clone()
    ts_o = timestamps.clone() if timestamps is not None else None
    for j in range(kk):
        sel = keep_mask[:, j]
        pos = top_idx[:, j]
        ev = oldest[:, j]
        k_star = k_in[b_idx, pos]
        k_star = k_star / (k_star.pow(2).mean(-1, keepdim=True).add(_EPS)).sqrt()
        m_star = write_mask[b_idx, pos]
        k_star = torch.where(sel.unsqueeze(-1), k_star, keys_o[b_idx, ev])
        m_star = torch.where(sel.unsqueeze(-1), m_star, masks_o[b_idx, ev])
        keys_o = keys_o.index_put((b_idx, ev), k_star)
        masks_o = masks_o.index_put((b_idx, ev), m_star)
        ages_o = ages_o.index_put((b_idx, ev), torch.where(sel, torch.zeros_like(ages_o[b_idx, ev]), ages_o[b_idx, ev]))
        if ts_o is not None:
            t_star = torch.where(sel, torch.full_like(ts_o[b_idx, ev], t_now), ts_o[b_idx, ev])
            ts_o = ts_o.index_put((b_idx, ev), t_star)
    return keys_o, masks_o, ages_o, ts_o


# =========================================================================== #
# 3. Fused scan (Triton forward + Triton backward)
# =========================================================================== #
if _HAS_TRITON:

    @triton.jit
    def _scan_combine(aL, bL, aR, bR):
        return aL * aR, aR * bL + bR

    @triton.jit
    def _scan_fwd_kernel(
        a_ptr, b_ptr, h0_ptr, out_ptr,
        T, D,
        stride_a_b, stride_a_t, stride_a_d,
        stride_b_b, stride_b_t, stride_b_d,
        stride_h0_b, stride_h0_d,
        stride_o_b, stride_o_t, stride_o_d,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, N_TILES: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        h0 = tl.load(h0_ptr + pid_b * stride_h0_b + offs_d * stride_h0_d,
                     mask=d_mask, other=0.0).to(tl.float32)
        A_acc = tl.full((BLOCK_D,), 1.0, tl.float32)
        B_acc = tl.full((BLOCK_D,), 0.0, tl.float32)
        idx = tl.arange(0, BLOCK_T)

        for tile in tl.static_range(0, N_TILES):
            offs_t = tile * BLOCK_T + idx
            t_mask = offs_t < T
            load_mask = t_mask[:, None] & d_mask[None, :]
            a_ptrs = a_ptr + pid_b * stride_a_b + offs_d[None, :] * stride_a_d + offs_t[:, None] * stride_a_t
            b_ptrs = b_ptr + pid_b * stride_b_b + offs_d[None, :] * stride_b_d + offs_t[:, None] * stride_b_t
            a_tile = tl.load(a_ptrs, mask=load_mask, other=1.0).to(tl.float32)
            b_tile = tl.load(b_ptrs, mask=load_mask, other=0.0).to(tl.float32)
            A_local, B_local = tl.associative_scan((a_tile, b_tile), 0, _scan_combine)
            A_full = A_local * A_acc[None, :]
            B_full = A_local * B_acc[None, :] + B_local
            H = A_full * h0[None, :] + B_full
            o_ptrs = out_ptr + pid_b * stride_o_b + offs_d[None, :] * stride_o_d + offs_t[:, None] * stride_o_t
            tl.store(o_ptrs, H, mask=load_mask)
            last_idx = tl.max(tl.where(t_mask, idx, -1))
            is_last = idx == last_idx
            A_acc = tl.sum(tl.where(is_last[:, None], A_full, 0.0), axis=0)
            B_acc = tl.sum(tl.where(is_last[:, None], B_full, 0.0), axis=0)


    @triton.jit
    def _scan_bwd_kernel(
        a_ptr, h_ptr, h0_ptr, dH_ptr,
        dA_ptr, dB_ptr, dh0_ptr,
        T, D,
        stride_a_b, stride_a_t, stride_a_d,
        stride_h_b, stride_h_t, stride_h_d,
        stride_h0_b, stride_h0_d,
        stride_dh_b, stride_dh_t, stride_dh_d,
        stride_da_b, stride_da_t, stride_da_d,
        stride_db_b, stride_db_t, stride_db_d,
        stride_o0_b, stride_o0_d,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, N_TILES: tl.constexpr,
    ):
        """Backward of h_t = A_t h_{t-1} + b_t in a single reverse scan kernel.

        Reverse index k = T-1-t:
          G_k = g_{T-1-k} = dH_{T-1-k} + A_{T-k} G_{k-1}, G_{-1}=0.
        Also computes dA_t = g_t * h_{t-1} using saved forward H, db_t = g_t,
        dh0 = A_0 * g_0.
        """
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        h0 = tl.load(h0_ptr + pid_b * stride_h0_b + offs_d * stride_h0_d,
                     mask=d_mask, other=0.0).to(tl.float32)
        A_acc = tl.full((BLOCK_D,), 1.0, tl.float32)
        B_acc = tl.full((BLOCK_D,), 0.0, tl.float32)
        idx = tl.arange(0, BLOCK_T)

        for tile in tl.static_range(0, N_TILES):
            offs_k = tile * BLOCK_T + idx             # reversed index
            t = T - 1 - offs_k                         # original time
            k_mask = offs_k < T
            t_safe = tl.maximum(t, 0)
            load_mask = k_mask[:, None] & d_mask[None, :]

            # additive = dH[t]; multiplier = A[t+1] (1 at t == T-1)
            dh_ptrs = (dH_ptr + pid_b * stride_dh_b + offs_d[None, :] * stride_dh_d
                       + t_safe[:, None] * stride_dh_t)
            b_tile = tl.load(dh_ptrs, mask=load_mask, other=0.0).to(tl.float32)

            tp1 = t + 1
            a_mask = k_mask[:, None] & (tp1 < T)[:, None] & d_mask[None, :]
            tp1_safe = tl.maximum(tl.minimum(tp1, T - 1), 0)
            a_ptrs = (a_ptr + pid_b * stride_a_b + offs_d[None, :] * stride_a_d
                      + tp1_safe[:, None] * stride_a_t)
            a_tile = tl.load(a_ptrs, mask=a_mask, other=1.0).to(tl.float32)

            A_local, B_local = tl.associative_scan((a_tile, b_tile), 0, _scan_combine)
            A_full = A_local * A_acc[None, :]
            B_full = A_local * B_acc[None, :] + B_local
            G = B_full  # g_t for each row (valid rows)

            # h_{t-1}: h0 at t==0 else H[t-1]
            t_prev = tl.maximum(t - 1, 0)
            hp_ptrs = (h_ptr + pid_b * stride_h_b + offs_d[None, :] * stride_h_d
                       + t_prev[:, None] * stride_h_t)
            hp = tl.load(hp_ptrs, mask=load_mask & (t > 0)[:, None], other=0.0).to(tl.float32)
            h_prev = tl.where((t == 0)[:, None], h0[None, :], hp)

            dA = G * h_prev
            out_ptrs_mask = load_mask
            # store at original time t
            da_ptrs = dA_ptr + pid_b * stride_da_b + offs_d[None, :] * stride_da_d + t_safe[:, None] * stride_da_t
            db_ptrs = dB_ptr + pid_b * stride_db_b + offs_d[None, :] * stride_db_d + t_safe[:, None] * stride_db_t
            tl.store(da_ptrs, dA, mask=out_ptrs_mask)
            tl.store(db_ptrs, G, mask=out_ptrs_mask)

            last_idx = tl.max(tl.where(k_mask, idx, -1))
            is_last = idx == last_idx
            A_acc = tl.sum(tl.where(is_last[:, None], A_full, 0.0), axis=0)
            B_acc = tl.sum(tl.where(is_last[:, None], B_full, 0.0), axis=0)

        # After full reverse scan, B_acc == G_{T-1} == g_0.
        a0 = tl.load(a_ptr + pid_b * stride_a_b + offs_d * stride_a_d,
                     mask=d_mask, other=0.0).to(tl.float32)
        dh0 = a0 * B_acc
        tl.store(dh0_ptr + pid_b * stride_o0_b + offs_d * stride_o0_d, dh0, mask=d_mask)


    @triton.jit
    def _scan_sep_mul_add(ar, bl, br):
        # Explicit non-fused mul then add (matches PyTorch eager eager
        # rounding; avoids Triton fusing into an FMA and changing fp32 bits).
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;\n\tadd.rn.f32 $0, $0, $3;",
            "=f,f,f,f",
            [ar, bl, br],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _scan_mul(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _scan_hillis_tile(A, B, offs_t, BLOCK_T: tl.constexpr,
                          BLOCK_D: tl.constexpr, N_STEPS: tl.constexpr):
        t_col = offs_t[:, None]
        for d in tl.static_range(0, N_STEPS):
            off = 1 << d
            idx = tl.where(t_col >= off, t_col - off, t_col)
            idx2 = idx + tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.int32)
            A_l = tl.gather(A, idx2, axis=0)
            B_l = tl.gather(B, idx2, axis=0)
            A_n = _scan_mul(A_l, A)
            B_n = _scan_sep_mul_add(A, B_l, B)
            keep = t_col >= off
            A = tl.where(keep, A_n, A)
            B = tl.where(keep, B_n, B)
        return A, B

    @triton.jit
    def _scan_bwd_hillis_kernel(
        a_ptr, b_ptr, h0_ptr, g_ptr, da_ptr, db_ptr, dh0_ptr,
        B, T, D,
        stride_ab, stride_at, stride_ad,
        stride_bb, stride_bt, stride_bd,
        stride_hb, stride_hd,
        stride_gb, stride_gt, stride_gd,
        stride_dab, stride_dat, stride_dad,
        stride_dbb, stride_dbt, stride_dbd,
        stride_ohb, stride_ohd,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        N_STEPS: tl.constexpr,
    ):
        """Exact adjoint matching stage9 fused_scan backward bit-for-bit.

        Replicates the reference's Hillis-Steele doubling order (reverse
        suffix scan for g and recomputed forward prefix for h_prev) with
        explicit mul/add rounding.  A Triton associative_scan reverse pass
        had a different fp32 reduction tree, flipping rare bf16 gradient
        roundings (~1 ulp) that accumulated during training.
        """
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        offs_t = tl.arange(0, BLOCK_T)
        t_mask = offs_t < T
        m2 = t_mask[:, None] & d_mask[None, :]
        a_ptrs = a_ptr + pid_b * stride_ab + offs_t[:, None] * stride_at + offs_d[None, :] * stride_ad
        b_ptrs = b_ptr + pid_b * stride_bb + offs_t[:, None] * stride_bt + offs_d[None, :] * stride_bd
        g_ptrs = g_ptr + pid_b * stride_gb + offs_t[:, None] * stride_gt + offs_d[None, :] * stride_gd
        a = tl.load(a_ptrs, mask=m2, other=1.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=m2, other=0.0).to(tl.float32)
        gH = tl.load(g_ptrs, mask=m2, other=0.0).to(tl.float32)
        h0 = tl.load(h0_ptr + pid_b * stride_hb + offs_d * stride_hd,
                     mask=d_mask, other=0.0).to(tl.float32)

        zero_d = tl.zeros((BLOCK_D,), dtype=tl.float32)
        # Reference h_t = Hillis-Steele(a, b) then H = A_pref * h0 + B_pref.
        Ap, Bp = _scan_hillis_tile(a, b, offs_t, BLOCK_T, BLOCK_D, N_STEPS)
        h0_2d = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32) + h0[None, :]
        h = _scan_sep_mul_add(Ap, h0_2d, Bp)
        t_col = offs_t[:, None]
        prev_idx = tl.where(t_col >= 1, t_col - 1, 0)
        prev_idx2 = prev_idx + tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.int32)
        h_sh = tl.gather(h, prev_idx2, axis=0)
        h_prev = tl.where(t_col >= 1, h_sh, h0_2d)

        # Reverse suffix scan: w[k] = a[T-k] for k>=1 else 0, r[k]=gH[T-1-k].
        rev_idx = T - 1 - t_col
        rev_idx_safe = tl.where((rev_idx >= 0) & (rev_idx < T), rev_idx, 0)
        rev_idx2 = rev_idx_safe + tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.int32)
        r = tl.gather(gH, rev_idx2, axis=0)
        r = tl.where(t_col < T, r, 0.0)
        w_idx = T - t_col
        w_idx_safe = tl.where((w_idx >= 0) & (w_idx < T), w_idx, 0)
        w_idx2 = w_idx_safe + tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.int32)
        a_rev = tl.gather(a, w_idx2, axis=0)
        w = tl.where((t_col >= 1) & (t_col < T), a_rev, 0.0)
        w = tl.where(t_col < T, w, 1.0)
        Af, Bf = _scan_hillis_tile(w, r, offs_t, BLOCK_T, BLOCK_D, N_STEPS)
        zero_tile = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        f_zero = _scan_sep_mul_add(Af, zero_tile, Bf)
        g = tl.gather(f_zero, rev_idx2, axis=0)
        g = tl.where(t_col < T, g, 0.0)

        da = _scan_mul(h_prev, g)
        da_ptrs = da_ptr + pid_b * stride_dab + offs_t[:, None] * stride_dat + offs_d[None, :] * stride_dad
        db_ptrs = db_ptr + pid_b * stride_dbb + offs_t[:, None] * stride_dbt + offs_d[None, :] * stride_dbd
        tl.store(da_ptrs, da, mask=m2)
        tl.store(db_ptrs, g, mask=m2)

        is_t0 = (t_col == 0)
        a0 = tl.sum(tl.where(is_t0, a, 0.0), axis=0)
        g0 = tl.sum(tl.where(is_t0, g, 0.0), axis=0)
        dh0 = _scan_mul(a0, g0)
        tl.store(dh0_ptr + pid_b * stride_ohb + offs_d * stride_ohd, dh0, mask=d_mask)

    class _FusedScanTritonFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b, h0):
            B, T, D = a.shape
            orig_dtype = a.dtype
            cd = torch.float32 if orig_dtype not in (torch.float32, torch.float64) else orig_dtype
            a_c = a.to(cd).contiguous()
            b_c = b.to(cd).contiguous()
            h0_c = h0.to(cd).contiguous()
            out_f32 = torch.empty((B, T, D), device=a.device, dtype=cd)
            BLOCK_D = min(triton.next_power_of_2(D), 32)
            BLOCK_T = min(triton.next_power_of_2(T), 256)
            N_TILES = triton.cdiv(T, BLOCK_T)
            grid = (B, triton.cdiv(D, BLOCK_D))
            _scan_fwd_kernel[grid](
                a_c, b_c, h0_c, out_f32,
                T, D,
                a_c.stride(0), a_c.stride(1), a_c.stride(2),
                b_c.stride(0), b_c.stride(1), b_c.stride(2),
                h0_c.stride(0), h0_c.stride(1),
                out_f32.stride(0), out_f32.stride(1), out_f32.stride(2),
                BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, N_TILES=N_TILES, num_warps=4,
            )
            ctx.save_for_backward(a_c, b_c, h0_c)
            ctx.dtype = orig_dtype
            return out_f32.to(orig_dtype)

        @staticmethod
        def backward(ctx, grad_output):
            a_c, b_c, h0_c = ctx.saved_tensors
            B, T, D = a_c.shape
            dtype = ctx.dtype
            cd = a_c.dtype
            gH = grad_output.to(cd).contiguous()
            if cd == torch.float32 and T <= 256:
                dA = torch.empty_like(a_c)
                dB = torch.empty_like(a_c)
                dh0 = torch.empty_like(h0_c)
                BLOCK_T = triton.next_power_of_2(T)
                BLOCK_D = 16
                N_STEPS = max(0, (T - 1).bit_length())
                grid = (B, triton.cdiv(D, BLOCK_D))
                _scan_bwd_hillis_kernel[grid](
                    a_c, b_c, h0_c, gH, dA, dB, dh0,
                    B, T, D,
                    a_c.stride(0), a_c.stride(1), a_c.stride(2),
                    b_c.stride(0), b_c.stride(1), b_c.stride(2),
                    h0_c.stride(0), h0_c.stride(1),
                    gH.stride(0), gH.stride(1), gH.stride(2),
                    dA.stride(0), dA.stride(1), dA.stride(2),
                    dB.stride(0), dB.stride(1), dB.stride(2),
                    dh0.stride(0), dh0.stride(1),
                    BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, N_STEPS=N_STEPS,
                    num_warps=4,
                )
            else:
                # Exact PyTorch fallback for long/odd-dtype chunks.
                from stage9.ops.associative_scan import (
                    _hillis_steele_scan,
                    parallel_scan,
                )
                r = gH.flip(1)
                w = torch.zeros_like(a_c)
                if T > 1:
                    w[:, 1:] = a_c[:, 1:].flip(1)
                f = parallel_scan(w, r, torch.zeros_like(h0_c))
                g = f.flip(1)
                Ap, Bp = _hillis_steele_scan(a_c, b_c)
                ht = Ap * h0_c[:, None, :] + Bp
                h_prev = torch.cat([h0_c[:, None, :], ht[:, :-1, :]], dim=1)
                dA = h_prev * g
                dB = g
                dh0 = a_c[:, 0, :] * g[:, 0, :]
            return dA.to(dtype), dB.to(dtype), dh0.to(dtype)

else:  # pragma: no cover
    _FusedScanTritonFunction = None  # type: ignore


def fused_scan_triton(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """Scan ``h_t = a_t h_{t-1} + b_t`` with Triton forward *and* backward."""
    if not _HAS_TRITON or not a.is_cuda:
        # Pure-PyTorch fallback (only used on CPU tests).
        from stage9.ops.associative_scan import parallel_scan
        return parallel_scan(a, b, h0)
    return _FusedScanTritonFunction.apply(a, b, h0)


# =========================================================================== #
# 4. Temporal score + co-activation gate fast rewrites (pure PyTorch)
# =========================================================================== #
def temporal_score_fast(phi: torch.nn.Sequential, dt: torch.Tensor) -> torch.Tensor:
    """Exact rewrite of ``tanh(phi(log1p(clamp(dt, 0, 1e6)))) * 4``.

    The reference does two tiny K=1 Linear GEMMs on a ``(B,1,N,1)`` tensor;
    since the input width is 1, layer 0 is just ``x * w0 + b0`` and layer 2 is
    a 16-wide dot product.  This is a handful of elementwise ops that
    ``torch.compile`` fuses into one kernel, with identical parameters/grads.
    """
    dt = dt.clamp(min=0.0, max=1.0e6)
    x = torch.log1p(dt)
    w0 = phi[0].weight[:, 0]   # (16,)
    b0 = phi[0].bias           # (16,)
    w2 = phi[2].weight[0]      # (16,)
    b2 = phi[2].bias[0]        # scalar
    hidden = F.gelu(x.unsqueeze(-1) * w0 + b0)
    return torch.tanh((hidden * w2).sum(-1) + b2) * 4.0


def coactivate_gate_fast(
    U: torch.Tensor,            # (B, C, D)
    P_tok: torch.Tensor,        # (B, C, G)
    P_mem: torch.Tensor,        # (B, C, G)
    surprise: torch.Tensor,     # (B, C)
    tau: float,
    block_size: int,
    gain_bias=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """STE co-activation gate without materialising three (B,C,D) masks.

    Returns ``(U_tilde, m_tok, m_mem)`` where ``m_tok``/``m_mem`` are the
    ``(B,C,G)`` STE masks (for backward through P_tok/P_mem) and ``U_tilde``
    has the same shape as ``U``.  Equivalent forward/backward to the
    reference's three ``repeat_interleave`` expansions, but saves ~3x
    ``(B,C,D)`` intermediate allocations and elementwise passes per chunk.
    """
    B, C, D = U.shape
    G = P_tok.shape[-1]
    m_tok = (P_tok > tau).to(P_tok.dtype) + (P_tok - P_tok.detach())
    m_mem = (P_mem > tau).to(P_mem.dtype) + (P_mem - P_mem.detach())
    raw_gain = 1.0 - surprise
    if gain_bias is not None:
        raw_gain = raw_gain + gain_bias
    gain = raw_gain.clamp(0.0, 1.0).unsqueeze(-1)         # (B,C,1)
    gate = m_tok + gain * m_mem                           # (B,C,G)
    U_blk = U.reshape(B, C, G, block_size)
    U_tilde = (U_blk * gate.unsqueeze(-1)).reshape(B, C, D)
    return U_tilde, m_tok, m_mem


# =========================================================================== #
# Tests / benchmarks (only run when executed as a script; CUDA for Triton)
# =========================================================================== #
def _reference_read(q, keys, ages, time_score, threshold, lambda_age):
    dk = q.shape[-1]
    logits = torch.einsum("bcd,bnd->bcn", q.float(), keys.float()) / (dk ** 0.5)
    logits = logits - lambda_age * ages[:, None, :].float() + time_score[:, None, :].float()
    masked = torch.where(logits >= threshold, logits, torch.full_like(logits, float("-inf")))
    any_on = masked.isfinite().any(dim=-1, keepdim=True)
    safe = torch.where(any_on, masked, torch.zeros_like(masked))
    W = torch.softmax(safe, dim=-1)
    m = logits.max(dim=-1).values
    lse = torch.logsumexp(logits, dim=-1)
    surprise = 1.0 - torch.exp(m - lse)
    return W, surprise, logits


def run_tests(device: str = "cuda"):
    torch.manual_seed(0)
    dev = torch.device(device)
    print(f"=== tests on {dev} ===")

    # ---- 1. fused read fwd + bwd ----------------------------------------
    B, C, N, dk = 2, 32, 64, 32
    q = torch.randn(B, C, dk, device=dev)
    keys = torch.randn(B, N, dk, device=dev)
    keys = keys / keys.pow(2).mean(-1, keepdim=True).add(_EPS).sqrt()
    ages = torch.rand(B, N, device=dev) * 10
    time_score = torch.randn(B, N, device=dev)
    q.requires_grad_(True)
    time_score.requires_grad_(True)
    W_ref, s_ref, _ = _reference_read(q, keys, ages, time_score, 0.5, 1e-3)
    # use deterministic upstream grads for both
    gW = torch.randn_like(W_ref)
    gS = torch.randn_like(s_ref)
    loss_ref = (W_ref * gW).sum() + (s_ref * gS).sum()
    gq_ref, gt_ref = torch.autograd.grad(loss_ref, (q, time_score))

    q2 = q.detach().clone().requires_grad_(True)
    ts2 = time_score.detach().clone().requires_grad_(True)
    W_new, s_new = fused_read_m5(q2, keys, ages, ts2, threshold=0.5, lambda_age=1e-3)
    loss_new = (W_new * gW).sum() + (s_new * gS).sum()
    gq_new, gt_new = torch.autograd.grad(loss_new, (q2, ts2))
    print("read fwd W max err  :", (W_ref - W_new).abs().max().item())
    print("read fwd surp err   :", (s_ref - s_new).abs().max().item())
    print("read bwd dq max err :", (gq_ref - gq_new).abs().max().item())
    print("read bwd dt max err :", (gt_ref - gt_new).abs().max().item())
    assert torch.allclose(W_ref, W_new, atol=2e-5, rtol=1e-4)
    assert torch.allclose(s_ref, s_new, atol=2e-5, rtol=1e-4)
    assert torch.allclose(gq_ref, gq_new, atol=2e-4, rtol=1e-3)
    assert torch.allclose(gt_ref, gt_new, atol=2e-4, rtol=1e-3)

    # test all-below-threshold branch (uniform W)
    q3 = torch.randn(B, C, dk, device=dev) * 0.01
    ts3 = torch.zeros(B, N, device=dev)
    Wr, sr, _ = _reference_read(q3, keys, ages, ts3, 0.5, 1e-3)
    Wn, sn = fused_read_m5(q3, keys, ages, ts3, threshold=0.5, lambda_age=1e-3)
    print("read all-below W err:", (Wr - Wn).abs().max().item(), "surp err:", (sr - sn).abs().max().item())
    assert torch.allclose(Wr, Wn, atol=2e-5)
    assert torch.allclose(sr, sn, atol=2e-5)

    # ---- 2. fused write ------------------------------------------------
    from stage9.layers.episodic_memory import EpisodicMemoryBank
    Bw, Cw, Nw, dkw, Gw = 2, 16, 32, 32, 16
    bank = EpisodicMemoryBank(
        n_slots=Nw, d_k=dkw, g_blocks=Gw, top_r=4, gamma=0.95, eta=0.3,
        temporal=True, read_threshold=0.5, write_topk=3, write_threshold=0.3,
        chunk_size=Cw,
    )
    state = bank.init_state(Bw, dev)
    Ww = torch.rand(Bw, Cw, Nw, device=dev)
    Ww = Ww / Ww.sum(-1, keepdim=True)
    surprise = torch.rand(Bw, Cw, device=dev)
    kin = torch.randn(Bw, Cw, dkw, device=dev)
    wmask = torch.rand(Bw, Cw, Gw, device=dev)
    with torch.no_grad():
        ref = bank.update_chunk(kin, wmask, Ww, surprise, state)
    got = fused_write_m5(
        state.keys, state.masks, state.ages, state.timestamps,
        kin, wmask, Ww, surprise,
        gamma=0.95, eta=0.3, eps_hit=1e-3, write_topk=3, write_threshold=0.3,
        t_now=1.0,
    )
    print("write keys err :", (ref.keys - got[0]).abs().max().item())
    print("write masks err:", (ref.masks - got[1]).abs().max().item())
    print("write ages err :", (ref.ages - got[2]).abs().max().item())
    print("write ts err   :", (ref.timestamps - got[3]).abs().max().item())
    assert torch.allclose(ref.keys, got[0], atol=2e-5, rtol=1e-4)
    assert torch.allclose(ref.masks, got[1], atol=2e-5, rtol=1e-4)
    assert torch.allclose(ref.ages, got[2], atol=1e-4)
    assert torch.allclose(ref.timestamps, got[3], atol=1e-4)

    # ---- 3. fused scan fwd + bwd ---------------------------------------
    from stage9.ops.associative_scan import parallel_scan
    Bs, Ts, Ds = 2, 64, 32
    a = torch.rand(Bs, Ts, Ds, device=dev) * 0.99 + 0.005
    b = torch.randn(Bs, Ts, Ds, device=dev)
    h0 = torch.randn(Bs, Ds, device=dev)
    a1 = a.clone().requires_grad_(True)
    b1 = b.clone().requires_grad_(True)
    h1 = h0.clone().requires_grad_(True)
    H_ref = parallel_scan(a1, b1, h1)
    gH = torch.randn_like(H_ref)
    ga_ref, gb_ref, gh_ref = torch.autograd.grad((H_ref * gH).sum(), (a1, b1, h1))
    a2 = a.clone().requires_grad_(True)
    b2 = b.clone().requires_grad_(True)
    h2 = h0.clone().requires_grad_(True)
    H_new = fused_scan_triton(a2, b2, h2)
    ga_new, gb_new, gh_new = torch.autograd.grad((H_new * gH).sum(), (a2, b2, h2))
    print("scan fwd err:", (H_ref - H_new).abs().max().item())
    print("scan dA err :", (ga_ref - ga_new).abs().max().item())
    print("scan dB err :", (gb_ref - gb_new).abs().max().item())
    print("scan dh0 err:", (gh_ref - gh_new).abs().max().item())
    assert torch.allclose(H_ref, H_new, atol=2e-5, rtol=1e-4)
    assert torch.allclose(ga_ref, ga_new, atol=2e-4, rtol=1e-3)
    assert torch.allclose(gb_ref, gb_new, atol=2e-4, rtol=1e-3)
    assert torch.allclose(gh_ref, gh_new, atol=2e-4, rtol=1e-3)

    # ---- 4. temporal score rewrite ------------------------------------
    from stage9.layers.episodic_memory import EpisodicMemoryBank as _EMB
    bank2 = _EMB(n_slots=16, d_k=16, g_blocks=8, top_r=4, temporal=True).to(dev)
    dt = torch.rand(B, 16, device=dev) * 10
    dt.requires_grad_(True)
    ref_t = torch.tanh(bank2.phi(torch.log1p(dt).unsqueeze(-1))).squeeze(-1) * 4.0
    dt2 = dt.detach().clone().requires_grad_(True)
    new_t = temporal_score_fast(bank2.phi, dt2)
    print("temporal score err:", (ref_t - new_t).abs().max().item())
    assert torch.allclose(ref_t, new_t, atol=1e-5)

    # ---- 5. coactivate gate fast --------------------------------------
    Bg, Cg, Dg, Gg = 2, 8, 64, 8
    bs = Dg // Gg
    U = torch.randn(Bg, Cg, Dg, device=dev)
    Pt = torch.rand(Bg, Cg, Gg, device=dev)
    Pm = torch.rand(Bg, Cg, Gg, device=dev)
    surp = torch.rand(Bg, Cg, device=dev)
    tau = 0.5
    # reference
    from stage9.layers.episodic_memory import CircuitController
    ctrl = CircuitController(Dg, Gg, tau=tau)
    _, tok_e = ctrl(Pt)
    _, mem_e = ctrl(Pm)
    gain = (1.0 - surp).clamp(0.0, 1.0).unsqueeze(-1)
    U_ref = U * tok_e + gain * (U * mem_e)
    U_new, _, _ = coactivate_gate_fast(U, Pt, Pm, surp, tau, bs)
    print("coactivate gate err:", (U_ref - U_new).abs().max().item())
    assert torch.allclose(U_ref, U_new, atol=1e-6)

    print("ALL TESTS PASSED")


def run_bench(device: str = "cuda"):
    """Short per-chunk kernel benchmarks at realistic m5 micro-shapes."""
    dev = torch.device(device)
    torch.manual_seed(0)
    print(f"\n=== benchmarks on {dev} (B=8, C=256, N=128, dk=64, G=64) ===")
    B, C, N, dk, G = 8, 256, 128, 64, 64

    def timeit(fn, iters=20, warmup=5):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters  # ms

    q = torch.randn(B, C, dk, device=dev, dtype=torch.bfloat16)
    keys = torch.randn(B, N, dk, device=dev)
    keys = keys / keys.pow(2).mean(-1, keepdim=True).add(_EPS).sqrt()
    ages = torch.rand(B, N, device=dev) * 100
    time_score = torch.randn(B, N, device=dev)
    gW = torch.randn(B, C, N, device=dev)
    gS = torch.randn(B, C, device=dev)

    def ref_read():
        d = q.shape[-1]
        logits = torch.einsum("bcd,bnd->bcn", q.float(), keys) / (d ** 0.5)
        logits = logits - 1e-3 * ages[:, None, :] + time_score[:, None, :]
        masked = torch.where(logits >= 0.5, logits, torch.full_like(logits, float("-inf")))
        any_on = masked.isfinite().any(dim=-1, keepdim=True)
        safe = torch.where(any_on, masked, torch.zeros_like(masked))
        W = torch.softmax(safe, dim=-1)
        m = logits.max(dim=-1).values
        lse = torch.logsumexp(logits, dim=-1)
        surprise = 1.0 - torch.exp(m - lse)
        return W, surprise

    # reference read forward+backward (autograd)
    def ref_read_fb():
        qq = q.detach().requires_grad_(True)
        tt = time_score.detach().requires_grad_(True)
        logits = torch.einsum("bcd,bnd->bcn", qq.float(), keys) / (dk ** 0.5)
        logits = logits - 1e-3 * ages[:, None, :] + tt[:, None, :]
        masked = torch.where(logits >= 0.5, logits, torch.full_like(logits, float("-inf")))
        any_on = masked.isfinite().any(dim=-1, keepdim=True)
        safe = torch.where(any_on, masked, torch.zeros_like(masked))
        W = torch.softmax(safe, dim=-1)
        m = logits.max(dim=-1).values
        lse = torch.logsumexp(logits, dim=-1)
        surprise = 1.0 - torch.exp(m - lse)
        ((W * gW).sum() + (surprise * gS).sum()).backward()
        return qq.grad, tt.grad

    def fused_read_fb():
        qq = q.detach().requires_grad_(True)
        tt = time_score.detach().requires_grad_(True)
        W, surprise = fused_read_m5(qq, keys, ages, tt, threshold=0.5, lambda_age=1e-3)
        ((W * gW).sum() + (surprise * gS).sum()).backward()
        return qq.grad, tt.grad

    W = torch.rand(B, C, N, device=dev)
    W = W / W.sum(-1, keepdim=True)
    surprise_t = torch.rand(B, C, device=dev)
    kin = torch.randn(B, C, dk, device=dev, dtype=torch.bfloat16)
    wmask = torch.rand(B, C, G, device=dev, dtype=torch.bfloat16)
    masks = torch.zeros(B, N, G, device=dev)
    keys_w = torch.randn(B, N, dk, device=dev)
    keys_w = keys_w / keys_w.pow(2).mean(-1, keepdim=True).add(_EPS).sqrt()
    ages_w = torch.arange(N, device=dev).float().expand(B, -1).contiguous()
    ts = torch.full((B, N), -1e6, device=dev)
    from stage9.layers.episodic_memory import EpisodicMemoryBank
    bank = EpisodicMemoryBank(N, dk, G, 4, gamma=0.95, eta=0.3, temporal=True,
                              read_threshold=0.5, write_topk=3, write_threshold=0.3,
                              chunk_size=C)
    state = type("S", (), {"keys": keys_w, "masks": masks, "ages": ages_w,
                           "timestamps": ts})()

    def ref_write():
        with torch.no_grad():
            return bank.update_chunk(kin, wmask, W, surprise_t, state)

    def fused_write():
        return fused_write_m5(keys_w, masks, ages_w, ts, kin, wmask, W, surprise_t,
                              gamma=0.95, eta=0.3, eps_hit=1e-3, write_topk=3,
                              write_threshold=0.3, t_now=1.0)

    t_ref_read = timeit(ref_read, iters=20, warmup=5)
    t_ref_read_fb = timeit(ref_read_fb, iters=10, warmup=3)
    t_fused_read_fb = timeit(fused_read_fb, iters=10, warmup=3)
    t_ref_write = timeit(ref_write, iters=20, warmup=5)
    t_fused_write = timeit(fused_write, iters=20, warmup=5)
    print(f"read fwd ref           : {t_ref_read*1000:8.1f} us/chunk")
    print(f"read fwd+bwd ref       : {t_ref_read_fb*1000:8.1f} us/chunk")
    print(f"read fwd+bwd fused     : {t_fused_read_fb*1000:8.1f} us/chunk  ({t_ref_read_fb/t_fused_read_fb:.1f}x)")
    print(f"write ref              : {t_ref_write*1000:8.1f} us/chunk")
    print(f"write fused            : {t_fused_write*1000:8.1f} us/chunk  ({t_ref_write/t_fused_write:.1f}x)")

    # scan benchmark: B=8,T=1024,D=768 (one layer's recurrence)
    Bs, Ts, Ds = 8, 1024, 768
    a = torch.rand(Bs, Ts, Ds, device=dev, dtype=torch.bfloat16) * 0.99 + 0.005
    b = torch.randn(Bs, Ts, Ds, device=dev, dtype=torch.bfloat16)
    h0 = torch.randn(Bs, Ds, device=dev, dtype=torch.bfloat16)

    def ref_scan_fb():
        aa = a.detach().requires_grad_(True)
        bb = b.detach().requires_grad_(True)
        hh = h0.detach().requires_grad_(True)
        H = parallel_scan(aa, bb, hh)
        H.sum().backward()
        return H

    def old_fused_scan_fb():
        from stage9.ops.fused_scan import fused_scan
        aa = a.detach().requires_grad_(True)
        bb = b.detach().requires_grad_(True)
        hh = h0.detach().requires_grad_(True)
        H = fused_scan(aa, bb, hh)
        H.sum().backward()
        return H

    def new_scan_fb():
        aa = a.detach().requires_grad_(True)
        bb = b.detach().requires_grad_(True)
        hh = h0.detach().requires_grad_(True)
        H = fused_scan_triton(aa, bb, hh)
        H.sum().backward()
        return H

    from stage9.ops.associative_scan import parallel_scan
    t_ref_scan = timeit(ref_scan_fb, iters=5, warmup=2)
    t_old_scan = timeit(old_fused_scan_fb, iters=5, warmup=2)
    t_new_scan = timeit(new_scan_fb, iters=5, warmup=2)
    print(f"scan ref Hillis-Steele : {t_ref_scan:8.1f} ms")
    print(f"scan old fused (Triton fwd + PT bwd): {t_old_scan:8.1f} ms")
    print(f"scan new (Triton fwd + Triton bwd)  : {t_new_scan:8.1f} ms  ({t_old_scan/t_new_scan:.1f}x vs old)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.test:
        run_tests(args.device)
    if args.bench:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA not available")
        run_bench(args.device)
