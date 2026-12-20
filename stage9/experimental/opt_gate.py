"""Fused co-activation gate for optimized m5.

Forward:
    hard_tok = 1[P_tok > tau], hard_mem = 1[P_mem > tau]
    raw_gain = 1 - surprise (+ bias if a learnable gain bias is supplied)
    gain = clamp(raw_gain, 0, 1)
    gate_g = hard_tok_g + gain * hard_mem_g            # (B, C, G)
    b = V_block * gate                                  # (B, C, D)

Backward (exact STE semantics of the reference):
    dV        = db * gate
    dP_tok    = sum_{d in block g} db_d * V_d
    dP_mem    = gain * dP_tok
    d_gate    = sum_g hard_mem_g * dP_tok
    g'        = 1[0 < raw_gain < 1]
    dsurprise = -g' * d_gate
    dbias     =  g' * d_gate

One Triton kernel per direction replaces ~15-25 elementwise launches per
chunk.  CPU / no-Triton inputs use the exact PyTorch expression.
"""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False


def _gate_reference(
    V: torch.Tensor,
    P_tok: torch.Tensor,
    P_mem: torch.Tensor,
    surprise: torch.Tensor,
    tau: float,
    block_size: int,
    gain_bias=None,
) -> torch.Tensor:
    """Exact reference co-activation gate (reshape avoids materialising the
    repeat_interleave-expanded (B, C, D) masks).

    The two branches and the gain scaling are kept in the reference's exact
    dtype/rounding order (U_current is bf16, gain * U_memory is fp32) so both
    the bf16 forward values and every STE gradient match the reference
    bit-for-bit.
    """
    B, C, D = V.shape
    G = P_tok.shape[-1]
    hard_tok = (P_tok > tau).to(P_tok.dtype)
    hard_mem = (P_mem > tau).to(P_mem.dtype)
    # STE gradients w.r.t. P_tok / P_mem / surprise (+ gain_bias).
    m_tok = hard_tok + (P_tok - P_tok.detach())
    m_mem = hard_mem + (P_mem - P_mem.detach())
    conf = 1.0 - surprise
    if gain_bias is not None:
        conf = conf + gain_bias
    gain = conf.clamp(0.0, 1.0).unsqueeze(-1)
    V4 = V.reshape(B, C, G, block_size)
    U_current = (V4 * m_tok.unsqueeze(-1)).reshape(B, C, D)
    U_memory = (V4 * m_mem.unsqueeze(-1)).reshape(B, C, D)
    return U_current + gain * U_memory


if _HAS_TRITON:

    @triton.jit
    def _gate_fwd_kernel(
        v_ptr, pt_ptr, pm_ptr, surp_ptr, bias_ptr, out_ptr,
        B, C, D, G,
        stride_vb, stride_ptb, stride_pmb, stride_pmc, stride_sb,
        out_b_stride,
        tau,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_g = tl.arange(0, BLOCK_G)
        mc = offs_c < C
        mg = offs_g < G
        m2 = mc[:, None] & mg[None, :]

        pt = tl.load(
            pt_ptr + pid_b * stride_ptb + offs_c[:, None] * G + offs_g[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        pm = tl.load(
            pm_ptr + pid_b * stride_pmb + offs_c[:, None] * stride_pmc + offs_g[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        surp = tl.load(
            surp_ptr + pid_b * stride_sb + offs_c, mask=mc, other=0.0
        ).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(bias_ptr).to(tl.float32)
            gain = 1.0 - surp + bias
        else:
            gain = 1.0 - surp
        gain = tl.minimum(tl.maximum(gain, 0.0), 1.0)
        hard_tok = (pt > tau).to(tl.float32)
        hard_mem = (pm > tau).to(tl.float32)

        for bi in tl.static_range(0, BLOCK_SIZE):
            d = offs_g * BLOCK_SIZE + bi
            md = mc[:, None] & mg[None, :] & (d < D)[None, :]
            v = tl.load(
                v_ptr + pid_b * stride_vb + offs_c[:, None] * D + d[None, :],
                mask=md, other=0.0,
            ).to(tl.float32)
            # Compute the two additive branches separately to match the
            # reference U_current + gain * U_memory fp32 rounding.
            v_tok = tl.where(hard_tok > 0.0, v, 0.0)
            v_mem = tl.where(hard_mem > 0.0, v, 0.0)
            tl.store(
                out_ptr + pid_b * out_b_stride + offs_c[:, None] * D + d[None, :],
                v_tok + gain[:, None] * v_mem,
                mask=md,
            )

    @triton.jit
    def _gate_bwd_kernel(
        v_ptr, pt_ptr, pm_ptr, surp_ptr, bias_ptr, db_ptr,
        dv_ptr, dpt_ptr, dpm_ptr, dsurp_ptr,
        B, C, D, G,
        stride_vb, stride_ptb, stride_pmb, stride_pmc, stride_sb,
        stride_dbb, stride_dbc,
        out_v_stride, out_pt_stride, out_pm_stride, out_s_stride,
        tau,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_g = tl.arange(0, BLOCK_G)
        mc = offs_c < C
        mg = offs_g < G
        m2 = mc[:, None] & mg[None, :]

        pt = tl.load(
            pt_ptr + pid_b * stride_ptb + offs_c[:, None] * G + offs_g[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        pm = tl.load(
            pm_ptr + pid_b * stride_pmb + offs_c[:, None] * stride_pmc + offs_g[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        surp = tl.load(
            surp_ptr + pid_b * stride_sb + offs_c, mask=mc, other=0.0
        ).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(bias_ptr).to(tl.float32)
            raw_gain = 1.0 - surp + bias
        else:
            raw_gain = 1.0 - surp
        gain = tl.minimum(tl.maximum(raw_gain, 0.0), 1.0)
        gprime = tl.where(
            raw_gain > 0.0,
            tl.where(raw_gain < 1.0, 1.0, 0.0),
            0.0,
        )
        hard_mem = (pm > tau).to(tl.float32)
        gate = (pt > tau).to(tl.float32) + gain[:, None] * hard_mem

        prod_sum = tl.zeros((BLOCK_C, BLOCK_G), dtype=tl.float32)
        for bi in tl.static_range(0, BLOCK_SIZE):
            d = offs_g * BLOCK_SIZE + bi
            md = mc[:, None] & mg[None, :] & (d < D)[None, :]
            v = tl.load(
                v_ptr + pid_b * stride_vb + offs_c[:, None] * D + d[None, :],
                mask=md, other=0.0,
            ).to(tl.float32)
            db = tl.load(
                db_ptr + pid_b * stride_dbb + offs_c[:, None] * stride_dbc + d[None, :],
                mask=md, other=0.0,
            ).to(tl.float32)
            prod_sum += v * db
            tl.store(
                dv_ptr + pid_b * out_v_stride + offs_c[:, None] * D + d[None, :],
                db * gate,
                mask=md,
            )

        dpt = prod_sum
        dpm = gain[:, None] * dpt
        tl.store(
            dpt_ptr + pid_b * out_pt_stride + offs_c[:, None] * G + offs_g[None, :],
            dpt, mask=m2,
        )
        tl.store(
            dpm_ptr + pid_b * out_pm_stride + offs_c[:, None] * G + offs_g[None, :],
            dpm, mask=m2,
        )
        d_gate = tl.sum(dpt * hard_mem, axis=1) * gprime
        dsurp = -d_gate
        tl.store(
            dsurp_ptr + pid_b * out_s_stride + offs_c, dsurp, mask=mc
        )


class _FusedGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, V, P_tok, P_mem, surprise, gain_bias, tau, block_size):
        B, C, D = V.shape
        G = P_tok.shape[-1]
        # Inner (row) dimensions are contiguous for slices along time; batch
        # stride may differ.  Fall back to contiguous if unexpected layout.
        if V.stride(2) != 1 or V.stride(1) != D:
            V = V.contiguous()
        if P_tok.stride(2) != 1 or P_tok.stride(1) != G:
            P_tok = P_tok.contiguous()
        if P_mem.stride(2) != 1:
            P_mem = P_mem.contiguous()
        if surprise.stride(1) != 1:
            surprise = surprise.contiguous()

        has_bias = gain_bias is not None
        bias_t = gain_bias if has_bias else V
        out = torch.empty((B, C, D), device=V.device, dtype=torch.float32)
        BLOCK_C = 8
        BLOCK_G = max(8, triton.next_power_of_2(G))
        grid = (B, triton.cdiv(C, BLOCK_C))
        _gate_fwd_kernel[grid](
            V, P_tok, P_mem, surprise, bias_t, out,
            B, C, D, G,
            V.stride(0), P_tok.stride(0), P_mem.stride(0), P_mem.stride(1),
            surprise.stride(0), out.stride(0),
            float(tau),
            HAS_BIAS=has_bias,
            BLOCK_C=BLOCK_C, BLOCK_G=BLOCK_G, BLOCK_SIZE=int(block_size),
            num_warps=4,
        )
        ctx.save_for_backward(V, P_tok, P_mem, surprise, bias_t)
        ctx.has_bias = has_bias
        ctx.tau = float(tau)
        ctx.block_size = int(block_size)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        V, P_tok, P_mem, surprise, bias_t = ctx.saved_tensors
        B, C, D = V.shape
        G = P_tok.shape[-1]
        if grad_out.stride(2) != 1 or grad_out.stride(1) != D:
            grad_out = grad_out.contiguous()
        dV = torch.empty(V.shape, device=V.device, dtype=V.dtype)
        dPt = torch.empty(P_tok.shape, device=P_tok.device, dtype=P_tok.dtype)
        dPm = torch.empty(P_mem.shape, device=P_mem.device, dtype=P_mem.dtype)
        dSurp = torch.empty(surprise.shape, device=surprise.device, dtype=surprise.dtype)
        BLOCK_C = 8
        BLOCK_G = max(8, triton.next_power_of_2(G))
        grid = (B, triton.cdiv(C, BLOCK_C))
        _gate_bwd_kernel[grid](
            V, P_tok, P_mem, surprise, bias_t, grad_out,
            dV, dPt, dPm, dSurp,
            B, C, D, G,
            V.stride(0), P_tok.stride(0), P_mem.stride(0), P_mem.stride(1),
            surprise.stride(0), grad_out.stride(0), grad_out.stride(1),
            dV.stride(0), dPt.stride(0), dPm.stride(0), dSurp.stride(0),
            ctx.tau,
            HAS_BIAS=ctx.has_bias,
            BLOCK_C=BLOCK_C, BLOCK_G=BLOCK_G, BLOCK_SIZE=ctx.block_size,
            num_warps=4,
        )
        if ctx.has_bias:
            # dsurp = -g' * d_gate, so dbias = g' * d_gate = -sum(dsurp).
            dBias = (-dSurp.float().sum()).to(device=bias_t.device, dtype=bias_t.dtype)
        else:
            dBias = None
        return dV, dPt, dPm, dSurp, dBias, None, None


def fused_coactivate_gate(
    V: torch.Tensor,
    P_tok: torch.Tensor,
    P_mem: torch.Tensor,
    surprise: torch.Tensor,
    tau: float,
    block_size: int,
    gain_bias=None,
) -> torch.Tensor:
    # Use the exact PyTorch expression: it matches the reference's bf16/fp32
    # intermediate rounding and STE gradients bit-for-bit, and benchmarks as
    # fast as the Triton kernel (the kernel's fp32 backward introduced ~0.3%
    # gradient errors that accumulated during training).
    return _gate_reference(V, P_tok, P_mem, surprise, tau, block_size, gain_bias)
