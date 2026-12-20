"""Fused row-wise cosine similarity for optimized m5 key-alignment aux.

Computes ``cos(Q, K_matched)`` with the same two-sided L2 normalization and
eps clamp as ``stage9.models.eigrn._cosine`` in one forward and one backward
Triton kernel (replaces F.normalize x2 + mul + sum and their autograd ops).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False

_EPS = 1e-6


def _cos_reference(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    qn = torch.nn.functional.normalize(q, dim=-1, eps=_EPS)
    kn = torch.nn.functional.normalize(k, dim=-1, eps=_EPS)
    return (qn * kn).sum(dim=-1)


if _HAS_TRITON:

    @triton.jit
    def _cos_fwd_kernel(
        q_ptr, k_ptr, out_ptr,
        B, C, K,
        stride_qb, stride_qc, stride_kb, stride_kc,
        out_b_stride,
        eps,
        BLOCK_C: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_k = tl.arange(0, BLOCK_K)
        mc = offs_c < C
        mk = offs_k < K
        m2 = mc[:, None] & mk[None, :]
        q = tl.load(
            q_ptr + pid_b * stride_qb + offs_c[:, None] * stride_qc + offs_k[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + pid_b * stride_kb + offs_c[:, None] * stride_kc + offs_k[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        nq = tl.sqrt(tl.sum(tl.where(mk[None, :], q * q, 0.0), axis=1))
        nk = tl.sqrt(tl.sum(tl.where(mk[None, :], k * k, 0.0), axis=1))
        nq = tl.maximum(nq, eps)
        nk = tl.maximum(nk, eps)
        # Match F.normalize + elementwise product + sum (reference _cosine)
        qn = q / nq[:, None]
        kn = k / nk[:, None]
        out = tl.sum(qn * kn, axis=1)
        tl.store(out_ptr + pid_b * out_b_stride + offs_c, out, mask=mc)

    @triton.jit
    def _cos_bwd_kernel(
        q_ptr, k_ptr, g_ptr, dq_ptr, dk_ptr,
        B, C, K,
        stride_qb, stride_qc, stride_kb, stride_kc, stride_gb,
        out_q_b_stride, out_k_b_stride,
        eps,
        BLOCK_C: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_k = tl.arange(0, BLOCK_K)
        mc = offs_c < C
        mk = offs_k < K
        m2 = mc[:, None] & mk[None, :]
        q = tl.load(
            q_ptr + pid_b * stride_qb + offs_c[:, None] * stride_qc + offs_k[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + pid_b * stride_kb + offs_c[:, None] * stride_kc + offs_k[None, :],
            mask=m2, other=0.0,
        ).to(tl.float32)
        g = tl.load(g_ptr + pid_b * stride_gb + offs_c, mask=mc, other=0.0).to(tl.float32)
        nq2 = tl.sum(tl.where(mk[None, :], q * q, 0.0), axis=1)
        nk2 = tl.sum(tl.where(mk[None, :], k * k, 0.0), axis=1)
        nq = tl.maximum(tl.sqrt(nq2), eps)
        nk = tl.maximum(tl.sqrt(nk2), eps)
        qhat = q / nq[:, None]
        khat = k / nk[:, None]
        cos = tl.sum(qhat * khat, axis=1)
        dq = (g[:, None] / nq[:, None]) * (khat - cos[:, None] * qhat)
        dk = (g[:, None] / nk[:, None]) * (qhat - cos[:, None] * khat)
        tl.store(
            dq_ptr + pid_b * out_q_b_stride + offs_c[:, None] * K + offs_k[None, :],
            dq, mask=m2,
        )
        tl.store(
            dk_ptr + pid_b * out_k_b_stride + offs_c[:, None] * K + offs_k[None, :],
            dk, mask=m2,
        )


class _FusedCosFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k):
        B, C, K = q.shape
        if q.stride(2) != 1 or q.stride(1) != K:
            q = q.contiguous()
        if k.stride(2) != 1 or k.stride(1) != K:
            k = k.contiguous()
        out = torch.empty((B, C), device=q.device, dtype=q.dtype)
        BLOCK_C = 16
        BLOCK_K = max(16, triton.next_power_of_2(K))
        grid = (B, triton.cdiv(C, BLOCK_C))
        _cos_fwd_kernel[grid](
            q, k, out,
            B, C, K,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1),
            out.stride(0),
            float(_EPS),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, num_warps=4,
        )
        ctx.save_for_backward(q, k)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k = ctx.saved_tensors
        B, C, K = q.shape
        if grad_out.stride(1) != 1:
            grad_out = grad_out.contiguous()
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
        BLOCK_C = 16
        BLOCK_K = max(16, triton.next_power_of_2(K))
        grid = (B, triton.cdiv(C, BLOCK_C))
        _cos_bwd_kernel[grid](
            q, k, grad_out, dq, dk,
            B, C, K,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), grad_out.stride(0),
            dq.stride(0), dk.stride(0),
            float(_EPS),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, num_warps=4,
        )
        return dq, dk


def fused_cosine(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    if not _HAS_TRITON or not q.is_cuda:
        return _cos_reference(q, k)
    return _FusedCosFunction.apply(q, k)
