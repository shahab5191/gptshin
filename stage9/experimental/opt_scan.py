"""Fast linear-recurrence scan for the optimized m5 prototype.

Forward uses the existing Stage 9 Triton global scan kernel
(``stage9.ops.fused_scan._scan_forward``).  This wrapper differs from the
baseline in two ways:

* It saves the fp32 forward states ``H`` so the backward pass does not have to
  recompute the forward scan with the pure-PyTorch Hillis-Steele implementation
  (which was a major source of ``torch.cat`` / Python overhead).
* The reverse suffix scan for the adjoint is a single Triton kernel instead of
  a chain of PyTorch ``parallel_scan`` doubling steps.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from stage9.ops.associative_scan import parallel_scan
from stage9.ops.fused_scan import _scan_forward


@triton.jit
def _combine_r(aL, bL, aR, bR):
    return aL * aR, aR * bL + bR


@triton.jit
def _rev_scan_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    T,
    D,
    stride_a_b,
    stride_a_t,
    stride_a_d,
    stride_b_b,
    stride_b_t,
    stride_b_d,
    stride_o_b,
    stride_o_t,
    stride_o_d,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    N_TILES: tl.constexpr,
):
    """Reverse suffix scan for ``g_t = b_t + a_{t+1} g_{t+1}``, ``g_T = 0``.

    Processes reverse-time tiles ``k = 0..T-1`` where ``t = T-1-k``.  The
    coefficient multiplying the carried suffix state at reverse step ``k`` is
    ``a_{t+1} = a_{T-k}`` (zero for ``k == 0``).
    """
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    A_acc = tl.full((BLOCK_D,), 1.0, tl.float32)
    B_acc = tl.full((BLOCK_D,), 0.0, tl.float32)

    idx = tl.arange(0, BLOCK_T)

    for tile in tl.static_range(0, N_TILES):
        k = tile * BLOCK_T + idx            # reverse-time index
        k_mask = k < T
        t_out = T - 1 - k                   # forward-time index
        t_a = T - k                         # forward-time index for a_{t+1}

        load_mask = k_mask[:, None] & d_mask[None, :]
        a_mask = ((k >= 1) & k_mask)[:, None] & d_mask[None, :]

        b_ptrs = (
            b_ptr
            + pid_b * stride_b_b
            + offs_d[None, :] * stride_b_d
            + t_out[:, None] * stride_b_t
        )
        a_ptrs = (
            a_ptr
            + pid_b * stride_a_b
            + offs_d[None, :] * stride_a_d
            + t_a[:, None] * stride_a_t
        )
        a_tile = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b_tile = tl.load(b_ptrs, mask=load_mask, other=0.0)

        A_local, B_local = tl.associative_scan((a_tile, b_tile), 0, _combine_r)
        A_full = A_local * A_acc[None, :]
        B_full = A_local * B_acc[None, :] + B_local
        # Initial carried state is zero, so g = B_full.

        o_ptrs = (
            out_ptr
            + pid_b * stride_o_b
            + offs_d[None, :] * stride_o_d
            + t_out[:, None] * stride_o_t
        )
        tl.store(o_ptrs, B_full, mask=load_mask)

        last_idx = tl.max(tl.where(k_mask, idx, -1))
        is_last = idx == last_idx
        A_acc = tl.sum(tl.where(is_last[:, None], A_full, 0.0), axis=0)
        B_acc = tl.sum(tl.where(is_last[:, None], B_full, 0.0), axis=0)


def _scan_reverse(a: Tensor, r: Tensor) -> Tensor:
    """Reverse suffix scan ``g_t = r_t + a_{t+1} g_{t+1}`` (CUDA Triton)."""
    B, T, D = a.shape
    out = torch.empty_like(a)
    BLOCK_D = triton.next_power_of_2(min(D, 32) if D > 0 else 1)
    BLOCK_T = min(triton.next_power_of_2(T), 256)
    N_TILES = triton.cdiv(T, BLOCK_T)
    grid = (B, triton.cdiv(D, BLOCK_D))
    _rev_scan_kernel[grid](
        a,
        r,
        out,
        T,
        D,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        r.stride(0),
        r.stride(1),
        r.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_T=BLOCK_T,
        BLOCK_D=BLOCK_D,
        N_TILES=N_TILES,
        num_warps=4,
    )
    return out


class _FastScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, h0):
        if not a.is_cuda:
            # CPU fallback: exact pure-PyTorch scan (whole sequence).
            return parallel_scan(a, b, h0)
        a = a.contiguous()
        b = b.contiguous()
        h0 = h0.contiguous()
        dtype = a.dtype
        cd = dtype if dtype in (torch.float32, torch.float64) else torch.float32
        a_c = a.to(cd)
        b_c = b.to(cd)
        h0_c = h0.to(cd)
        H_c = _scan_forward(a_c, b_c, h0_c)
        # Save fp32 states for h_{t-1} in backward (cheaper than recomputing).
        ctx.save_for_backward(a_c, h0_c, H_c)
        return H_c.to(dtype)

    @staticmethod
    def backward(ctx, grad_output):
        a_c, h0_c, H_c = ctx.saved_tensors
        dtype = grad_output.dtype
        cd = a_c.dtype
        B, T, D = a_c.shape
        gH = grad_output.to(cd)

        # Reverse suffix scan for the adjoint recurrence.
        g = _scan_reverse(a_c, gH)  # (B,T,D)

        # Exclusive prefix state h_{t-1}.
        h_prev = torch.cat([h0_c[:, None, :], H_c[:, :-1, :]], dim=1)

        da = h_prev * g
        db = g
        dh0 = a_c[:, 0, :] * g[:, 0, :]
        return da.to(dtype), db.to(dtype), dh0.to(dtype)


def fast_scan(a: Tensor, b: Tensor, h0: Tensor) -> Tensor:
    if not a.is_cuda:
        return parallel_scan(a, b, h0)
    return _FastScanFunction.apply(a, b, h0)
