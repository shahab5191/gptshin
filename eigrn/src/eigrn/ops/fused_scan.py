"""Fused parallel prefix scan for the EIGRN recurrence (single Triton kernel).

Replaces the per-chunk Python loop that repeatedly calls
:func:`eigrn.ops.associative_scan.parallel_scan` on ``(B, Cs, D)`` slices with a
carried hidden state, using a **single** Triton kernel that scans the **entire**
sequence ``(B, T, D)`` in one launch.

Why one global scan is correct
------------------------------
The recurrence

    h_t = A_t * h_{t-1} + b_t

is identical for every step ``t``.  Chunk boundaries in the model are simply the
points where it re-reads memory -- they are not part of the scan semantics.  A
single global associative scan over all ``T`` steps therefore produces exactly
the same ``H`` as the per-chunk scan with a carried ``h`` (by associativity of
``(a2,b2).(a1,b1) = (a2*a1, a2*b1+b2)``).

Implementation
--------------
The scan is an explicit Hillis--Steele doubling loop inside the Triton kernel
(``tl.load`` / ``tl.store`` / ``tl.gather``), mirroring the pure-PyTorch
``_hillis_steele_scan``.  ``tl.associative_scan`` is deliberately avoided (a
Triton MLIR compile failure in this environment when combined with a scalar
load + tensor return).

Autograd
--------
Triton's store-to-preallocated-buffer pattern does not attach a ``grad_fn`` in
this Triton version, so the kernel is wrapped in an explicit
:class:`_FusedScanFn` whose backward runs the exact adjoint recurrence (a reverse
scan) using the reference primitives.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from eigrn.ops.associative_scan import _hillis_steele_scan, parallel_scan


@triton.jit
def _fused_scan_kernel(
    a_ptr,
    b_ptr,
    h0_ptr,
    out_ptr,
    T,
    D,
    stride_a_b,
    stride_a_t,
    stride_a_d,
    stride_b_b,
    stride_b_t,
    stride_b_d,
    stride_h0_b,
    stride_h0_d,
    stride_o_b,
    stride_o_t,
    stride_o_d,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    N_STEPS: tl.constexpr,
):
    """Hillis--Steele inclusive scan over the time axis, one block per (b, d)."""
    pid_b = tl.program_id(0)   # batch index
    pid_d = tl.program_id(1)   # feature-block index

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    offs_t = tl.arange(0, BLOCK_T)
    t_mask = offs_t < T

    a_ptrs = a_ptr + pid_b * stride_a_b + offs_d[None, :] * stride_a_d + offs_t[:, None] * stride_a_t
    b_ptrs = b_ptr + pid_b * stride_b_b + offs_d[None, :] * stride_b_d + offs_t[:, None] * stride_b_t
    load_mask = t_mask[:, None] & d_mask[None, :]

    # Out-of-range lanes (t >= T) are neutral: A=1, b=0.
    A = tl.load(a_ptrs, mask=load_mask, other=1.0)   # (BLOCK_T, BLOCK_D)
    Bb = tl.load(b_ptrs, mask=load_mask, other=0.0)

    for d in tl.static_range(0, N_STEPS):
        offset = 1 << d
        idx = offs_t - offset
        valid = idx >= 0
        idx_clamped = tl.where(valid, idx, 0)
        idx_2d = tl.broadcast_to(idx_clamped[:, None], (BLOCK_T, BLOCK_D))
        valid_2d = tl.broadcast_to(valid[:, None], (BLOCK_T, BLOCK_D))
        A_shift = tl.gather(A, idx_2d, axis=0)
        Bb_shift = tl.gather(Bb, idx_2d, axis=0)
        A_shift = tl.where(valid_2d, A_shift, 1.0)
        Bb_shift = tl.where(valid_2d, Bb_shift, 0.0)
        # (A_left, b_left) before (A_right, b_right): left is the shifted (earlier).
        Bb = A * Bb_shift + Bb
        A = A * A_shift

    h0 = tl.load(h0_ptr + pid_b * stride_h0_b + offs_d * stride_h0_d, mask=d_mask, other=0.0)
    H = A * h0[None, :] + Bb

    o_ptrs = out_ptr + pid_b * stride_o_b + offs_d[None, :] * stride_o_d + offs_t[:, None] * stride_o_t
    tl.store(o_ptrs, H, mask=load_mask)


def _raw_scan(a: Tensor, b: Tensor, h0: Tensor) -> Tensor:
    """Run the Triton kernel (no autograd) on fp32 tensors; returns fp32."""
    B, T, D = a.shape
    a = a.contiguous()
    b = b.contiguous()
    h0 = h0.contiguous()
    out = torch.empty_like(a)
    BLOCK_T = triton.next_power_of_2(T)
    N_STEPS = max(0, (BLOCK_T - 1).bit_length())
    BLOCK_D = min(D, 32) if D > 0 else 1
    BLOCK_D = triton.next_power_of_2(BLOCK_D)
    grid = (B, triton.cdiv(D, BLOCK_D))
    _fused_scan_kernel[grid](
        a, b, h0, out,
        T, D,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        h0.stride(0), h0.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, N_STEPS=N_STEPS, num_warps=4,
    )
    return out


class _FusedScanFn(torch.autograd.Function):
    """Autograd wrapper around the Triton global scan.

    Forward runs the single Triton kernel.  Backward is the exact adjoint of
    ``h_t = A_t h_{t-1} + b_t``, computed with the reference scan primitives for
    exactness:

        g_{T-1} = dH_{T-1}
        g_t     = A_{t+1} g_{t+1} + dH_t        (reverse associative scan)
        dA_t    = g_t * h_{t-1}
        db_t    = g_t
        dh0     = A_0 * g_0
    """

    @staticmethod
    def forward(ctx, a, b, h0):
        B, T, D = a.shape
        dtype = a.dtype
        cd = dtype if dtype in (torch.float32, torch.float64) else torch.float32
        H = _raw_scan(a.to(cd), b.to(cd), h0.to(cd)).to(dtype)
        ctx.save_for_backward(a, b, h0)
        return H

    @staticmethod
    def backward(ctx, grad_output):
        a, b, h0 = ctx.saved_tensors
        dtype = a.dtype
        cd = dtype if dtype in (torch.float32, torch.float64) else dtype
        gH = grad_output.to(cd)
        a_c = a.to(cd)
        b_c = b.to(cd)
        h0_c = h0.to(cd)
        B, T, D = a.shape

        # Reverse suffix scan of gH with weights a:
        #   f_k = gH[:, T-1-k] + a[:, T-k] * f_{k-1},  f_{-1} = 0.
        # In forward-scan form r_k = gH.flip(1)[:, k], w_k = a[:, T-k]:
        r = gH.flip(1)
        w = torch.zeros_like(a_c)
        if T > 1:
            w[:, 1:] = a_c[:, 1:].flip(1)   # w[:, k] = a[:, T-k]
        f = parallel_scan(w, r, torch.zeros_like(h0_c))  # (B, T, D)
        g_b = f.flip(1)                      # g_b[t] = gH[t] + a[t+1] g_b[t+1]

        # Exclusive prefix state h_{t-1} (recompute exact via reference).
        A_pref, B_pref = _hillis_steele_scan(a_c, b_c)
        h_t = A_pref * h0_c[:, None, :] + B_pref
        h_prev = torch.cat([h0_c[:, None, :], h_t[:, :-1, :]], dim=1)

        g_a = h_prev * g_b                # dL/dA_t = h_{t-1} * g_b[t]
        g_h0 = a_c[:, 0, :] * g_b[:, 0, :]  # dL/dh0 = a_0 * g_b[0]

        return g_a.to(dtype), g_b.to(dtype), g_h0.to(dtype)


def fused_scan(a: Tensor, b: Tensor, h0: Tensor) -> Tensor:
    """Parallel prefix scan ``h_t = A_t h_{t-1} + b_t`` in a single Triton kernel.

    ``a, b: (B, T, D)``; ``h0: (B, D)`` -> ``H: (B, T, D)``, matching
    :func:`eigrn.ops.associative_scan.parallel_scan` over the full sequence.
    """
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(f"fused_scan expects 3-D inputs (B, T, D); got a.ndim={a.ndim}, b.ndim={b.ndim}")
    if a.shape != b.shape:
        raise ValueError(f"a and b must have equal shape; got {tuple(a.shape)} vs {tuple(b.shape)}")
    B, T, D = a.shape
    if T < 1:
        raise ValueError(f"sequence length T must be >= 1; got {T}")
    if h0.shape != (B, D):
        raise ValueError(f"h0 must have shape ({B}, {D}); got {tuple(h0.shape)}")
    if not a.is_cuda:
        # CPU (or non-CUDA) fallback: the Triton kernel requires CUDA.
        return parallel_scan(a, b, h0)
    return _FusedScanFn.apply(a, b, h0)
