"""Fused parallel prefix scan for the EIGRN recurrence (single Triton kernel).

This module replaces the per-chunk Python loop that repeatedly calls
:func:`stage9.ops.associative_scan.parallel_scan` on ``(B, Cs, D)`` slices with a
carried hidden state, with a **single** Triton kernel that scans the **entire**
sequence ``(B, T, D)`` in one launch.

Why this is correct
-------------------
The recurrence

    h_t = A_t * h_{t-1} + b_t

is identical for *every* step ``t``.  Chunk boundaries in the model are simply
the points where the model re-reads memory -- they are *not* part of the scan
semantics.  Consequently a single global associative scan over all ``T`` steps
produces exactly the same ``H`` as the per-chunk scan with a carried ``h``.
This is proven by the associativity of the operator

    (a2, b2) . (a1, b1) = (a2 * a1, a2 * b1 + b2)

which makes the composition ``(A_{0..T-1}, B_{0..T-1})`` independent of how the
sequence is partitioned into chunks.

Implementation
--------------
The scan runs on a grid of ``(B, D / BLOCK_D)`` programs where each program owns
the *full* ``T`` dimension for a block of ``BLOCK_D`` features, processed as
``N_TILES`` tiles of ``BLOCK_T`` steps.  Within each tile a local
:func:`triton.language.associative_scan` computes the per-step prefix of the
tile; across tiles the composed operator ``(A_acc, B_acc)`` is carried in
registers (the "hidden state" the per-chunk loop used to thread through
Python).  The combine function implements the associative operator above, and
the initial state ``h0`` is applied on the way out as
``H = A_pref * h0 + B_pref``.  The kernel is store-style (writes into an output
buffer; never *returns* tensors), so it interoperates with an explicit
``torch.autograd.Function``.

Triton 3.9 gotchas (worked around)
----------------------------------
1. ``tl.associative_scan`` raises ``TypeError: too many positional arguments``
   when the ``combine_fn`` is written with tuple arguments, e.g.
   ``def combine(x, y): aL, bL = x; aR, bR = y; ...``.  Triton flattens the two
   input tensors into ``2 * n_inputs`` *scalar* operands and calls
   ``combine_fn(*flattened_args)``.  The fix is to declare the combine function
   with the flattened scalar signature

       def combine(aL, bL, aR, bR):
           return aL * aR, aR * bL + bR

   (``2`` inputs x ``2`` scalars each = ``4`` parameters).
2. Triton's *experimental* autograd is disabled in this environment (a
   store-style kernel writing into an externally allocated tensor produces no
   ``grad_fn``), so we wrap the kernel in an explicit
   ``torch.autograd.Function`` and implement the backward as the exact adjoint
   (a reverse suffix scan) of the recurrence.

Backward
--------
The adjoint of ``h_t = A_t h_{t-1} + b_t`` is

    g_t     = dH_t + A_{t+1} * g_{t+1}      (reverse suffix scan of dH with A)
    db_t    = g_t
    dA_t    = g_t * h_{t-1}                 (h_{-1} = h0)
    dh0     = A_0 * g_0

``h_{t-1}`` is the exclusive prefix of the (recomputed) forward states.  Purely
for clarity and exactness, the backward is implemented with the reference
pure-PyTorch scan primitives (which are exact); the forward remains the single
fused Triton kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from stage9.ops.associative_scan import _hillis_steele_scan, parallel_scan


@triton.jit
def _combine(aL, bL, aR, bR):
    """Associative operator for ``(a, b)``: ``left`` applied before ``right``.

    ``(aL, bL) . (aR, bR) = (aL * aR, aR * bL + bR)``.

    NOTE: Triton flattens the two ``(a, b)`` input tensors into ``2 * 2 = 4``
    scalar operands, so the signature must be the *flat* 4-argument form (a
    tuple-argument form triggers a ``TypeError`` in this Triton build).
    """
    return aL * aR, aR * bL + bR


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
    N_TILES: tl.constexpr,
):
    """Global inclusive scan ``h_t = A_t h_{t-1} + b_t`` over the time axis.

    Each program owns the full ``T`` dimension for a block of ``BLOCK_D``
    features, processed as ``N_TILES`` tiles of ``BLOCK_T`` steps.  Within a
    tile we run a local ``associative_scan``; across tiles we carry the composed
    operator ``(A_acc, B_acc)`` in registers.  ``BLOCK_T`` is kept small (<= 256)
    so the scan's shared-memory footprint stays under the hardware limit.
    """
    pid_b = tl.program_id(0)   # batch index
    pid_d = tl.program_id(1)   # feature-block index

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    # Initial carried state (the "hidden" h0 must still be applied on output).
    h0 = tl.load(h0_ptr + pid_b * stride_h0_b + offs_d * stride_h0_d, mask=d_mask, other=0.0)

    # Carry = composed operator of all steps processed so far (identity at start).
    A_acc = tl.full((BLOCK_D,), 1.0, tl.float32)
    B_acc = tl.full((BLOCK_D,), 0.0, tl.float32)

    idx = tl.arange(0, BLOCK_T)  # local time positions within a tile

    for tile in tl.static_range(0, N_TILES):
        offs_t = tile * BLOCK_T + idx          # global time positions
        t_mask = offs_t < T
        load_mask = t_mask[:, None] & d_mask[None, :]

        a_ptrs = a_ptr + pid_b * stride_a_b + offs_d[None, :] * stride_a_d + offs_t[:, None] * stride_a_t
        b_ptrs = b_ptr + pid_b * stride_b_b + offs_d[None, :] * stride_b_d + offs_t[:, None] * stride_b_t
        a_tile = tl.load(a_ptrs, mask=load_mask, other=1.0)   # (BLOCK_T, BLOCK_D)
        b_tile = tl.load(b_ptrs, mask=load_mask, other=0.0)

        # Local inclusive scan of this tile (identity-seeded).
        A_local, B_local = tl.associative_scan((a_tile, b_tile), 0, _combine)

        # Compose with the carry from preceding tiles (earlier operator first):
        #   (A_acc, B_acc) . (A_local, B_local) = (A_local*A_acc, A_local*B_acc + B_local)
        A_full = A_local * A_acc[None, :]
        B_full = A_local * B_acc[None, :] + B_local

        H = A_full * h0[None, :] + B_full
        o_ptrs = out_ptr + pid_b * stride_o_b + offs_d[None, :] * stride_o_d + offs_t[:, None] * stride_o_t
        tl.store(o_ptrs, H, mask=load_mask)

        # Update the carry to the composition of this tile = its last valid row.
        #   last_valid_idx = max valid local index (BLOCK_T-1 for full tiles).
        last_idx = tl.max(tl.where(t_mask, idx, -1))          # scalar
        is_last = idx == last_idx
        A_acc = tl.sum(tl.where(is_last[:, None], A_full, 0.0), axis=0)  # (BLOCK_D,)
        B_acc = tl.sum(tl.where(is_last[:, None], B_full, 0.0), axis=0)


def _scan_forward(a: Tensor, b: Tensor, h0: Tensor) -> Tensor:
    """Run the Triton kernel over the full (already upcast) sequence (no autograd)."""
    B, T, D = a.shape
    out = torch.empty_like(a)
    BLOCK_D = min(D, 32) if D > 0 else 1
    BLOCK_D = triton.next_power_of_2(BLOCK_D)
    # Kept small so the associative_scan shared-memory footprint (roughly
    # BLOCK_T * BLOCK_D * 4 bytes * 2) stays under the ~96 KiB hardware limit.
    BLOCK_T = min(triton.next_power_of_2(T), 256)
    N_TILES = triton.cdiv(T, BLOCK_T)
    grid = (B, triton.cdiv(D, BLOCK_D))
    _fused_scan_kernel[grid](
        a, b, h0, out,
        T, D,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        h0.stride(0), h0.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, N_TILES=N_TILES, num_warps=4,
    )
    return out


class _FusedScanFunction(torch.autograd.Function):
    """Autograd for the associative scan ``h_t = A_t h_{t-1} + b_t``.

    Backward (standard linear-recurrence adjoint)::

        g_t     = dH_t + A_{t+1} * g_{t+1}      (reverse suffix scan of dH with A)
        db_t    = g_t
        dA_t    = g_t * h_{t-1}                 (h_{-1} = h0)
        dh0     = A_0 * g_0

    ``h_{t-1}`` is the exclusive prefix of the recomputed forward states.
    """

    @staticmethod
    def forward(ctx, a, b, h0):
        if a.ndim != 3 or b.ndim != 3:
            raise ValueError(f"fused_scan expects 3-D inputs (B, T, D); got a.ndim={a.ndim}, b.ndim={b.ndim}")
        if a.shape != b.shape:
            raise ValueError(f"a and b must have equal shape; got {tuple(a.shape)} vs {tuple(b.shape)}")
        B, T, D = a.shape
        if T < 1:
            raise ValueError(f"sequence length T must be >= 1; got {T}")
        if h0.shape != (B, D):
            raise ValueError(f"h0 must have shape ({B}, {D}); got {tuple(h0.shape)}")

        # CPU (or non-CUDA) inputs: the Triton kernel requires CUDA, so fall
        # back to the exact pure-PyTorch reference (still fully differentiable).
        if not a.is_cuda:
            return parallel_scan(a, b, h0)

        a = a.contiguous()
        b = b.contiguous()
        h0 = h0.contiguous()

        dtype = a.dtype
        compute_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32

        # Upcast low precision to fp32 for the scan itself (matches reference).
        H = _scan_forward(a.to(compute_dtype), b.to(compute_dtype), h0.to(compute_dtype))

        ctx.save_for_backward(a, b, h0)
        return H.to(dtype)

    @staticmethod
    def backward(ctx, grad_output):
        a, b, h0 = ctx.saved_tensors
        dtype = a.dtype
        cd = torch.float32 if dtype not in (torch.float32, torch.float64) else dtype

        gH = grad_output.to(cd)
        a_c = a.to(cd)
        b_c = b.to(cd)
        h0_c = h0.to(cd)
        T = a.shape[1]

        # --- reverse suffix scan of dH with weights a --------------------
        # Define f_k = g[:, T-1-k] (the adjoint partial sums).  It obeys
        #   f_k = dH[:, T-1-k] + a[:, T-k] * f_{k-1},  f_{-1} = 0.
        # With r_k = dH.flip(1)[:, k] and w_k = a[:, T-k] (w_0 arbitrary, as it
        # multiplies f_{-1} = 0), this is a standard forward scan.
        r = gH.flip(1)
        w = torch.zeros_like(a_c)
        if T > 1:
            w[:, 1:] = a_c[:, 1:].flip(1)   # w[:, k] = a[:, T-k]
        f = parallel_scan(w, r, torch.zeros_like(h0_c))   # (B, T, D)
        g = f.flip(1)                        # g[t] = dH[t] + a[t+1] g[t+1]

        # --- exclusive prefix state h_{t-1} ------------------------------
        A_pref, B_pref = _hillis_steele_scan(a_c, b_c)
        h_t = A_pref * h0_c[:, None, :] + B_pref                     # H (inclusive)
        h_prev = torch.cat([h0_c[:, None, :], h_t[:, :-1, :]], dim=1)  # h_{t-1}

        # --- gradients ---------------------------------------------------
        da = h_prev * g                     # dL/da_t = g_t * h_{t-1}
        db = g                              # dL/db_t = g_t
        dh0 = a_c[:, 0, :] * g[:, 0, :]     # dL/dh0 = a_0 * g_0

        return da.to(dtype), db.to(dtype), dh0.to(dtype)


def fused_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    r"""Parallel prefix scan of ``h_t = A_t * h_{t-1} + b_t`` over the full sequence.

    Drop-in replacement for :func:`stage9.ops.associative_scan.parallel_scan` that
    processes the *entire* ``(B, T, D)`` sequence in a single Triton kernel with
    no per-chunk Python loop.

    Parameters
    ----------
    a : torch.Tensor
        Gate coefficients, shape ``(B, T, D)``, values in ``(0, 1)``.
    b : torch.Tensor
        Additive inputs, shape ``(B, T, D)``.
    h0 : torch.Tensor
        Initial hidden state *before* step 0, shape ``(B, D)``.

    Returns
    -------
    torch.Tensor
        ``H`` of shape ``(B, T, D)`` with ``H[:, t] = A_t * H[:, t-1] + b_t``
        and ``H[:, 0] = A_0 * h0 + b_0``.  Exactly matches ``parallel_scan`` over
        the full sequence (a single global scan is provably equivalent to a
        per-chunk scan with carried state).

    Notes
    -----
    Half-precision inputs are upcast to fp32 inside the kernel (as the reference
    does) and cast back on store.  Back-propagation is supported via an explicit
    ``torch.autograd.Function`` adjoint.  Non-CUDA inputs fall back to the
    pure-PyTorch reference.
    """
    if not a.is_cuda:
        # Non-CUDA fallback: the Triton kernel requires CUDA.  Route directly to
        # the pure-PyTorch reference (avoiding the custom Function entirely, so
        # its backward pass and save_for_backward are never involved on CPU).
        return parallel_scan(a, b, h0)
    return _FusedScanFunction.apply(a, b, h0)
