"""Parallel prefix scan for the EIGRN recurrence.

We implement an exact, fully differentiable parallel prefix scan for the first
order linear recurrence

    h_t = a_t * h_{t-1} + b_t          (element-wise multiplicatation)

with an arbitrary initial state ``h_0``.  This is the core primitive behind the
EIGRN gating update and is described by the associative binary operator

    (a2, b2) . (a1, b1) = (a2 * a1, a2 * b1 + b2)

where ``(a1, b1)`` is applied *before* ``(a2, b2)``.  Composing the per-step
operators ``(a_t, b_t)`` in order yields a single operator ``(A_T, B_T)`` such
that

    h_T = A_T * h_0 + B_T.

Computing these composite operators for every prefix ``t`` in parallel is
exactly a prefix scan over the associative operator above.

The implementation uses a Hillis--Steele (doubling) scan which is exact (no
division, unlike closed-form cumprod/cumsum approaches), runs in ``O(log T)``
parallel steps, supports arbitrary ``T`` (not just powers of two), and is a
pure composition of differentiable element-wise tensor operations so it
back-propagates gradients identically to the naive sequential recurrence.

Conventions
-----------
* ``a`` must lie in the open interval ``(0, 1)`` (it is a gate).  We do *not*
  clamp here: the operator is numerically stable for ``0 < a <= 1`` (no
  divisions are performed, so ``a == 0`` cannot produce NaNs).  Values outside
  ``(0, 1]`` are technically supported by the math but semantically invalid for
  a gate; callers are expected to respect the documented contract.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor


def _ceil_log2(n: int) -> int:
    """Return ``ceil(log2(n))`` for ``n >= 1`` (the number of doubling steps)."""
    return max(0, (n - 1).bit_length())


def _associative_combine(
    a_left: Tensor, b_left: Tensor, a_right: Tensor, b_right: Tensor
) -> Tuple[Tensor, Tensor]:
    r"""Apply the associative operator to two operators ``(a, b)``.

    Given ``left = (a_left, b_left)`` applied *before* ``right = (a_right, b_right)``,
    the composition is::

        a_out = a_left * a_right
        b_out = a_right * b_left + b_right

    All arguments are ``(B, *)`` tensors and the operation is element-wise, so it
    batches cleanly over the batch / feature axes.
    """
    a_out = a_left * a_right
    b_out = a_right * b_left + b_right
    return a_out, b_out


def _hillis_steele_scan(a: Tensor, b: Tensor) -> Tuple[Tensor, Tensor]:
    r"""Inclusive prefix scan of the ``(a_t, b_t)`` operators along the time axis.

    Parameters
    ----------
    a, b : torch.Tensor
        Element-step gate and bias of shape ``(B, T, D)``.

    Returns
    -------
    A_pref, B_pref : torch.Tensor
        Shape ``(B, T, D)``.  ``(A_pref[:, t], B_pref[:, t])`` is the composition
        of the operators ``(a_0, b_0) ... (a_t, b_t)`` so that
        ``h_t = A_pref[:, t] * h_0 + B_pref[:, t]``.

    Notes
    -----
    The scan is written purely functionally (no in-place slice assignment) so it
    composes cleanly with autograd: every intermediate is a fresh tensor and the
    inputs are never mutated.
    """
    A = a
    Bb = b

    T = a.shape[1]

    # Doubling scan.  After iteration ``d`` each position ``t`` holds the
    # composite operator over the window ``(t - 2**(d+1) + 1, t]``.  Combining
    # position ``t`` with ``t - 2**d`` therefore doubles the window length.
    # Indices ``[0, offset)`` already hold their final prefix, so we keep them
    # fixed and only recompute the tail, reconstructing the array via ``cat``.
    for d in range(_ceil_log2(T)):
        offset = 1 << d
        if offset >= T:
            break

        a_new_tail, b_new_tail = _associative_combine(
            A[:, :-offset], Bb[:, :-offset], A[:, offset:], Bb[:, offset:]
        )
        A = torch.cat([A[:, :offset], a_new_tail], dim=1)
        Bb = torch.cat([Bb[:, :offset], b_new_tail], dim=1)

    return A, Bb


def parallel_scan(a: Tensor, b: Tensor, h0: Tensor) -> Tensor:
    r"""Parallel prefix scan of the recurrence ``h_t = a_t * h_{t-1} + b_t``.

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
        Hidden states ``H`` of shape ``(B, T, D)`` where ``H[:, t]`` is the state
        after consuming ``a_t, b_t`` (i.e. ``H[:, 0] = a_0 * h0 + b_0``).

    Notes
    -----
    The returned tensor is a differentiable composition of element-wise
    operations; back-propagation matches the naive sequential recurrence.
    Inputs are never mutated.
    """
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(
            f"parallel_scan expects 3-D inputs (B, T, D); got a.ndim={a.ndim}, b.ndim={b.ndim}"
        )
    if a.shape != b.shape:
        raise ValueError(f"a and b must have equal shape; got {tuple(a.shape)} vs {tuple(b.shape)}")
    B, T, D = a.shape
    if T < 1:
        raise ValueError(f"sequence length T must be >= 1; got {T}")
    if h0.shape != (B, D):
        raise ValueError(f"h0 must have shape ({B}, {D}); got {tuple(h0.shape)}")

    # Half-precision dtypes (fp16/bf16) only carry ~3 significant decimal digits,
    # which makes a long multiplicative scan drift beyond the required accuracy
    # when accumulated in the low precision itself.  Upcast to fp32 for the scan
    # (a standard, exact technique) and cast the result back to the input dtype.
    dtype = a.dtype
    compute_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float32

    A_pref, B_pref = _hillis_steele_scan(a.to(compute_dtype), b.to(compute_dtype))
    h0 = h0.to(compute_dtype).unsqueeze(1)  # (B, 1, D) -> broadcast over time
    H = A_pref * h0 + B_pref
    return H.to(dtype)


def _naive_sequential(a: Tensor, b: Tensor, h0: Tensor) -> Tensor:
    r"""Naive ``O(T)`` sequential reference implementation (for testing/benchmarking).

    Iterates the recurrence ``h = a_t * h + b_t`` one step at a time.  This is
    the ground truth against which the parallel scan is checked.
    """
    B, T, D = a.shape
    H = torch.empty_like(a)
    h = h0
    for t in range(T):
        h = a[:, t] * h + b[:, t]
        H[:, t] = h
    return H
