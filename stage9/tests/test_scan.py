"""Tests for :mod:`stage9.ops.associative_scan`.

Validates that the parallel prefix scan matches the naive sequential recurrence
in both the forward and backward pass for fp32 and bf16, across arbitrary batch
sizes, sequence lengths (including non-power-of-two and ``T == 1``) and widths.
"""

from __future__ import annotations

import pytest
import torch

from stage9.ops.associative_scan import _naive_sequential, parallel_scan


def _make_inputs(B, T, D, dtype, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    # a in the open interval (0, 1): sample in [0.05, 0.95] to respect the gate contract.
    a = torch.empty(B, T, D, dtype=dtype, device=device).uniform_(0.05, 0.95, generator=g)
    b = torch.empty(B, T, D, dtype=dtype, device=device).uniform_(-1.0, 1.0, generator=g)
    h0 = torch.empty(B, D, dtype=dtype, device=device).uniform_(-1.0, 1.0, generator=g)
    return a, b, h0


_FORWARD_CASES = [
    (2, 1, 4),   # single step (decode)
    (2, 64, 4),  # chunk size
    (2, 512, 4), # full sequence
    (3, 100, 7), # non-power-of-two T, non-square D
    (1, 4096, 1),
]


@pytest.mark.parametrize("B,T,D", _FORWARD_CASES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5)])
def test_forward_match_fp32(B, T, D, dtype, tol):
    a, b, h0 = _make_inputs(B, T, D, dtype, "cpu")
    expected = _naive_sequential(a, b, h0)
    actual = parallel_scan(a, b, h0)
    assert actual.shape == (B, T, D)
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("B,T,D", [(2, 64, 4), (2, 512, 4), (3, 100, 7)])
def test_forward_match_bf16(B, T, D):
    # bf16 only keeps ~3 significant decimal digits, so a multiplicative scan
    # accumulated *in* bf16 drifts on its own.  We therefore validate the bf16
    # kernel against a higher-precision (fp32) sequential reference: both are
    # rounded to bf16 for the comparison, which isolates the kernel's own error.
    a, b, h0 = _make_inputs(B, T, D, torch.bfloat16, "cpu")
    expected = _naive_sequential(a.float(), b.float(), h0.float()).to(torch.bfloat16)
    actual = parallel_scan(a, b, h0)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_backward_match_fp32():
    B, T, D = 2, 128, 5
    a, b, h0 = _make_inputs(B, T, D, torch.float32, "cpu")

    a_ref, b_ref, h0_ref = a.clone(), b.clone(), h0.clone()
    a_ref.requires_grad_(True)
    b_ref.requires_grad_(True)
    h0_ref.requires_grad_(True)
    ref = _naive_sequential(a_ref, b_ref, h0_ref)
    loss_ref = (ref**2).sum()
    loss_ref.backward()

    a_par, b_par, h0_par = a.clone(), b.clone(), h0.clone()
    a_par.requires_grad_(True)
    b_par.requires_grad_(True)
    h0_par.requires_grad_(True)
    par = parallel_scan(a_par, b_par, h0_par)
    loss_par = (par**2).sum()
    loss_par.backward()

    torch.testing.assert_close(a_par.grad, a_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b_par.grad, b_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h0_par.grad, h0_ref.grad, atol=1e-5, rtol=1e-5)


def test_backward_match_bf16():
    B, T, D = 2, 128, 5
    a, b, h0 = _make_inputs(B, T, D, torch.bfloat16, "cpu")

    # As with the forward test, compare gradients against a higher-precision
    # (fp32) reference so we validate the kernel's own gradient rather than the
    # sequential loop's bf16 rounding noise.
    a_ref = a.float().requires_grad_(True)
    b_ref = b.float().requires_grad_(True)
    h0_ref = h0.float().requires_grad_(True)
    ref = _naive_sequential(a_ref, b_ref, h0_ref)
    (ref**2).sum().backward()

    a_par = a.clone().requires_grad_(True)
    b_par = b.clone().requires_grad_(True)
    h0_par = h0.clone().requires_grad_(True)
    par = parallel_scan(a_par, b_par, h0_par)
    (par**2).sum().backward()

    torch.testing.assert_close(a_par.grad.float(), a_ref.grad, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(b_par.grad.float(), b_ref.grad, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(h0_par.grad.float(), h0_ref.grad, atol=1e-2, rtol=1e-2)


def test_does_not_mutate_inputs():
    a, b, h0 = _make_inputs(2, 64, 4, torch.float32, "cpu")
    a_c, b_c, h0_c = a.clone(), b.clone(), h0.clone()
    parallel_scan(a, b, h0)
    assert torch.equal(a, a_c)
    assert torch.equal(b, b_c)
    assert torch.equal(h0, h0_c)


def test_shape_validation():
    with pytest.raises(ValueError):
        parallel_scan(torch.rand(2, 3), torch.rand(2, 3), torch.rand(2))
    with pytest.raises(ValueError):
        parallel_scan(torch.rand(2, 3, 4), torch.rand(2, 5, 4), torch.rand(2, 4))
    with pytest.raises(ValueError):
        parallel_scan(torch.rand(2, 0, 4), torch.rand(2, 0, 4), torch.rand(2, 4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_gpu_match(dtype, tol):
    B, T, D = 2, 512, 8
    a, b, h0 = _make_inputs(B, T, D, dtype, "cuda")
    expected = _naive_sequential(a, b, h0)
    actual = parallel_scan(a, b, h0)
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
