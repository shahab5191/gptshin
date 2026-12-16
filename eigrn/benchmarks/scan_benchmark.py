"""Benchmark the parallel scan vs. the naive sequential reference.

Times ``parallel_scan`` (parallel prefix scan) against ``_naive_sequential``
(an ``O(T)`` Python loop) across increasing sequence lengths and prints a table
demonstrating sublinear step scaling for the parallel implementation.

Usage::

    uv run python benchmarks/scan_benchmark.py [--device cuda|cpu] [--bf16]
"""

from __future__ import annotations

import argparse
import time

import torch

from eigrn.ops.associative_scan import _naive_sequential, parallel_scan

SEQUENCE_LENGTHS = [64, 512, 4096]


def _best_time(fn, *args, warmup=3, repeats=10):
    """Return the minimum wall-clock time (milliseconds) over ``repeats`` runs."""
    # Warm up (also amortizes CUDA context / kernel compilation costs).
    for _ in range(warmup):
        fn(*args)
    if args[0].is_cuda:
        torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        if args[0].is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(*args)
        if args[0].is_cuda:
            torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def main():
    parser = argparse.ArgumentParser(description="Benchmark EIGRN parallel scan")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--bf16", action="store_true", help="use bfloat16 instead of float32")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        args.device = "cpu"

    dtype = torch.bfloat16 if args.bf16 else torch.float32

    print(f"Device: {args.device}   dtype: {dtype}")
    print(f"{'T':>6} | {'naive (ms)':>12} | {'parallel (ms)':>14} | {'speedup':>8} | {'steps (log2)':>12}")
    print("-" * 64)

    results = {}
    for T in SEQUENCE_LENGTHS:
        B, D = 4, 64
        g = torch.Generator(device=args.device).manual_seed(0)
        a = torch.empty(B, T, D, dtype=dtype, device=args.device).uniform_(0.05, 0.95, generator=g)
        b = torch.empty(B, T, D, dtype=dtype, device=args.device).uniform_(-1, 1, generator=g)
        h0 = torch.empty(B, D, dtype=dtype, device=args.device).uniform_(-1, 1, generator=g)

        t_naive = _best_time(_naive_sequential, a, b, h0)
        t_par = _best_time(parallel_scan, a, b, h0)
        speedup = t_naive / t_par if t_par > 0 else float("inf")
        # Number of parallel (doubling) steps is floor(log2(T)).
        steps = max(1, T.bit_length() - 1)

        results[T] = (t_naive, t_par, speedup)
        print(
            f"{T:>6} | {t_naive:>12.3f} | {t_par:>14.3f} | {speedup:>7.1f}x | {steps:>12}"
        )

    # Sublinear-scaling report: the parallel scan has O(log2(T)) dependency
    # depth vs. the sequential loop's O(T).  We print the parallel step count
    # (floor(log2(T))) and the measured GPU speedup.  A flat/sublinear wall-time
    # profile on GPU (where launches dominate) is the expected signature; on CPU
    # the O(T) data movement of the functional Hillis--Steele construction limits
    # wall-clock gains but the dependency depth is still O(log T).
    print("-" * 64)
    n_lo = results[SEQUENCE_LENGTHS[0]][1]
    n_hi = results[SEQUENCE_LENGTHS[-1]][1]
    print(
        f"Parallel dependency depth: ceil(log2(T)) = "
        f"{[max(1, t.bit_length() - 1) for t in SEQUENCE_LENGTHS]} for T = {SEQUENCE_LENGTHS} "
        f"-> O(log T), sublinear in T."
    )
    print(
        f"Wall-clock: parallel {n_lo:.3f} -> {n_hi:.3f} ms over T "
        f"{SEQUENCE_LENGTHS[0]} -> {SEQUENCE_LENGTHS[-1]} ({n_hi / n_lo:.1f}x) "
        f"vs. naive {results[SEQUENCE_LENGTHS[0]][0]:.3f} -> "
        f"{results[SEQUENCE_LENGTHS[-1]][0]:.3f} ms."
    )


if __name__ == "__main__":
    main()
