# Stage 9 experimental optimized EIGRN-Human (m5)

Self-contained experimental prototype (does not modify `stage9/src/`).  It
patches an existing `EIGRN` instance in place so parameter names and
state_dicts remain identical to the Stage 9 baseline, enabling direct
numerical comparison.

## Files

- `opt_kernels.py` — fused Triton kernels (adapted/validated from
  `stage9/ideas/perf_kernels_proto.py`):
  - `fused_read_m5`: one kernel per chunk for read logits (content +
    age/temporal slot bias) + thresholded softmax `W` + surprise, with a fused
    Triton backward for `dQ` and `dtime_score`.
  - `fused_write_m5`: forward-only (`no_grad`) two-kernel memory write:
    augmented `[dM|dK]` contraction + fused decay/clamp/RMSNorm/LRU
    scatter/timestamps.
  - `fused_scan_triton`: global affine scan with Triton forward + Triton
    reverse-suffix backward (saves fp32 forward states for accurate `dA`).
  - `temporal_score_fast`: elementwise rewrite of the K=1 temporal MLP.
- `opt_gate.py` — fused Triton co-activation STE gate (one forward + one
  backward kernel instead of ~15-25 elementwise launches/chunk).
- `opt_cos.py` — fused Triton row-wise cosine similarity for the key-alignment
  aux (replaces two `F.normalize` + mul/sum and their autograd ops).
- `opt_m5.py` — optimized m5 block/model path:
  - one read per chunk (removes duplicate `_read_raw`),
  - one stacked projection GEMM `D -> 1792` (cached across optimizer updates),
  - fused SwiGLU gate+up GEMM + fused RMSNorm,
  - reshape/broadcast STE co-activation gate (no `repeat_interleave`),
  - fused `P_mem | K_matched` bmm and vectorized/CPU fallback write,
  - scalar aux/sparsity accumulation (no per-chunk sequence concatenations),
  - global scan hoisted out of the chunk loop,
  - post-loop full-sequence aux/sparsity reductions (no per-chunk slice of
    `beta`, P_s or cosine; fewer SliceBackward nodes),
  - memory update detached (`no_grad`), early detach of `K_in` (W_k has no
    gradient under the reference detach policy).
- `opt_scan.py` — standalone prototype scan (Triton reverse suffix scan);
  superseded in the model path by `opt_kernels.fused_scan_triton`.
- `compare_m5.py` — numerical equivalence check vs baseline m5 (logits, aux,
  sparsity, parameter gradients).
- `bench_m5.py` — short locked GPU/CPU training micro-step benchmark
  (tokens/s, ms/step, peak VRAM, optional profiler).

## Example usage

```bash
# CPU equivalence
eigrn/.venv/bin/python stage9/experimental/compare_m5.py \
    --small --batch 1 --seq 64 --chunk-size 16

# GPU equivalence + benchmark (always wrapped in the shared lock)
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
    eigrn/.venv/bin/python stage9/experimental/compare_m5.py \
    --small --batch 1 --seq 64 --chunk-size 16 --device cuda

python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
    eigrn/.venv/bin/python stage9/experimental/bench_m5.py \
    --impl baseline --batch 2 --seq 1024 --warmup 1 --steps 3

python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
    eigrn/.venv/bin/python stage9/experimental/bench_m5.py \
    --impl opt --batch 2 --seq 1024 --warmup 1 --steps 3

# torch.compile the real training entry point (forward_train, fullgraph=True)
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
    eigrn/.venv/bin/python stage9/experimental/bench_m5.py \
    --impl opt --batch 2 --seq 512 --warmup 1 --steps 3 --compile
```

`opt_m5.compile_forward_train(model)` is the equivalent helper for external
training scripts.  Note that compiling `model` is a no-op for EIGRN because
training calls `forward_train` (not `nn.Module.forward`).

See `results.md` and `stage9/ideas/perf_optimized_prototype.md` for measured
results and design notes.
