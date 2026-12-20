# EIGRN-Human (m5) — Optimized Prototype Report

Working prototype: `stage9/experimental/` (self-contained; no shared files under
`stage9/src/` were modified). Entry point:

```python
from opt_m5 import make_optimized_eigrn_human, patch_model
model = make_optimized_eigrn_human(vocab_size=16384, device="cuda")
```

`patch_model` replaces the block `forward` and model `_core_forward` on an
existing `EIGRN` instance, keeping parameter names / state_dict identical so
numerical comparison uses the same weights.

## Optimizations implemented

### Algorithmic / graph-level exact simplifications
1. **Remove duplicate memory read**: m5 reference called `_read_raw` once for
   `logits` and again inside `read_chunk`; now one read per chunk.
2. **Hoist affine scan out of the chunk loop**: memory read/write/gating do not
   depend on the carried hidden state `h`; all chunk biases `A_t,b_t` are
   computed first, then one global `(B,T,D)` scan per layer replaces `S` chunk
   scans.  Triton forward + Triton reverse-suffix backward replace the baseline
   pure-PyTorch Hillis–Steele backward (`torch.cat` storm).
3. **Detached memory update under `torch.no_grad()`**: the carried state is
   detached every chunk in the reference, so the write graph is dead work.
   `W_k`/`K_in` is detached early (its gradient is `None` in the baseline
   under the detach policy).
4. **Fused projections**: `W_u,W_a,W_q,W_k,W_c,W_beta` stacked into one
   `768 -> 1792` GEMM with full bias vector (cached across optimizer updates
   via parameter `_version`); SwiGLU `w_gate,w_up` stacked into one
   `768 -> 6144` GEMM.
5. **Fused controller/co-activation**: STE masks stay at `(B,C,G)`; D-channel
   expansion done by reshape-broadcast (no `repeat_interleave` allocations);
   `controller(P_s)` only supplies a detached sparsity count.
6. **Post-loop full-sequence aux/sparsity reductions**: P_s, hard-block count,
   cosine and key-alignment sums computed once per layer over `(B,T,...)`
   instead of per chunk, eliminating per-chunk slices (e.g. `beta`) and
   autograd nodes.
7. **Temporal lookup table** for fresh memory states: integer `dt` values are
   in `[0,S-2]` or clamp to `1e6`; evaluate the tiny `phi` MLP once per layer
   on `(S+1)` values and gather per chunk (gradients flow through gather).
8. **Fused RMSNorm** (`F.rms_norm` no-affine + affine multiply preserving
   reference bf16->fp32 promotion) and **scalar aux sums** avoiding full `cat`
   of `p_soft/m_eff/cos/conf`.

### Triton kernels (validated with interpreter + GPU checks)
- `opt_kernels.py` (adapted from the validated kernel-agent prototype,
  extended with bf16-autocast emulation and fp32 forward-state save for dA):
  - `fused_read_m5`: read logits (QK^T + age/temporal slot bias) + thresholded
    softmax `W` + surprise in one kernel; fused backward for `dQ` and
    `dtime_score`.
  - `fused_write_m5`: two forward-only kernels for augmented `[dM|dK]`
    contraction and decay/clamp/RMSNorm/age-reset/top-k LRU scatter/timestamps.
  - `fused_scan_triton`: Triton forward + Triton reverse-suffix backward.
- `opt_gate.py`: one forward + one backward Triton kernel for the coactivation
  STE gate `b = V * (m_tok + gain*m_mem)` and its `dV/dPt/dPmem/dSurprise`.
- `opt_cos.py`: one forward + one backward Triton kernel for row-wise cosine
  similarity of `(Q_norm, K_matched)` (replaces two `F.normalize` + mul + sum).

## Numerical verification

CPU fp32 small m5 config (`--small --batch 1 --seq 64 --chunk-size 16`; also
multi-chunk `seq=320,chunk=64`, `batch=2,seq=512,chunk=128` and
`seq=1024,chunk=256`):
- logits max abs `1.4e-6 .. 2.1e-6`, loss diff `0`, aux/sparsity match
- gradient max abs `1.2e-8 .. 5e-8`

GPU fp32 small config: logits max abs `1.55e-6`, loss diff `4.8e-7`,
grad max abs `4.5e-8`, aux/sparsity match.

GPU bf16 autocast small config: logits max abs `0.039` (mean `0.0051`),
CE loss diff `4.9e-4`; compiled (`fullgraph=True` default mode) matcher:
logits max abs `0.035`, CE loss diff `2.4e-4`.

Stateful sanity: `prefill(chunk_size=1)` matches 8x `step()` within `1.2e-6`
logits (CPU).

## Benchmark results

Locked GPU runs (`stage9/tools/gpu_lock.py run --min-free-gib ...`), canonical
m5 config (`vocab=16384, d=768, L=16, G=64, d_k=64, N=128, chunk_size=256`),
bf16 autocast, forward + CE + backward (no optimizer unless noted), random
inputs, 1 warmup + timed steps:

| workload | baseline ms/step | opt ms/step | speedup | baseline tok/s | opt tok/s | baseline VRAM | opt VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| B=2, T=1024 | 273.35 | 75.30 | **3.63x** | 7,492 | **27,196** | 4.12 GB | 4.06 GB |
| B=4, T=1024 | 284.68 | 101.73 | **2.80x** | 14,388 | **40,264** | 6.76 GB | 6.25 GB |
| B=2, T=1024 + AdamW | 293.55 | 95.59 | **3.07x** | 6,977 | **21,425** | 4.70 GB | 4.65 GB |
| B=2, T=512 | 148.78 | 53.58 | **2.78x** | 6,883 | **19,112** | 2.79 GB | 2.96 GB |

(Note: at B=4 the optimized variant reaches ~40k tok/s and 6.25 GB vs the
transformer m0 baseline at B=8/T=1024 of ~47k tok/s / 7.24 GB from the
architecture agent's profile; eager m5 baseline is launch-bound and barely
scales from B=2 to B=4, while the optimized variant scales with tokens.)

Numerical checks in the same runs:
- GPU fp32 small config: logits max abs `1.55e-6`, loss diff `4.8e-7`,
  grad max abs `4.5e-8`, sparse/key-align aux exact to `~2e-7`, sparsity equal.
- GPU bf16 autocast small config: logits max abs `0.039`, mean `0.0051`,
  CE loss `5.41406 -> 5.41455` (diff `4.9e-4`), sparsity `0.2881 -> 0.2891`.



### torch.compile results

`torch.compile(model, ...)` is a no-op for EIGRN because training calls
`model.forward_train` (there is no `nn.Module.forward`).  Compiling the real
entry point `torch.compile(model.forward_train, fullgraph=True, mode="default")`
works with the optimized prototype (weights are rebuilt inside the graph, and
fresh-state training keeps a stateless local step base so no Python counter
mutations are traced).  Default mode is used because reduce-overhead CUDA
graphs conflict with sparsity buffer mutation.

| workload | eager baseline | eager opt | compiled baseline | compiled opt | compiled opt tok/s | compiled opt VRAM |
|---|---:|---:|---:|---:|---:|---:|
| B=1, T=256 | - | 41.08 ms (6.2k tok/s, 2.17 GB) | - | **12.17 ms** | **21,027** | 1.86 GB |
| B=2, T=512 | 148.78 ms (6.88k, 2.79 GB) | 53.58 ms (19.1k, 2.96 GB) | 27.03 ms (37.9k, 2.26 GB) | **24.19 ms** | **42,337** | 2.36 GB |
| B=8, T=512 | - | - | 75.67 ms (54.1k, 4.19 GiB)* | **68.50 ms** | **59,799** | 4.99 GB |

(*Baseline compiled B=8/T=512 figure from the GPU profiling agent's
`perf_profile.py` run: 54.1k tok/s, 48.5 TFLOPS, matching m0 transformer
52.5k tok/s; the optimized compiled variant reaches 59.8k tok/s.)

Compile time scales with the unrolled chunk count `S` (fullgraph unrolls the
Python chunk loop and layers); for long `T` a per-chunk compiled helper or
piecewise compilation is recommended.  Compiled bf16 autocast small-config
equivalence check: logits max abs `0.035`, CE loss diff `2.4e-4`.

## Remaining bottlenecks / next steps
- Eager B=2/T=1024 profile: CUDA self ~45ms vs 75ms wall; remaining CPU
  overhead is mostly autograd `SliceBackward` (352 calls), `copy_` from
  chunk-slice `.contiguous()` in kernels, and Python dispatch.  Compiled
  fullgraph (`forward_train`) removes most of this (2.2x at B=2/T=512,
  3.4x at B=1/T=256).
- Compile time scales with the unrolled chunk count `S`; long contexts
  (e.g. T=1024/2048+) should compile a per-chunk helper or use piecewise
  compilation; compiled default mode works, reduce-overhead CUDA graphs
  conflict with sparsity buffer mutation.
- Optional next wins: aux-skip when `aux_weight == 0` (key_align/cos still in
  the graph currently), chunk-stride support inside kernels to remove copy_
  kernels, and fusing `P_mem|K_matched` bmm epilogue into the read kernel.
- Semantic/quality flags found by other agents (W_k/W_beta gradient reachability,
  `gamma**256` wiping masks, all-below-threshold fallback marking all slots hit)
  were left unchanged for exact equivalence; see their reports.
