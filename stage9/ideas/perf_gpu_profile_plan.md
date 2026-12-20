# Stage 9 — EIGRN-Human (m5) GPU utilization diagnosis & benchmarking plan

**Date:** 2026-12-18  
**Hardware:** NVIDIA GeForce RTX 5070 Ti, 15.53 GiB usable VRAM, 70 SMs, CC 12.0  
**Software:** `torch 2.15.0+cu132`, CUDA 13.2, Triton 3.9.0 (`eigrn/.venv/bin/python`)  
**Companion script:** `stage9/ideas/perf_profile.py` (read-only consumer of `stage9/src`; source only; no shared-source edits)

---

## TL;DR — top findings

1. **The `--compile` flag in `stage9/src/stage9/train.py` is a no-op.** `train.py:230-231` does `model = torch.compile(model, fullgraph=True)`, which compiles `nn.Module.forward`; `EIGRN` has **no `forward`**, and training calls `model.forward_train(...)` (`train.py:296`), which is forwarded to the original uncompiled module. Measured at `B=2, T=512`: model-target compile `140.16 ms` vs eager `138.92 ms` (no change).
2. **Compiling the actual entry point (`torch.compile(model.forward_train, fullgraph=True)`) is the single biggest win in this diagnosis.** It works with **zero graph breaks / no fallback**, reducing `B=2,T=512` from `138.9 ms` to `26.3 ms` (**5.3× faster**, `7.4k → 38.9k tok/s`) and `B=8,T=512` from `181.8 ms` to `75.7 ms` (**2.4×**, `22.5k → 54.1k tok/s`, `48.5 TFLOPS`), matching the m0 transformer (`52.5k tok/s`, `48.8 TFLOPS` at the same `B=8,T=512`).
3. **Eager m5 is launch/Python/memory-traffic bound, not FLOP-bound.** Analytic dense-matmul work is nearly identical to m0 (~0.895 vs ~0.931 GFLOP/token fwd+bwd at `T=512`; ~0.895 vs ~0.956 at `T=1024`), yet eager m5 achieves only `6.6–20.2 TFLOPS` vs m0 `45–49 TFLOPS`. At `B=2,T=512`, torch.profiler recorded **17,479 CUDA events** for m5 vs **1,485** for m0 (**11.8×**), and **92,518 CPU events** vs **8,299** (**11.1×**).
4. **The fixed cost is in the `S = ceil(T/C)` chunk loop (×16 layers), not in the projections/FFN.** Eager m5 forward time is almost constant across micro-batch: `76.8 ms` (`B=1`) → `83.1` (`B=2`) → `88.6` (`B=4`) → `95.9 ms` (`B=8`) at `T=512`. Chunk-size sweep at `B=2,T=512`: `C=256 (S=2)=138.9 ms`, `C=128 (S=4)=252.1 ms`, `C=64 (S=8)=468.0 ms` → **≈55 ms per extra `S` increment**, i.e. **≈3.4 ms per layer-chunk** (fwd ≈2.1 ms, bwd ≈1.4 ms).
5. **m5 forces the pure-PyTorch memory path (`can_fuse=False`)** because every human extension violates the fusion predicate (`temporal_memory`, `read_threshold`, `write_topk>1`, `write_threshold>0`, `coactivate`). It also computes `_read_raw()` **twice per chunk** (explicitly at `eigrn.py:392`, and again inside `read_chunk()` at `episodic_memory.py:321/393`), runs the memory update in the autograd graph even though its result is immediately detached, and materializes chunks/tensors for aux stats even when `aux_weight == 0` (the default).
6. **The `fused_scan` backward is pure-PyTorch Hillis–Steele:** 2 scans × 8 doubling iterations × 2 `cat`s per chunk-layer = **1,024 `CatArrayBatchedCopy` kernels** at `B=2,T=512,S=2,L=16`; profiler recorded **1,056** total (1,024 + 32 other cats), plus 1,171 `fp32→bf16` casts and 675 `bf16→fp32` casts. Estimated Hillis–Steele backward traffic alone is ~9.6 GB/microstep at `B=2,T=512`, ~48 GB/microstep at `B=5,T=1024`.
7. **Actual config is `chunk_size=256`, not the `C=64` mentioned in several docstrings/README.** Stage 9 `EIGRNConfig.chunk_size` default is 256 and `stage9.config.eigrn_human_config()` does not override it. Also `stage9/train.py` defaults to the 300M `EIGRNConfig` (d=1024, L=19) unless `--model` JSON is supplied; it does not default to m5 via `config.py`.
8. **Eager m5 at the harness micro-batch (`B=8`) reproduces the published baseline** (`22.5k tok/s` microstep-only vs `22.4k` in `m5_eigrn_human_metrics.jsonl`), so the microbenchmark harness is trustworthy. The gap to transformer is an implementation/execution gap, not a model-size gap.

---

## 1. Configuration and execution path (verified from source)

### 1.1 Canonical m5 config (`stage9/src/stage9/config.py`)

```text
vocab_size=16384, d_model=768, n_layers=16, g_blocks=64, d_k=64,
n_slots=128, top_r=4
use_memory=True, temporal_memory=True, read_threshold=0.5,
write_topk=3, write_threshold=0.3, coactivate=True
```

Derived actual config values from `EIGRNConfig` defaults:

- **`chunk_size = 256`** (docstring line 31 says `64`; `stage9.config` does not override; `eigrn/benchmarks/eval_suite.py:450` comment also says default 64 — stale).
- `use_fused_scan=True`, `use_fused_memory=True`, `grad_checkpointing=False`, `ffn_mult=4`, `tie_embeddings=True`.
- Parameter count: `147.877M` total including tied embedding (`12.58M`), **`135.29M` non-embedding**.
- For `T=512`: `S=2` chunks/layer → `32` layer-chunk iterations per forward. For `T=1024`: `S=4` → `64` layer-chunk iterations.

### 1.2 `can_fuse` predicate (`models/eigrn.py:347-355`)

```python
can_fuse = (
    self.use_fused_memory and self.use_memory
    and not self.memory.temporal
    and self.memory.read_threshold is None
    and self.memory.write_topk == 1
    and self.memory.write_threshold == 0.0
    and not self.coactivate
)
```

For m5 **every one of the five human flags falsifies it** → `can_fuse=False`. Per chunk the model executes:

1. `logits_s = memory._read_raw(Q_s, mem)` (`eigrn.py:392`)
2. `W_s, P_mem_s = memory.read_chunk(Q_s, mem)` (`eigrn.py:393`) — **recomputes `_read_raw` from scratch** (`episodic_memory.py:321`)
3. `surprise_s = memory.surprise(logits_s)` (`eigrn.py:394`)
4. `P_s` blend + `controller(P_s)` (always, even though coactivate then uses `controller(Pt_s)` and `controller(P_mem_s)` and discards `m_tilde_s`)
5. coactivate path: two extra controllers, two `repeat_interleave` expansions to `D=768`, conf gain
6. `fused_scan(A_s, b_s, h)` — one Triton kernel **per chunk**, not per full sequence
7. `K_matched = einsum(W_s, keys_read)`, `_cosine(Q_s, K_matched)` (aux `key_align` only)
8. `memory.update_chunk(K_s, write_mask, W_s, surprise_s, mem)` then `mem = mem.detach()`; the update output is detached, so **its autograd graph is dead** but the forward work and graph construction still run
9. append 5 tensors to per-layer lists; after loop `torch.cat` five times (`y, p_soft, m_eff, cos, conf`)

Outside the loop: RMSNorm1, 6 projection linears + sigmoid/RMS norm, residual + RMSNorm2 + SwiGLU FFN (3 linears).

### 1.3 Training loop (`stage9/src/stage9/train.py`)

- `forward_train(xb, yb)` returns logits `(B,T,V)` and `aux={"sparse","key_align"}`.
- `logits.reshape(-1,V)` is a view; `F.cross_entropy` materializes a `(B,T,V)` logits tensor (`bf16` under autocast: **32 KiB/token** → 134 MiB at `B=8,T=512`, 268 MiB at `B=8,T=1024`; CE may internally allocate fp32 intermediates).
- `aux_total = sum(v.float() for v in aux.values())` is computed **every microstep even when `args.aux_weight == 0.0`** (`train.py:298-299`), so the aux graph is still traversed by `backward()` with zero gradient.
- Host-sync / scalar patterns in the micro-step loop (`train.py:301-304`): `ce.item()`, `aux_total.item()`, `byte_len[yb].sum().item()` (a GPU reduction + host sync per microstep!), plus `get_sparsity()` `.item()` at logging and `clip_grad_norm_` `float(...)` once per optimizer step. `harness_core.train_model` has the same `ce.item()` / `byte_len[yb].sum().item()` per microstep (`eigrn/benchmarks/harness_core.py:192-194`).
- Per-layer `torch.tensor(stats.m_eff.numel(), device=device, dtype=torch.float32)` (`eigrn.py:628-630`) creates a fresh device scalar (H2D/allocation) **16 times per forward**.
- `stage9/train.py` default EIGRN config is `EIGRNConfig()` = `d_model=1024, n_layers=19, chunk_size=256` (300M), **not** `eigrn_human_config()`; running m5 training via `stage9-train` requires `--model` JSON with the m5 overrides. This does not affect `make_eigrn_human()` or the benchmark harness, but is a config trap for reproducing m5 through `train.py`.

---

## 2. Static operator / kernel-launch and memory-traffic inventory

Counts below are per **layer-chunk** for the m5 (`can_fuse=False`) path. "Dispatched ops" are Python/torch-visible calls; "CUDA kernels" count elementwise/reduction/bmm/copy kernels launched (some composite ops decompose). Profiler reconciliation is in §2.3.

### 2.1 Outside the chunk loop (per layer, full sequence)

| Component | Code | Approx. CUDA kernels | Notes |
|---|---|---:|---|
| `norm1 = RMSNorm(x)` | `eigrn.py:178-203` | 6 | `pow(2), mean, add, sqrt, div, mul(weight)`; not fused in eager |
| `W_u`, `W_a`+sigmoid | `eigrn.py:332-333` | 2 linears + 1 sigmoid = 3 | cuBLAS + elementwise |
| `W_q`, `_rms_norm` | `eigrn.py:334` | 1 + 5 = 6 | |
| `W_k`, `_rms_norm` | `eigrn.py:335` | 1 + 5 = 6 | |
| `W_c`+sigmoid, `W_beta`+sigmoid | `eigrn.py:336-337` | 2+2 = 4 | |
| quantized `Q,K,P_tok,beta` etc. | — | 0 | slices are views; no copy |
| residual add | `eigrn.py:523` | 1 | |
| `norm2` | `eigrn.py:529` | 6 | |
| SwiGLU FFN | `eigrn.py:310-311,529` | gate lin + silu + up lin + mul + down lin + add = 6 | 3 GEMMs `(B·T,768)x(768,3072)` |
| **Subtotal** | | **~32–36** | plus autocast weight casts |
| End-of-layer `cat` | `eigrn.py:514-519` | **5 copy kernels** | `H`, `p_soft`, `m_eff`, `cos`, `conf` (`p_soft/m_eff` are `(B,T,G)`, `cos/conf` `(B,T)`) |

### 2.2 Inside the chunk loop (per layer-chunk, m5 reference path)

| Stage | Code | Dispatched ops (approx.) | Estimated CUDA kernels | Key inefficiencies |
|---|---|---:|---:|---|
| `_read_raw` first call | `eigrn.py:392`; `episodic_memory.py:233-261` | `einsum` qK, scale, age penalty mul/sub; temporal: `step_counter.float`, dt sub, 2 clamps, `log1p`, Linear 1→16, GELU, Linear 16→1, tanh, mul 4, add | **14–16** | tiny MLP/linear dispatches on `(B,1,N)`; `t_now` device scalar ops |
| `read_chunk` second `_read_raw` | `episodic_memory.py:321`, `eigrn.py:393` | **duplicate of above** | **14–16** | exact duplicate of logits computation |
| `top_r_weights` threshold branch | `episodic_memory.py:277-293` | `logits>=thr`, `full_like(-inf)`, `where`, `isfinite`, `any`, `zeros_like`, `where`, `softmax` | **8–10** | materializes `(B,C,N)` `-inf` and zero tensors; softmax over 128 slots |
| `P_mem` read | `episodic_memory.py:323`/`eigrn.py:388` | `einsum("bcn,bng->bcg")` | **1–3** | bmm |
| `surprise` | `episodic_memory.py:326-337` / `eigrn.py:394` | `max`, `logsumexp`, `exp`, sub | **5–6** | |
| gate blend `P_s` | `eigrn.py:409` | 4 elementwise | 4 | `P_s` only used for aux/stats in coactivate |
| `controller(P_s)` | `eigrn.py:417-419` | compare, cast, detach-sub, add, `repeat_interleave` to D | **5** | `m_tilde_s` is **unused** in coactivate; `m_eff_s` only for stats |
| `controller(Pt_s)`, `controller(P_mem_s)` | `eigrn.py:430-431` | same ×2 | **10** | two full `(B,C,64)→(B,C,768)` copies |
| coactivate combine | `eigrn.py:432-436` | `1-surprise`, clamp, `U*m_tok`, `U*m_mem`, `gain*mem`, add | **6** | conf computed twice (`:432` and `:448`) |
| `b_s = (1-A_s)*U_tilde_s` | `eigrn.py:439` | sub + mul | 2 | `1-A` could be precomputed once |
| `fused_scan` forward | `eigrn.py:441`; `ops/fused_scan.py:195-236` | `.contiguous()` (A_s slice!), `to(fp32)`×~3, Triton kernel, `to(bf16)` | **5–6** | Triton kernel **per chunk**; `A_s` is non-contiguous across batch → copy every chunk; fp32 full-tensor casts |
| `h = H_s[:, -1]` | `eigrn.py:442` | view | 0 | |
| `K_matched` + `_cosine` | `eigrn.py:446-447` | einsum; `F.normalize`×2 (reductions + div), mul, sum | **12–15** | aux-only (`key_align`); recomputes `F.normalize(Q_s)` every chunk |
| `conf_s = 1-surprise_s` | `eigrn.py:448` | sub | 1 | duplicate of `conf_s_here` |
| `update_chunk` decay/age/reinforce | `episodic_memory.py:370-400` | `gC*M`, `age+C`, `W.sum`, `(1-surp).clamp`, two 3-operand einsums, clamp, RMS norm, `hit`, `where` | **~35–45** | einsums decompose into multiple broadcast/bmm kernels; state is detached but graph is built |
| `update_chunk` novelty write | `episodic_memory.py:408-497` | `arange`, `topk(surprise,3)`, mask, `topk(ages,3)`, 4 clones, `t_now`, **Python loop `j=0..2`**: gathers, `_rms_norm`, `where`, `index_put` for keys/masks/ages/timestamps | **~90–110** | each candidate ~30–35 kernels; `keys/masks/ages/timestamps` `index_put` allocations; `torch.topk`/`argmax` sync-free but many small kernels; `step_counter += 1` per chunk |
| **Chunk subtotal** | | **~170–220 Python tensor ops** | **~200–240 kernels/chunk-layer** | |

### 2.3 Reconciliation with measured kernel counts (validates the inventory)

`torch.profiler` on `B=2,T=512` (`S=2`, `L=16` → `32` chunk-layers) measured:

| Metric | m5 eager | m0 transformer eager | Compiled m5 (`forward_train`) |
|---|---:|---:|---:|
| Total self CUDA events (kernels + memcpy/memset) | **17,479** | **1,485** | **3,374** |
| CPU events | **92,518** | **8,299** | **8,680** |
| `elementwise` kernels | 13,137 | 1,115 | 36 |
| `triton` fused kernels | 32 (`_fused_scan_kernel`) | 0 | 2,253 |
| `gemm` kernels | 1,011 | 155 | 867 |
| `reduce` kernels | 917 | 77 | 2 |
| `softmax/topk/lse` kernels | 194 | 2 | 66 |
| `copy/index/movement` kernels | 2,185 | 133 | 116 |
| Unique CUDA names | 115 | 46 | 153 |
| `CatArrayBatchedCopy` count | **1,056** | 0 | — |
| `converting_copy fp32→bf16` / `bf16→fp32` | **1,171 / 675** | 115 / 83 | — |
| `Memcpy DtoD` / `Memset` | 561 / 552 | — / 108 | — |

The 1,056 cats are exactly explained by the scan backward: `32 chunk-layers × 2 Hillis–Steele scans × 8 doubling steps × 2 cats = 1,024` plus 32 other cats. Static estimate of ~200–240 forward kernels/chunk-layer × 32 = 6.4k–7.7k forward, plus backward/CE/head ≈ 10k–12k → total ~17k matches the 17,479 observed. At `T=1024` (`S=4`) chunk-loop launches double while per-layer outside-loop work is unchanged; measured eager time is 1.89× `T=512` (262.0 vs 138.9 ms at `B=2`), consistent with the per-chunk term dominating.

### 2.4 Python overhead and chunk-loop mechanics

- Number of Python-level chunk-loop iterations per microstep: `L·S = 16 × S` (`32` at `T=512`, `64` at `T=1024`). Each iteration in eager executes ~170–220 PyTorch dispatcher calls (mostly inside `update_chunk` and the two controllers/read) plus ~100+ autograd nodes in backward.
- Cost per extra chunk-layer from the C-sweep: total slope ≈ **3.4 ms/layer-chunk** at `B=2` (fwd ≈2.1 ms, bwd ≈1.4 ms), even though one chunk's real arithmetic is small (`(2,256,768)` tensors; one bmm is ~0.1 ms). This is the signature of per-kernel launch latency (~5–10 µs × hundreds) and Python/autograd dispatch.
- Micro-batch scaling confirms this: at fixed `T=512`, forward is nearly flat from `B=1` to `B=8` (`76.8 → 83.1 → 88.6 → 95.9 ms`), while tokens double each time from `B=1→2→4→8`; throughput rises almost linearly (`3.8k → 7.4k → 14.0k → 22.5k tok/s`). Launch count per microstep is independent of `B`, so larger micro-batches amortize fixed launch/Python cost; this is why the baseline uses `B=8` and why compiling (which removes most launches) changes the scaling picture.
- `torch.autocast` with fp32 master parameters causes repeated fp32→bf16 weight casts/convert kernels in eager (part of the 1,171 converting-copy events at `B=2,T=512`), plus ~3% of events are `bf16→fp32` casts.

### 2.5 Auxiliary-loss and logits materialization overhead

- `stats` are built unconditionally for every layer even when `aux_weight=0`:
  - `p_soft`: `(B,T,G)` **concatenated over chunks** (`torch.cat`, line 516) and reduced with `p.mean()` (`eigrn.py:623`);
  - `m_eff`: `(B,T,G)` concatenated (`:517`) and summed for sparsity (`:627`);
  - `cos`/`conf`: `(B,T)` concatenated (`:518-519`) and multiplied/reduced for `key_align` (`:624`).
  - At `B=8,T=1024,G=64`: `p_soft` and `m_eff` are each `16 × 8 × 1024 × 64 × 2 B = 16 MiB` per microstep *if one layer at a time is saved*, but all 16 layers' stats remain live until the end of `_core_forward` (autograd + list + cat temporaries): ~256 MiB per tensor stream in fp32/bf16 plus graph for `mean`/STE. Even without memory pressure, the forward reductions, STE, cats, and backward traversal are pure overhead when `aux_weight == 0`.
  - `key_align` additionally runs `K_matched = einsum(...)`, two `F.normalize`s and a cosine sum per chunk.
- Logits: `(B,T,V)` is materialized in full; at `B=8,T=1024` that is `8×1024×16384×2 B = 268 MiB` bf16 (plus CE workspace and logits gradient). This is shared conceptually with m0, but m5's larger activation footprint + eager temp allocations leads to measured peak `6.23 GiB` at `B=8,T=512` vs m0 `4.32 GiB`; compiled m5 drops to `4.19 GiB` (less than m0) at the same `B,T`.

### 2.6 Memory-traffic inventory (analytical)

| Source | Traffic scaling | Estimate / notes |
|---|---|---|
| Scan backward Hillis–Steele (pure PyTorch) | `2 scans/chunk × Σ_{d=0..7}[~9·(C−2^d)D + 4CD] × B` fp32 transfers | At `B=2,C=256,D=768`: **~149.5 MB per scan**; 2 scans × 32 chunk-layers = **~9.6 GB/microstep** (`B=2,T=512`). At `B=5,C=256,D=768`, `S=4,L=16`: ~373.7 MB/scan × 2 × 64 = **~47.8 GB/microstep**; at `B=8,T=1024`: ~76.5 GB/microstep. Confirmed by 1,056 `CatArrayBatchedCopy` kernels. |
| Scan forward `fused_scan` | `.contiguous()` on `A_s`, fp32 casts, Triton read/write, cast back | ~5–6 kernels/chunk; at `B=2,T=512`: ~0.4 ms device time in compiled profile (Triton forward itself is not the main eager bottleneck; the pure-PyTorch backward is). |
| Pointwise chain over `(B,C,D)` | each op reads 2 + writes 1 tensor ≈ `3·B·C·D·2 B` bf16 | `B=2,C=256,D=768`: 2.36 MB per op; dozens of ops per chunk; eager elementwise device time 23 ms at `B=2,T=512` (profiled) plus launch gaps. |
| Memory bank state / writes | `B·N·(d_k+G)` bf16/fp32; clones/scatters per chunk | `B=2`: keys+masks+ages ≈ 0.4 MiB; 4 clones + 3-candidate index_put per chunk → modest bytes but **~100+ kernels/chunk** (launch overhead dominates). |
| Logits / CE | `B·T·V·2 B` (32 KiB/token) | 134 MiB at `B=8,T=512`; 268 MiB at `B=8,T=1024`. |
| Weights per forward (bf16 cast) | 135.3M × 2 B = 270.6 MB | plus fp32→bf16 cast traffic each forward in eager; amortized over `B·T`. |

---

## 3. Roofline / arithmetic-intensity analysis vs m0 transformer

### 3.1 Hardware calibration (measured under lock, short probe)

| Probe | Result |
|---|---:|
| RTX 5070 Ti SMs / usable VRAM | 70 SMs / 15.53 GiB |
| BF16 GEMM 4096³ (cuBLAS/CUTLASS) | **1.395 ms → 98.5 TFLOPS** |
| 256 MiB device copy | **0.733 ms → 732 GB/s** |
| Measured ridge point (`98.5 TFLOPS / 732 GB/s`) | **≈134.6 FLOP/byte** |
| FP32 CUDA-core peak (context) | ~44 TFLOPS |

Use measured achievable 98.5 TFLOPS for efficiency percentages (theoretical tensor peak is higher; this is what cuBLAS actually delivers on this card for a saturating GEMM).

### 3.2 Analytic FLOPs per token (`perf_profile.py:_model_flops_per_token`)

Dense GEMM/matmul math only (excludes elementwise/reduction/scan):

| Model | Forward FLOPs/token | Fwd+bwd estimate (3×) | Notes |
|---|---:|---:|---|
| m5 `d=768,L=16,G=64,dk=64,N=128,V=16384` | **~298.3 M** | **~895.0 M** | independent of `T`; includes head 25.2M and small memory GEMMs |
| m0 `d=1024,L=8,H=16,V=16384`, `T=512` | **~310.4 M** | **~931.1 M** | includes causal attention `2·T·D·L = 8.4M` |
| m0 at `T=1024` | **~318.8 M** | **~956.3 M** | attention `16.8M` |
| m0 at `T=2048` | **~335.5 M** | **~1006.4 M** | attention `33.6M` |

**Conclusion:** EIGRN m5 does *less* dense FLOPs per token than m0 at `T≥512`, yet is 2–7× slower in eager. The gap is execution efficiency (kernel launches, tiny ops, memory traffic, Python), not arithmetic work.

### 3.3 Roofline / arithmetic intensity comparison

- **Large GEMMs (projections/FFN/head):** at `B=8,T=512` (`M=B·T=4096` tokens/microstep), an FFN GEMM like `(4096,768)×(768,3072)` has `2·4096·768·3072 ≈ 38.7 GFLOP` and moves ~63 MB activations + 4.7 MB weights → AI ≈ 570 FLOP/byte, well above the measured ridge (~135 FLOP/byte). These ops are compute-bound in isolation; m0 reaches ~45–49 TFLOPS (46–50% of measured GEMM peak), and compiled m5 reaches **48.5 TFLOPS** (same).
- **Eager m5 overhead ops:** pointwise RMSNorm/controller/blend/update ops have AI ≈ **0.3–0.5 FLOP/byte** (memory- or launch-bound, far below ridge). Scan backward Hillis–Steele is pure fp32 elementwise/cat traffic: at `B=2,T=512` it alone moves ~9.6 GB in a 138.9 ms microstep (~69 GB/s average, but organized as thousands of tiny kernels); at `B=8,T=1024` ~76 GB in ~366 ms (~210 GB/s). Peak HBM bandwidth is 732 GB/s, so aggregate bandwidth is not saturated — **launch latency and serialization dominate**, not raw bytes/s.
- **Realized throughput table:**

| Config (microstep only, `optimizer=none`) | m5 eager tok/s / TFLOPS | m0 eager tok/s / TFLOPS | m5 compiled (`forward_train`) tok/s / TFLOPS |
|---|---:|---:|---:|
| `B=2,T=512` | 7,371 / 6.6 | 48,492 / 45.1 | **38,897 / 34.8** |
| `B=2,T=1024` | 7,817 / 7.0 | 53,792 / 51.4 | (not measured; compile timed out >240 s) |
| `B=8,T=512` | 22,526 / 20.2 | 52,457 / 48.8 | **54,131 / 48.5** |
| `B=8,T=1024` | (not measured directly; T-invariant ≈22.4k baseline) | 47,288 / 45.2 | (not measured; compile timed out >240 s) |
| peak VRAM at `B=8,T=512` | 6.23 GiB | 4.32 GiB | **4.19 GiB** (4.74 GiB with AdamW) |

- Eager m5 at `B=8,T=512` converts 20.2/98.5 = **20.5%** of achievable GEMM peak; m0 is **49.5%**; compiled m5 is **49.2%** and matches transformer throughput at the same `B,T`. At smaller `B`, m0 advantage grows because m5 is dominated by fixed per-microstep launch count while m0's kernels are fewer.

---

## 4. GPU validation run under the Stage 9 lock

All GPU commands were wrapped in `python3 stage9/tools/gpu_lock.py run --min-free-gib <N> -- ...` (4–9 GiB depending on config). No GPU job was launched unlocked; each run was seconds to ~1 minute; lock released after each suite. Outputs/JSON/traces are in `/tmp/opencode/perf/` (not committed). The lock status was checked first; early on another agent held it; our commands waited/acquired sequentially.

### 4.1 Exact commands executed

Representative commands (all used `eigrn/.venv/bin/python stage9/ideas/perf_profile.py`; multiple configs were run serially inside one locked `bash -c`):

```bash
# Hardware + microbench
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- \
  bash -c 'eigrn/.venv/bin/python stage9/ideas/perf_profile.py info --micro && \
           eigrn/.venv/bin/python stage9/ideas/perf_profile.py bench --model m5 --batch-size 1 --block-size 256 --warmup 1 --steps 2 --optimizer none'

# Eager comparison m5 vs m0, scaling, chunk-size sweep, ablations
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- bash -c '
  P="eigrn/.venv/bin/python stage9/ideas/perf_profile.py"
  $P bench --model m5 --batch-size 2 --block-size 512 --warmup 2 --steps 4 --optimizer none --json-out /tmp/opencode/perf/m5_b2_t512.json
  $P bench --model m0 --batch-size 2 --block-size 512 --warmup 2 --steps 4 --optimizer none --json-out /tmp/opencode/perf/m0_b2_t512.json
  $P bench --model m5 --batch-size 8 --block-size 512 --warmup 2 --steps 4 --optimizer none --json-out /tmp/opencode/perf/m5_b8_t512.json
  $P bench --model m5 --batch-size 2 --block-size 512 --chunk-size 64 --warmup 2 --steps 4 --optimizer none
  ...'

# torch.profiler kernel breakdown + Chrome trace
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- \
  eigrn/.venv/bin/python stage9/ideas/perf_profile.py profile \
    --model m5 --batch-size 2 --block-size 512 --warmup 1 --top 25 \
    --trace-out /tmp/opencode/perf/m5_b2_t512_trace.json \
    --json-out /tmp/opencode/perf/m5_b2_t512_profile.json

# Compile tests: train.py behaviour (compiles model) vs compiling forward_train
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- bash -c '
  P="eigrn/.venv/bin/python stage9/ideas/perf_profile.py"
  $P bench --model m5 --batch-size 2 --block-size 512 --warmup 2 --steps 3 --optimizer none \
    --compile default --compile-target model --json-out /tmp/opencode/perf/m5_b2_t512_compile_default.json
  $P bench --model m5 --batch-size 2 --block-size 512 --warmup 2 --steps 3 --optimizer none \
    --compile default --compile-target forward_train --json-out /tmp/opencode/perf/m5_b2_t512_compile_ft_default.json
  $P bench --model m5 --batch-size 8 --block-size 512 --warmup 2 --steps 3 --optimizer none \
    --compile default --compile-target forward_train --json-out /tmp/opencode/perf/m5_b8_t512_compile_ft_default.json
  $P bench --model m5 --batch-size 8 --block-size 512 --warmup 2 --steps 3 --optimizer adamw \
    --compile default --compile-target forward_train --json-out /tmp/opencode/perf/m5_b8_t512_compile_ft_adamw.json
  $P profile --model m5 --batch-size 2 --block-size 512 --warmup 1 --top 20 \
    --compile default --compile-target forward_train \
    --trace-out /tmp/opencode/perf/m5_b2_t512_compile_ft_trace.json \
    --json-out /tmp/opencode/perf/m5_b2_t512_compile_ft_profile.json'
```

### 4.2 Measured results

All times are CUDA-event per-microstep averages; tokens/s = `B·T / total_ms`; TFLOPS uses the analytic 3×forward FLOPs/token in §3.2 (so comparable across configs). `optimizer=none` excludes AdamW; AdamW per optimizer step is amortized over `grad_accum` microsteps in real training.

| Run (JSON file) | B | T | C/overrides | fwd ms | bwd ms | total ms | tok/s | TFLOPS | peak GiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| m5 eager (`m5_b1_t512`) | 1 | 512 | — | 76.80 | 56.59 | 133.40 | 3,838 | 3.4 | 1.97 |
| m5 eager (`m5_b2_t512`) | 2 | 512 | — | 83.06 | 55.85 | 138.92 | 7,371 | 6.6 | 2.59 |
| m5 eager (`m5_b4_t512`) | 4 | 512 | — | 88.59 | 57.28 | 145.88 | 14,039 | 12.6 | 3.80 |
| m5 eager (`m5_b8_t512`) | 8 | 512 | — | 95.87 | 85.96 | 181.83 | **22,526** | 20.2 | 6.23 |
| m5 eager + AdamW (`m5_b8_t512_adamw`) | 8 | 512 | — | 95.48 | 84.47 | 195.46 (opt 15.43) | 20,956 | 18.8 | 6.77 |
| m5 eager (`m5_b2_t1024`) | 2 | 1024 | — | 160.55 | 101.44 | 261.99 | 7,817 | 7.0 | 3.80 |
| m5 eager (`m5_b2_t512_c128`) | 2 | 512 | C=128 (S=4) | 153.30 | 98.82 | 252.12 | 4,062 | 3.6 | 2.59 |
| m5 eager (`m5_b2_t512_c64`) | 2 | 512 | C=64 (S=8) | 290.44 | 177.59 | 468.04 | 2,188 | 2.0 | 2.60 |
| m5 no memory (`m5_b2_t512_nomem`) | 2 | 512 | `use_memory=false` | 21.10 | 33.71 | 54.82 | 18,680 | 16.7 | 2.40 |
| m5 m2-like flags (`m5_b2_t512_m2fused`) | 2 | 512 | temporal off, threshold None, topk=1, thr=0, coactivate=false (`can_fuse=True`) | 55.55 | 42.02 | 97.58 | 10,494 | 9.4 | 2.48 |
| m5 no fused scan (`m5_b2_t512_nofusedscan`) | 2 | 512 | `use_fused_scan=false` | 92.05 | 63.14 | 155.20 | 6,598 | 5.9 | 3.29 |
| m5 grad ckpt (`m5_b2_t512_gradckpt`) | 2 | 512 | FFN checkpoint | 85.97 | 62.64 | 148.62 | 6,890 | 6.2 | 2.21 |
| m5 compile model (`m5_b2_t512_compile_default`) | 2 | 512 | compile nn.Module (same as train.py `--compile`) | 83.56 | 56.59 | 140.16 | 7,306 | 6.5 | 2.59 |
| m5 compile **forward_train** (`m5_b2_t512_compile_ft_default`) | 2 | 512 | compile `forward_train`, fullgraph=True | **10.32** | **16.00** | **26.33** | **38,897** | **34.8** | **2.08** |
| m5 compile **forward_train** (`m5_b8_t512_compile_ft_default`) | 8 | 512 | same | **27.79** | **47.87** | **75.67** | **54,131** | **48.5** | **4.19** |
| m5 compile **forward_train** + AdamW (`m5_b8_t512_compile_ft_adamw`) | 8 | 512 | same + optimizer per microstep | 27.77 | 45.48 | 88.95 (opt 15.64) | 46,050 | 41.2 | 4.74 |
| m0 eager (`m0_b2_t512`) | 2 | 512 | — | 6.74 | 14.37 | 21.12 | 48,492 | 45.1 | 2.14 |
| m0 eager (`m0_b2_t1024`) | 2 | 1024 | — | 11.60 | 26.47 | 38.07 | 53,792 | 51.4 | 2.87 |
| m0 eager (`m0_b8_t512`) | 8 | 512 | — | 22.92 | 55.16 | 78.08 | 52,457 | 48.8 | 4.32 |
| m0 eager (`m0_b8_t1024`) | 8 | 1024 | — | 52.69 | 120.54 | 173.24 | 47,288 | 45.2 | 7.24 |

Early smoke at `B=1,T=256,S=1` gave fwd `45.27 ms`, bwd `33.59 ms`, total `78.87 ms` (`3,246 tok/s`, peak `1.69 GiB`), consistent with a large fixed per-chunk cost.

**Synchronization-free microbenchmark caveat:** the numbers above deliberately remove `train.py`'s per-microstep `.item()` syncs and data loading; they measure pure model microstep throughput. Published baseline `22.4k tok/s` at `B=8,T=1024` matches our `B=8,T=512` eager `22.5k` (T-invariance because C=256 fixed), validating this setup.

### 4.3 Profiler breakdown details (`B=2,T=512`, one microstep including forward+CE+backward)

**Eager m5 (`m5_b2_t512_profile.json`):** 17,479 CUDA events, 92,518 CPU events, 115 unique names. Top individual kernel counts: fp32 mul 1,250; `converting_copy fp32→bf16` 1,171; direct copy 1,056; `CatArrayBatchedCopy` 1,056; `converting_copy bf16→fp32` 675; fp32 add 640; `index_elementwise` gather 576; `Memcpy DtoD` 561; `Memset` 552; `where` 512; bf16 add 512; `index_put` 384; fp32 div 340. Device time top ATen ops: `aten::mm` 11.54 ms; `aten::mul` 6.43 ms; `aten::copy_` 6.16 ms; `aten::cat` 4.73 ms; cutlass bf16 gemm kernels ~3.6 + 3.5 + 2.3 ms; elementwise 2.8 ms. Categories: elementwise **13,137** events, copy/index 2,185, gemm 1,011, reduce 917, softmax/topk 194, `_fused_scan_kernel` **32**.

**Eager m0 (`m0_b2_t512_profile.json`):** 1,485 CUDA events, 8,299 CPU events, 46 unique names; attention uses Flash SDPA (`_flash_attention_forward/backward` 8 calls); gemm 155, elementwise 1,115, reduce 77, copy/index 133, softmax 2.

**Compiled m5 (`m5_b2_t512_compile_ft_profile.json`):** 3,374 CUDA events (**5.2× fewer than eager**), 8,680 CPU events (**10.7× fewer**), 153 unique names. Elementwise kernels dropped **13,137 → 36**, replaced by **2,253 `triton_poi_fused_*`** kernels and 867 gemm kernels; copy/index 116; reduce 2; `_fused_scan_kernel` 32. Examples: `triton_poi_fused__to_copy__unsafe_view_add_div_mean_mul_permute_pow_sigmoid_slice_sqrt_unsqueeze_28` ×16 at 1.12 ms each; `triton_poi_fused__to_copy_58` ×48 etc.

**Limitations observed:**
- `torch.compile(..., fullgraph=True)` on `forward_train` at `B=2,T=512` succeeded and compiled quickly enough for the suite; at **`B=8,T=1024` compile exceeded 240 s and timed out** (killed by `timeout 240`; no result). The uncompiled graph contains `S=4` unrolled chunks ×16 layers; compile time scales poorly with `S`. Compiling a per-chunk helper / shared chunk graph (independent of `S`) is recommended to make `T=1024` practical.
- `mode="reduce-overhead"` (CUDA graphs) with fullgraph failed at runtime with `CUDAGraphs overwritten tensor` in `_record_sparsity` (buffer mutation at `eigrn.py:683-684`) unless `torch.compiler.cudagraph_mark_step_begin()` is called; even after adding the mark, a run timed out >120 s during compile. Default mode is the safe first choice; to use CUDA graphs later, make sparsity tracking lightweight/non-mutating or mark step begin.
- Model-target compile leaves `state_dict` keys unaffected, but compiling `torch.compile(model)` would prefix `_orig_mod.`; compiling `model.forward_train` avoids that checkpoint compatibility issue.

---

## 5. Profiling/benchmark script design and exact commands

### 5.1 `stage9/ideas/perf_profile.py` (implemented, source-only)

Subcommands:

- `info [--micro]`: device properties, free/total VRAM, `nvidia-smi` utilization/temp/power; `--micro` runs a short BF16 GEMM peak (4096³) and 256 MiB copy bandwidth probe.
- `bench`: synthetic microstep timing with per-phase CUDA events (`zero_grad`, `forward+CE`, `backward`, `optimizer`), no host sync inside timed loop; prints JSON with tokens/s, analytic TFLOPS, peak allocated/reserved GiB, compile status/errors, config metadata. Flags: `--model m5|m0`, `--batch-size`, `--block-size`, `--warmup`, `--steps`, `--optimizer none|adamw`, `--compile {none,default,reduce-overhead,max-autotune,...}`, `--compile-target {model,forward_train}`, `--chunk-size`, `--overrides '<json>'`, `--grad-checkpoint`, `--aux-weight`, `--fp32`, `--json-out`, `--allow-unlocked`.
- `profile`: one warmup + one active microstep under `torch.profiler` (CPU+CUDA, memory profiling on); prints top ops by self device time, top raw CUDA kernel counts, category rollups, unique kernel names; exports Chrome trace via `--trace-out`; supports `--compile`/`--compile-target`, `--top`, `--with-stack`, `--record-shapes`, `--with-modules`.
- Safety: `bench`/`profile` refuse to run unless `STAGE9_GPU_LOCK_HELD=1`; always use the lock with a realistic `--min-free-gib`.

Recommended run commands once GPU is free (and while keeping each run short):

```bash
# status / wait for lock
python3 stage9/tools/gpu_lock.py status

# hardware calibration (~5 s)
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- \
  eigrn/.venv/bin/python stage9/ideas/perf_profile.py info --micro

# canonical eager baseline + transformer at matched B,T (e.g. B=8 T=512; B=8 T=1024 needs ~9 GiB free)
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 6 -- \
  eigrn/.venv/bin/python stage9/ideas/perf_profile.py bench \
    --model m5 --batch-size 8 --block-size 512 --warmup 2 --steps 5 --optimizer none \
    --json-out /tmp/opencode/perf/m5_b8_t512.json
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 6 -- \
  eigrn/.venv/bin/python stage9/ideas/perf_profile.py bench \
    --model m0 --batch-size 8 --block-size 512 --warmup 2 --steps 5 --optimizer none \
    --json-out /tmp/opencode/perf/m0_b8_t512.json

# headline candidate: compile forward_train directly, default mode, fullgraph=True
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 6 -- \
  eigrn/.venv/bin/python stage9/ideas/perf_profile.py bench \
    --model m5 --batch-size 8 --block-size 512 --warmup 2 --steps 5 --optimizer none \
    --compile default --compile-target forward_train \
    --json-out /tmp/opencode/perf/m5_b8_t512_compile_ft.json

# profiler breakdown + Chrome trace (one microstep, B=1 or 2; add --compile ... for compiled)
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- \
  eigrn/.venv/bin/python stage9/ideas/perf_profile.py profile \
    --model m5 --batch-size 2 --block-size 512 --warmup 1 --top 25 \
    --trace-out /tmp/opencode/perf/m5_b2_t512_trace.json \
    --json-out /tmp/opencode/perf/m5_b2_t512_profile.json
```

Nsight commands for deeper GPU timeline / per-kernel metrics (run under the same lock; keep `launch-count` small because eager m5 launches ~17k kernels per microstep):

```bash
# Nsight Systems: timeline, gaps, launch overhead, memory copies
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- \
  nsys profile --trace=cuda,nvtx,osrt,cublas --cuda-memory-usage=true --sample=cpu \
    --force-overwrite=true -o /tmp/opencode/perf/m5_b8_t512_nsys -- \
    eigrn/.venv/bin/python stage9/ideas/perf_profile.py bench \
      --model m5 --batch-size 8 --block-size 512 --warmup 2 --steps 3 --optimizer none

# Nsight Compute: selected kernels only (avoid profiling thousands of tiny eager kernels)
python3 stage9/tools/gpu_lock.py run --timeout 300 --min-free-gib 4 -- \
  ncu --target-processes all --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --kernel-name regex:"_fused_scan_kernel|cutlass|nvjet|elementwise|index_put" \
    --launch-skip 20 --launch-count 40 -- \
    eigrn/.venv/bin/python stage9/ideas/perf_profile.py bench \
      --model m5 --batch-size 1 --block-size 256 --warmup 1 --steps 1 --optimizer none
```

Analysis procedure for the profiles:

1. **Nsys timeline:** measure GPU idle gaps between kernels; compute `cudaLaunchKernel` count per microstep; compare to profiler event count; check CPU thread active time as % of step time. Baseline expectation: eager m5 CPU launch dominates; compiled m5 gaps shrink roughly 5×.
2. **torch.profiler:** sort by `self_cuda_time_total`/`self_device_time_total` and by raw CUDA count; confirm which of the two scan backward Hillis–Steele patterns / `CatArrayBatchedCopy` / `index_put` / `converting_copy` dominate; compare eager vs compiled vs m0.
3. **Memory:** `torch.cuda.max_memory_allocated/reserved` at `B=8,T=512/1024` with AdamW; inspect `profile_memory` events for logits/CE and stats/cat peaks.
4. **Per-chunk scaling:** run `C=64/128/256` and `T=256/512/1024` at fixed B; slope vs `S·L` separates fixed per-chunk overhead from per-token work.

### 5.2 Acceptance criteria / KPI targets

| KPI | Eager measured (B=8,T=512) | Target after fixes | How to measure |
|---|---:|---:|---|
| Microstep throughput (fwd+CE+bwd, no optimizer) | 22.5k tok/s (20.2 TF) | **≥52k tok/s / ≥48 TF**; within 5% of m0 same-run (`52.5k`/48.8 TF) at `B=8,T=512` | `perf_profile.py bench` |
| Same at realistic training `T=1024,B=8` (with per-chunk compile if needed) | ~22.4k tok/s (baseline) | ≥45k tok/s, ≥42 TF, peak ≤10 GiB | `bench --model m5 --batch-size 8 --block-size 1024 ...` |
| CUDA events per microstep (B=2,T=512) | 17,479 eager | ≤5k eager; ≤3.5k compiled; scan-backward cats 1,056→≤32 | `profile`/nsys |
| CPU events per microstep (B=2,T=512) | 92,518 | ≤10k compiled; Python chunk-loop time <20% wall | `profile` |
| Host syncs per microstep | ≥4 (`.item()` ×2 + byte_len sum `.item()` + optional aux) | **0** in timed microstep loop | source + nsys/trace |
| Peak VRAM (`B=8,T=512`, AdamW) | 6.77 GiB eager | ≤6 GiB (compiled measured 4.74 GiB); `B=8,T=1024` ≤10 GiB | `bench`/`torch.cuda.max_memory_allocated` |
| Correctness | — | logits/aux/grads match eager reference within tolerance (e.g., max abs <1e-4 forward fp32; loss/grad finite); existing tests pass | `pytest stage9/tests` (note: `stage9/tests/test_equivalence.py` currently imports nonexistent `stage9.models.stage9` — fix import separately before relying on it) |

Note: for acceptance, always compare m5 and m0 **in the same lock session** on the same micro-batch/sequence (`B=8,T=512` and `B=8,T=1024`) and report tokens/s, TFLOPS, peak VRAM, kernel counts, and compile wall time.

---

## 6. Prioritized low-risk wins

### P0 — immediate, measured/already validated

1. **Fix `--compile` to compile `forward_train` (not `nn.Module`).**  
   - Evidence: `EIGRN` has no `.forward`; `train.py:230-231` + `:296` compile wrapper bypassed; `compile model` = `140.16 ms` vs eager `138.92`; `compile forward_train` = `26.33 ms` at `B=2,T=512` (**5.3×**) and `75.67 ms` / **54.1k tok/s** / **48.5 TFLOPS** at `B=8,T=512` (m0 = 52.5k / 48.8). Peak drops `6.23 → 4.19 GiB`.  
   - Implementation: `forward_train = torch.compile(model.forward_train, fullgraph=True)` (default mode), call it in train/eval; keep `model` itself uncompiled so `state_dict()` keys and checkpoint resume remain stable.  
   - Caveat: full-graph compile time blows up with unrolled `S` (`T=1024` >240 s timeout observed); refactor the repeated per-chunk body into a reusable function / compile per-chunk or per-block (same weights/shapes) to make compile time independent of `S` and support long `T`. Use default mode first; reduce-overhead CUDA graphs need `_record_sparsity` made graph-safe.

2. **Remove per-microstep host syncs / scalar H2D ops.**  
   - `train.py:301-304`: replace per-microstep `ce.item()`, `aux_total.item()`, `byte_len[yb].sum().item()` with GPU-side accumulators and sync/report only at `log_every`; compute token byte counts from CPU targets or accumulate on GPU. Same in `eigrn/benchmarks/harness_core.py:192-194`.  
   - `models/eigrn.py:628-630`: replace `torch.tensor(m_eff.numel(), device=...)` with a Python scalar/constant (or accumulate integer counts); removes 16 scalar H2D allocations/forward.  
   - `get_sparsity()` `.item()` at logging only is fine; keep `_record_sparsity` lightweight (and make it CUDA-graph safe if using `reduce-overhead`).

3. **Gate auxiliary-loss work on `aux_weight` / stop concatenating full-sequence stats.**  
   - Default `--aux-weight 0.0`: skip `aux_total` graph in the train loop, and in the model skip computing/returning `sparse`/`key_align` graph or make it detached/cheap when disabled. Even when enabled: accumulate per-chunk scalar sums (`p.sum()`, `(cos*conf).sum()`, `m_eff.sum()`) instead of `cat`ing `(B,T,G)` and `(B,T)` tensors; divide by total numel once at the end.  
   - In m5 coactivate path, skip `P_s` blend + `controller(P_s)` (and its unused `repeat_interleave` expansion) if aux/stats are off; `m_eff_s` is otherwise only used for sparsity logging. Also do not compute `K_matched` / `_cosine` / `conf_s` when `key_align` is disabled.

### P1 — high value, low/medium risk, exact-equivalence

4. **Eliminate the duplicate `_read_raw` (including temporal MLP) per chunk.**  
   - `eigrn.py:392` computes `logits_s`, then `read_chunk(Q_s, mem)` recomputes it at `episodic_memory.py:321`. Add `read_chunk_from_logits(logits_s, mem)` or optional `logits` argument and reuse `logits_s` for `W_s/P_mem_s` and `surprise`. Exact equivalence; halves read logits + temporal phi + age penalty per chunk (~15 kernels/chunk; also removes duplicate phi gradients). Also fix the analogous double `fused_logits` in the `can_fuse=True` path (`eigrn.py:380` vs `fused_memory.py:299`) for m2.

5. **Run the reference memory update under `torch.no_grad()` on detached state; simplify writes.**  
   - Since `mem = mem.detach()` immediately after `update_chunk` (`eigrn.py:505-506`), no loss gradient flows through the new state; wrapping update in `no_grad` (using detached copies of `W_s`, `surprise_s`, `k_in`, `write_mask` where needed) removes dead autograd nodes/memory and allows in-place scatter. Validate gradients of `W_s`/`P_s`/`K_in` still flow through the forward read path (they do not depend on state update output).  
   - Remove the 4 `.clone()` calls before out-of-place `index_put` (`episodic_memory.py:433-437`) — `index_put` already returns a new tensor; vectorize the `n_cand=3` loop into one scatter over `(B,3)` indices (slots from `topk(ages,3)` are distinct); precompute `Wr = W * reinforce.unsqueeze(-1)` and do `dM = Wr.transpose(1,2) @ write_mask`, `dK = Wr.transpose(1,2) @ k_in` instead of 3-operand einsums; replace `torch.full_like(logits, -inf)`/`zeros_like` patterns; cache `arange(B)` per device; compute `t_now` from a Python int/step counter rather than `step_counter.float()` device scalar each chunk; precompute `1-A` in the projections. This attacks the ~140-kernel update path per chunk.

6. **Replace scan backward pure-PyTorch Hillis–Steele (and trim forward casts/copies).**  
   - `_FusedScanFunction.backward` currently runs 2 pure-PyTorch Hillis–Steele scans (reverse suffix + exclusive prefix recompute) → 1,056 cat kernels + thousands of elementwise ops and ~48 GB/microstep traffic at `B=5,T=1024`; measured scan-forward kernel time is tiny (0.2–0.4 ms), so backward dominates scan cost. Implement a Triton reverse-suffix scan kernel (or a fused forward+backward scan custom op) and save the forward output `H` in `ctx` so `h_prev` comes from `cat(h0, H[:, :-1])` without recomputing the forward prefix (`ops/fused_scan.py:262-265`). Eliminate `.contiguous()` copies on `A_s` slices (`A_s` batch stride is `T·D`, but the Triton kernel already takes strides) and avoid full-tensor fp32 casts by loading bf16 in Triton and accumulating in fp32 registers; cast only the output. Expected: huge reduction in backward kernels/traffic; validate gradients against eager reference on tiny configs with `torch.autograd.gradcheck`/finite differences or max-diff.

7. **Remove `repeat_interleave` materializations and unnecessary tensor copies.**  
   - `CircuitController.forward` expands `(B,C,G)` to `(B,C,D)` via `repeat_interleave` (`episodic_memory.py:585-586`). Instead reshape `U_s` as `(B,C,G,bs)` and multiply by `m_eff.unsqueeze(-1)` (broadcast), producing the final `(B,C,D)` directly — exact same result, removes 2–3 full `(B,C,D)` copies per chunk and avoids the unused `m_tilde_s` expansion.  
   - Avoid 5 per-layer `torch.cat`s where possible (preallocate `H` and write chunk slices, or at least drop stats cats when aux is off); compute `conf` once (`eigrn.py:432` vs `:448`).

### P2 — further optimization / measurement-driven

8. **Micro-batch / memory / checkpointing tradeoffs.**  
   - Because per-chunk launch overhead is fixed per microstep, larger micro-batch amortizes it; compiled `B=8,T=512` already uses only `4.19 GiB` (4.74 GiB with AdamW) and may allow `B=16,T=512` or `B=8,T=1024` within 16 GB (test under lock with `--min-free-gib`; OOM risk with other workloads).  
   - `--grad-checkpoint` (FFN only) measured `148.62 ms` vs `138.92 ms` at `B=2,T=512` (+7% time) for `-0.37 GiB`; not worthwhile unless needed to unlock a bigger batch.  
   - `C=64/128` are much slower (468/252 ms at `B=2,T=512`); keep `C=256` for speed and avoid changing chunk semantics (`gamma**C`, timestamps, top-k per chunk) without retraining/quality validation. Docs saying `C=64` should be corrected/verified against checkpoint config.

9. **Dedicated fused m5 memory read/write op (medium effort/risk).**  
   - `fused_memory.py` implements only the base read/write semantics; extending a Triton kernel to m5's thresholded read (`read_threshold`), temporal bias (`phi(dt)` broadcast over tokens), surprise, and vectorized top-k write would collapse remaining `triton_other` kernels (2,253 at `B=2,T=512`) and gemm events. Do after P0/P1 and test numerical equivalence against reference (within fp32 tol).  
   - Combine the 6 projection linears into one packed GEMM and FFN gate/up into one packed GEMM (weights concatenated once/updated; or a small wrapper module) to cut 144 linear dispatches/forward to fewer larger GEMMs; note checkpoint state-dict compatibility considerations.  
   - Logits/CE peak: if `B=8,T=1024` VRAM becomes limiting, compute head+CE in sequence slices (or checkpoint head) — adds CE calls but saves hundreds of MiB; measure tradeoff.  
   - Precision/dtype: investigate autocast fp32→bf16 weight casts (1,171 convert events) and mixed fp32/bf16 promotions in `_read_raw` (`age`/`logits` promotion); use profiler with `record_shapes=True` and dtype inspection before changing state precision (keep fp32 master params/checkpoint stability). `torch.compile` default already fuses most of these; validate compiled numerics before trusting long training.

---

## 7. Validation caveats / notes

- **The GPU validation section above is real, locked, short-run data** from this diagnosis session; JSON and Chrome traces were written under `/tmp/opencode/perf/` (large traces not committed). Re-run the §5 commands after any optimization with the same lock protocol (`gpu_lock.py run --min-free-gib ...`) and keep each run short.
- **Baseline match:** eager `B=8,T=512` microstep-only `22,526 tok/s` matches the published harness training throughput `22,4xx tok/s` at `B=8,T=1024`, supporting the microbenchmark setup. Note the published harness includes per-microstep `.item()` syncs and data loading, which we intentionally excluded in the microbenchmark; removing those syncs should improve real training utilization further.
- **`stage9/tests/test_equivalence.py` currently imports `stage9.models.stage9`** (nonexistent in this copy; likely a stale copied import). Verify/fix tests before using them as an equivalence gate; also add a compiled-vs-eager numerical equivalence check and a `forward_train` compile zero-graph-break test.
- **Doc/config discrepancies to verify:** canonical chunk size is 256 in code (docs/comments say 64 in places); `stage9-train` default config is the 300M `EIGRNConfig` unless `--model` JSON is provided; `EIGRN` has no top-level `forward` method (which is why `torch.compile(model)` silently does nothing for `forward_train`). These should be fixed or documented when moving from `ideas/` to shared source (not edited here).

---

## Appendix — source references

- Model / block / train loop: `stage9/src/stage9/models/eigrn.py` (`forward` block lines 314–530, `can_fuse` 347–355, chunk loop 363–513, aux 621–630, head/logits 632–641, `forward_train` 654–662), `stage9/src/stage9/train.py` (config/compile 222–231, training loop 284–345), `stage9/src/stage9/config.py` (24–51).
- Memory / controller: `stage9/src/stage9/layers/episodic_memory.py` (`_read_raw` 233–261, `top_r_weights` 263–300, `read_chunk` 302–324, `surprise` 326–337, `update_chunk` 342–501, `CircuitController` 547–587).
- Ops: `stage9/src/stage9/ops/fused_scan.py` (`_fused_scan_kernel` 97–169, forward/autograd 195–272), `stage9/src/stage9/ops/associative_scan.py` (`_hillis_steele_scan` 69–111), `stage9/src/stage9/ops/fused_memory.py`.
- Reference transformer: `eigrn/benchmarks/models_transformer.py`; harness: `eigrn/benchmarks/harness_core.py`, `eigrn/benchmarks/run_all_evals.py`.
- Script: `stage9/ideas/perf_profile.py`; GPU lock: `stage9/tools/gpu_lock.py`.
