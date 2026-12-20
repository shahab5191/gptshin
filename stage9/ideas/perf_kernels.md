# Stage 9 — EIGRN-Human (m5): Kernel-Level Fusion & Launch-Overhead Proposal

Date: 2026-12-18  
Scope: read-only analysis of `stage9/src/stage9/`; **no shared source files were
modified**. All GPU runs used the cooperative Stage 9 GPU lock
(`stage9/tools/gpu_lock.py`) and were short micro-tests.  
Prototype: [`stage9/ideas/perf_kernels_proto.py`](perf_kernels_proto.py)
(self-contained Triton kernels + exact tests + micro-benchmarks).

Related cross-agent findings used here:
[`perf_architecture_training.md`](perf_architecture_training.md),
[`math_matrix_parallel.md`](math_matrix_parallel.md),
[`math_simplification.md`](math_simplification.md).

---

## 0. TL;DR

1. **m5 training is CPU/launch-bound, not FLOP-bound.** At `B=1, T=1024`
   (fwd+loss+bwd, bf16 autocast) we measured:
   - wall time **236.7 ms** (4,326 tok/s), **30,023 CUDA device events**
     (kernels + memcpy/memset), summed CUDA self time **56.6 ms**, profiled
     CPU self time **385.7 ms** over 155,945 CPU events;
   - profiler top items: 5,293×`aten::mul`, 5,543×`copy_`, 2,192×`cat`,
     1,511×`div`, 1,344×`index`, 1,280×`where`, 1,536×`index_put`-related,
     768×`topk`, 640×`bmm`, 64×`_FusedScanFunctionBackward`.
   - Cross-agent locked profile at `B=2, T=1024` is consistent: **32,176 kernel
     launches, CPU 436 ms vs CUDA 107 ms**; removing memory
     (`use_memory=False`) cuts fwd+bwd from 280.8 ms to 87.8 ms (**3.2×**).

2. **Actual m5 config uses `chunk_size=256`** (not the docstring's 64):
   `S = T/256 = 4` sequential chunks/layer at `T=1024` (32 at `T=8192`), so
   64 chunk iterations per micro-step at `T=1024` (`512` at `T=8192`).

3. **The single biggest kernel-level liabilities are:**
   - `_FusedScanFunction.backward` is pure-PyTorch Hillis–Steele:
     **~100–150 kernels and ~300–500 MB of fp32 traffic per chunk scan
     backward**, 64 calls/micro-step. Profiled: **8.2 ms CUDA self time (14%) /
     22.4 ms CPU self / 66.5 ms CPU total** at `B=1, T=1024`;
     `_FusedScanFunction` backward alone is ~17% of profiled CPU.
   - m5 never takes the fused path (`can_fuse=False`: all five human flags
     active), and the reference path calls `_read_raw` **twice per chunk per
     layer** (`eigrn.py:392-393`; `read_chunk` calls it again). Read weighting,
     surprise, temporal MLP, three `CircuitController` calls with
     `repeat_interleave` to `(B,C,D)`, two separate write einsums, 3-iteration
     clone+`index_put` loops, `step_counter += 1` kernel, stats `cat`s all
     generate hundreds of tiny launches per chunk.
   - The whole write path is `no_grad`-equivalent: `mem` is detached at every
     chunk (`eigrn.py:505-506`, `MemoryState.detach`), so the update autograd
     graph is dead work (and `W_k`/`K_in` has zero gradient).

4. **Validated Triton prototypes** (`perf_kernels_proto.py`, all max abs errors
   < 1.5e-6 vs reference; tests pass on CUDA):
   - **Fused m5 read** (logits + temporal slot bias + thresholded softmax +
     surprise, with fused Triton backward for `dQ`/`dtime_score`): exact
     IEEE-fp32, **2.1×** per-chunk fwd+bwd vs reference (and removes the
     duplicate read in the model).
   - **Fused m5 write** (2 Triton kernels: augmented contraction + fused
     decay/clamp/RMSNorm/LRU scatter/timestamps, `no_grad`): **9.7×** faster
     per chunk (`966 µs → 99 µs` at `B=8, C=256, N=128, d_k=G=64`).
   - **Fused scan forward + Triton backward** (reverse suffix scan in one
     kernel): **33.3×** faster (`8.3 ms → 0.2 ms` for `B=8, T=1024, D=768`
     fwd+bwd vs the current Triton-fwd + PyTorch-Hills-Steele-bwd path).
   - **Temporal rewrite** (`temporal_score_fast`) and **coactivate gate
     rewrite** (`coactivate_gate_fast`, reshape broadcast, no expanded masks)
     match reference to 4.8e-7.

5. **Expected end-to-end impact:** ~30× fewer kernel launches per micro-step
   (30k → ~1k), 2–3× lower CPU dispatch time, **~1.8–2.5× training throughput**
   at `B=8` (from ~22k tok/s toward 40–55k, near transformer ~51k tok/s),
   GPU utilization from ~30–50% to ~70–90%, plus 3–10× decode latency once the
   same kernels and CUDA graphs/graph capture are applied to `step()`.
   Combined with the architecture/math fixes (single read, projection/FFN
   fusion, scan hoist) this is the path to transformer-level utilization.

---

## 1. Measured baseline and static op/kernel inventory

### 1.1 Locked GPU measurements from this work

Model: canonical `make_eigrn_human(vocab_size=16384)` (147,877,392 params;
135.29M non-embedding), bf16 autocast, random ids, one fwd + CE loss + bwd
(no optimizer step):

| batch/seq | wall | tok/s | peak VRAM | CUDA device events | CUDA self time | profiler CPU self |
|---|---:|---:|---:|---:|---:|---:|
| B=1, T=1024 | 236.7 ms | 4,326 | 2.20 GB | 30,023 | 56.6 ms | 385.7 ms |
| B=8, T=1024 | 389.2 ms | 21,050 | 11.45 GB | — | — | — |

At B=8 the wall time is still dominated by CPU-side dispatch: the number of
launches is shape-independent, while GEMMs get larger. The baseline training
log reports ~22.4k tok/s (`run_m5_probe.log`), matching our B=8 micro-step.

`torch.profiler` at B=1, T=1024:
- `_FusedScanFunctionBackward`: 64 calls, **8.2 ms CUDA self time** (14% of
  56.6 ms), **22.4 ms CPU self**, 66.5 ms CPU total (17%).
- Heavy small-op volume: `aten::mul` 5,293, `copy_` 5,543, `cat` 2,192,
  `div` 1,511, `add` 2,518, `sum` 1,026, `index` 1,344, `where` 1,280,
  `index_put` 768, `bmm` 640, `topk` 128 (2/chunk), `mm` 755.
- GPU kernels are mostly tiny (`vectorized_elementwise_kernel`,
  `converting_copy_kernel`, `CatArrayBatchedCopy`, `index_elementwise_kernel`),
  with cutlass GEMMs totalling only ~24% of CUDA time at B=1.

Cross-agent architecture profile (`B=2, T=1024`):
`m5 baseline 280.8 ms` vs `no-memory 87.8 ms` vs `C=1024 95.4 ms`;
32,176 launches; CPU 436 ms vs CUDA 107 ms; `aten::cat` 2,192 calls,
`cudaLaunchKernel` 83.4 ms CPU self (19.1%); `_FusedScanFunctionBackward`
CPU total 71.4 ms (16.4%). Also verified: `W_k.grad is None`, `W_beta` is
unused under `coactivate`, `gamma**256 = 1.98e-6` wipes stored masks each
chunk, and read threshold keeps ~55/128 slots (memory gate active 0.07%).
Those are semantic/quality findings; this document focuses on making the
exact m5 path launch-light and GPU-efficient (with flags/guards so semantic
fixes can be applied separately).

### 1.2 Static per-chunk op inventory (m5 reference path)

Using a TorchDispatch counter on a small m5-flag config (1 layer, B=2, T=16,
C=8, S=2): **850 forward aten ops + 566 backward aten ops for 2 chunks**
(≈425 fwd / 283 bwd aten calls per chunk; includes ~36 meta/view/select calls
and CPU scan fallback; on CUDA forward scan is 1 Triton kernel, backward adds
the PyTorch scan ops). Profile-derived GPU launches are ~469 per
layer-chunk at B=1, T=1024 (30,023 / (16 layers × 4 chunks)).

Per chunk (in Python, per layer) the reference path executes:

| stage | source | approximate launches / ops per chunk | notes |
|---|---|---|---:|
| temporal score | `episodic_memory.py:248-260` | ~8–10 | two K=1 `Linear` GEMMs on `(B,1,N,1)` + clamps/log1p/tanh |
| read logits | `eigrn.py:392`, `read_chunk:321` | **2× bmm + 2× scaling/age/add** | `_read_raw` called **twice** (duplicate QK^T + temporal MLP) |
| threshold softmax | `top_r_weights:277-293` | ~6–8 | `where`, `full_like`, `isfinite.any`, `where`, `softmax` |
| surprise | `surprise:326-337` | ~4–5 | `max`, `logsumexp`, `exp`, `sub` |
| `P_mem = W@M` | `eigrn.py:388` | 1 bmm (fp32) | separate from `K_matched` |
| `K_matched` + cosine | `eigrn.py:446-448` | bmm + ~8–10 | `einsum`, two `F.normalize` (norm+div each), mul/sum; **computed even when `aux_weight=0`** |
| gate blend + 3 controllers | `eigrn.py:409-431` | ~25–35 | 3× STE (`gt`,`to`,`sub`,`detach`,`add`) + 3×`repeat_interleave` to `(B,C,D)`; under coactivate the `m_expanded` for `P_s` is thrown away |
| coactivate math | `eigrn.py:430-439` | ~8–10 | `U*m_tok`, `U*m_mem`, `gain*`, `+`, `(1-A)*` over `(B,C,D)` |
| scan fwd/bwd | `fused_scan.py` | **1 Triton fwd + ~100–150 PyTorch bwd ops** | backward calls `parallel_scan` (reverse) + `_hillis_steele_scan` (recompute H): 2×8 doubling levels with `mul/add/cat` |
| write decay/reinforce | `update_chunk:374-400` | ~15–20 | decay, age, `W.sum`, reinforce, 2×3-operand `einsum` (dM/dK), clamp, add, mul, RMSNorm; all under autograd though detached |
| write top-k/LRU | `update_chunk:408-495` | ~25–35 | 2×topk, 4×clone, 3× (gather, RMSNorm, `where`×2, 3–4 `index_put`) |
| step counter | `update_chunk:497` | 1 in-place kernel/layer/chunk | `self.step_counter += 1` |
| stats/aux | `eigrn.py:508-520`, `621-630` | ~15–20 | 4×`torch.cat` per layer + means/squares |
| **total** | | **~300–500 launches/chunk** | matches ~469 measured |

### 1.3 FLOPs, bytes, arithmetic intensity (B=8, C=256, N=128, d_k=G=64, D=768)

Dense layers at `B*T=8192` (one layer): projections 22.55 GFLOP, SwiGLU FFN
115.9 GFLOP, head 206 GFLOP once; 16 layers forward ≈ 2.42 TFLOP, fwd+bwd
≈ 7.3 TFLOP (≈150 TFLOP/s peak on RTX 5070 Ti → compute floor ~30–50 ms).

Per-chunk memory ops (64 chunks/micro-step at T=1024):

| contraction | FLOPs/chunk/layer | bytes read+write (fp32 state) | intensity | current launches → proposed |
|---|---:|---:|---:|---|
| `Q@K^T/sqrt(dk)` | `2*B*C*N*dk` = 33.55 M | ~1.6 MB (Q,K,logits) | ~22 FLOP/B | 2× (duplicate) + ops → **1 fused read kernel** |
| threshold softmax + surprise | ~1 M elem | ~7–8 MB in ~10 passes | ~0.2 | ~12–15 → fused into read kernel |
| `W@[M\|K]` (`P_mem`,`K_matched`) | `2*B*C*N*(G+dk)` = 67.1 M | W 1.0 MB + V 0.26 MB + out 1.0 MB | ~30 | 2 bmm + cosine ops → **1 bmm** (or fused epilogue), cosine skipped/fused |
| `W_r^T @ [write_mask\|k_in]` (`dM`,`dK`) | 67.1 M | W_r/X/dM/dK ~3–4 MB | ~20 | 2 einsums (multi-op) → **1 fused contract kernel**, no grad |
| decay/clamp/RMS/hit/LRU | ~1 M elem | ~1–2 MB | <1 | ~40–60 ops → **1 fused update kernel** + topk |
| gate/coactivate | ~12 M elem-FLOP/layer | ~47 MB/layer fp32 | ~0.3 | ~30 ops → **1 fused gate kernel** (block broadcast) |
| recurrence scan | ~4.7 M + BWD | correct fwd ~3 passes (~12 MB bf16); reference bwd ~300–500 MB/chunk | ~1 | per-chunk Triton fwd + torch bwd → **global Triton fwd+bwd (1 launch each/layer)** |

**Takeaway:** memory-bank contractions are ~0.15% of forward FLOPs and <1%
of bytes at ideal bandwidth, yet produce ~70% of wall time because they are
executed as hundreds of latency-bound small kernels with Python dispatch and
dead autograd graph construction. Dense projections/FFN/head are already
matmul-native; fusing projections and FFN gate+up improves GEMM efficiency
(see [`math_matrix_parallel.md`](math_matrix_parallel.md) §2.1: 1.33–1.35×
for six projections → one `768→1792` GEMM).

### 1.4 Every source of the current overhead (checklist)

1. **Chunk loop over S** (`eigrn.py:363`): Python loop carries `h` and `mem`;
   S=4 at 1024, S=32 at 8192. Each iteration re-dispatches all chunk ops and
   slices; lists `H_parts/p_soft_parts/...` are concatenated at the end.
2. **m5 cannot fuse** (`can_fuse` at `eigrn.py:347-355` is false because
   `temporal`, `read_threshold`, `write_topk=3`, `write_threshold=0.3`,
   `coactivate` are all set): the Triton `fused_logits`/`fused_read_update`
   path is bypassed.
3. **Duplicate read** (`eigrn.py:392-393`): `_read_raw` is called explicitly
   and again inside `read_chunk`; QK^T bmm, temporal MLP, age penalty, logit
   allocation all happen twice per chunk. (Even the m2 fused path duplicates
   read inside `fused_read_update`.)
4. **Temporal MLP on a K=1 tensor**: `phi` is Linear(1,16)→GELU→Linear(16,1)
   evaluated on `(B,1,N,1)`; PyTorch dispatches tiny GEMMs/elementwise ops
   per chunk. The score is a per-slot bias `(B,1,N)`, shared over all C rows;
   it should be computed once per chunk as an elementwise 16-wide broadcast
   (or inside the read kernel).
5. **Threshold softmax/surprise materialize full `(B,C,N)` tensors multiple
   times**: `where`, `full_like(-inf)`, `isfinite.any`, another `where`,
   `softmax`, plus separate `max`/`logsumexp`/`exp`. Each is 1–2 MB/chunk and
   launch-bound.
6. **Triple controller + `repeat_interleave`**: 3 calls per chunk in
   coactivate; each materializes `(B,C,D)` (3 MB bf16 / 6 MB fp32) from
   `(B,C,G)`. Under coactivate `controller(P_s)`'s expanded mask is discarded
   (only `m_eff` for stats); `U` is multiplied twice and combined.
7. **Many denormalized/duplicate elementwise ops over `(B,C,D)`**: gate blend,
   `U*m_tok`, `U*m_mem`, `gain*`, add, `(1-A)*`, `b_s`, controller expansions.
8. **Four memory contractions as separate fp32 einsums/bmms**:
   `P_mem`, `K_matched`, `dM`, `dK`; `W`, masks, keys, ages are fp32, and
   PyTorch fp32 `bmm` (non-TF32 default) runs on CUDA cores; separate
   launches and redundant `W` reads. They should be augmented
   `W@[M|K]` and `W_r^T@[write_mask|k_in]`, or fused into Triton kernels.
9. **Aux/key-align computed at zero weight**: bench harness and `train.py`
   default `aux_weight=0.0`, yet `K_matched = W@keys`, `_cosine` (which
   L2-normalizes `Q` even though it is already RMS-normalized), `conf`, and
   full-T stats are computed and retained in autograd graph; `m_eff` STE graph
   is built only to be detached for sparsity logging.
10. **Dead update autograd**: `update_chunk` runs with autograd enabled
    (building graph for dM/dK/clamp/RMS/scatter) then result is immediately
    `.detach()`ed; `K_in` only enters the write path so `W_k.grad is None`
    (confirmed CPU + cross-agent). Running it under `torch.no_grad()` is exact
    for the current detach policy (measured alone: ~2.5% wall reduction at
    B=8; mainly enables Triton forward-only kernels and avoids saved-tensor
    churn).
11. **Write scatter loop**: `for j in range(3)` with `keys.clone()`,
    `masks.clone()`, `ages.clone()`, timestamps clone and 3–4 `index_put`
    each iteration; 3 candidates can be one simultaneous scatter because LRU
    slots are distinct; candidates positions can be gathered once.
12. **Scan backward Hillis–Steele**: Python doubling loop with `torch.cat`
    each level, done twice per chunk (reverse suffix scan + `h_prev`
    recompute) in fp32; ~100–150 kernels/chunk and hundreds of MB of traffic.
13. **Forward scan called per chunk** instead of once over full T; exact
    because memory read/write/gating does not depend on `h` or `H_s`
    (`math_simplification.md` §2.4). `H_parts` cat at end is a redundant copy.
14. **`step_counter += 1` in-place GPU op per chunk per layer**; for training
    fresh state the absolute offset cancels after `clamp(max=1e6)` (written
    timestamps and read time share base; empty slots clamp at 1e6), so a local
    chunk index `0..S-1` is equivalent for fresh states (keep persistent
    counter for stateful decode).
15. **Stats accumulation and cats**: `p_soft`, `m_eff`, `cos`, `conf` are
    concatenated over chunks/layers and reduced at the end; only scalar sums
    are needed (`mean(P_s)`, `mean(cos*conf)`, active count), and none at all
    if `aux_weight==0` / eval / decode.
16. **Mixed dtypes / fp32 state**: memory `keys/masks/ages` are fp32; `P_mem`,
    `W@K`, `dM/dK` and many elementwise ops run fp32, while dense layers run
    bf16; fused kernels can load bf16/fp32 and accumulate fp32 with explicit
    control (see numerical notes).
17. **No graph capture**: fixed shapes (`B,C,T,N,dk,G` static for a run) and
    no data-dependent host sync in m5 (`torch.where` guard used instead of
    `bool(...)`), so once ops are static custom ops + buffers, the whole
    micro-step can be CUDA-graph captured or `torch.compile`d; current m5 path
    pays ~250–400 ms CPU dispatch per micro-step.

---

## 2. Proposed fused kernels and exact rewrites

### 2.1 Single-read fused m5 read (`fused_read_m5`)

One Triton kernel per chunk (`_m5_read_fwd_kernel` in prototype) computes, for
a query block `BLOCK_C=16` × all `N=128` slots:
1. `S = Q K^T / sqrt(d_k)` via `tl.dot` (fp32 accumulate);
2. subtract `lambda_age*age` and add precomputed `time_score` (per-slot
   `(B,N)` bias; temporal `phi` computed once via `temporal_score_fast` or
   folded into the kernel);
3. threshold mask `logits >= read_threshold`; compute thresholded softmax `W`
   including the exact all-below-threshold uniform `1/N` fallback;
4. raw-surprise reduction `1 - 1/sum(exp(logits - max))`;
5. stores `W (B,C,N)`, `surprise (B,C)`, and minimal backward state
   (`logits`, `row_max`, `sum_exp`, `any_kept`).

Custom `torch.autograd.Function` backward (`_m5_read_bwd_kernel`) fuses the
thresholded-softmax Jacobian and surprise Jacobian:
- for kept rows: `dW/dl_i = W_i (gW_i - sum_j gW_j W_j)`; zero for masked-out
  entries and for all-below rows (uniform fallback is constant);
- `dsurprise/dl_i = p_max * (p_raw_i - 1[i == argmax])` with raw dense softmax
  (all logits, including below-threshold, as in reference);
- `dQ = g_logits @ K / sqrt(d_k)` in the same kernel, and
  `dtime_score[b,n] = sum_c g_logits[b,c,n]` via atomic add.

**Verified exactness (prototype, CUDA):** W err 1.2e-7, surprise err 1.8e-7,
dQ err 8.9e-8, dtime err 1.2e-7; all-below fallback W err 0, surprise err
6e-8. Per-chunk `B=8,C=256,N=128,dk=64` fwd+bwd: reference 561 µs vs fused
264.5 µs (**2.1×** end-to-end Python-call timing; exact fp32 IEEE dot).
In the real model this additionally removes the **duplicate `_read_raw`**
call, so the model-level read saving is larger than 2.1×.

**Augment the value contraction:** compute `[P_mem | K_matched] = W @ [M|K]`
as one bmm (or fuse `tl.dot(W, M_tile)` into the read kernel epilogue when
`G=64`), avoiding two bmms and one full read of `W`. If `aux_weight==0` and
stats aren't requested, skip `K_matched`/cos entirely; when needed, fuse
cosine normalization into one small kernel (or use `||Q|| ≈ sqrt(d_k)` since
`Q` is RMS-normalized, saving two normalize passes; verify tolerance).
Also keep a top-`r` path (`read_threshold is None`) for m2/ablations, either
with `tl.topk` or a tiny separate mask kernel.

**Integration sketch:**
```python
# once per chunk, in EIGRNBlock
t_now = local_chunk_idx            # fresh-state train/eval; persistent counter for decode
dt = (t_now - mem.timestamps).clamp(0.0, 1e6)   # (B,N)
time_score = temporal_score_fast(self.memory.phi, dt)  # (B,N), 4-layer-free elementwise
W_s, surprise_s = fused_read_m5(
    Q_s, mem.keys, mem.ages, time_score,
    threshold=self.memory.read_threshold, lambda_age=self.memory.lambda_age)
# optional single augmented bmm:
PV = torch.bmm(W_s, torch.cat([mem.masks, mem.keys], dim=-1))  # (B,C,G+dk)
P_mem_s, K_matched = PV[..., :G], PV[..., G:]
```

### 2.2 Fused m5 write (`fused_write_m5`, forward-only)

Legal because `MemoryState` is detached every chunk; if the architecture
agent's P1 Option B later removes detach to train keys, either keep a
differentiable variant or detach every K chunks. With current semantics, wrap
in `torch.no_grad()` and detach all inputs (`W`, `surprise`, `write_mask`,
`k_in`, state). Two Triton kernels replace ~40–60 launches:

1. **`_write_contract_kernel`** (grid `(B, ceil(N/16))`): loops over C blocks
   and computes in fp32 accumulation:
   - `dM[b,n,g] = sum_c W[b,c,n] * clamp(1-surprise[b,c]) * write_mask[b,c,g]`
   - `dK[b,n,d] = sum_c W[b,c,n] * clamp(1-surprise[b,c]) * k_in[b,c,d]`
   - `w_slot[b,n] = sum_c W[b,c,n]`, and `age_hit = 0` if `w_slot > eps_hit`
     else `ages + C`.
   Mathematically this is the augmented single GEMM
   `W_r^T @ [write_mask | k_in]`; the kernel avoids materializing `W_r` and
   the concat `X` (loads each operand tile with `reinforce` multiply).
2. Python selects the top-`k` candidates and LRU slots with two tiny 1-D
   `torch.topk` calls (or fold into kernel later):
   `topk(surprise, 3)`, `keep = top_vals > write_threshold`,
   `topk(age_hit, 3, largest=True).indices`.
3. **`_write_update_kernel`** (grid `(B, N)`, one program per slot): fuses
   decay `gamma^C*M + eta*dM`, clamp `[0,1]`, key update `K + eta*dK`,
   RMSNorm over `d_k`, hit age preservation, and the vectorized LRU novelty
   insertion (loops statically over up to 3 candidates; for a matching evict
   slot, overwrites key = RMSNorm(`k_in[b,pos]`), mask = `write_mask[b,pos]`,
   age = 0, timestamp = `t_now`). No clones, no 3-iteration `index_put`, no
   separate `step_counter += 1` kernel (local chunk index; increment the
   persistent counter once per forward/layer for decode).

**Verified exactness (prototype, CUDA):** keys max err 4.8e-7, masks 1.5e-8,
ages 0, timestamps 0 vs `EpisodicMemoryBank.update_chunk` with all m5 flags.
Benchmark at `B=8,C=256,N=128,dk=G=64`: reference **966 µs/chunk** vs fused
**99 µs/chunk (9.7×)** (including two topk Python calls; no backward).

### 2.3 Fused scan forward + backward, hoisted out of chunk loop

**Hoist:** because memory evolution, gating, `A_t`, and `b_t` are all
independent of `h`/`H_s` (`math_simplification.md` §2.4), accumulate
`A` and `b` slices over the chunk loop and run **one global scan per layer**
after the loop:
```python
A_parts, b_parts = [], []
for s in range(S):
    ... read/gate ...
    A_parts.append(A_s); b_parts.append(b_s)
A_all = torch.cat(A_parts, dim=1)   # or preallocated buffers written in-kernel
b_all = torch.cat(b_parts, dim=1)
H = fused_scan_triton(A_all, b_all, h0)   # one call per layer
h_last = H[:, -1]
```
This removes `S-1` scan autograd nodes and `H_parts` concatenation. At
`T=8192, C=256` S=32 → 32× fewer scan calls per layer; use a two-pass
tile-parallel forward/backward when `T` is large (phase 1: independent
tile-local scans over `(B, D/32, ceil(T/256))`; phase 2: scan 32 tile
operators; phase 3: compose/store) to expose more than 192 programs.

**Triton backward (`_scan_bwd_kernel`):** one launch per scan. With reverse
index `k = T-1-t`:
```
G_0 = dH[T-1]
G_k = dH[T-1-k] + A[T-k] * G_{k-1},  k>=1
```
Run a tile-local `tl.associative_scan` with multiplier `A[t+1]` (`1` at
`t=T-1`) and additive `dH[t]`, carrying the composed operator across tiles
in registers. For each valid row, load `h_{t-1}` from saved forward `H`
(`h0` at `t=0`), store `dA_t = G_t * h_{t-1}` and `dB_t = G_t`; after the
final tile, `B_acc == g_0`, so `dh0 = A_0 * g_0` is stored without any second
scan. Save only `(a, h0, H)` for backward (no `b`, no recomputed forward
states; `H` in input dtype is exact for fp32, and a saved fp32 `H` or
recompute option matches fp32 reference for bf16). One forward + one
backward kernel replaces ~100–150 PyTorch ops per chunk and cuts scan
traffic ~50×.

**Verified exactness (prototype, CUDA, fp32):** forward err 7.2e-7, dA
1.4e-6, dB 4.8e-7, dh0 3.6e-7. Benchmark `B=8,T=1024,D=768` fwd+bwd:
PyTorch Hillis–Steele 14.3 ms; current Triton-fwd + PyTorch-bwd **8.3 ms**;
new Triton fwd+bwd **0.2 ms (33.3× vs current)**. (Forward kernel casts loads
in-register to fp32 and writes directly to output dtype, avoiding the
`.to(fp32)`/`.to(dtype)` copies of the existing wrapper.)

### 2.4 Fused controller / coactivate gate + online aux/stats

`coactivate_gate_fast` (prototype, exact to 4.8e-7):
```python
m_tok = (P_tok > tau).to(dtype) + (P_tok - P_tok.detach())       # STE, (B,C,G)
m_mem = (P_mem > tau).to(dtype) + (P_mem - P_mem.detach())
gain  = (1.0 - surprise).clamp(0.0, 1.0).unsqueeze(-1)          # (B,C,1)
gate  = m_tok + gain * m_mem
U_blk = U.reshape(B, C, G, block_size)                           # block_size = D/G = 12
U_tilde = (U_blk * gate.unsqueeze(-1)).reshape(B, C, D)
b = (1.0 - A) * U_tilde
```
This avoids materializing up to three `(B,C,D)` `repeat_interleave` masks
and the multiple `U*`/`add` passes; a single Triton elementwise kernel can
take `(Pt, Pm, beta, surprise, U, A)` and emit `(b, hard_tok, hard_mem,
stats_partials)` in one read/write per element. (Use bf16 gate tensors /
fp32 math carefully to match reference within tolerance.)
- Drop `controller(P_s)`'s expanded mask under coactivate — only the hard
  mask `(P_s > tau)` count is used for sparsity logging; compute it detached
  (`active_sum += (P_s > tau).sum().detach()`) with no STE/graph.
- Accumulate aux statistics **online** as scalars:
  `p_sum += P_s.sum(); align_sum -= (cos*conf).sum()` per chunk; at the end
  `sparse = lambda_sparse*(p_sum/(B*T*G)-rho)^2`,
  `key_align = -lambda_aux*align_sum/(B*T)`. No `(B,T,G)` stats list/cat.
- Add `need_aux=False` path (or `aux_weight`-aware call from trainer/harness)
  that skips `K_matched`, cosine, and all stats when `aux_weight==0`
  (benchmark and default train use 0.0). Keep default `need_aux=True` for API
  tests / `test_forward_train_contract`.
- Under coactivate, `beta`/`W_beta` is unused (`math_simplification.md`
  §3.3); still compute it for API compatibility, or skip its projection
  column when `coactivate` and aux disabled (documented dead parameter; not
  a semantic change to CE).

### 2.5 Dense fusion and layout

- **Six projections → one GEMM:** `W_all = cat([W_u,W_a,W_q,W_k,W_c,W_beta])`
  `(1792,768)`, bias `[0,0,0,0,b_c,b_beta]`; one `F.linear(z, W_all, b_all)`,
  split views; apply sigmoid/RMSNorm after. Cross-agent measured 1.33× fp32 /
  1.35× bf16 for projection fusion alone (`6 linears 0.823→0.620 ms` fp32,
  `0.243→0.180 ms` bf16 at B=5,T=1024), plus 5 fewer launches and one read
  of `z` instead of six. To keep checkpoints/`state_dict` compatible, keep
  original `nn.Linear` modules and cache a fused weight buffer refreshed after
  optimizer step / on `load_state_dict` (or register one parameter with
  slice views; avoid `torch.cat` every forward if graph capture is used).
  Since `K_in` is only used in the detached write path, `W_k` has no CE
  gradient (grad None); optionally compute `K_in` under `no_grad` or skip
  ignoring its gradient when `collect_grad=False` (keep behavior identical).
- **FFN gate+up → one GEMM:** `W_gu = cat([w_gate, w_up])` `(6144,768)`,
  one `(BT,768)×(768,6144)` GEMM then split `silu(gate)*up`, then
  `w_down`; saves one input read and one launch per layer (large N=6144 is
  tensor-core friendly).
- **Precompute `V_update = (1-A)*U`** or `slope = sigmoid(-a)` where useful
  to avoid recomputing `(1-A)`; fuse with gate kernel.
- **Tied head / CE:** training head `(BT,D)×(D,V)` is the largest single
  GEMM (~206 GFLOP at B=8,T=1024) and materializes `(B,T,V)` bf16 (~268 MB).
  Fused linear+cross-entropy (chunked vocab / Liger-style) can cut activation
  memory and bandwidth; optional after memory-path fusion.
- **Chunk state buffers:** ping-pong preallocated memory state buffers across
  chunks for graph capture; write update outputs through the fused Triton
  kernel directly into the next buffer.
- **`torch.cuda.Stream`/graph capture:** with static shapes and no host sync,
  capture one fwd+bwd micro-step (or whole grad-accum step) using CUDA graphs
  once custom ops are registered; see §2.6.

### 2.6 Launch elimination via `torch.compile` / CUDA graphs

Once chunk ops are reduced to ~6–10 custom Triton launches per chunk and
dense GEMMs are fused:
1. **Remove graph-hostile state from forward:** replace `self.memory.step_counter += 1`
   and `_sparsity_sum/_count` in-place buffer updates in the training path
   with local chunk indices and Python-side scalar accumulation (or update
   after the compiled region). Pass fresh initial memory keys as an input
   buffer generated outside the graph (`init_keys` copy) so RNG replay does
   not fix keys across micro-batches.
2. **Register Triton ops as `torch.library.custom_op` + `register_autograd`**
   (or keep `torch.autograd.Function` with `torch.compile` if compatible) so
   Dynamo/Inductor can trace the block without graph breaks; use
   `torch.compile(model, fullgraph=True)` for elementwise/gate/controller
   chains that are not manually fused, and `mode="reduce-overhead"`
   / `torch.cuda.CUDAGraph` for the static micro-step (input copy in, loss
   out, backward captured as one graph).
3. **Expected effect:** the current B=8 micro-step has ~250–400 ms CPU
   dispatch overhead inside a 389 ms wall; capture collapses CPU cost to
   graph replay (~µs) and lets wall time approach the GPU kernel time
   (after fusion, target ~130–200 ms → ~40–65k tok/s, GPU util ~70–90%).
   Keep an A/B benchmark under the lock and verify numerical equality of
   logits/loss/grads to tolerances before switching training.
4. **Decode/prefill:** `step()` (T=1,C=1) has identical launch explosion per
   layer (~27 ms/token measured by architecture agent); the same fused
   read/write kernels + CUDA graph of the 16-layer step loop can cut decode
   by 3–10× while preserving persistent `step_counter`/timestamps. Prefill at
   T=8192 has S=32 chunks/layer; hoisted global scan + fused read/write is
   especially valuable there (current reported 8k prefill ~0.93 s).

---

## 3. Integration plan and expected gains

### 3.1 Priority order

| priority | change | exactness | expected gain |
|---|---|---|---|
| P0 | Remove duplicate `_read_raw` call (compute logits once; derive W/P_mem/surprise) | exact | removes 1 bmm + temporal MLP + ~10 kernels per chunk/layer; ~1.2–1.4× read path |
| P0 | Wrap write update in `no_grad` (detach `W/surprise/write_mask/k_in/state`) | exact forward; dead graph | measured alone ~2.5% wall at B=8; prerequisite for forward-only Triton write |
| P0 | `need_aux=False` when `aux_weight==0`; online scalar stats; drop unused `P_s` controller expansion; skip cosine when off | exact when aux off | removes key-align bmm/cosine/cats; several % CPU/GPU; lower memory |
| P0 | Local chunk time index for fresh-state training; single persistent counter for decode | exact (clamp cancels absolute base) | removes 1 in-place kernel per chunk/layer + graph-hostile state |
| P0 | Fuse 6 projections (1792 GEMM), FFN gate+up (6144 GEMM), precompute temporal slot bias | exact | ~1.33–1.35× projection GEMM + fewer launches/reads; ~0.2–0.5 ms/layer |
| P1 | Fused Triton scan fwd+bwd + hoist scan to full T per layer | exact | scan microbench **33×** (`8.3→0.2 ms`); removes ~100+ kernels/chunk, ~8.2 ms CUDA/22 ms CPU at B=1 |
| P1 | Fused m5 read kernel (+ fused backward), augmented `W@[M\|K]` | exact (fp32 IEEE verified); optional bf16/tf32 | read microbench **2.1×**; model-level more with duplicate removal; ~10–15 fewer passes over `(B,C,N)` |
| P1 | Fused m5 write (2 Triton kernels, no grad, fused LRU) | exact | write microbench **9.7×** (`966→99 µs`); ~50–70 fewer kernels/chunk |
| P1 | Fused gate/coactivate broadcast kernel + online stats | exact | removes 3× `(B,C,D)` repeats and ~25–35 launches/chunk |
| P2 | CUDA graph / `torch.compile` capture of static micro-step (and decode step) | exact | eliminates 250–400 ms CPU dispatch at B=8; pushes GPU util to ~70–90% |

### 3.2 Expected end-to-end numbers (honest ranges)

- Current B=8, T=1024 micro-step: **~389 ms / 21.0k tok/s**, ~30k launches,
  ~11.45 GB peak; baseline log ~22.4k tok/s.
- After P0+P1 kernel fusion: launch count per micro-step ~30k → ~800–1,500
  (≈25–35× fewer); Python dispatch ~250–400 ms → ~20–40 ms; GPU kernel time
  drops from ~56.6 ms (B=1) / memory-path-dominated at B=8 as scan + write +
  read ops become bandwidth-efficient. Expected wall **~150–220 ms** at B=8
  → **35–55k tok/s** (1.6–2.6×), GPU utilization ~30–50% → ~65–85%.
- After CUDA graph capture: wall ≈ GPU kernel time; target **~40–60k tok/s**
  at B=8, approaching transformer m0 ~51k tok/s. (Upper bound: dense GEMM
  bandwidth/compute floor ~30–50 ms fwd+bwd at peak; realistic bf16 GEMM
  efficiency + head + memory path gives the 130–200 ms range.)
- Decode: same kernels + CUDA graph for `step()`; 3–10× per-token speedup
  from ~27 ms/token, prefill at 8k from ~0.93 s substantially reduced.
- Quality: P0/P1 changes are exact at fp32 (prototype errors <1.5e-6);
  no change to the m5 math. (Architecture agent's P1 fixes for `W_k`,
  `W_beta`, decay `gamma`, read threshold/confidence fallback, and detach
  policy are orthogonal quality improvements and should be ablated separately;
  if detach is removed to train keys, do not use the `no_grad` write kernel
  blindly — use a differentiable variant or detach every K chunks.)

### 3.3 Exactness / numerical notes

- Thresholded-softmax gradient: reference `where(logits>=rho, logits, -inf)`
  has zero gradient for masked-out logits; all-below fallback returns uniform
  `1/N` (constant) so its Jacobian is zero; our backward restricts the softmax
  Jacobian to kept entries and zeros `any_kept=False` rows. Verified against
  autograd to 1e-7.
- Surprise gradient uses raw dense softmax over all N logits because
  `surprise = 1 - max(softmax(logits))` uses full `logits`; `p_raw` and
  `argmax` indicator included (verified to 1e-7).
- `time_score` is a per-slot `(B,N)` bias shared over `C`; `dtime_score =
  sum_c dlogits` (verified to 1e-7). `temporal_score_fast` is mathematically
  identical to `phi` (K=1 first layer is `x*w0+b0`; second layer dot; verified
  to 4.8e-7), and unlocks fusion/compile of the temporal MLP.
- Local chunk index vs persistent `step_counter`: for fresh states,
  `timestamps` written in a forward are `base + chunk_idx + 1`, read
  `t_now = base + chunk_idx`, so `dt` is identical; empty-slot timestamps
  `-1e6` clamp to `1e6` under either base; written slots never reach the
  clamp during typical sequences (check long training `base` precision if
  keeping persistent buffer; using local indices actually avoids fp32
  precision loss as `step_counter` grows). Decode `step()` with carried
  state must retain the persistent/monotonic counter so `dt` grows across
  tokens.
- Prototype `fused_read_m5`/`fused_write_m5`/`fused_scan_triton` use IEEE
  fp32 `tl.dot` to prove exactness; for production bf16/tf32 tensor-core
  inputs can be enabled behind a flag and validated on loss/grad tolerances
  (existing `fused_logits` already uses `input_precision="ieee"` for exact
  match; dense linears already use bf16 autocast).
- If `need_aux=False`, `aux` values are zero scalars without graph; keep the
  default `forward_train` signature behavior unchanged for tests unless a
  trainer opts in.

---

## 4. Code sketches

### 4.1 EIGRNBlock fast-path structure (after P0/P1)

```python
z = self.norm1(x)
proj = self._fused_projections(z)   # one GEMM: 768 -> 1792
U, A_log, Q_raw, K_raw, P_log, beta_log = proj.split(...)
A = torch.sigmoid(A_log)
Q = _rms_norm(Q_raw)
K_in = _rms_norm(K_raw)
P_tok = torch.sigmoid(P_log)
beta = torch.sigmoid(beta_log)

A_parts, b_parts = [], []
p_sum = z_sum = align_sum = active_sum = 0.0
for s in range(S):
    c0, c1 = s * C, min(s * C + C, T)
    Q_s, K_s, Pt_s, beta_s, U_s, A_s = Q[:, c0:c1], K_in[:, c0:c1], P_tok[:, c0:c1], beta[:, c0:c1], U[:, c0:c1], A[:, c0:c1]

    if self.use_memory:
        dt = (s - mem.timestamps).clamp(0, 1e6)
        tscore = temporal_score_fast(self.memory.phi, dt)       # (B,N)
        W_s, surprise_s = fused_read_m5(Q_s, mem.keys, mem.ages, tscore,
                                        threshold=self.memory.read_threshold,
                                        lambda_age=self.memory.lambda_age)
        P_mem_s = torch.bmm(W_s, mem.masks)                     # or augmented W@[M|K]
        # ... key_align only if collect_aux ...
    else:
        P_mem_s = zeros; surprise_s = ones

    P_s = beta_s * Pt_s + (1 - beta_s) * P_mem_s
    # coactivate exact broadcast STE gate, no repeat_interleave materialization
    U_tilde_s, m_tok, m_mem = coactivate_gate_fast(
        U_s, Pt_s, P_mem_s, surprise_s, self.cfg.tau, D // G)
    b_s = (1 - A_s) * U_tilde_s
    A_parts.append(A_s); b_parts.append(b_s)

    # online scalar stats (or skip when need_aux=False)
    p_sum = p_sum + P_s.sum()
    active_sum = active_sum + (P_s > self.cfg.tau).sum().detach()

    if self.use_memory:
        write_mask = Pt_s.detach() if self.coactivate else P_s.detach()
        with torch.no_grad():
            mem = fused_write_m5(
                mem.keys, mem.masks, mem.ages, mem.timestamps,
                K_s.detach(), write_mask, W_s.detach(), surprise_s.detach(),
                gamma=self.memory.gamma, eta=self.memory.eta,
                eps_hit=self.memory.eps_hit,
                write_topk=self.memory.write_topk,
                write_threshold=self.memory.write_threshold,
                t_now=float(s + 1),   # reference step_counter+1; local base for fresh
            )

A_all = torch.cat(A_parts, dim=1)
b_all = torch.cat(b_parts, dim=1)
H = fused_scan_triton(A_all, b_all, h0)      # ONE Triton fwd/bwd scan per layer
y = x + H
y = y + self._ffn(self.norm2(y))              # fused gate/up GEMM option
# aux scalars built from p_sum/align_sum only; no per-chunk stat cat
```

### 4.2 Fused m5 write wrapper contract

```python
# self-contained prototype (add stage9/ideas to PYTHONPATH or import by path):
from perf_kernels_proto import fused_write_m5
# returns (keys, masks, ages, timestamps), all detached/new tensors
# PRE-CONDITION: called under torch.no_grad(); W/surprise/write_mask/k_in detached
# Exact to reference for temporal/read_threshold/topk=3/threshold=0.3/coactivate.
```

### 4.3 CUDA-graph capture sketch (after custom-op registration)

```python
# static input/output buffers per micro-batch shape (B,T)
static_x = torch.empty(B, T, dtype=torch.long, device="cuda")
static_y = torch.empty_like(static_x)
static_init_keys = [torch.empty(B, N, dk, device="cuda") for _ in range(L)]
g = torch.cuda.CUDAGraph()
# warm up on a side stream, then inside capture:
with torch.cuda.graph(g):
    model._init_keys_override = static_init_keys   # input buffer copied per step
    logits, aux = model.forward_train(static_x, static_y, collect_aux=False)
    loss = F.cross_entropy(logits.reshape(-1, V), static_y.reshape(-1))
    loss.backward()
# replay: copy input ids / fresh init keys / zero grads, then g.replay()
```
Caveats: remove persistent in-place module buffers from the captured region
(or keep a separate decode path), generate fresh initial memory keys on
device outside the graph into static buffers, and keep custom ops
`torch.library.custom_op` / `register_autograd` so Dynamo/Inductor does not
graph-break on Python/Triton calls. Validate captured grads against eager
with matched seeds (initial keys input buffer).

---

## 5. GPU validation (locked micro-tests)

All commands used the Stage 9 cooperative GPU lock; no shared source files or
running workloads were touched.

### 5.1 Prototype test + benchmark

```bash
python3 stage9/tools/gpu_lock.py run --min-free-gib 4 --timeout 240 --free-timeout 120 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python \
  stage9/ideas/perf_kernels_proto.py --test --bench
```

Output (RTX 5070 Ti 16 GB, Turing/Blackwell Triton 3.9):

```
=== tests on cuda ===
read fwd W max err  : 1.1920928955078125e-07
read fwd surp err   : 1.7881393432617188e-07
read bwd dq max err : 8.940696716308594e-08
read bwd dt max err : 1.1920928955078125e-07
read all-below W err: 0.0 surp err: 5.960464477539063e-08
write keys err : 4.76837158203125e-07
write masks err: 1.4901161193847656e-08
write ages err : 0.0
write ts err   : 0.0
scan fwd err: 7.152557373046875e-07
scan dA err : 1.430511474609375e-06
scan dB err : 4.76837158203125e-07
scan dh0 err: 3.5762786865234375e-07
temporal score err: 4.76837158203125e-07
coactivate gate err: 4.76837158203125e-07
ALL TESTS PASSED

=== benchmarks on cuda (B=8, C=256, N=128, dk=64, G=64) ===
read fwd ref           :    194.9 us/chunk
read fwd+bwd ref       :    561.1 us/chunk
read fwd+bwd fused     :    264.5 us/chunk  (2.1x)
write ref              :    965.9 us/chunk
write fused            :     99.2 us/chunk  (9.7x)
scan ref Hillis-Steele :     14.3 ms
scan old fused (Triton fwd + PT bwd):     8.3 ms
scan new (Triton fwd + Triton bwd)  :      0.2 ms  (33.3x vs old)
```

(Verified also with `--test --bench` after replacing `ieee` dot with tf32/bf16
in a temporary copy: timings within ~5% because these micro-tests include
Python/autograd dispatch and small-GEMM latency; use bf16/tf32 option only
after validating numerical tolerances on the actual model.)

### 5.2 Full-model profiling (locked, read-only)

```bash
python3 stage9/tools/gpu_lock.py run --min-free-gib 8 --timeout 300 --free-timeout 180 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python /tmp/opencode/prof_gpu2.py
```

Results:
- `B=1, T=1024`: wall 236.7 ms, 4,326 tok/s, peak 2.20 GB; 30,023 CUDA device
  events; summed CUDA self time 56.6 ms; profiler CPU self 385.7 ms / 155,945
  CPU events; `_FusedScanFunctionBackward` 8.2 ms CUDA / 22.4 ms CPU self.
- `B=8, T=1024`: wall 389.2 ms, 21,050 tok/s, peak 11.45 GB.
- Cross-agent architecture profile (`B=2,T=1024`, 280.8 ms baseline vs 87.8 ms
  no-memory vs 95.4 ms C=1024; 32,176 launches; CPU 436 ms vs CUDA 107 ms) is
  consistent and confirms memory-path launch overhead is ~69% of micro-step.
- Isolated `no_grad` patch on `EpisodicMemoryBank.update_chunk` at
  `B=8,T=1024`: 359.1 ms → 350.2 ms (~2.5% wall reduction, same peak 11.45 GB;
  losses not directly comparable because `init_state` draws fresh random keys
  each forward, but forward math is unchanged). Useful as a cheap cleanup and
  prerequisite for forward-only Triton write kernels.

### 5.3 Recommended next implementation/validation steps (outside this file)

1. Port `fused_read_m5`, `fused_write_m5`, `fused_scan_triton`,
   `temporal_score_fast`, `coactivate_gate_fast` into a guarded fast path in
   `EIGRNBlock`/`EpisodicMemoryBank` (only when shapes/config match; keep
   reference fallback and CPU fallback).
2. Add exact-equivalence tests against the reference on GPU for all five m5
   flags, gradients (`Q`, `Q`/`K`/`write_mask` as applicable, `phi`, `W_u/A/
   P_tok/P_mem` gate), and C=1 prefill-vs-step.
3. Apply the P0 cleanups (dedupe `_read_raw`, `no_grad` update, `need_aux=False`,
   online scalar stats, local chunk index in `forward_train`, fused
   projection/FFN, temporal broadcast) and A/B benchmark at B=8, T=1024 under
   the lock; confirm GPU kernel count drops from ~30k to ~1k and wall from
   ~389 ms toward ~200 ms.
4. Add CUDA-graph/compile capture after removing in-place buffers from forward
   and injecting fresh initial memory keys; verify grads match eager before
   enabling in training.
5. Run the quality-neutral throughput bundle (E10 in
   `perf_architecture_training.md`) together with architectural fixes
   (`W_k` gradient, `W_beta`/coactivate, decay `gamma**C`, read threshold /
   confidence/fallback) as separate ablations so throughput and quality
   effects are attributed cleanly.
