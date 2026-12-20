# Stage 9 — EIGRN-Human (m5): Architecture / Training-Dynamics Bottlenecks and Prioritized Proposals

Date: 2026-12-18  
Scope: read-only analysis of `stage9/src/stage9/` and `eigrn/` artifacts, plus short locked GPU micro-profiling. No shared source or running workloads were modified.

---

## TL;DR

The m5 validation-perplexity gap at 2k steps is **not** primarily a missing-token or data mismatch: m0 and m5 both trained for **2000 optimizer steps × 65,536 tokens/step = 131,072,000 tokens** on the same FineWeb-Edu shards, optimizer, LR schedule, and tokenizer. The baseline reports stating “~327M tokens” are stale/inconsistent with the logged metrics.

The gap and the throughput gap have **separate, concrete causes**:

1. **The human-memory extensions are largely disconnected from learning and from forward signal** (quality):
   - `W_k` (memory key projection) receives **no gradient at all** (`grad is None`) because every memory write result is immediately detached (`MemoryState.detach()` / `update_chunk(...).detach()`), and `K_in` is used nowhere else. Its checkpoint variance remains at the untrained init value.
   - `W_beta` is **dead under `coactivate=True`**, because the coactivate branch never uses `beta`; its checkpoint bias is exactly `3.0000` with std `0.0000` (untrained init), and its gradient is `0` even when CE is backpropagated.
   - `gamma = 0.95` is applied **per token** as `gamma ** chunk_size`; with the actual `chunk_size=256` this is **`1.983e-06` per chunk**, an effective mask half-life of **13.5 tokens**. All stored masks are effectively wiped every chunk.
   - `read_threshold=0.5` on raw logits keeps **55/128 slots on average (43%)**; read weights have entropy **3.17 nats (~24 effective slots)** and max weight **0.15**. `P_mem` mean is **0.072**, below `tau=0.5`, so the memory gate is active on only **0.07% of gate blocks**. The memory path is almost a forward no-op.
   - `surprise = 1 - max(softmax(all 128 slots))` averages **0.930**, so `conf = 1 - surprise ≈ 0.070`; this suppresses both co-activation gain and slot reinforcement by ~14×, and `write_threshold=0.3` never filters (`written_frac=1.0`).
   - The all-below-threshold read fallback returns **uniform `1/N`** weights; this makes `w_slot = C/N` (2.0 at C=256, 0.5 at C=64) exceed `eps_hit=1e-3`, marking **every slot hit**, resetting **all ages to 0** (LRU collapse), and uniformly reinforcing every slot on a "nothing relevant" query. On the profiled window, 0.37% of query rows hit fallback on average, but the worst layer/chunk had **10.6%** of rows all-below-threshold, so this is not merely theoretical.
   - `chunk_size` is actually **256**, not the documented 64 (`config.py` omits it, `EIGRNConfig` default is 256). Timestamps and gamma are in **chunk units** during train/eval but **token units** during decode (`step()` uses `C=1`), so training and decoding see different memory dynamics.

2. **The base EIGRN training implementation is CPU/launch-bound, not compute-bound** (throughput):
   - Our locked GPU profile of one m5 micro-step (`B=2, T=1024`, fwd+loss+bwd) shows **32,176 CUDA kernel launches**, CPU time **436 ms** vs GPU time **107 ms** (profiler overhead included), and **`aten::cat` 2,192 calls** / **`aten::mul` 5,293 calls** / **`aten::bmm` 640 calls**.
   - Baseline m5 fwd+bwd at B=2 is **280.8 ms (7,294 tok/s)**; `no_memory` is **87.8 ms (23,337 tok/s)**; `chunk_size=1024` is **95.4 ms (21,471 tok/s)**. The Python chunk loop + non-fused memory path is ~69% of micro-step time.
   - `can_fuse=False` for all m5 flags, so m5 never uses the fused memory path. Even on the reference path, `_read_raw` is called **twice per chunk per layer** (`models/eigrn.py:392-393`).
   - `_FusedScanFunction.backward` (`ops/fused_scan.py:238-272`) falls back to pure-PyTorch `parallel_scan` + `_hillis_steele_scan`, producing a large fraction of launches (`_FusedScanFunctionBackward` CPU total ~71 ms, 16% of CPU in profile).

3. **Aux losses are computed and attached to autograd but have zero weight** in the benchmark harness and in `train.py` default (`aux_weight=0.0`). This gives no regularization benefit while still paying graph/`cat`/statistics overhead.

4. **Baseline comparison/reporting has several fairness issues**: actual token count (131M not 327M), m2 table row is at 33k steps not 2k, train-log val bpb and benchmark val ppl use different windows/block sizes, decode tok/s includes prefill time for m5 while m0 has no KV cache, and `stage9/train.py` does not wire the m5 config at all.

### Highest-leverage recommendations (details in §3–§5)

1. **Fix the wires before tuning**: tie/learn `W_k`, train or remove `W_beta` under coactivate, make decay/time token-invariant, recalibrate confidence/surprise and read threshold (or enforce `top_r=4`), and make memory fallback zero-read rather than uniform.
2. **Do fast attribution ablations**: `use_memory=False`, each m5 flag toggled individually from m2, `aux_weight=0` fast path, dense gates, and longer schedule/learning-rate checks. Do not assume memory is helping until its gate is measurably active.
3. **Fuse/shorten the memory path and fix scan backward**: adapt Triton fusion to m5 flags, remove duplicate read, vectorize top-k writes, implement a fused reverse scan, skip aux/stat construction when unused/eval/decode, and tune update stride/chunk size and micro-batch. Measured upper bounds are 2–3× training throughput; target >40k tok/s at B=8, approaching m0's ~51k.

---

## 1. Verified baseline facts and measurement caveats

### 1.1 Actual m5 configuration

`stage9/src/stage9/config.py:24-47` builds `EIGRNConfig(vocab_size=16384, d_model=768, n_layers=16, g_blocks=64, d_k=64, n_slots=128, top_r=4, use_memory=True, temporal_memory=True, read_threshold=0.5, write_topk=3, write_threshold=0.3, coactivate=True)`.

`EIGRN_HUMAN_CFG` and `EIGRN_HUMAN_FLAGS` **do not set `chunk_size`**, so `EIGRNConfig.chunk_size` defaults to **256** (`models/eigrn.py:108`). The baseline checkpoint and benchmark were built through `eigrn/benchmarks/run_all_evals.py` with the same default, so the baseline m5 is a **C=256** model regardless of README/docstring claims of C=64. Total parameters: **147,877,392** (135.29M non-embedding).

`stage9/train.py` constructs `EIGRNConfig(**cfg_kwargs)` from a JSON `--model` file only; it does **not** import `eigrn_human_config` or select m5 by default. Running `python -m stage9.train` with defaults trains the 300M default config, not m5. This is a reproducibility blocker for Stage 9 experiments.

### 1.2 Token accounting and baseline numbers

Logged metrics (`eigrn/results/m5_eigrn_human_metrics.jsonl`, `m0_transformer_metrics.jsonl`):

- 2,000 steps × (micro-batch × block × grad-accum) = 2,000 × 65,536 = **131,072,000 tokens** for both m0 and m5.
- m0 at 2k: train loss 3.837–3.901, train-log val bpb 1.269–1.313; benchmark val ppl **44.34**, bpb **1.2449**; train throughput ~50–51k tok/s in the 1024-context run (`run_m0_2k.log` ~51.3k; archive 8k-context run ~38.9k).
- m5 at 2k: train loss 4.123, train-log val bpb 1.348; benchmark val ppl **55.62**, bpb **1.3192**; train throughput **~22.4k tok/s** (`run_m5_probe.log`, B=8, T=1024).
- m2 table row is **33,000 steps (~2.2B tokens)**, not 2k; it is not a same-budget comparison. No m2 checkpoint at 2k is present in `eigrn/results/`, so m2 at matched tokens must be produced by a control run if needed.
- The `~327M tokens` wording in `README.md`, `config.py` docstring, and `DIAGNOSTIC_REPORT.md` does not match the logged 131M-token metrics.

### 1.3 Evaluation-protocol mismatch

- Training logs call `evaluate(..., block_size=1024, max_windows=32)` (`stage9/train.py:143-173`), while benchmark `run_lm_quality` calls block=512, n_windows=16 (`eigrn/benchmarks/bench_tasks.py` `run_lm_quality`). This explains m5 train-log val bpb 1.348 vs benchmark 1.319, and m0 1.269 vs 1.245. Comparisons must use one fixed evaluator and seed/window list.
- `bpb` uses tokenizer byte lengths in both, but validate identical reduction/token sets and report token-level loss alongside bpb.
- Old `run_m5_probe.log` shows near-chance MQAR (3.9–7.0%) while `m5_eval_v2` shows 33–35%; probe used the older benchmark before the multi-query curriculum fix. Use only the latest protocol and report fine-tune steps/chance baseline.
- Decode tok/s includes prefill time: at 8k, m5 prefill is ~0.93s of the 1.79s total for 32 generated tokens (`context_scaling_results.json`); m0 has no KV cache and re-forwards context per step (`models_transformer.py`). Decode comparison is therefore implementation-dependent; report prefill and per-token decode separately with matched KV cache/state handling.

---

## 2. Source/checkpoint/runtime evidence

### 2.1 Dead or missing gradients

Tiny CPU m5-config gradient check (`stage9/ideas/profile_m5.py`, B=2, T=24, C=8, 2 layers, CE + 0.0×aux as in harness):

```
L0 W_q    grad=1.611e-02
L0 W_k    grad=None
L0 W_c    grad=3.834e-01
L0 W_beta grad=0.000e+00
L0 W_u    grad=2.094e+00
L0 W_a    grad=5.812e-01
...
aux_weight=0.01:
L0 W_k    grad=None
L0 W_beta grad=5.618e-06   # from sparse loss only; still no CE gradient
```

Real m5 checkpoint (`eigrn/results/archive/m5_eigrn_human_2k_final.pt`) confirms training left the dead parameters at init:

| parameter (L0/L7/L15) | checkpoint std | note |
|---|---|---|
| `W_q.weight` | 0.02235 / 0.02219 / 0.02201 | trained (init Linear std ≈ 0.0208) |
| `W_k.weight` | 0.02076 / 0.02086 / 0.02088 | init-like / no gradient |
| `W_c.weight` | 0.02466 / 0.02164 / 0.01998; bias moved | trained |
| `W_beta.weight` | 0.01989 / 0.01998 / 0.01991 | init-like; `bias=3.0000`, `bias_std=0.0000` |

Sources:
- `MemoryState.detach()` at `layers/episodic_memory.py:83-94`; `mem = mem.detach()` after `update_chunk` at `models/eigrn.py:505-506`; `LayerState` detached at `models/eigrn.py:618-619`.
- `K_in` (`models/eigrn.py:335`) is only consumed by `update_chunk`/`fused_read_update`, whose new state is detached. Read keys come from the previous detached state (`keys_read = mem.keys`, `models/eigrn.py:395`). Therefore `W_k` has no path to CE loss.
- Coactivate branch (`models/eigrn.py:422-436`) computes `U_tilde` from `m_tok_exp`, `m_mem_exp`, and `conf`; `beta`/`W_beta` is unused. `P_s` uses `beta` only for the `sparse` aux term (`models/eigrn.py:409, 622-624`), which has zero weight in the harness/train default.
- `phi` temporal parameters do receive gradients (they affect read logits through `Q`-dependent branch), but their input time scale is wrong (below).

**Consequence:** memory keys are effectively a random fixed projection, and stored masks are detached snapshots from `P_tok`; the bank cannot learn what to store or how to encode keys. This is a first-order quality bottleneck for episodic recall and likely for LM ppl.

### 2.2 Memory decay and time-scale mismatch

In `episodic_memory.py:374-378`:
```python
gC = self.gamma ** C
M_dec = gC * M
```
With actual `C = 256`, `gamma = 0.95`: `gC = 0.95**256 = 1.98e-06`. Stored mask values are multiplied by ~2e-6 every chunk. Even at intended C=64, `gC = 0.0375`; half-life at per-token gamma is only **13.5 tokens** at any C (since per-token effective decay is 0.95/token). For 8k-context recall, long-term masks cannot survive unless rewritten/reinforced.

Temporal memory (`episodic_memory.py:248-260, 439, 496-497`):
- `step_counter` increments once per **chunk** and is a non-persistent module buffer that is never reset per forward/sequence.
- `t_now` is chunk index; written timestamp is `step_counter + 1`; `dt = step_counter - ts` is in **chunks**.
- During training/prefill with C=256, `dt` advances once per 256 tokens; during `step()` with C=1, `dt` advances once per token. `phi(log1p(dt))` learned on chunk-scale is applied at 256× faster token-scale during decode.
- Across forwards the counter accumulates (e.g., 16 layers × 4 chunks per forward), but states are freshly initialized each batch; absolute offset cancels for within-forward timestamps, while empty-slot timestamps `-1e6` clamp to 1e6. The main bug is units and no reset/relative token time, not the global offset itself.

Also `read_threshold` is applied once per chunk (256 tokens) during training/prefill but per token during decode; `write_topk=3` is 3 events per 256 tokens in train vs 1 event per token in `step()` (`update_chunk` `kk=min(3, C)` when C=1). Thus **training and decoding optimize different memory processes**; this also means MQAR/val metrics measured with `forward_train` do not measure what `step()` does.

### 2.3 Memory read/write/gate collapse (real m5 checkpoint, B=1, T=1024 val window)

Instrumented via `stage9/ideas/profile_m5.py` (method wrappers, no source edits):

| statistic | mean | interpretation |
|---|---:|---|
| `read_kept_all_slots` (logits >= 0.5) | **54.96 / 128** | threshold keeps ~43% of slots, not sparse |
| `read_kept_frac` | **0.429** | threshold is far too low for logit std ~1.05, max ~4.6 |
| `W_max` | **0.152** | read attention is diffuse |
| `W_entropy` | **3.169 nats** | ~24 effective slots (`exp(3.17)`) |
| `maxprob_conf = 1-surprise` | **0.0697** | confidence is always tiny |
| `surprise` | **0.930** | `write_threshold=0.3` always passes |
| `written_frac` (surprise > 0.3) | **1.000** | write_threshold never filters |
| `P_mem_mean` | **0.072** | below controller threshold 0.5 |
| `ctrl_Ptok_active` (P_tok > 0.5) | **0.488** | token path opens ~49% of blocks |
| `ctrl_Ps_active` (blended P_s > 0.5) | **0.430** | logged “sparsity” is this proxy, not actual coactivate gates |
| `ctrl_Pmem_active` | **0.00073 (0.07%)** | memory gate is essentially never active |
| `logit_max` mean/max | **4.58 / 8.74** | some sharp matches exist, but full softmax over 128 dilutes max prob |
| `post_masks_active_slots` | **19.8 / 128** | masks exist in many slots, but mean mask value 0.032 |
| final L0/L7/L15 active slots (>0.05) | **6 / 35 / 7** | after decay most slots are dead |

Why this happens:
- `top_r_weights` with `read_threshold` (`episodic_memory.py:277-293`) thresholds raw logits against 0.5 and softmaxes **all** surviving slots. With dot/RMS-normalized keys, logits are cosine-like with std ~1; threshold 0.5 is roughly half a standard deviation, hence ~55 survivors. If no slot passes, the code returns **uniform softmax over all 128 slots**, not "no read": this gives `w_slot = C/N = 2.0` (C=256; 0.5 at C=64) > `eps_hit=1e-3`, so **every slot is marked hit, all ages reset to 0 (LRU collapse), and all slots receive uniform reinforcement** (verified in `stage9/ideas/math_simplification.md` §4.2 and runtime stats; `any_above_threshold_frac` mean 0.996, min 0.894 in the profiled window). At a higher threshold fallback becomes much more frequent and would inject a uniform average of every mask. `top_r=4` is bypassed entirely.
- `surprise` (`episodic_memory.py:326-337`) uses full softmax over all 128 slots. Even with 55 slots >0.5, max probability is ~0.07, so `conf = 1 - surprise` is ~0.07. This small conf is used as both `reinforce` in the write update (`line 391`) and co-activate `gain` (`len 432`), suppressing memory learning/contribution by ~14×.
- Coactivate computes `m_mem_exp = controller(P_mem_s)` with `P_mem_s` averaged over ~24 slots; masks mean ~0.03-0.08, so `P_mem_s` rarely exceeds `tau=0.5`. The memory path contributes on <0.1% of gate blocks, while still burning all update/read compute.
- `P_s` sparsity logging (`models/eigrn.py:622-630`) measures `beta*Pt + (1-beta)Pmem`, not the actual coactivate gates `m_tok_exp`/`m_mem_exp`. With `aux_weight=0`, it is just a logging proxy.
- Ties in top-r retention (`logits >= kth value`) can keep >`top_r` slots if we switch back to top-r; use explicit top-r gather or document tie behavior (`math_simplification.md` §4.2).

### 2.4 Auxiliary losses and graph overhead

- `EIGRNConfig.lambda_sparse=0.1`, `lambda_aux=0.05`, `rho_target=0.25` (`models/eigrn.py:130-132`); `_core_forward` returns `sparse` and `key_align` already multiplied by these lambdas (`642-644`).
- Harness `train_model` hardcodes `aux_weight=0.0` (`eigrn/benchmarks/harness_core.py`) while adding `ce + args.aux_weight * extra`; `stage9/train.py:207-208` defaults `--aux-weight 0.0`. Therefore **neither sparse nor key-align is trained in the m5 baseline**.
- Yet every forward still allocates/concatenates per-layer `p_soft`, `m_eff`, `cos`, `conf` (`models/eigrn.py:357-361, 508-520`) and computes sparse/key-align graph ops. `loss = ce + 0.0 * extra` still builds MulBackward and traverses aux graph in backward (zero gradients), plus `cat` is #? in profile: **2,192 `aten::cat` calls** in one micro-step. This is pure overhead at `aux_weight=0`.
- If aux is enabled, `beta` wakes up only via sparse (`5.6e-6` grad norm at 0.01) and `W_k` still has `None` gradient. `rho_target=0.25` is also disconnected from actual coactivate active fraction (~0.49 token / >0.5 union).

### 2.5 Throughput profiling (locked GPU, B=2, T=1024, bf16 autocast)

Measured with `stage9/ideas/profile_m5.py` (3 reps, GPU lock acquired; full=includes clip+AdamW every micro-batch; fwd+bwd is the relevant grad-accum micro-step):

| variant | fwd no_grad | fwd+loss | bwd (approx) | fwd+bwd | tok/s (fwd+bwd) | peak MB |
|---|---:|---:|---:|---:|---:|---:|
| **m5 baseline C=256** | 137.7 ms | 168.0 ms | 112.7 ms | **280.8 ms** | **7,294** | 7,808 |
| m5 C=64 | 510.4 ms | 598.4 ms | 411.4 ms | 1009.9 ms | 2,028 | 7,864 |
| m5 C=512 | 75.7 ms | 89.4 ms | 67.3 ms | 156.7 ms | 13,067 | 7,810 |
| m5 C=1024 | 44.3 ms | 55.3 ms | 40.0 ms | 95.4 ms | 21,471 | 7,729 |
| m5 no coactivate | 132.9 ms | 159.7 ms | 104.9 ms | 264.6 ms | 7,740 | 7,439 |
| m5 no temporal | 116.1 ms | 138.2 ms | 99.0 ms | 237.3 ms | 8,632 | 7,803 |
| m2-like fused (no human flags) | 86.3 ms | 106.0 ms | 92.8 ms | 198.8 ms | 10,303 | 7,437 |
| m2-like fused C=64 | 301.0 ms | 350.5 ms | 298.4 ms | 648.8 ms | 3,156 | 7,482 |
| m5 no memory | 25.9 ms | 34.8 ms | 53.0 ms | 87.8 ms | 23,337 | 7,187 |

Note: B=2 understates baseline harness throughput because CPU/launch overhead amortizes at B=8 (~22.4k tok/s in baseline log). The relative ratios show the bottleneck clearly: removing Python memory processing gives **3.2×** at B=2, and C=1024 gives **2.94×**; m2's fused path gives **1.41×** over m5. Per-token baseline is 2.3× slower than m0 (~51k tok/s at B=1/m0 config with SDPA); m0 gets away with smaller batch because it launches few large matmuls.

Profiler (`B=2,T=1024`, one fwd+bwd):
- **32,176 kernel launches**; self CPU 436 ms vs self CUDA 107 ms (profiler overhead inflates both, but ratio/locations are clear).
- `cudaLaunchKernel`: 83.4 ms self CPU (19.1%).
- `_FusedScanFunctionBackward`: 23.8 ms self CPU / 71.4 ms CPU total (16.4%), includes pure-PyTorch scan fallback.
- `aten::mul` 5,293 calls; `aten::cat` 2,192 calls (CUDA cat ~9.2 ms); `aten::copy_` 7,783 calls; `aten::bmm` 640 calls; `aten::index` 1,344 calls.
- `aten::mm` CUDA 22 ms (20.6% GPU); optimizer.step ~16 ms in profiled step (only once per optimizer step, amortized over 8 accum micro-batches in harness).

Root causes in source:
1. `can_fuse` (`models/eigrn.py:347-355`) is false whenever any of temporal / read_threshold / write_topk>1 / write_threshold>0 / coactivate is set. m5 sets all five, so it always uses the Python reference path with a per-chunk loop (`for s in range(S)`, up to 16 iterations at C=64) and per-chunk `read_chunk`, `_read_raw` **twice** (`392-393`), `update_chunk` with Python `for j in range(n_cand)` loop and `.clone()`/`index_put` per candidate (`episodic_memory.py:416-495`).
2. `fused_scan` forward is Triton, but its backward (`ops/fused_scan.py:238-272`) calls `parallel_scan` (reverse suffix) plus `_hillis_steele_scan` (recompute h_prev), each O(log T) Python-level `torch.cat`/elementwise ops and upcasts; for T=1024 this is ~20 tensor passes per layer ×16 layers; `save_for_backward(a,b,h0)` stores full (B,T,D) activations for all layers.
3. Export/expand gates: `torch.repeat_interleave(m_eff, block_size, dim=-1)` materializes (B,C,D) copies multiple times (`episodic_memory.py:585-586`, called up to 3× per chunk in coactivate via `controller(P_s)`, `controller(Pt_s)`, `controller(P_mem_s)`); can use grouped reshape/broadcast instead.
4. Aux/stat collection and `prefill/step` stats are always built; decode/eval never need them.
5. Decode `step()` still runs Python/chunk/update/controller/aux ops for 16 layers, ~27 ms/token steady state; prefill itself is 0.93s @8k (8.8k tok/s) and dominates the reported “decode” tok/s at long context.

### 2.6 Training-dynamics curve at 2k steps

From `eigrn/results/run_m5_probe.log`, `run_m0_2k.log`, and metrics:
- Step 250: m5 loss 6.264 vs m0 6.455 (m5 better early).
- Step 500: m5 5.004 vs m0 5.076 (roughly tied).
- Step 750: m5 4.629 vs m0 4.565 (m0 overtakes).
- Step 1000: m5 4.434 vs m0 4.254.
- Step 2000: m5 4.123 vs m0 3.837; val bpb (same train-eval) m5 1.348 vs m0 1.269; benchmark eval ppl 55.6 vs 44.3.

Both models still improve strongly at step 2000 (m5 train loss drops 0.31 from 1k to 2k; cosine LR has decayed to ~3e-5 by step 2k because schedule length=2k). m5 crosses over from equal/better to worse after ~500 steps—consistent with a mechanism that activates as training proceeds (memory bank fills/updates, gate distributions shift) or with architecture/inductive bias and capacity showing up after initial unigram/FFN learning. It is **not** evidence that m5 saw fewer tokens/step.

---

## 3. Likely reasons for the val-ppl gap (ranked hypotheses with discriminating tests)

### H1 — Broken/disabled memory mechanism adds cost and noise but little useful signal (high confidence for “memory is not working”; medium confidence for “causes the gap”)
Evidence: `W_k.grad=None`, `W_beta` dead, `gamma**C≈2e-6`, `conf≈0.07`, memory gate active 0.07%, diffuse read. Memory writes/reads produce small but nonzero perturbations to `P_tok`/mask diagnostics and gradients (via `W_s`/`P_mem` and key_align/Q), while bank benefits are near zero. Could add optimization noise after step 500 without providing transformer-like local/recall benefit.
Test: m5 baseline vs m5 `use_memory=False` vs m5 with each human flag off (starting from m2 config + one flag at a time), all at matched 2k steps. Also compare `aux_weight=0` vs skip-aux fast path to confirm no quality change. Decision metric: val loss/bpb and train-loss curve after 500/1000/2000; if no-memory or m2-like is substantially better, memory path is harmful; then rebuild it.

### H2 — Base recurrent architecture/inductive bias is undertrained relative to attention at 131M tokens (high confidence contributor)
- No causal local attention/convolution/positional mechanism: only diagonal gated linear recurrence + token-wise SwiGLU FFN + chunk-level mask memory.
- Forget gate `A=sigmoid(W_a z)` has no bias; measured checkpoint `A` mean **0.642**, q10 **0.363**, q90 **0.878** per layer. Many channels have short memory horizon (~1/(1-A) tokens); only a subset carries long context. Transformer has exact content-based attention/RoPE over the full 1024 context from step 0.
- Sparse STE routing masks zero ~50–60% of recurrence update channels (`P_tok` active ~0.49; actual union coactivate gate maybe ≥0.5); combined with diagonal recurrence, effective state capacity per step is reduced; sparsity gives no GPU speedup (dense matmuls still computed) unless masked activations are fused.
- Longer training is required to see whether it is capacity or optimization speed: at 2k both still dropping strongly; m2 needed 33k to reach 24.3 ppl (though different schedule).
Test: (a) m5 `use_memory=False` isolates recurrence core; (b) `dense=True` (forced all-ones gates, memory off, parameter-matched M4) quantifies gate cost; (c) add a small causal depthwise conv or local window before/after recurrence, or initialize `W_a` bias positive (A≈0.85–0.95); (d) continue training beyond 2k with matched LR schedule (e.g., 8k/16k tokens) to compare loss slope. Metrics: val bpb at matched tokens and wall-clock, A histogram, gradient norms, GPU utilization.

### H3 — Coactivate / routing gate distribution hurts optimization (medium-high)
- Coactivate forward differs from m2: `U_tilde = U_s*m_tok + gain*(U_s*m_mem)`; uses `controller(Pt)` hard mask (active 48.8%) instead of blended `P_s` (active 43%); overlap means effective amplitude `1+gain` on shared channels, and `m_mem` is nearly always closed. `W_beta` unused; `P_s` still computed and logged.
- STE hard mask with `p_s` detached copy has high gradient variance; gate parameters `W_c` adapt slowly; measured `P_tok` stays near 0.5 mean with std 0.17 (bias ±0.08–0.2 per layer), not strongly token-selective.
- Sparse aux target `rho=0.25` is never applied (`aux_weight=0`); if turned on naively it would push `P_s` mean 0.25 while actual `Pt` active is 0.49, fighting the branch.
Test: m2-like (no coactivate) vs coactivate; coactivate with `beta`/learned low-init memory gain; dense baseline; aux on with correct gate target/weights; log actual active fraction and token selectivity (std/entropy across tokens) of gates.

### H4 — Optimization schedule / undertraining at 2k (medium)
- Both use `lr=3e-4, betas(0.9,0.95), wd=0.01`, warmup fixed ~30 steps (2M tokens / 65,536), cosine to 10% over 2k steps. This is a very short run for a recurrence+memory model; m5 still improving linearly-ish at 2k. m0 may learn local n-gram/attention patterns faster. `wd=0.01` vs stage6 transformer’s `0.1` noted in DIAGNOSTIC_REPORT; gate/controller parameters share optimizer/lr with all weights.
- Harness aux_weight=0 means sparse gate target never enforced; stage9 default same.
Test: at equal tokens, compare longer schedules/horizons (e.g., 5k/10k steps with same cosine fraction), warmup 100–500 vs 30, lr sweep 1e-4/3e-4/6e-4, wd 0.01/0.1; separately try param groups for gate/controller/transitions. Report loss-vs-tokens (not just step) and wall-clock.

### H5 — Evaluation/data artifacts (low for the core gap, but must fix reporting)
- The m0-vs-m5 gap exists in both train-log eval (~1.269 vs ~1.348 bpb) and benchmark eval (~1.245 vs ~1.319) so it is real, not solely eval-window mismatch.
- Both use random windows from same FineWeb stream and BOS-oblivious sampling; tokenizer same; document boundary handling same for both. However benchmark val windows are easier than train-log windows; report one canonical evaluator.
- Older m5 probe MQAR (3.9%) vs current eval_v2 (35%) indicates benchmark revisions matter; keep protocol versioned.

### H6 — Memory lacks a value/content path (architectural; medium-long term)
Memory currently stores only 64-dim gate masks and reads them to gate current `U_s`; keys (64-dim) only select masks. There is no stored hidden/value vector. Even a perfectly trained mask store cannot directly copy a past value token's representation; it can only bias which current-token candidate subspaces are active. This may cap LM/recall and explain why MQAR plateaus ~35–40% across EIGRN variants. Test after fixing wires: add a small value slot bank `V_slot (B,N,D)` written alongside masks and read `W @ V` added via a learned per-block gate/scale to residual/recurrence input; parameter count unchanged in existing weights if V is state (no params), only extra projections/gates; report param-matched controls.

---

## 4. Prioritized proposals

### P0 — Correctness, reproducibility, and instrumentation (do first; low risk, no GPU training needed)

1. **Pin canonical config explicitly and wire train.py to m5.**
   - Add `chunk_size=256` explicitly to `EIGRN_HUMAN_CFG` (or a new `EIGRN_HUMAN_CFG_V2` with intended semantics) and update README to stop claiming C=64 vs actual. Add `make_eigrn_human` path in `stage9/train.py` (e.g., `--preset m5` or load config YAML) so Stage 9 training actually runs m5, not default 300M.
   - Update README/config docstrings: actual tokens 131M at 2k steps; m2 row is 33k; baseline is C=256.
2. **Create one canonical evaluator.**
   - Fixed token windows/seed (e.g., 32 non-overlapping or linspace windows at block 1024), report `val_loss`, ppl, bpb, and optionally block512 separately; use same evaluator in training logs and comparison report. Fix correctness of BOS/document boundary if desired (same for all models).
   - Report decode as prefill tok/s and decode-step tok/s/ms separately; add KV-cache baseline for transformer or label the current transformer number as no-KV-cache naive decode.
3. **Add memory/gradient instrumentation to logs** (only in experiments/ideas or profiling script):
   - grad norms `W_k`, `W_beta`, `phi`, `W_q`, `W_c`; `A` mean/q10/q90; read `kept_slots`, `W_entropy`, `W_max`, `conf`, `P_mem` mean/active, `m_tok`/`m_mem` active fractions, mask mean and active slots, decay `gamma**C`, timestamp units, duplicate-read count; aux term values and effective weights.
   - Log tokens/sec separately for fwd-only/bwd/opt and CPU vs CUDA time (torch profiler summary) to catch CPU launch bottlenecks.
4. **Make `aux_weight=0` actually free**: add a model call path (`need_aux=False` / `compute_aux` config flag) so `forward_train` skips building/concatenating `p_soft`/`m_eff`/`cos`/`conf` and returns empty/zero scalars; use `need_aux=False` in `prefill`, `step`, eval, and whenever training `aux_weight==0`. Keep a stats-only no-grad path for logging if needed.

### P1 — Human-memory / gradient / dynamics fixes (quality; implement and ablate one at a time)

1. **Give memory writes a learning path (highest architectural priority).**
   - Baseline reproduction: keep detach if needed, but change `W_k` to a learned/tied projection:
     - Option A (cheap): tie `K_in = _rms_norm(W_q(z))` (or share `W_q`/`W_k` via same parameter) so the query projection that gets CE gradients also encodes keys; every layer's keys are learned representations of tokens, not frozen random features.
     - Option B (correct end-to-end): during training, carry keys/masks with autograd across chunks **within a sequence** (remove `mem = mem.detach()` in `forward_train` path, or detach only every K chunks / at sequence boundary); `index_put`/`gather` are differentiable for fixed indices, and S=4 at C=256. Keep `LayerState` snapshot detached for O(1) decode. Measure VRAM/grad time; if too heavy, detach after 1–2 chunks or use a truncated-window write loss.
     - Option C: if write path remains detached, add an auxiliary self-supervised objective on written keys/masks (e.g., predict next-chunk `Q`/`K` or reconstruct stored value from `K_in`/`P_tok`), and log whether `W_k` gets nonzero grad.
   - Expected: nonzero `W_k` grad, improved key-query alignment (key_align) and recall; check memory read uses learned keys; verify no memory blowup.
2. **Make co-activate use a live learned gate and remove dead parameters.**
   - Replace `gain = (1-surprise)` with a calibrated confidence × learned per-block gate, e.g. `gain = w_gate * beta * conf` or `gain = sigmoid(W_g z + b_g) * conf`, initialized low (e.g., bias −2 so memory starts nearly off) and learned from CE; ensure `W_beta` or new gate gets CE gradient. Or for a quick control, revert to m2 `P_s = beta*Pt + (1-beta)*P_mem` blend for ablation.
   - Remove/don't allocate unused `W_beta` if not used, or log its grad == 0 as assertion in tests. Fix sparse aux to regularize actual gates (`m_tok`, `m_mem`, or union) not `P_s` proxy.
   - Expected: memory only opens when useful; no early noise/scale doubling; `m_mem` active fraction becomes measurable (target 5–25%, not 0.07% or 100%).
3. **Fix read confidence and sparse retrieval semantics.**
   - `read_threshold=0.5` is not calibrated to logits std≈1; either revert to fixed `top_r=4` (m2 behavior) or enforce a cap + calibrated threshold. Suggested options to ablate:
     - top_r=4 softmax (baseline m2).
     - top_r=4 plus minimum threshold (e.g., max logit margin) / top-p (nucleus) cap 4–16.
     - threshold on softmax probability relative to top-r, or adaptive z-score `(logit - mean)/std > k`, with hard cap 8–16; never keep ~55 slots.
   - Change no-survivor fallback from uniform-over-all-slots to **zero read weights / zero `P_mem`** (and `surprise=1`, `conf=0`), optionally a learned "no match" gate. Uniform fallback injects gray average masks, destroys LRU ordering (`w_slot=C/N>eps_hit` resets all ages), and reinforces all slots on a no-match query (`math_simplification.md` §4.2); it is semantically wrong.
   - Calibrate confidence/surprise: define confidence from the *actual active retrieval set* (e.g., max weight after top-r/threshold softmax, or `1 - entropy/log(K_eff)`, or margin `top1 - top2`), not max over full 128-slot softmax. Measure `conf` distribution and use it consistently for `reinforce`, `gain`, and write threshold. This will raise confidence for genuinely sharp top-4 matches while keeping low for diffuse matches; retune `write_threshold` accordingly (or use relative surprise/entropy). Note current `surprise`/`conf` has dense gradients through all N logits via the softmax denominator (`math_simplification.md` §4.3); changing it changes `Q`/`phi` gradients as well as gating.
   - Expected: `W_entropy` drops from ~3.17 nats to <1.5, `W_max` rises >0.5, active read slots ~4–8, `P_mem` aligns with stored masks and `m_mem` can open. Validate on MQAR/gap-retention and val ppl.
4. **Make decay and temporal time token-based and chunk-invariant.**
   - Define `decay_per_token` (e.g., `gamma` closer to 1; target half-life ~500–2000 tokens for long-context experiments, or learn per-block decay `exp(-softplus(a))` in token units). Apply `gamma_token ** elapsed_tokens` / timestamp-based decay; for chunk C multiply exponent by C only relative to token time. Do **not** let C=256 turn decay into 2e-6 unless intended (ablate gamma).
   - Store timestamps and `step_counter` in **token positions** (increment by `C` in chunked forward, by `1` in step; reset/local per forward/sequence; use relative `dt = t_now - ts` in tokens); feed consistent scale to `phi` (e.g., log1p(dt/token_scale)). Also separate update cadence from recurrence scan if C large.
   - Add a unit test asserting logits/memory behavior for train C=64 vs decode C=1 are consistent where semantics should match (or explicitly document/quantify divergence); current `test_equivalence.py` only tests C=1 prefill vs C=1 step, not C>1 train vs C=1 decode.
   - Expected: stored masks survive multiple chunks; old facts can be retrieved at 8k; trace/recall stops degrading with chunk size; training matches decode memory statistics.
5. **Initialize recurrence gates for longer memory horizon / add local mixing.**
   - Add additive bias to `W_a` (e.g., initialize forget logit bias +1 to +2 so A≈0.73–0.88; tune; or Mamba-style per-channel `A_log` init) and inspect A distribution; measure short vs long copy/recall.
   - Consider a small depthwise causal conv (kernel 4) or local window attention/residual before recurrence input or after embedding to provide local positional mixing; tiny parameter cost (~D*k per layer) and can dramatically help LM ppl at low context. Report parameter/FLOP accounting vs m0; use as controlled EIGRN improvement not silent baseline change.
   - Test dense vs sparse gates (M4) in parallel; if dense matches/better quality at similar FLOPs, investigate replacing hard STE with soft/straight-through temperature schedule or load-balanced sparse gates; note sparse masks currently do not accelerate dense GPU matmuls.
6. **Aux losses policy.**
   - Do not silently run at zero weight. Either (a) intentionally train without aux and skip all aux cost (`need_aux=False`), or (b) set a small explicit `aux_weight` (sweep e.g., 0.001/0.01/0.05; remember model already multiplies by lambda_sparse=0.1, lambda_aux=0.05, and sparse is sum over 16 layers of squared error, so effective CE contribution can be nontrivial) with warmup and separate logging of each aux term. Re-target sparse rho to actual active fraction / desired sparsity (0.25 target currently conflicts with measured ~0.49 token gates) and fix key_align target/scale after confidence recalibration. Expected: controlled sparsity and possible recall gradient, no aux-graph overhead when off.
7. **Consider value/content slots after P1 baseline fixes.**
   - Store a normalized value/state vector alongside masks; read `V_read = W @ V_slots` and add `gate * V_read` (or use it to form `U_memory`) with learned output projection/norm. No extra parameters needed for storage itself; small gate params. This changes memory from gate-mask-only to true key→value associative recall and is the most direct route to transformer-level recall/LM if the recurrence core alone cannot close the gap. Ablate parameter-matched and report state/VRAM/time cost.

### P2 — Throughput / GPU utilization (quality-neutral; implement with tests)

Measured target evidence: memory processing is ~69% of B=2 micro-step; fused-like path 1.4× faster; no-memory 3.2× faster; C=1024 2.9× faster. The following combined plan should approach the m0 ~51k tok/s regime.

1. **Extend Triton fusion to m5 flags, or at least factor the reference path — see exact verified simplifications in `stage9/ideas/math_simplification.md`.**
   - Add a fused read kernel for temporal + threshold:
     - Compute `logits = Q@K^T/sqrt(d_k) - lambda_age*ages + phi(log1p(dt))` in one kernel or fuse temporal term as a precomputed `(B,1,N)` `time_score` broadcast (phi MLP is tiny; compute once per chunk/state, not per token? currently `phi` on `(B,1,N,1)` then broadcast, cheap but kernel launches); fuse threshold mask/softmax/P_mem/surprise/entropy reductions where possible. Exact rewrite: combine age penalty and temporal score into one `(B,N)` slot bias; compute `conf = exp(m-lse)` / stable `S_other/(1+S_other)` instead of full softmax.
     - Remove duplicate `_read_raw`: compute logits once per chunk; derive `W`, `P_mem`, `surprise` from the same tensor (currently `models/eigrn.py:392-394` calls twice; also `top_r_weights` and surprise each recompute reductions). This is exact (`math_simplification.md` §0.1, verified 50 CPU checks).
   - Apply the other exact reductions verified in `math_simplification.md`: wrap `update_chunk` in `torch.no_grad()` when the detach policy is retained (its graph is dead, §5.3); vectorize multi-slot write into one masked scatter instead of 3-iteration loop + 4 copies (§5.2d); merge `dM` and `dK` into one `bmm` `Wr^T @ [m_write | k_in]` (§5.2a); fuse controller calls/expansions into one grouped broadcast `U.view(...,G,bs)*(m_tok+gain*m_mem)[...,None]` (§3.2) and use detached `(P_s>tau)` for sparsity stats (§3.3); fuse the six projections sharing `z` into one wide GEMM (§1.1); precompute `V=sigmoid(-a)*U` globally (§1.2). Do **not** use `no_grad` update if P1 Option B removes the detach to train keys.
   - Consider adapting `fused_read_update` to support temporal/threshold/top-k/coactivate directly and bypass reference path; keep exact-equivalence tests against reference for each flag.
2. **Hoist/scan fusion and fix scan backward.**
   - **Exact hoist:** memory read/write/routing/gates depend on `Q,K,P_tok,beta,P_mem`, never on `h` or `H_s` (`math_simplification.md` §2.4). Compute the chunk memory trajectory and all `A_t, b_t` first, then run **one global scan per layer over all T** instead of S per-chunk scans (reduces `S=128` launches/layer at T=8192,C=64 to 1; exact by associativity). Concatenate `b` to `(B,T,D)` and call `fused_scan(A,b,h0)` once; `h_last=H[:,-1]`.
   - Implement reverse suffix scan + exclusive prefix recomputation as a fused Triton kernel (or reuse forward kernel with flipped/reversed tensors in a single Triton launch), instead of Python `parallel_scan` + `_hillis_steele_scan` with `torch.cat` per doubling (lines 250-271). This removes large CPU/launch overhead and avoids materializing ~20 full intermediate tensors per layer; note full-T pure-PyTorch backward is `O(T log T)` so pair global forward with fused Triton backward (or keep chunked backward until fused).
   - Alternatively use a chunked matmul-heavy recurrence (chunked linear-attention/Mamba-style scan) or `torch.compile` the scan operations; profile fwd vs bwd separately after fusion. Save less activation / recompute `h_prev` only once. Verify exact gradients against reference test (`tests/test_scan.py`, `test_equivalence.py`) on GPU.
3. **Eliminate aux/stats overhead when unused and during eval/decode.**
   - Remove `torch.cat` of p_soft/m_eff/cos/conf when `aux_weight=0`; avoid controller call and `repeat_interleave` for `P_s` mask if only used for sparsity logging in coactivate; use grouped view/broadcast `(B,C,G,1).expand(..., block_size).reshape` to avoid materializing repeated D masks; skip `need_aux` in `prefill`/`step`; potentially skip sparsity accounting when not logging.
   - In `_core_forward`, do not create `active_sum`/`active_count` tensors or concat when not needed; only compute stats under explicit flag/no_grad for diagnostics.
4. **Tune chunk/update stride and micro-batch after fusion.**
   - Decouple memory update cadence from scan (scan is global across T and independent of chunk); evaluate `chunk_size` 64/128/256/512 quality after decay/time fixes. For throughput, larger C reduces Python/chunk ops (measured C=1024 2.9× at B=2); if quality needs finer updates, fuse/parallelize or use sliding window update (`S` chunks batched where possible).
   - Use largest micro-batch that fits VRAM under lock (auto-benchmark B=4/8/16 with grad checkpoint off/on); launch-bound m5 benefits from higher B; keep tokens/step and LR schedule consistent when comparing quality; measure GPU util via nvidia-smi/profiler.
   - Use `torch.compile` / CUDA graphs for decode `step()` (fixed shapes) and perhaps compiled block/chunk; check graph breaks and benchmark warmup separately; precompute cache-friendly linear projections; fuse tied head CE or use chunked vocab logits to reduce CE memory/bandwidth if it shows up in profile (mm 20% GPU, CE not top currently).
5. **Decode/prefill optimization.**
   - `step()` currently builds aux/stats and runs chunked memory reference with many small kernels; use `torch.inference_mode`, `need_aux=False`, specialized C=1 kernels, and CUDA graph/compile for the 16-layer per-token loop; cache weight transposes; consider batch decoding for eval. Measure prefill and steady-state step separately. Low-hanging: with memory gate mostly closed, avoid computing expensive update paths that cannot affect output? But must keep state correctness; fused kernel better.
6. **Tests/metrics to keep optimizations honest**
   - Unit equivalence vs reference for each fused flag (read threshold, temporal, topk write, coactivate) on CPU/GPU tolerances; check train C vs decode C behavior separately; verify gradients (`W_k` nonzero after fix) and no in-place/autograd issues; benchmark with warmup + fixed shapes and report CPU/CUDA time + launch counts.

---

## 5. Prioritized experiment/ablation plan

All quality experiments should use fixed tokens/steps, same data/seed/validation windows, and log the metrics in §4 P0.3. First screen at 500–1000 steps (short wall clock) with 2 seeds for noisy comparisons, then confirm top candidates at 2k (and 8k for scaling). Use YAML `stage9/ideas/ablation_configs.yaml` as starting point.

| ID | Experiment / change | Hypothesis | Key metrics | Priority / cost |
|---|---|---|---|---|
| E0 | Replay m5 baseline with explicit `chunk_size=256`, canonical evaluator, aux skip fast path on/off, fixed seed | Establish true baseline; verify docs/token accounting; aux overhead | val loss/bpb, tok/s, peak VRAM, exact match to harness eval | P0, cheap |
| E1 | `use_memory=False` (same params/retained weights), `coactivate=False`, and single-flag ablations from m2 (`temporal`, `read_threshold`, `write_topk=3`, `write_threshold=0.3`, `coactivate` each alone) | Attribute ppl gap to base recurrence vs m5 flags; determine if memory is helping/hurting at 2k | val bpb curve 500/1k/2k, train loss, MQAR@256/1k/8k, throughput | P0/P1, 6–8 short runs |
| E2 | Aux fast path vs aux_weight 0.01/0.05 with corrected sparse target on actual gates (after E3) | Verify aux was never active; find whether calibrated auxiliary regularization helps gates/recall without hurting CE | aux term values, actual active frac, val bpb, grad norms | P1, cheap |
| E3 | Read semantics: top_r=4 vs threshold 0.5/1.0/1.5/2.0 vs top-p cap; zero fallback vs uniform fallback; confidence from top-r softmax/margin; write threshold relative | Diffuse read/conf≈0.07 prevents memory from opening or reinforcing; sharpening should raise W_max/conf, make P_mem useful, improve recall | kept slots, W_entropy/max, conf/surprise, P_mem & gate active, val bpb, MQAR/gap | P1, high quality leverage |
| E4 | Token-invariant decay/time: fix timestamps to tokens/reset; sweep gamma/decay half-life (e.g., gamma=0.99/0.999/learned τ; or decay-per-256-token) and chunk_size 64/128/256/512 with fixed semantics | Current gamma**256≈2e-6 wipes memory; correct decay should preserve facts across chunks and eliminate train/decode mismatch | mask active slots/age vs chunk, recall@256..8k, train vs decode logit/memory stats, throughput | P1, high leverage |
| E5 | Key learning: tie `W_k=W_q` vs remove chunk detach/BPTT keys+masks vs baseline; optionally aux key/reconstruction loss | `W_k.grad=None` leaves random keys; learning keys should improve key_align, recall, LM | W_k grad/norm, key_align, val bpb, MQAR, VRAM/time | P1, highest architectural leverage |
| E6 | Coactivate v2: use `beta`/learned gate init low; remove dead `W_beta`; compare m2 blend vs additive coactivate; log actual gates | Coactivate currently bypasses beta and memory gate is 0.07%; learned gate should prevent noise and allow useful memory | actual `m_tok`/`m_mem` active, overlap, val bpb, recall | P1, high |
| E7 | Gate/sparsity: dense M4 vs STE sparse; soft-gate temperature/entropy load balancing; `W_a` bias/forget init; depthwise local conv | Hard sparse masks may hurt capacity/optimization; local mixing/forget horizon may close ppl gap at 2k | A distribution, active frac/token selectivity, val bpb/loss-vs-tokens, FLOPs/params | P1/P2, medium |
| E8 | Optimizer/schedule: lr {1e-4,3e-4,6e-4}, wd {0.01,0.1}, warmup {30,200,500}, longer run 5k/10k/33k tokens or steps; separate gate lr | Both undertrained at 2k; m0 may have better optimization path; determine capacity vs speed | loss/val vs tokens & wall-clock, grad norms, gnorm spikes | P1, longer |
| E9 | Value/content memory: store V slots + read `W@V` gated residual; parameter-matched control; combine with E3–E6 | Mask-only memory may cap associative recall/LM; direct value read should improve copy/MQAR/ppl | param count/FLOPs, val bpb, MQAR/gap/needle, VRAM/decode tok/s | P3, medium-high effort |
| E10 | Throughput bundle: fuse m5 read/update, dedupe read, vectorize topk, Triton scan backward, skip aux/stats, compile/CUDA graph, chunk stride/micro-batch sweep | CPU launch bound; fusion + fewer launches should cut m5 micro-step 2–3× toward m0 51k tok/s | CPU vs CUDA time, kernel launch count, tok/s@B=8, peak VRAM/GPU util; verify exactness | P2, high |
| E11 | Evaluation/decode fairness: canonical windows, KV cache for transformer, separate prefill/step timings, same MQAR fine-tune; report tokens/step/wall-clock | Reported throughput/quality comparisons currently mix protocols | re-evaluated checkpoints under fixed protocol | P0, cheap |

### Expected impact (hypothesis ranges, to be validated)
- **Throughput:** E10 fusion/backward/stats fixes alone should target **1.5–2.5×** m5 training tok/s (from ~22.4k at B=8 toward 35–50k, near m0 ~51k), based on measured B=2 ratios: fused-like 1.41×, no-memory 3.2×, C=1024 2.94×; combined fusion + chunk/update stride + micro-batch tuning is the path to close the remaining gap. Some speedups require semantic changes (C/update cadence), so make them configurable/flags and verify quality.
- **Quality at 2k:** E3–E6 directly repair broken memory signal (random keys, dead gate, decay wipe, diffuse read/conf); expected direction is measurable reduction in val bpb/ppl and improved MQAR/gap recall, but first E1 must establish how much of the current 55.6 vs 44.3 ppl gap is base recurrence vs memory noise. If E1 shows `use_memory=False` is >= m5, prioritize E7/E8 (recurrence inductive bias/local mixing/forget init/optimization) before investing in memory; if no-memory is worse, fixing memory has highest upside. E9 value memory is the fallback if masks-only memory caps recall.

---

## 6. Concrete file references for implementation

- Config/default mismatch: `stage9/src/stage9/config.py:24-47`, `stage9/src/stage9/models/eigrn.py:99-150`, `stage9/src/stage9/models/eigrn.py:326-355`.
- Duplicate read/non-fused m5 path: `stage9/src/stage9/models/eigrn.py:342-355`, `375-505`; `layers/episodic_memory.py:233-261`, `263-337`, `342-501`.
- Dead gradients/detach: `stage9/src/stage9/models/eigrn.py:495-506`, `617-619`; `layers/episodic_memory.py:83-94`.
- Coactivate/beta: `stage9/src/stage9/models/eigrn.py:408-438`, `622-644`; init `303-307`.
- Scan forward/backward: `stage9/src/stage9/ops/fused_scan.py:195-273`; PyTorch scan `ops/associative_scan.py:69-111`.
- Harness training/eval: `eigrn/benchmarks/harness_core.py` (`train_model`, `evaluate_bpb`), `eigrn/benchmarks/run_all_evals.py` (`MICRO_BATCH`, `CFGS`, `build_model`), `eigrn/benchmarks/bench_tasks.py` (`run_decode`, `run_lm_quality`, `run_recall`), `stage9/src/stage9/train.py:143-173`, `260-305`.
- Baseline artifacts: `eigrn/results/m5_eigrn_human_metrics.jsonl`, `run_m5_probe.log`, `run_m0_2k.log`, `m0_ctx1024_results.json`, `combined_m0_m5_m2.json`, `context_scaling_results.json`, `eigrn/results/archive/m5_eigrn_human_2k_final.pt`, `eigrn/DIAGNOSTIC_REPORT.md`.

---

## 7. GPU validation (locked, short, no source edits)

All GPU commands were run under the Stage 9 cooperative lock:

```bash
python3 stage9/tools/gpu_lock.py status
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 --timeout 180 --free-timeout 60 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python stage9/ideas/profile_m5.py --skip-profile
```

The script `stage9/ideas/profile_m5.py` (results saved in `stage9/ideas/profile_m5_output.txt`) ran:
1. CPU tiny m5-config gradient reachability (confirmed `W_k.grad=None`; `W_beta.grad=0.0` at aux_weight=0).
2. Real checkpoint parameter statistics (confirmed `W_beta.bias=3.0000, std=0`; `W_k` init-like).
3. Locked GPU timing of m5 and ablation configs at B=2, T=1024, bf16 (table in §2.5).
4. Runtime memory/gate statistics on the real m5 checkpoint over a real FineWeb validation window (table in §2.3).
5. Short `torch.profiler` fwd+bwd run (32,176 launches; CPU 436 ms vs CUDA 107 ms; op breakdown in §2.5).

No training run was launched and no shared source was changed. All times are micro-benchmarks under a shared GPU; use same-lock, same-batch A/B measurements for final speedup claims.
