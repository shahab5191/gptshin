# SOTA Sequence-Model Architecture / Kernel Transfer Plan for EIGRN-Human (Stage 9)

Date: 2026-12-18  
Scope: read-only analysis of `stage9/src/stage9/` (canonical m5 config), locked GPU
micro-benchmarks, and a survey of today's best-established CUDA-native sequence
architectures/kernels. No shared source was edited. Companion prototype:
`stage9/ideas/perf_sota_transfer_proto.py`.

Cross-agent inputs incorporated (read-only): `perf_architecture_training.md`
(m5 gradient/reachability and decay/threshold audit, locked profile),
`perf_kernels_proto.py` (fused read/write/scan prototypes),
`perf_parallel_matmul_proto.py` (GEMM/launch restructure),
`math_simplification.md` (exact algebraic identities), and `profile_m5_output.txt`
(profiler + runtime memory statistics). Concrete numbers from those files are
attributed below.

---

## 0. TL;DR

EIGRN-Human is **not compute-bound** at its current implementation. At
`B=2, T=1024`, a micro-step emits **32,176 CUDA kernel launches**, with CPU time
**436 ms** versus CUDA time **107 ms** (profiler-instrumented), and the episodic
memory path is **~69%** of the micro-step:
`m5 = 280.8 ms / 7,294 tok/s` vs `use_memory=False = 87.8 ms / 23,337 tok/s`.
The recurrence itself is a cheap *diagonal scalar* gated linear recurrence, and
the episodic bank is a tiny (`N=128, d_k=64, G=64`) sparse-key attention over
fixed slots plus a state update. Transformer/Mamba speed comes from **dense
batched GEMMs + fused Triton kernels + low launch count**, not from any single
exotic op. We do *not* need to replace the architecture to approach
transformer-level throughput; we need to replace its execution substrate.

The shortest path to transformer-level utilization is a four-part transfer:

1. **Hoist and chunk-parallelize the recurrence scan** (exact). Our prototype
   turns `S` per-chunk scans + a PyTorch Hillis–Steele backward into a
   three-kernel chunk-parallel Triton scan with a Triton reverse-suffix backward.
   Measured scan `fwd+bwd` at `B=2, T=1024, D=768`: **2.92 ms → 0.36 ms
   (8.1×)** with max abs diff `4.8e-7` / grad `3.8e-6`.
2. **Fuse the episodic memory read/write path and eliminate redundant work**
   (exact): one FlashAttention-style Triton read kernel over all `N=128` slots
   (logits + age/temporal bias + threshold/top-r softmax + `W@M` + surprise),
   one fused write kernel (decay + reinforcement GEMM + RMSNorm + LRU scatter),
   one fused STE-gate/b producer, and a persistent/per-chunk kernel loop. The
   existing `perf_kernels_proto.py` already prototypes the read/write; our
   `_opt_block_forward` prototype demonstrates the exact hoisted/vectorized
   block at **2.12–2.29× block speedup** and **1.54–1.85× full-model speedup**
   before those Triton fusions are wired in.
3. **Fix the dead/disconnected memory semantics** (accuracy + unlocks simpler
   kernels): `W_k` has zero gradient because every write state is detached;
   `W_beta` is unused under `coactivate=True`; `gamma**256 ≈ 2e-6` wipes masks
   every chunk; `temporal` time units differ between train (`chunks`) and decode
   (`tokens`); threshold read is diffuse (~55/128 slots, entropy 3.17 nats) and
   `P_mem` opens the memory gate on only **0.07%** of blocks; all-below-threshold
   fallback returns uniform weights and collapses LRU. These are why m5's
   "human memory" is currently almost a forward no-op; fixing them is necessary
   for the recall advantage to survive aggressive speed/architecture changes.
4. **Where a true architecture substitution is justified**, borrow from
   **GSA / Gated DeltaNet / Mamba-2 SSD / xLSTM mLSTM**: trainable chunkwise slot
   state updates (delta rule / gated writes), matrix-state recurrence only if
   replacing the episodic bank or adding an auxiliary mixer, and a small
   sliding-window / FlashAttention local-attention hybrid to close the LM-ppl gap.
   These change training dynamics and must be ablation-gated against MQAR@8k.

Stack estimate (conservative, from measured pieces + cross-agent profiles):
- Exact scan hoist + block cleanup (our measured prototype): **1.5–2.1×**
  (B=1 full model 1.85×, B=2 block 2.1×, scan alone 8.1–33× depending on
  shape/kernel).
- Kernel/fusion agent's validated Triton prototypes + hoist + packed GEMMs +
  CUDA graph: **~1.8–2.6×** at `B=8, T=1024` (from ~389 ms / 21k tok/s to
  ~150–220 ms / 35–55k tok/s), GPU utilization ~30–50% → ~65–85%; with CUDA
  graph capture target **~40–60k tok/s** (m0 baseline ~51k tok/s). Honest
  combined range across the two prototypes is therefore **~2–3×
  end-to-end**, not multiplicative of every individual micro-speedup.
- Accuracy-neutral if P0 items preserve semantics; P1 semantic fixes and P2
  substitutions require retraining and MQAR/needle validation.
- **Complementary prototype status:** `perf_kernels_proto.py` already has
  validated fused m5 read (2.1× per chunk), fused m5 write (9.7× per chunk),
  fused scan fwd+bwd (33.3× at B=8), temporal and coactivate fast paths; the
  present file contributes the architecture survey/mapping, the exact hoisted
  block (memory loop separated from a global scan), and an independent
  chunk-parallel two-level scan good for small-batch/long-context occupancy.
  P0.1/P0.3 below should port/merge these rather than reimplement.

---

## 1. What EIGRN-Human (m5) Actually Computes

Canonical config (`stage9/src/stage9/config.py`, `EIGRNConfig` defaults):
`D=768, L=16, G=64, d_k=64, N=128, top_r=4, gamma=0.95, tau=0.5, ffn_mult=4`,
with m5 flags `temporal_memory=True, read_threshold=0.5, write_topk=3,
write_threshold=0.3, coactivate=True`. **Actual `chunk_size=256`** (config omits
it; `EIGRNConfig` default is 256, despite README/docstring saying 64).

Per layer and chunk `s` of `C` tokens (with `z = norm1(x)` and dense projections
`U, A, Q, K_in, P_tok, beta` of widths `D, D, d_k, d_k, G, G`):

```
logits[c,n] = (q_c . K_slot[n]) / sqrt(d_k) - lambda_age * age[n]
              + 4 * tanh(phi(log1p(clamp(t_now - ts[n], 0, 1e6))))
W[c,:]      = softmax over slots kept by threshold (read_threshold) or top_r
P_mem[c,:]  = sum_n W[c,n] * M_slot[n,:]                # (B,C,G)
surprise[c] = 1 - max_n softmax(logits[c,:])[n]
conf[c]     = 1 - surprise[c]
P_s         = beta * P_tok + (1-beta) * P_mem

# STE routing (forward hard threshold, backward identity through p):
m_eff       = 1[P_s > tau] + (P_s - P_s.detach())
# coactivate=True path actually uses:
m_tok       = STE(P_tok),  m_mem = STE(P_mem)
U_tilde     = U * (repeat(m_tok) + conf * repeat(m_mem))
b           = (1 - A) * U_tilde
H[c]        = A[c] * h[c-1] + b[c]                    # scalar diagonal recurrence per channel
h_last      = H[-1]

# episodic write (then detached):
M_slot'     = clamp(gamma^C * M_slot + eta * (W*conf)^T @ write_mask, 0, 1)
K_slot'     = rms_norm(K_slot + eta * (W*conf)^T @ K_in)
age'        = age + C; hit slots (sum_c W[c,n] > eps_hit) reset to 0
# novelty insertion: top write_topk=3 most-surprised token positions,
# filtered by surprise > write_threshold; overwrite top-3 oldest slots
# with their rms-normalized K_in and write_mask; timestamps = step_counter+1.
```

Where `write_mask = P_tok` under coactivate (otherwise `P_s`), and
`step_counter` is a non-persistent buffer incremented once per chunk per layer.

### 1.1 Structural facts that determine the transfer plan

1. **The recurrence is a scalar diagonal linear recurrence**, not a matrix-state
   SSM. It has no outer-product state `k v^T`; `A_t` and `b_t` are per-channel.
   Its FLOP count is `O(B T D)` elementwise, and it is *not* the dominant cost
   once the launch/PyTorch-backward overhead is removed. The memory state
   evolution **does not depend on `h`** (read/write use `Q,K,P_tok,beta,W` only),
   so the scan can be hoisted out of the memory chunk loop **exactly**.
2. **The memory read is a tiny attention operator** (`C` queries against `N=128`
   cached slot keys/values) with a non-softmax threshold/top-r mask, plus a
   slot-shared age/temporal bias. `N=128`, `d_k=64`, `G=64` all fit one GPU tile,
   making it a good FlashAttention-style fused-kernel target.
3. **The memory write is a gated slot-state update** (decay + rank-`C`
   outer-product reinforcement + LRU replacement) structurally analogous to
   Gated Slot Attention / GLA chunk-state updates, with a non-differentiable
   top-k LRU scatter for novelty insertion.
4. **The controller is pure elementwise threshold + block-repeat**. Under
   `coactivate`, `repeat_interleave` masks are built 3× per chunk; they can be
   folded into one `(B,C,G)` factor and a reshaped `(B,T,G,D/G)` broadcast.
5. **Most of the runtime is Python dispatch and tiny kernels**, not arithmetic.
   The profile (cross-agent) shows `aten::cat` 2,192 calls / 13.7 ms CUDA,
   `aten::bmm` 640 calls / 2.1 ms CUDA, `cudaLaunchKernel` 32,176 calls /
   83.4 ms CPU alone, and `_FusedScanFunctionBackward` 71.4 ms CPU / 17.9 ms
   CUDA. The memory path is ~69% of the micro-step; `no_memory` is ~31%.
6. **m5 currently bypasses the fused memory path** because `can_fuse` requires
   none of temporal/read_threshold/write_topk>1/threshold/coactivate. It also
   computes `_read_raw` twice per chunk (`logits_s` then again inside
   `read_chunk`), runs the update under autograd despite detaching its result,
   and pays for `cat`/aux stats even when `aux_weight=0`.
7. **Dead/disconnected learning signals** (cross-agent checkpoint audit):
   - `W_k`: `grad is None` (writes are detached; `K_in` appears nowhere else).
     The 2k checkpoint's `W_k` std stays at init (~0.0208).
   - `W_beta`: exactly zero CE gradient under coactivate; bias stays exactly 3.0.
   - `gamma**C = 0.95**256 = 1.98e-6` per chunk (mask half-life 13.5 tokens at
     per-token interpretation) wipes all but freshly written masks each chunk.
   - Threshold read keeps mean 54.96/128 slots (`43%`), entropy 3.17 nats (~24
     effective slots), max weight 0.152; `P_mem` mean 0.072 < tau=0.5 so
     `ctrl_Pmem_active = 0.00073` (0.07% of blocks); `surprise` mean 0.930 →
     `conf ≈ 0.07`; `write_threshold=0.3` never filters (`written_frac=1.0`).
   - All-below-threshold fallback returns uniform `1/N` weights; with `C=256`
     `w_slot=C/N=2.0 > eps_hit`, marking **every slot hit** and resetting all
     ages (LRU collapse). 0.37% of rows hit fallback on average, worst
     layer/chunk 10.6%.
   - Temporal clock is in chunks during training (`C=256`) but tokens during
     `step()` (`C=1`); `write_topk=3` per 256 tokens vs 1 per token; read
     threshold applied per 256-token chunk vs per token. Train/decode memory
     dynamics differ.
8. **Aux losses are attached to the autograd graph but zero-weighted** in both
   the benchmark harness and `stage9/train.py` default (`aux_weight=0.0`).

These facts split the work cleanly: **P0** executes the same math much faster;
**P1** repairs semantics so memory actually learns/recalls across chunks;
**P2** optionally adopts stronger SOTA primitives (GSA/DeltaNet/matrix state/
local attention) as architectural upgrades.

---

## 2. Survey: Best-Established CUDA-Native Sequence Architectures & Kernels

Selection criterion: architectures with widely used, hardware-efficient
training kernels (chunkwise Triton/CUDA, fused recurrent decode) and direct
relevance to one of EIGRN's three components (recurrence, routing, episodic
memory). "What to steal" is the transferable primitive, not necessarily the
whole model.

| Architecture / kernel family | Core state / math | Optimized kernel pattern (canonical kernels) | Direct mapping to EIGRN | What to steal / caveat |
|---|---|---|---|---|
| **Mamba-2 SSD** (Dao & Gu 2024) | Vector/matrix SSM: `h_t = α_t h_{t-1} + B_t x_t`, `y_t = C_t h_t`; SSD = causal attention dual form | Chunkwise state passing: `chunk_state` (per-chunk summary via GEMM), `state_passing` (scan over chunk states), `chunk_scan_combined` (intra-chunk masked GEMM + state apply); Triton/CUDA, chunk 64–256 | Diagonal specialization of EIGRN recurrence; `state_passing` design for EIGRN memory state carry across chunks; SSD's FlashAttention-like dual form for bank read when expanded to matrix state | Two-level chunk scan/state-passing and dense-GEMM intra-chunk masking. But EIGRN's per-channel diagonal decay has no shared decay matrix → dense GEMM not useful for its recurrence; use only the state-passing/launch structure unless upgrading to matrix state |
| **Mamba-1 selective scan** | Selective SSM with per-token Δ, A, B, C; recurrence `h_t = exp(ΔA)h_{t-1}+...` | Fused parallel scan Triton (`selective_scan_fwd/bwd`), fused recurrent decode | Recurrence scan; fused decode kernel for `step()` | Associative scan + fused reverse-suffix backward; persistent state in registers for decode |
| **Gated DeltaNet / DeltaNet** (Yang et al. 2024; Schlag et al. 2021) | Linear-attention fast weight `S_t = (I - β_t k_t k_t^T)S_{t-1} + β_t k_t v_t^T`; Gated Delta adds per-head decay | Chunkwise WY representation: `prepare_wy_repr` (triangular inverse / UT transform), `chunk_gated_delta_rule_fwd_h/o`, `fused_recurrent_gated_delta_rule`; all matmuls dense | **Memory write reinforcement** (replace/additive update with delta/error-correcting slot update); trainable fast-weight memory alternative; chunk state carry | Error-correcting writes reduce key/mask interference; WY gives fully chunk-parallel train and one-kernel decode; requires trainable state (remove detach) and retraining; may help or perturb one-shot recall |
| **RWKV-6 / RWKV-7** (Peng et al. 2024/2025) | RWKV-6: time-mixing with data-dependent decay `w_t`, token-shift `lerp(x_t,x_{t-1},μ)`, channel mixing. RWKV-7: generalized delta rule / DPLR matrix state, "wind" vector | FLA `chunk_rwkv6` / `fused_recurrent_rwkv6`, chunked decay via cumsum/exponent, Triton; RWKV-7 fused kernels + chunked DPLR | EIGRN's recurrence `h_t=A_t h_{t-1}+(1-A_t)u_t` is the same scalar-decay family as RWKV WKV time-mixing; token-shift is a cheap local-mixing add-on | Drop-in chunked scalar-decay scan template; fused recurrent decode; token-shift as optional cheap local n-gram mixer (no attention needed) |
| **HGRN2** (Qin et al. 2024) | Forget-gated linear RNN with expanded tensor state (`h_t ∈ R^{d×d}`): `h_t = diag(f_t) h_{t-1} + i_t ⊗ v_t` | Chunkwise parallel formulation: lower-triangular intra-chunk decay matrix × values + inter-chunk state GEMM; FLA/Triton kernels | Diagonal EIGRN recurrence is the rank-1/vector special case; state expansion adds associative capacity | Simple control path; chunkwise kernel decomposition; state expansion is a candidate quality upgrade if replacing/assisting episodic memory (adds FLOPs) |
| **xLSTM (mLSTM / sLSTM)** (Beck et al. 2024; NX-AI kernels) | mLSTM matrix memory `C_t=f_t C_{t-1}+k_t v_t^T`, normalizer `n_t=f_t n_{t-1}+k_t`, stabilized exponential gates; sLSTM scalar exponential gates | Chunkwise mLSTM kernel (`mlstm_chunkwise`): parallel chunks with GEMMs, stabilizer state `m_t`, `f_t`; CUDA/Triton, fused inference kernels | Episodic bank is like a finite-slot matrix memory; steal stabilized gate/scaling, chunk state passing, fused decode | Numerical stability for exponential decay/read normalization; dense matrix memory is trainable but loses hard LRU/slot identity; good ablation alternative to fixed slots |
| **Gated Slot Attention (GSA)** (Zhang et al. 2024) | Fixed `N` slots read by attention: `o_t=Attn(q_t,S_k,S_v)`, updated by gates `α_t,β_t` (gated slot write); hybrid GSA with local attention | Chunkwise parallel Triton kernels for slot read/update; fused recurrent inference; GSA-Hybrid variants | **Closest architectural analog to EIGRN's episodic bank**: slot keys/values, attention read, gated writes | Closest template for chunkwise slot state carry and trainable gated writes; soft writes are dense/differentiable but replace LRU top-k; hybrid GSA + local attention for LM quality |
| **Linear Attention / GLA / RetNet / FLA** (Yang et al. 2024; Sun et al. 2023) | Linear attention `S_t=G_t S_{t-1}+k_t v_t^T`, `o_t=q_t S_t`; GLA has data-dependent per-head gates | FlashLinearAttention library: chunkwise `chunk_*_fwd_h` (state), `chunk_*_fwd_o` (output), fused recurrent decode, chunk 64; lower-triangular masked intra-chunk + inter-chunk state | Memory read kernel shape (`Q K^T`, weighted `W V`) when slots are treated as K/V; chunk state-passing; slot bank read is attention-like; write is gated outer-product state update | Kernel decomposition/layout patterns, fused recurrent decode, autograd chunk backward; standard linear attention is dense-state and loses exact finite-slot LRU recall unless used as an auxiliary/learned memory |
| **FlashAttention-2/3 + sparse/top-k attention** (Dao 2023; FlashInfer/block-sparse) | Causal exact attention via online softmax tiling, recomputed backward; block-sparse/sliding-window variants | Single fused `QK^T -> mask -> softmax -> PV` Triton/CUDA kernel, tiled over query/key blocks; top-k/threshold masks; fast decode | **Episodic read**: `N=128` slots fit one tile; fuse logits+age/temporal bias+threshold/top-r softmax+`W@M`+surprise; custom backward `dQ`; optionally replace threshold read with top-r sparse attention | One-launch read, no `(B,C,N)` intermediates; online softmax; exact analytic backward. Top-k mask is nonstandard softmax but threshold mask is trivial; top-r needs top-k in tile (N=128 manageable) |
| **Chunkwise parallel scan / state passing** (Blelloch/Kogge-Stone style; `tl.associative_scan`; FLA/Mamba2) | Associative operator `(a2,b2)∘(a1,b1)=(a2a1,a2b1+b2)`; compose local chunk prefixes then scan chunk summaries | Two-level kernel: parallel per-chunk local scan → tiny carry scan → apply carry; reverse scan for adjoint; fp32 internal; chunk 32–128 | EIGRN recurrence exact, both `forward_train`/`prefill` and backward | Our `chunked_scan` prototype implements this; high occupancy even for `B=1` long context (grid `B*S*Dblocks`) vs current 24-program whole-sequence kernel |
| **Hybrid attention-recurrent models** (Jamba, Zamba, Bamba, Mamba-2 hybrid, Nemotron-H, Qwen3-Next Gated Attention) | Mostly linear/recurrent layers interleaved with a few full or sliding-window FlashAttention layers (often ~1:6–1:8); some use gated attention/no position | Existing FlashAttention/SDPA for attention layers + fused recurrent kernels; local window reduces cost to O(TW) | Optional local token-mixing path in EIGRN (currently only diagonal recurrence + sparse memory routing; no dense local attention) | Add 1 FlashAttention/sliding-window (W=256–512) layer every 4–6 layers to improve LM ppl/fluency at modest linear cost; evaluate MQAR and throughput; not required for speed but likely best quality-per-parameter |
| **Trainable memory / TTT / Titans / Infini-attention** (Behrouz et al. 2024; Munkhdalai et al. 2024) | Test-time gradient/memory updates on fast weights; compressive long-term memory | Custom CUDA/Triton chunked memory update + fused read; min-batch meta-learning | Episodic write trainability, multi-timescale memory (see sibling `HIERARCHICAL_MEMORY_DESIGN.md`) | Trainable memory update + compressed memory; heavier/more experimental than GSA/DeltaNet; keep as later research track |

**Key takeaway from the survey:** every mature kernel family above decomposes a
recurrent/linear-attention layer into (i) **dense chunk-local GEMMs/masked
softmax**, (ii) a **small state-passing step across chunks**, and (iii) a
**fused single-launch recurrent decode kernel**. EIGRN needs all three pieces,
but its per-channel diagonal recurrence only needs the *scan* half of the SSD/GLA
recipe (not its `d_state × d_head` GEMMs), while its episodic bank is the
component that genuinely behaves like a mini GSA/FlashAttention layer.

---

## 3. Component-by-Component Mapping & Substitutions

### 3.1 Recurrence (`H_s = scan(A_s, b_s, h)`)

**Current:** `fused_scan` is called once per chunk inside the Python loop
(`S = T/C` calls per layer). Forward is one low-occupancy Triton program per
`(batch, 32-channel block)` (only `24*B` programs, each looping tiles), while
backward falls back to pure-PyTorch `parallel_scan` + `_hillis_steele_scan`
(≈3 scans × log2(C) `cat` allocations per chunk). At `C=256, T=1024, L=16`
that is 64 `_FusedScanFunctionBackward` calls and 71 ms CPU in the profile.

**Transfer (exact, P0):**
- Hoist scan out of the chunk loop: compute all chunk `b_s` first (memory state
  is independent of `h`), concatenate to `b` `(B,T,D)`, then call one scan.
- Replace forward+backward with a **chunk-parallel two-level scan**:
  1. `_local_chunk_scan_kernel`: grid `(S, B, ceil(D/BLOCK_D))`; loads
     `(CHUNK, BLOCK_D)` tile of `(a,b)`, runs `tl.associative_scan` along time,
     stores local inclusive prefixes `(A_pref,B_pref)` and chunk totals
     `(A_tot,B_tot)`.
  2. `_carry_prefix_kernel`: grid `(B, ceil(D/BLOCK_D))`; loops over the tiny
     `S` chunk summaries to produce exclusive carries (`h_in_s = A_excl*h0+B_excl`);
     or use an associative scan over padded `S` for larger `S`.
  3. `_apply_carry_kernel`: grid `(S, B, ceil(D/BLOCK_D))`;
     `H_t = A_pref_t * h_in_s + B_pref_t`.
  - Backward: the adjoint is the reverse suffix recurrence
    `g_t = dH_t + A_{t+1} g_{t+1}`. Fold it into the same local scan kernel with
    `REV=True` by loading positions `t = T-1-(s*CHUNK+l)` and loading gate
    `A_{t+1}` (other=1 at `T-1` boundary); carry scan starts from 0; then
    `dA_t = g_t * h_{t-1}` (recompute `H` in forward or save it; our prototype
    saves `H` fp32), `db_t=g_t`, `dh0=A_0 g_0`.
  - Precision: load/accumulate fp32 internally (gate in `(0,1)` makes
    associative scan numerically stable without divisions); cast output to
    input dtype. This mirrors FLA/Mamba2 chunk scans.
  - Autotune `CHUNK ∈ {32,64,128,256}`, `BLOCK_D ∈ {32,64}`, `num_warps`;
    larger `BLOCK_D` reduces grid but each program holds more shared memory
    for `tl.associative_scan`.
- **Measured (`perf_sota_transfer_proto.py --bench-scan`)**, `B=2,T=1024,D=768`:
  per-chunk `fused_scan` 2.92 ms → full-seq existing `fused_scan` 1.06 ms (2.7×)
  → chunked Triton C=64 0.41 ms (7.0×) → C=128 0.36 ms (**8.1×**), with
  `max|dy|=4.8e-7`, `max|dg|=3.8e-6` vs reference. For `B=1, T=8192` the
  occupancy win is larger (current kernel only 24 programs).
- **Do not** replace this with Mamba-2 SSD dense GEMMs for speed: EIGRN's decay
  is per-channel (`A ∈ R^{B×T×D}`), so there is no shared causal decay matrix
  to amortize a triangular GEMM; the elementwise associative scan is already
  O(TD). A dense GEMM formulation would add work unless gates are tied across
  channels/heads (not recommended for fidelity).
- **Closed-form log-cumsum alternative:** `h_t = exp(c_t)[h0 + Σ_{j≤t}
  exp(-c_j)b_j]` with `c_t=Σ_{k≤t}log A_k`. It is exact but numerically unstable
  for `C=128–256` because `A≈sigmoid(~0)≈0.5` gives `|c|≫80` (overflow of
  `exp(-c)`). If used (e.g., for CPU reference), it needs block rescaling /
  subchunk shift; `tl.associative_scan` is safer and similarly fast.

**Optional stronger recurrence (P2, accuracy/tradeoff):**
- Swap the diagonal recurrence for **Gated DeltaNet / RWKV-7 / HGRN2 / Mamba-2
  SSD** matrix-state recurrence to get in-model associative recall (fast-weight
  state) and dense GEMMs. This changes parameter count/FLOPs (state `d_head ×
  d_state` per head; chunk local GEMM `O(T C d)`), may **not** speed up EIGRN
  per layer because the current recurrence is tiny, and should be evaluated
  primarily as a recall/ppl upgrade or to absorb/remove the expensive episodic
  loop. If kept, use FLA/SSD kernels directly rather than custom scans.
- Cheaper quality add-on: **RWKV token-shift** (`lerp(x_t,x_{t-1},μ)`) or a
  depthwise causal conv before projections for local n-gram mixing, compatible
  with the exact scan and nearly free.

### 3.2 Routing Controller (`CircuitController` + coactivate)

**Current:** per chunk, under coactivate it calls `controller(P_s)`,
`controller(P_tok)`, `controller(P_mem)` → three `repeat_interleave` copies to
`(B,C,D)`, multiplies `U` twice, and adds `gain * U_memory`; `P_s` mask
expansion is thrown away (only `m_eff` stats kept); `m_eff` for sparsity is the
blended `P_s` proxy rather than actual coactivate gates.

**Transfer (exact, P0):**
- Run the controller on full-sequence `(B,T,G)` tensors after the memory loop;
  compute only block masks necessary:
  ```
  m_tok = STE(P_tok)                      # (B,T,G)
  m_mem = STE(P_mem)                      # (B,T,G)
  factor = m_tok + gain * m_mem           # (B,T,G), gain=(1-surprise).clamp(0,1)[...,None]
  U_tilde = (U.view(B,T,G,D//G) * factor.unsqueeze(-1)).view(B,T,D)
  ```
  Forward and STE gradients are identical to the three-controller version
  (verified in sibling `math_simplification.md`; our `_opt_block_forward`
  matches to `2.4e-7`). Avoid `repeat_interleave` allocations completely.
- `m_eff` for `get_sparsity` only needs `hard = (P_s > tau).to(dtype)` (no STE,
  no `repeat_interleave`) unless the harness consumes `stats.m_eff` in a loss;
  if `aux_weight==0` skip production of `m_eff`/`cos`/`conf`/`p_soft` from the
  training graph (or compute under `no_grad`) — profiler shows 2,192 `cat`
  calls largely from stats accumulation.
- Fuse `factor` computation, `U_tilde`, `(1-A)` and `b` into one Triton
  elementwise kernel (grid over `B*T*G` blocks, each thread handles `D/G=12`
  channels or one row) to replace ~10 launches/chunk; `torch.compile` can also
  fuse these once custom scan/memory ops are registered as custom ops.
- Under coactivate, `W_beta`/`beta` is dead for CE though `P_s` uses it for
  sparse aux. Either (a) remove `W_beta`/`beta` when coactivate (and define
  `sparse` from actual coactivate gates), or (b) make `beta` participate in the
  coactivation blend (e.g., `factor = beta*m_tok + (1-beta)*m_mem` plus gain);
  option (b) restores gradient flow at the cost of changing semantics.
- **Sparse routing kernel note:** if later moving to block-sparse/MoE-style
  routing with larger `G`, use top-k block dispatch (Tutel/Megablocks style);
  with `G=64` elementwise fusion is sufficient.

### 3.3 Episodic Memory Read

**Current:** m5 never uses the fused read (`can_fuse=False`), computes `_read_raw`
twice per chunk, materialises `(B,C,N)` logits/indices/weights, applies temporal
MLP to `(B,1,N,1)`, threshold masks with two `where`s + `any`, softmax, `W@M`,
`W@K` (for aux), surprise max+logsumexp. At `B=2, C=256, N=128` each chunk is
several small kernels and Python ops; S×L×chunks accumulate to 32k launches.

**Transfer (exact, P0):**
- **One fused FlashAttention-shaped Triton read kernel per chunk (or looped
  persistently inside one kernel per layer):**
  - Precompute per-chunk slot bias
    `slot_bias[b,n] = -lambda_age*age[b,n] + 4*tanh(phi(log1p(clamp(t_now-ts))))`
    (`(B,N)`; shared over all C rows). For temporal, the `phi` MLP can be
    rewritten as a tiny affine/quadratic feature map (`perf_kernels_proto.py` has
    `temporal_score_fast`) to avoid two K=1 GEMMs per chunk; because `dt` is
    scalar per slot, evaluate once per chunk not per token.
  - Grid `(B, ceil(C/BLOCK_C))`, `BLOCK_C=16/32`, `BLOCK_N=128` (whole N in one
    tile), `BLOCK_K=64`; compute `logits = Q_tile @ K^T / sqrt(dk)` with
    `input_precision="ieee"` (matches PyTorch fp32 matmul), add `slot_bias`.
  - Threshold mask (m5): `keep = logits >= read_threshold`; if no keep in a row
    use **zero read** (new calibration) or uniform fallback (current semantics
    for exactness); save `rowmax`, `sumexp`, `anykept`; compute `W`.
  - Fuse `P_mem = W @ M_tile` (`BLOCK_N=128 × G=64`) and
    `surprise = 1 - exp(rowmax - lse)` (or stable `S_other/(1+S_other)`) in the
    same kernel; for aux `K_matched = W @ K_tile`, or compute both by
    multiplying `W` with concatenated `[M, K_slot]` (`N × (G+d_k) = 128×128`)
    in one tiny GEMM/tile. Skip `K_matched`/cos when `aux_weight==0`.
  - Backward for read: only `Q` is differentiable (slot keys/masks/ages are
    detached state); given upstream `dP_mem` (and `dcos` if aux), `dW` comes from
    `W@M`/`W@K`; `dlogits` is the threshold-softmax Jacobian
    `W ⊙ (dW - Σ_n W_n dW_n)` (zero outside kept set); `dQ = dlogits @ K /
    sqrt(dk)` plus temporal gradient through `dt` if phi trainable (dt independent
    of Q, so phi grads accumulate separately). Keep a fp32 logits/W buffer or
    recompute in backward (FlashAttention style). Sibling
    `perf_kernels_proto.py` (`fused_read_m5`) already implements this pattern
    and equivalence tests.
- **Threshold/top-r semantics:** m5 uses threshold; `top_r=4` path still needs
  top-k in tile if restored. For speed/recall calibration later, `read_threshold`
  should be relative (e.g., mean+kσ or top-k) rather than raw logit 0.5; fused
  kernel supports either with an extra mask.
- **If bank grows beyond a tile** (`N > 256`, hierarchical slow memory), use
  FlashAttention-2 blockwise online softmax and sparse top-k blocks; for `N=128`
  one tile is optimal.

### 3.4 Episodic Memory Write / LRU Update

**Current:** per chunk, `update_chunk` does mask decay, age advance, `W.sum`,
`reinforce`, two 3-operand einsums (`dM`, `dK`), clamp, RMSNorm, hit mask,
top-k surprise (3) and top-k ages (3), 3-iteration Python scatter loop with up to
4 `index_put`s × 4 tensors and clones; then `.detach()`. All of this is inside
the autograd graph even though its result is immediately detached, and
`state.timestamps`/`step_counter` are mutated.

**Transfer (exact, P0):**
- **Run update under `torch.no_grad()` when state carry is detached** (current
  semantics): removes dead autograd graph/saved tensors immediately; mathematically
  identical (sibling `math_simplification.md` proves dead graph). If implementing
  P1 gradient flow, keep graph only when `detach_memory=False`.
- **One writable state update = GSA/GLA chunk state update with top-k replacement:**
  1. `Wc = W * conf[...,None]`; one batched GEMM/tile
     `UPD = Wc^T @ cat([write_mask, K_in], -1)` → `dM, dK`
     (`(B,N,G+d_k)`), replacing two einsums/broadcasts.
  2. Fuse decay/clamp/RMS/age/hit reset into one elementwise Triton kernel:
     `M = clamp(gamma^C M + eta dM,0,1)`, `K = rms(K + eta dK)`,
     `age = where(w_slot > eps_hit, 0, age+C)`.
  3. Vectorize novelty insertion in one masked scatter per tensor:
     `top_vals, top_idx = topk(surprise, k=3)`; `keep = top_vals > threshold`;
     `oldest = topk(age, 3)`; gather old values at `(b,oldest)`, compute
     `new = old + keep*(candidate-old)` for keys/masks/ages/timestamps; single
     `index_put` with `(b_idx[:,None].expand, oldest)` per tensor. No Python
     loop, no clones, no device→host sync. Our `_opt_update_memory` implements
     this exact rewrite (matches reference keys/masks/ages to ~2e-7, ages exact).
  4. Fuse [1–3] into one Triton kernel `fused_write_m5` (sibling
     `perf_kernels_proto.py` prototypes `_write_contract_kernel` +
     `_write_update_kernel`); keep two tiny 1-D `torch.topk` calls for candidates
     and eviction indices (or implement register top-k in the kernel for N=128).
  5. For decode (`C=1`), combine read+gate+scan-step+write into **one fused
     Triton kernel per layer** (FLA `fused_recurrent` pattern), eliminating the
     16-layer×many-op per-token Python chain that caps decode at ~17.9 tok/s.
- **Persistent chunk loop:** To eliminate per-chunk launch overhead at long
  contexts, consider one Triton kernel per layer looping `s=0..S-1` while
  holding/reading/writing memory state (`keys/masks/ages/timestamps`: ~128×64×2
  + 128×128 = ~32 KB per batch; fits shared memory/registers for a single
  program per batch, or use global memory with block-level state update). Grid
  over batch only gives low occupancy for small B; alternatively keep one
  launch per chunk (S=32/layer at 8k → 512 launches, trivial vs 32k) and fuse
  all ops per side. A persistent kernel is best for decode and for small batch;
  chunk-parallel two-stage kernels are best for read if memory were per-chunk
  independent (it is not).
- **Dense/trainable slot update (P1/P2 substitution):** Replace exact LRU
  overwrite with a **GSA / DeltaNet-style soft gated write**:
  - GSA: per-token gates `α,β` update all slots `S ← α⊙S + β⊙(k⊗v)`; read
    `Attention(q,S_k,S_v)`; fully differentiable and chunkwise parallel.
  - Delta rule: write residual `K_in - W K` (error-correcting) instead of raw
    `K_in`; orthogonalize via WY triangular solve over a chunk; reduces
    key/mask interference and makes `W_k` learnable.
  - Tradeoff: loses hard "one-shot store a specific token and overwrite LRU"
    semantics that may drive the MQAR@8k 35% recall; preserve hard top-k insertion
    for a slot sub-bank, or compare as an ablation against a baseline with fixed
    decay/trainable writes. Expected potential accuracy **gain** from delta-rule
    interference reduction, risk of changing recall dynamics; requires retraining
    and MQAR/needle checks.
  - A hybrid: keep exact slot read (content-addressed top-r/threshold) and exact
    top-k novelty storage, but add delta-rule error term to slot reinforcement
    and grade timestamps per token.

### 3.5 Memory Trainability / Decay / Time-Scale Fixes (P1)

These are mathematically required before expecting recall/ppl to improve, and
they also simplify kernels (remove chunk-dependent semantics):

1. **Remove the detached-state gradient barrier in training.** Currently
   `mem = mem.detach()` after every chunk; `W_k` has no gradient, and slot writes
   are frozen. Options:
   - **Truncated BPTT across the sequence:** in `forward_train`, do not detach
     memory state between chunks; add a config `memory_detach: bool` (default
     True for `step`/eval/backward-compat; False for training experiments).
     State size is small: `keys+masks ≈ 128×(64+64)=16k floats = 64 KB`/layer;
     for `S=32, L=16` all snapshots ~32 MB fp32 (or recompute read/update per
     chunk backward with checkpointing). W gradients flow to `W_k`, `W_c`,
     routing and temporal `phi` through subsequent reads. Start with
     detach-every-4-chunks (or gradient checkpoint per chunk) to bound graph size.
   - **Tie/reparametrize keys:** initialize/key-tie `W_k` with `W_q` or add an
     auxiliary key-alignment loss (already present `key_align` but weight 0);
     even without BPTT this gives K a learning signal via Q alignment. Cheapest
     correctness fix, less powerful than BPTT.
   - **Make `W_beta` live or remove it:** under `coactivate`, either delete the
     parameter/term (cleanest; saves MACs) or redefine gate as
     `factor = beta*m_tok + (1-beta)*m_mem + gain*m_mem` so beta has a gradient.
2. **Token-consistent decay and timestamps**:
   - `gamma**C` with `C=256` is ~2e-6; effective mask half-life ~13.5 tokens
     (if gamma meant per-token), so memory exists for one chunk only. Define decay
     in token units explicitly: e.g., per-token decay `γ_tok = exp(-1/τ_decay)`
     with τ_decay ∈ {64, 256, 1024, 4096} tokens; chunk decay `γ_tok^C =
     exp(-C/τ_decay)`; or store masks un-decayed and apply age-based decay at
     read `exp(-(t_now - ts)/τ)`. This makes long-context recall possible and
     removes dependence on `chunk_size` for the decay rate. Check MQAR@8k/needle
     immediately after retraining from scratch/fine-tune.
   - Make `step_counter` **per-forward reset** (or use relative per-sequence
     token index) and advance by `C` tokens, not 1 chunk, for timestamps; use
     token position `t` instead of chunk index in `dt`. Current train `dt` in
     chunks vs decode `dt` in tokens is a 256× time-scale mismatch.
   - Make `write_topk`, `read_threshold`, and `gamma` rates **per-token rate
     defined/phase-invariant** rather than per-chunk: e.g., write budget per C
     tokens normalized (`k_writes = max(1, round(rate*C))`), read threshold on
     normalized/top-k scores; for decode either process a chunk buffer and apply
     the same chunked update at boundaries (with a sliding state) or define
     per-token online memory semantics and approximate the chunk read with
     cached slot state; document the approximation.
3. **Calibrate read/gate/confidence** (cross-agent measurements):
   - threshold 0.5 keeps ~55/128 slots and entropy ~3.17 nats; use `top_r=4`
     (original m2) or threshold as quantile/mean+kσ to keep ~4–8 slots; zero-read
     (instead of uniform softmax) when no slot passes to prevent all-slot hit/
     LRU collapse; consider measuring surprise over selected slots or using
     `conf = exp(m-lse) / (sum of top-r exp)` so confidence is not ~0.07.
   - `P_mem` mean 0.072 < tau=0.5; after decay/threshold fixes, verify gate active
     fraction; consider learned tau/normalization or gate on `P_mem` relative to
     `P_tok` (e.g., `m_mem` threshold on `P_mem / max(P_mem)`), otherwise memory
     path remains forward no-op.
   - `write_threshold=0.3` never filters because surprise≈0.93; recalibrate after
     changing surprise definition; or use relative novelty (e.g., surprise
     percentile within chunk) to avoid writing 3 irrelevant tokens/chunk.
4. **Aux/stat hygiene:** skip `cos/conf/p_soft/m_eff` allocation and `cat` when
   `aux_weight==0` and during eval/decode; compute scalar reductions chunkwise
   if aux enabled; make `get_sparsity` report actual coactivate active fraction
   or rename.

### 3.6 Decode Path (`step`) and Train/Decode Equivalence

Decode throughput (`17.9 tok/s@8k` in baseline table) is dominated by per-token
Python loop over 16 layers of `C=1` memory read/update + scan + projections.
The SOTA transfer is the FLA/Mamba "fused recurrent" kernel:

- One Triton kernel per layer (or one launch fusing all elementwise state ops)
  for `C=1`: compute logits vs slots, threshold/top-r weights, `P_mem`, surprise,
  STE gates/coactivate factor, `b=(1-A)*U_tilde`, `h = A*h + b`, update slots/ages/
  timestamps + LRU insertion, all in one launch. Keep projections/FFN as cuBLAS
  GEMVs; optionally fuse projections into one GEMM and gate/up into one GEMM.
- Expected decode speedup: eliminating ~hundreds of launches per token and
  repeated scans can plausibly give **5–10×**, target >100 tok/s (still memory-bandwidth
  bound on FFN/head at batch 1). Accuracy is exact only if train/decode memory
  semantics are unified (P1 decay/time/top-k units); otherwise decode still
  diverges from prefill—add a regression test comparing `prefill(C=256)` vs
  `step` loop **for m5 flags** (existing test only checks C=1 vs C=1).
- For decode with `C=32/64` buffered tokens, can reuse the chunk kernels and
  process blocks; for interactive single-token decode use fused recurrent.

---

## 4. Prioritized, Implementation-Ready Transfer Plan

### P0 — Exact speed transfers (no intended forward/accuracy change; ship first)

| # | Action | Files (suggested) | Implementation detail / API | Acceptance & expected effect |
|---|---|---|---|---|
| **P0.1** | **Triton scan fwd+bwd + hoist scan out of chunk loop** | `ops/fused_scan.py` (replace/add scan), `models/eigrn.py` `EIGRNBlock.forward` | Port kernel agent's validated single-launch `fused_scan_triton` (Triton fwd + reverse-suffix Triton bwd, errors <1.5e-6; 33.3× at B=8,T=1024) **or** our chunk-parallel three-kernel design (`perf_sota_transfer_proto.py`: `_local_chunk_scan_kernel`, `_carry_prefix_kernel`, `_apply_carry_kernel`, `REV=True` backward; 8.1× at B=2, higher occupancy for B=1/T=8192). Custom autograd saves `(a,b,h0,H)` fp32 (or recompute H/save bf16). In block forward: run memory phase loop collecting `P_mem,P_s,surprise,cos,conf`, build full `factor`, `U_tilde`, `b` `(B,T,D)`, then one scan `(A,b,h0)` per layer; `h_last=H[:,-1]`. Autotune `CHUNK/BLOCK_D`; CPU fallback `parallel_scan`. | Existing scan equivalence tests pass (`atol 1e-5` fp32, bf16 vs fp32 ref); block output/grad match current `<1e-5` fp32; scan **8–33×**, block **2.1×**, full model **1.5–1.85×** measured; removes ~100+ kernels/chunk and the pure-PyTorch Hillis–Steele backward. Register custom op for `torch.compile` if used. |
| **P0.2** | **Exact memory/block cleanup**: remove duplicate read; vectorize update; fold controller; skip dead stats/aux; update under `no_grad` when detached; pack projection GEMMs | `models/eigrn.py`, `layers/episodic_memory.py` (or add `ops/fused_memory_m5.py`) | Port `_opt_block_forward`/`_opt_update_memory` logic from prototype (also `perf_parallel_matmul_proto.py`); compute logits once; `W@M` and `W@K` fused; `WE=W*conf` and single `bmm` for `[dM\|dK]`; vectorized top-k scatter with `index_put` flattened `(B,k)`; controller factor reshape `(B,T,G,D/G)`; pack 6 projections (`W_u,W_a,W_q,W_k,W_c,W_beta`) into one `(1792,768)` GEMM and FFN gate+up into one `(6144,768)` GEMM (sibling `perf_parallel_matmul_proto.py`); skip `cos/conf/p_soft/m_eff` when `aux_weight==0`. Keep state detach for P0 fidelity. | CPU/GPU equivalence `y diff < 1e-6`, `keys/masks < 3e-7`, ages exact; **block 2.1–2.3×**, full model 1.5–1.86× measured with exact loss match (`diff 0` at B=2 seeded); fewer `cat`/launches. |
| **P0.3** | **Fused Triton m5 read + write + gate kernels** | new `ops/fused_memory_m5.py`; wire into block for m5 flags (extend `can_fuse` conditions) | **Already validated in sibling `perf_kernels_proto.py` / `perf_kernels.md` — port, don't duplicate.** Read: one kernel per chunk over `BLOCK_C=16/32 × N=128 × d_k=64`, threshold softmax, age+temporal slot bias, `W@M` (+`W@K`), surprise, fused Triton backward for `dQ`/time-score (2.1× per-chunk fwd+bwd, exact fp32). Write: two Triton kernels — augmented contraction `Wc^T@[m,k]` + fused decay/clamp/RMS/age/LRU scatter/timestamps under `no_grad` (9.7× per chunk, 966→99 µs at B=8,C=256,N=128; exact to <1.5e-6). Gate/b: fused elementwise kernel from `coactivate_gate_fast` + `temporal_score_fast` (4.8e-7). Ensure differentiable-write variant if P1.2 BPTT is enabled. | Forward/backward equivalence to reference memory `<=1e-5` fp32; combined with P0.1/P0.2 launcher target ~30k → ~800–1,500/micro-step, **~1.8–2.6× end-to-end at B=8** (35–55k tok/s), GPU util ~65–85%; add CUDA graph/compile for ~40–60k tok/s. |
| **P0.4** | **Perf hygiene, CUDA graph & config knobs** | `train.py`, `models/eigrn.py` | `--aux-weight 0` fast path; reset/report sparsity correctly; evaluate chunk_size tradeoff with memory semantics fixed (C=512/1024 reduce loop iterations 2–4×; current profile `C=1024` gives 95ms vs 281ms but semantics differ—pair with P1 decay/time fixes, not just speed); ensure `torch.compile`/CUDA graphs fullgraph custom ops registered and capture static micro-step (sibling `perf_kernels.md` §2.5); autotune scan/memory blocks; bf16/fp32 boundary policy (keep scan/RMS/softmax in fp32 like reference; GEMMs bf16). | Throughput baseline/target: `B=8,T=1024` ~22k tok/s → ~35–55k after fused kernels, ~40–60k with CUDA graph; GPU util ~65–85%; check memory <11 GB; verify no graph breaks; log kernel count per step (~1k). |

### P1 — Semantic fixes that make memory actually learn and survive long context (accuracy + enables further speed)

| # | Action | Specifics | Expected effect / risk |
|---|---|---|---|
| **P1.1** | **Token-invariant decay + timestamps** | Replace `gC=gamma**C` with explicit token decay `exp(-C/τ)` (try τ=256/1024/4096 tokens) or age-based decay; make timestamps/temporal clock token-position based within each forward (reset/relative counter); unify train/prefill/step semantics; verify train==decode memory trajectories (add m5 prefill-vs-step test with small C and tokenized chunks). | Required for >1-chunk recall; likely restores/major gain in MQAR@8k & needle; requires retraining from scratch or fine-tune; watch gradient/dynamics with longer-lived masks. |
| **P1.2** | **Trainable episodic writes (truncated BPTT / key tie / beta)** | Add config `memory_detach: bool`; default True for inference; training experiment False with checkpointed state snapshots (state ~64 KB/layer/chunk; or detach every k chunks). This activates `W_k` gradients through subsequent reads; test `W_k` grad nonzero, checkpoint key distribution moves. Alternatively/cheapest: `W_k` tied to `W_q` or key_align aux with nonzero weight. Make `W_beta` live or remove under coactivate; define actual gate sparsity. | Accuracy: should improve LM ppl/recall; potential training instability/overfitting of memory; cost: additional backward through S state steps (small state but W/P intermediates; checkpoint per chunk). Measure memory/latency; keep optional. |
| **P1.3** | **Calibrate surprise / threshold / gate / fallback** | Zero-read fallback instead of uniform; top-r=4 or quantile/relative threshold (keep ~4–8 slots); surprise/conf computed on selected slots or normalized (avoid conf≈0.07); recalibrate write_threshold/read_threshold; reconsider `tau=0.5` and gel gate; define `P_mem` gate normalization so memory path active > few %. | Accuracy: turns memory path from forward no-op into active residual; likely large ppl/recall gain; risk of destabilizing routing/sparsity; run ablation grid on m5 flags from m2 and compare MQAR@8k/needle/val bpb. Speed neutral/slightly better if fewer slots kept. |
| **P1.4** | **Aux/stats & gradient graph cleanup** | Drop unused cos/conf/p_soft/m_eff allocations when aux_weight=0/eval/decode; fix `sparsity` metric; reduce stats concatenations chunkwise. | Launch/memory reduction (part of P0/P1 overlap); no accuracy effect. |

### P2 — Architecture substitutions using SOTA primitives (quality/recall experiments; retrain required)

| # | Substitution | Transfer mapping | Expected speed / accuracy tradeoff |
|---|---|---|---|
| **P2.1** | **GSA / DeltaNet-style trainable slot write** | Keep slot read; replace additive `M+=ηW^T...`, `K+=ηW^T K_in` with delta-rule residual `K += η W^T (K_in - W K)` / gated slot update (`α,β`); use WY/chunkwise formulation for parallel chunks and fused recurrent decode; optionally alternate exact-LRU slot sub-bank + soft slots. | Speed: comparable or faster if dense chunkwise update replaces per-chunk scattered LRU; fully trainable (joint with P1.2); accuracy: potential recall separation/ppl gain, risk losing exact one-shot LRU recall. Validate MQAR@8k/needle before adopting; keep exact mode behind flag. |
| **P2.2** | **Matrix-state recurrence (Gated DeltaNet / Mamba-2 SSD / RWKV-7 / HGRN2)** | Replace diagonal `h_t=A_t h_{t-1}+(1-A_t)u_t` with rank-`d_state` state recurrence; use FLA/Mamba2 chunkwise kernels (`chunk_state`, `state_passing`, `chunk_scan_combined` / `chunk_gated_delta_rule`) to get dense tensor-core GEMMs and in-model associative recall; can absorb some episodic recall or augment bank. | Speed: per-layer FLOPs increase (state GEMMs) but utilization improves; may allow reducing `N` or memory updates; on RTX 5070 Ti likely comparable or slower per layer than optimized scalar scan, unless replacing the whole memory loop. Accuracy: stronger long-range associative capacity; must retrain and check MQAR/ppl. Run as separate model variant, not a drop-in kernel swap. |
| **P2.3** | **xLSTM/mLSTM-style stabilized dense memory** | Replace slot bank with normalized matrix memory `C_t=f_t C_{t-1}+k_t v_t^T`, chunkwise kernels; or steal stabilizer/normalizer into slot update to prevent decay/saturation. | Speed: dense GEMM-friendly; no hard LRU/eviction; accuracy unpredictable—likely good LM ppl but may weaken explicit recall; use as ablation/auxiliary memory. |
| **P2.4** | **Local sliding-window attention hybrid / token shift** | Add FlashAttention/SDPA sliding-window layer every 4–6 EIGRN layers (`W=256/512`), or RWKV token-shift/depthwise causal conv; no change to recurrence/scan. | Speed: attention layer O(TW) modest (~5–15% compute, high GPU utilization); accuracy: likely closes LM-ppl/fluency gap vs transformer; recall remains driven by episodic bank. Retrain; tune layer share. |
| **P2.5** | **Decode fused recurrent kernel** | FLA `fused_recurrent` pattern for `step()`: one Triton kernel per layer fusing read+gate+scan-step+write+LRU; optionally persistent across layers? Keep projections cuBLAS GEMV; token-shift if added. | Decode speed: expected 5–10× (17.9 → 100+ tok/s), exact if train/decode semantics unified; low accuracy risk; implement after P0/P1 semantics settle. |
| **P2.6** | **Hierarchical slow memory / compressed retrieval** | Sibling `HIERARCHICAL_MEMORY_DESIGN.md`; use chunkwise state-passing/GSA kernels for large slow slot bank; sparse FlashAttention read for `N=512–2048` (tiled online softmax). | Extends horizon; adds state/compute; do after fast memory works well. |

### Recommended staging / decision gates

1. **Stage A (P0.1 + P0.2):** ship exact scan + exact block cleanup; pass all equivalence tests; benchmark `B=2,T=1024` and `B=8,T=1024`; expect ≥2× block / 1.5–2× full model with zero quality change. This alone makes m5 memory path measurable.
2. **Stage B (P0.3 + P0.4):** wire fused read/write/gate and projection packs; profile kernel count (<~1k launches/micro-step) and CUDA/CPU ratio; expect **~1.8–2.6× total at B=8** (35–55k tok/s, GPU util ~65–85%), ~40–60k with CUDA graph; tune chunk/block sizes; ensure `aux_weight=0` skips aux graph.
3. **Stage C (P1.1–P1.4):** fix decay/time/fallback/confidence/write training; run matched retraining from scratch or short fine-tune; compare val ppl/bpb, MQAR@256/1024/8192, needle, varbind against m5 baseline and m0; accept changes that do not regress recall advantage. This is where the human-memory claim becomes real.
4. **Stage D (P2 ablations):** P2.1 GSA/DeltaNet slot writes; P2.4 local attention/token-shift; P2.2 matrix state only if P2.1/P2.4 insufficient for ppl/recall or to simplify memory; P2.5 decode; each behind config flags and evaluated with the same protocol.

---

## 5. Micro-Benchmarks Run (Locked GPU)

Environment: NVIDIA RTX 5070 Ti (16 GB), PyTorch `2.15.0+cu132`, Triton `3.9.0`,
CUDA available; all runs under `stage9/tools/gpu_lock.py run --min-free-gib 6`.
Prototype: `stage9/ideas/perf_sota_transfer_proto.py`.

Commands:

```bash
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python \
  stage9/ideas/perf_sota_transfer_proto.py --selftest --device cuda

python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python \
  stage9/ideas/perf_sota_transfer_proto.py --bench-scan --B 2 --T 1024 --chunk 256

python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python \
  stage9/ideas/perf_sota_transfer_proto.py --bench-memory --B 2 --T 2048 --chunk 256

python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python \
  stage9/ideas/perf_sota_transfer_proto.py --bench-full --B 2 --T 1024
```

### 5.1 Scan primitive (`B=2, T=1024, D=768`, fp32, fwd+bwd, median ms)

| path | median fwd+bwd | speedup vs per-chunk | max abs diff y / grad vs ref |
|---|---:|---:|---|
| current EIGRN pattern: `S=4` calls `fused_scan` (Triton fwd + PyTorch Hillis–Steele bwd) | 2.92 ms | 1.00× | baseline (grads match to 1.9e-6) |
| one full-sequence `stage9.fused_scan` (Triton fwd + PyTorch bwd) | 1.06 ms | 2.74× | 0 / 0 (reference) |
| our `chunked_scan` Triton C=64 (3-kernel fwd + reverse 3-kernel bwd) | 0.41 ms | 7.04× | 4.8e-7 / 3.8e-6 |
| our `chunked_scan` Triton C=128 | 0.36 ms | **8.10×** | 4.8e-7 / 3.8e-6 |

Equivalent throughput (recurrence alone): 0.70M → 5.68M tokens/s at this
shape/B; the scan is no longer a bottleneck after this change. At `B=1`/long
`T` the chunk-parallel grid (`B*S*D/blk`) gives much higher occupancy than the
current 24-program grid. **Complementary result:** sibling
`perf_kernels_proto.py` (`fused_scan_triton`) implements a single-launch
persistent-tile scan with Triton backward and measures **33.3×** at
`B=8,T=1024,D=768` (8.3 ms → 0.2 ms); that is the best default for
larger batch/shorter sequence, while the two-level chunk-parallel kernel here
is the better dispatch when `B` is small and `T`/`S` large (or can be reduced
to a persistent single-launch tile-parallel design as noted in `perf_kernels.md`).
Both are exact (<4e-6) and hoisting the scan out of the chunk loop is the
prerequisite for either.

### 5.2 Exact hoisted/vectorized m5 block (`B=2, T=2048, C=256`, fp32, fwd+bwd)

Reference is current `EIGRNBlock.forward` (all m5 flags active, so
`can_fuse=False` path); `opt` is `_opt_block_forward` in the prototype (same
weights/memory init, exact math, scan hoisted globally, duplicate read removed,
update merged/vectorized, gates folded, chunked scan).

| variant | median fwd+bwd | speedup | `max|dy|` / `max|dgx|` |
|---|---:|---:|---|
| reference block (m5 flags) | 29.68 ms | 1.00× | baseline |
| opt block (`chunked_scan` C=64), aux=True | **14.03 ms** | **2.12×** | 7.15e-7 / 2.86e-6 |
| opt block (`chunked_scan`), aux=False (skip K_matched/cos) | **12.92 ms** | **2.29×** | (same y; aux skipped) |
| opt block (`stage9.fused_scan` full-seq) | 15.40 ms | 1.93× | 7.15e-7 / 2.65e-6 |

Residual ~13 ms at this shape is mostly projections + SwiGLU FFN + remaining
PyTorch memory-loop dispatch; the fused Triton read/write kernels (P0.3) and
packed GEMMs (P0.2) target that remainder.

### 5.3 Full m5 model (16 layers, fp32, fwd+CE+bwd)

| shape | reference | opt block monkeypatched | speedup |
|---|---:|---:|---:|
| `B=1, T=1024` | 224.9 ms / 4,553 tok/s | 121.6 ms / 8,420 tok/s | **1.85×** |
| `B=2, T=1024` (seeded) | 247.2 ms / 8,285 tok/s | 158.5 ms / 12,925 tok/s | **1.56×** (`loss diff = 0.000e+00`) |

A prior unseeded `B=2` run gave 243.7 → 158.0 ms (**1.54×**); the two runs show
normal noise. Run-to-run and instrumentation differences vs cross-agent profile
are expected (cross-agent reports baseline `B=2,T=1024` bf16 autocast at
280.8 ms / 7,294 tok/s; same order, and larger launch overhead when CUPTI
profiling is active). The `B=1` gain is larger because launch overhead
dominates more at small batch; projection/FFN/head are untouched by this
prototype. With the deterministic seed (`torch.manual_seed(12345)` before each
forward) the full-model CE loss difference is exactly 0, confirming that the
hoisted scan/vectorized memory rewrite is numerically equivalent; without a
seed, `init_state` samples fresh random slot keys on every forward, which
explains nonzero scalar loss differences between otherwise identical paths.

### 5.4 Cross-agent profile facts used as targets (`profile_m5_output.txt`, `perf_architecture_training.md`)

- `B=2,T=1024` bf16 autocast fwd+CE+bwd: m5 baseline 280.8 ms (7,294 tok/s),
  `m5_no_memory` 87.8 ms (23,337 tok/s), `m5 C=64` 1009.9 ms (2,028 tok/s),
  `m5 C=512` 156.7 ms (13,067 tok/s), `m5 C=1024` 95.4 ms (21,471 tok/s),
  `m2_like_fused` 198.8 ms (10,303 tok/s). Note C=64 is far slower due to 4×
  more chunk-loop launches (and README/docstring wrongly says C=64).
- Profiler top: 32,176 `cudaLaunchKernel` calls (83.4 ms CPU), `_FusedScanFunctionBackward`
  64 calls / 71.4 ms CPU / 17.9 ms CUDA, `aten::mul` 5,293 calls / 14.2 ms CUDA,
  `aten::copy_` 7,783 calls / 11.1 ms CUDA, `aten::cat` 2,192 calls / 9.4 ms CUDA,
  `aten::bmm` 640 calls / 2.1 ms CUDA; `Self CPU total 436 ms` vs
  `Self CUDA total 107 ms` (profiler overhead included).
- Gradient reachability: `W_k` grad `None`; `W_beta` CE grad 0; aux weight 0
  leaves dead graph; checkpoint `W_k`/`W_beta` stay init-like.
- Memory runtime stats (real m5 checkpoint, B=1,T=1024): `read_kept_frac=0.429`,
  `W_entropy=3.169`, `W_max=0.152`, `surprise=0.930`, `conf=0.0697`,
  `P_mem_mean=0.072`, `ctrl_Pmem_active=0.00073`, `written_frac=1.0`,
  `gamma**C=1.98e-6`, final active slots L0/L7/L15 = 6/35/7.

### 5.5 Kernel/fusion agent validated prototypes (sibling; port as P0.3)

From `perf_kernels.md` / `perf_kernels_proto.py` (locked GPU, exact fp32 tests):

| primitive | measured speedup | details / role relative to this plan |
|---|---:|---|
| fused m5 read (`fused_read_m5`) | **2.1×** per-chunk fwd+bwd | one kernel: logits + age/temporal bias + threshold softmax + surprise, fused backward `dQ`/time-score; exact to ~6e-8; combine with our duplicate-read removal for larger model-level win |
| fused m5 write (`fused_write_m5`) | **9.7×** per chunk (966→99 µs at B=8,C=256,N=128,dk=G=64) | two Triton kernels: augmented `W^T@[m,k]` contraction + fused decay/clamp/RMSNorm/LRU scatter/timestamps under `no_grad`; exact to <1.5e-6 |
| fused scan (`fused_scan_triton`) | **33.3×** (`8.3→0.2 ms` at B=8,T=1024,D=768 fwd+bwd) | single-launch persistent-tile Triton fwd + reverse-suffix Triton bwd; complementary to our chunk-parallel scan (better for B≥4/shorter T; see §5.1) |
| temporal_score_fast / coactivate_gate_fast | exact (~4.8e-7) | removes K=1 MLP dispatch and 3× `(B,C,D)` repeat masks; matches our folded-factor rewrite |
| expected end-to-end | **~1.8–2.6×** at B=8, ~35–55k tok/s; GPU util ~65–85% | launcher count ~30k → ~800–1,500; with CUDA graph capture target ~40–60k tok/s |

The fusion agent's expected range reconciles with our measured 1.5–2.1× at
smaller batch (where hoisting/cleanup alone already helps, but GEMMs/FFN/head
still dominate the remaining time): at B=8, CPU dispatch is a larger fraction
and the fused kernels change the ratio more. Do **not** multiply the per-chunk
micro-speedups; they overlap with hoisting/duplicate-read removal and differ in
baseline shape/precision. The implementation sequence is still P0.1 (hoist +
scan) → P0.2 (block cleanup/GEMMs) → P0.3 (port validated fused read/write/gate,
preferring the single-launch scan where occupancy is better) → CUDA graph /
compile P0.4.

**Interpretation:** P0.1/P0.2 alone already cut full-model time ~1.5–1.9×; the
remaining ~69% memory path is dominated by ~30k launches, so P0.3 (fused read/
write/gate + packed GEMMs + aux skip) is the lever to approach the 87.8 ms
no-memory floor and the ~51k tok/s m0 training target. P1 fixes are orthogonal:
they change what the memory computes (and should make it useful), not just how
fast it runs.

---

## 6. Accuracy / Recall Preservation Plan (What Must Be Monitored)

The baseline recall advantage (m5 MQAR@8k 35.4%, m2@8k 40.0% vs m0 5.1%) comes
from content-addressed slot retrieval and sparse routing, not from the scalar
recurrence. Any speedup that preserves the exact forward/grad (P0) is
recall-neutral by construction. Any P1/P2 semantic change must be judged with:

- **LM quality:** fixed evaluator (`block=512`, `n_windows=16` or one agreed
  protocol; the train-log `block=1024` mismatch explains 1.319 vs 1.348 bpb),
  val ppl/bpb, train log at matched tokens (note baseline is 131M tokens at 2k
  steps, not 327M).
- **Recall:** MQAR@256/1024/8192 with multi-query curriculum, needle, variable
  binding; report fine-tune steps and chance. MQAR@8k is the key guardrail.
- **Forward/backward equivalence tests:** reference vs optimized block for m5
  flags on CPU/GPU; prefill(C=256) vs step loop (new test for m5 semantics after
  P1); gradient reachability tests for `W_k`/`W_beta`/`phi`/`W_c`.
- **Throughput/occupancy:** fwd+bwd tok/s at B=1/2/8, T=1024/8192; peak VRAM;
  kernel launches per micro-step; CPU vs CUDA time via profiler.
- **Ablations:** `use_memory=False`, each m5 flag toggled individually from m2,
  `aux_weight=0` fast path vs enabled, dense gates, fixed decay/fallback, etc.,
  using sibling `ablation_configs.yaml` as starting point.

Expected accuracy directions:

| Change | Expected accuracy tradeoff |
|---|---|
| P0 exact scan/block/fused kernels | None (fp32 diff ~1e-6; bf16 within normal autocast tolerance) |
| P1.1 decay/timestamps token-invariant | Should improve long-context recall/ppl; retrain required; watch memory interference |
| P1.2 trainable writes/BPTT | Should improve memory utilization/ppl/recall; risk training instability/gradient through long state; checkpoint/truncate if needed |
| P1.3 threshold/surprise/gate calibration | Removes forward no-op; likely ppl/recall gain; choose sparse settings with ablation; risk changing sparsity/routing balance |
| P2.1 GSA/delta-rule writes | Potential recall/interference improvement or regression; fully differentiable; must preserve hard-LRU option/comparison |
| P2.2 matrix-state recurrence | Stronger associative capacity; extra FLOPs; retrain from scratch; uncertain vs explicit-slot recall advantage |
| P2.4 local attention/token-shift | Likely ppl/fluency gain; modest cost; recall maintained by bank |
| P2.5 fused decode | Accuracy-neutral if semantics unified; improves decode tok/s |

---

## 7. Practical Kernel/Implementation Notes

- **Precision:** keep scan/cumsum, RMSNorm, softmax/logsumexp, and memory age/
  temporal scores in fp32 internally (matching current reference checks); use
  bf16 for GEMMs/FFN under autocast. Triton `tl.dot` defaults to TF32 for fp32;
  pass `input_precision="ieee"` when matching PyTorch fp32 read logits
  (existing `fused_memory.py` does this).
- **Top-k tie semantics:** `W = softmax(masked logits >= kth)` with `>=` can
  keep more than `top_r` on ties; use explicit top-r indices/gather in fused
  kernel if exact sparsity count matters.
- **Autograd:** custom `torch.autograd.Function` for scan and read; save only
  needed buffers (`H` fp32 for scan backward or recompute; `K`/`rowmax`/`sumexp`
  for read). Register as `torch.library.custom_op` or `allow_in_graph` if
  `torch.compile(fullgraph=True)` is used; current tests import an old path
  (`stage9.models.stage9`) and should be run/verified against the actual package.
- **Memory layout:** keep `keys (B,N,d_k)`, `masks (B,N,G)`, `ages (B,N)`,
  `timestamps (B,N)` contiguous; batch-first; `N=128` all in one tile. For
  multi-slot eviction always use flattened `(B*k)` indices; never loop over
  candidates with `bool(sel.any())` (device sync).
- **Occupancy:** two-level chunk scan grids over `(S,B,Dblocks)`; avoid
  persistent kernels for small B unless fusing across layers/chunks; prefer
  per-chunk fused kernel launches (S=32/layer at 8k is fine) over 32k launches;
  decode uses persistent/fused recurrent per layer.
- **Custom op contracts:** keep exact PyTorch fallback for CPU and for
  correctness tests; add `--disable-fused-*` flags so ablations can isolate
  kernel regressions; add CUDA graph capture option for training once custom
  ops are graph-safe.

---

## 8. References / Starting Points in Repo

- Prototype (this task): `stage9/ideas/perf_sota_transfer_proto.py`
  (`chunked_scan`, `_opt_block_forward`, `_opt_update_memory`, selftests,
  benchmarks).
- Sibling prototypes/docs: `stage9/ideas/perf_kernels_proto.py` and
  `perf_kernels.md` (`fused_read_m5` 2.1×, `fused_write_m5` 9.7×,
  `fused_scan_triton` 33.3×, `temporal_score_fast`, `coactivate_gate_fast`,
  launch/CUDA-graph analysis), `stage9/ideas/perf_parallel_matmul_proto.py`
  (`fast_block_forward` with packed GEMMs), `stage9/ideas/math_simplification.md`
  (exact identities), `stage9/ideas/perf_architecture_training.md`
  (profile/quality audit), `stage9/ideas/profile_m5_output.txt`.
- Kernel/architecture references (for engineers implementing or importing
  formulas): Mamba-2 SSD (Dao & Gu, ICML 2024; `state-spaces/mamba` Triton
  `ssd_*` kernels); Gated DeltaNet / DeltaNet (Yang et al. 2024; FLA
  `chunk_gated_delta_rule`, `prepare_wy_repr`, `fused_recurrent_gated_delta_rule`);
  RWKV-6/7 (Peng et al. 2024/2025; FLA `chunk_rwkv6`, `fused_recurrent_rwkv6`);
  HGRN2 (Qin et al. 2024; FLA chunk kernels); GLA/RetNet/FLA (Yang et al. 2024;
  `fla` library chunk state/output + fused recurrent kernels); xLSTM (Beck et
  al. 2024; NX-AI `xlstm` `mlstm_chunkwise`); Gated Slot Attention (Zhang et al.
  2024; chunkwise slot kernels/hybrid GSA); FlashAttention-2/3 (Dao 2023/2024);
  hybrid attention-recurrent models (Jamba, Zamba, Bamba, Nemotron-H, Qwen3-Next
  Gated Attention).
