# EIGRN-Human (m5): Parallelization, Matmul & Launch Restructuring

**Scope**: `stage9/src/stage9/models/eigrn.py`, `layers/episodic_memory.py`, `ops/*.py`,
`train.py`.  No shared source was modified.  Prototype and equivalence checks:
`stage9/ideas/perf_parallel_matmul_proto.py`.

**Bottom line**: m5 is not FLOP-bound in the memory path — the memory matmuls are
`~0.5%` of total FLOPs — but it is **launch / serialization bound** in the
per-chunk Python loop, and wastes substantial work inside that loop (duplicate
read, dead autograd through detached writes, repeated 12× gate expansions,
unbatched scatters, pure-PyTorch scan backward).  Reordering/fusing those pieces
gives **1.9×** on a 1-layer block micro-benchmark at the real `chunk_size=256`
(with bf16 autocast), **3.1×** if `chunk_size=1024` is allowed, while preserving
m5 semantics exactly in fp32 (CPU worst grad err `7.6e-6`; GPU max output err
`4.8e-7`, max grad err `3.8e-6`).  A second phase of three small Triton kernels
(fused flash-memory read, fused gate/controller, fused no-grad update) plus
CUDA graphs / `torch.compile` can plausibly cut the memory-path launch count by
another ~5-10× and approach the no-memory / transformer-level ceiling.

---

## 1. Measured baseline and bottleneck model

### 1.1 Actual configuration

`config.py` does **not** override `chunk_size`, so `EIGRNConfig.chunk_size=256`
is the real m5 default (the README/docstring saying `C=64` is stale; cross-agent
confirmed actual m5 uses 256).  At `d_model=768, g_blocks=64, d_k=64,
n_slots=128, top_r=4, n_layers=16, ffn_mult=4` (`ffn_dim=3072`), plus all m5
flags (`temporal_memory`, `read_threshold=0.5`, `write_topk=3`,
`write_threshold=0.3`, `coactivate=True`), `can_fuse` is **False** (because the
extensions are active), so every chunk runs the pure-PyTorch reference path.

Cross-agent locked profile of full m5 (`B=2, T=1024`):
- fwd+bwd **280.8 ms**, **7,294 tok/s**; no-memory ablation 87.8 ms / 23,337 tok/s
  → **memory path ≈69% of micro-step**.
- **32,176 kernel launches** (~2,011 per layer) with CPU 436 ms vs CUDA 107 ms
  → **CPU launch/dispatch bound**.
- Also noted: `gamma**256 ≈ 2.1e-6` wipes stored masks every chunk; threshold read
  keeps ~55/128 slots (43% dense); memory gates active ~0.07% blocks; `W_k`
  zero-grad; `W_beta` dead under `coactivate` when `aux_weight=0`.

### 1.2 FLOP accounting (why “make memory one big GEMM” alone is not enough)

Per token, per layer, forward FLOPs (`2·m·n·k` convention):

| op | forward FLOPs / token | share |
|---|---:|---:|
| 6 input projections (`W_u,W_a`: D×D; `W_q,W_k`: D×d_k; `W_c,W_beta`: D×G) | `2·768·(2·768+2·64+2·64) = 2.753 M` | 16.3% |
| FFN (SwiGLU 768→3072→768) | `2·(2·768·3072 + 3072·768) = 14.16 M` | 83.7% |
| **total dense projections / token** | **16.91 M / token** | 100% |
| memory read logits `q K^T` | `2·128·64 = 16,384` | 0.10% |
| read values `W [M, K]` (P_mem + K_matched) | `2·128·(64+64) = 32,768` | 0.19% |
| write reinforcement `W^T [m, k]` | `2·128·(64+64) = 32,768` | 0.19% |
| **all memory matmuls / token** | **~82 K / token** | **0.48%** |

Fwd+bwd ≈ 3× forward ≈ `50.7 M FLOPs/token`.  A `B=4, T=1024` 1-layer block is
`~69.3 GFLOP` forward, `~208 GFLOP` fwd+bwd.  Measured prototype times:
baseline `17.9 ms` → ~11.6 TFLOPS effective; fast `9.43 ms` → ~22 TFLOPS
effective — still far below tensor-core capability because of **launch count
(~2,186 kernels for one layer fwd+bwd at C=256)** and small-elementwise ops,
not matmul FLOPs.  Temporal MLP (`phi: 1→16→1`), top-k/threshold, decay, LRU
scatter and mask broadcast are byte/small-tensor ops with launch-sized cost.

### 1.3 Per-layer kernel-launch profile (`B=4, T=1024, C=256, autocast bf16`)

| metric | baseline m5 block | prototype (pre-fused-Triton) |
|---|---:|---:|
| forward CUDA kernels | 1,140 | 564 (2.02× fewer) |
| forward+backward CUDA kernels | 2,186 | 1,113 before fast-scan patch (~1,000 after) |
| CPU profiler events (fwd+bwd) | 13,581 | 6,479 |
| wall fwd / bwd | 9.87 / 7.07 ms | 5.51 / 5.91 ms (before fast scan) |
| wall fwd+bwd (bf16 autocast) | ~17.5–17.9 ms | **9.43 ms** (with Triton-backward scan) |

Representative eager op counts in baseline/forward: 322 `aten::mul`, 156 `add`,
137 `cat`, 484 `copy_` (many autocast casts), 90 `div`, 62 `sum`, 47 `mm`,
40 `bmm` per layer.  In the prototype after fusion, the remaining big cost is
still the per-chunk memory chain (~140 eager kernels/chunk forward: ~30 read +
~20 gate/controller + ~55 write/novelty/casts; see §3.2).

---

## 2. Question 1 — chunk independence / blockwise or triangular solve

### 2.1 The hidden recurrence is already separable — and independent of memory

The gated recurrence is **elementwise diagonal** per channel:

```
h_t = a_t ⊙ h_{t-1} + b_t,        a_t, b_t, h_t ∈ R^B×D
```

Its associative operator is `(a2,b2)∘(a1,b1) = (a2⊙a1, a2⊙b1 + b2)`.
Chunk `s` (length C) composes to a chunk operator `(P_s, Q_s)` where
`P_s = ∏_{t∈s} a_t` (elementwise) and `Q_s` is the chunk-end bias from an
intra-chunk scan.  Carry between chunks is `h_s = P_s⊙h_{s-1} + Q_s`, and the
intra-chunk output is `H_s[t] = A_pref_s[t]⊙h_{s-1} + B_pref_s[t]`.

Crucially, in `eigrn.py` **the memory read/write chain never reads `h`**:
- `Q, K_in, P_tok, beta, U, A` depend only on `z = norm1(x)`.
- memory read depends only on `mem` state and `Q`.
- gate/controller depends on `P_mem/P_tok/beta/surprise`, not `h`.
- memory update depends on `W, surprise, K_in, write_mask, mem`; not `h`.

Only `H_s` is carried into the next chunk and finally added to the residual.
Therefore **h-scan chunks are fully independent given `b_t`**; the only true
serial dependency is the nonlinear memory-state chain.  Restructure:
1. Projections over all T (already global).
2. Run the chunk loop only to advance memory and collect `b_s` for all chunks
   (plus stats).  The loop no longer carries `h` or performs a scan.
3. After the loop, do **one global scan** over `(B,T,D)` with `h0` (or a
   two-level/batched scan).  This is mathematically identical: the associative
   composition is independent of partitioning.  In the prototype, baseline
   `fused_scan` per chunk (`S` forward launches + `S` backward scans) becomes
   1 Triton forward launch + Triton backward scans for the whole sequence.
   Measured effect at C=256: **11.4 → 9.43 ms** (~20% on the block) mostly
   because `fused_scan.py`'s backward currently falls back to pure-PyTorch
   Hillis-Steele (two scans × `ceil(log2 T)` iterations × several elementwise
   kernels ≈ 100+ launches per layer!).  Replacing backward with the existing
   Triton `_scan_forward` (recompute forward + reverse scan via flipped inputs)
   cuts that to ~2 Triton kernels + a few flips/cats.

### 2.2 Could a blockwise/triangular solve use GEMMs/tensor cores?

For the linear recurrence, the full sequence relation is
`H = L b + (diag(A_pref) h0)` where `L` is `T×T` lower-triangular with
`L_{t,k} = ∏_{j=k+1}^{t} a_j`.  A dense triangular solve / `L @ b` costs
`O(T² D)` (at T=8192, D=768 that is 50× the projection FLOPs) and `L` cannot
even be materialised; also `a_t∈(0,1)` so products underflow quickly.  Chunk
block operators:
- `P_s` over C=256 tokens with `a≈sigmoid(·)~0.5` has `P_s ~ 0.5^256 ≈ 8.6e-78`
  (below fp32 normal/subnormal range → underflows to 0).  Even C=64 gives
  `~5e-20`; chunk-level cumulative products are numerically fragile unless
  done in log-space or segment-local.  The prototype's global Triton scan avoids
  divisions/products across whole chunks (it uses exact associative combine,
  identity-seeded tiles).  For a two-level approach, keep `(a_t,b_t)` per token
  and only use chunk summaries `(P_s,Q_s)` for the carry; do **not** form
  `P_s` if it underflows unless `a` is learned close to 1; alternatively use
  log-space prefix sums of `log a_t` (division-free? subtraction in log space)
  with clamping.
- Since the recurrence is diagonal (one scalar state per channel, not a D×D
  matrix state), there is **no chunkwise matrix-multiply / dual form** to
  express as a large GEMM.  A dense block solve adds FLOPs and serialization;
  a single Triton scan is the right primitive.
- Pipelining: since `b_s` for chunk `s` is available as soon as memory chunk `s`
  finishes, the scan for chunk `s` can be launched asynchronously on a second
  stream while the memory chain computes chunk `s+1` (or a single persistent
  kernel can fuse the memory chain + scan).  At 1 launch per chunk vs one global
  launch the win is small, but overlap is free if a persistent memory kernel is
  built.

### 2.3 Memory recurrence: not associatively parallelizable

Read threshold/top-k softmax, `gamma^C` decay, clamp, LRU eviction and novelty
top-k make the memory chain nonlinear and history-dependent; exact chunk
parallelism (speculative execution then repair) is not worthwhile at N=128,
G=64 (the entire memory state is `B·(N·(d_k+G)+2N)` ≈ 5·(128·128+256) = 83K
floats = 332 KB per layer).  The practical strategy is:
- keep the chain sequential **inside one fused kernel** (or a few kernels) per
  chunk, not ~100 eager ops;
- run projections/FFN globally over T (already done);
- increase chunk size C (see §4) to shorten the sequential chain;
- batch across B (already) and overlap batch micro-splits across layers (§4.2).

### 2.4 Prototype API / pseudocode

```python
# collect b over chunks (memory chain only), then ONE scan per layer
b_parts = []
for s in range(S):
    c0, c1 = s * C, min((s+1) * C, T)
    W, P_mem, K_match, surprise = fused_read(...)   # chunk s read
    P_s = beta*c Pt_s + (1-beta_s)*P_mem
    g_blk = ste(Pt_s) + gain * ste(P_mem)           # (B,Cs,G), no D expansion
    b_s = ((1 - A_s).view(B,c1-c0,G,bs) * g_blk.unsqueeze(-1)
           * U_s.view(B,c1-c0,G,bs)).reshape(B,c1-c0,D)
    b_parts.append(b_s)
    mem = fused_update_nograd(...)                  # detached carry
H = fast_fused_scan(A_full, torch.cat(b_parts, 1), h0)  # 1 fwd + ~2 Triton bwd scans
```

---

## 3. Question 2 — m5 memory read/write and thresholded top-k as batched dense ops

### 3.1 Immediate exact fixes (implemented in prototype)

1. **Duplicate read elimination.**  In reference path lines 392–393:
   `logits_s = self.memory._read_raw(Q_s, mem)` is computed, then
   `self.memory.read_chunk(Q_s, mem)` calls `_read_raw` **again** internally
   (plus temporal MLP, threshold/top-r mask, softmax) before returning `W,P_mem`.
   Compute `logits_s` once and derive `W = top_r_weights(logits_s)`,
   `surprise = bank.surprise(logits_s)` directly.  Saves one (B,C,N) read GEMM
   plus full temporal/threshold/softmax sequence per chunk.  Numerically identical.
2. **Fuse read outputs.**  `P_mem = W @ M` and `K_matched = W @ K_read` share
   `W`; stack `V = cat([M, K_read], -1)` of shape `(B,N,G+d_k)` and do one
   `torch.matmul(W, V)` → `(B,C,G+d_k)`; split.  2 GEMMs → 1.
3. **Fuse write reinforcement.**  `dM = W^T (m_eff*reinforce)` and
   `dK = W^T (k_in*reinforce)` share `W^T`; stack
   `Vupd = cat([m_eff*reinforce, k_in*reinforce], -1)` and one
   `torch.matmul(W.transpose(1,2), Vupd)` → `(B,N,G+d_k)`. 2 GEMMs → 1.
4. **No-grad write.**  `update_chunk` computes `dM,dK,M_upd,K_upd,clamp,rms,
   scatters` from `W,k_in,write_mask` that all require grad, builds autograd
   graph nodes/saved tensors, and then line 506 immediately does `mem.detach()`
   (and `fused_read_update` detaches new_state).  Wrap the entire update in
   `torch.no_grad()` using detached inputs.  Exact same outputs and parameter
   gradients (the update path has no loss path), removes dead graph allocations
   and backward metadata.  Validation confirms.
5. **Vectorize novelty insertion across `write_topk=3`.**  Baseline loops
   `for j in range(n_cand)` doing 4 `index_put`s and gathers/clones per
   candidate (12 scatters).  Flatten `(b_idx, cand_idx, evict)` to `B*n_cand`,
   gather candidate keys/values once, and do a single flat `index_put` for
   `cat([keys, masks], -1)` and one each for ages/timestamps (timestamps exist
   for `temporal_memory=True`).  Oldest slots from `topk` are distinct per batch
   row, so sequential vs flat scatter are identical; keep PyTorch `topk`
   ordering for exact tie behavior.  No host sync either way.
6. **Fold temporal age/phi math.**  `phi(dt)` is evaluated on `(B,1,N)` per
   chunk (tiny) but costs ~10–14 eager kernels (sub/clamps/log1p/2×Linear/GELU/
   tanh/broadcast).  Compute `dt`/`log1p`/phi inside the fused read kernel, or
   keep it in one fused Triton elementwise kernel; also cache `age_penalty =
   lambda_age * ages` once per chunk (already cheap).  Note `phi` params need
   gradients in training.

### 3.2 Dense vs block-sparse representation

- `N=128, G=64, d_k=64`: the entire per-chunk read weight matrix `W` is only
  `B·C·N = 5·256·128 = 160K` elements (320 KB bf16).  Even though
  `read_threshold=0.5` keeps only ~55/128 slots (~43% dense) and `top_r=4`
  would be 3% sparse, the memory matmul FLOPs are <0.5% of the model.  Dense
  batched GEMMs (or a dense flash-style kernel) are strictly preferable to
  sparse gather/scatter/block-sparse formats; no block-sparse machinery is
  worthwhile for N=128.  For the optional `top_r=4` (non-m5) path, one could
  gather 4 slots per query and use `(B,C,4) @ (B,4,G+d_k)` after softmax, but
  the read outputs still need full `surprise` over all slots and the savings
  are negligible.
- Thresholded read can be fused as a **masked softmax epilogue** rather than
  materialising `-inf`/`isfinite`/fallback tensors:
  - `mask = score >= threshold`;
  - `any_on = mask.any(-1)`;
  - if `any_on`: `W = softmax(where(mask, score, -inf))`
  - else: `W = 1/N` (uniform, **no grad** through score in that row — matching
    the reference `torch.where(any_on, masked, 0)` behavior exactly; checked).
  - `surprise = 1 - exp(max(score) - logsumexp(score))` over the **unmasked**
    scores (reference uses raw logits, not masked logits).

### 3.3 Proposed fused Triton read kernel (“flash-memory”)

One launch per chunk replaces ~30–45 eager kernels (forward+backward):

```
fused_memory_read(q, K, M, ages, ts, step_counter, phi, read_threshold,
                  top_r, lambda_age, gamma, inv_sqrt_dk) ->
    W (B,C,N), P_mem (B,C,G), K_matched (B,C,d_k), surprise (B,C)

grid = (B, cdiv(C, BLOCK_C))          # BLOCK_C=32/64; N=128 fits in one tile
load K_tile   (N, d_k)                # bf16 or fp32 in shared memory (~16 KB bf16)
load V_tile   [M | K] (N, G+d_k)      # ~32 KB bf16
for each query tile:
    scores = tl.dot(q_tile, K_tile.T) * inv_sqrt_dk - lambda_age * ages
    if temporal: scores += phi(log1p(clamp(t_step - ts)))   # per-slot, shared across C
    p_full = softmax(scores)          # for surprise (unmasked)
    mask   = scores >= read_threshold # or top_r mask
    any_on = tl.max(mask, axis=1)
    W = softmax(where(mask, scores, -inf)) if any_on else 1/N
    P_mem     = tl.dot(W, M)          # reuse M inside V_tile
    K_matched = tl.dot(W, K)
    surprise  = 1 - tl.exp(max(scores) - logsumexp(scores))
    store W, P_mem, K_matched, surprise
```

- Shared memory: `K` 128×64 + `[M|K]` 128×128 with bf16 ≈ 16 KB + 32 KB = 48 KB,
  fits the ~96 KiB SM budget; `C` tiled so `W` tile stays in registers.
- Backward (custom `autograd.Function`):
  - mask is locally constant (threshold/top-k has zero derivative, as in
    reference `torch.where`), except all-below rows whose uniform output has zero
    grad;
  - `dscore = W*(dW - sum(W*dW))` from `dP_mem @ M^T + dK_matched @ K^T`
    (only selected entries; for `top_r` the support is fixed);
  - `dscore += dsurprise * p_max*(p_full - one_hot(argmax))` if coactivate uses
    `surprise` (m5 does);
  - `dq = (dscore * inv_sqrt_dk) @ K`;
  - temporal `phi` grads: either keep `time_score` computed with PyTorch (tiny
    MLP on `B×N`, only ~4-8 kernels/chunk) and pass it into the fused kernel, or
    implement its tiny 16-hidden MLP backward in the kernel.
- Launch reduction: read path per chunk ~30 fwd + ~35 bwd eager kernels → 1
  forward + 2–4 backward kernels.

### 3.4 Proposed fused no-grad update + scatter

Because the update output is detached, **no backward is needed**; this is the
lowest-risk high-value Triton target:

```
fused_memory_update(K, M, ages, ts, W, m_eff, k_in, surprise, step_counter,
                    gamma, eta, C, eps_hit) -> new state
  # (a) dense kernel (grid over B, N/{BLOCK_N} or per slot):
  #     w_slot = sum_c W[c,n]
  #     reinforce = clamp(1 - surprise, 0, 1)
  #     M_new = clamp(gamma^C * M[n] + eta * sum_c W[c,n]*reinforce[c]*m_eff[c], 0, 1)
  #     K_new = rms_norm(K[n] + eta * sum_c W[c,n]*reinforce[c]*k_in[c])
  #     age_new = 0 if w_slot > eps_hit else age + C
  # (b) novelty: keep torch.topk (surprise, k) and (ages, k) on device (2 kernels)
  #     then ONE gather/scatter kernel writes keys/masks/ages/timestamps for all
  #     B*k candidates (flat indices; or fuse topk into the kernel).
```

Could also compute the dense `W^T Vupd` with cuBLAS bmm and fuse only the
elementwise decay/clamp/rms/hit epilogue, or fold the small GEMM into the kernel
(grid per slot: each program reduces over C=256 for its slot); because N=128,
a per-slot persistent block over `(B,N)` gives 640 programs with trivial work.
Expected per-chunk update: ~35–55 eager kernels → **3–5 launches** (2 topk + 1
dense + 1 scatter).

---

## 4. Question 3 — fuse projections/memory ops, merge coactivate controllers

### 4.1 Packed projection GEMMs (implemented in prototype)

All six projections read the same `z = norm1(x)`:
`W_u: D→D, W_a: D→D, W_q: D→d_k, W_k: D→d_k, W_c: D→G, W_beta: D→G`.
Pack into one `(D, 2D+2d_k+2G) = (768, 1792)` matrix + bias, one
`F.linear(z, W_proj, b_proj)` and `torch.split`.  FFN `w_gate` and `w_up` share
`norm2(y)`: pack into `(D, 2·ffn) = (768, 6144)` and split; `w_down` remains.
Per layer forward linear launches: 9 → **3**; larger N improves tensor-core
utilization.  Prototype also merges `sigmoid` over `[A_log, C_log, beta_log]`
(one kernel) and stacks `[q_raw,k_raw]` to normalize both in one `_rms_norm`
call (must stack along a new dim, **not** concat along feature dim — concat
changes RMS normalization silently; noted bug found/fixed in prototype).

**Optimizer/state-dict caveat (important)**:
- In the baseline, `W_k` receives **zero/no gradient** (`grad is None` because
  its only consumer is the detached memory write), and `W_beta` is dead under
  `coactivate` when `aux_weight=0` (it only enters `stats.p_soft` used by the
  sparse aux loss; `U_tilde` uses `P_tok`/`P_mem` directly).  A packed weight
  GEMM gives explicit zero gradients for those rows instead of `None`; PyTorch
  AdamW skips `None` grads but **applies decoupled weight decay to non-None
  zero grads**, so packing naively would slowly decay `W_k` (and `W_beta`).
  Mitigations: compute `K_in` from a detached/`requires_grad=False` write-only
  slice (or use per-row weight-decay mask / separate parameter group); keep
  `W_beta` only if aux loss is enabled (otherwise its G=64 columns can be
  skipped; m5 auxiliary loss is returned by contract but `--aux-weight=0`
  default ignores it).
- For state-dict compatibility, store the packed matrix and expose slice views
  (`W_u.weight` etc.) or add a load hook; optimizer decay grouping (`dim>=2`)
  still works on the packed parameter.

### 4.2 Fold controller/coactivate gates at block level (implemented)

Baseline coactivate path per chunk:
- calls `controller(P_s)` and builds `m_tilde_s` of shape `(B,C,D)` — then
  **discards `m_tilde_s`** (unused because coactivate uses Pt/P_mem);
- calls `controller(Pt_s)` and `controller(P_mem_s)`, each doing
  `repeat_interleave` G→D (12× expansion) and `STE = hard + (p - p.detach())`
  (3 kernels each);
- multiplies U by each expanded `(B,C,D)` mask, adds, then multiplies `(1-A)`.

Replace with block-level gates `(B,C,G)` and a single broadcast scale on
`U.view(B,C,G,D/G)`:
```python
hard_tok = ste(Pt_s)        # (B,C,G) broadcast over D/G channels
hard_mem = ste(P_mem_s)     # (B,C,G)
gain = (1 - surprise).clamp(0,1).unsqueeze(-1)
g_blk = hard_tok + gain * hard_mem                 # (B,C,G)
b_s = (((1 - A_s).view(B,C,G,bs) * g_blk.unsqueeze(-1))
       * U_s.view(B,C,G,bs)).reshape(B,C,D)
```
- 12× less mask memory traffic than `repeat_interleave` to D; no `m_tilde`
  materialization; one fused multiply expression instead of 5.
- Implement STE as a custom `autograd.Function`:
  `forward: (p > tau).to(p.dtype)`, `backward: grad_output` — exactly matches
  `hard + (p - p.detach())` forward/backward in one kernel instead of
  detach/sub/add.  Prototype validates gradients.
- Stats `p_soft = beta*Pt + (1-beta)*P_mem` is still needed for aux losses;
  compute as `Pt + (1-beta)*(P_mem - Pt)` (3 ops) and `m_eff_s = ste(P_s)`
  (for sparsity count; forward value only, but STE preserves contract).
- Further: fuse entire gate (threshold masks, gain, `(1-A)`, U multiply, P_s)
  into one Triton forward+backward kernel.  Analytic backward is simple:
  `dU = db*(1-A)*g`, `dA = -db*U*g`, STE gives `dPt = db*(1-A)*U`,
  `dP_mem = db*(1-A)*U*gain`, `dgain = db*(1-A)*U*m_mem_hard`,
  `dsurprise = -dgain` (and clamp mask), plus `dP_s = dp_soft` for aux.
  Replaces ~20 eager forward + ~20 backward kernels with 1+1 Triton launches.

### 4.3 Other memory-loop launch sinks

- **Ages/timestamps**: keep timestamp branch vectorized; avoid Python
  `for j in range(n_cand)` (already removed).
- **Autocast casts**: profile shows ~66 `_to_copy`/`converting_copy` kernels in
  fast forward and many casts around memory state fp32 vs bf16 linear outputs.
  Options: store memory keys/masks in bf16 (state is detached; RMS-normalized
  keys, masks in [0,1]) or explicitly cast `Q, K, masks` once per chunk to the
  autocast compute dtype and run read/write with `torch.autocast(enabled=False)`
  inside the block; keep ages/timestamps fp32.  Validate quality (masks decay
  to `gamma^C` anyway; keys RMS bounded); likely small speed win/half memory
  bandwidth, but test numerical quality first.
- **Stats concatenation**: `torch.cat` of per-chunk stats/H already minimal; can
  write into preallocated `(B,T,·)` buffers inside a persistent kernel.

---

## 5. Question 4 — chunk size, cross-layer pipeline, tensor-core saturation

### 5.1 Chunk-size sweep (measured, `B=4, T=1024, L=1, autocast bf16`, ms)

| C | S=T/C | baseline fwd+bwd | prototype fwd+bwd | speedup | note |
|---:|---:|---:|---:|---:|---|
| 64 | 16 | 60.25 | 28.25 | 2.13× | matches stale README value; very launch-heavy |
| 128 | 8 | 31.07 | 15.98 | 1.94× | |
| 256 | 4 | 16.71–17.89 | 11.40 (9.43 w/ fast scan) | 1.47–1.90× | **actual m5 default** |
| 512 | 2 | 10.69 | 9.21 | 1.16× | |
| 1024 | 1 | 9.35–9.37 | 5.78 (w/ fast scan) | 1.62× (3.1× vs baseline C=256) | S=1: no chunk loop at T=1024 |

Takeaways:
- **Do not reduce C to 64** (README/docstring stale); baseline is 3.5–6× slower
  than C=512/1024 because launch overhead scales with S.
- **C=512 or 1024** removes most chunk-loop launch overhead and makes memory
  GEMMs larger (`B·C` rows); at T=1024, C=1024 makes S=1.  However **semantics
  change**: reads happen once per C tokens rather than 256, `write_topk=3`
  candidates are selected per larger chunk (fewer inserts/token), temporal
  timestamps/ages advance per chunk, and `gamma^C` decays masks even more
  (C=1024: `0.95^1024 ≈ 1.4e-23`); quality/MQAR must be validated or retrained.
  Expose `chunk_size` as a training hyperparameter (e.g. test C=512/1024 on
  short quality runs); also consider decoupling `memory_update_chunk` from
  sequence processing if quality requires 256-token memory granularity, but
  that reintroduces S launches unless kernels are fused.
- Even at C=1024 fast block is ~5.8 ms for ~208 GFLOP fwd+bwd → ~36 TFLOPS
  effective; further gains need fused kernels/compile, not just C.

### 5.2 Cross-layer / batch pipeline

- **Layer dependency**: layer `l+1` needs full sequence output of layer `l`
  (including FFN residual), so layers cannot be pipelined for a single microbatch
  without splitting the batch.  Since batch elements and their per-layer memory
  states are independent, you can split the micro-batch (e.g. B=5 → atomic
  slices of 1–2) and run a two-stream **inter-microbatch layer pipeline**:
  stream A runs layer `l` big projection/FFN GEMMs (compute-bound), stream B
  runs another slice's memory-chain small kernels (latency-bound), hiding
  elementwise/launch bubbles behind GEMMs.  Requires per-stream memory state,
  `record_stream` correctness, and shared weights; expected modest ~10–20%
  once kernels are fused, lower priority than eliminating launches.  In
  `train.py`, grad_accum=11 micro-steps are already sequential Python; a
  CUDA-graph / `torch.compile(mode="reduce-overhead")` capture of one
  forward+backward step eliminates the 436 ms-vs-107 ms CPU dispatch gap noted
  by the architecture agent — this is likely the single largest complementary
  win after structural fusion (the prototype loop has no host syncs, so it is
  graph-capturable; take care with mutable `step_counter` buffer and
  `torch.topk` dynamic indices—shapes are static, values are data, so capture
  is valid).
- **Tensor-core saturation**: fused input projection `(B·T, 768) @ (768,1792)`
  and FFN `(B·T,768)@(768,6144)` are large, tensor-core-friendly GEMMs (at
  `B=5,T=1024`: M=5120).  Memory GEMMs have M=B·C=1280 rows (at B=5,C=256),
  N=128, K=64 (read) and M=128,N=128,K=C (write); these are too small/short to
  fill tensor cores and are <0.5% FLOPs; saturating tensor cores means making
  sure the big projections stay packed/fused and eliminating the serialized
  small-kernel tail so the GPU is issuing large GEMMs continuously.  Interleave
  memory loop with the next layer? Not possible for same batch; same-stream
  memory ops do tiny GPU work between big GEMMs; CUDA graphs reduce gaps.

---

## 6. Prototype and validation (all in `stage9/ideas/perf_parallel_matmul_proto.py`)

Implemented, standalone, exact-semantics prototype:
- `pack_block_weights` / packed projection + fused FFN gate/up GEMMs.
- `_ste_threshold` custom STE autograd Function.
- `_read_fast`: one read logits, fused `W @ [masks, keys]`.
- Gate folding at `(B,C,G)` block level for coactivate/non-coactivate/dense.
- `_update_fast`: `torch.no_grad`, fused `W^T [m_eff, k_in]`, vectorized
  flat scatter for `write_topk=3`, ages/timestamps.
- `fast_fused_scan` + `_FastScanFunction`: global Triton scan with Triton
  backward (recompute forward + reverse scan via `_scan_forward`), CPU fallback
  to `parallel_scan`.
- Global scan decoupled from memory loop; stats (`cos`, `conf`) computed once
  over full T.

**CPU equivalence** (`PYTHONPATH=stage9/src eigrn/.venv/bin/python
stage9/ideas/perf_parallel_matmul_proto.py`):
- small m5 cfg (`d=32,G=8,N=16,dk=16,C=4,T=12,B=2`, all m5 flags on,
  `write_topk=3<=C`), forward `y/h/mem/stats` and all parameter grads match
  reference; worst grad abs error `7.63e-6`, atol `2e-5`.
- non-multiple `T=10, B=3, C=4` passes (worst `5.72e-6`).
- W_k baseline grad is `None` (detached write); packed prototype gives explicit
  zero — test treats `None == 0` and flags the optimizer weight-decay caveat.

**GPU validation (locked, short, `--min-free-gib 4`)**:
Commands used (all via the cooperative lock; no shared source edited):
```bash
python3 stage9/tools/gpu_lock.py run --min-free-gib 4 --timeout 120 --free-timeout 60 -- \
  env PYTHONPATH=stage9/src eigrn/.venv/bin/python \
  stage9/ideas/perf_parallel_matmul_proto.py --gpu-bench \
  --bench-B 4 --bench-T 1024 --bench-L 1 --iters 8
# fp32 GPU equivalence / chunk sweep / profiler scripts run the same way,
# with --bench-C 64,128,256,512,1024 for the chunk sweep.
```
- fp32 CUDA equivalence (`B=2,T=12, d=64,G=8,N=16,dk=16,C=4`, all m5 flags):
  y max err `4.77e-7`, h `5.96e-8`, mem keys `5.96e-8`, masks `3.7e-9`,
  ages/ts/p_soft/m_eff/cos/conf ≤ `3e-8`; worst param grad err `3.81e-6`.
- Microbenchmark (`L=1, B=4, T=1024, d=768, G=64, N=128, dk=64, C=256`,
  bf16 autocast, fwd+bwd, 8-12 iters, 519 MB peak):
  - baseline **17.5–17.9 ms** vs prototype **9.43 ms** → **1.90×**
    (with packed leaf weights, no cat overhead; before fast-scan patch 1.47–1.55×).
  - At `C=1024` (S=1): baseline **9.35 ms** vs prototype **5.78 ms** (1.62×;
    **3.1×** vs baseline at actual C=256).
  - Chunk sweep table in §5.1.
- Profiler (bf16 autocast, `B=4,T=1024,C=256`): total CUDA kernels fwd+bwd
  `2,186 → 1,113` (pre fast-scan patch; fast-scan removes ~100+ pure-PyTorch
  scan backward launches), CPU events `13,581 → 6,479`; forward-only
  `1,140 → 564`.

---

## 7. Estimated remaining gains and implementation order

1. **Land exact structural fixes (prototype) into `eigrn.py` / `episodic_memory.py`**:
   - remove duplicate `_read_raw`;
   - packed input projection + FFN gate/up GEMMs (keep W_k write-only handling,
     state-dict views);
   - block-level gate broadcast, STE Function, merge coactivate controllers;
   - `no_grad` update + fused reinforcement GEMM + vectorized scatter;
   - decouple h recurrence: collect `b_t`, one global scan; replace
     `fused_scan` backward’s Hillis-Steele with Triton `_scan_forward`.
   - Expected: block **~1.9×** at C=256, ~2.5–3× vs baseline if C=1024 adopted;
     full-model estimate (Amdahl with memory path 69%): **~1.5–1.8×**
     (`7.3k → ~11–13k tok/s`), launch count ~2× lower, no math change beyond
     fp reassociation/Stein tolerance.
2. **Fused Triton kernels for the m5 memory path** (largest remaining launch
   sink; since updates are no-grad, low risk):
   - fused read kernel (1 fwd + 2–4 bwd launches vs ~65 eager);
   - fused no-grad update dense + one scatter (3–5 launches vs ~50);
   - fused coactivate gate/controller (1 fwd + 1 bwd vs ~40);
   - fuse temporal phi into read/gate or one tiny kernel.
   - Estimate remaining per-chunk eager launches ~135 fwd (~100 after fast scan)
     → ~10–15/chunk; per-layer fwd+bwd ~100–150 kernels (~15–20× below
     baseline's ~2,011).  Memory path could drop from 193 ms (full m5) to
     ~20–50 ms → full model **~110–140 ms / ~15–19k tok/s**, near the
     no-memory/transformer ceiling (87.8 ms / 23.3k tok/s).
3. **Chunk size + execution capture**:
   - try `chunk_size=512` (or 1024) with short quality/MQAR validation; it alone
     removes 2–4× chunk launches at T=1024 (measured baseline 16.7 → 9.35 ms);
   - `torch.compile(mode="reduce-overhead")` / CUDA graph capture of the
     static-shape forward+backward loop; the prototype has no host sync, so
     launch overhead (CPU 436 ms vs CUDA 107 ms) can be largely removed;
   - optional two-stream batch-slice layer pipeline (~10–20% overlap) only if
     kernels are fused and compile/graphs are in place.
4. **Precision/cast cleanup**: bf16 memory state or explicit per-chunk casts;
   verify quality; removes many `converting_copy` kernels.

Key risks to test when integrating: m5 numerics under bf16 autocast (fp32
validated; autocast mixing of fp32 memory state and bf16 linears should be
checked), packed weight optimizer/state-dict/weight-decay behavior for `W_k`
and dead `W_beta`, `torch.compile` graph breaks from custom autograd/topk/
`step_counter` mutation, and quality impact of larger `chunk_size`.
