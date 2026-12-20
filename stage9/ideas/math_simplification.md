# EIGRN-Human (Stage 9) — Mathematical Derivation and Simplification Proposals

Scope: `stage9/src/stage9/models/eigrn.py` and
`stage9/src/stage9/layers/episodic_memory.py` (plus the scan/memory kernels in
`stage9/src/stage9/ops/`), with the canonical `m5_eigrn_human` configuration:

```
D=768, L=16, G=64, d_k=64, N=128, top_r=4,
temporal_memory=True, read_threshold=0.5,
write_topk=3, write_threshold=0.3, coactivate=True,
chunk_size=64.
```

All identities marked **EXACT** are algebraically exact for the existing
parameters/state (up to floating-point rounding) and preserve forward values;
where gradients are involved, exactness of gradients is stated explicitly.
Items marked **APPROX** or **SEMANTIC** are called out separately.

CPU verification of the main identities and the vectorized/fused rewrites is in
`stage9/ideas/math_simplification_verify.py` (50 checks, all pass).

---

## 0. Summary of findings

### Exact algebraic simplifications (highest value first)

1. **Duplicate memory read logits per chunk (m5 path).**
   `eigrn.py:392-394` calls `memory._read_raw(Q_s, mem)` and then
   `memory.read_chunk(Q_s, mem)`, which calls `_read_raw` a second time. The
   entire similarity matmul, age penalty, and temporal `phi` MLP are evaluated
   twice per chunk. Compute logits once and derive `W`, `P_mem`, `surprise`
   from them. This saves ~1 full read pass and is **EXACT**. (The fused path
   has the analogous duplication: `fused_read_update` re-derives logits,
   `W`, `P_mem`, `surprise` already computed at `eigrn.py:380-390`.)

2. **Move the affine scan out of the chunk loop -> one global scan per layer.**
   Memory read/write/routing depend on `Q, K, P_tok, P_mem, beta`, never on
   `h` or `H_s`. Therefore the entire memory trajectory and all per-chunk
   `A_t, b_t` can be computed first (still sequential over chunks because of
   the bank state), then the recurrence is one global scan over all `T`
   positions with the same algebra. By associativity this is **EXACT** and
   reduces `fused_scan` forward launches from `S=ceil(T/C)=128` per layer to
   one per layer.

3. **Fuse the three controller calls / mask expansions in coactivate path.**
   Forward and STE gradient of
   `U ⊙ (repeat(m_tok) + gain ⊙ repeat(m_mem))` equal
   `(U.view(...,G,D/G) * (m_tok + gain⊙m_mem).unsqueeze(-1)).reshape(...,D)`.
   One grouped broadcast instead of two `repeat_interleave` copies; the third
   controller call (`controller(P_s)`) only needs its forward hard mask
   `1[P_s > tau]` for sparsity accounting, and its `m_tilde` output is
   discarded. **EXACT** (forward and STE gradients verified).

4. **Memory update is completely detached -> run it under `torch.no_grad()`.**
   Proof in §6.2: the state returned by `update_chunk` is passed only to
   `MemoryState.detach()` / used as a later detached state. No loss depends
   on any differentiable output of `update_chunk`. Its autograd graph is dead.
   Wrapping it in `no_grad` (and allowing in-place scatter) is **EXACT** for
   all gradients and saves graph/saved-tensor overhead.

5. **Vectorize the novelty-insertion write.**
   In the m5 path (`write_topk=3`) the reference loops over 3 candidates and
   calls out-of-place `index_put` three times per tensor, after an initial
   `.clone()`, i.e. up to 4 full copies of `keys`, `masks`, `ages`,
   `timestamps` per chunk. All candidates evict distinct precomputed slots;
   a single masked scatter on flattened `(b, slot)` indices is **EXACT**
   (verified for m5 and default configs).

6. **Single batched matmul for reinforcement `dM` and `dK`.**
   With `Wc = W * conf[...,None]`, `dM = Wc^T @ m_write` and
   `dK = Wc^T @ k_in`, so `[dM | dK] = Wc^T @ [m_write | k_in]`: one `bmm`
   instead of two einsums plus broadcasting. **EXACT**.

7. **Surprise/conf closed forms.**
   `conf = max_n softmax(L) = exp(m - lse) = 1/Z`; `surprise = 1 - conf`.
   The `.clamp(0,1)` on `1-surprise` is redundant. A numerically more stable
   exact form is `surprise = S_other/(1+S_other)` with
   `S_other = sum_{n != argmax} exp(L_n - m)`. Avoids the full second softmax
   in `fused_read_update` and avoids cancellation near saturation.
   **EXACT** (with better numerics).

8. **Combine age penalty and temporal score into one slot bias, and precompute
   `V = sigmoid(-a) ⊙ U`.**
   `slot_bias[b,n] = -lambda_age * age[b,n] + 4 tanh(phi(log1p(clamp(dt))))`,
   broadcast over `c`. `b_t = V_t ⊙ gate_D` with
   `V = sigmoid(-a_logit)⊙U` (mathematically equal to `(1-A)⊙U`, but stable
   when `sigmoid(a_logit)` rounds to 1). **EXACT** mathematically; the
   stable-sigmoid rewrite is numerically preferable.

9. **Projection GEMM fusion.** All six projections of `z = norm1(x)`
   (`W_u, W_a, W_q, W_k, W_c, W_beta`) share the same input. Concatenate
   weights (output width `2D+2d_k+2G = 1792` for m5) and one bias vector into
   one GEMM; split and post-process. **EXACT** algebra, fewer kernel launches.

10. **Auxiliary loss reductions without concatenating per-layer `(B,T,G)` /
    `(B,T)` tensors.** `sparse` and `key_align` are means over `(B,T)` (and
    `G`); accumulate weighted chunk sums and divide by `B*T*G` / `B*T`.
    Gradient w.r.t. each `P_s` is constant per layer. **EXACT**.

11. **Cosine / `P_mem` / `K_matched` contractions as `bmm` with precomputed
    inverse norms.** `_cosine` recomputes the L2 normalization of `Q` every
    chunk; `||Q||_2` can be computed once globally. Numerator
    `Q·K_matched = sqrt(d_k) * sum_n W_n (Q·K_n)` can reuse read similarities
    (given `slot_bias`, recover `sim = L - slot_bias`). **EXACT** up to the
    `F.normalize` eps guard (norms are ~sqrt(d_k) >> 1e-6).

12. **Small exact rewrites**: `P_s = P_mem + beta*(P_tok - P_mem)` (one less
    multiply than `beta*P_tok + (1-beta)*P_mem`); threshold guard uses the
    already-computed boolean mask rather than `masked.isfinite()`; deterministic
    simplification of exception-free `_rms_norm` via `F.rms_norm` (same
    formula, different rounding).

### Semantic / gradient flags (do **not** silently "fix" if model behavior matters)

- **`W_k` receives no gradient at all** under the current detach policy
  (`mem = update_chunk(...); mem = mem.detach()` at end of each chunk). Keys
  are only consumed by `update_chunk`, and its output is immediately
  detached; pre-update `keys_read` used by `key_align` are detached too.
  Verified numerically (`W_k.weight.grad is None`). ~786k params/layer-block
  total (49,152 × 16 layers) are untrained random projections used in the
  forward memory dynamics.
- **In coactivate m5, `beta` / `P_s` do not affect the recurrence at all.**
  `P_s` is used only for the sparse auxiliary loss and for the reported
  sparsity metric. `W_beta` gets no gradient from CE alone (gradient is `None`
  if only logits are used), only from `lambda_sparse * mean(P_s)`. The
  intended blend is bypassed by the three independent STE controllers.
- **All-below-threshold fallback returns uniform `1/N` attention.** This makes
  `P_mem` the slot-average mask, gives `w_slot = C/N = 0.5 > eps_hit`, and
  therefore marks **every slot as hit**, resets all ages to 0 (destroying
  LRU ordering) and adds a uniform reinforcement `dM, dK` on a "nothing
  relevant" query. Verified numerically. If "nothing relevant" should mean
  no memory read, zero weights would be a different semantics (not currently
  exact).
- **Top-r ties**: `logits >= kth_value` keeps all tied slots, so more than
  `top_r` slots can receive mass (verified). Not active in m5 because
  `read_threshold` takes precedence over `top_r`.
- **STE is not a true derivative.** `hard + (p - p.detach())` has zero true
  derivative a.e., but STE sets `∂m/∂p = 1` everywhere, including inactive
  blocks. The fused mask preserves this exactly; gradients to `P_tok` /
  `P_mem` do not depend on whether the block was active.
- **Threshold/top-k selection masks are discrete.** Gradients through `W` and
  `P_mem` flow only through surviving logits (and are zero in the all-below
  branch). However `surprise/conf` is a smooth function of all N logits, so in
  coactivate (`gain = conf`) and `key_align` (`cos * conf`), gradients reach
  non-selected logits and all of `Q`/`W_q` through the softmax denominator.
- **`_rms_norm` is idempotent only when `eps=0`**; with `eps=1e-6` applying it
  twice changes vectors by ~1–2e-6 relative (measured max ~1.9e-6). Dropping
  the second normalization of `k_star` in novelty insertion is therefore an
  approximation, not exact.

---

## 1. Per-layer pipeline and projections

For a block input `x ∈ R^{B×T×D}` and norm1 parameters `w_1 ∈ R^D`:

```
z_t = (x_t / sqrt(mean_d(x_{t,d}^2) + eps)) ⊙ w_1          (RMSNorm, eps=1e-6)
```

Projections over the full sequence are parallel (`eigrn.py:332-337`):

```
U       = z W_u^T                           (B,T,D),  no bias
a       = z W_a^T                           (B,T,D),  no bias
A       = σ(a)                              (B,T,D)
q_raw   = z W_q^T                           (B,T,d_k), no bias
Q       = q_raw / sqrt(mean_k(q_raw^2)+eps) (B,T,d_k)
k_raw   = z W_k^T                           (B,T,d_k), no bias
K_in    = k_raw / sqrt(mean_k(k_raw^2)+eps) (B,T,d_k)
P_tok   = σ(z W_c^T + b_c)                  (B,T,G)
beta    = σ(z W_beta^T + b_beta)            (B,T,G)
```

### 1.1 Fused projection GEMM (EXACT)

Let

```
W_cat = [W_u; W_a; W_q; W_k; W_c; W_beta]      shape (2D + 2d_k + 2G, D)
b_cat = [0_D; 0_D; 0_dk; 0_dk; b_c; b_beta]
[U, a, q_raw, k_raw, c_logit, β_logit] = z W_cat^T + b_cat
```

then split along the last dimension and apply `σ` / `_rms_norm` as above.
For m5 the output width is `2*768 + 2*64 + 2*64 = 1792`. This is a single dense
GEMM replacing six `nn.Linear` dispatches per block (same total FLOPs). It can
be implemented with stacked weight views or cached concatenated weights (a
cached buffer must be refreshed after optimizer updates, so a fused kernel or
`torch.cat` per forward is the simple exact version).

An alternative algebraic observation: since `z = inv_rms ⊙ (x ⊙ w_1)` with
`inv_rms` a per-token scalar, all linear outputs satisfy
`z W^T = inv_rms ⊙ ((x ⊙ w_1) W^T)`. Thus the norm scale can be applied after
the GEMM instead of before (same result exactly, up to rounding). Applying
RMSNorm to `q_raw`/`k_raw` before the scalar `inv_rms` cancels only when
`eps=0`; with the current eps, keep the stated order for exactness.

### 1.2 Precompute the update drive `V` and stable complement (EXACT / stable)

The recurrence bias is

```
b_t = (1 - A_t) ⊙ U_tilde_t = (1 - A_t) ⊙ U_t ⊙ gate_t
```

Define globally

```
V = sigmoid(-a) ⊙ U          (B,T,D)
```

Since `sigmoid(-a) = 1 - sigmoid(a) = 1 - A` mathematically, `b_t = V_t ⊙ gate_t`.
Computing `sigmoid(-a)` instead of `1 - sigmoid(a)` avoids catastrophic
cancellation when `a` is large positive: at `a=30`, fp32
`1-sigmoid(a)=0` while `sigmoid(-a)≈9.4e-14`. **Mathematically EXACT; better
numerically.** It also moves one `(B,T,D)` multiply out of the chunk loop.

---

## 2. The affine recurrence

Per feature channel `d` (channels are independent, no `D×D` mixing):

```
h_t = A_t ⊙ h_{t-1} + b_t,        h_{-1} = h_0 (carried),
A_t = σ(a_t) ∈ (0,1),             b_t = (1-A_t) ⊙ U_tilde_t.
```

### 2.1 Associative operator / homogeneous matrix form

Define the per-step affine operator `T_t = (A_t, b_t)` with composition

```
(A_2, b_2) ◦ (A_1, b_1) = (A_2 ⊙ A_1,  A_2 ⊙ b_1 + b_2)
```

which is associative with identity `(1, 0)`. Equivalently, in homogeneous
`2×2` upper-triangular matrices per channel:

```
M_t = [[A_t, b_t],
       [  0,   1 ]] ,        M_t M_{t-1} ... M_1 = [[A_pref,t, B_pref,t],
                                                      [     0,       1  ]]
```

and `h_t = A_pref,t ⊙ h_0 + B_pref,t`. The Hillis–Steele scan in
`associative_scan.py` and the Triton kernel in `fused_scan.py` compute this
same composition, using only elementwise multiplications/additions (no
division). Because the composition is associative, partition into chunks is
irrelevant:

```
global_scan(A[0:T], b[0:T], h_0)
  == concat_s scan(A[sC:(s+1)C], b[sC:(s+1)C], h_s)   with h_{s+1} = last(H_s)
```

**EXACT** (verified forward and gradients on CPU). In the current model this
identity is invoked per chunk; §2.4 shows the scan can be done once globally.

### 2.2 Closed forms

For a chunk of length `C` (drop feature index):

1. **Prefix-product closed form**:

```
h_t = (Π_{s=1}^t A_s) h_0 + Σ_{k=1}^t (Π_{s=k+1}^t A_s) b_k
```

2. **Triangular solve form**: with `D_A = diag(A_1..A_C)`, `S` the subdiagonal
   shift matrix (`S_{t,t-1}=1` for `t=2..C`), `e_1=(1,0,...,0)^T`,

```
H = [h_1,...,h_C]^T  =  (I - D_A S)^{-1} ( [b_1,...,b_C]^T + A_1 h_0 e_1 )
```

and `(I - D_A S)^{-1}` is lower triangular with entries
`L_{t,k} = Π_{s=k+1}^t A_s` for `k≤t`. This is a triangular solve per feature
channel; because the recurrence is diagonal across `D`, the dense matrix is
never formed. The direct scan is `O(TD)` elementwise work vs `O(T^2 D)` for a
naive matrix solve; the triangular form is useful only as derivation/block
kernel reference.

3. **Convex-filter form for `b=(1-A)⊙u`**:

```
h_t = w_0 h_0 + Σ_{k=1}^t w_k u_k
w_0 = Π_{s=1}^t A_s
w_k = (1-A_k) Π_{s=k+1}^t A_s
Σ_{l=0}^t w_l = 1            (telescoping)
```

Thus with `h_0=0`, `h_t` is a convex combination of past candidates `u_k`; with
`0<A_s<1` it is a stable exponential moving average (no blow-up). Constant
`A_s=a` gives `w_0=a^t` and `w_k=(1-a)a^{t-k}`. Verified numerically.

Numerical note: the prefix-product/closed form is exact algebraically but
`Π A_s` can underflow to 0 over long `T`, and dividing by cumprod for ratios is
unstable when it underflows. The scan's affine composition is division-free
and is the right implementation; a log-space `cumsum(log A)` form is also
exact mathematically but requires care with `log 0`/exp overflow.

### 2.3 Backward adjoint (matches `fused_scan.py`)

For `H_t` with upstream `dH_t` (`g_t = dL/dH_t` total):

```
g_t  = dH_t + A_{t+1} ⊙ g_{t+1},     t = T-2..0 (g_{T-1}=dH_{T-1})
db_t = g_t
dA_t = g_t ⊙ H_{t-1}                 (H_{-1}=h_0)
dh_0 = A_0 ⊙ g_0
```

This is a reverse suffix affine scan with gate `A`, followed by pointwise
products. The formulas in `_FusedScanFunction.backward` match this exactly.
(Implementation note: the backward suffix scan and exclusive prefix recompute
currently use the pure-PyTorch `parallel_scan` over full `T`; a Triton reverse
scan would avoid the `O(T log T)` Python-loop tensor allocations if full-`T`
scan is adopted.)

### 2.4 Decoupling memory from the recurrence: global scan (EXACT)

Inspect every dependency of the memory path in `forward`:

- read: `_read_raw(Q_s, mem)` depends on `Q_s` and `mem` (keys, masks, ages,
  timestamps) only;
- `P_mem = W @ mem.masks`, `surprise = surprise(logits)`;
- routing masks depend on `P_tok`, `P_mem`, `beta`, `conf=1-surprise`;
- write/update: `update_chunk(K_s, write_mask, W_s, surprise_s, mem)` depends on
  `K_s`, routing, `W_s`, `surprise_s`, `mem`; it does **not** depend on `H_s`
  or `h`;
- key alignment depends on `Q_s`, `W_s`, pre-update `mem.keys`, `surprise_s`;
  no `H_s`.

Therefore the entire chunk loop within a layer has no feedback from the
recurrence state. Only `b_t = V_t ⊙ gate_t` and `A_t` feed the recurrence. We
can:

1. compute all projections globally;
2. loop over chunks to compute memory trajectory, routing gates, `b_s`, and
   auxiliary statistics (updating memory state and `step_counter` exactly as
   before);
3. concatenate `b` to `(B,T,D)` and run **one** global affine scan with the
   same global `A` and initial `h0`;
4. `H = scan(A, b, h0)`; `h_last = H[:, -1]`; `y = x + H`; FFN.

By associativity this gives identical `H` and `h_last` to the per-chunk scans
with carried state, and preserves gradients. On GPU it removes
`S-1` Triton kernel launches per layer (`S=128` at `T=8192, C=64`). One caveat
is the backward implementation described in §2.3: full-`T` pure-PyTorch
Hillis–Steele is `O(T log T)` memory/ops vs per-chunk `O(T log C)`; either
fuse/implement a Triton reverse scan or retain chunked backward while keeping
the forward fused. This is an implementation trade-off, not an algebra change.

---

## 3. Routing, controller, and coactivate fusion

### 3.1 Soft blend and thresholding

```
P_s = beta ⊙ P_tok + (1-beta) ⊙ P_mem
    = P_mem + beta ⊙ (P_tok - P_mem)                 (EXACT rewrite)
```

`CircuitController` (at gate-block resolution `G`) maps probability `p_s` to

```
hard = 1[p_s > tau]
m(p_s) = hard + (p_s - p_s.detach())                 (STE)
m_exp(p_s) = repeat_interleave(m(p_s), b_s),  b_s = D/G = 12
```

Forward value: `m(p_s) = hard` (binary, STE term is numerically zero).
Surrogate gradient: `∂m/∂p_s = 1` identically; true derivative is 0 a.e.
The repeated mask channel layout is `d -> block d // b_s`, i.e. reshape of the
last dimension into `(G, b_s)` and broadcast along the `b_s` axis.

### 3.2 Coactivate path — exact fused expression

Reference code (`eigrn.py:422-436`):

```
_, m_tok_exp = controller(P_tok)          # STE mask expanded to D
_, m_mem_exp = controller(P_mem)
gain = clamp(1 - surprise, 0, 1)[..., None]   # (B,C,1)
U_current = U ⊙ m_tok_exp
U_memory  = U ⊙ m_mem_exp
U_tilde   = U_current + gain ⊙ U_memory
          = U ⊙ (m_tok_exp + gain ⊙ m_mem_exp)
```

Since `repeat_interleave` is linear and `gain` is constant across the `b_s`
channels of each block (shape `(B,C,1)` broadcast to `G`):

```
m_sum = m(P_tok) + gain ⊙ m(P_mem)                          (G-level, STE)
U_tilde = ( U.view(B,C,G,b_s) ⊙ m_sum.unsqueeze(-1) ).reshape(B,C,D)
```

This is algebraically identical in forward and in gradients w.r.t.
`P_tok, P_mem, U, gain` (verified), and replaces two materialized
`(B,C,D)` expanded masks plus a `U⊙mask` multiply with one grouped broadcast
multiply. A grouped multiply with no mask allocation at all is also possible
in a fused kernel.

Forward gate value:
`U_tilde = V-like: U ⊙ repeat(1[P_tok>τ] + gain⊙1[P_mem>τ])`.
Note the two paths are **additive**: a block active in both paths gets gate
amplitude `1+gain` (up to 2), and if `gain=0` the memory path is off.

### 3.3 `controller(P_s)` is only a statistic in coactivate

In the coactivate branch, `eigrn.py:417-419` computes
`m_eff_s, m_tilde_s = controller(P_s)`; `m_tilde_s` is never used, and
`m_eff_s` only enters `stats.m_eff` -> `_core_forward`'s `active_sum` ->
`active_frac` -> `_record_sparsity(...).detach()`. No loss consumes
`stats.m_eff` or `active_frac` differentiably. Therefore for the current model:

```
stats.m_eff_can_be = (P_s > tau).to(P_s.dtype)     (detached / no STE)
```

Forward value is identical, no downstream gradient changes, and it removes:
- one `repeat_interleave` of `(B,C,G)->(B,C,D)` that was thrown away,
- an unnecessary STE graph (`p - p.detach()`),
- one controller invocation's graph construction.

(The sparsity metric is the density of `1[P_s>tau]`, not of the actual
coactivate block activity `1[P_tok>tau] + gain*1[P_mem>tau]`; flag for
interpretation.)

Also note `gain = clamp(1-surprise,0,1)` is redundant: `surprise = 1 - conf`
with `conf = max_n softmax(L) ∈ [1/N, 1]` (for finite logits), so
`gain = conf ∈ [0,1]` already. Mathematically the clamp never changes a value
(except potential tiny fp rounding at 1).

### 3.4 Gradient consequences in coactivate path

- STE derivative replaces hard threshold by identity. Consequently a block
  with `hard=0` still has `∂U_tilde/∂P_tok` = (broadcast sum of `U` over its
  channel block), i.e. inactive gates receive surrogate gradients as if the
  gate were linear. This is intrinsic to STE and is preserved by the fused
  expression.
- Because `U_tilde` uses `P_tok` and `P_mem`, their gradients flow to
  `W_c`/`W_q`/`W_beta` (for `P_s` sparse loss) and through `P_mem = W@M` to
  the read path (`Q`), not to detached state masks.
- In m5 coactivate, `beta` appears only in `P_s`; if only CE on logits is
  backpropagated, `W_beta.weight.grad` is `None` (verified). It is trained
  solely by `lambda_sparse*(mean(P_s)-rho)^2`.

### 3.5 Dense flag interaction (minor note)

If `dense=True`, `eigrn.py:410-415` sets `m_tilde_s=1`, `m_eff_s=1`, but the
subsequent `if self.coactivate and self.use_memory:` branch ignores
`m_tilde_s` and still calls `controller(P_tok)`/`controller(P_mem)`. Thus
`dense=True` does not disable gating when `coactivate=True`. m4 baseline uses
`coactivate=False`, so this is only a flag-combination corner.

---

## 4. Episodic memory read

### 4.1 State and slot bias (EXACT)

Memory state per batch: keys `K ∈ R^{B×N×d_k}` (always RMS-normalized so
`mean(K^2)≈1`), masks `M ∈ [0,1]^{B×N×G}`, ages `age ∈ R_{≥0}^{B×N}`,
optional timestamps `ts ∈ R^{B×N}` (empty slots initialized `-1e6`).

For a chunk `s` of length `C_s` (last chunk may be shorter), queries
`q = Q_s ∈ R^{B×C_s×d_k}`, chunk index `t_s = step_counter`:

```
sim[b,c,n] = (q[b,c] · K[b,n]) / sqrt(d_k)
age_term[b,n] = lambda_age * age[b,n]           (does not depend on c)
dt[b,n] = clamp(t_s - ts[b,n], 0, 1e6)
time_score[b,n] = 4 * tanh( phi( log1p(dt[b,n]) ) )   (does not depend on c)
slot_bias[b,n] = -age_term[b,n] + time_score[b,n]
logits[b,c,n] = sim[b,c,n] + slot_bias[b,n]
```

All slot terms are independent of query token `c`; combine them into one
`(B,N)` bias and add to `sim` with a broadcast. `phi` is already evaluated on
`(B,1,N,1)`, not per token, which is good; but it is evaluated **twice** per
chunk because `_read_raw` is called twice. **EXACT simplification: compute
`logits` once.**

Details:
- `dt` is in integer chunks because `step_counter` increments once per chunk.
  For an empty slot `ts=-1e6`, `dt` clamps to `1e6` exactly (for
  `step_counter≥0`), so its `time_score` is a single constant per layer; only
  written slots vary. A possible optimization is to precompute `time_score`
  for all possible integer `dt` in a chunked forward (values `0..S`), reducing
  the tiny `1->16->1` MLP evaluations from `B*N*S` to `S+1`. It is exact while
  timestamps/step_counter are integer chunk counts and when no carried older
  timestamps exceed that range; for `step`-wise decoding / resumed state a
  table over `max_dt` may not be worth it.
- `time_score` is bounded in `[-4,4]` by `tanh`; note it is added (not
  strictly penalized).
- Timestamp write time is `t_s+1`, so a slot written in chunk `k` is read at
  chunk `k+1` with `dt=0` (unless it was also hit/updated).

### 4.2 Sparse / thresholded read weights

Let `L = logits ∈ R^{B×C×N}`, `rho = read_threshold`.

**Threshold read (`m5`, `rho=0.5`, top_r ignored):**

```
S_keep[b,c] = { n : L[b,c,n] >= rho }                (>=, includes equality)
W[b,c,n] =
    exp(L[b,c,n]) / Σ_{m∈S_keep} exp(L[b,c,m])   if S_keep nonempty
    1/N                                            if S_keep empty
```

Current code implements the mask via `where(L >= rho, L, -inf)`, checks
`masked.isfinite().any(-1, keepdims)`, replaces all-`-inf` rows by zero logits
-> uniform softmax. The boolean mask is already available; using
`(L >= rho).any(...)` saves a second pass (`isfinite`).

Important semantic/LRU consequence of the all-below branch (verified):
uniform `W` gives each slot `w_slot[b,n] = Σ_c W = C/N`. With `C=64,N=128`
this is `0.5 > eps_hit=1e-3`, so `hit` is true for **all** slots, all ages are
reset to zero, and `dM/dK` receive a nonzero uniform average even though no
slot passed the similarity gate. Even though the fallback is rare for random
initial logits (for `N=128`, threshold 0.5, sim roughly std 1, probability all
below is tiny), it is a sharp discontinuity if it occurs (e.g., trained
negative scores). If the intended meaning is "no retrieval", zero weights
(with `P_mem=0`) is a semantic alternative; we flag it rather than prescribe.

**Top-r read (non-m5 general config):**

```
k = min(top_r, N)
v_keep = kth largest value of L along N
S_keep = {n : L[b,c,n] >= v_keep}       (all ties at kth value!)
W = softmax over S_keep (others 0)
```

Because of `>=`, ties can make `|S_keep| > k` (verified with a 3-way tie and
`top_r=2`). For continuous logits ties are measure zero. In strict top-r,
`P_mem = Σ_{j∈top_r} w_j M[i_j]` and `K_matched` similarly can be gathered
with `top_r` indices instead of a dense `(B,C,N)` einsum; the dense `W` is
still useful for `surprise` (which uses full softmax). For m5, threshold read
is dense-ish: with unit-RMS `Q,K`, `sim = sqrt(d_k)*cos(Q,K)`; for random
directions `sim` has roughly unit standard deviation, so threshold 0.5 keeps
a large fraction (~30%, ~40/128) of slots early rather than `top_r=4`. Do not
assume top-4 sparsity on m5.

Retrieval contraction:

```
P_mem[b,c,g] = Σ_n W[b,c,n] M[b,n,g] = (W @ M)[b,c,g]
```

Use batched `bmm(W, M)` (einsum typically lowers to bmm; explicit is clearer).

Gradients: `W` is a softmax restricted to the surviving set; the comparison
mask (`L >= rho` / `L >= v_keep`) is non-differentiable, so logits below the
cut receive zero gradient from `W`/`P_mem`, and the all-below row has zero
gradient to `L` from `W` (verified). The softmax itself is smooth within the
selected set.

### 4.3 Surprise and confidence closed forms (EXACT)

Define

```
m[b,c] = max_n L[b,c,n]
lse[b,c] = logsumexp_n L[b,c,n]
Z[b,c] = Σ_n exp(L[b,c,n] - m[b,c])
conf[b,c] = max_n softmax(L)[b,c,n] = exp(m - lse) = 1 / Z
surprise[b,c] = 1 - conf[b,c]
```

Current `surprise()` uses `1 - exp(m-lse)`; `fused_read_update` materializes
full `softmax(L)` then takes max. Both cost an extra full softmax/memory or
log+exp. Exact simplification:

- `conf = exp(m - lse)` (or `1/Z`); `surprise = -expm1(m - lse)` removes
  cancellation in `1 - exp(...)` when `conf≈1`.
- For best numerical accuracy near saturation, mask the argmax term and use

```
S_other[b,c] = Σ_{n != argmax_n L} exp(L[b,c,n] - m[b,c])
conf = 1 / (1 + S_other)
surprise = S_other / (1 + S_other)
```

  This avoids both subtracting 1 from `Z` and `1-exp`, verified to ~1e-12 vs
  fp64 for gaps 5–12 where logsumexp-safe forms have ~1e-8 error; computing
  `e_other` requires a scatter/where mask to zero one argmax entry (ties: zero
  one argmax entry; other tied max entries correctly remain in `S_other` so
  `Z=1+S_other` still holds).
- `reinforce = clamp(1-surprise,0,1) = conf`; `gain = clamp(...) = conf`.
  The clamps are redundant since `conf∈[1/N,1]` for finite `L` (verified).
  Reuse one `conf` tensor per chunk for `gain`, `reinforce`, and stats; avoid
  recomputing `1-surprise` three times.

Gradient of `conf`: `∂conf/∂L_n = conf * (1[n=argmax] - softmax_n)` (with
argmax subgradient); because of the `softmax_n` term, `conf` has a dense
gradient over all N logits even though `W` is thresholded. This matters for
`key_align` and coactivate `gain` (§7).

---

## 5. Episodic memory update

### 5.1 Equations (reference `update_chunk`)

Inputs: chunk keys `k ∈ R^{B×C×d_k}` (RMS-normalized), write mask
`m_write` (actually `P_tok` in coactivate else `P_s`; soft in [0,1]),
attention weights `W ∈ R^{B×C×N}`, surprise `s ∈ [0,1]^{B×C}`, state
`(K, M, age, ts)`. Let `C = C_s` (actual chunk length), `γ_C = γ^C`.

```
conf[b,c] = 1 - s[b,c] = 1/Z[b,c]
w_slot[b,n] = Σ_c W[b,c,n]
hit[b,n] = 1[w_slot[b,n] > eps_hit]

1) decay & age:      M_dec = γ_C ⊙ M
                     age_inc = age + C
2) reinforcement:    Wr[b,c,n] = W[b,c,n] * conf[b,c]
                     dM[b,n,g] = Σ_c Wr[b,c,n] m_write[b,c,g]
                     dK[b,n,d] = Σ_c Wr[b,c,n] k[b,c,d]
                     M_upd = clamp(M_dec + η dM, 0, 1)
                     K_upd = rms_norm(K + η dK)
                     age_pre[b,n] = 0 if hit else age_inc
3) novelty insert:   candidates = top-K surprise positions, keep if > threshold
                     evict = top-K largest age_pre slots
                     for kept candidates: overwrite K, M with
                         rms_norm(k[pos]), m_write[pos],
                         age=0, ts=t_s+1
```

### 5.2 Exact reductions

**(a) Merge `dM` and `dK` into one bmm (EXACT).**

```
X = concat([m_write, k], dim=-1)          # (B,C,G+d_k)
Wr = W * conf.unsqueeze(-1)               # (B,C,N)
Y = bmm(Wr.transpose(1,2), X)             # (B,N,G+d_k)
dM, dK = Y[..., :G], Y[..., G:]
```

This replaces two 3-operand einsums with one matmul and shares `Wr`. (Verified
against reference for m5 and default configs, keys/masks/ages/timestamps.)

**(b) `reinforce` and clamp (EXACT).** `1 - surprise` is `conf`; reuse the
already-computed `conf` and skip the clamp.

**(c) Decay constant.** `γ^C` is constant for all full chunks (`C=64`); compute
once per config/forward; for a partial last chunk use actual `C_s`. Exact.

**(d) Vectorized novelty insertion (EXACT).**

Reference branch semantics:
- If `write_topk > 1 or write_threshold > 0`:
  `kk = min(write_topk, C)`; `top_vals, cand = topk(surprise, kk, dim=1)`;
  `keep = top_vals > write_threshold` (strict `>`).
- Else (`write_topk<=1` and `write_threshold<=0`): `cand = argmax(surprise)`
  one candidate, `keep = True` always. Note the inner
  `if self.write_threshold > 0.0:` in this else branch is dead code because
  the first branch already catches `write_threshold > 0.0` (a negative
  threshold also goes to keep-all, consistent with surprise≥0 > negative).
- `n_cand = kk` (or 1); `oldest = topk(age_pre, n_cand, largest=True).indices`
  computed **after** hit resets (important).
- For `j in range(n_cand)`, if `keep[j]` overwrite slot `oldest[j]` with
  `rms_norm(k[b, cand[b,j]])`, `m_write[b, cand[b,j]]`, age 0, timestamp
  `step_counter+1`. Slots not kept retain `K_upd`, `M_upd`, `age_pre`.
- `k_star` uses `rms_norm(k_in[b,pos])` even though `k_in` was already
  RMS-normalized when projected (`K_in = _rms_norm(W_k z)`). This is nearly
  idempotent; dropping the second normalize is an **APPROX** of relative size
  ~1e-6 (with `eps=1e-6`) and is not exactly identical.

Vectorization: since `oldest[b, :]` are distinct slot indices within each
batch (topk indices unique), flatten `evict_flat = b*N + oldest` and perform a
single `where(keep)` gather/scatter on flattened `(B*n_cand)` entries for
`keys`, `masks`, `ages`, `timestamps`. Equivalent to the sequential loop
because all `oldest` were precomputed before any write and every target slot
is distinct. Verified numerically for both configs. This removes:
- Python `for j` loop,
- 3 consecutive full-tensor `index_put` allocations per tensor,
- initial `.clone()` + per-iteration copies (up to 4 copies per tensor/chunk).

If `n_cand > N`, `topk` on ages would fail; `write_topk=3 << N=128` fine, but
guard `min(n_cand, N)` in a general implementation.

**(e) Threshold all-below case (semantics, no rewrite change).** If every
candidate surprise <= `write_threshold`, `keep` all false; no slots overwritten,
but decay, age increment, hit resets, and `K_upd` RMS normalization still
occur. Verified against reference.

### 5.3 Why the entire write path can be `no_grad` (EXACT)

In `forward` (`eigrn.py:504-506`):

```
mem = self.memory.update_chunk(K_s, write_mask, W_s, surprise_s, mem)
mem = mem.detach()
```

The ONLY consumer of the returned `mem` within the same chunk is this
`detach`; the outputs `H_s`, `P_s`, `P_mem_s`, `cos_s`, `conf_s`, `stats`
were all computed **before** update and do not depend on the new state. The
detached `mem` is used only in later chunks / later calls, with no autograd
path back across the detach boundary. Therefore every differentiable output of
`update_chunk` is multiplied by zero in any loss gradient (i.e., the graph is
dead). The same argument applies to the fused path
(`fused_read_update` detaches its `new_state` internally,
`fused_memory.py:348-352`).

Consequences:
- Wrap update computation in `torch.no_grad()` (or equivalent `detach` inputs)
  and use in-place scatter; exact same forward state, exact same gradients
  (none) to write inputs.
- The numerical verification checks that after detaching the new state and
  consuming keys in a later read, gradients reach the fresh query but none
  reach `k_in`, `m_write`, `W`, or `surprise`.
- This also means the update cannot train `W_k`, `W_c` via write masks, or
  `W_beta`; see §5.4.

### 5.4 `W_k` receives zero gradient (quality finding)

`K_in = _rms_norm(W_k z)` is used in exactly two places:
1. `K_s` passed to `update_chunk` (whose output is detached as above), and
2. novelty key `rms_norm(K_s)` inside that same update.

The read path uses `Q_s` and the *pre-update* state `mem.keys`. In the first
chunk, `mem.keys` is initialized random (`requires_grad=False`); in later
chunks, `mem.keys` is detached output of previous updates. `key_align` uses
`keys_read = mem.keys` (pre-update, detached). Therefore `W_k` has no path to
any loss gradient. Verified on a tiny m5-style model:
`W_k.weight.grad is None` while `W_u, W_a, W_q, W_c, W_beta, phi` have
gradients. This is ~49,152 parameters per layer (~786k across 16 layers), and
`W_k` still influences the forward dynamics (through future keys), so it is a
random projection that never updates.

Gradient-flow / quality proposal (NOT exact equivalence; changes training
dynamics): move the detach to the *start* of the read or keep one-chunk credit,
e.g. detach `state` before computing `update_chunk` but allow the next chunk's
read to use the non-detached previous state, then detach after that read.
That would give `W_k` one-chunk BPTT through the next read's `W`/`P_mem`/
`K_matched`, and let `write_mask` influence next read. As written, even
one-chunk credit is lost because detach happens immediately after the write.
Flag for the model-quality owner; do not silently change if reproducing the
baseline.

### 5.5 Numerical approximations flagged

- `_rms_norm` applied twice in novelty insertion is idempotent only for
  `eps=0`; measured max relative difference ~1.9e-6 at test scale. K_upd
  normalization is required (keys may drift). **APPROX** if removed.
- `_rms_norm` `x / sqrt(mean(x^2)+eps)` vs `F.rms_norm` (rsqrt) differ only in
  rounding; same mathematical formula.

---

## 6. Auxiliary losses and gradients

In `_core_forward` (`eigrn.py:621-646`) per layer `l`:

```
sparse_total     = lambda_sparse * Σ_l ( mean_{b,t,g}(P_s^{(l)}) - rho_target )^2
key_align_total  = lambda_aux   * Σ_l ( - mean_{b,t}( cos(Q^{(l)}, K_matched^{(l)}) * conf^{(l)} ) )
```

where `stats.p_soft = P_s` (B,T,G), `stats.cos = cos` (B,T),
`stats.conf = 1 - surprise` (B,T), and both sums are scalar tensors reduced
with `numel()==1`.

### 6.1 Exact simplifications

1. **Chunk-sum accumulation (EXACT).** Let `T` be full sequence length,
   chunks `T_s` with `Σ_s T_s = T`. For layer `l`:

```
mean(P_s^{(l)}) = (1/(B*T*G)) Σ_s Σ_{b,c,g} P_s[b,c,g]
mean(cos*conf)  = (1/(B*T))   Σ_s Σ_{b,c} cos[b,c]*conf[b,c]
```

So accumulate scalar `p_sum`, `cc_sum` per block over chunks and divide once.
This avoids building `torch.cat` tensors `p_soft` (B,T,G), `cos`/`conf`
(B,T), and `m_eff` (B,T,G); the exact same gradients flow because `sum` is
linear and the division is by the same constants. For an uneven last chunk,
weighted sums handle it automatically since each element is summed once.
Verify sparse reduction and gradient equality (done in CPU script).

2. **Layer sparsity count (EXACT).** `active_frac` is
   `(Σ_l Σ_{b,t,g} 1[m_eff>0]) / (Σ_l B*T*G)`. Compute from hard masks
   `(P_s > tau)` (detached) and accumulate a Python count; no STE graph or
   per-layer `torch.tensor(numel)` device allocation needed. In the current
   code no loss uses this fraction beyond the detached running average, so
   this changes only memory/overhead, not values or gradients.

3. **Cosine / `K_matched` (EXACT up to eps guard).** For each token:

```
K_matched = W @ keys_read                    (depends on q via W; keys detached)
cos = (Q · K_matched) / (||Q||_2 ||K_matched||_2)
```

`Q` is unit-RMS from `_rms_norm`; `F.normalize` in `_cosine` uses
`eps=1e-6`, but `||Q||≈sqrt(d_k)=8 >> eps`, and `||K_matched||` is a convex
combination of unit-RMS keys (norm ~sqrt(d_k) unless exact cancellation), so
the `max(norm, eps)` guard is inactive. Therefore:

```
inv_qnorm  = rsqrt(Q.pow(2).sum(-1))        # (B,T), compute ONCE globally
inv_knorm  = rsqrt(K_matched.pow(2).sum(-1))
cos = (Q * K_matched).sum(-1) * inv_qnorm * inv_knorm
```

(keep a `clamp_min(eps)` in general to match `F.normalize` edge behavior).
This avoids normalizing `Q` and `K_matched` copies every chunk and precomputes
normalization of `Q` once over full `T` instead of per chunk.

Numerator reuse: `Q·K_matched = Σ_n W_n (Q·K_n)`. If `sim = QK^T/sqrt(d_k)`
is available (or recovered as `L - slot_bias`), then

```
Q·K_matched = sqrt(d_k) * Σ_n W_n * sim_n = sqrt(d_k) * Σ_n W_n*(L_n - slot_bias_n)
```

which saves one `d_k` contraction for the numerator; `K_matched = W@keys` is
still needed for its norm (unless using `W (K K^T) W^T`, which is more work
at C=64,N=128,d_k=64). Use `bmm(W, keys)` for `K_matched`.

### 6.2 Gradient audit of auxiliary losses (for reproducibility)

With `mem` detached per chunk and `keys_read` detached:
- `key_align` depends on `Q` (through cosine and through `W`/logits) and on
  `conf` (through all logits -> `Q`, and through `time_score` -> `phi`).
  It does **not** train `W_k` (keys detached), `W_c`, `W_beta`, `W_u`, `W_a`.
- `sparse` depends on `P_s`:
  - `P_s = beta*Pt + (1-beta)*Pmem`; in coactivate m5 it is not used in
    routing, so `W_beta`, `W_c` (via `Pt`), `W_q` (via `Pmem` -> `W`),
    `norm1.w1` get gradients only through this loss (plus CE paths for
    `W_c`/`W_q` via coactivate routing). `W_beta` has no CE gradient at all
    (verified).
  - derivative w.r.t. `P_s[b,t,g]` is constant per layer:
    `2 lambda_sparse (mean_l - rho) / (B*T*G)`, so no exotic gradient
    transformations are needed.
- `logs` CE loss trains `W_u, W_a, W_q, W_c, norm1, norm2, FFN`, etc., via
  `H`, plus `W_c`/`W_q` via coactivate routing and `P_s`? (`P_s` is not in H
  in coactivate). `W_k` is absent (see §5.4).
- Memory update parameters/ops have zero gradients (see §5.3). `m_eff` STE
  and `active_frac` are dead graphs for losses; detach them.

### 6.3 STE / detach / top-k discontinuity summary

| Operation | Forward | Autograd behavior | Exact fusion? |
|---|---|---|---|
| Controller hard gate | `1[p>tau]` | STE `∂m/∂p=1` everywhere; true derivative 0 a.e. | Fusing G-level masks + one grouped expand preserves STE grad exactly (verified) |
| Coactivate mask sum | `m_tok + gain*m_mem` | linear in each STE term; gain independent | Yes, `rt` linear/commutes with gain |
| Threshold/top-r W | hard subset softmax | selection mask no grad; non-selected logits zero grad from W; finite-difference boundary discontinuity | Algebraic mask rewrite exact; sparse gather differs on ties (top-r) |
| `surprise/conf` | `conf=max softmax` | dense gradient through all logits via softmax denominator; max picks argmax | closed forms exact; `-expm1`/masked sum numerically better |
| Memory update | decay/reinforce/LRU topk/scatter | detached output -> zero gradient to all write inputs | no_grad + vectorized exact |
| `_rms_norm` twice on novelty key | `rmsnorm(rmsnorm(k))` | differentiable but detached anyway | exact only if eps=0; currently ~1e-6 approx |

---

## 7. Suggested implementation order and expected impact

Parameters unchanged by all exact simplifications; no quality change if
implemented carefully (verify against tests in `stage9/tests` plus script).

1. **Deduplicate `_read_raw`/read logic** (m5 path): compute logits once, pass
   to `top_r_weights`, `surprise`, `P_mem`. Saves one full `Q@K^T` + temporal
   MLP + age/time bias per chunk (~8k MAC/token plus several kernel launches
   and the `phi` evaluation; roughly half of the read logits work).
2. **Wrap `update_chunk` in `torch.no_grad()` and vectorize `dM/dK` + novelty
   scatter**: exact, removes dead autograd graph, 1 bmm instead of 2 einsums,
   removes 3-iteration Python loop and ~4 full tensor copies per chunk.
   `write_topk=3`, `N=128, G=64` on m5; this is one of the largest per-chunk
   bandwidth/dispatch reductions.
3. **Fused controller/mask expansion**: replace 3 `controller` calls + up to
   three `(B,C,D)` `repeat_interleave` masks with one G-level STE sum and one
   grouped reshape-multiply (`U.view(...,G,bs)*m_sum[...,None]`). Save ~2-3
   copies of `B*C*D` floats per chunk (e.g., `B*64*768` each), and eliminate
   the discarded `m_tilde_s`. Preserve exact STE grads (verified).
4. **Global scan outside chunk loop**: compute `b_parts` in chunk loop, one
   global `fused_scan` per layer (forward launches `S -> 1`). Check backward
   performance; if full-T pure-PyTorch backward is too costly/memory-heavy,
   implement a reverse Triton scan or keep chunked backward/full-T forward.
5. **Projection GEMM fusion**: concatenate `W_u,W_a,W_q,W_k,W_c,W_beta` into
   one/large GEMM (width 1792), plus `V = sigmoid(-a)⊙U` precompute outside
   chunk loop. Reduces six linear launches per layer and per-chunk `(1-A)`
   multiplies; exact.
6. **Aux/statistics scalar accumulation**: remove `cat` of `p_soft`, `m_eff`,
   `cos`, `conf`; accumulate `p_sum`, `cc_sum`, active count; detached hard
   `(P_s>tau)` for sparsity. Saves tens of MB of forward/intermediate memory
   at `T=8192` and avoids dead STE graphs.
7. **Cosine/read contractions**: `bmm` for `P_mem`, `K_matched`; precompute
   `Q` inverse norms globally; reuse `sim` for numerator. Exact.
8. **Extension of fused memory path to m5 flags** (future work): currently
   `can_fuse` is False for every m5 extension (`temporal`, `read_threshold`,
   `write_topk>1`, `write_threshold>0`, `coactivate`), so m5 never uses
   `fused_logits`/`fused_read_update`. A fused kernel supporting temporal
   slot bias + threshold gather/mask + write_topk=3 could further cut
   per-chunk launch overhead; mathematically the formulas above are the
   specification.
9. **Quality owner decisions (not exact)**: address `W_k` zero-gradient
   (detach placement / one-chunk credit), decide whether `P_s`/`beta` should
   affect coactivate routing (currently aux-only), and whether all-below
   threshold fallback should be uniform vs zero attention (currently uniform
   collapses LRU ages and reinforces all slots).

### Quantitative scale note (m5, per token)

- Block projections: `2*768^2 + 4*(768*64) = 1,376,256` MAC/token.
- SwiGLU FFN: `3 * 768 * (4*768) = 7,077,888` MAC/token.
- Memory math: read `qK^T` `128*64=8192`, `P_mem` `128*64=8192`,
  `K_matched` `128*64=8192`, update `dM+dK` `128*(64+64)=16384` -> ~49k
  MAC/token (~0.6% of block projections+FFN), plus softmax/topk/scatter and
  Python dispatch. Output head is `768*16384=12.58M` MAC/token. So FLOPs are
  dominated by FFN/head; the big wins from the above are kernel-launch count,
  copies/bandwidth, dead autograd graphs, and memory traffic in the chunk
  loop, not raw MACs.

### Scope of numerical verification / GPU

`stage9/ideas/math_simplification_verify.py` passed all 50 CPU checks
(run with `PYTHONPATH=stage9/src eigrn/.venv/bin/python ...`): recurrence
scan/chunk/closed-form/triangular/convex forms and gradients; sigmoid
stability; controller fusion forward/gradients/STE; `P_s` rewrite;
surprise/conf formulas and stability; duplicate read/logits equivalence;
threshold fallback/LRU collapse; top-r tie semantics; vectorized memory update
and timestamp/age/key/mask equality for m5-like and default configs; detach
gradient isolation; aux sparse reduction; RMS norm eps idempotence; tiny
m5-style model gradient audit (`W_k` no grad, `W_beta` CE-only no grad).
No shared source files were modified. No GPU test was needed for these
algebraic/numerical checks; GPU validation was not run in this pass.
