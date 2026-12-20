# EIGRN-Human (`m5_eigrn_human`) — Exact Mathematical Specification

This document is extracted line-by-line from the Stage 9 implementation:

- `stage9/src/stage9/config.py`
- `stage9/src/stage9/models/eigrn.py`
- `stage9/src/stage9/layers/episodic_memory.py`
- `stage9/src/stage9/ops/associative_scan.py`
- `stage9/src/stage9/ops/fused_scan.py`
- `stage9/src/stage9/ops/fused_memory.py`
- `stage9/src/stage9/tokenizer.py` (interface description only)

All tensor shapes below are for a batch of `B` sequences of length `T`. The
m5 configuration is the default in `config.py`; every hyper-parameter used in
the equations is listed in §0.2.

---

## 0. Notation, Dimensions, and Configuration

### 0.1 Dimensions / shapes

| Symbol | Meaning | m5 value |
|---|---|---:|
| `V` | vocabulary size | 16384 |
| `D` | `d_model` | 768 |
| `L` | `n_layers` | 16 |
| `G` | `g_blocks` | 64 |
| `d_k` | key/query width | 64 |
| `N` | `n_slots` | 128 |
| `r` | `top_r` | 4 |
| `M` | FFN hidden width `ffn_mult * D` | 3072 |
| `B_s` | gate-block channel width `D / G` | 12 |
| `C` | `chunk_size` (configured) | **256** |
| `T` | sequence length | variable |
| `S` | number of chunks `ceil(T / C)` | variable |
| `C_s` | actual length of chunk `s` (`= c1-c0`) | `C` except last chunk |

Per-token/per-chunk shapes:

| Variable | Shape |
|---|---|
| `x`, `z`, `U`, `A`, `y`, `H` | `(B, T, D)` |
| `Q`, `K_in`, `K_matched` | `(B, T, d_k)` |
| `P_tok`, `beta`, `P_mem`, `P_s`, `m_eff` | `(B, T, G)` |
| `m_tilde`, `m_tok_exp`, `m_mem_exp`, `U_tilde` | `(B, T, D)` |
| `W` (read weights) | `(B, T, N)` |
| `logits_s` (memory read logits) | `(B, C_s, N)` |
| `surprise`, `conf`, `cos` | `(B, T)` (`(B, C_s)` per chunk) |
| `h` | `(B, D)` |
| memory keys `K_mem` | `(B, N, d_k)` |
| memory masks `M_mem` | `(B, N, G)` |
| memory `ages` | `(B, N)` |
| memory `timestamps` | `(B, N)` if temporal, else `None` |
| logits | `(B, T, V)` (or `(B, T', V)` with `logit_slice`) |

### 0.2 Canonical m5 configuration (`eigrn_human_config`)

`config.py` sets:

```
EIGRN_HUMAN_CFG   = dict(d_model=768, n_layers=16, g_blocks=64, d_k=64,
                         n_slots=128, top_r=4)
EIGRN_HUMAN_FLAGS = dict(use_memory=True, temporal_memory=True,
                         read_threshold=0.5, write_topk=3,
                         write_threshold=0.3, coactivate=True)
```

Everything not overridden comes from `EIGRNConfig` defaults:

| Field | Value | Notes |
|---|---:|---|
| `chunk_size` | **256** | *not* 64, despite a stale docstring in `eigrn.py` |
| `gamma` | 0.95 | mask decay per token |
| `tau` | 0.5 | hard-gate threshold (strict `>`) |
| `use_fused_scan` | `True` | Triton scan on CUDA; CPU falls back to `parallel_scan` |
| `use_fused_memory` | `True` | **but disabled for m5** by the feature-flag guard (§8.1) |
| `grad_checkpointing` | `False` | FFN recomputation if enabled |
| `dense` | `False` | dense baseline only |
| `rho_target` | 0.25 | sparse-loss target |
| `lambda_sparse` | 0.1 | sparse-loss weight |
| `lambda_aux` | 0.05 | key-alignment weight |
| `lambda_age` | 1e-3 | recency penalty in read logits |
| `eta` | 0.3 | memory reinforcement learning rate |
| `eps_hit` | 1e-3 | bank default, not overridden by config |
| `ffn_mult` | 4 | SwiGLU hidden = 4D |
| `tie_embeddings` | `True` | tied output head |
| `max_seq_len` | 8192 | reserved; **unused**, no positional embeddings |
| `write_topk` | 3 | |
| `write_threshold` | 0.3 | strict `>` |
| `read_threshold` | 0.5 | strict `>=` (i.e. keep logits `>= 0.5`) |
| `coactivate` | `True` | |
| `use_memory` | `True` | |
| `temporal_memory` | `True` | |

Global constants in the code: `_EPS = 1e-6`.

For reference, the exact parameter count of m5 (tied head, including the
embedding matrix once, final norm, and per-layer `phi`) is
`16 * 8,455,857 + 16,384*768 + 768 = 147,877,392 ≈ 147.9M`. The README's
"~135M" is approximately the 16-block parameter total excluding the embedding
(`16 * 8,455,857 = 135,293,712`).

---

## 1. Tokenizer and Embedding

### 1.1 Tokenizer (`tokenizer.py`)

Byte-level BPE, GPT-2 style:

- Vocabulary IDs `0..255` are raw bytes; IDs `256..` are learned merges in
  merge order; special tokens (including `EOT = "<|endoftext|>"`) sit after
  all merges. `load_tokenizer()` loads `stage9/data/bpe_fwe.json` with
  `vocab_size = 16384`.
- Input is pre-split by the regex
  `r" ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+"`; merges never cross
  chunk boundaries.
- Encoding each chunk starts from its UTF-8 bytes and repeatedly replaces the
  adjacent pair having the earliest-learned (lowest-rank) merge by `256 + rank`
  until no known pair remains.
- Decoding concatenates each token's byte string and UTF-8 decodes with
  `errors="replace"`.
- `encode()` never emits EOT; EOT is only a document separator supplied by the
  data pipeline.

The model itself only consumes integer token IDs `id_{b,t} ∈ {0, ..., V-1}`;
there is no positional embedding (the model is causal through the gated
recurrence and chunked memory, §4–§7, and `max_seq_len` is unused).

### 1.2 Embedding

Let the embedding matrix be `W_E ∈ R^{V × D}`, initialized as
`N(0, D^{-1/2})` (`std = 768^{-1/2}`). The model input is

\[
x^{(0)}_{b,t} = W_E[\mathrm{id}_{b,t}] \in \mathbb{R}^{D},
\qquad
x^{(0)} \in \mathbb{R}^{B\times T\times D}.
\]

No scaling is applied after lookup.

### 1.3 RMSNorm

The shared root-mean-square normalizer is (note `eps` is **inside** the
square root):

\[
\operatorname{RMS}(u)
= \frac{u}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} u_j^2 + \varepsilon}},
\qquad \varepsilon = 10^{-6},
\]

for a last-dimension vector `u` (applied row-wise to every leading index).
`RMSNorm(dim, eps=1e-6, affine=True)` computes

\[
\operatorname{RMSNorm}(u) = \gamma \odot \operatorname{RMS}(u),
\qquad \gamma \in \mathbb{R}^{D}, \quad \gamma_j \text{ initialized to }1.
\]

Normalization to unit RMS gives a vector of L2 norm `sqrt(d)` (for a
non-degenerate vector), which is the convention used for query/key vectors.
There are also parameter-free calls `_rms_norm(u)` with the same formula;
these are used for `Q`, `K_in`, memory keys, and the cosine helper.

The row-wise cosine helper is

\[
\operatorname{cos}(a,b)
= \left\langle
\frac{a}{\max(\|a\|_2, \varepsilon)},
\frac{b}{\max(\|b\|_2, \varepsilon)}
\right\rangle,
\qquad \varepsilon=10^{-6}.
\]

(`F.normalize(..., eps=1e-6)` uses `max(norm, eps)` as denominator.)

---

## 2. Per-Block Projections

There are `L = 16` identical-structure blocks in sequence. For block
`l ∈ {1,...,L}`, input `x^{(l-1)} ∈ R^{B×T×D}`. The block is a Pre-RMSNorm
residual block.

First normalize:

\[
z = \gamma_1^{(l)} \odot \operatorname{RMS}(x^{(l-1)})
= \operatorname{RMSNorm}_1(x^{(l-1)}) \in \mathbb{R}^{B\times T\times D}.
\]

Produce all projections in parallel over the full `T` (before chunking):

\[
\begin{aligned}
U      &= z W_u^\top                      &&\in \mathbb{R}^{B\times T\times D},\quad W_u\in\mathbb{R}^{D\times D},\ \text{no bias},\\
A      &= \sigma(z W_a^\top)              &&\in \mathbb{R}^{B\times T\times D},\quad W_a\in\mathbb{R}^{D\times D},\ \text{no bias},\\
Q      &= \operatorname{RMS}(z W_q^\top)  &&\in \mathbb{R}^{B\times T\times d_k},\quad W_q\in\mathbb{R}^{d_k\times D},\ \text{no bias},\\
K_{\text{in}}
       &= \operatorname{RMS}(z W_k^\top)  &&\in \mathbb{R}^{B\times T\times d_k},\quad W_k\in\mathbb{R}^{d_k\times D},\ \text{no bias},\\
P_{\text{tok}}
       &= \sigma(z W_c^\top + b_c)        &&\in \mathbb{R}^{B\times T\times G},\quad W_c\in\mathbb{R}^{G\times D},\ b_c\in\mathbb{R}^{G},\\
\beta  &= \sigma(z W_\beta^\top + b_\beta)
                                          &&\in \mathbb{R}^{B\times T\times G},\quad W_\beta\in\mathbb{R}^{G\times D},\ b_\beta\in\mathbb{R}^{G}.
\end{aligned}
\]

Here `σ` is the elementwise logistic sigmoid, and `RMS` acts along the last
dimension. `U` is the candidate value stream, `A` the forget/retention gate,
`Q`/`K_in` are query/key projections (both RMS-normalized), `P_tok` the
token-driven routing probability, and `beta` the per-block mixing weight
between token and memory routing.

Initialization specifics for the routing projections (done in
`EIGRNBlock.__init__`):

- `b_c = 0`, `W_c ~ N(0, 0.02^2)` (re-initialized after `nn.Linear` default).
- `b_beta = 3.0`, `W_beta ~ N(0, 0.02^2)` (so initially
  `beta ≈ sigmoid(3) ≈ 0.9526`).
- All other `W_u, W_a, W_q, W_k` use PyTorch's default `nn.Linear` Kaiming
  uniform initialization; `RMSNorm` affine weights start at 1.
- `W_c` and `W_beta` are the only biased linear layers in the block.

---

## 3. Per-Layer Memory State and Chunk Loop

### 3.1 State objects

Each block owns an `EpisodicMemoryBank` with its own learnable `phi` MLP
(§4.1) and a non-persistent scalar buffer `step_counter` (integer, initial 0).
The carried memory state per batch is `MemoryState`:

\[
K_{\text{mem}} \in \mathbb{R}^{B\times N\times d_k},\qquad
M_{\text{mem}} \in \mathbb{R}^{B\times N\times G},\qquad
\mathrm{age} \in \mathbb{R}^{B\times N},\qquad
\mathrm{ts} \in \mathbb{R}^{B\times N}\ \text{or None}.
\]

`init_state(B, device)` creates a fresh state:

\[
\begin{aligned}
K_{\text{mem}} &= \operatorname{RMS}\!\left(\mathcal{N}(0,1)^{B\times N\times d_k}\right),\\
M_{\text{mem}} &= 0_{B\times N\times G},\\
\mathrm{age}_{b,n} &= n,\qquad n=0,\ldots,N-1,\\
\mathrm{ts}_{b,n} &= -10^6 \quad\text{if temporal, else } \mathrm{None}.
\end{aligned}
\]

The random keys are drawn on every fresh-state creation (so exact reproduction
requires seeding). `step_counter` is **not** reset by `init_state` and is not
part of `MemoryState`; it is a per-block mutable buffer that monotonically
increments once per processed chunk, including across separate forward calls.

Each layer's `LayerState` is

\[
\texttt{LayerState}(h\in\mathbb{R}^{B\times D},\ \text{mem}=\text{MemoryState}),
\]

and its returned snapshots are always detached (`h.detach()`,
`mem.detach()`).

### 3.2 Chunking

Let `C = cfg.chunk_size = 256`, `S = ceil(T / C)`. For chunk
`s = 0, ..., S-1`:

\[
c_0 = sC,\qquad c_1 = \min(c_0+C, T),\qquad C_s = c_1 - c_0,
\]

and slice `U_s, A_s, Q_s, K_s, P_{tok,s}, beta_s` from the full-sequence
projections. (The code also computes `x_s = z[:, c0:c1]`, but `x_s` is unused
in the forward path.)

For fresh states (`forward_train`/`prefill`), `h` starts at
`h_0 = 0_{B×D}`. For `step`, `h` is taken from the supplied detached state.
The block processes chunks in order:

1. episodic read from the **pre-update** memory state (§4);
2. blend gates, STE hard masks, co-activation output (§5);
3. gated recurrence scan carrying `h` (§6);
4. key-alignment statistics against the pre-update keys (§7);
5. episodic write producing the next **detached** memory state (§8), except
   that `h` is *not* detached inside a single forward pass across chunks.

---

## 4. Temporal Episodic Read (m5 Reference Path)

m5 has `temporal_memory=True`, `read_threshold=0.5`, `write_topk=3`,
`write_threshold=0.3`, `coactivate=True`. Therefore the fused memory path is
**not** used (`can_fuse = False`, §9.1), and the reference path below is
executed exactly.

For chunk `s`, let

\[
q = Q_s \in \mathbb{R}^{B\times C_s\times d_k},\quad
K = K_{\text{mem}} \in \mathbb{R}^{B\times N\times d_k},\quad
a = \mathrm{age} \in \mathbb{R}^{B\times N},\quad
\tau_{\text{ts}} = \mathrm{ts} \in \mathbb{R}^{B\times N}.
\]

### 4.1 Raw logits

Content similarity:

\[
\operatorname{sim}_{b,t,n}
= \frac{1}{\sqrt{d_k}}\sum_{j=1}^{d_k} q_{b,t,j}\, K_{b,n,j}
= \frac{q_{b,t}\cdot K_{b,n}}{\sqrt{d_k}}.
\]

Age penalty with `λ_age = 1e-3`:

\[
\ell^{\text{base}}_{b,t,n}
= \operatorname{sim}_{b,t,n} - \lambda_{\text{age}}\, a_{b,n}.
\]

When `temporal=True` and timestamps are present (m5 always), add a learned
relative-time score. Let `c = step_counter` be the current scalar chunk index
before this chunk's update, so for all queries `t` in the chunk

\[
t_{\text{now}} = \operatorname{float}(c),\qquad
\Delta_{b,n}
= \operatorname{clamp}\!\left(\operatorname{clamp}(t_{\text{now}} - \tau_{\text{ts},b,n},\, \min=0),\, \max=10^6\right),
\]

\[
f_{b,n} = \log(1+\Delta_{b,n}),
\qquad
\tilde{\phi}(f) = \tanh\!\big(\phi(f)\big)\cdot 4.0,
\]

where `phi` is a per-layer 2-layer MLP

\[
\phi:\mathbb{R}\to\mathbb{R},\qquad
\phi(x) = W_2\,\mathrm{GELU}(W_1 x + b_1) + b_2,
\quad W_1\in\mathbb{R}^{16},\ b_1\in\mathbb{R}^{16},\ W_2\in\mathbb{R}^{1\times 16},\ b_2\in\mathbb{R}.
\]

(`nn.Linear(1,16) -> GELU -> nn.Linear(16,1)`, default initialization.)
The score is broadcast across the chunk's query positions:

\[
\operatorname{time\_score}_{b,t,n} = \tilde{\phi}_{b,n}
= \tanh(\phi(f_{b,n}))\cdot 4.0,
\]

bounded in `(-4, 4)`. Finally

\[
\boxed{
\ell_{b,t,n}
= \frac{q_{b,t}\cdot K_{b,n}}{\sqrt{d_k}}
  - \lambda_{\text{age}}\, a_{b,n}
  + \tanh\!\big(\phi(\log(1+\Delta_{b,n}))\big)\cdot 4.0
}
\quad\in\mathbb{R}^{B\times C_s\times N}.
\]

Important properties of the implementation:

- `t_now` is the **chunk counter**, not a token index, and is identical for
  every token in the chunk. Thus `time_score` is constant across `t` within a
  chunk.
- Empty slots start at `ts = -1e6`; their `Δ` clamps to `1e6`, giving
  `log1p(1e6) ≈ 13.8155` before `phi` and `tanh` bounding.
- `phi` is not applied to per-token query offset; it only depends on slot age
  in chunk units.
- A novelty-inserted slot written during chunk `s` is stamped
  `ts = c + 1`, and the counter becomes `c + 1`; at the next chunk's read the
  new `t_now` equals that stamp, so `Δ = 0`. With `k` subsequent chunk reads,
  `Δ = k-1` for that unwritten-again slot. A slot that is only hit
  (reinforced) and not novelty-overwritten keeps its old timestamp; only
  novelty insertion updates timestamps.

The temporal term and age penalty apply to the same `N` slots, including empty
ones.

### 4.2 Thresholded read weights (`read_threshold = 0.5`)

`top_r_weights(logits)` with `read_threshold` not `None` computes, per
`(b,t)`:

\[
\tilde{\ell}_{b,t,n} =
\begin{cases}
\ell_{b,t,n}, & \ell_{b,t,n} \ge 0.5,\\
-\infty, & \ell_{b,t,n} < 0.5.
\end{cases}
\]

If at least one finite entry exists (at least one slot with logit `≥ 0.5`):

\[
\boxed{
W_{b,t,n}
= \frac{\exp(\ell_{b,t,n})\,\mathbf{1}[\ell_{b,t,n}\ge 0.5]}
       {\sum_{m=1}^{N}\exp(\ell_{b,t,m})\,\mathbf{1}[\ell_{b,t,m}\ge 0.5]}
}
\]

(softmax over all surviving slots; the count is adaptive and is **not**
capped at `top_r`; `top_r = 4` is inactive when `read_threshold` is set).
Equivalently, for the surviving set
`S_{b,t} = {n : \ell_{b,t,n} ≥ 0.5}` of size `|S_{b,t}| ≥ 1`,

\[
W_{b,t,n} = \frac{e^{\ell_{b,t,n}}}{\sum_{m\in S_{b,t}} e^{\ell_{b,t,m}}}\mathbf{1}[n\in S_{b,t}].
\]

If `S_{b,t} = ∅` (all logits below 0.5), the code substitutes all-zero logits
before softmax:

\[
\boxed{W_{b,t,n} = \frac{1}{N}\quad \forall n \in \{1,\dots,N\}.}
\]

So the "no relevant memory" case returns a uniform average over **all** `N`
slots (including empty slots with zero masks), not a zero read. `W` has shape
`(B, C_s, N)`, rows nonnegative and summing to 1.

For completeness, the non-m5 fixed-`top_r` fallback (when `read_threshold is
None`) computes `k = min(r, N)`, finds the `k`-th largest logit `κ`, masks to
`-∞` all logits `< κ`, and softmaxes. Because of `>= κ`, ties at the `k`-th
value can yield support larger than `k`. This branch is inactive for m5.

### 4.3 Retrieved mask, surprise, and read keys

Memory read:

\[
\boxed{
P^{\text{mem}}_{b,t,g}
= \sum_{n=1}^{N} W_{b,t,n}\, M_{\text{mem},b,n,g}
}
\quad\in\mathbb{R}^{B\times C_s\times G}.
\]

Surprise uses the **unthresholded** full logits `ℓ` (not `W` and not the
thresholded mask):

\[
\boxed{
s_{b,t}
= 1 - \max_{n=1..N}\operatorname{softmax}(\ell_{b,t,\cdot})_n
= 1 - \exp\!\left(\max_n \ell_{b,t,n} - \log\sum_{m=1}^{N} e^{\ell_{b,t,m}}\right)
}
\quad\in\mathbb{R}^{B\times C_s}.
\]

The code uses the logsumexp identity (mathematically identical to
`1 - max softmax`), avoiding materializing the full softmax. It lies in
`[0, 1 - 1/N]` for finite logits. Confidence is

\[
c^{\text{conf}}_{b,t} = 1 - s_{b,t} \in [1/N,\,1].
\]

`keys_read = mem.keys` is the pre-update key tensor `K` of shape
`(B, N, d_k)`; it is used for key alignment in §7.

In the reference path, `_read_raw` is called twice with identical arguments
(once explicitly to obtain `logits_s`, and once inside `read_chunk` to obtain
`W_s, P_mem_s`); it is deterministic and produces the same tensors. This is a
performance redundancy, not a mathematical difference.

---

## 5. Gate Fusion, STE Masks, and Co-Activation

### 5.1 Soft blended probability

For every token and gate block:

\[
\boxed{
P^s_{b,t,g}
= \beta_{b,t,g}\, P^{\text{tok}}_{b,t,g}
  + \big(1-\beta_{b,t,g}\big)\, P^{\text{mem}}_{b,t,g}
}
\quad\in\mathbb{R}^{B\times C_s\times G}.
\]

Since `β, P_tok, P_mem ∈ [0,1]`, `P^s ∈ [0,1]` is a convex combination.

### 5.2 Straight-through controller

`CircuitController(p_s)` with threshold `τ = 0.5` computes

\[
\mathrm{hard}_{b,t,g} = \mathbf{1}[P^s_{b,t,g} > \tau]\in\{0,1\}.
\]

The straight-through estimate is

\[
\boxed{
m^{\text{eff}}_{b,t,g}
= \mathrm{hard}_{b,t,g}
  + \big(P^s_{b,t,g} - \operatorname{sg}(P^s_{b,t,g})\big)
}
\quad\in\mathbb{R}^{B\times C_s\times G},
\]

where `sg` is the stop-gradient operator. In the forward pass
`P^s - sg(P^s) ≡ 0`, so the forward value is exactly binary; in the backward
pass the derivative with respect to `P^s` is 1 (identity STE), with zero
derivative through the hard threshold a.e.

The G-block mask is expanded to `D` channels by contiguous repeat-interleave
with block size `D/G = 12`:

\[
\boxed{
m^{\text{exp}}_{b,t,d}
= m^{\text{eff}}_{b,t,\lfloor d / (D/G)\rfloor}
}
\quad\in\mathbb{R}^{B\times C_s\times D},
\qquad
\texttt{m\_tilde\_s}=\texttt{repeat\_interleave}(m^{eff}, D/G, \text{dim}=-1).
\]

Equivalently the D mask is constant within each contiguous block of 12
channels. Its gradient with respect to `P^s` sums over the 12 channels of the
corresponding gate block.

The block code calls `m_eff_s, m_tilde_s = controller(P_s)`. For m5
(`dense=False`), both are computed; `m_eff_s` is stored in the block statistics
and used only for sparsity reporting, while **`m_tilde_s` is not used in the
co-activation branch** below.

For reference, in the non-m5 `dense=True` baseline, `m_eff_s` is all ones
shape `(B,C_s,G)` and `m_tilde_s` is all ones shape `(B,C_s,D)`.

### 5.3 Co-activation path (m5: `coactivate = True`, `use_memory = True`)

The output modulation is the additive co-activation of token routing and
memory routing. Compute two independent hard masks (each with its own STE)
from the two component probabilities:

\[
\begin{aligned}
(\_,\, m^{\text{tok-exp}}_s) &= \operatorname{Controller}(P^{\text{tok}}_s),\\
(\_,\, m^{\text{mem-exp}}_s) &= \operatorname{Controller}(P^{\text{mem}}_s).
\end{aligned}
\]

Here each expanded mask is built exactly as in §5.2 with threshold
`τ = 0.5` and repeat-interleave, but the gradient of
`m^{tok-exp}` flows back to `P_tok` through its STE, and the gradient of
`m^{mem-exp}` flows back to `P_mem` (and therefore to `W_s`/`Q_s`).

Confidence gain:

\[
\gamma^{\text{conf}}_{b,t}
= \operatorname{clamp}(1 - s_{b,t},\, 0,\, 1)_{b,t}
= c^{\text{conf}}_{b,t},
\qquad
\mathrm{gain}_{b,t,d} = \gamma^{\text{conf}}_{b,t},\quad \forall d.
\]

The current and memory modulations of the same candidate `U_s` are

\[
\begin{aligned}
U^{\text{current}}_{b,t,d} &= U_{s,b,t,d}\odot m^{\text{tok-exp}}_{b,t,d},\\
U^{\text{memory}}_{b,t,d}  &= U_{s,b,t,d}\odot m^{\text{mem-exp}}_{b,t,d},\\
\boxed{
\tilde{U}_{s,b,t,d}
= U^{\text{current}}_{b,t,d}
  + \gamma^{\text{conf}}_{b,t}\, U^{\text{memory}}_{b,t,d}
= U_{s,b,t,d}\Big(
    m^{\text{tok-exp}}_{b,t,d}
    + c^{\text{conf}}_{b,t}\, m^{\text{mem-exp}}_{b,t,d}
  \Big)
}
\end{aligned}
\]

Shape `(B, C_s, D)`. The effective per-channel coefficient can be `0`, `1`,
or `1 + c_conf ∈ (1,2]`; both paths reuse the **same** candidate tensor `U_s`
(no separate value projection for memory). Note `m^{tok-exp}` and
`m^{mem-exp}` are evaluated with thresholding on `P_tok` and `P_mem`
respectively; the blended thresholded mask `m_eff_s` from `P_s` is not used
here.

If `coactivate` is false (non-m5), the original path is
`U_tilde_s = U_s * m_tilde_s`.

---

## 6. Gated Linear Recurrence and Associative Scan

### 6.1 Recurrence

With `U_tilde_s` from §5.3 and `A_s = A[:, c0:c1]`, the additive input is

\[
\boxed{
b_{s,t} = (1 - A_{s,t}) \odot \tilde{U}_{s,t}
}
\quad\in\mathbb{R}^{B\times C_s\times D}.
\]

The recurrence over time is first-order, elementwise:

\[
\boxed{
h_t = A_t \odot h_{t-1} + b_t
= A_t \odot h_{t-1} + (1 - A_t)\odot \tilde{U}_t
}
\]

with `h_{-1} = h_0` (zero for fresh states; supplied carry for later chunks).
Placing the current chunk's outputs in a tensor `H_s ∈ R^{B×C_s×D}`,
`H_s[:, t]` is the state after consuming step `t` of the chunk. The chunk
carry is

\[
h_{\text{next}} = H_s[:, -1] \in \mathbb{R}^{B\times D}.
\]

This carry is *not* detached inside a block's chunk loop, so gradients flow
across chunk boundaries within one forward call. The returned `h_last` state
snapshot in `_core_forward` is detached, so `step` calls do not carry
autograd history across calls.

### 6.2 Associative operator and exact prefix scan

Define the elementary affine operator on `R^D`:

\[
F_{a,b}(x) = a \odot x + b.
\]

Composition of `(a_1,b_1)` (earlier) followed by `(a_2,b_2)` (later) is

\[
F_{a_2,b_2}\circ F_{a_1,b_1}(x)
= a_2\odot(a_1\odot x + b_1)+b_2
= (a_2\odot a_1)\odot x + (a_2\odot b_1 + b_2),
\]

so the associative binary operator used in the code is

\[
\boxed{
(a_L,b_L)\star(a_R,b_R)
= \big(a_L\odot a_R,\ a_R\odot b_L + b_R\big)
}
\]

with `(L)` applied before `(R)` (multiplication of `a` is commutative
elementwise; the `b` combination is ordered). Identity is `(1,0)`.

The inclusive prefix for time `t` is

\[
(A^{\text{pref}}_t, B^{\text{pref}}_t)
= (a_0,b_0)\star(a_1,b_1)\star\cdots\star(a_t,b_t),
\]

so

\[
h_t = A^{\text{pref}}_t \odot h_0 + B^{\text{pref}}_t.
\]

Explicitly, for `t ≥ 0`:

\[
A^{\text{pref}}_t = \prod_{j=0}^{t} A_j,
\qquad
B^{\text{pref}}_t
= \sum_{i=0}^{t}\left(\prod_{j=i+1}^{t} A_j\right)\odot b_i,
\qquad
\boxed{
h_t = \left(\prod_{j=0}^{t} A_j\right)\odot h_0
      + \sum_{i=0}^{t}\left(\prod_{j=i+1}^{t} A_j\right)\odot b_i
}
\]

with empty products equal to the multiplicative identity `1`.

`parallel_scan` implements this with a Hillis–Steele doubling scan. It starts
with `(A,B) = (a,b)` and for `d = 0, 1, ..., ceil(log2 T)-1` with
`offset = 2^d` combines position `t` (`≥ offset`) with position `t-offset`
(keeping the prefix positions `< offset` unchanged):

\[
\begin{aligned}
A^{(d+1)}_{:,t}
&= A^{(d)}_{:,t-\text{offset}} \odot A^{(d)}_{:,t},\\
B^{(d+1)}_{:,t}
&= A^{(d)}_{:,t}\odot B^{(d)}_{:,t-\text{offset}}
   + B^{(d)}_{:,t},
\qquad t\ge\text{offset},
\end{aligned}
\]

while positions `t < offset` retain their final prefix. This is exact without
divisions for arbitrary `T` (including non-powers of two) and `O(log T)`
sequential doublings. It works for `a ∈ (0,1]` and even `a=0` without NaNs.
For low-precision `a,b` (also `h0`), the scan upcasts to fp32 (or keeps
fp64/fp32), starts from `h0` and casts the result back to the input dtype.
Because the implementation is a pure composition of differentiable tensor
operations, its backward matches the sequential recurrence mathematically.

### 6.3 Chunked vs global scan equivalence

Partition the global sequence into consecutive chunks covering indices
`[c_0, c_1)`. In chunk `s`, let the input carry be
`h^{\text{in}}_s = h_{c_0-1}` (with `h_{-1}=h_0`). Applying the local scan
with initial state `h^{\text{in}}_s` gives, for `t ∈ [c_0, c_1)`,

\[
h^{\text{local}}_t
= \left(\prod_{j=c_0}^{t} A_j\right) h^{\text{in}}_s
  + \sum_{i=c_0}^{t}\left(\prod_{j=i+1}^{t} A_j\right)b_i.
\]

If the carry is set to the last value `h_{c_0-1} = h^{\text{local}}_{c_0-1}`
from the previous chunk, induction on `s` and `t` shows the resulting sequence
satisfies exactly the global recurrence

\[
h_t = A_t h_{t-1} + b_t,\qquad h_{-1}=h_0,\qquad t=0,\ldots,T-1.
\]

Associativity of `⋆` means the composed operator from chunk start to `t` is
partition-independent: in exact arithmetic a single global scan over all `T`
steps with initial `h_0` produces the identical `H`. The model's per-chunk
loop simply recomputes each chunk's prefix with the carried `h`. Although the
fused-scan documentation describes a single global kernel over the full `T`,
in `EIGRNBlock.forward` the scan function is called once **per chunk** on
`(B, C_s, D)` slices; this still yields the exact same algebraic recurrence
(chunk boundaries do not change the scan math; they only exist because the
memory read/write is chunked).

### 6.4 Fused Triton scan implementation

On CUDA, `fused_scan` uses `_FusedScanFunction` (a `torch.autograd.Function`)
that calls the Triton kernel `_fused_scan_kernel`. On CPU/non-CUDA it routes
directly to `parallel_scan`. The kernel:

- Grid `(B, ceil(D / BLOCK_D))`, with `BLOCK_D = next_power_of_2(min(D,32))`
  and `BLOCK_T = min(next_power_of_2(T), 256)`, `N_TILES = ceil(T/BLOCK_T)`.
- Each program owns a block of `BLOCK_D` features over all `T` time steps
  split into tiles of `BLOCK_T` rows; invalid rows are loaded with identity
  `(a=1,b=0)` and masked on store.
- Within a tile, `tl.associative_scan` over axis 0 with flattened combine
  `(aL,bL,aR,bR) = (aL*aR, aR*bL + bR)` computes local inclusive prefixes
  `(A_local,B_local)`.
- Across tiles it carries the composed operator `(A_acc,B_acc)` (initial
  `(1,0)`):

\[
A^{\text{full}} = A^{\text{local}} \odot A^{\text{acc}},\qquad
B^{\text{full}} = A^{\text{local}} \odot B^{\text{acc}} + B^{\text{local}},
\]

\[
H = A^{\text{full}}\odot h_0 + B^{\text{full}}.
\]

- After each tile, `(A_acc,B_acc)` is updated to the row at the last valid
  time index of that tile (using `tl.where`/`tl.sum`), handling partial last
  tiles.
- Low-precision inputs are upcast to fp32 before `_scan_forward`; output is
  cast back to input dtype. The forward saves original `(a,b,h0)` for
  backward.

The custom backward computes the exact discrete adjoint in fp32 for
low-precision. Let `g^{out}_t = ∂L/∂h_t` be the incoming gradient of the
output states (with `t = 0,...,T-1` inside the scanned chunk). Define the
reverse suffix adjoint

\[
g_{T-1} = g^{out}_{T-1},\qquad
\boxed{
g_t = g^{out}_t + A_{t+1}\odot g_{t+1}\quad (t=0,\dots,T-2)
}
\]

which is equivalently the total derivative `∂L/∂h_t` through the recurrence.
Then

\[
\boxed{
\frac{\partial L}{\partial b_t} = g_t,\qquad
\frac{\partial L}{\partial A_t} = g_t \odot h_{t-1},\qquad
\frac{\partial L}{\partial h_0} = A_0 \odot g_0
}
\]

with `h_{-1} = h_0`, where `h_{t-1}` is the exclusive forward prefix state
recomputed with `_hillis_steele_scan`:

\[
h_{-1}=h_0,\qquad
(A^{\text{pref}}_t,B^{\text{pref}}_t)
= \text{HillisSteele}(A_{0..t},b_{0..t}),\qquad
h_{t-1}=A^{\text{pref}}_{t-1}h_0+B^{\text{pref}}_{t-1}.
\]

The code implements the reverse suffix scan as a forward scan of the
time-reversed inputs: let `r_k = g^{out}_{T-1-k}` and
`w_0 = 0`, `w_k = A_{T-k}` for `k=1,...,T-1`; then
`f = parallel_scan(w, r, 0)` and `g = flip(f)` gives
`g_t = g^{out}_t + A_{t+1}g_{t+1}`. Gradients returned cast back to input
dtype. Note `∂L/∂h_0 = A_0 g_0` includes all future-time paths through the
total adjoint `g_0`.

---

## 7. Key Alignment, Statistics, and Auxiliary Losses

For the current chunk, using the **pre-update** memory keys `keys_read = K`:

\[
\boxed{
K^{\text{matched}}_{b,t,j}
= \sum_{n=1}^{N} W_{b,t,n}\, K_{\text{mem},b,n,j}
}
\quad\in\mathbb{R}^{B\times C_s\times d_k}.
\]

Read weights `W` are the thresholded sparse weights of §4.2 (not the hard
masks and not the blended probability). Then

\[
\cos_{b,t} = \operatorname{cos}\!\left(Q_{s,b,t},\, K^{\text{matched}}_{b,t}\right),
\qquad
\boxed{
\mathrm{cos}_{b,t}
= \left\langle
\frac{Q_{s,b,t}}{\max(\|Q_{s,b,t}\|_2,\varepsilon)},
\frac{K^{\text{matched}}_{b,t}}{\max(\|K^{\text{matched}}_{b,t}\|_2,\varepsilon)}
\right\rangle
}
\]

with `ε = 1e-6`, and confidence `conf_{b,t} = 1 - s_{b,t}`. If
`use_memory=False`, both `cos` and `conf` are zero tensors (m5 has
`use_memory=True`).

For each layer `l`, after concatenating chunks along time to length `T`, the
per-block statistics are:

\[
P^s \in \mathbb{R}^{B\times T\times G},\quad
m^{\text{eff}} \in \mathbb{R}^{B\times T\times G},\quad
\mathrm{cos}\in\mathbb{R}^{B\times T},\quad
\mathrm{conf}\in\mathbb{R}^{B\times T}.
\]

The auxiliary losses are scalar reductions over all layers:

\[
\boxed{
\mathcal{L}_{\text{sparse}}
= \lambda_{\text{sparse}}\sum_{l=1}^{L}
\left(\frac{1}{BTG}\sum_{b=1}^{B}\sum_{t=1}^{T}\sum_{g=1}^{G}
P^{s,(l)}_{b,t,g} - \rho_{\text{target}}\right)^2
}
\]

\[
\boxed{
\mathcal{L}_{\text{key\_align}}
= -\lambda_{\text{aux}}\sum_{l=1}^{L}
\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T}
\mathrm{cos}^{(l)}_{b,t}\,\mathrm{conf}^{(l)}_{b,t}
}
\]

with `λ_sparse=0.1`, `λ_aux=0.05`, `ρ_target=0.25`. Both use the soft
probabilities `P^s` and `cos·conf` so gradients flow to `beta`, the
projections, and the read path (through `W`, `P_mem`, etc.); the only
stop-gradient in `m_eff` is the STE hard threshold.

The model's `aux` dictionary returns exactly

\[
\texttt{aux} = \{\texttt{"sparse"}: \mathcal{L}_{\text{sparse}},\ 
                    \texttt{"key\_align"}: \mathcal{L}_{\text{key\_align}}\}.
\]

Thus λ weights are already applied inside `aux`. `train.py` computes total loss
`CE + aux_weight * (aux["sparse"] + aux["key_align"])`, with default
`--aux-weight = 0.0` (aux losses computed and returned but not applied to
training unless the flag is set). The `eigrn.py` module docstring mentions a
benchmark summing aux at weight `0.01`; that is not a default in `train.py`.

No separate age-regularization loss is computed; `lambda_age` is only the
recency penalty in the read logits.

---

## 8. Episodic Memory Write Path (m5 Reference `update_chunk`)

### 8.1 When the reference path is used

The fused-memory path is gated by

\[
\texttt{can\_fuse} =
\texttt{use\_fused\_memory}
\land \texttt{use\_memory}
\land \neg\texttt{temporal}
\land (\texttt{read\_threshold}=\mathrm{None})
\land (\texttt{write\_topk}=1)
\land (\texttt{write\_threshold}=0)
\land \neg\texttt{coactivate}.
\]

For m5 all flags are active, so `can_fuse = False`; every chunk executes the
reference `EpisodicMemoryBank.update_chunk` path exactly as below. (Fused
memory differences are summarized in §9.)

The call is

\[
\texttt{update\_chunk}(k_{\text{in}}=K_s,\ 
\texttt{m\_eff}=\texttt{write\_mask},\ 
W_s,\ s_s,\ \texttt{mem})
\]

where

\[
\texttt{write\_mask} =
\begin{cases}
P^{\text{tok}}_s, & \text{if coactivate (m5)},\\
P^s_s, & \text{otherwise}.
\end{cases}
\]

Thus for m5 the stored mask values are the **soft token-only routing
probabilities** `P_tok = σ(z W_c^T + b_c)` (not `P_s`, not `P_mem`, not the
hard `m_eff`). The comments explain the anti-collapse rationale: the bank is a
pure bottom-up content-to-circuit index.

Inputs per chunk:

- `k_in = K_s ∈ R^{B×C_s×d_k}` (RMS-normalized keys),
- `w = write_mask ∈ R^{B×C_s×G}` (m5: `P_tok`),
- `W = W_s ∈ R^{B×C_s×N}` (read weights),
- `surprise = s_s ∈ R^{B×C_s}` (computed in §4.3),
- state `(K, M, age, ts)` from the previous chunk.

Let the actual chunk length be `C_s = k_in.shape[1]` (not necessarily nominal
`C` on the last chunk; for `step`, `C_s = 1`).

### 8.2 Step 1 — Mask decay and age advance

\[
\boxed{
M^{\text{dec}}_{b,n,g} = \gamma^{C_s}\, M_{b,n,g},
\qquad
\mathrm{age}^{\text{adv}}_{b,n} = \mathrm{age}_{b,n} + C_s,
}
\qquad \gamma=0.95.
\]

`gamma` is per token; the exponent uses the actual chunk length `C_s`.

### 8.3 Step 2 — Slot reinforcement

Per-slot read mass across the chunk:

\[
w^{\text{slot}}_{b,n} = \sum_{t=1}^{C_s} W_{b,t,n}\in\mathbb{R}^{B\times N}.
\]

Match confidence (`reinforce`):

\[
r_{b,t} = \operatorname{clamp}(1 - s_{b,t},\,0,\,1)\in[0,1].
\]

Reinforcement increments (note `m_eff` argument is `write_mask`; for m5 it is
`P_tok`):

\[
\boxed{
dM_{b,n,g}
= \sum_{t=1}^{C_s} W_{b,t,n}\, w_{b,t,g}\, r_{b,t},
}
\qquad
\boxed{
dK_{b,n,j}
= \sum_{t=1}^{C_s} W_{b,t,n}\, k_{\text{in},b,t,j}\, r_{b,t}.
}
\]

So the chunk's attention weights scatter the chunk's (soft) write masks and
keys back onto the slots that were read, weighted by confidence
`1 - surprise`. A high-surprise chunk has `r ≈ 0` and thus little
reinforcement (its clean storage is via novelty insertion).

Update masks and keys:

\[
\boxed{
M^{\text{upd}}_{b,n,g}
= \operatorname{clamp}\!\left(M^{\text{dec}}_{b,n,g}
  + \eta\, dM_{b,n,g},\, 0,\, 1\right),
}
\qquad \eta = 0.3,
\]

\[
\boxed{
K^{\text{upd}}_{b,n}
= \operatorname{RMS}\!\left(K_{b,n} + \eta\, dK_{b,n}\right),
}
\]

with `RMS` the unit-RMS normalization of §1.3 (`eps=1e-6`), keeping every key
at L2 norm `sqrt(d_k)`.

Hit detection and age reset: define

\[
\mathrm{hit}_{b,n} = \mathbf{1}\!\left[w^{\text{slot}}_{b,n} > \varepsilon_{\text{hit}}\right],
\qquad \varepsilon_{\text{hit}} = 10^{-3},
\]

\[
\boxed{
\mathrm{age}^{\text{reset}}_{b,n}
= \begin{cases}
0, & \mathrm{hit}_{b,n}=1,\\
\mathrm{age}_{b,n} + C_s, & \mathrm{hit}_{b,n}=0.
\end{cases}
}
\]

Note `hit` uses the raw attention mass `W`, independent of `reinforce`.
A hit slot can still be evicted later in the same chunk if its reset age is
among the largest (§8.4 chooses oldest from ages after reset). For the
all-below-threshold uniform read of §4.2, each token spreads `1/N` on every
slot, so `w_slot = C_s/N`; with `N=128, C_s=256` this is `2 > 1e-3`, marking
every slot hit and resetting all ages.

### 8.4 Step 3 — Surprise-gated top-k novelty insertion and LRU eviction

Let initial reinforced state be

\[
\tilde K = K^{\text{upd}},\quad
\tilde M = M^{\text{upd}},\quad
\tilde a = \mathrm{age}^{\text{reset}},\quad
\tilde \tau = \mathrm{ts}\ \text{(cloned if present)}.
\]

Since `C_s > 0` and `write_topk = 3 > 1` or `write_threshold = 0.3 > 0`, the
multi-candidate branch runs:

\[
k_{\text{cand}} = \min(\texttt{write\_topk},\, C_s) = \min(3,C_s),
\]

\[
\{\mathrm{top\_vals}_{b,j},\ \mathrm{pos}_{b,j}\}_{j=0}^{k_{\text{cand}}-1}
= \operatorname{topk}\!\left(s_{b,\cdot},\, k_{\text{cand}},\, \text{largest}\right),
\]

i.e. the `k_cand` most surprising token positions in the chunk (sorted
descending), and the keep selector

\[
\boxed{
\mathrm{keep}_{b,j}
= \mathbf{1}\!\left[\mathrm{top\_vals}_{b,j} > \texttt{write\_threshold}\right]
= \mathbf{1}\!\left[\mathrm{top\_vals}_{b,j} > 0.3\right]
}
\quad\text{(strict inequality).}
\]

Boring chunks (no candidate with `surprise > 0.3`) write nothing. If only
`m < k_cand` candidates exceed threshold, only those top `m` (in descending
surprise order) write.

Eviction slots are the `k_cand` oldest slots according to the **post-hit-reset
ages**:

\[
\boxed{
\{\mathrm{evict}_{b,j}\}_{j=0}^{k_{\text{cand}}-1}
= \operatorname{topk}\!\left(\tilde a_{b,\cdot},\, k_{\text{cand}},\, \text{largest}\right).\text{indices}
}
\]

`sorted` descending by age (ties broken by torch implementation; ages are
floats). Slot indices are distinct within a chunk (`k_cand ≤ N` in m5:
`3 ≤ 128`). The `j`-th most surprising candidate is paired with the `j`-th
oldest slot. If `keep_{b,j}=0`, that candidate is a no-op and the paired slot
keeps its content/age/timestamp.

For each batch element `b` and each `j = 0,...,k_cand-1` in order, let
`p = pos_{b,j}`, `e = evict_{b,j}` and `sel = keep_{b,j}`. The candidate
values are

\[
\boxed{
k^*_{b,j} = \operatorname{RMS}\!\left(k_{\text{in},b,p}\right),
\qquad
m^*_{b,j} = w_{b,p},
}
\]

where `w = write_mask` (for m5 `P_tok`; values in `[0,1]`). Then, using
`where` so a non-selected candidate leaves the slot's current value
unchanged,

\[
\boxed{
\begin{aligned}
\tilde K_{b,e} &\leftarrow
\begin{cases}
k^*_{b,j} & \mathrm{sel}=1,\\
\tilde K_{b,e} & \mathrm{sel}=0,
\end{cases}
\\[2mm]
\tilde M_{b,e} &\leftarrow
\begin{cases}
m^*_{b,j} & \mathrm{sel}=1,\\
\tilde M_{b,e} & \mathrm{sel}=0,
\end{cases}
\\[2mm]
\tilde a_{b,e} &\leftarrow
\begin{cases}
0 & \mathrm{sel}=1,\\
\tilde a_{b,e} & \mathrm{sel}=0,
\end{cases}
\\[2mm]
\tilde \tau_{b,e} &\leftarrow
\begin{cases}
t_{\text{now}}^{\text{write}} & \mathrm{sel}=1,\\
\tilde \tau_{b,e} & \mathrm{sel}=0,
\end{cases}
\end{aligned}
}
\]

where the write timestamp is

\[
\boxed{
t_{\text{now}}^{\text{write}}
= \operatorname{float}(\texttt{step\_counter}) + 1.0
}
\]

computed once for the chunk before any candidate writes. Because all candidates
in a chunk are assigned the same chunk timestamp and are written to distinct
eviction slots, order among candidates affects only which descending-surprise
candidate receives which descending-age slot when some `keep` are false
(non-selected candidates skip their paired slot). For the special
`write_topk == 1` / single-candidate non-m5 path, the code does the same with
`n_cand=1`, candidate `argmax(surprise)`, and keep if `surprise > threshold`.

Finally the bank increments its global chunk counter:

\[
\texttt{step\_counter} \leftarrow \texttt{step\_counter} + 1.
\]

The returned next state is

\[
\texttt{MemoryState}(K=\tilde K,\ M=\tilde M,\ \mathrm{age}=\tilde a,\ \mathrm{ts}=\tilde\tau).
\]

Immediately after `update_chunk`, `EIGRNBlock.forward` executes

\[
\boxed{\texttt{mem} = \texttt{mem.detach()}}
\]

(and `LayerState` snapshots detach `h` and `mem` again in `_core_forward`).
Hence the memory update is purely forward-state construction for future
chunks: no gradient flows through the write history, through `k_in`,
`write_mask`, `W`, or `surprise` into the written keys/masks, and the carried
state across chunks is treated as a constant with respect to the loss. The
current chunk's read already used the pre-update detached state, so the
differentiable paths through memory in the current chunk are limited to
`Q_s` affecting `W_s`/`P_mem`/`surprise`/`K_matched`, and the confidence-gated
masks; the write branch itself is detached.

Also note the timestamps/ages are not updated by reinforcement except age hit
reset (timestamp is only updated on novelty insertion), and `step_counter` is
a per-block buffer not carried inside `MemoryState` and not persisted in
`state_dict` (`persistent=False`), so checkpoint reload resets it to zero while
`init_state` also does not reset it between calls.

---

## 9. Block Residual Stream and FFN

After all chunks of a block have been processed and their `H_s` concatenated
along time,

\[
y^{\text{rec}} \in \mathbb{R}^{B\times T\times D}
= \operatorname{concat}_{s=0}^{S-1} H_s,
\]

the block applies residual connection and Pre-Norm SwiGLU FFN:

\[
\boxed{
y_1 = x + y^{\text{rec}},
}
\]

\[
\boxed{
\operatorname{FFN}(u)
= W_{\text{down}}\!\left(
  \operatorname{SiLU}\!\left(W_{\text{gate}}\operatorname{RMSNorm}_2(u)\right)
  \odot W_{\text{up}}\operatorname{RMSNorm}_2(u)
\right),
}
\]

\[
y^{(l)} = y_1 + \operatorname{FFN}(y_1).
\]

Here `W_gate, W_up ∈ R^{M×D}`, `W_down ∈ R^{D×M}`, `M=4D=3072`, all bias-free;
`SiLU(v)=v⊙σ(v)`; `RMSNorm_2(u) = γ_2 ⊙ RMS(u)` with learned `γ_2∈R^D`
initialized ones. No dropout, no attention, no positional bias. If
`grad_checkpointing=True` and `self.training`, the FFN is computed via
`torch.utils.checkpoint.checkpoint(self._ffn, norm2(y), use_reentrant=False)`,
which is mathematically identical. The block returns
`(y^{(l)}, h_{\text{last per chunk}}, mem_{\text{last}}, stats)` where
`h_last` is the final chunk carry before detachment and `y` is the block
output (not the carry). `stats` holds concatenated `(P_s, m_eff, cos, conf)`
over the full `T` for aux losses/sparsity.

---

## 10. Final Norm, Tied Head, and Logits

After `L` blocks:

\[
x_{\text{final}} = \gamma_{\text{out}}\odot\operatorname{RMS}(x^{(L)})
= \operatorname{RMSNorm}_{\text{out}}(x^{(L)})\in\mathbb{R}^{B\times T\times D},
\]

with learned output norm weight initialized to ones. If `logit_slice` is
provided to `_core_forward` and `logit_slice < T`, only the last
`logit_slice` time positions are kept before the head (aux/sparsity were still
computed over the full `T`):

\[
x_{\text{head}} =
\begin{cases}
x_{\text{final}}[:, -k:], & \texttt{logit\_slice}=k<T,\\
x_{\text{final}}, & \text{otherwise}.
\end{cases}
\]

For m5 `tie_embeddings=True`, so `head=None` and logits are projected against
the input embedding matrix (no bias):

\[
\boxed{
\text{logits}_{b,i,v}
= \sum_{d=1}^{D} x_{\text{head},b,i,d}\, W_{E,v,d}
= \operatorname{linear}(x_{\text{head}}, W_E),
}
\qquad
\text{logits}\in\mathbb{R}^{B\times T'\times V}.
\]

If `tie_embeddings=False` (non-m5), `logits = x_head W_{\text{head}}^T`
with `W_head ∈ R^{V×D}` bias-free. No softmax or temperature is applied in
the model; cross-entropy is computed externally (in `train.py`/evaluation) as
`F.cross_entropy(logits.reshape(-1,V), targets.reshape(-1))`.

`forward_train(input_ids, targets, logit_slice=None)` accepts `targets` but
does not use it inside `EIGRN` (the loss is computed by the caller).

---

## 11. Execution Modes: `forward_train`, `prefill`, `step`, `get_sparsity`

All three modes call the same `_core_forward`, differing only in how `states`
is supplied and whether detached snapshots/aux are returned.

### 11.1 `forward_train(input_ids, targets, logit_slice=None)`

- Calls `_core_forward(input_ids, states=None, logit_slice=logit_slice)`.
- Fresh per-layer states: `h0=0_{B×D}`; fresh random `K_mem ~ RMS(N(0,1))`,
  zero masks, age ramp `0..N-1`, timestamps `-1e6`.
- Processes `S = ceil(T/C)` chunks of size `C=256` (last partial if `T` is not
  a multiple of `C`).
- Hidden carry `h` is differentiable across internal chunk boundaries; memory
  state is detached after each chunk's write. Returned snapshots are detached.
- Returns `(logits (B,T',V), aux {"sparse": scalar, "key_align": scalar})`,
  and records sparsity via `_record_sparsity(active_frac)`.
- It computes but discards returned `states_out`.

### 11.2 `prefill(input_ids)`

- Same `_core_forward(input_ids, states=None)` with full-sequence logits
  (no `logit_slice` argument exposed).
- Returns `(logits (B,T,V), states_out)`, where each returned
  `LayerState(h=(B,D), mem=...)` is detached.
- Records sparsity. Auxiliary losses are computed internally but not returned.

### 11.3 `step(token_id, states)`

- Accepts `token_id` of shape `(B,)` or `(B,1)` (`_core_forward` unsqueezes a
  1-D input to `(B,1)`).
- Supplied `states` are used as the initial `h` and memory for each layer;
  `_core_forward` does not detach them before use, but returns newly detached
  snapshots. Because `T=1`, the loop has `S=1` and the actual chunk length is
  `C_s=1` even though `cfg.chunk_size=256`. Therefore decay is `γ^1`, ages
  advance by 1, `topk` uses `min(3,1)=1`, one chunk timestamp is written, and
  `step_counter` advances by 1 per layer per token.
- Returns `(logits (B,1,V), new_states)` and records sparsity.
- Because returned `h` and `mem` are detached and `_core_forward` uses the
  supplied state tensors, each step is an independent autograd graph of
  constant size; state size stays `O(L (D + N d_k + N G + 2N))` independent of
  generated length.

### 11.4 Prefill vs step equivalence / non-equivalence

The test suite verifies `prefill` on a `chunk_size=1` model is bit-identical
(within `1e-5`) to `T` sequential `step` calls from identical initial states
(seeded identical memory keys). For m5's `chunk_size=256`, `prefill` is **not**
equivalent to token-by-token `step` for more than one token per chunk because:

- all queries in a chunk read the same pre-update memory state (before that
  chunk's writes),
- the chunk performs one decay exponent `γ^{C_s}` and age advance `C_s`,
- one top-3 surprise selection with a single chunk timestamp and one
  `step_counter += 1` happens per chunk rather than per token,
- within-chunk recurrence scan itself is causal and equals the sequential
  recurrence for fixed `(A_t,b_t)`; the difference is entirely in the chunked
  memory read/write/timestamp semantics,
- for `T=1`, both paths naturally have `C_s=1` and agree if states match.

Sparsity accounting does not change with mode (it uses actual chunk stats over
the full `T` of the call).

### 11.5 `get_sparsity()`

Per call, `_core_forward` combines the blocks' hard masks:

\[
\text{active\_sum} = \sum_{l=1}^{L}\sum_{b=1}^{B}\sum_{t=1}^{T}\sum_{g=1}^{G} m^{\text{eff},(l)}_{b,t,g},
\qquad
\text{active\_count} = L\,B\,T\,G,
\]

\[
\boxed{
\text{active\_frac}
= \frac{1}{LBTG}\sum_{l=1}^{L}\sum_{b=1}^{B}\sum_{t=1}^{T}\sum_{g=1}^{G}
\mathbf{1}\!\left[P^{s,(l)}_{b,t,g} > \tau\right]
}
\quad\in[0,1].
\]

(The STE extra term is exactly zero in the forward pass, so the hard forward
values are binary.) `active_frac` is detached and accumulated into
non-persistent buffers `_sparsity_sum` and `_sparsity_count`; `get_sparsity()`
returns

\[
\frac{\sum_{\text{calls}}\text{active\_frac}_{\text{call}}}
     {\#\text{calls}}
\]

(equal weight per forward/prefill/step call, not token-weighted across calls;
0.0 before any call). Under m5 `coactivate=True`, note that this metric counts
the **blended** mask `m_eff = 1[P_s > 0.5]`, although the actual recurrence
uses the two separate masks `m_tok_exp = repeat(1[P_tok>0.5])` and
`m_mem_exp = repeat(1[P_mem>0.5])`; thus it is a proxy diagnostic, not the
exact fraction of active channels used in `U_tilde`.

---

## 12. Fused Memory Path, Reference Equivalence, and Discrepancies

### 12.1 Fused path in `fused_memory.py`

The fused path is entered only when `can_fuse=True` (never for m5). Its math
is:

- `fused_logits(q, keys, ages, d_k, lambda_age)` computes
  \[
  \ell_{b,t,n} = \frac{q_{b,t}\cdot K_{b,n}}{\sqrt{d_k}} - \lambda_{\text{age}} a_{b,n}
  \]
  via a Triton kernel (`input_precision="ieee"`) on CUDA or an exact PyTorch
  einsum fallback on CPU/no-Triton. No temporal term, no timestamps. Its
  autograd Function differentiates w.r.t. `q` only:
  \[
  \frac{\partial L}{\partial q_{b,t}} = \sum_n \frac{\partial L}{\partial \ell_{b,t,n}}\frac{K_{b,n}}{\sqrt{d_k}},
  \]
  treating `keys` and `ages` as detached constants (matches the reference in
  the model where carried state is detached).
- `_top_r_softmax` is the fixed-`top_r` softmax of §4.2 (ties `>= κ`
  included), identical to `top_r_weights` with `read_threshold=None`.
- `P_mem = W @ M`, `surprise = 1 - max(softmax(logits))` computed explicitly
  rather than via logsumexp (mathematically identical up to floating rounding).
- The update computes exactly §8.2–§8.3 decay/age, reinforcement, hit reset,
  and single-candidate novelty insertion with `cand_idx = argmax(surprise)`
  and **always** writing (no threshold) to `oldest = argmax(new_ages)`;
  `new_state` is returned detached. It has no timestamps and no step-counter
  increment (the block manually increments `self.memory.step_counter += 1`
  after the call).

Within `EIGRNBlock`, when `can_fuse=True` it first computes `logits_s` via
`fused_logits`, `W_s` via `memory.top_r_weights`, `P_mem_s`, `surprise_s` via
`memory.surprise`, then later calls `fused_read_update`, which recomputes the
same read/W/P_mem/surprise internally (returns `_kw, _pm, _surp` discarded).
The model passes soft `write_mask = P_s` (since `coactivate=False` when
fused is allowed) to `fused_read_update`, matching `update_chunk`'s soft mask
convention.

### 12.2 Discrepancies / documentation mismatches to keep in mind

1. **`chunk_size` doc mismatch**: `eigrn.py` design notes say `C=64`;
   `EIGRNConfig.chunk_size` is `256` and `config.py` does not override it, so
   m5 runs with `C=256`. All equations/data in this document use `C=256`.
2. **`use_fused_memory=True` is inert for m5**: the feature-flag guard
   disables the fused read/update path whenever any of temporal,
   `read_threshold`, `write_topk>1`, `write_threshold>0`, or `coactivate` is
   on; m5 has all of them, so the exact reference path (§4–§8) is used.
3. **Fused scan is called per chunk, not once over full `T`**: `fused_scan`'s
   docstring advertises a single global kernel replacing the per-chunk Python
   loop, but `EIGRNBlock.forward` still loops `S` chunks and calls
   `scan_fn(A_s,b_s,h)` inside each iteration. Math remains equivalent, but
   launch structure is per chunk.
4. **`use_fused_scan=True`** means on CUDA each chunk uses the custom Triton
   autograd function; on CPU it falls back to `parallel_scan`. `/m5` counts on
   Triton only when CUDA tensors are used.
5. **Reference vs fused memory missing features**: fused memory implements
   only fixed top-`r` read, no temporal timestamps/`phi`, no thresholded read,
   no surprise-gated multi-write/threshold, no coactivate, no timestamps
   state, and its novelty insertion always overwrites the oldest slot with the
   single argmax-surprise token after hit resets. It is guarded off for m5,
   so there is no semantic difference in m5, but any optimization must
   preserve the reference semantics.
6. **Fused read redundancy**: even when fused is enabled, the block's forward
   read and `fused_read_update` both compute logits/W/P_mem/surprise (the
   latter's returns are ignored); reference path also calls `_read_raw` twice
   (explicitly and inside `read_chunk`).
7. **Fused `fused_logits` dtypes**: Triton path allocates fp32 output and
   dot-accumulates with `input_precision="ieee"`, while inputs are loaded in
   their tensor dtype (it does not explicitly upcast `q`/`keys` before the
   kernel); fallback uses `torch.einsum`. Low-precision autocast behavior may
   differ slightly in rounding from reference `einsum` (m5 doesn't use it).
8. **`top_r_weights` docstring** says the threshold branch returns both
   weights and surviving-slot count; the implementation returns only the
   softmax weight tensor (`W`). Callers use only `W`.
9. **`update_chunk` parameter name `m_eff`** is misleading: in EIGRN it
   receives soft `write_mask` (`P_s` or, under coactivate, `P_tok`), not the
   hard STE `m_eff`. `fused_read_update`'s documentation similarly calls its
   argument STE masks while the model passes soft `P_s`.
10. **Co-activation dead mask**: `m_tilde_s` and `m_eff_s` are computed from
    blended `P_s` even when `coactivate=True`, but `U_tilde` uses only
    `m_tok_exp`/`m_mem_exp` from `P_tok`/`P_mem`; `m_tilde_s` is unused and
    `m_eff_s` only feeds sparsity/sparse statistics.
11. **Sparsity metric is a proxy under m5**: it measures `1[P_s>0.5]` over
    `G` blocks, not the active channels from `m_tok_exp`/`m_mem_exp` and not
    the D-expanded masks.
12. **`step_counter` is external mutable state**: per-layer buffer,
    `persistent=False`, not reset by `init_state`, not included in
    `MemoryState`/`LayerState`, and incremented once per chunk in either
    `update_chunk` (reference) or manually in the block (fused). This affects
    the temporal `t_now`/timestamps (in chunk units) across calls and
    checkpoint reloads; timestamps only advance on novelty writes, not on
    reinforcement/hit resets.
13. **Initial-state randomness**: memory keys are random at `init_state`;
    `forward_train`/`prefill` with `states=None` create fresh random keys, so
    seeding is required for reproducibility. No RNG is in the model otherwise
    (no dropout).
14. **No positional embeddings**: `max_seq_len` is unused; order is encoded
    only through the recurrence and chunked memory.
15. **Targets unused**: `forward_train` ignores `targets`; CE and aux weighting
    are done by training code. Default `train.py --aux-weight=0.0`, while
    `eigrn.py` docstring mentions a benchmark weight `0.01`; aux dict already
    has `λ_sparse`/`λ_aux` baked in.
16. **`_rms_norm` epsilon placement**: `x / sqrt(mean(x^2) + eps)` (eps
    `1e-6` inside sqrt), not `x / (sqrt(mean(x^2)) + eps)`. Cosine uses
    `F.normalize(..., eps=1e-6)`.
17. **Strict vs non-strict comparisons**: read threshold keeps `ℓ >= 0.5`;
    STE hard gate uses `P^s > 0.5`; write threshold keeps `surprise > 0.3`;
    `hit` uses `w_slot > 1e-3`; `write_topk` ties resolved by `torch.topk`
    (not guaranteed stable); ages eviction uses `torch.topk` with ties also
    implementation-dependent.
18. **Steady-state causal property / chunking**: the recurrence is causal
    within a chunk, and reads use only pre-chunk memory, so no future-token
    leakage in logits; but outputs are chunking-dependent because memory
    reads/writes are chunk-level. `forward_train` with `C=256` and token-level
    `step` decoding have different memory-timing semantics (§11.4). The
    equivalence test only covers `chunk_size=1` prefill vs step.
19. **All-below-threshold read**: returns uniform weights over all `N` slots
    (not zeros), which means `P_mem` is the average mask across all slots and
    all slots may satisfy `hit` (for `C_s/N > 1e-3`) and have ages reset; also
    the uniform branch replaces logits with constants, so `W` has no gradient
    through `Q` in that branch (though `surprise` still does).
20. **Fused scan mathematical vs floating equivalence**: chunked/global scan
    is exact in exact arithmetic; Triton tiling and fp32 upcast/cast can
    differ from naive sequential/PyTorch by normal floating rounding (`~1e-5`
    tolerances in tests). Backward custom adjoint uses PyTorch `parallel_scan`
    recomputation, not the kernel; it matches sequential recurrence gradients
    mathematically.

---

## 13. Compact End-to-End Algorithm (m5, one block per layer)

For each layer `l`:

1. `z = RMSNorm1(x)`.
2. `U = W_u z`, `A = σ(W_a z)`, `Q = RMS(W_q z)`,
   `K = RMS(W_k z)`, `P_tok = σ(W_c z + b_c)`,
   `beta = σ(W_beta z + b_beta)`.
3. Initialize/retrieve `h` (`(B,D)`) and memory state
   `(K_mem, M_mem, age, ts)`; fresh state has zero `h`, random RMS keys,
   zero masks, age ramp `0..N-1`, timestamps `-1e6`.
4. For `s = 0,...,S-1` (chunk `[c0,c1)` of length `C_s`):
   1. Read with `q=Q_s`, `K_mem`, `age`, `ts`:
      \[
      \ell_{b,t,n} = \frac{q_{b,t}\cdot K_{b,n}}{\sqrt{d_k}}
      - 10^{-3} a_{b,n}
      + 4\tanh\big(\phi(\log(1+\operatorname{clamp}(t_{\rm now}-\tau_{b,n},0,10^6)))\big).
      \]
      Thresholded softmax with `ℓ>=0.5`, uniform fallback if none:
      `W_s ∈ R^{B×C_s×N}`.
      `P_mem = W_s @ M_mem`, `s = 1 - max softmax(ℓ)` (full logits).
   2. Blend `P_s = beta_s ⊙ P_tok_s + (1-beta_s) ⊙ P_mem_s`.
      STE hard masks from `P_tok_s`, `P_mem_s`, `P_s` with threshold `0.5`
      and repeat-interleave `G -> D`:
      \[
      \tilde U_s = U_s \odot m^{\rm tok,exp}_s
      + (1-s_s)\odot U_s\odot m^{\rm mem,exp}_s.
      \]
   3. `b_s = (1-A_s) ⊙ \tilde U_s`.
      Scan `H_s = scan(A_s, b_s, h)` where
      `h_t = A_{s,t} h_{t-1} + b_{s,t}`; carry `h = H_s[:,-1]`.
   4. `K_matched = W_s @ K_mem`; `cos_s = cosine(Q_s,K_matched)`;
      `conf_s = 1-s_s` (stats).
   5. Update memory:
      \[
      M_{\rm dec} = 0.95^{C_s} M_{\rm mem},\quad
      a_{\rm adv}=a+C_s;
      \]
      \[
      dM = W_s^T (P^{\rm tok}_s \odot r),\quad
      dK = W_s^T (K_s \odot r),\quad r=1-s_s;
      \]
      \[
      M_{\rm upd} = \mathrm{clamp}(M_{\rm dec}+0.3\,dM,0,1),\quad
      K_{\rm upd}=\mathrm{RMS}(K_{\rm mem}+0.3\,dK);
      \]
      reset ages on `w_slot[sum over t of W_s] > 1e-3`;
      top `min(3,C_s)` surprises, keep if `>0.3`, overwrite paired oldest ages
      (`topk` largest) with `RMS(K_s[pos])`, `P_tok_s[pos]`, age `0`,
      timestamp `step_counter+1`; then `step_counter += 1`.
      Detach new memory state.
   6. Concatenate `H_s` and stats.
5. `y = x + concat(H_s)`; `y = y + FFN(RMSNorm2(y))` where
   `FFN(u)=W_down(SiLU(W_gate u)⊙W_up u)`.
6. Final `x = RMSNorm_out(x)`; tied logits `x @ W_E^T`.

Aux: `sparse = 0.1 * Σ_l (mean(P_s)-0.25)^2`,
`key_align = -0.05 * Σ_l mean(cos * conf)`;
sparsity tracked via `mean_{l,b,t,g} 1[P_s>0.5]` running average.

---

## 14. Validation Notes

The equations above were checked with a short CPU-only script (no GPU lock
needed, no shared source edited) run as:

```bash
PYTHONPATH=stage9/src eigrn/.venv/bin/python - <<'PY'
# loaded eigrn_human_config(); built a tiny m5-flag model (d=32, layers=2,
# g_blocks=8, d_k=8, slots=8, chunk=4) and ran forward_train on (2,10)
# tokens; compared thresholded read weights against the explicit formula
# including the uniform all-below-threshold fallback; compared chunked
# parallel_scan with a global scan on (2,10,5); checked the STE controller
# and repeat_interleave expansion; reproduced the temporal logit formula
# (sim - lambda_age*age + 4*tanh(phi(log1p(clamp(t_now-ts,0,1e6)))))
# and the full one-chunk update (decay, confidence-gated reinforcement,
# hit age reset, top-3 surprise threshold insertion, LRU oldest eviction,
# chunk timestamp, and step_counter increment).
PY
```

Result: `ALL CPU VALIDATION CHECKS PASSED`. Key observed canonical config from
`eigrn_human_config()`: `d_model=768, n_layers=16, g_blocks=64, d_k=64,
n_slots=128, top_r=4, chunk_size=256, temporal=True, read_threshold=0.5,
write_topk=3, write_threshold=0.3, coactivate=True, use_fused_scan=True,
use_fused_memory=True`; tiny-model `forward_train` returned logits shape
`(2,10,64)`, scalar `sparse`/`key_align` aux values, and sparsity in `[0,1]`.
No GPU throughput or Triton-kernel validation was performed because m5 takes
the reference memory path and the scan equations are algebraically independent
of the kernel backend; GPU checks can be added later under
`stage9/tools/gpu_lock.py run ...`.

---

*End of exact specification.*
