# Matrix / Tensor-Contraction Reformulation of EIGRN-Human (Stage 9, m5)

Status: mathematical analysis + verified CPU algebra (`math_matrix_parallel_proto.py`)
+ short locked-GPU micro-validation (`math_matrix_parallel_gpucheck.py`).
No files under `stage9/src/` were modified.

The goal is to express every EIGRN-Human stage as dense / batched matrix
contractions with shapes suitable for cuBLAS / SDPA-class kernels, and to
separate what is **exactly** reorderable from what requires a **labeled
approximation**.  In short: almost all FLOPs in m5 are already dense GEMMs
(projections, SwiGLU FFN, vocab head).  The episodic memory stages are also
dense contractions once duplicates are removed and the two value projections
are augmented into one GEMM.  The true non-GEMM pieces are (a) the
elementwise diagonal recurrence, (b) thresholding / STE gates, (c) top-k
surprise / LRU selection, (d) one scatter into memory state, and (e) Python
chunk/candidate loops + many tiny kernel launches.  Those dominate wall time
long before tensor-core FLOPs do.

---

## 0. Canonical configuration, notation, arithmetic baseline

From `stage9/src/stage9/config.py` (`EIGRN_HUMAN_CFG` + `EIGRN_HUMAN_FLAGS`):

| symbol | meaning | m5 value |
|---|---|---:|
| $V$ | vocabulary | 16,384 |
| $D$ | `d_model` | 768 |
| $L$ | `n_layers` | 16 |
| $G$ | `g_blocks` | 64 |
| $b = D/G$ | channels per gate block | 12 |
| $d_k$ | key/query dim | 64 |
| $N$ | memory slots | 128 |
| $r$ | `top_r` (unused by m5 threshold read) | 4 |
| $C$ | `chunk_size` | **256** (config default) |
| $F = 4D$ | SwiGLU hidden | 3,072 |
| $\tau$ | gate binarisation | 0.5 |
| $\gamma$ | mask decay per token ($\gamma^C$ per chunk) | 0.95 |
| $\eta$ | reinforcement rate | 0.3 |
| $\lambda_{\text{age}}$ | recency penalty | $10^{-3}$ |
| `read_threshold` | m5 read threshold | 0.5 |
| `write_topk` | candidates per chunk | 3 |
| `write_threshold` | surprise drop threshold | 0.3 |
| temporal | learned relative-time scoring | on |
| coactivate | additive current+memory path | on |

Training defaults from `train.py`: micro-batch $B=5$, block size $T=1024$,
precision bf16 autocast.  Thus $B T = 5120$ token rows per microbatch and
$S = T/C = 4$ chunks per layer (with the stale docstring value $C=64$ one
would have $S=16$; all formulas below are given for general $C$, with
numerical examples for $C=256$).

**Important config note.**  `eigrn.py`'s module docstring and the benchmark
notes say $C=64$, but `EIGRNConfig.chunk_size = 256` and `config.py` does not
override it, so Stage 9's canonical `make_eigrn_human()` uses $C=256$.  This
changes $S$, per-chunk GEMM sizes, and the number of sequential memory
updates by $4\times$.  It is flagged here because it affects every latency
estimate.

**RTX 5070 Ti planning assumptions** (hardware busy, so only short locked
micro-tests were run): GDDR7 bandwidth $\approx 896$ GB/s, FP32 CUDA
$\approx 44$ TFLOP/s, dense BF16 tensor cores on the order of
150–200 TFLOP/s peak.  All "compute floor" numbers below use 150 TFLOP/s and
896 GB/s; treat them as order-of-magnitude bounds, not benchmarks.

**FLOP convention**: one GEMM $(M,K)\times(K,N)$ is $2MKN$ FLOPs; elementwise
ops are counted as ~1–3 FLOPs/element and are bandwidth-bound, not
compute-bound.

### 0.1 Dense FLOP budget per forward microbatch ($B=5,T=1024,C=256$)

| component | shape (per layer) | FLOPs / layer | FLOPs / 16 layers |
|---|---|---:|---:|
| 6 token projections | $(5120,768)\times(768,1792)$ | 14.09 G | 225.5 G |
| SwiGLU FFN | $(5120,768)\to(5120,3072)\to(5120,768)$ | 72.47 G | 1,159.5 G |
| vocab head (tied) | $(5120,768)\times(768,16384)$ | n/a (1/layer once) | 128.9 G |
| memory read+write GEMMs | 5 contractions / chunk × 4 chunks | 0.419 G | 6.71 G |
| recurrence (elementwise) | $(5,1024,768)$ | 0.0079 G | 0.126 G |
| **total dense GEMMs** | | | **~1.52 TFLOPs** |

So **>99.5% of the FLOPs are in GEMMs that already look transformer-like**
(projections, FFN, head).  Memory contractions are only 0.4% of FLOPs, and
the recurrence is ~0.01%.  Backward is roughly $2\times$ forward, so an
optimized step is ~4.5 TFLOPs/microbatch; at 150 TFLOP/s that is ~30 ms of
tensor-core work for 5120 tokens (~170k tok/s compute floor, ~60–80k tok/s
at realistic 35–50% GEMM efficiency).  The baseline m2 EIGRN ran at ~28k
tok/s while transformer m0 ran at ~51k tok/s in the same benchmark family.
The gap is therefore **not FLOPs** — it is kernel-launch / Python-loop /
small-shape latency, plus memory-state sequentiality.

Measured eager single-layer forward on the 5070 Ti (fp32, no compile,
$B=5,T=1024,C=256$, m5 flags; see §7): reference **11.45 ms/layer**, of which
FFN alone 3.39 ms, eager Hillis-Steele scan ~1.0 ms (chunked), read ~0.33 ms
per chunk, and the remainder is gating / controller / write / small kernels.
bf16 autocast reduces a layer to 9.77 ms reference / 8.04 ms prototype.
Extrapolated 16-layer eager forward is ~150–180 ms, which explains why a
135M model with only 1.52 TFLOPs is launch-bound rather than compute-bound.

---

## 1. Gated linear recurrence: lower-triangular inverse, block prefix product, associative scan, and chunkwise dual GEMMs

### 1.1 Definition

Per layer, with input $x\in\mathbb{R}^{B\times T\times D}$ and
$z=\mathrm{RMSNorm}(x)$:

$$
A_t=\sigma(W_a z_t)\in(0,1)^D,\qquad
U_t=W_u z_t,\qquad
b_t=(1-A_t)\odot \tilde U_t
$$
$$
h_t = A_t\odot h_{t-1}+b_t,\qquad h_{-1}=h_0\in\mathbb{R}^{B\times D},
\qquad H_t=h_t\in\mathbb{R}^{B\times T\times D}.
$$

The recurrence is **channel-diagonal**: there is no mixing across $d$.  It is
$B\cdot D$ independent scalar first-order linear recurrences of length $T$.
That single fact controls all matrix formulations: any exact transfer matrix
is indexed by channel $d$ and is not shared across $D$.

### 1.2 Lower-triangular operator / matrix-inverse form

Let $S_T$ be the one-step subdiagonal shift matrix
$(S_T)_{t,t-1}=1$ ($t=1,\ldots,T-1$).  Stacking time gives, per $(b,d)$:

$$
(I-\operatorname{diag}(a)S_T)\,h = b + a_0 h_0 e_0
$$
$$
h = (I-\operatorname{diag}(a)S_T)^{-1}(b + a_0 h_0 e_0)
$$

since $M=\operatorname{diag}(a)S_T$ is strictly lower triangular, its inverse
is the finite Neumann series $I+M+M^2+\dots+M^{T-1}$.  Entrywise, with
$P_t=\prod_{j=0}^{t}a_j$ and $P_{-1}=1$:

$$
L_A[t,s]=\prod_{j=s+1}^{t}a_j=\frac{P_t}{P_s}\quad(s\le t),
\qquad
H_t=P_t h_0+\sum_{s=0}^{t}L_A[t,s]\,b_s .
$$

Matrix shape: $L_A\in\mathbb{R}^{T\times T}$ **per** $(b,d)$ channel (or
conceptually $L_A[t,s,d]$ of shape $(B,T,T,D)$).  Applying it is a batched
lower-triangular matvec per channel:
$\mathrm{trsm}(I-\operatorname{diag}(a)S,\;b+a_0h_0e_0)$.

- **FLOPs** (dense triangular solve per channel): $\tfrac12 B D T^2$ MACs
  $= B D T^2$ FLOPs.  At $B=5,T=1024,D=768$: ~4.0 GFLOPs/layer, ~64.5 GFLOPs
  for 16 layers forward — nontrivial but small vs the 1.5 TFLOPs of dense
  layers.  Blocked to $C=256$ this becomes $B D T C$ FLOPs/layer (1.0 GFLOPs
  per layer, 16.1 GFLOPs all layers) if the triangular structure is exploited
  (2× if a full $C\times C$ matmul is used).
- **Memory**: materialising $L_A$ is $B D T^2$ elements ($5\cdot768\cdot
  1024^2\approx4.0$G elements, 16 GB fp32) for full $T$; even chunked at
  $C=256$ it is $B D C^2 = 5\cdot768\cdot256^2 \approx 251.7$M elements
  (1.0 GB fp32 / 0.5 GB bf16) **per chunk**.  Materialising the transfer
  coefficients is therefore infeasible; they must be generated on-chip.
- **Numerics**: $P_t/P_s$ underflows catastrophically for $a_t\in(0,1)$ over
  hundreds of steps (e.g. $\gamma^{256}$ is already $10^{-6}$); full-$T$
  ratio form is unstable unless done in fp64 or in small blocks with
  rescaling.  This is why the production code uses the division-free
  associative-operator scan.

### 1.3 Blockwise prefix product / chunked transfer

Partition $T$ into $S=\lceil T/C\rceil$ chunks of length $C$ (last possibly
short).  For chunk $s$, define the local lower-triangular transfer
$L_s\in\mathbb{R}^{C\times C}$ per channel with

$$
(L_s)_{t,\tau}=\prod_{j=\tau+1}^{t}a_{s,j}\quad(0\le \tau\le t<C),
$$

local zero-state output $q_s=L_s b_s$, and chunk operator
$(A_s,B_s)$ where $A_s=\prod_{j=0}^{C-1}a_{s,j}\in\mathbb{R}^{B\times D}$
and $B_s=(q_s)_{C-1}\in\mathbb{R}^{B\times D}$.  The recurrence across
chunks is again the same scalar recurrence with $S$ steps:

$$
h^{\text{end}}_s = A_s h^{\text{end}}_{s-1}+B_s .
$$

This is an associative scan of length $S$ (elementwise on $(A_s,B_s)$), not
length $T$.  Shape of chunk state operators: $(B,S,D)$; shape of local
transfer coefficients if generated: $(B,D,C,C)$ per chunk.

### 1.4 The chunk-parallel dual form as GEMMs

Inside a chunk, using cumulative products $P_t=\prod_{j=0}^t a_j$ (numerically
safe only for modest $C$ or in fp64 / with per-block rescaling):

$$
c_\tau=\frac{b_\tau}{P_\tau},\qquad
\ell_t=\sum_{\tau=0}^{t} c_\tau,\qquad
H_t=P_t\,(h^{\text{start}}+\ell_t).
$$

The triangular contraction is a matrix product:

$$
\ell = L_{\text{unit}}\;c,\qquad
L_{\text{unit}}[t,\tau]=\mathbf{1}[\tau\le t]\in\mathbb{R}^{C\times C}.
$$

- If $P_t$ is per-channel, $L_{\text{unit}}$ is **shared across channels**,
  so after permuting $(b,d)$ into a batch axis this is
  $\mathrm{bmm}\big((BD,C,C),(BD,C,1)\big)$ — a batched GEMM with $N=1$
  (batched GEMV), which is memory-bound and does **not** use tensor cores
  well: it reads $B D C^2$ coefficients/scaled inputs per chunk.  At
  $C=256$, $B=5,D=768$ that is 252M elements/chunk of coefficient traffic if
  the expanded operator is materialized (fp32: 1 GB/chunk ×4 chunks ×16
  layers = 64 GB forward -> ~70 ms at 896 GB/s).  Fusing the generation and
  contraction in SRAM is mandatory if this path is used.
- If one additionally **ties/approximates the forget gate across channels**
  so $a_t$ has only $G$ or 1 distinct value per token (e.g. shared within
  each 12-channel gate block, or scalar per token), then $L$ is shared over
  channel blocks and the contraction becomes a true batched GEMM
  $(B\cdot G, C, C)\times(B\cdot G, C, b)$ (with $b=12$, or $N=D=768$ if a
  global scalar gate is used).  FLOPs $2 B D T C$ per layer
  (2.0 GFLOPs/layer at $C=256$ full-square; 0.5 GFLOPs/layer at $C=64$) but
  now with tensor-core-friendly $M=C,K=C,N=12\text{--}768$.  This is the key
  **labelled approximation** (§6, Variant B): gate tying changes the model
  unless trained/retrained, and at $C=256$ the transfer-matrix materialization
  cost is still large unless fused.
- A tensor-train / low-rank decomposition of $A_t$ or a shared scalar gate
  is the only way to make the diagonal recurrence a genuine dense GEMM.  With
  independent per-channel gates, the exact operator is block-diagonal over
  $D$, and no dense GEMM can have better asymptotic cost than the diagonal
  scan without expanding $D$ into the coefficient tensor.

### 1.5 Comparison with associative scan (what the code does)

The associative operator is

$$
(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,\;a_2b_1+b_2),
$$

and the inclusive prefix yields $H_t=A^{\text{pref}}_t h_0+B^{\text{pref}}_t$.

- **Sequential**: $O(BTD)$ work, depth $T$, bandwidth-optimal (read/write
  each $a,b,H$ once, 3 tensors = $3\cdot BTD$ elements).
- **Hillis–Steele doubling** (`associative_scan.parallel_scan`): $O(BTD\log
  C)$ elementwise work, depth $\log C$; implementation uses
  `torch.cat` at every level, so each level allocates two full
  $(B,C,D)$ tensors.  At $C=256$, 8 levels: ~8 passes over 2 arrays; per
  layer (4 chunks) ~500 MB of traffic; ~1.0 ms/layer measured eager on GPU.
- **Blelloch / work-efficient scan**: $O(BTD)$ work, depth $2\log C$;
  better if implemented as a single fused kernel.
- **Triton `fused_scan`**: one launch per full sequence, $O(BTD)$ memory
  traffic (~3 passes) if the kernel internally does a tile-local scan with
  carry.  Its backward, however, currently calls the PyTorch
  `parallel_scan`/`_hillis_steele_scan` reference, re-introducing
  $O(\log T)$ cat allocations during training.
- **Chunked dual GEMM**: $O(B D T C)$ FLOPs (or $O(B D T C)$ coefficient
  traffic if unfused), depth $O(\log S)$ plus GEMM; turns recurrence work
  into dense matmuls but only wins if gates are shared (approximation) or
  if the transfer matrix is computed in SRAM and the contraction is fused.
  For $C=64$ the extra FLOPs are small (8 GFLOPs all layers forward), but
  memory traffic and $N=1$ GEMV shape are the blockers.

### 1.6 What currently breaks the matrix form

1. `EIGRNBlock.forward` loops over $S$ chunks in Python and calls
   `parallel_scan`/`fused_scan` **per chunk** (`eigrn.py:363-441`), carrying
   `h` in Python.  `fused_scan`'s docstring advertises one global scan but the
   block only passes `(B, C, D)` slices.
2. `parallel_scan`'s `torch.cat` doubling scan allocates at every depth;
   backward of `fused_scan` recomputes forward states with the same
   PyTorch Hillis–Steele scan (`fused_scan.py:263`).
3. The recurrence is diagonal in $D$, so there is no dense $D\times D$
   mixing to exploit; trying to force GEMMs via materialized $C\times C$
   per-channel matrices is memory-prohibitive.

### 1.7 Exact reordering / recommended implementation

Crucially, **the memory state evolution in a layer does not depend on $h$**:
read uses $Q,K$ from the layer input, write uses $K$, `write_mask` (either
$P_s$ derived from read probabilities or $P_t$ under coactivate), $W$,
surprise, and old memory.  Gating $b_t$ also depends only on the chunk's
read/controller results, not on $h_t$.  Therefore the per-layer order can be
changed **exactly** to:

1. compute all token projections once;
2. loop over chunks sequentially, performing read → gate/controller →
   memory update, storing only $A$ and $b$ (both $(B,T,D)$) and stats;
3. run **one** global scan over the full $T$ (with Triton `fused_scan`, or a
   chunk-local scan + length-$S$ scan);
4. apply residual + FFN on all $T$.

This removes $S-1$ scan autograd boundaries, lets `fused_scan` actually see
the full $T$, and allows `torch.compile`/Triton to fuse the scan with the
gating pass.  It is verified exactly in `math_matrix_parallel_proto.py` test
[1] and [5].  For the backward, replacing the PyTorch Hillis–Steele with a
single reverse-scan Triton kernel (or using the exact adjoint suffix scan)
removes another $O(\log T)$ allocation storm.

**Matmul-native verdict for recurrence**: exact dense GEMM is not the right
tool for independent per-channel gates; the best exact formulation is a
fused full-sequence scan (or on-chip blockwise transfer if a custom Triton
kernel is written), costing ~0.05–0.1 ms/layer of memory traffic in theory.
The dual GEMM form is only attractive under the labelled gate-sharing
approximation.

---

## 2. Controller / gate fusion and STE masking

### 2.1 Token projection fusion: 6 skinny GEMMs → 1 large GEMM

Reference projections (`eigrn.py:331-337`), all on $z=\mathrm{RMSNorm}(x)$
with shape $(B,T,D)$:

| projection | weight shape | output | per-token FLOPs (2MN) |
|---|---:|---|---:|
| $U=W_u z$ | $(D,D)=(768,768)$ | $(B,T,768)$ | 1,179,648 |
| $A_{\log}=W_a z$ | $(768,768)$ | $(B,T,768)$ | 1,179,648 |
| $Q=W_q z$ | $(768,64)$ | $(B,T,64)$ | 98,304 |
| $K=W_k z$ | $(768,64)$ | $(B,T,64)$ | 98,304 |
| $P_{\text{tok}}=\sigma(W_c z+b_c)$ | $(64,768)$ | $(B,T,64)$ | 98,304 |
| $\beta=\sigma(W_\beta z+b_\beta)$ | $(64,768)$ | $(B,T,64)$ | 98,304 |
| **total** | **$1792\times768$** | **$(B,T,1792)$** | **2,752,512** |

Concatenate row-wise:

$$
W_{\text{all}}=
\begin{bmatrix}
W_u\\ W_a\\ W_q\\ W_k\\ W_c\\ W_\beta
\end{bmatrix}\in\mathbb{R}^{1792\times768},\qquad
b_{\text{all}}=[0_{768},0_{768},0_{64},0_{64},b_c,b_\beta]\in\mathbb{R}^{1792}.
$$

Then one GEMM

$$
Y=z\,W_{\text{all}}^T+b_{\text{all}}\in\mathbb{R}^{(BT)\times1792}
$$

with $BT=5120$: $(5120,768)\times(768,1792)$, **14.09 GFLOPs/layer**.
Split via views: $U=Y_{:,0:768}$, $A=\sigma(Y_{:,768:1536})$,
$Q=\mathrm{RMSNorm}(Y_{:,1536:1600})$,
$K=\mathrm{RMSNorm}(Y_{:,1600:1664})$,
$P_{\text{tok}}=\sigma(Y_{:,1664:1728})$,
$\beta=\sigma(Y_{:,1728:1792})$.

**Memory / bandwidth** (per layer, bf16 activations/weights, fp32 biases):
- Fused: read $z$ once ($5120\cdot768\cdot2=7.86$ MB), read $W_{\text{all}}$
  ($1792\cdot768\cdot2=2.75$ MB), write $Y$ ($5120\cdot1792\cdot2=18.35$ MB)
  → ~29 MB, intensity ~14.09 GFLOP / 29 MB ≈ 486 FLOP/B (compute-bound at
  bf16 tensor peak).
- Unfused: $z$ read 6× (47.2 MB), weights same, outputs same total 18.35 MB,
  plus 6 launches and skinny $N=64$ GEMMs whose intensity is much lower
  (~7.9 MB input read + 0.5 MB weight + 0.65 MB output for a $(5120,768)\times
  (768,64)$ GEMM: ~503 MFLOP / 9 MB ≈ 56 FLOP/B, memory-bound and poor
  tensor-core occupancy).
- Measured microbenchmark on 5070 Ti: six linears **0.823 ms** vs one fused
  GEMM **0.620 ms** fp32 (**1.33×**); bf16 autocast **0.243 ms** vs
  **0.180 ms** (**1.35×**).  The fused projection kernel saves ~0.2 ms/layer
  fp32 (bf16 ~0.06 ms) plus 5 launches/layer.

Q/K RMS normalisation is row-wise over $d_k=64$: two reductions + scales on
$(B,T,64)$ (1.3 MB each), cheap; can be fused into the read preparation
kernel.  Note $Q$ is used in the read ($Q K_{\text{mem}}^T/\sqrt{d_k}$) and
$Q,K$ both are computed from $z$ before the chunk loop.

### 2.2 Gate blend, controller, STE expansion

The routed probability and mask are

$$
P_s=\beta\odot P_{\text{tok}}+(1-\beta)\odot P_{\text{mem}}
\in[0,1]^{B\times T\times G}
$$
$$
\text{hard}=\mathbf{1}[P_s>\tau]\in\{0,1\}^{B\times T\times G},\qquad
m_{\text{eff}}=\text{hard}+(P_s-\operatorname{detach}(P_s))
$$
$$
m_{\text{expanded}}[b,t,d]=m_{\text{eff}}[b,t,\lfloor d/12\rfloor]
\in\mathbb{R}^{B\times T\times D}.
$$

- $P_s$ is elementwise (3 FLOPs/element): $B\cdot T\cdot G=327{,}680$
  elements/layer; ~4 MB of fp32 read/write traffic; negligible FLOPs,
  bandwidth ~0.005 ms.
- `CircuitController.forward` computes `(p > tau)`, STE add, and
  `repeat_interleave(m_eff, 12, dim=-1)`.  The expansion materialises a
  $(B,T,D)$ tensor (15.7 MB fp32) from a $(B,T,G)$ mask (1.3 MB), 12×
  traffic.  Since every downstream use is elementwise multiplication with
  $U$ or $b$, reshape $U$ to $(B,T,G,12)$ and broadcast
  $m_{\text{eff}}[\dots,None]$ — no $D$-expanded copy is needed.  Verified
  exact (forward + gradient) in prototype test [2b]/[2c].
- Gradient of the STE: forward value is binary, backward passes upstream
  gradient directly to $p$; through the expanded mask the gradient w.r.t.
  $m_{\text{eff}}[g]$ is the **sum** of upstream channel gradients over the
  block's 12 channels (the transpose of repeat-interleave).  This is simply
  a block-sum reduction; it composes with the broadcast multiply at zero
  extra memory.
- Under coactivate, three masks are produced:
  `controller(P_s)` (for stats $m_{\text{eff}}$), `controller(P_tok)`, and
  `controller(P_mem)`.  Thresholding is not a matmul, but the three
  threshold comparisons can be fused into one kernel over the stacked
  $(B,T,3G)$ tensor; the two used expansions are broadcast in block layout.

### 2.3 Coactivate gate fusion

For `coactivate=True` (m5), let
$g=\operatorname{clamp}(1-\text{surprise},0,1)\in[0,1]^{B\times T}$ and
$m_{\text{tok}},m_{\text{mem}}\in\{0,1\}^{B\times T\times G}$ be the
hard+STE masks of $P_{\text{tok}}$ and $P_{\text{mem}}$.  Then

$$
\tilde U = U\odot (m_{\text{tok}}^{\text{exp}}+g\odot m_{\text{mem}}^{\text{exp}})
= U\odot M_{\text{coact}},
$$

with $M_{\text{coact}}$ formed by broadcasting in $(B,T,G,12)$ layout.  In
block layout this is a single elementwise FMA chain per element; no matmul
is warranted because each gate acts on a disjoint 12-channel slice (a
block-diagonal $D\times D$ matrix with scalar blocks).  A custom fused kernel
for

$$
(P_s,P_t,P_m,U,A)\;\longmapsto\;\big(b=(1-A)\odot U\odot M_{\text{coact}},\;m_{\text{eff}}\big)
$$

reduces ~8–10 tensor passes to 1 read + 1 write per chunk.  The additive
co-activation algebra is verified exactly in prototype test [2c] and
end-to-end in [5].

### 2.4 Where current code breaks the matrix form

- Six separate linear projections per layer, including four skinny
  $N=64$ GEMMs, each with its own launch and input re-read.
- `repeat_interleave` materialises $(B,T,D)$ masks instead of broadcasting
  in $(B,T,G,b)$.
- Three `CircuitController` calls per chunk in m5, plus separate $P_s$
  blend, stats concatenation, and chunk slicing.
- Threshold + STE is inherently non-matmul, but should be fused with the
  blend/multiply rather than dispatched as five kernels per call.
- Memory-write tensors are detached at the end of every chunk
  (`mem = mem.detach()`), so `update_chunk`'s autograd graph is discarded;
  running memory update under `torch.no_grad()` in model forward would save
  graph construction for `dM/dK/clamp/rms` (the standalone
  `EpisodicMemoryBank` API can remain differentiable).

---

## 3. Episodic read: QKᵀ + temporal/age bias, thresholded softmax, P_mem, surprise, key alignment

Per chunk (fixed memory state $K\in\mathbb{R}^{B\times N\times d_k}$,
$M\in\mathbb{R}^{B\times N\times G}$, ages $a\in\mathbb{R}^{B\times N}$,
timestamps $\tau\in\mathbb{R}^{B\times N}$):

1. **Content logits**:
   $$S=\frac{1}{\sqrt{d_k}}Q K^T\in\mathbb{R}^{B\times C\times N}$$
   as a batched GEMM $(B,C,d_k)\times(B,d_k,N)$.
   FLOPs per chunk: $2 B C N d_k = 2\cdot5\cdot256\cdot128\cdot64 =
   20.97$ MFLOPs.  Traffic: $Q$ 0.328 MB, $K$ 0.164 MB, output $S$ 0.655 MB
   fp32 (0.33 MB bf16).

2. **Age / temporal slot bias**: the reference computes
   `age_penalty = lambda_age * ages[:,None,:]` and, if temporal,
   $$t_{\text{now}}=\text{step\_counter},\quad
   \Delta=\operatorname{clamp}(t_{\text{now}}-\tau,0,10^6),$$
   $$u_{b,n}=4\tanh\!\big(\phi(\log(1+\Delta_{b,n}))\big),
   \quad \phi:\mathbb{R}\to\mathbb{R}^{16}\to\mathbb{R},$$
   `logits = S - lambda_age*age + time_score`.
   Note the code already evaluates $\phi$ on shape $(B,1,N,1)$, so the
   time score is a **per-slot bias** shared across all $C$ queries in the
   chunk (because `step_counter` advances once per chunk, not per token).
   Collect
   $$\text{slot\_bias}_{b,n}=-\lambda_{\text{age}}a_{b,n}+u_{b,n}
   \in\mathbb{R}^{B\times N},$$
   then
   $$\text{logits}=S+\text{slot\_bias}[:,None,:]\in\mathbb{R}^{B\times C\times N}.$$
   This removes any $C$-broadcast recomputation of the 1→16→1 MLP; the MLP
   costs only $B\cdot N\cdot(16+16)\cdot 2 \approx 0.04$ MFLOPs per chunk.
   Exact equivalence verified in prototype test [3] for both temporal flags.

3. **Thresholded read weighting** (`read_threshold=0.5`):
   m5 always takes this branch, **not** `top_r` (`top_r_weights` checks
   `read_threshold is not None` first).  For each row $(b,c)$:
   $$A_{b,c,n}=\mathbf{1}[\text{logits}_{b,c,n}\ge \rho],\qquad
   Z_{b,c,n}=\begin{cases}\text{logits}_{b,c,n}&A=1\\-\infty&A=0\end{cases};
   \quad
   W_{b,c,n}=\operatorname{softmax}_n(Z_{b,c,n})$$
   with the all-below guard: if no slot passes, use all-zero logits so
   $W_{b,c,n}=1/N$ uniform.  (Note this fallback makes every slot receive
   $w_{\text{slot}}=C/N=2>\epsilon_{\text{hit}}$, resetting all ages — a
   semantic quirk of the reference; preserve for exactness.)
   Work: $O(BCN)$ comparisons/where/any/softmax (~0.16M elements/chunk);
   reads/writes logits and $W$ (0.65 MB each fp32).  Data-dependent dynamic
   threshold is not matmul; it can be fused into a flash-style read kernel
   (each tile computes logits, masks by $\rho$, tracks thresholded
   $\sum e^{\text{logit}}$ and all-logit max/LSE for surprise).

4. **Retrieved masks and matched key**:
   $$P_{\text{mem}}=W M\in\mathbb{R}^{B\times C\times G},\qquad
   K_{\text{matched}}=W K\in\mathbb{R}^{B\times C\times d_k}.$$
   Both are contractions against the same $W$ along $N$.  Stack the value
   matrix
   $$V=[\,M\mid K\,]\in\mathbb{R}^{B\times N\times(G+d_k)=B\times N\times128}$$
   and compute **one** batched GEMM:
   $$\big[P_{\text{mem}}\mid K_{\text{matched}}\big]=W V
   \in\mathbb{R}^{B\times C\times 128}.$$
   FLOPs: $2 B C N (G+d_k)=41.94$ MFLOPs/chunk (same total as two separate
   20.97 MFLOPs GEMMs), but one launch, one read of $W$, and $N_{\text{out}}=
   128$ instead of 64 (better tensor-core tile).  Prototype test [3]
   confirms exact equality with `read_chunk` + einsum.

5. **Surprise**: the reference computes surprise from the **dense**
   softmax over all $N$ slots, not from thresholded $W$:
   $$\text{surprise}_{b,c}=1-\max_n\operatorname{softmax}(\text{logits})_{b,c,n}
   =1-\exp\!\big(\max_n \text{logits}_{b,c,n}
   -\operatorname{logsumexp}_n\text{logits}_{b,c,n}\big).$$
   Shape $(B,C)$; 4 reductions over $N$ (`amax`, `logsumexp`, `exp`, `sub`).
   It can be accumulated online in the same read kernel as logits/tiles;
   avoid materializing a full softmax.  Exact in test [3].

6. **Key alignment**:
   $$\cos_{b,c}=\frac{\langle Q_{b,c},K_{\text{matched},b,c}\rangle}
   {\|Q_{b,c}\|_2\,\|K_{\text{matched},b,c}\|_2}\in\mathbb{R}^{B\times C},
   \qquad \text{conf}=1-\text{surprise}.$$
   Note $Q$ is RMS-normalised (unit RMS, L2 norm $\sqrt{d_k}$), but
   `_cosine` still L2-normalises both; $2BCd_k$ dot FLOPs (~0.16 MFLOPs/
   chunk) plus two row-norm reductions.  This is only an aux loss term
   (`key_align`), tiny; can be fused into the read kernel or a small
   reduction kernel after the augmented GEMM.

### 3.1 FLOPs and bandwidth summary (per chunk, per layer, $B=5,C=256,N=128,d_k=G=64$)

| op | shape | FLOPs | primary bytes (fp32) |
|---|---|---:|---:|
| $QK^T/\sqrt{d_k}$ | $(5,256,64)\times(5,64,128)$ | 20.97 M | 1.15 MB (Q,K,S) |
| slot bias | $(5,1,128)$ add | ~0.16 M elem | negligible |
| threshold softmax | $BCN=163{,}840$ elem | ~0.5 M | 1.31 MB (logits,W) |
| $W[M\mid K]$ | $(5,256,128)\times(5,128,128)$ | 41.94 M | 1.64 MB (W,V,out) |
| surprise | $N$-reduction | ~0.5 M | logits read 0.65 MB |
| cosine + norms | $5\cdot256\cdot64$ | ~0.3 M | 0.33 MB |
| **total read** | | **~64 MFLOPs** | **~5 MB** |

At 896 GB/s, 5 MB is ~5.6 µs of ideal bandwidth; the two GEMMs are ~63
MFLOPs (~0.4 µs at peak bf16, realistically a few µs because of $M=256$,
$K=64$ per batch).  The reference read is therefore **latency/dispatch
bound**, not FLOP/bandwidth bound.

### 3.2 Where current read code breaks matrix form

- **Duplicate logits**: in the m5 (non-fused) path `eigrn.py` calls
  `_read_raw(Q_s, mem)` at line 392 and then `read_chunk(Q_s, mem)` at
  line 393, which calls `_read_raw` **again** (`episodic_memory.py:321`):
  two $QK^T$ batched GEMMs, two temporal MLP evaluations, two age penalties,
  twice the logit traffic per chunk.  (The `can_fuse=True` path also computes
  `logits_s = fused_logits(...)` at line 380 and then calls
  `fused_read_update(...)` at line 481, which re-derives read internally —
  another duplicate.)
- $P_{\text{mem}}=W M$ and $K_{\text{matched}}=W K$ are dispatched as two
  separate einsums (two `bmm`s) instead of one augmented $W[M\mid K]$.
- Threshold mask, any-guard, where, softmax and surprise are ~8 separate
  kernels over $(B,C,N)$.
- The `top_r` path and the `read_threshold` path are branched; m5 always
  uses threshold path, and `top_r=4` is dead config for m5 (keep for
  ablations).

---

## 4. Episodic write / reinforcement: decay, augmented GEMM, top-k write, scatter

After read (same chunk, pre-update state), with `write_mask` =
$P_{\text{tok}}$ under coactivate or $P_s$ otherwise, and $C=256$:

### 4.1 Decay, age, and reinforcement contractions

1. **Decay**: $M_{\text{dec}}=\gamma^C M\in\mathbb{R}^{B\times N\times G}$;
   $\gamma^C=0.95^{256}\approx1.9\times10^{-6}$ at canonical $C=256$ (at
   $C=64$, $3.75\times10^{-2}$).  Total per-token decay over a fixed $T$ is
   $\gamma^T$ regardless of chunking; chunk size changes how often writes
   interleave with decay.  $age_{\text{next}}=age+C$.
   FLOPs: $B N G=40{,}960$ multiplies; traffic ~0.16 MB read/write.

2. **Per-slot read mass**:
   $$w_{\text{slot}}=W\mathbf{1}_C=W^T\mathbf{1}_C\in\mathbb{R}^{B\times N},
   \quad w_{\text{slot}}[b,n]=\sum_c W[b,c,n].$$
   A contraction $(B,N,C)\times(B,C,1)$ or a sum reduction; FLOPs $B C N=
   163{,}840$; reads $W$ (0.65 MB fp32).

3. **Match confidence**:
   $r_{b,c}=\operatorname{clamp}(1-\text{surprise}_{b,c},0,1)\in\mathbb{R}^{B\times C}$.

4. **Reinforcement of masks and keys**:
   $$dM[b,n,g]=\sum_c W[b,c,n]\,r_{b,c}\,\text{write\_mask}[b,c,g],
   \quad
   dK[b,n,d]=\sum_c W[b,c,n]\,r_{b,c}\,k_{\text{in}}[b,c,d].$$
   Define $W_r[b,c,n]=W[b,c,n]\,r[b,c]\in\mathbb{R}^{B\times C\times N}$ and
   stack
   $$X=[\,\text{write\_mask}\mid k_{\text{in}}\,]
   \in\mathbb{R}^{B\times C\times(G+d_k)=B\times C\times128}.$$
   Then **one** batched GEMM:
   $$[\,dM\mid dK\,]=W_r^T X\in\mathbb{R}^{B\times N\times128}.$$
   FLOPs per chunk: $2 B N C (G+d_k)=41.94$ MFLOPs (same as the two separate
   einsums, one launch, $N_{\text{out}}=128$).  Forming $W_r$ is
   $BCN=163{,}840$ multiplies (0.65 MB read/write), and $X$ is a concat copy
   of two $(B,C,64)$ tensors (0.33 MB each) — can be avoided by a fused
   split-output epilogue.

5. **State update**:
   $$M_{\text{upd}}=\operatorname{clamp}(M_{\text{dec}}+\eta\,dM,0,1),\qquad
   K_{\text{upd}}=\mathrm{RMSNorm}(K+\eta\,dK).$$
   Elementwise + row RMS norm on $B N (G+d_k)=81{,}920$ elements/chunk;
   tiny FLOPs (~0.8 MFLOPs), traffic ~0.33 MB.

6. **Hit ages**:
   $$w_{\text{hit}}[b,n]=\mathbf{1}[w_{\text{slot}}[b,n]>\epsilon_{\text{hit}}],
   \quad age_{\text{next}}\leftarrow 0\ \text{where hit}.$$
   Dynamic threshold; $BN=640$ elements.

### 4.2 Novelty insertion: top-k surprise, LRU top-k eviction, scatter

Reference (`episodic_memory.py:408-494`) with `write_topk=3`,
`write_threshold=0.3`, $C=256$, $N=128$:

1. `top_vals, cand_idx = torch.topk(surprise, kk=3, dim=1)` → $(B,3)$.
   `keep_mask = top_vals > 0.3` → $(B,3)$.
2. `oldest = torch.topk(ages, 3, dim=1, largest=True).indices` → $(B,3)$
   (distinct slots per batch; computed from ages **after** hit resets, as
   in reference).
3. For each candidate $j=0,1,2$ in a Python loop:
   - gather `pos = cand_idx[:,j]`, `evict = oldest[:,j]`;
   - $k^\star_j=\mathrm{RMSNorm}(k_{\text{in}}[b,\text{pos}])$;
   - $m^\star_j=\text{write\_mask}[b,\text{pos}]$;
   - guarded scatter (`index_put`) into cloned `keys`, `masks`, `ages`
     (reset to zero), `timestamps` (set to `step_counter+1`) only where
     `keep_mask[:,j]` is true.

Each candidate iteration clones all four state tensors and issues multiple
`gather`/`index_put` kernels; the loop runs 3× per chunk.  The slots
`oldest[:,j]` are distinct per batch (topk), so the three updates can be
merged into **one simultaneous scatter**.  Algebraically, for a one-hot
selection $S\in\{0,1\}^{B\times N\times k}$ (with at most one 1 per column
and distinct selected rows),

$$
K_{\text{new}} = (1-S\mathbf{1})\odot K_{\text{upd}}
+ \sum_{j=0}^{k-1} S_{:,:,j}\odot K^\star_{:,j},
$$

and similarly for $M$; ages/timestamps become 0 / $t_{\text{now}}$ on
selected slots.  Since $k=3$ and the slots are distinct, a single flattened
`index_put` on $(BN)$-shaped tensors is cheaper than a dense rank-$k$
matmul and avoids the Python loop.  Prototype test [4] verifies exact
equality for both `write_topk=1,threshold=0` and `write_topk=3,
threshold=0.3`, including timestamps and ages.  The gradient path for
$k^\star, m^\star$ through `index_put` is preserved when needed, though in
the model the resulting state is immediately detached (§2.4).

Note on write semantics: under coactivate `write_mask = P_tok` (token-only
signature), so **memory evolution is completely independent of the
recurrent hidden state $h$** and also independent of the memory's own
blended output $P_s$.  This is what allows the exact pass reordering in §1.7.

### 4.3 Write FLOPs / bandwidth and bottlenecks

Per chunk write: one 41.94 MFLOPs batched GEMM ($W_r^T X$), one small
$W^T\mathbf{1}$ reduction, and ~0.5 MFLOPs of elementwise ops; state traffic
~1–2 MB.  Per layer $S=4$: ~0.17 GFLOPs; all 16 layers ~2.7 GFLOPs forward.
Again, tiny FLOPs, bandwidth < 10 µs/chunk, but the reference spends many
kernel launches on decay, sum, two einsums, clamp, RMS norm, hit where,
two topks, gathers, three clone+scatter loops.

**Breaks in matrix form**: Python loop over `n_cand`, per-candidate clone +
scatter, top-k + dynamic thresholds, `hit` where; reference also computes
write under autograd only to discard it at detach.

---

## 5. Coactivate path as combined contractions

For `coactivate=True` (m5), the chunk computation is:

$$
\begin{aligned}
P_{\text{mem}} &= W M,\qquad P_s = \beta P_t+(1-\beta)P_{\text{mem}},\\
m_{\text{tok}} &= \text{STE}(\mathbf{1}[P_t>\tau]),\qquad
m_{\text{mem}} = \text{STE}(\mathbf{1}[P_{\text{mem}}>\tau]),\\
g &= \operatorname{clamp}(1-\text{surprise},0,1)\in[0,1]^{B\times C},\\
\tilde U &= U\odot(m_{\text{tok}}^{\text{exp}}+g\odot m_{\text{mem}}^{\text{exp}})
=U\odot M_{\text{coact}},\\
b &= (1-A)\odot\tilde U,\qquad
\text{write\_mask}=P_t.
\end{aligned}
$$

All of this is **elementwise/broadcast**, not GEMM, and all contractions
have already been accounted for:

- $P_{\text{mem}}=W M$ is part of the augmented read GEMM $W[M\mid K]$
  (41.94 MFLOPs/chunk accounting includes both outputs).
- $m_{\text{tok}},m_{\text{mem}}$ come from threshold/STE on
  $(B,C,G)$ (0.16M elements/chunk); applying them in $(B,C,G,12)$ block view
  avoids materialising two $(B,C,D)$ masks (saves ~12× mask traffic and
  ~2×15.7 MB/layer of allocations at $B=5,T=1024,D=768$).
- $P_s$ blend and stats: $3 B T G$ FLOPs/layer (~1M), reading
  $P_t,P_{\text{mem}},\beta$ (each 1.3 MB at $G=64$) and writing $P_s$
  (1.3 MB); ~0.01 ms bandwidth.
- $U\odot M_{\text{coact}}$, $b=(1-A)\odot\tilde U$: 2–3 FMAs per
  $(B,T,D)$ element = ~12M FLOPs/layer; reading/writing
  $U,A,b$ ~47 MB fp32/layer => ~0.05 ms at 896 GB/s ideal, but separate
  PyTorch kernels for `controller`, `mul`, `add`, `mul`, `sub`, `mul` cost
  many launches.

Best exact implementation: one fused elementwise kernel per chunk that takes
$(P_t,P_{\text{mem}},P_s,\beta,U,A,g)$ and writes $(b,m_{\text{eff}})$
plus accumulates stats/aux losses, with mask broadcasts in $(G,12)$ layout.
Prototype test [2c] confirms the additive coactivation algebra and the
broadcast block layout; test [5] confirms the full m5 block forward and
backward match the reference.

---

## 6. Whole-model batching, layers, micro-batches, and the most matmul-native m5

### 6.1 What can and cannot be batched across layers

- **Within a layer / across tokens**: projections, FFN, layer norms, head
  already process all $B\cdot T$ rows in one GEMM; that is the main
  transformer-like batching.  Flattening $B$ and $T$ is free for all
  token-wise linears (including fused projection GEMM and FFN).
- **Across chunks**: chunk loop is sequential **only because memory state
  changes per chunk**.  $h$ is independent of memory evolution; hoist the
  scan out of the chunk loop exactly (§1.7).  The remaining sequential chain
  is length $S=T/C$ per layer (4 at $T=1024,C=256$; 32 at $T=8192$).
  All chunk GEMMs for a given layer cannot be computed before the previous
  chunk's memory update, unless one changes memory semantics (Variant C).
- **Across layers**: exact forward is layer-sequential (layer $l+1$ input
  depends on layer $l$ output).  There is no weight sharing to vectorize.
  With multiple micro-batches, one can pipeline layers across two CUDA
  streams (layer $l$ FFN of mb $j$ concurrent with layer $l+1$ memory
  reads of mb $j-1$), or rely on torch.compile/kernel fusion; that is an
  orchestration optimization, not a change to the math.  For a single
  micro-batch, batch the dense GEMMs over $B\cdot T$ and keep memory
  contractions batched over $B$ (or increase micro-batch $B$ when VRAM
  allows; 16 GB at $B=5,T=1024$ has room with grad checkpointing, and
  larger $B$ raises all batched-GEMM M/batch counts linearly).
- **Head / decode**: tied head GEMM $(B T,D)\times(D,V)$ is the single
  biggest GEMM at 128.9 GFLOPs/forward; `logit_slice` already avoids
  materializing long-context logits.  For decode $T=1$, all GEMMs have
  $M=B$ (memory-bound by weights: ~270 MB bf16/token / 896 GB/s ≈ 0.30 ms
  weight-read floor), yet measured decode is 17.9 tok/s at 8k (~56 ms/token)
  — ~150× above the weight-bandwidth floor because of per-layer Python
  chunk/memory/controller launch overhead.  Kernel fusion / CUDA graphs /
  torch.compile is where decode gains are largest.

### 6.2 Most matmul-native mathematically equivalent variant (A: **m5-matmul-exact**)

Keep all m5 semantics exact (same outputs up to fp rounding); change only
the algebraic organization and dispatch:

1. **One projection GEMM per layer**: $W_{\text{all}}\in\mathbb{R}^{1792
   \times768}$, output split into $U,A_{\log},Q_{\log},K_{\log},C_{\log},
   \beta_{\log}$; fused bias; RMS norms immediately after.
2. **One fused gate+up FFN GEMM**: concatenate $W_{\text{gate}}$
   ($3072\times768$) and $W_{\text{up}}$ ($3072\times768$) into
   $(6144,768)$; one $(5120,768)\times(768,6144)$ GEMM, split, SiLU*gate,
   then down projection.  Saves one input read and one launch per layer;
   the $N=6144$ GEMM is ideal tensor-core shape.
3. **Hoist scan**: sequential chunk pass produces $A$ and $b$ for all $T$
   plus final memory state; then one full-$T$ Triton `fused_scan` (and a
   Triton backward suffix scan instead of the PyTorch Hillis–Steele
   recomputation).  Eliminates $S$ scan calls/autograd nodes and the
   $O(\log T)$ cat allocation storm.
4. **Single-read fused memory read per chunk**: compute logits once
   ($QK^T$ bmm + precomputed per-slot age/time bias), then derive
   threshold-softmax $W$, dense-softmax surprise (online max/LSE),
   $[P_{\text{mem}}\mid K_{\text{matched}}]=W[M\mid K]$ (one bmm), and
   cosine alignment from the same logits/GEMM outputs.  Implement as a
   FlashAttention-style Triton kernel (N=128 fits in SRAM) or
   torch.compile-fused chunk kernel; cache $W$ for the write.
5. **Coactivate / controller fusion**: one elementwise kernel per chunk
   computes $P_s$, STE masks, block-broadcast coactivation $\tilde U$, and
   $b=(1-A)\tilde U$; stats/aux reductions accumulated on the fly (avoid
   storing full $(B,T,G)$ stats until needed for aux loss, or keep them
   compact).
6. **Augmented write GEMM + single vectorized scatter**: $W_r=W\cdot r$,
   $[dM\mid dK]=W_r^T[\text{write\_mask}\mid k_{\text{in}}]$, decay/clamp/
   RMS fused; vectorized top-k gather + single flattened `index_put` for
   all 3 candidates; run update under `torch.no_grad()` in model forward.
7. **torch.compile fullgraph / Triton kernels** for elementwise sequences,
   bf16 autocast (weights/activations bf16, reductions/scan in fp32),
   chunk size canonical $C=256$ (keep exact semantics), and profile-guided
   microbatch increase.

**Expected speedup on RTX 5070 Ti** (honest breakdown):

- **Already measured, eager exact prototype** (single layer, fp32, no
  compile, no Triton fused scan): reference 11.45 ms → prototype 10.20 ms
  (**1.12×**).  Why only 1.12×: prototype uses eager PyTorch for every
  controller/softmax/elementwise op, full-T Hillis–Steele scan became *slower*
  than chunked eager scan (1.96 ms vs 0.995 ms), and FFN dominates 3.39 ms.
  With bf16 autocast: reference 9.77 ms → prototype 8.04 ms (**1.22×**).
  Projection fusion alone measured **1.33×** fp32 / **1.35×** bf16.
- **Fused-kernel exact variant (A)**:
  - Replacing eager Hillis–Steele (~1–2 ms/layer) with one Triton global
    scan (~0.1–0.3 ms/layer) saves ~1–1.8 ms/layer.
  - Fusing the ~5–6 ms/layer reference chunk memory/gating/controller/write
    kernels into a handful of Triton/compiled kernels should cut that to
    roughly 0.5–1.5 ms/layer (memory traffic ~10–30 MB/layer at 896 GB/s is
    only ~0.02–0.03 ms; launch count drops from hundreds per layer to
    ~10–20).
  - FFN/projections in bf16 tensor cores are ~1–2 ms/layer (at 150 TFLOP
    peak, 72 GFLOPs FFN is 0.48 ms theoretical, ~1–1.5 ms realistic).
  - So realistic fused single-layer forward ≈ 1.5–3 ms vs ~9.8 ms eager
    bf16 → **3–5× single-layer forward speedup**.  End-to-end training
    includes backward (~2× forward) and head; expect **~1.5–2.5× training
    throughput** vs the current m2/m5 baseline (28k → ~45–70k tok/s),
    approaching the transformer's ~51k tok/s while retaining long-context
    strengths.  Full 16-layer forward could drop from ~150 ms eager to
    ~30–50 ms fused.
- **Approximate variants** (all clearly labeled; not required for A):
  - **B: Gate-tied dual-GEMM recurrence**: share forget gate across each
    gate block (12 channels) or globally to make $L$ shared and intra-chunk
    recurrence a dense GEMM.  FLOPs $2BDTC$ (~1–2 GFLOPs/layer at $C=256$)
    and coefficient traffic ~84 MB/chunk (block-shared) if unfused; with
    global scalar gate coefficients only 1.3 MB/chunk and a real
    $(B,C,C)\times(B,C,D)$ GEMM.  Quality change (per-channel gates become
    tied); benefit over exact fused scan is small because recurrence is
    already <10% of layer time.  Only worth exploring for a long-context
    fully GEMM-only kernel or hardware where scan is expensive.  Label:
    retrain required, not equivalent.
  - **C: Larger chunk size** ($C=512/1024$ at $T=1024$): cuts sequential
    chunks $S=4\to2/1$ and pairs of read/write launches; changes memory
    update frequency/granularity and decay interleaving (retrain/tune
    $\gamma$; not exact).  At long context $T=8192$, $S=32\to8$ gives
    sizable latency reduction.  Label: approximate, retrain required.
  - **D: Dense-softmax read (drop threshold)**: replace hard
    `read_threshold` mask with plain dense softmax so read is exactly
    SDPA-style $W=\operatorname{softmax}(QK^T/\sqrt{d_k}+\text{bias})$,
    $[P_{\text{mem}}|K_{\text{matched}}]=W[M|K]$.  N=128 is already small,
    so this mainly simplifies fusion/branching; changes co-activation
    sparsity and possibly memory behavior.  Label: approximate, validate
    quality.
  - **E: Soft write / no top-k**: replace top-k surprise scatter with
    dense soft-addressed write; changes memory semantics; not recommended
    since vectorized top-k scatter is already cheap once loop is removed.

### 6.3 Decode-specific expectation

At `step()` ($T=1,C=1$), per layer the reference runs the full chunk path
with tiny matrices: QK$^T$ is $(B,1,d_k)\times(B,d_k,N)$ (~8K FLOPs),
$W[M|K]$ (~16K FLOPs), etc., while launching dozens of kernels.  Weight
reads are the true floor (~270 MB bf16 / token).  The same matmul-exact
reorganization + kernel fusion + CUDA graphs/torch.compile should collapse
per-token latency from ~56 ms at 8k (17.9 tok/s) toward the memory-bandwidth
floor + head, plausibly **3–10× decode speedup** (roughly 50–150 tok/s at
8k depending on compile/fusion coverage).  No algorithmic approximation is
needed for this; it is launch-bound.

---

## 7. Current-code matrix-form break map (summary)

| stage | exact matrix form | what breaks it in Stage 9 | fix (exact unless labeled) |
|---|---|---|---|
| projections | one $(BT,D)\times(D,1792)$ GEMM | 6 linears, 4 with $N=64$, 6 input reads/launches | concat weights/bias; split views |
| recurrence | lower-triangular / block transfer / scan; chunk dual GEMM | Python chunk loop; `parallel_scan` cat-doubling; fused_scan called per chunk; PyTorch backward scans | hoist full-$T$ scan; Triton fwd+bwd; optional gate-tied dual GEMM (approx B) |
| gate blend/controller | elementwise FMA + threshold; block broadcast | materialized `repeat_interleave` $(B,T,D)$; 3 controller calls/chunk; separate stats cat | fused kernel, $(B,T,G,b)$ broadcast; combine threshold calls |
| coactivate | broadcast block mask FMA | repeated $D$-expanded masks, multiple elementwise kernels | single fused gate pass; exact algebra verified |
| read logits | $QK^T$ bmm + slot bias | `_read_raw` called twice per chunk; temporal/age recomputation | compute once; slot bias precomputed $(B,1,N)$ |
| read weighting | threshold mask + softmax; surprise reductions | mask/where/any/softmax/surprise ~8 kernels; top-r dead branch | fuse in flash-style read kernel; keep exact threshold/fallback |
| $P_{\text{mem}}$, $K_{\text{matched}}$ | augmented $W[M\mid K]$ bmm | two separate einsums/bmms | one bmm, $N_{\text{out}}=128$ |
| write reinforcement | augmented $W_r^T[\text{write\_mask}\mid k_{\text{in}}]$ bmm | two einsums; $W_r$ separate; autograd graph discarded | one bmm; fused $W_r$; run under no_grad in model |
| novelty write | top-k + one-hot/scatter rank-$k$ update | Python loop over 3 candidates; repeated clone+`index_put`; topk/dynamic threshold | single flattened scatter; vectorized top-k; exact |
| scan/FFN/head | dense GEMMs | FFN gate/up separate; eager elementwise; head full logits unless sliced | fuse gate+up concat; torch.compile; `logit_slice` |

Other code-level findings (not modified, shared source untouched):
`EIGRNConfig.chunk_size` default is 256 while docstrings say 64; m5
`can_fuse` is always false so the Triton `fused_read_update` path never runs
for m5; `test_equivalence.py` imports a stale `stage9.models.stage9` module
that does not exist in this copy.

---

## 8. Verification and GPU micro-validation

### CPU algebraic prototype (`stage9/ideas/math_matrix_parallel_proto.py`)

Run:

```bash
PYTHONPATH=stage9/src eigrn/.venv/bin/python \
    stage9/ideas/math_matrix_parallel_proto.py
```

All checks pass on tiny configs:

1. Recurrence: naive sequential == `parallel_scan` == full lower-triangular
   operator == blockwise prefix-product == chunkwise dual-GEMM form
   (chunks 3,4,5; $T=12,D=5,B=2$).
2. Fused six-projection single GEMM matches separate `W_u,W_a,W_q,W_k,W_c,
   W_beta` linears to $10^{-5}$; controller STE + block-view expand matches
   `repeat_interleave` in forward and gradient; coactivate additive masks
   fold into one broadcast multiply.
3. Read: single $QK^T$ + precomputed slot bias equals `_read_raw` for
   temporal on/off; threshold softmax (both pass and all-below uniform
   branches) equals `top_r_weights`; surprise and augmented $W[M\mid K]$
   equal `read_chunk`/einsum/surprise.
4. Write: augmented $W_r^T[\text{write\_mask}\mid k_{\text{in}}]$ GEMM and
   single vectorized scatter equal `update_chunk` for
   `write_topk=1,threshold=0` and `write_topk=3,threshold=0.3` (keys, masks,
   ages, timestamps, counter).
5. End-to-end tiny m5 `EIGRNBlock` ($d=32,G=8,N=16,d_k=16,C=4,T=12$,
   temporal+threshold+topk3+threshold0.3+coactivate):
   matmul-native variant matches reference output, hidden, memory state,
   stats ($p_{\text{soft}},m_{\text{eff}},\cos,\text{conf}$) both forward
   and gradients (input, $h_0$, projection/FFN weights).

### GPU micro-validation (short, under Stage 9 lock)

Commands used:

```bash
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 --timeout 300 -- \
  bash -lc 'PYTHONPATH=stage9/src eigrn/.venv/bin/python \
  stage9/ideas/math_matrix_parallel_gpucheck.py'
```

Plus an inline locked profiling run for component timings.

Results (RTX 5070 Ti 16 GB, fp32 unless noted, single layer block,
$B=5,T=1024,C=256$, m5 flags, `use_fused_scan=False`, eager):

- Tiny CUDA equivalence (same tiny config as CPU test 5): max abs error
  `y=3.6e-7, h=1.2e-7, keys/masks=6.0e-8, ages=0, p_soft=0`.
- Single-layer forward (fp32): reference **11.45 ms** vs matmul-native
  prototype **10.20 ms** (**1.12×**); bf16 autocast: **9.77 ms → 8.04 ms**
  (**1.22×**).
- Component timings (fp32, single layer): FFN 3.39 ms; eager full-$T$
  Hillis–Steele scan 1.96 ms vs 4-chunk scans 1.00 ms; chunk read ~0.33 ms;
  single `W_q` linear 0.28 ms; fused projection microkernel 6 linears
  0.823 ms vs 1 GEMM 0.620 ms (fp32, 1.33×; bf16 0.243 vs 0.180 ms, 1.35×).

Interpretation: exact algebra + fusion of skinny projections + read/write
augmentation gives a modest eager gain by itself because elementwise/gating
and launch overhead still dominate and the eager Hillis–Steele scan is
actually worse over full $T$.  The large expected gains (3–5× layer forward,
1.5–2.5× end-to-end training, 3–10× decode) require the fused-kernel /
`torch.compile` / Triton-scan steps in Variant A; the prototype validates
the exact algebra and provides the reference path for those kernels.

---

## 9. Bottom line

- **Dense layers already dominate FLOPs (~1.5 TFLOPs/forward) and are
  matmul-native.**  Fuse the six token projections into one $1792$-wide
  GEMM and the two SwiGLU up/gate linears into one $6144$-wide GEMM.
- **Recurrence is diagonal in $D$**, so exact GEMM is not natural; use a
  single fused full-temporal scan fed by a hoisted per-layer memory/gating
  pass.  The chunkwise dual GEMM is only worth it with gate tying
  (approximate).
- **Episodic read/write are five batched GEMMs per chunk** that collapse to
  **three** by augmenting values: $[P_{\text{mem}}|K_{\text{matched}}]=
  W[M|K]$, $[dM|dK]=W_r^T[\text{write\_mask}|k_{\text{in}}]$, plus
  $(Q,K)$ logits; remove duplicate `_read_raw`; precompute the temporal
  score as a per-slot bias.  Threshold softmax, surprise, top-k and scatter
  are cheap non-matmul ops — hide/fuse them and vectorize the candidate loop
  into one scatter.
- **Coactivate and STE masking are elementwise/broadcast**, not GEMM;
  eliminate $(B,T,D)$ mask materialization via $(B,T,G,12)$ broadcast and
  fuse with the $b=(1-A)\tilde U$ pass.
- **The true bottleneck is launch/Python overhead**, not arithmetic:
  hundreds of kernels per layer and sequential chunk/candidate loops.  The
  most matmul-native exact m5 (Variant A) keeps all semantics, fuses dense
  GEMMs, fuses read/gate/write kernels, hoists and Triton-izes the scan,
  vectorizes scatter, and lets `torch.compile` cover elementwise chains.
  Expect ~1.5–2.5× training throughput and 3–10× decode on RTX 5070 Ti;
  approximate variants B/C/D are available but carry model/quality changes
  and are not needed to close the transformer gap.
