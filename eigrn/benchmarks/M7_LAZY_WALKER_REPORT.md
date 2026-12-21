# m7_eigrn_walker — per-token lazy-walker slow memory (5k run + probes)

## Architecture (causal token-level GoalStack)

`m7_eigrn_walker` = 85.36M total / 72.77M non-embed (d=768, L=8, chunk=256,
goal_dim=256, d_k=64, aux goal_aux_weight=0.05).  Same EIGRN-Human backbone
(v2_gb0 flags) plus a deep slow goal stream:

For each layer `l = 0..7`, every token `t`:
```
u_{l,t} = W_in,l x_{l,t} (+ g_{l-1,t} if l>0 else g_init)
r_{l,t} = goal_max_rate * sigmoid(W_r,l x_{l,t} + b_{r,l})     # <= 0.1
g_{l,t} = (1 - r_{l,t}) g_{l,t-1} + r_{l,t} u_{l,t}            # lazy affine scan
[ΔQ, ΔA] = rms_norm halves of adapter_l(g_{l,t}) * q_scale_l / a_scale_l
Q_t += ΔQ_t ;  A_t = sigmoid(A_logits_t + ΔA_t)               # per token
```
- exact associative/parallel scan over all T tokens, causal; state carried in
  `LayerState.g` (detached) across calls/prefill→step; train & decode match.
- adapters zero-init (`init == baseline`), RMS-normalized, learnable per-layer
  scales (bounded, prevents gate-saturation collapse).
- `pred` head: top goal layer (pooled per chunk) predicts next chunk's mean
  final hidden (stop-grad), MSE * 0.05.
- `goal_inject="token"` is the default and causal. `goal_inject="chunk"` and the
  old `goal_mode="chunk"` (m6) pool the current chunk's activations and are
  **non-causal** (intra-chunk future leakage) — do not use for fair LM results.

## Causality check (`benchmarks/check_causality.py`)

Flip token at pos 10, measure logit diff at positions < 10 (T=528):
```
m7_eigrn_walker (goal_inject=token)   max diff <10: 0.0       CAUSAL
m7_eigrn_walker (goal_inject=chunk)   max diff <10: 2.04e+00  LEAKY
m6_eigrn_goal (goal_mode=chunk)       max diff <10: 1.14e+00  LEAKY
```
All m6 chunk-goal numbers (and the `inject_chunk` probe) are inflated by this
lookahead and are excluded from causal comparisons.

## Probes (1000 steps, 61,440 tok/step, m7 size)

5k-step LR cosine horizon (directly comparable to main runs):
| probe | cfg | final 32w val_bpb |
|---|---|---|
| control_5k | m7 baseline | **1.4345** |
| fast | goal_max_rate=0.3 | 1.4377 |
| tokadapter | goal_adapter_token_dim=64 | 1.4350 |
| aux_strong | goal_aux_weight=0.5 | 1.4356 |
| inject_chunk | goal_inject=chunk (LEAKY, rejected) | 1.3841 |

Old 1k-step LR schedule probes (not directly comparable to control_5k; mostly
neutral vs each other): init_dyn 1.5042 (harmful), slow03 1.4827, noaux 1.4845,
mlp 1.4856.  Conclusion: no causal variant beat the baseline token walker;
`init_dyn` harmful; per-token rate/input-MLP/aux-weight/direct-token-adapter are
all neutral at 1k steps.

## Final 5k run (causal m7_eigrn_walker)

Resumed from step-2000 checkpoint to 5000 (41.0k tok/s, bf16, chunk 256,
micro 12 × grad-accum 5 = 61,440 tok/step; 307M tokens total).

Training log (8-window val): step 1000 1.4458, 2000 1.3537, 3000 1.3018,
4000 1.2755, 5000 1.2604.  Final 32-window eval: **val_bpb 1.2480** (val_loss
3.8057).  Stage-3 benchmark (block 512): val ppl 42.5, bpb 1.2311.

| metric | m7 walker |
|---|---|
| params total / non-embed | 85.36M / 72.77M |
| val_bpb (32w) | 1.2480 |
| MQAR @256 / 512 / 1024 / 4096 / 8192 | 33.0% / 36.5% / 35.7% / 31.4% / 27.1% |
| varbind / needle | 0.0% / 7.1% |
| gen repetition / sample | 0.0 / repetitive ("prosperity…") |
| decode tok/s @512 / 2048 / 8192 / 32768 | 43.7 / 50.7 / 1.08 / 0.058 |
| peak VRAM @512 / 2048 / 8192 / 32768 (GB) | 0.77 / 0.89 / 1.39 / 3.37 |

(Decode tok/s includes full prefill time over the context; long-context prefill
is slow — worth profiling separately.)  Compare causal baseline m5 v2_gb0
(147.9M / 135M non-embed): val_bpb ~1.2249 @5000; m7 is within ~0.02-0.03 bpb
at 55% of the non-embedding size, with ~6% fewer tokens/step.

## Final dynamics diagnostics (step 5000, CPU)

- Walker smooth per token (adj-token cos ~0.99) and input-dependent at L1-L7
  (ΔA std 9-18.7 vs mean ~31-37); L0 adapter direction still largely static
  (ΔA mean 32.2 / std 1.1) though L0 walker state is dynamic (33% cross-batch).
- A-gate saturation with goal bias: L4 17%→39%, L7 7%→33%; a_scale drifted to
  1.16-1.50 (bounded by RMS normalization).  q_scale 0.75-0.99.
- Goal-aux MSE 0.258 vs persistence 0.285, global-mean 0.186 (still weak).

Artifacts: `results/m7_eigrn_walker_final.pt` (341 MB), metrics
`results/m7_eigrn_walker_metrics.jsonl`, log `results/run_m7_walker_5k_resume.log`,
probes `results/probes/m7/`.  Code: `stage9/src/stage9/models/eigrn.py`
(`GoalStack.forward_token`), `benchmarks/run_all_evals.py` (`m7_eigrn_walker`),
`benchmarks/probe_m7_variant.py`, `benchmarks/diag_goal.py`,
`benchmarks/check_causality.py`.
