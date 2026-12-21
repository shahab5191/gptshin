# m9_eigrn_cognitive — long-term memory + causal iterative think loop

## Architecture
`m9_eigrn_cognitive` = `m8_eigrn_walker_proj` (EIGRN-Human backbone + layer −1
goal-free input projection + per-token lazy goal walker + RMS-normalized
bounded zero-init adapters to Q/A, predictive aux) plus:

- **STM persistence tracking** (existing 128-slot bank): per-slot `persistence`
  (surviving slots +1, overwritten reset to 1), `slot_surprise`, and a
  non-decaying `slot_mask`. LRU eviction uses write timestamps when tracking.
- **LongTermMemoryBank** (512 slots/layer, 0 params, 0.99/chunk decay):
  consolidation prior `priority += slot_surp * clamp(T-p,0)/T` (T=2 chunks);
  crossing T triggers top-k (≤2) promotion with merge-into-similar
  (similarity > 1.0) or LRU overwrite; threshold read (θ=0.5, zero if none).
- **Think loop** (K=2, think_dim=128, 3.56M params total): per-token causal
  loop before the block read: `z0 = tanh(think_init([norm1(x_t), g_t]))`;
  each iteration queries pre-chunk STM/LTM snapshots with `think_q(z)`, feeds
  masks + surprises + goal into a GRUCell; after 2 iterations zero-init heads
  emit extra per-token `ΔQ_think` (64) and `ΔA_think` (768) biases.
- **Recall-driven reconsolidation** implemented flag-gated (`recon=False`
  default; not used in this run): recall weights + confidence blend hit LTM
  keys/masks toward current content, reset hit ages; think-loop reads can
  contribute. Committed `b3f8d7b`.

Size: **91.28M total / 78.70M non-embed**. Training: 5000 steps, 61,440
tok/step (micro 10 × grad-accum 6, chunk 256, block 1024, bf16), 25.1k tok/s,
~12.6 GB allocated, AdamW lr 3e-4 cosine, wd 0.01. Causality verified:
logits at t unchanged by token > t (`check_causality.py` → 0.0).

## Final results (5000 steps)

Log val_bpb: 1000 1.4399, 1500 1.3853, 2000 1.3465, 2500 1.3182, 3000 1.2978,
3500 1.2834, 4000 1.2669, 4500 1.2577, 5000 1.2525.
Final 32-window eval **val_bpb 1.2353** (val_loss 3.7671).

| metric | m9 cognitive | m8 (no LTM/think) | m7 (walker) |
|---|---|---|---|
| params total / non-embed | 91.28M / 78.70M | 87.72M / 75.14M | 85.36M / 72.77M |
| val_bpb (32w) | **1.2353** | 1.2437 | 1.2480 |
| bench val ppl / bpb | **41.4 / 1.2204** | 41.9 / 1.2259 | 42.5 / 1.2311 |
| MQAR @256/1024/8192 | **37.9 / 33.8 / 29.5%** | 31.6 / 31.8 / 26.8% | 33.0 / 35.7 / 27.1% |
| varbind / needle | 0.0% / **7.3%** | 0.0% / 0.1% | 0.0% / 7.1% |
| decode tok/s @512/2048/8192/32768 | 22.1 / 21.4 / 13.3 / 5.2 | 43.1 / 51.2 / 32.5 / 12.8 | 43.7 / 50.7 / 1.08 / 0.058 |
| peak VRAM (GB) @512/2048/8192/32768 | 0.82 / 0.94 / 1.44 / 3.42 | 0.79 / 0.91 / 1.40 / 3.39 | 0.77 / 0.89 / 1.39 / 3.37 |
| generation repetition | 0.0 (sample still repetitive) | 0.0 | 0.0 |

m9 improves language-modeling bpb over m8 by ~0.008 and over m7 by ~0.013,
improves MQAR@256/8k and needle vs m8, but is ~2x slower to prefill/decode
(think loop + LTM reads) and still ~0.010–0.028 behind the 1.7× larger causal
m5 (val_bpb ~1.2249).

## Diagnostics @5000 (CPU/GPU on final checkpoint)
- Goal walker: L0 ΔA mean/std 25.2/**4.3**, ΔQ 7.46/1.35, cross-sample g
  variation 98%, adj-token cos 0.978; L1–L7 ΔA std 8.4–11.7; scales q 0.84–0.98,
  a 0.92–1.21 (bounded).
- A-gate saturation (goal only): L0 1→4%, L4 3→20%, L7 4→30%.
- LTM: 2–6 populated slots/layer after 1024-token prefill; lterm_gain σ
  0.506–0.550 (init 0.5); think-loop weights trained (|bq| 0.70–0.88, |ba|
  5.1–7.6, |cells| 20.8–22.9).
- Goal-aux MSE 0.264 vs persistence 0.297 / global-mean 0.191 (still weak).
- Causality: CAUSAL (0 leak before changed token).

## Verdict
LTM + think loop + layer −1 produce the best causal small-model val_bpb so far
(1.2353 vs 1.2437 m8 / 1.2480 m7) and better long-range recall (MQAR@8192
29.5% vs 26.8%/27.1%, needle 7.3%), at the cost of ~2x slower generation and
+3.6M params. The goal-aux head remains weak. Next: test `recon=True`
(recall-driven reconsolidation) as m10 vs m9.

Artifacts: `results/m9_eigrn_cognitive_final.pt`, `results/run_m9_cognitive_5k.log`,
`results/m9_eigrn_cognitive_metrics.jsonl`, `results/results.json`,
`results/comparison_report.md`; HTML guide `stage9/EIGRN_ARCHITECTURE_GUIDE.html`.
