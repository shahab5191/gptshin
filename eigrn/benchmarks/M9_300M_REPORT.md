# m9_eigrn_cognitive_300m — final report

## Config
- d=1024, L=18, g_blocks=64, d_k=64, n_slots=128, top_r=4, **chunk_size=512** (2 chunks / 1024 window)
- GoalStack: token lazy walker (goal_dim 256, max_rate 0.1) + layer −1 goal-free input projection;
  RMS-normalized bounded zero-init adapters to Q/A; goal aux 0.05.
- LTM: 512 slots/layer, decay 0.99/chunk, **lterm_persist_chunks=1**, promote_topk 2;
  think loop K=2, think_dim 128.
- Size: **313.98M total / 297.21M non-embed**.
- Training: 5000 steps, 61,440 tok/step (micro 6 × grad-accum 10, block 1024, bf16),
  full-block activation checkpointing + fused projection GEMM, ~8.0k tok/s,
  ~11–12 GB VRAM, AdamW 3e-4 cosine, wd 0.01. Time ~10.7h.
- Causality: verified CAUSAL (0 leak before changed token).

## Results (5000 steps)
Training-log val_bpb: 250 1.6647, 500 1.4977, 1000 1.3919, 1500 1.3215,
2000 1.2808, 2500 1.2505, 3000 1.2229, 3500 1.2012, 4000 1.1867,
4500 1.1795, 5000 1.1723.  Final 32-window val_bpb **1.1580** (val_loss 3.5313).
Bench val ppl **33.0** / bpb **1.1480**.

| metric | m9 cognitive 300M | m9 cognitive 91M | m0 transformer (134M non-embed) | m5 300M old |
|---|---|---|---|---|
| params total/non-embed | 314.0M / 297.2M | 91.3M / 78.7M | ~134M | 315.7M / 298.9M |
| val_bpb (32w) | **1.1580** | 1.2353 | 1.0742 (10k steps) | — |
| bench val ppl / bpb | 33.0 / 1.1480 | 41.4 / 1.2204 | 27.5 / 1.0884 | — |
| MQAR @256/512/1024/4096/8192 | 32.8 / 32.6 / 33.2 / 29.7 / 27.3% | 37.9 / 32.0 / 33.8 / 28.7 / 29.5% | 100 / 100 / 100 / 25.0 / 5.9% | — |
| varbind / needle | **6.6%** / 0.0% | 0.0% / 7.3% | 0.0% / 0.7% | — |
| decode tok/s @512/2048/8192/32768 | 11.2 / 11.0 / 8.0 / 3.8 | 22.1 / 21.4 / 13.3 / 5.2 | 67.7 / 27.6 / 4.84 / 0.58 | — |
| peak VRAM (GB) @8k / 32k | 3.50 / 6.19 | 1.44 / 3.42 | 2.07 / 4.63 | — |
| gen repetition | 0.0 (sample repetitive) | 0.0 | 0.0 | — |

At matched 5000 steps, m9 300M's log val 1.1723 is ~0.003 better than m0's
1.1754, at 2.2× non-embed params and 6% fewer tokens/step. m0 at 10000 steps
(2× tokens) reaches val_bpb 1.0742 / bench bpb 1.0884; m9 300M was not trained
for 10k steps. m0 dominates short-range MQAR (100% up to 1024), while m9 holds
~27–33% recall flat across 256–8192 and is faster than m0 at 8k/32k decode
(8.0 vs 4.8 tok/s; 3.8 vs 0.58 tok/s). First non-zero varbind (6.6%).

## Final diagnostics @5000 (GPU)
- Goal walker: L0 ΔA mean/std 28.3/**4.1**, ΔQ 6.56/0.97, cross-sample g variation 98%, adj-token cos 0.981;
  deeper ΔA std 7.1–14.5; scales q 0.83–0.95, a 0.89–1.22 (bounded).
- A-gate saturation (goal): L0 3→2%, L4 3→17%, L7 4→22%.
- L17 goal state large (`|g|` 118.6, adj cos 0.998, median rate 0.066 → life ~15 tok).
- Goal-aux MSE 0.277 vs persistence 0.306 / global-mean 0.151 (still weak).
- Causality CAUSAL.

Artifacts: `results/m9_eigrn_cognitive_300m_final.pt`, `results/run_m9_cognitive_300m_5k.log`,
`results/m9_eigrn_cognitive_300m_metrics.jsonl`, `results/results.json`,
`results/comparison_report.md`, plots `fig*.png`.
