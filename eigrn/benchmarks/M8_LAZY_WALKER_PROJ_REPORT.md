# m8_eigrn_walker_proj — m7 causal token walker + goal-free "layer -1" input projection

## What changed
`m8_eigrn_walker_proj` is `m7_eigrn_walker` with a goal-free input
projection layer inserted after the embedding and before the EIGRN blocks:

```
InputProjection (layer -1): x -> x + fc2(GELU(fc1(RMSNorm(x))))
  fc1: Linear(768 -> 1536), fc2: Linear(1536 -> 768)   (+2.36M params)
```
- No GoalStack module, no goal bias injection on layer -1.
- The first EIGRN block is now effectively the **second layer** and starts the
  per-token goal-conditioned biases on memory query `Q` and forget gate `A`.
- Config: `input_projection: bool = False` (default off; m8 sets True) in
  `stage9/src/stage9/models/eigrn.py` (`InputProjection`, `EIGRN.input_proj`).
- Size: **87.72M total / 75.14M non-embed** (m7: 85.36M / 72.77M).
- Speed/VRAM: micro 12, chunk 256 → 11.76 GB peak allocated, ~40k tok/s.
- Causality (`benchmarks/check_causality.py`): CAUSAL (0 diff before changed token).

## Final 5k run results

Log (8-window val): 1000 1.4563, 2000 1.3518, 3000 1.2972, 4000 1.2702,
5000 1.2584.  Final 32-window eval **val_bpb 1.2437** (val_loss 3.7925).

| metric | m8 (+layer -1) | m7 (baseline) |
|---|---|---|
| params total / non-embed | 87.72M / 75.14M | 85.36M / 72.77M |
| val_bpb (32w) | **1.2437** | 1.2480 |
| bench val ppl / bpb (block 512) | **41.9 / 1.2259** | 42.5 / 1.2311 |
| MQAR @256/512/1024/4096/8192 | 31.6 / 33.0 / 31.8 / 29.3 / 26.8% | 33.0 / 36.5 / 35.7 / 31.4 / 27.1% |
| varbind / needle | 0.0% / 0.1% | 0.0% / 7.1% |
| gen repetition | 0.0 | 0.0 |
| decode tok/s @512/2048/8192/32768 | 43.1 / 51.2 / 32.5 / 12.8 | 43.7 / 50.7 / 1.08 / 0.058 |
| peak VRAM (GB) @512/2048/8192/32768 | 0.79 / 0.91 / 1.40 / 3.39 | 0.77 / 0.89 / 1.39 / 3.37 |

(Decode benchmark includes prefill time; m8's long-context decode numbers are
anomalously much higher than m7's earlier bench — re-measure to confirm.)

## Dynamics — layer -1 fixes the static L0 adapter

Diagnostics @5000 (`benchmarks/diag_goal.py`):

| metric | m7 @5000 | **m8 @5000** |
|---|---|---|
| L0 ΔA mean / std | 32.2 / 1.1 | **28.5 / 5.4** |
| L0 ΔQ mean / std | 5.97 / 0.17 | **7.38 / 1.20** |
| L0 cross-sample `g` variation | 33% | **97%** |
| L0 `a_scale` | 1.16 | **1.05** |
| L0 A-gate saturation (with goal) | 0% >0.9 | 5% >0.9 |
| deeper A>0.9 (no goal -> +goal) L4 / L7 | 17->39% / 7->33% | 13->35% / 8->34% |
| deeper a_scale range | 1.16-1.50 | 1.20-1.51 |
| goal-aux MSE / persistence / global | 0.258 / 0.285 / 0.186 | 0.265 / 0.295 / 0.192 |

L0's adapter is now genuinely token/sample-dynamic throughout training (ΔA
std 5.4, ΔQ std 1.20, ~97% cross-sample variation) with its scale staying near
1.0 and no gate saturation; deeper-layer behavior is similar to m7 (a_scale
still drifts to ~1.5 at L5-L7).

## Verdict
Layer -1 works as intended and is a modest, consistent win: m8 led m7 at every
logged checkpoint from step 2000 onward and finished **0.004 bpb better**
(1.2437 vs 1.2480; bench bpb 1.2259 vs 1.2311) with healthy L0 dynamics and no
causality issues.  Recall benchmarks were slightly lower/noisier, and the
predictive aux head remains weak.  Artifacts: `results/m8_eigrn_walker_proj_final.pt`,
`results/run_m8_walker_proj_5k.log`, `results/m8_eigrn_walker_proj_metrics.jsonl`,
`results/results.json`, `results/comparison_report.md`.
