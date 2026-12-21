# m10 reconsolidation probe (`recon=True` on m9 base)

## What was tested
`m9_eigrn_cognitive` + `recon=True` (recall modifies memory):
- STM hit slots reinforced as before; think-loop reads also added to STM write-back.
- LTM hit slots updated toward current chunk content:
  `K ← rms_norm(K + η_lt dK)`, `M ← clamp(decay·M + η_lt dM, 0,1)`,
  hit ages reset to 0; `η_lt = recon_eta_ltm = 0.05`, `recon_think = 0.5`.
- 1000-step probe, 5k LR horizon, micro 10, 61,440 tok/step, seed 0.
  Probe saves model; log `results/probes/m9/m10_recon.log`.

## Bug found and fixed
First run filled all 512 LTM slots after a 1024-token prefill: empty LTM slots
have random keys, which matched queries above threshold, so recall attention
wrote phantom memories into every empty slot.  Fix (`aa7af29`): compute
occupancy from pre-decay masks (`old_masks.abs().sum(-1) > 1e-6`) and gate
`W_read` by occupancy before applying reconsolidation.  After fix: 4–6
populated LTM slots/layer (same as m9), causality verified CAUSAL (0 leak).

## Probe results (1000 steps, fixed code)

| run | final 32w val_bpb | step-1000 8w val |
|---|---|---|
| control_5k (m7 baseline) | 1.4345 | 1.4537 |
| **m10_recon** (m9 + recon) | **1.4320** | 1.4438 |
| m9 full-run reference @1000 | — | 1.4399 |

vs control_5k: +0.0025 better (32w) / +0.0099 better (8w); but vs m9's own
step-1000 log (1.4399, different seed) recon is ~0.004 worse.  LTM occupancy,
`lterm_gain` (σ 0.50–0.515), and think norms (|bq| 0.53–0.63, |ba| 3.6–4.5)
were all slightly smaller than m9 @1000 (|bq| 0.70–0.88, |ba| 5.1–7.6),
suggesting reconsolidation as implemented does not accelerate learning and may
slightly slow the think loop.

## Verdict
Fixed reconsolidation is causal and safe, but at 1k steps it shows no clear
benefit over m9 — roughly neutral / slightly negative on think-loop learning.
Do not launch a 5k m10 yet.  Possible next variants: much smaller η_ltm
(0.005–0.01), error/surprise-gated plasticity instead of confidence-weighted,
and applying reconsolidation only after chunk-boundary consolidation rather
than every read.  m9 remains the best completed causal model
(val_bpb 1.2353, bench ppl 41.4 / bpb 1.2204, MQAR@8k 29.5%, needle 7.3%).
