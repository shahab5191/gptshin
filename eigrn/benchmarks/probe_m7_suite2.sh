#!/bin/bash
# m7 lazy-walker probe suite 2 — all probes use the 5000-step LR cosine horizon
# so step-1000 val_bpb is directly comparable to the main m7/m6 5k runs.
set -u
cd /home/shahab/Projects/gptshin/eigrn
OUT=results/probes/m7
mkdir -p "$OUT"
run_probe() {
  local name="$1" cfg="$2" aux="${3:-1.0}" steps="${4:-1000}" lrt="${5:-5000}"
  echo "=== PROBE $name cfg=$cfg aux=$aux steps=$steps lr_total=$lrt $(date +%H:%M:%S) ==="
  uv run python benchmarks/probe_m7_variant.py --name "$name" --steps "$steps" \
      --cfg "$cfg" --aux-weight "$aux" --lr-total-steps "$lrt" --out "$OUT" \
      > "$OUT/${name}.log" 2>&1
  grep -E "step [0-9]+/|probe done" "$OUT/${name}.log" | tail -6
}
run_probe control_5k '{}' 1.0 1000 5000
run_probe fast       '{"goal_max_rate":0.3}' 1.0 1000 5000
run_probe tokadapter '{"goal_adapter_token_dim":64}' 1.0 1000 5000
echo "=== SUITE2 DONE $(date +%H:%M:%S) ==="
