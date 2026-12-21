#!/bin/bash
# m7 probe suite 3 (5k LR horizon):
#  - inject_chunk: token walker state, but adapter bias pooled/injected per chunk
#  - aux_strong:   stronger predictive auxiliary loss (goal_aux_weight 0.5 = 10x)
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
run_probe inject_chunk '{"goal_inject":"chunk"}' 1.0 1000 5000
run_probe aux_strong   '{"goal_aux_weight":0.5}' 1.0 1000 5000
echo "=== SUITE3 DONE $(date +%H:%M:%S) ==="
