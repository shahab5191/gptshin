#!/bin/bash
# Sequential m7 lazy-walker variant probes (1000 steps each, ~25 min each).
# Each probe writes to results/probes/m7/<name>/ with its own metrics jsonl.
set -u
cd /home/shahab/Projects/gptshin/eigrn
OUT=results/probes/m7
mkdir -p "$OUT"
run_probe() {
  local name="$1" cfg="$2" aux="${3:-1.0}" steps="${4:-1000}"
  echo "=== PROBE $name cfg=$cfg aux=$aux steps=$steps $(date +%H:%M:%S) ==="
  uv run python benchmarks/probe_m7_variant.py --name "$name" --steps "$steps" \
      --cfg "$cfg" --aux-weight "$aux" --out "$OUT" \
      > "$OUT/${name}.log" 2>&1
  grep -E "step [0-9]+/|probe done" "$OUT/${name}.log" | tail -6
}
run_probe init_dyn '{"goal_adapter_init_std":0.01,"goal_scale_init":0.05}' 1.0 1000
run_probe slow03   '{"goal_max_rate":0.03}' 1.0 1000
run_probe noaux    '{}' 0.0 1000
run_probe mlp      '{"goal_input_mlp":true}' 1.0 1000
echo "=== ALL PROBES DONE $(date +%H:%M:%S) ==="
