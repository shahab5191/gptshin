#!/bin/bash
# Autonomous pipeline for m5 EIGRN-Human (stage9 optimized, bf16-exact):
#   1. probe 4 variants for 2000 steps each (same schedule)
#   2. pick the best by final val_bpb
#   3. train the best variant to 50,000 steps with run_all_evals (which then
#      runs Stage 3 benchmarks + Stage 4 report automatically)
# Logs: results/auto_pipeline.log, per-probe logs results/probes_v2_*.log
cd /home/shahab/Projects/gptshin/eigrn || exit 1
mkdir -p results/probes
LOG=results/auto_pipeline.log
exec >> "$LOG" 2>&1

echo "============================================================"
echo "PIPELINE: start $(date)"
echo "============================================================"

VARIANTS=(
  "v2_base 0 0 0.0"
  "v2_th 1 0 0.0"
  "v2_gb0 0 1 0.0"
  "v2_both0 1 1 0.0"
)
SUMMARY=results/probes/summary_v2.tsv
: > "$SUMMARY"

for spec in "${VARIANTS[@]}"; do
  set -- $spec
  name=$1; lth=$2; gb=$3; gbi=$4
  echo "PIPELINE: probe starting $name (lt=$lth gb=$gb gbi=$gbi) $(date)"
  uv run python benchmarks/probe_m5_variant.py \
      --name "$name" --impl stage9 --steps 2000 \
      --learnable-threshold "$lth" --gain-bias "$gb" --gain-bias-init "$gbi" \
      > "results/probes_${name}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "PIPELINE: probe FAILED $name rc=$rc $(date)"
    continue
  fi
  vb=$(grep -o "'val_bpb': [0-9.eE+-]*" "results/probes_${name}.log" | tail -1 | awk '{print $2}')
  if [ -z "$vb" ]; then vb=999; fi
  echo "$name $lth $gb $gbi $vb" >> "$SUMMARY"
  echo "PIPELINE: probe done $name val_bpb=$vb $(date)"
done

echo "---- probe summary ----"
cat "$SUMMARY"

# pick best by lowest final val_bpb (column 5)
best=$(awk 'NF==5{print $5, $0}' "$SUMMARY" | sort -g | head -1)
best_vb=$(echo "$best" | awk '{print $1}')
best_name=$(echo "$best" | awk '{print $2}')
best_lth=$(echo "$best" | awk '{print $3}')
best_gb=$(echo "$best" | awk '{print $4}')
best_gbi=$(echo "$best" | awk '{print $5}')

if [ "$best_lth" = "1" ]; then LTH=true; else LTH=false; fi
if [ "$best_gb" = "1" ]; then GB=true; else GB=false; fi

echo "PIPELINE: best $best_name val_bpb=$best_vb flags(lt=$LTH gb=$GB gbi=$best_gbi) $(date)"

# launch 50k training of the best variant via the main harness (stage1-4)
export EIGRN_M5_FLAGS="{\"learnable_read_threshold\": $LTH, \"gain_bias\": $GB, \"gain_bias_init\": $best_gbi}"
echo "PIPELINE: starting 50k for $best_name EIGRN_M5_FLAGS=$EIGRN_M5_FLAGS $(date)"
uv run python benchmarks/run_all_evals.py --models m5_eigrn_human --steps 50000 --out results > results/run_m5_auto50k.log 2>&1
rc=$?
echo "PIPELINE: 50k finished rc=$rc $(date)"
echo "PIPELINE: all done $(date)"
