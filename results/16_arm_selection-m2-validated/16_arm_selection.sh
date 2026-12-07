#!/usr/bin/env bash
# Paired ARM kernel comparison. Alternate kernel and model order between processes
# to reduce drift; keep the original step 05 results intact. Run without other benchmarks.
set -eu
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
available=$("$BUILD/ffn_bench" --list-kernels)
for kernel in neon_dot neon_i8mm; do
  if ! echo "$available" | grep -qx "$kernel"; then
    echo "step 16 requires both ARM kernels; $kernel unavailable" >&2
    exit 1
  fi
done
step_init results/16_arm_selection "$0"
REPEATS=${REPEATS:-5}
REPS=${REPS:-80}
THREADS=${THREADS:-1,8}
TOKENS=${TOKENS:-1,8,32,64,128,256}
for ((r=1; r<=REPEATS; ++r)); do
  kernels=(neon_dot neon_i8mm)
  models=(gpt2:6 gpt2-medium:12)
  if ((r % 2 == 0)); then
    kernels=(neon_i8mm neon_dot)
    models=(gpt2-medium:12 gpt2:6)
  fi
  uptime >> "$STEP_DIR/load.txt"
  for ml in "${models[@]}"; do
    model=${ml%%:*}; layer=${ml##*:}
    for k in "${kernels[@]}"; do
      record "${model}_${k}_r$r" "$BUILD/ffn_bench" \
        --weights="data/$model/layer$layer.ffnw" --variants=opt_int8 --kernel="$k" \
        --tokens="$TOKENS" --threads="$THREADS" --reps="$REPS" --warmup=10 \
        --stages --label="r$r" --csv="$STEP_DIR/arm_selection.csv"
    done
  done
done
record table python3 scripts/arm_selection_table.py "$STEP_DIR/arm_selection.csv" --repeats="$REPEATS"
cp "$STEP_DIR/logs/table.stdout.log" "$STEP_DIR/summary.txt"
