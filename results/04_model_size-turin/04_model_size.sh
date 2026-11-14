#!/usr/bin/env bash
# Step 04: model size. The step 03 part B comparison (serial FP32, midterm FP32, opt_int8, OpenBLAS)
# on the middle FFN layer of GPT-2 small (layer 6, 768 x 3072) and GPT-2 medium (layer 12,
# 1024 x 4096). Medium weights are 33.6 MB FP32 / 8.4 MB INT8 per layer vs 18.9 / 4.7 MB for small,
# which changes what stays in cache. The middle layers have the strongest activation outliers
# (results/data_export_gpt2). One variant per process (decisions.md D-26); midterm tile = TILE_B
# (ARC: the partition's midterm-tuned tile, D-33). Override THREADS from the environment.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}   # build directory (ARC jobs: build-<partition>)
step_init results/04_model_size "$0"

TILE_B=${TILE_B:-64}
for ml in gpt2:6 gpt2-medium:12; do
  model=${ml%%:*}; layer=${ml##*:}
  COMMON=(--weights=data/$model/layer$layer.ffnw --tokens=1,8,32,64,128,256 --reps=20 --warmup=3 --stages
          --label="$(hostname -s)")
  [[ -n "${THREADS:-}" ]] && COMMON+=(--threads=$THREADS)
  record "${model}_serial_fp32" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=serial_fp32 --csv="$STEP_DIR/model_size.csv"
  record "${model}_midterm_fp32" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=midterm_fp32 --tile=$TILE_B --csv="$STEP_DIR/model_size.csv"
  record "${model}_opt_int8" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=opt_int8 --csv="$STEP_DIR/model_size.csv"
  record "${model}_openblas" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=openblas --csv="$STEP_DIR/model_size.csv"
done
