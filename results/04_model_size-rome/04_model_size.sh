#!/usr/bin/env bash
# Step 04: model size. FP32 vs INT8 on the middle FFN layer of GPT-2 small (layer 6, 768 x 3072)
# and GPT-2 medium (layer 12, 1024 x 4096). Medium weights are 33.6 MB FP32 / 8.4 MB INT8 per layer
# vs 18.9 / 4.7 MB for small, which changes what stays in cache. The middle layers have the
# strongest activation outliers (results/data_export_gpt2). One variant per process (D-26).
# FP32 is tuned here so that "best FP32" is fair (D-51): parallel_fp32 with both decompositions
# and the midterm kernel at tiles 32/64/128 plus the partition's midterm tile TILE_B (D-33).
# Override THREADS from the environment.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}   # build directory (ARC jobs: build-<partition>)
step_init results/04_model_size "$0"

TILE_B=${TILE_B:-64}
TILES=$(printf '%s\n' 32 64 128 "$TILE_B" | sort -n -u | tr '\n' ' ')
for ml in gpt2:6 gpt2-medium:12; do
  model=${ml%%:*}; layer=${ml##*:}
  COMMON=(--weights=data/$model/layer$layer.ffnw --tokens=1,8,32,64,128,256 --reps=20 --warmup=3 --stages
          --label="$(hostname -s)")
  [[ -n "${THREADS:-}" ]] && COMMON+=(--threads=$THREADS)
  CSV=--csv="$STEP_DIR/model_size.csv"
  record "${model}_serial_fp32" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=serial_fp32 "$CSV"
  for d in auto tiles; do
    record "${model}_parallel_fp32_$d" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=parallel_fp32 --decomp=$d "$CSV"
  done
  for tile in $TILES; do
    record "${model}_midterm_fp32_t$tile" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=midterm_fp32 --tile=$tile "$CSV"
  done
  record "${model}_openblas" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=openblas "$CSV"
  for d in auto tiles; do
    record "${model}_opt_int8_$d" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=opt_int8 --decomp=$d "$CSV"
  done
done
