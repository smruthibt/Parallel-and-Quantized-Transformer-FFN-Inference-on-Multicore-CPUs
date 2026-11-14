#!/usr/bin/env bash
# Step 03: the adapted midterm FP32 kernel on FFN shapes.
#  A) tile sweep: is the tile tuned for square N = 2048-4096 GEMMs in the midterm
#     right for FFN shapes (M = 1..256 tokens x 768 x 3072)?
#  B) same-session comparison: serial_fp32 vs midterm_fp32 vs opt_int8 across M and threads.
# One variant per process (decisions.md D-26). Override TILE_B / THREADS from the environment.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
step_init results/03_midterm_fp32 "$0"

W=data/gpt2/layer6.ffnw
LABEL=(--label="$(hostname -s)")

# A) tile sweep
for tile in 16 32 48 64 96 128 256; do
  record "sweep_tile$tile" ./build/ffn_bench --weights=$W --variants=midterm_fp32 --tile=$tile \
    --tokens=1,8,64,256 --threads=1,8 --reps=20 --warmup=3 "${LABEL[@]}" --csv="$STEP_DIR/tile_sweep.csv"
done

# B) comparison
TILE_B=${TILE_B:-64}
COMMON=(--weights=$W --tokens=1,8,32,64,128,256 --reps=20 --warmup=3 --stages "${LABEL[@]}")
[[ -n "${THREADS:-}" ]] && COMMON+=(--threads=$THREADS)
record serial_fp32 ./build/ffn_bench "${COMMON[@]}" --variants=serial_fp32 --csv="$STEP_DIR/compare.csv"
record midterm_fp32 ./build/ffn_bench "${COMMON[@]}" --variants=midterm_fp32 --tile=$TILE_B --csv="$STEP_DIR/compare.csv"
record opt_int8 ./build/ffn_bench "${COMMON[@]}" --variants=opt_int8 --csv="$STEP_DIR/compare.csv"
