#!/usr/bin/env bash
# Step 02: parallel decomposition of the FFN GEMMs -- rows only (a kernel
# that never splits a row) vs fine 2-D tiles vs the
# adaptive "auto" scheme -- across token counts and thread counts.
# One variant per process (decisions.md D-26).
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}   # build directory (ARC jobs: build-<partition>)
step_init results/02_decomposition "$0"

W=data/gpt2/layer6.ffnw
THREADS=${THREADS:-}   # default: 1,2,4,..,physical cores
COMMON=(--weights=$W --tokens=1,8,32,64,128,256 --reps=20 --warmup=3 --stages --label="$(hostname -s)")
[[ -n "$THREADS" ]] && COMMON+=(--threads=$THREADS)

record serial_fp32 "$BUILD"/ffn_bench "${COMMON[@]}" --variants=serial_fp32 --csv="$STEP_DIR/decomp.csv"
record serial_int8 "$BUILD"/ffn_bench "${COMMON[@]}" --variants=serial_int8 --csv="$STEP_DIR/decomp.csv"
for d in auto rows tiles; do
  for v in parallel_fp32 parallel_int8 opt_int8; do
    record "${v}_${d}" "$BUILD"/ffn_bench "${COMMON[@]}" --variants=$v --decomp=$d --csv="$STEP_DIR/decomp.csv"
  done
done
