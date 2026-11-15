#!/usr/bin/env bash
# Step 15: why does cold M = 1 reach only ~28% of the DRAM roof? (D-63)
#
# ffn_coldread reads a working set once after a cache flush, with one private first-touched buffer per
# thread, and times it: write-touch flush (as ffn_bench --flush), read-only flush (no dirty lines to write
# back), empty parallel region after a flush (fork/join cost), and a warm read (cache-resident control).
# Sizes sweep around the medium layer's packed INT8 weights (8.4 MB); a fit t = a + S / B separates the fixed
# cost from the bandwidth a transfer of this size reaches. Thread counts: 1, 4, 16 (memory-level parallelism).
# For comparison the same step runs the real kernel cold at M = 1 (ffn_bench --flush, interleave + tiles, the
# best case of step 12).
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/15_cold_roof "$0"

PC=$(pcores "$BUILD")
REPEATS=${REPEATS:-3}
REPS=${REPS:-300}
W=data/gpt2-medium/layer12.ffnw
if [[ -f $W ]]; then WSRC=(--weights=$W); else
  WSRC=(--synthetic=1024,4096); echo "NOTE: $W missing, using synthetic 1024x4096 weights" | tee "$STEP_DIR/synthetic_weights.txt"
fi
IL=(); command -v numactl >/dev/null && IL=(numactl --interleave=all)
THREADS=1,4,$PC

for r in $(seq 1 "$REPEATS"); do
  record "coldread_r$r" "$BUILD"/ffn_coldread --threads=$THREADS --reps=$REPS
  if [[ ${#IL[@]} -gt 0 ]]; then
    record "coldread_il_r$r" "${IL[@]}" "$BUILD"/ffn_coldread --threads=$THREADS --reps=$REPS
  fi
  record "kernel_cold_il_tiles_r$r" ${IL[@]+"${IL[@]}"} "$BUILD"/ffn_bench "${WSRC[@]}" --variants=opt_int8 --tokens=1 \
    --threads=$PC --reps=$REPS --warmup=3 --flush=256 --decomp=tiles
done
