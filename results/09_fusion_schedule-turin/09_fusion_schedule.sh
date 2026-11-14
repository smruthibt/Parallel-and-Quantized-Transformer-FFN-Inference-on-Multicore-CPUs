#!/usr/bin/env bash
# Step 09: two ablations (D-54).
#  A) Fused epilogue: opt_int8 with the dequantise + bias (+ GELU) epilogue applied per micro-tile
#     while it is in L1 (default) vs --no-fuse (int32 accumulators written to memory, then a separate
#     parallel pass). GPT-2 small layer 6 and medium layer 12, M = 1, 8, 64, 256, 1 thread and all.
#  B) OpenMP schedule: OMP_SCHEDULE=static (the default the code normalises to, D-06) vs dynamic
#     (chunk 1) with the fine "tiles" decomposition (>= 4 tiles per thread, so dynamic has slack to
#     balance), for parallel_fp32 and opt_int8 on GPT-2 small layer 6, half and all cores.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/09_fusion_schedule "$0"

PC=$(pcores "$BUILD")
B=(--reps=20 --warmup=3 --stages --label="$(hostname -s)")
for ml in gpt2:6 gpt2-medium:12; do
  model=${ml%%:*}; layer=${ml##*:}
  for fuse in fused unfused; do
    extra=(); [[ $fuse == unfused ]] && extra=(--no-fuse)
    record "${model}_opt_int8_$fuse" "$BUILD"/ffn_bench --weights=data/$model/layer$layer.ffnw --variants=opt_int8 \
      ${extra[@]+"${extra[@]}"} --tokens=1,8,64,256 --threads=1,$PC "${B[@]}" --csv="$STEP_DIR/fusion.csv"
  done
done
for sched in static dynamic; do
  for v in parallel_fp32 opt_int8; do
    record "sched_${v}_tiles_$sched" env OMP_SCHEDULE=$sched "$BUILD"/ffn_bench --weights=data/gpt2/layer6.ffnw \
      --variants=$v --decomp=tiles --tokens=1,8,64,256 --threads=$((PC / 2)),$PC "${B[@]}" --csv="$STEP_DIR/schedule.csv"
  done
done
