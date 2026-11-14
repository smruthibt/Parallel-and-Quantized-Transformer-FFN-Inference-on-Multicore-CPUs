#!/usr/bin/env bash
# Step 07: machine ceilings for the roofline (D-49).
#  * STREAM (the course tool, midterm_ref/tools/stream.c -> $BUILD/stream): DRAM bandwidth with
#    1, 2, 4, ... cores (triad is the classic ceiling; copy/scale/add also printed).
#  * ffn_membw: read-only bandwidth vs working-set size (16 KB .. 1 GB) on 1 thread, half and all
#    cores -- the L1 / L2 / L3 / DRAM plateaus the FFN weights fall on.
#  * ffn_peak: measured multiply-accumulate throughput of every SIMD form the kernels use
#    (FP32 FMA, AVX2 maddubs with and without the sign trick, VNNI 256/512, NEON FMLA/SDOT/SMMLA).
#  * ffn_bench --omp-overhead: fork/join and barrier cost per thread count.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/07_machine "$0"

PC=$(pcores "$BUILD")
TL=$(thread_list "$PC")
if [[ -x "$BUILD/stream" ]]; then
  for t in ${TL//,/ }; do
    record "stream_t$t" env OMP_NUM_THREADS=$t "$BUILD"/stream
  done
else
  echo "no $BUILD/stream (OPENMP=0 build?)" | tee "$STEP_DIR/stream_missing.txt"
fi
record membw "$BUILD"/ffn_membw --threads=1,$((PC / 2)),$PC --max-mb=1024
record peak "$BUILD"/ffn_peak --threads=1,$PC
record omp_overhead "$BUILD"/ffn_bench --omp-overhead --threads=$TL
