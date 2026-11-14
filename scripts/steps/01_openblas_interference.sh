#!/usr/bin/env bash
# Step 01: does running OpenBLAS (its own OpenMP runtime) in the same process
# as our OpenMP variants distort its timings? Compares OpenBLAS alone vs after
# the other variants, and under different OpenMP wait policies.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}   # build directory (ARC jobs: build-<partition>)
step_init results/01_openblas_interference "$0"

W=data/gpt2/layer6.ffnw
COMMON=(--weights=$W --tokens=1,64 --threads=1,8 --reps=30 --warmup=5 --stages --label="$(hostname -s)")

record alone "$BUILD"/ffn_bench "${COMMON[@]}" --variants=openblas --csv="$STEP_DIR/alone.csv"
record all_variants "$BUILD"/ffn_bench "${COMMON[@]}" --variants=all --csv="$STEP_DIR/all_variants.csv"
record all_variants_repeat "$BUILD"/ffn_bench "${COMMON[@]}" --variants=all --csv="$STEP_DIR/all_variants_repeat.csv"
record kmp_blocktime0 env KMP_BLOCKTIME=0 "$BUILD"/ffn_bench "${COMMON[@]}" --variants=parallel_int8,openblas \
  --csv="$STEP_DIR/kmp_blocktime0.csv"
record wait_passive env OMP_WAIT_POLICY=passive "$BUILD"/ffn_bench "${COMMON[@]}" --variants=parallel_int8,openblas \
  --csv="$STEP_DIR/wait_passive.csv"
