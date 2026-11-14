#!/usr/bin/env bash
# Step 08: run-to-run variation between processes, and NUMA page placement (D-53).
#  A) Variance: the same configuration in REPEATS (default 5) separate processes. Each process
#     reports its own median of 20 repetitions; the spread of those medians across processes is
#     what a single "one run per configuration" table hides. Configurations: decode (M = 1) and
#     prefill (M = 256), FP32 and INT8, 1 thread and all cores, GPT-2 small layer 6 / medium layer 12.
#  B) NUMA (only if numactl exists and the node has more than one NUMA node, e.g. rome NPS4):
#     1 thread pinned to node 0 with its memory on node 0 (local) vs on the last node (remote);
#     all cores with default placement (pages first-touched by the main thread, i.e. on its node)
#     vs pages interleaved over all nodes. Explains the step-03 serial_fp32 M = 1 discrepancy
#     (0.862 vs 1.098 ms on rome) if placement is the cause.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/08_variance_numa "$0"

PC=$(pcores "$BUILD")
REPEATS=${REPEATS:-5}
S=data/gpt2/layer6.ffnw
MED=data/gpt2-medium/layer12.ffnw
H=$(hostname -s)
B=(--reps=20 --warmup=3)

# A) variance
CONFIGS=(
  "small_serial_fp32_m1|--weights=$S --variants=serial_fp32 --tokens=1 --threads=1"
  "small_opt_int8_m1_t1|--weights=$S --variants=opt_int8 --tokens=1 --threads=1"
  "small_opt_int8_m1_tN|--weights=$S --variants=opt_int8 --tokens=1 --threads=$PC"
  "small_parallel_fp32_m1_tN|--weights=$S --variants=parallel_fp32 --tokens=1 --threads=$PC"
  "medium_openblas_m256_tN|--weights=$MED --variants=openblas --tokens=256 --threads=$PC"
  "medium_opt_int8_m256_tN|--weights=$MED --variants=opt_int8 --tokens=256 --threads=$PC"
)
for c in "${CONFIGS[@]}"; do
  name=${c%%|*}; args=${c#*|}
  for r in $(seq 1 "$REPEATS"); do
    # shellcheck disable=SC2086
    record "var_${name}_run$r" "$BUILD"/ffn_bench $args "${B[@]}" --label="$H" --csv="$STEP_DIR/variance.csv"
  done
done

# B) NUMA placement
NODES=$(numactl --hardware 2>/dev/null | awk '/^available:/{print $2}')
if command -v numactl >/dev/null && [[ ${NODES:-1} -gt 1 ]]; then
  last=$((NODES - 1))
  numactl --hardware > "$STEP_DIR/numactl_hardware.txt"
  for v in serial_fp32 opt_int8; do
    for mem in 0 $last; do
      for r in $(seq 1 3); do
        record "numa_${v}_cpu0_mem${mem}_run$r" numactl --cpunodebind=0 --membind=$mem "$BUILD"/ffn_bench \
          --weights=$S --variants=$v --tokens=1 --threads=1 "${B[@]}" --label="cpu0-mem$mem" --csv="$STEP_DIR/numa.csv"
      done
    done
  done
  for v in parallel_fp32 openblas opt_int8; do
    for pl in default interleave; do
      pre=(); [[ $pl == interleave ]] && pre=(numactl --interleave=all)
      for r in $(seq 1 3); do
        record "numa_${v}_tN_${pl}_run$r" ${pre[@]+"${pre[@]}"} "$BUILD"/ffn_bench --weights=$MED --variants=$v \
          --tokens=1,256 --threads=$PC "${B[@]}" --label="tN-$pl" --csv="$STEP_DIR/numa.csv"
      done
    done
  done
else
  echo "single NUMA node or no numactl: part B skipped" > "$STEP_DIR/numa_skipped.txt"
fi
