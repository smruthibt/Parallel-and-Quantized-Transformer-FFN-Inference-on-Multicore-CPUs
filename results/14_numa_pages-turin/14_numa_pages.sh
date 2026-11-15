#!/usr/bin/env bash
# Step 14: where do the weight pages really sit? (D-62)
#
# Steps 08 and 12 inferred page placement from timings, and left three things unexplained: block placement
# (`--place=block`) trails `numactl --interleave` at M = 1 although the decomposition matches; warm
# `place_block` is 10-20% faster even on the one-node machine; and the huge-page explanation did not show in the
# timings. Here `ffn_bench --page-report` asks the kernel (move_pages, query mode) for the NUMA node of every
# page of the packed weights and compares it with the node of the thread that reads each column block at
# M = 1 (one block per thread), and prints the huge pages of the mapping, the madvise return codes and the
# node of the small arrays. Placements: default first touch (main), numactl --interleave (il), block, and
# block_thp (block without MADV_NOHUGEPAGE). Each runs short (50 reps) and long (REPS_LONG, default 100000,
# a few seconds, so that automatic NUMA balancing, if enabled, has time to migrate pages), and REPEATS times in
# separate processes. The report is printed after packing and after timing.
# Table: python3 scripts/numa_pages_table.py results/14_numa_pages-<p>
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/14_numa_pages "$0"

PC=$(pcores "$BUILD")
REPEATS=${REPEATS:-3}
REPS_LONG=${REPS_LONG:-100000}
W=data/gpt2-medium/layer12.ffnw
if [[ -f $W ]]; then WSRC=(--weights=$W); else
  WSRC=(--synthetic=1024,4096); echo "NOTE: $W missing, using synthetic 1024x4096 weights" | tee "$STEP_DIR/synthetic_weights.txt"
fi
IL=(); command -v numactl >/dev/null && IL=(numactl --interleave=all)

record kernel_settings bash -c 'for f in /proc/sys/kernel/numa_balancing /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag /sys/kernel/mm/transparent_hugepage/shmem_enabled; do echo "$f: $(cat $f 2>&1)"; done; numactl --hardware 2>&1 | head -12'

for r in $(seq 1 "$REPEATS"); do
  for dur in short long; do
    reps=50; [[ $dur == long ]] && reps=$REPS_LONG
    COMMON=("${WSRC[@]}" --variants=opt_int8 --tokens=1 --threads=$PC --reps=$reps --warmup=3 --page-report)
    record "first_${dur}_r$r" "$BUILD"/ffn_bench "${COMMON[@]}" --place=main
    if [[ ${#IL[@]} -gt 0 ]]; then record "il_${dur}_r$r" "${IL[@]}" "$BUILD"/ffn_bench "${COMMON[@]}" --place=main; fi
    record "block_${dur}_r$r" "$BUILD"/ffn_bench "${COMMON[@]}" --place=block
    record "block_thp_${dur}_r$r" "$BUILD"/ffn_bench "${COMMON[@]}" --place=block_thp
  done
done
