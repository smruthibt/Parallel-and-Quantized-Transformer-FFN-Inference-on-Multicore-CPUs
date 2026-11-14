#!/usr/bin/env bash
# Step 06: warm vs cold cache (D-52). Every timed repetition is preceded by touching FLUSH_MB
# (default 256 MB, > the last-level cache of every machine used: rome 8 x 16 MB, turin 2 x 32 MB,
# M2 Pro 24 MB SLC) on all CPUs, so the layer's weights have to come from DRAM -- as in real decode,
# where each of the model's layers streams its weights once per token. The same configurations
# are also run warm (no flush) in this step, in the same session, for a like-for-like ratio.
# Variants: serial_fp32, parallel_fp32 (auto), midterm_fp32 (tile TILE_C, default 64), openblas,
# opt_int8 (auto kernel); GPT-2 small layer 6 and medium layer 12; M = 1..256; threads 1..cores.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/06_cold_cache "$0"

FLUSH_MB=${FLUSH_MB:-256}
TILE_C=${TILE_C:-64}
for ml in gpt2:6 gpt2-medium:12; do
  model=${ml%%:*}; layer=${ml##*:}
  COMMON=(--weights=data/$model/layer$layer.ffnw --tokens=1,8,32,64,128,256 --reps=20 --warmup=3 --stages
          --label="$(hostname -s)" --csv="$STEP_DIR/cold.csv")
  [[ -n "${THREADS:-}" ]] && COMMON+=(--threads=$THREADS)
  for fl in 0 "$FLUSH_MB"; do
    tag=$([[ $fl == 0 ]] && echo warm || echo cold)
    record "${model}_${tag}_serial_fp32" "$BUILD"/ffn_bench "${COMMON[@]}" --flush=$fl --variants=serial_fp32
    record "${model}_${tag}_parallel_fp32" "$BUILD"/ffn_bench "${COMMON[@]}" --flush=$fl --variants=parallel_fp32
    record "${model}_${tag}_midterm_fp32" "$BUILD"/ffn_bench "${COMMON[@]}" --flush=$fl --variants=midterm_fp32 --tile=$TILE_C
    record "${model}_${tag}_openblas" "$BUILD"/ffn_bench "${COMMON[@]}" --flush=$fl --variants=openblas
    record "${model}_${tag}_opt_int8" "$BUILD"/ffn_bench "${COMMON[@]}" --flush=$fl --variants=opt_int8
  done
done
