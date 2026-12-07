#!/usr/bin/env bash
# Step 19: the cold INT8:FP32 comparison of step 13 under controlled eviction protocols (D-67).
#
# Steps 17-18 (D-65, D-66) showed that the cold-cache protocol itself (write or read eviction, where the
# eviction buffer's pages live, their size) changes INT8's cold time by up to 2.7x, but FP32 was never
# re-measured under those controls, so the cold speedups of step 13 are known only for the default
# protocol. Here the five FP32 configurations of step 13 and opt_int8 with the accurate recipe run in the
# same job under each protocol, cold only, at the physical core count (every cold winner of step 13 used
# 16 threads), three processes per configuration, with the protocol and model order reversed on even
# repeats to spread drift.
#
# Placements: first = default first touch; il = numactl --interleave=all (step 13's fair FP32 baseline);
# block = --place=block (INT8 only, D-60). Labels: <fp32|int8>_<placement>_r<repeat>; the CSV records
# variant, decomp, tile, flush_mode and flush_place.
# Table: python3 scripts/cold_protocol_compare.py results/19_cold_protocol-<p>/cold_protocol.csv
# Mac smoke run (no numactl, no local/mapped buffers):
#   STEP_NAME=19_cold_protocol-m2-smoke PROTOCOLS="write:main read:main" MODELS=gpt2:6 REPEATS=2 REPS=3 \
#     TOKENS=1,8 bash scripts/steps/19_cold_protocol.sh
set -eu
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
MODELS=${MODELS:-"gpt2-medium:12 gpt2:6"}
PROTOCOLS=${PROTOCOLS:-"write:main read:main write:local read:local"}
REPEATS=${REPEATS:-3}
REPS=${REPS:-20}
WARMUP=${WARMUP:-3}
TOKENS=${TOKENS:-1,8,32,64,128,256}
FLUSH_MB=${FLUSH_MB:-256}
THREADS=${THREADS:-$(pcores "$BUILD")}
read -r -a models <<< "$MODELS"
read -r -a protocols <<< "$PROTOCOLS"
for ml in "${models[@]}"; do
  [[ -f data/${ml%%:*}/layer${ml##*:}.ffnw ]] || { echo "weights missing for $ml" >&2; exit 1; }
done
step_init "results/${STEP_NAME:-19_cold_protocol}" "$0"
{ echo "MODELS=$MODELS"; echo "PROTOCOLS=$PROTOCOLS"; echo "REPEATS=$REPEATS REPS=$REPS WARMUP=$WARMUP"
  echo "TOKENS=$TOKENS THREADS=$THREADS FLUSH_MB=$FLUSH_MB"; } > "$STEP_DIR/parameters.txt"

fp32_places=(first); int8_places=(first block)
if [[ $(uname -s) == Linux ]] && command -v numactl >/dev/null; then
  fp32_places+=(il); int8_places+=(il)
else
  echo "numactl unavailable: no interleaved runs, so this run lacks step 13's fair FP32 baseline." \
    > "$STEP_DIR/limitations.txt"
fi
FP32_CFGS=("parallel_fp32:--decomp=auto:p_auto" "parallel_fp32:--decomp=tiles:p_tiles"
           "midterm_fp32:--tile=32:m32" "midterm_fp32:--tile=64:m64" "openblas:--decomp=auto:blas")
ACC=(--wq=per_channel --aq=asym --agran=per_token)   # accurate recipe of steps 10, 11 and 13

for ((r=1; r<=REPEATS; ++r)); do
  p_order=("${protocols[@]}"); m_order=("${models[@]}")
  if ((r % 2 == 0)); then
    p_order=(); for ((i=${#protocols[@]}-1; i>=0; --i)); do p_order+=("${protocols[i]}"); done
    m_order=(); for ((i=${#models[@]}-1; i>=0; --i)); do m_order+=("${models[i]}"); done
  fi
  uptime >> "$STEP_DIR/load.txt"
  for proto in "${p_order[@]}"; do
    mode=${proto%%:*}; fplace=${proto##*:}
    for ml in "${m_order[@]}"; do
      model=${ml%%:*}; layer=${ml##*:}
      COMMON=(--weights="data/$model/layer$layer.ffnw" --tokens="$TOKENS" --threads="$THREADS" --reps="$REPS"
              --warmup="$WARMUP" --stages --flush="$FLUSH_MB" --flush-mode="$mode" --flush-place="$fplace"
              --page-report --csv="$STEP_DIR/cold_protocol.csv")
      for place in "${fp32_places[@]}"; do
        pre=(); [[ $place == il ]] && pre=(numactl --interleave=all)
        for cfg in "${FP32_CFGS[@]}"; do
          v=${cfg%%:*}; rest=${cfg#*:}; opt=${rest%%:*}; name=${rest##*:}
          record "${model}_${mode}_${fplace}_fp32_${name}_${place}_r$r" ${pre[@]+"${pre[@]}"} "$BUILD/ffn_bench" \
            "${COMMON[@]}" --variants="$v" "$opt" --label="fp32_${place}_r$r"
        done
      done
      for place in "${int8_places[@]}"; do
        pre=(); popt=(--place=main)
        [[ $place == il ]] && pre=(numactl --interleave=all)
        [[ $place == block ]] && popt=(--place=block)
        for dec in auto tiles; do
          record "${model}_${mode}_${fplace}_int8_${place}_${dec}_r$r" ${pre[@]+"${pre[@]}"} "$BUILD/ffn_bench" \
            "${COMMON[@]}" --variants=opt_int8 "${ACC[@]}" --decomp="$dec" "${popt[@]}" --label="int8_${place}_r$r"
        done
      done
    done
  done
done
record table python3 scripts/cold_protocol_compare.py "$STEP_DIR/cold_protocol.csv" --repeats="$REPEATS"
cp "$STEP_DIR/logs/table.stdout.log" "$STEP_DIR/summary.txt"
