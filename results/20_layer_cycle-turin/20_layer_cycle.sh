#!/usr/bin/env bash
# Step 20: which cold-cache protocol predicts a model's layer-after-layer behaviour? (D-71)
#
# Step 19 showed that the cold INT8:FP32 speedup at small M depends on how the caches are emptied (turin
# medium decode 1.7-3.8x). A model's decode step does not flush anything: it calls every layer in turn, so
# each layer's weights are evicted by the other layers' (and by attention). Here, in one job and with the
# configurations of step 19 (five FP32 configurations, default and interleaved pages; opt_int8, accurate
# recipe, auto and tiles, default, block and interleaved pages; 16 threads), each model's FFN is timed
#   warm         one layer called repeatedly (no eviction)
#   cycle        L layers (independent copies of the weights) called in turn: L = 12 for GPT-2 small,
#                24 for medium, their real depth; every call is a sample (ffn_bench --cycle=L)
#   cycle+gap    the same, with a separate attention-sized buffer per layer read between calls
#                (9 MB small, 16 MB medium: the FP32 attention weights of one block)
#   4 protocols  write:main read:main write:local read:local (256 MB eviction before every call, step 19)
# three processes per configuration, mode and model order reversed on even repeats.
# Table: python3 scripts/cycle_compare.py results/20_layer_cycle-<p>/layer_cycle.csv
# Off Linux the local and mapped protocols are skipped (noted in limitations.txt).
# Mac smoke run: STEP_NAME=20_layer_cycle-m2-smoke MODELS="gpt2:6:12:9" PROTOCOLS="write:main" REPEATS=2 \
#   REPS=5 TOKENS=1,32,256 bash scripts/steps/20_layer_cycle.sh
set -eu
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
MODELS=${MODELS:-"gpt2:6:12:9 gpt2-medium:12:24:16"}   # model:layer:depth:attention MB
PROTOCOLS=${PROTOCOLS:-"write:main read:main write:local read:local"}
REPEATS=${REPEATS:-3}
REPS=${REPS:-20}
WARMUP=${WARMUP:-3}
TOKENS=${TOKENS:-1,8,32,64,128,256}
FLUSH_MB=${FLUSH_MB:-256}
THREADS=${THREADS:-$(pcores "$BUILD")}
read -r -a models <<< "$MODELS"
read -r -a protocols <<< "$PROTOCOLS"
dropped=()
if [[ $(uname -s) != Linux ]]; then   # worker-local and mapped eviction buffers need mbind (Linux, D-66)
  kept=()
  for p in "${protocols[@]}"; do
    if [[ $p == *:local || $p == *:mapped ]]; then dropped+=("$p"); else kept+=("$p"); fi
  done
  protocols=(${kept[@]+"${kept[@]}"})
fi
for m in "${models[@]}"; do
  IFS=: read -r model layer _ _ <<< "$m"
  [[ -f data/$model/layer$layer.ffnw ]] || { echo "weights missing for $m" >&2; exit 1; }
done
step_init "results/${STEP_NAME:-20_layer_cycle}" "$0"
{ echo "MODELS=$MODELS"; echo "PROTOCOLS=$PROTOCOLS"; echo "REPEATS=$REPEATS REPS=$REPS WARMUP=$WARMUP"
  echo "TOKENS=$TOKENS THREADS=$THREADS FLUSH_MB=$FLUSH_MB"; } > "$STEP_DIR/parameters.txt"

fp32_places=(first); int8_places=(first block)
if [[ $(uname -s) == Linux ]] && command -v numactl >/dev/null; then
  fp32_places+=(il); int8_places+=(il)
else
  echo "numactl unavailable: no interleaved runs, so this run lacks the fair FP32 baseline of steps 13/19." \
    >> "$STEP_DIR/limitations.txt"
fi
if ((${#dropped[@]})); then
  echo "not Linux: protocols ${dropped[*]} skipped (their eviction buffers need mbind)." >> "$STEP_DIR/limitations.txt"
fi
FP32_CFGS=("parallel_fp32:--decomp=auto:p_auto" "parallel_fp32:--decomp=tiles:p_tiles"
           "midterm_fp32:--tile=32:m32" "midterm_fp32:--tile=64:m64" "openblas:--decomp=auto:blas")
ACC=(--wq=per_channel --aq=asym --agran=per_token)   # accurate recipe of steps 10, 11, 13 and 19

modes=(warm cycle cycle_gap ${protocols[@]+"${protocols[@]}"})
for ((r=1; r<=REPEATS; ++r)); do
  md_order=("${modes[@]}"); m_order=("${models[@]}")
  if ((r % 2 == 0)); then
    md_order=(); for ((i=${#modes[@]}-1; i>=0; --i)); do md_order+=("${modes[i]}"); done
    m_order=(); for ((i=${#models[@]}-1; i>=0; --i)); do m_order+=("${models[i]}"); done
  fi
  uptime >> "$STEP_DIR/load.txt"
  for mode in "${md_order[@]}"; do
    for m in "${m_order[@]}"; do
      IFS=: read -r model layer depth gap <<< "$m"
      case $mode in
        warm)      mopt=() ;;
        cycle)     mopt=(--cycle="$depth") ;;
        cycle_gap) mopt=(--cycle="$depth" --cycle-gap-mb="$gap") ;;
        *)         mopt=(--flush="$FLUSH_MB" --flush-mode="${mode%%:*}" --flush-place="${mode##*:}") ;;
      esac
      tag=${mode/:/_}
      COMMON=(--weights="data/$model/layer$layer.ffnw" --tokens="$TOKENS" --threads="$THREADS" --reps="$REPS"
              --warmup="$WARMUP" --stages ${mopt[@]+"${mopt[@]}"} --csv="$STEP_DIR/layer_cycle.csv")
      for place in "${fp32_places[@]}"; do
        pre=(); [[ $place == il ]] && pre=(numactl --interleave=all)
        for cfg in "${FP32_CFGS[@]}"; do
          v=${cfg%%:*}; rest=${cfg#*:}; opt=${rest%%:*}; name=${rest##*:}
          record "${model}_${tag}_fp32_${name}_${place}_r$r" ${pre[@]+"${pre[@]}"} "$BUILD/ffn_bench" \
            "${COMMON[@]}" --variants="$v" "$opt" --label="fp32_${place}_r$r"
        done
      done
      for place in "${int8_places[@]}"; do
        pre=(); popt=(--place=main)
        [[ $place == il ]] && pre=(numactl --interleave=all)
        [[ $place == block ]] && popt=(--place=block)
        for dec in auto tiles; do
          record "${model}_${tag}_int8_${place}_${dec}_r$r" ${pre[@]+"${pre[@]}"} "$BUILD/ffn_bench" \
            "${COMMON[@]}" --variants=opt_int8 "${ACC[@]}" --decomp="$dec" "${popt[@]}" --label="int8_${place}_r$r"
        done
      done
    done
  done
done
record table python3 scripts/cycle_compare.py "$STEP_DIR/layer_cycle.csv" --repeats="$REPEATS"
cp "$STEP_DIR/logs/table.stdout.log" "$STEP_DIR/summary.txt"
