#!/usr/bin/env bash
# Step 13: a fair FP32 baseline and the accurate quantisation recipe (D-61).
#
# Two gaps in the earlier steps:
#  1. Steps 02-06 place the weight pages by first touch from the main thread: on a multi-node machine
#     (rome, 4 NUMA nodes) every page sits on one node, which slows FP32 (up to 2x, step 08) but not
#     INT8 (its weights stay in the L3 slices). So "best FP32" there is handicapped. Here every FP32
#     variant also runs under `numactl --interleave=all` (skipped without numactl), at every M of step 06.
#  2. Every INT8 timing used the benchmark's default recipe (per-channel weights, symmetric per-tensor
#     activations), which costs +31.6% perplexity on GPT-2 small (step 11). The accurate recipe
#     (per-channel, asymmetric, per-token: +0.12%) was never timed. Here opt_int8 runs with both recipes,
#     under default and interleaved placement, with the auto and tiles decompositions.
#
# Labels encode the configuration:  fp32_il | int8_<def|acc>_<il|first>  (il = numactl --interleave=all,
# first = default first touch); the CSV columns wq/aq/agran/decomp/variant/tile also record it.
# Analysis: python3 scripts/fair_compare.py results/13_fair_baseline-<p>/fair.csv
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
# MODELS="gpt2:6" OUT_TAG=_small runs only the small layer into results/13_fair_baseline_small-<p>/ (the medium run stays)
MODELS=${MODELS:-"gpt2:6 gpt2-medium:12"}
step_init results/13_fair_baseline${OUT_TAG:-} "$0"

FLUSH_MB=${FLUSH_MB:-256}
THREADS=${THREADS:-4,8,16}
IL=()
if command -v numactl >/dev/null; then IL=(numactl --interleave=all); else
  echo "NOTE: numactl not found: the 'il' runs use the default placement" | tee "$STEP_DIR/no_numactl.txt"
fi
DEF=(--wq=per_channel --aq=sym --agran=per_tensor)   # the recipe of every earlier timing (D-09)
ACC=(--wq=per_channel --aq=asym --agran=per_token)   # best recipe of steps 10/11

for ml in $MODELS; do
  model=${ml%%:*}; layer=${ml##*:}
  W=data/$model/layer$layer.ffnw
  if [[ ! -f $W ]]; then
    echo "NOTE: $W missing, skipped" | tee -a "$STEP_DIR/skipped.txt"
    continue
  fi
  COMMON=(--weights=$W --tokens=1,8,32,64,128,256 --threads=$THREADS --reps=20 --warmup=3 --stages
          --csv="$STEP_DIR/fair.csv")
  for fl in 0 "$FLUSH_MB"; do
    tag=$([[ $fl == 0 ]] && echo warm || echo cold)
    # FP32 under interleaved pages: the strongest recorded FP32 on a multi-node machine
    for cfg in "parallel_fp32:--decomp=auto:p_auto" "parallel_fp32:--decomp=tiles:p_tiles" \
               "midterm_fp32:--tile=32:m32" "midterm_fp32:--tile=64:m64" "openblas:--decomp=auto:blas"; do
      v=${cfg%%:*}; rest=${cfg#*:}; opt=${rest%%:*}; name=${rest##*:}
      record "${model}_${tag}_fp32_${name}_il" ${IL[@]+"${IL[@]}"} "$BUILD"/ffn_bench "${COMMON[@]}" --flush=$fl \
        --variants=$v $opt --label=fp32_il
    done
    # INT8: both recipes, both placements, both decompositions
    for recipe in def acc; do
      if [[ $recipe == def ]]; then Q=("${DEF[@]}"); else Q=("${ACC[@]}"); fi
      for place in il first; do
        for dec in auto tiles; do
          pre=(); [[ $place == il ]] && pre=(${IL[@]+"${IL[@]}"})
          record "${model}_${tag}_int8_${recipe}_${place}_${dec}" ${pre[@]+"${pre[@]}"} "$BUILD"/ffn_bench \
            "${COMMON[@]}" --flush=$fl --variants=opt_int8 "${Q[@]}" --decomp=$dec --label=int8_${recipe}_${place}
        done
      done
    done
  done
done
