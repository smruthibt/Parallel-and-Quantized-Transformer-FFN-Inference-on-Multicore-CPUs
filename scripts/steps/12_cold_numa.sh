#!/usr/bin/env bash
# Step 12: cold cache x page placement x decomposition (D-59). Step 06 ran cold with the default
# placement: the main thread first-touches the weights, so on a multi-node machine (rome: 4 NUMA
# nodes, 8 L3 slices) every page sits on one node, and with the default "auto" decomposition
# (rows first) each L3 slice reads its rows' share of all the weights from DRAM. Here, GPT-2
# medium layer 12, cold (256 MB flush) and warm, all cores, M = 1, 8, 32, 256:
#   default      as step 06
#   interleave   numactl --interleave=all (pages spread over all nodes; skipped without numactl)
#   interleave + --decomp=tiles (fine 2-D tiles: more column blocks, so each thread's B share is smaller)
#   place_block+tiles  the same with --decomp=tiles (each weight read once)
#   (opt_int8 rows are repeated in REPEATS=3 separate processes: the same label appears 3 times in the CSV)
#   place_block  opt_int8 only: --place=block, each thread first-touches its own column block of the
#                packed weights (D-60); default page policy, no numactl. Run next to the default/interleave rows.
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/12_cold_numa "$0"

PC=$(pcores "$BUILD")
FLUSH_MB=${FLUSH_MB:-256}
TILE_C=${TILE_C:-64}
IL=(); command -v numactl >/dev/null && IL=(numactl --interleave=all)
# Real GPT-2 medium layer 12 when the exported file is present. Otherwise random weights of the same
# shape (1024 x 4096): the placement and cache effects depend on the shape, not the values, but the
# numbers are then not comparable with the earlier runs (recorded in the log below).
W=data/gpt2-medium/layer12.ffnw
if [[ -f $W ]]; then WSRC=(--weights=$W); else WSRC=(--synthetic=1024,4096); echo "NOTE: $W missing, using synthetic 1024x4096 weights" | tee "$STEP_DIR/synthetic_weights.txt"; fi
B=("${WSRC[@]}" --tokens=1,8,32,256 --threads=$PC --reps=20 --warmup=3 --stages)
for fl in 0 "$FLUSH_MB"; do
  tag=$([[ $fl == 0 ]] && echo warm || echo cold)
  for v in parallel_fp32 midterm_fp32 openblas opt_int8; do
    extra=(); [[ $v == midterm_fp32 ]] && extra=(--tile=$TILE_C)
    record "${tag}_${v}_default" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v ${extra[@]+"${extra[@]}"} \
      --label=default --csv="$STEP_DIR/cold_numa.csv"
    if [[ ${#IL[@]} -gt 0 ]]; then
      record "${tag}_${v}_interleave" "${IL[@]}" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v \
        ${extra[@]+"${extra[@]}"} --label=interleave --csv="$STEP_DIR/cold_numa.csv"
      if [[ $v == parallel_fp32 || $v == opt_int8 ]]; then
        record "${tag}_${v}_interleave_tiles" "${IL[@]}" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v \
          --decomp=tiles --label=interleave+tiles --csv="$STEP_DIR/cold_numa.csv"
      fi
    fi
    if [[ $v == opt_int8 ]]; then
      record "${tag}_${v}_place_block" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v --place=block         --label=place_block --csv="$STEP_DIR/cold_numa.csv"
      record "${tag}_${v}_place_block_tiles" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v --place=block         --decomp=tiles --label=place_block+tiles --csv="$STEP_DIR/cold_numa.csv"
      # Repeats in separate processes (page placement differs between processes, step 08): the table
      # takes the median over the REPEATS rows of a label.
      for r in $(seq 2 "${REPEATS:-3}"); do
        record "${tag}_${v}_default_r$r" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v --label=default           --csv="$STEP_DIR/cold_numa.csv"
        record "${tag}_${v}_place_block_r$r" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v --place=block           --label=place_block --csv="$STEP_DIR/cold_numa.csv"
        record "${tag}_${v}_place_block_tiles_r$r" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v           --place=block --decomp=tiles --label=place_block+tiles --csv="$STEP_DIR/cold_numa.csv"
        if [[ ${#IL[@]} -gt 0 ]]; then
          record "${tag}_${v}_interleave_r$r" "${IL[@]}" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v             --label=interleave --csv="$STEP_DIR/cold_numa.csv"
          record "${tag}_${v}_interleave_tiles_r$r" "${IL[@]}" "$BUILD"/ffn_bench "${B[@]}" --flush=$fl --variants=$v             --decomp=tiles --label=interleave+tiles --csv="$STEP_DIR/cold_numa.csv"
        fi
      done
    fi
  done
done
