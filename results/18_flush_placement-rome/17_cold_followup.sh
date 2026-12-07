#!/usr/bin/env bash
# Controlled follow-up to steps 14/15. Compare real FFN write/read flushes
# and short/settled warm-up, with page reports and stage timing. This measures
# hypotheses; it does not attribute a gap to TLB misses without hardware evidence.
set -eu
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init "results/${STEP_NAME:-17_cold_followup}" "$0"
REPEATS=${REPEATS:-3}
REPS=${REPS:-100}
THREADS=${THREADS:-$(pcores "$BUILD")}
WARMUPS=${WARMUPS:-3,1000}
FLUSH_MB=${FLUSH_MB:-256}
W=${WEIGHTS:-data/gpt2-medium/layer12.ffnw}
[[ -f $W ]] || { echo "weights missing: $W" >&2; exit 1; }
placements=(main block block_thp)
if [[ $(uname -s) == Linux ]] && command -v numactl >/dev/null; then
  placements+=(interleave)
else
  echo "NUMA interleave unavailable; local results cannot resolve the ARC placement questions." > "$STEP_DIR/limitations.txt"
fi
IFS=, read -r -a warmups <<< "$WARMUPS"
IFS=, read -r -a flush_places <<< "${FLUSH_PLACES:-main}"
for ((r=1; r<=REPEATS; ++r)); do
  modes=(write read none)
  if ((r % 2 == 0)); then modes=(none read write); fi
  for mode in "${modes[@]}"; do
    flush=$FLUSH_MB
    [[ $mode != none ]] || flush=0
    for flush_place in "${flush_places[@]}"; do
      # Warm runs have no eviction buffer; don't duplicate the control.
      if [[ $mode == none && $flush_place != main ]]; then continue; fi
      for warmup in "${warmups[@]}"; do
        for placement in "${placements[@]}"; do
          prefix=(); place=$placement
          if [[ $placement == interleave ]]; then prefix=(numactl --interleave=all); place=main; fi
          # --place is in the label because older CSVs do not record placement.
          label="${placement}_r$r"
          record "${placement}_${mode}_fp${flush_place}_w${warmup}_r$r" ${prefix[@]+"${prefix[@]}"} "$BUILD/ffn_bench" \
            --weights="$W" --variants=opt_int8 --tokens=1 --threads="$THREADS" \
            --reps="$REPS" --warmup="$warmup" --decomp=tiles --place="$place" \
            --flush="$flush" --flush-mode="${mode/none/write}" --flush-place="$flush_place" --stages --page-report \
            --label="$label" --csv="$STEP_DIR/cold_followup.csv"
        done
    done
    done
  done
done
record table python3 scripts/cold_followup_table.py "$STEP_DIR/cold_followup.csv" --repeats="$REPEATS"
cp "$STEP_DIR/logs/table.stdout.log" "$STEP_DIR/summary.txt"
