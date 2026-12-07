#!/usr/bin/env bash
# Write the standard tables for one or more step folders (run after the step, on any machine):
#   scripts/make_tables.sh results/02_decomposition-rome results/03_midterm_fp32-rome ...
# Each table file is regenerated from the folder's CSVs; the exact commands are appended to the
# folder's tables_commands.txt (decisions.md D-43).
set -eu
cd "$(dirname "$0")/.."
run() {  # run OUT CMD...   -> write CMD's stdout to OUT, log the command
  local out=$1; shift
  "$@" > "$out"
  { printf '$'; printf ' %q' "$@"; printf ' > %q\n' "$out"; } >> "$dir/tables_commands.txt"
}
for dir in "$@"; do
  dir=${dir%/}
  : > "$dir/tables_commands.txt"
  if [[ -f $dir/decomp.csv ]]; then
    run "$dir/decomp_table.txt" python3 scripts/summarize.py "$dir/decomp.csv" --stages
    for d in auto rows tiles; do
      run "$dir/best_table_$d.txt" python3 scripts/best_table.py "$dir/decomp.csv" --where decomp=$d \
        --variants serial_fp32,serial_int8,parallel_fp32,parallel_int8,opt_int8 \
        --ratio parallel_fp32/parallel_int8 --ratio parallel_fp32/opt_int8
    done
  fi
  if [[ -f $dir/tile_sweep.csv ]]; then
    run "$dir/tile_sweep_table.txt" python3 scripts/summarize.py "$dir/tile_sweep.csv"
  fi
  if [[ -f $dir/compare.csv ]]; then
    run "$dir/compare_table.txt" python3 scripts/summarize.py "$dir/compare.csv" --stages
    run "$dir/best_table.txt" python3 scripts/best_table.py "$dir/compare.csv" \
      --variants serial_fp32,midterm_fp32,openblas,opt_int8 \
      --ratio midterm_fp32/opt_int8 --ratio openblas/opt_int8
  fi
  if [[ -f $dir/model_size.csv ]]; then
    run "$dir/model_size_table.txt" python3 scripts/summarize.py "$dir/model_size.csv"
    run "$dir/model_size_table_stages.txt" python3 scripts/summarize.py "$dir/model_size.csv" --stages
    run "$dir/best_table.txt" python3 scripts/best_table.py "$dir/model_size.csv" \
      --variants serial_fp32,parallel_fp32,midterm_fp32,openblas,opt_int8 \
      --ratio midterm_fp32/opt_int8 --ratio openblas/opt_int8
    run "$dir/best_vs_best.txt" python3 scripts/best_vs_best.py "$dir/model_size.csv"
  fi
  # steps 05-09 (D-55)
  [[ -f $dir/kernels.csv ]] && run "$dir/kernels_table.txt" python3 scripts/step_tables.py kernels "$dir/kernels.csv"
  [[ -f $dir/cold.csv ]] && run "$dir/cold_table.txt" python3 scripts/step_tables.py cold "$dir/cold.csv"
  [[ -f $dir/variance.csv ]] && run "$dir/variance_table.txt" python3 scripts/step_tables.py variance "$dir/variance.csv"
  [[ -f $dir/numa.csv ]] && run "$dir/numa_table.txt" python3 scripts/step_tables.py numa "$dir/numa.csv"
  [[ -f $dir/fusion.csv ]] && run "$dir/fusion_table.txt" python3 scripts/step_tables.py fusion "$dir/fusion.csv"
  [[ -f $dir/schedule.csv ]] && run "$dir/schedule_table.txt" python3 scripts/step_tables.py schedule "$dir/schedule.csv"
  [[ -f $dir/cold_numa.csv ]] && run "$dir/cold_numa_table.txt" python3 scripts/step_tables.py coldnuma "$dir/cold_numa.csv"
  [[ $dir == *07_machine* ]] && run "$dir/machine_table.txt" python3 scripts/step_tables.py machine "$dir"
  [[ $dir == *14_numa_pages* ]] && run "$dir/numa_pages_table.txt" python3 scripts/numa_pages_table.py "$dir"
  [[ -f $dir/arm_selection.csv ]] && run "$dir/arm_selection_table.txt" python3 scripts/arm_selection_table.py "$dir/arm_selection.csv"
  [[ -f $dir/cold_followup.csv ]] && run "$dir/cold_followup_table.txt" python3 scripts/cold_followup_table.py "$dir/cold_followup.csv"
  [[ -f $dir/cold_protocol.csv ]] && run "$dir/cold_protocol_table.txt" python3 scripts/cold_protocol_compare.py "$dir/cold_protocol.csv"
  [[ -f $dir/layer_cycle.csv ]] && run "$dir/layer_cycle_table.txt" python3 scripts/cycle_compare.py "$dir/layer_cycle.csv"
  echo "tables written for $dir"
done
