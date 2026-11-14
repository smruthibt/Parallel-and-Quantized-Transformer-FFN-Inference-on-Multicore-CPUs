#!/usr/bin/env bash
# Write the standard tables for one or more step folders (run after the step, on any machine):
#   scripts/make_tables.sh results/02_decomposition-rome results/03_midterm_fp32-rome ...
# Each table file is regenerated from the folder's CSVs; the exact commands are appended to the
# folder's tables_commands.txt (decisions.md D-43).
set -u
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
      --variants serial_fp32,midterm_fp32,openblas,opt_int8 \
      --ratio midterm_fp32/opt_int8 --ratio openblas/opt_int8
  fi
  echo "tables written for $dir"
done
