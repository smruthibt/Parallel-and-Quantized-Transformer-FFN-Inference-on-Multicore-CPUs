#!/usr/bin/env bash
# Separate weight placement from the process-wide policy's effect on eviction.
# The local flush mapping uses MPOL_LOCAL even under numactl --interleave.
set -eu
cd "$(dirname "$0")/../.."
[[ $(uname -s) == Linux ]] || { echo "step 18 requires Linux NUMA policy support" >&2; exit 1; }
export STEP_NAME=18_flush_placement FLUSH_PLACES=main,mapped,local
export WARMUPS=${WARMUPS:-1000}
bash scripts/steps/17_cold_followup.sh
cp "$0" "results/18_flush_placement${STEP_SUFFIX:-}/"
source scripts/lib_record.sh
STEP_DIR="results/18_flush_placement${STEP_SUFFIX:-}"
record cli_tests python3 scripts/test_bench_cli.py "${BUILD:-build}/ffn_bench"
record table_tests python3 scripts/test_followup_tables.py
