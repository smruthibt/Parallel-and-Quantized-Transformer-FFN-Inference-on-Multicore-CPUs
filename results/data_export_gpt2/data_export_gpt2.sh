#!/usr/bin/env bash
# Data step: export GPT-2 FFN weights + captured FFN inputs/outputs (layers: first, middle, last).
# MODELS="gpt2 gpt2-medium" to include medium (~1.5 GB download on first use).
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
step_init results/data_export_gpt2 "$0"

for m in ${MODELS:-gpt2}; do
  record "export_$m" .venv/bin/python scripts/export_gpt2.py --model "$m" --tokens 256 --out data
  cp "data/$m/meta.json" "$STEP_DIR/meta_$m.json"
  (cd data && shasum -a 256 "$m"/*.ffn?) > "$STEP_DIR/data_hashes_$m.txt"
done
