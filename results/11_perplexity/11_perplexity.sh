#!/usr/bin/env bash
# Step 11: GPT-2 small and medium perplexity on WikiText-2 (raw test, non-overlapping 1024-token
# windows) with FP32 FFNs and with every FFN replaced by the INT8 emulation of the C++ pipeline,
# for all 8 quantisation configurations (D-56). First checks the emulation against the C++
# opt_int8 outputs dumped by step 10 (run step 10 first). Runs on the Mac (PyTorch, CPU).
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
step_init results/11_perplexity "$0"

PY=(.venv/bin/python -I)
{ "${PY[@]}" -c 'import torch, transformers, pyarrow, huggingface_hub, numpy; print("torch", torch.__version__, "| transformers", transformers.__version__, "| pyarrow", pyarrow.__version__, "| huggingface_hub", huggingface_hub.__version__, "| numpy", numpy.__version__)'; } > "$STEP_DIR/python_env.txt" 2>&1
record validate "${PY[@]}" scripts/perplexity.py --validate gpt2,gpt2-medium
for m in gpt2 gpt2-medium; do
  record "ppl_$m" "${PY[@]}" scripts/perplexity.py --model $m --configs all --csv "$STEP_DIR/perplexity.csv"
done
