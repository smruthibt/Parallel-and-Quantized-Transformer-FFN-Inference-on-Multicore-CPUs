#!/usr/bin/env bash
# Step 10: INT8 FFN accuracy on every exported layer (GPT-2 small 0/6/11, medium 0/12/23) for all
# 8 quantisation configurations, prefill (all 256 tokens per call) and decode (one token per call),
# with attribution of the error to the quantisation of W, X and H (D-50). Machine-independent
# (integer accumulation is exact; FP32 parts agree to ~1e-6 across machines, D-24), so it runs
# once, on the Mac. The int8/prefill outputs are dumped to data/acc_dumps/ (not versioned; sha256 in
# dump_hashes.txt) for checking the Python INT8 emulation used by step 11 (perplexity).
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/10_accuracy "$0"

DUMP=data/acc_dumps
mkdir -p "$DUMP"
LAYERS=data/gpt2/layer0.ffnw,data/gpt2/layer6.ffnw,data/gpt2/layer11.ffnw
LAYERS+=,data/gpt2-medium/layer0.ffnw,data/gpt2-medium/layer12.ffnw,data/gpt2-medium/layer23.ffnw
record accuracy "$BUILD"/ffn_accuracy --weights=$LAYERS --csv="$STEP_DIR/accuracy.csv" --dump-dir=$DUMP
(cd "$DUMP" && shasum -a 256 *.f32 2>/dev/null || sha256sum *.f32) > "$STEP_DIR/dump_hashes.txt"
