#!/usr/bin/env bash
# Step 21: GPT-2 end to end with the native FFN (D-69, D-70, D-72, D-73).
#
# Stock GPT-2 (PyTorch's FFN), GPT-2 with the native FP32 FFN and GPT-2 with the native INT8 FFN (accurate
# recipe) on identical inputs: prompt latency, median and p95 time per generated token with the KV cache,
# the FFN's share of each, memory, WikiText-2 perplexity and the generated tokens. One configuration per
# process, three processes each, configuration order reversed on even repeats; perplexity in its own
# process per configuration. The library is built here (make lib) and checked against PyTorch and the
# INT8 emulation (scripts/native_ffn.py --check, which fails above its tolerance) before any timing.
# Linking: PyTorch's own OpenMP runtime, checked on Linux by the loader's binding log (D-73).
# Native kernels: with LAYER_CSV (step 20 on the same machine) scripts/pick_native_config.py picks the fastest
# runnable FP32 and INT8 configurations of its cycle+gap mode (D-72); without it, native_ffn's defaults.
# FP32_CFG / INT8_CFG override either.
# Table: python3 scripts/e2e_table.py results/21_e2e_gpt2-<p>/ [--layer-csv <step 20 CSV>]
# Mac smoke run: STEP_NAME=21_e2e_gpt2-m2-smoke REPEATS=2 RUNS=2 GEN=8 PPL_WINDOWS=2 \
#   LAYER_CSV=results/20_layer_cycle-m2-smoke/layer_cycle.csv bash scripts/steps/21_e2e_gpt2.sh
set -eu
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
PYTHON=${PYTHON:-.venv/bin/python}
MODEL=${MODEL:-gpt2}
THREADS=${THREADS:-$(pcores "$BUILD")}
PROMPTS=${PROMPTS:-32,256}
GEN=${GEN:-64}
RUNS=${RUNS:-5}
WARMUP=${WARMUP:-2}
REPEATS=${REPEATS:-3}
PPL_WINDOWS=${PPL_WINDOWS:-100000}   # all windows of the test split; 0 skips perplexity
CONFIGS=${CONFIGS:-"stock fp32 int8"}
LAYER_CSV=${LAYER_CSV:-}             # step 20 CSV of the same machine: native kernels, isolated prediction
FP32_CFG=${FP32_CFG:-}
INT8_CFG=${INT8_CFG:-}
read -r -a configs <<< "$CONFIGS"
step_init "results/${STEP_NAME:-21_e2e_gpt2}" "$0"
{ echo "MODEL=$MODEL THREADS=$THREADS PROMPTS=$PROMPTS GEN=$GEN RUNS=$RUNS WARMUP=$WARMUP REPEATS=$REPEATS"
  echo "PPL_WINDOWS=$PPL_WINDOWS CONFIGS=$CONFIGS PYTHON=$PYTHON LAYER_CSV=$LAYER_CSV"; } > "$STEP_DIR/parameters.txt"

# Link the library against PyTorch's own OpenMP runtime, so that one runtime and one thread pool serve both
# (D-69, D-73): macOS wheels bundle libomp; Linux wheels bundle their own GNU libgomp (torch/lib or
# torch.libs). Without a bundled copy (PyTorch built against the system libgomp) the compiler's runtime is
# that same library.
# Relinked every time, so the runtime named here is the one linked.
if [[ $(uname -s) == Darwin ]]; then
  TORCH_LIB=$("$PYTHON" -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
  rm -f "$BUILD/libffn.dylib"
  record build_lib make lib BUILD="$BUILD" LIB_OMP_LIBS="-L$TORCH_LIB -lomp -Wl,-rpath,$TORCH_LIB"
  record lib_deps otool -L "$BUILD/libffn.dylib"
else
  TORCH_GOMP=$("$PYTHON" -c "import glob, os, torch; d = os.path.dirname(torch.__file__); \
print('\n'.join(sorted(glob.glob(d + '/lib/libgomp*.so*') + glob.glob(d + '.libs/libgomp*.so*'))))")
  n_gomp=$(grep -c . <<< "$TORCH_GOMP" || true)
  ((n_gomp <= 1)) || { echo "more than one libgomp in PyTorch's wheel: $TORCH_GOMP" >&2; exit 1; }
  echo "TORCH_GOMP=${TORCH_GOMP:-(none bundled: compiler default)}" >> "$STEP_DIR/parameters.txt"
  rm -f "$BUILD/libffn.so"
  if [[ -n $TORCH_GOMP ]]; then
    record build_lib make lib BUILD="$BUILD" LIB_OMP_LIBS="$TORCH_GOMP -Wl,-rpath,$(dirname "$TORCH_GOMP")"
  else
    record build_lib make lib BUILD="$BUILD"
  fi
  record lib_deps readelf -d "$BUILD/libffn.so"
  # Validator: inside a PyTorch process, every OpenMP call of the library must bind to one runtime
  # (LD_BIND_NOW resolves all symbols at load; the loader's binding log is filtered and deleted).
  probe=$(mktemp -d)
  record omp_probe env LD_BIND_NOW=1 LD_DEBUG=bindings LD_DEBUG_OUTPUT="$probe/ld" FFN_BUILD="$BUILD" "$PYTHON" -c \
    "import sys; sys.path.insert(0, 'scripts'); from native_ffn import NativeLib; NativeLib()"
  record omp_binding sh -c 'cat "$1"/ld.* | grep -E "binding file [^ ]*libffn\.so .* normal symbol .(GOMP|omp)_" \
    | sed -E "s/.* to ([^ ]+) \[.*/\1/" | sort | uniq -c' omp_binding "$probe"
  rm -rf "$probe"
  n_rt=$(grep -c . "$STEP_DIR/logs/omp_binding.stdout.log" || true)
  ((n_rt == 1)) || { echo "the library's OpenMP calls bind to $n_rt runtimes (expected 1)" >&2; exit 1; }
fi
record versions "$PYTHON" -c "import importlib.metadata as m, sys; print(sys.version); \
[print(d.metadata['Name'], d.version) for d in sorted(m.distributions(), key=lambda d: d.metadata['Name'].lower())]"
if [[ -n $LAYER_CSV ]]; then
  record pick "$PYTHON" scripts/pick_native_config.py "$LAYER_CSV" --model="$MODEL" --prompts="$PROMPTS" \
    --threads="$THREADS"
  [[ -n $FP32_CFG ]] || FP32_CFG=$(sed -n 's/^fp32 //p' "$STEP_DIR/logs/pick.stdout.log")
  [[ -n $INT8_CFG ]] || INT8_CFG=$(sed -n 's/^int8 //p' "$STEP_DIR/logs/pick.stdout.log")
fi
echo "FP32_CFG=${FP32_CFG:-(native_ffn default)}  INT8_CFG=${INT8_CFG:-(native_ffn default)}" >> "$STEP_DIR/parameters.txt"
ncfg() {  # the --native-config option of configuration $1 (none for stock or when the default applies)
  case $1 in
    fp32) [[ -n $FP32_CFG ]] && echo "--native-config=$FP32_CFG" ;;
    int8) [[ -n $INT8_CFG ]] && echo "--native-config=$INT8_CFG" ;;
  esac
  return 0
}
chk=()
[[ -n $FP32_CFG ]] && chk+=(--fp32-config="$FP32_CFG")
[[ -n $INT8_CFG ]] && chk+=(--int8-config="$INT8_CFG")
record check env FFN_BUILD="$BUILD" "$PYTHON" scripts/native_ffn.py --check --threads="$THREADS" ${chk[@]+"${chk[@]}"}

COMMON=(--model="$MODEL" --threads="$THREADS")
for ((r=1; r<=REPEATS; ++r)); do
  order=("${configs[@]}")
  if ((r % 2 == 0)); then order=(); for ((i=${#configs[@]}-1; i>=0; --i)); do order+=("${configs[i]}"); done; fi
  uptime >> "$STEP_DIR/load.txt"
  for c in "${order[@]}"; do
    nc=$(ncfg "$c"); nopt=(); [[ -n $nc ]] && nopt=("$nc")
    record "e2e_${c}_r$r" env FFN_BUILD="$BUILD" "$PYTHON" scripts/e2e_gpt2.py --config="$c" "${COMMON[@]}" \
      ${nopt[@]+"${nopt[@]}"} --prompts="$PROMPTS" --gen="$GEN" --runs="$RUNS" --warmup="$WARMUP" --label="r$r" \
      --out="$STEP_DIR/e2e_${c}_r$r.json"
  done
done
if ((PPL_WINDOWS > 0)); then
  for c in "${configs[@]}"; do
    nc=$(ncfg "$c"); nopt=(); [[ -n $nc ]] && nopt=("$nc")
    record "ppl_${c}" env FFN_BUILD="$BUILD" "$PYTHON" scripts/e2e_gpt2.py --config="$c" "${COMMON[@]}" \
      ${nopt[@]+"${nopt[@]}"} --ppl-windows="$PPL_WINDOWS" --out="$STEP_DIR/ppl_${c}.json"
  done
fi
record table "$PYTHON" scripts/e2e_table.py "$STEP_DIR" ${LAYER_CSV:+--layer-csv="$LAYER_CSV"}
cp "$STEP_DIR/logs/table.stdout.log" "$STEP_DIR/summary.txt"
if [[ -f $STEP_DIR/logs/omp_binding.stdout.log ]]; then
  { echo; echo "OpenMP symbols of the library inside a PyTorch process, by the runtime they bind to (count, file):"
    cat "$STEP_DIR/logs/omp_binding.stdout.log"; } >> "$STEP_DIR/summary.txt"
fi
