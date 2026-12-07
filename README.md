# Parallel and Quantized Transformer FFN Inference on Multicore CPUs

CSC 548 final project. A controlled study of INT8 vs FP32 GPT-2 feed-forward
(FFN) inference on multicore CPUs, built on the midterm's FP32 GEMM work.
See `decisions.md` for every design choice and `flow.md` for the call flow.

## Build and test

```sh
make            # build/ffn_bench, ffn_test, ffn_accuracy, ffn_peak, ffn_membw, stream
                #   (macOS: needs `brew install libomp openblas`)
make test       # run the tests
make OPENBLAS=0 # without the OpenBLAS reference
make lib        # build/libffn.so (Linux): the FFN as a shared library for Python (D-69)
# macOS: link PyTorch's OpenMP runtime, so that one runtime serves both (step 21 does this itself)
TORCH_LIB=$(.venv/bin/python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
make lib LIB_OMP_LIBS="-L$TORCH_LIB -lomp -Wl,-rpath,$TORCH_LIB"
```

## ARC

```sh
scripts/arc/sync_to_arc.sh                       # on the Mac: copy source + data to ~/Parallel_Project on ARC
ssh arc.csc.ncsu.edu
cd ~/Parallel_Project
scripts/arc/submit.sh "rome turin" 00_build_and_tests 02_decomposition 03_midterm_fp32 04_model_size \
  05_int8_kernels 06_cold_cache 07_machine 08_variance_numa 09_fusion_schedule 12_cold_numa
squeue -u $USER                                  # job output: results/slurm/ffn-<partition>-<jobid>.out
scripts/arc/fetch_results.sh                     # on the Mac: copy results/*-<partition>/ back
```

Each job takes one exclusive node, loads GCC 12.4 + OpenBLAS 0.3.21, builds with
`-march=native` into `build-<partition>/`, runs the tests (also a no-VNNI build on VNNI
CPUs), then the listed steps, writing `results/<step>-<partition>/`.

## Data

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt   # pinned versions
.venv/bin/python scripts/export_gpt2.py --model gpt2          # layers 0, 6, 11 -> data/gpt2/
.venv/bin/python scripts/export_gpt2.py --model gpt2-medium   # layers 0, 12, 23 -> data/gpt2-medium/
```

## Run

```sh
./build/ffn_bench --weights=data/gpt2/layer6.ffnw --tokens=1,64,256 --threads=1,8 --stages
./build/ffn_bench --help      # all options (variants, quantisation, kernel, decomposition, flush, CSV)
```

Variants: `serial_fp32`, `parallel_fp32` (same i-k-j loop), `midterm_fp32` (the midterm's
`gemm_simd.c` adapted to FFN shapes, `--tile=T`), `serial_int8`, `parallel_int8` (same i-k-j
loop on int8), `opt_int8` (packed weights + SIMD micro-kernels, fused epilogue), `openblas`.
The midterm source is kept verbatim in `midterm_ref/`.

`opt_int8` kernels (`--kernel=`, `ffn_bench --list-kernels`): `neon_dot` (SDOT 4×4), `neon_i8mm`
(SMMLA 4×8), `x86` (first x86 kernel, 2×4 dot-product layout), `x86_avx2` (4×16 broadcast),
`x86_vnni256` (4×32, unsigned activations + compensation), `x86_vnni512` (4×64), `scalar`.
Auto uses the measured kernel preference: SDOT on Apple M2 Pro (step 16, D-64),
otherwise the ISA priority from D-46. Explicit `--kernel=` overrides it.

Other tools: `ffn_accuracy` (INT8 error per layer and quantisation config, prefill/decode, W/X/H
attribution), `ffn_peak` (measured compute peaks), `ffn_membw` (read bandwidth vs working set), `ffn_coldread` (cold read probe, step 15),
`stream` (the course STREAM), `scripts/perplexity.py` (WikiText-2 perplexity with emulated INT8 FFNs).

## GPT-2 with the native FFN

```sh
# Quick correctness check (seconds): native FP32 against PyTorch's MLP and native INT8 against the INT8
# emulation on recorded activations of GPT-2 small; prints PASS, or FAIL and exits 1 above tolerance.
.venv/bin/python scripts/native_ffn.py --check

# Main comparison: stock GPT-2 small vs native FP32 FFN vs native INT8 FFN (latency per prompt and per
# generated token, FFN share and Amdahl prediction, memory, WikiText-2 perplexity). Step 20 first, on the
# same machine: step 21 takes its kernels from it (D-72).
bash scripts/steps/20_layer_cycle.sh
LAYER_CSV=results/20_layer_cycle/layer_cycle.csv bash scripts/steps/21_e2e_gpt2.sh
cat results/21_e2e_gpt2/summary.txt
```

## Experiments

Each experiment is a script in `scripts/steps/` that records everything into
`results/<step>/`: the script, exact commands (`commands.txt`), stdout/stderr of
every run (`logs/`), a machine + source snapshot (`env.txt`), CSVs and `summary.txt`.
ARC runs write `results/<step>-<partition>/` (see ARC above).

| Step | What |
|---|---|
| data_export_gpt2 | GPT-2 small FFN weights + captured activations (`MODELS="gpt2 gpt2-medium"` for medium) |
| 00_build_and_tests | Clean build, tests (native + x86 AVX2 under Rosetta) |
| 01_openblas_interference | OpenBLAS timing stability on the Mac |
| 02_decomposition | rows vs tiles vs auto decomposition across M and threads |
| 03_midterm_fp32 | Midterm FP32 kernel: tile sweep on FFN shapes; vs serial FP32, opt_int8, OpenBLAS |
| 04_model_size | GPT-2 small layer 6 vs medium layer 12: tuned FP32 (parallel, midterm tiles, OpenBLAS) vs opt_int8 |
| 05_int8_kernels | Every opt_int8 kernel side by side (old vs redesigned x86 kernels; NEON on the Mac) |
| 06_cold_cache | Warm vs cold cache (256 MB flush before every repetition) |
| 07_machine | STREAM, read bandwidth vs working set, measured compute peaks, OpenMP overhead |
| 08_variance_numa | Spread across processes; NUMA placement (rome) |
| 09_fusion_schedule | Fused vs unfused epilogue; OMP_SCHEDULE static vs dynamic |
| 10_accuracy | INT8 error for 6 layers × 8 quantisation configs, prefill/decode, attribution (Mac) |
| 11_perplexity | WikiText-2 perplexity, GPT-2 small/medium, FP32 vs 8 INT8 configs (Mac) |
| 12_cold_numa | Cold cache × NUMA page placement (default, interleave, `--place=block`) × decomposition (rome; turin as control) |
| 13_fair_baseline | FP32 on interleaved pages (fair baseline) and opt_int8 with the default vs the accurate quantisation recipe (rome, turin; `scripts/fair_compare.py`, fig6) |
| 14_numa_pages | Page-level NUMA placement of the packed weights (`ffn_bench --page-report`): default, interleave, block, block_thp; short and long runs (rome, turin) |
| 15_cold_roof | Cold M = 1 vs the DRAM roof: `ffn_coldread` (write-flush vs read-flush, fork/join, size sweep fit, thread counts) next to the real kernel cold (rome, turin) |
| 16_arm_selection | Five paired processes per ARM kernel, alternating order, both model sizes and 1/8 threads; checks SDOT vs SMMLA before selecting the default |
| 17_cold_followup | Real FFN write/read eviction, short/settled warm-up, stage timings and page reports across main/block/block_thp/interleaved placement |
| 18_flush_placement | Isolate eviction-buffer placement from weight placement; original allocation, matching base-page mapping, and worker-local pages under both flush protocols |
| 19_cold_protocol | Step 13's cold FP32 vs INT8 (accurate recipe) comparison repeated under write/read eviction with the original and worker-local eviction buffers, 3 processes each (`scripts/cold_protocol_compare.py`) |
| 20_layer_cycle | Each model's FFN called layer after layer as in a decode step (`ffn_bench --cycle`: 12 weight copies for small, 24 for medium; with and without an attention-sized read between calls), next to warm and step 19's four eviction protocols (`scripts/cycle_compare.py`) |
| 21_e2e_gpt2 | GPT-2 small end to end: stock vs native FP32 vs native INT8 FFN; prefill and per-token decode latency, FFN share with an Amdahl prediction, memory, WikiText-2 perplexity, generated tokens (`scripts/e2e_gpt2.py`, `scripts/e2e_table.py`; kernels from step 20 via `scripts/pick_native_config.py`) |

Tables for every step folder: `scripts/make_tables.sh results/<step>[-<partition>] ...`; roofline:
`python3 scripts/roofline.py results/07_machine-<p> results/06_cold_cache-<p>/cold.csv`.

Follow-up commands (run timing experiments without simultaneous builds or benchmarks):

```sh
bash scripts/steps/16_arm_selection.sh       # Mac with both ARM kernels and exported weights
scripts/arc/submit.sh "rome turin" 00_build_and_tests 17_cold_followup
scripts/arc/submit.sh "rome turin" 00_build_and_tests 18_flush_placement
scripts/arc/submit.sh "rome turin" 00_build_and_tests 19_cold_protocol
scripts/arc/submit.sh "rome turin" 00_build_and_tests 20_layer_cycle
scripts/arc/setup_python.sh                  # once, on the ARC login node: .venv + GPT-2/WikiText-2 cache
LAYER_CSV=results/20_layer_cycle-turin/layer_cycle.csv NODELIST=<step 20's node> \
  scripts/arc/submit.sh turin 00_build_and_tests 21_e2e_gpt2   # same node as step 20 (results: 21_e2e_gpt2-turin)
python3 scripts/test_bench_cli.py build/ffn_bench
python3 scripts/test_followup_tables.py
```

Step 17 requires ARC measurements to address the multi-node placement questions; Mac runs only
validate the experiment plumbing. `--flush-mode=read` controls repeated dirty-line traffic in the
real FFN benchmark; the default remains `write`. On Linux, `--flush-place=local` uses a separate
anonymous mapping with local first touch by each eviction worker, overriding the process-wide policy
only for that buffer. `--flush-place=mapped` is the matching base-page allocation control, with serial
first touch and the inherited process policy. The original allocation remains the default (`main`).
New CSVs include `flush_mode` and `flush_place`; appending to an older schema is rejected to protect
the recorded data. Use `cold_followup_table.py` for mixed flush modes,
since older comparison scripts group cold runs without distinguishing the eviction protocol.

The November 30 follow-ups are in `results/16_arm_selection-m2-validated/`,
`results/17_cold_followup-{rome,turin}/` and `results/18_flush_placement-{rome,turin}/`.
Step 18 identifies eviction-buffer placement as a major confound in the earlier Rome cold-cache
comparison; see decisions D-65/D-66 before treating the historical cold times as an intrinsic kernel limit.

## Report

`report/` holds the sections of the final report, `figures/` the figures (regenerate with
`python3 scripts/make_figures.py`), and `report/outline.md` the cross-step conclusions with their evidence.
`.venv/bin/python scripts/build_report.py` assembles the sections into `report/report.md`, `report.html` and
`report.pdf` (title, numbered references; D-68).
`python3 scripts/build_report_acm.py` builds the submitted version in ACM two-column format (acmart `sigconf`):
the LaTeX folder `report/acm/` (also zipped as `report/acm.zip` for Overleaf's "Upload Project") and, with
[Tectonic](https://tectonic-typesetting.github.io) installed (`brew install tectonic`), `report/report_acm.pdf`
(D-74). Edit the Markdown sections, not the generated `main.tex`.
