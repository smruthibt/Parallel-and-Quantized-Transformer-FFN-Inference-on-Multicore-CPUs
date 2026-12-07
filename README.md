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
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch transformers numpy matplotlib pyarrow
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

Tables for every step folder: `scripts/make_tables.sh results/<step>[-<partition>] ...`; roofline:
`python3 scripts/roofline.py results/07_machine-<p> results/06_cold_cache-<p>/cold.csv`.

Follow-up commands (run timing experiments without simultaneous builds or benchmarks):

```sh
bash scripts/steps/16_arm_selection.sh       # Mac with both ARM kernels and exported weights
scripts/arc/submit.sh "rome turin" 00_build_and_tests 17_cold_followup
scripts/arc/submit.sh "rome turin" 00_build_and_tests 18_flush_placement
scripts/arc/submit.sh "rome turin" 00_build_and_tests 19_cold_protocol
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

`report/` holds the drafted sections of the final report, `figures/` the figures (regenerate with
`python3 scripts/make_figures.py`), and `report/outline.md` the cross-step conclusions with their evidence.
