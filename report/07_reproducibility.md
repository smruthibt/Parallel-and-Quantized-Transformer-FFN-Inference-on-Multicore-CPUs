# 7. Reproducibility

## 7.1 Repository layout

The code is submitted as a zip archive on Moodle. It comes from one Git repository, which also holds the
recorded results and this report. The repository stays private while the course runs (D-44).

| Path | Content |
|---|---|
| `src/`, `include/` | the implementation (about 3,750 lines of C++17, without blank and comment lines), including the C interface `ffn_capi.h` |
| `midterm_ref/` | an unchanged copy of the midterm GEMM project (only `tools/stream.c` is built) |
| `scripts/steps/` | one script per experiment, and `scripts/arc/` submits them to the cluster |
| `scripts/*.py` | table, roofline, comparison and figure generators, and the GPT-2 end-to-end driver (`e2e_gpt2.py`, `native_ffn.py`) |
| `requirements.txt` | the pinned Python packages (PyTorch, transformers, datasets) |
| `results/<step>[-<partition>]/` | everything one experiment produced |
| `figures/` | the figures of Section 4 (PNG and PDF) |
| `decisions.md`, `flow.md` | every design choice with its alternatives and source, and the call flow of the code |
| `report/` | this report's sections and the outline |

## 7.2 What every result folder contains

Each result folder holds a copy of the step script and `commands.txt`, which lists every command, shell-quoted,
with its exit code. The `logs/` folder has the stdout and stderr of every run. `env.txt` records the date, host,
CPU, compiler and flags, the loaded modules, the OpenMP and OpenBLAS environment, the cache topology and a
SHA-256 hash of every source file. The folder also holds the CSVs, the derived tables, and `summary.txt` with the
findings and caveats (D-30, D-36). Re-running a step moves the previous folder aside instead of deleting it.

## 7.3 Build, test, run

```sh
# build/: ffn_bench, ffn_test, ffn_accuracy, ffn_peak, ffn_membw, ffn_coldread, stream
make
# 4366 checks on the VNNI machine, 3022 on the AVX2 machine
make test
# eviction options and CSV schema protection
python3 scripts/test_bench_cli.py build/ffn_bench
# the follow-up tables refuse missing or duplicate data
python3 scripts/test_followup_tables.py
# one run: GPT-2 medium layer 12, three token counts, 16 threads, per-stage times
./build/ffn_bench --weights=data/gpt2-medium/layer12.ffnw --tokens=1,8,256 --threads=16 --stages
```

The model data (about 161 MB) is not in git. `scripts/export_gpt2.py` regenerates it in a Python 3.12
environment built from `requirements.txt` (`torch 2.15`, `transformers 5.23`). The SHA-256 of every exported
file is recorded in `results/data_export_gpt2/`, and the exported GPT-2 medium layer 12 matches it.

GPT-2 with the native FFN (Sections 3.8, 4.8):

```sh
# the FFN as a shared library for Python (links PyTorch's OpenMP runtime, D-73)
make lib
# takes seconds: native FP32 against PyTorch's MLP, native INT8 against the emulation. Prints PASS or exits 1
.venv/bin/python scripts/native_ffn.py --check
# layer cycling first, on the same machine, because step 21 takes its kernels from it (D-72)
bash scripts/steps/20_layer_cycle.sh
LAYER_CSV=results/20_layer_cycle/layer_cycle.csv bash scripts/steps/21_e2e_gpt2.sh
```

## 7.4 The experiments

| Step | What it measures | Section |
|---|---|---|
| 00 | clean build and the correctness tests | 3.9 |
| 01 | OpenBLAS timing stability on the laptop | 2 |
| 02 | rows, tiles and auto decomposition, and naive INT8 vs FP32 | 3.6, 4.5 |
| 03 | midterm kernel tile sweep, and best FP32 vs best INT8 | 3.7, 4.1 |
| 04 | model size (small vs medium), tuned FP32 | 4.1 |
| 05 | every INT8 kernel side by side | 4.2 |
| 06 | warm vs cold cache | 4.1, 4.3 |
| 07 | STREAM, bandwidth vs working set, compute peaks, OpenMP overhead, roofline | 2.2, 4.3 |
| 08 | variance between processes, and NUMA placement | 2.5, 4.4 |
| 09 | fused vs separate epilogue, and static vs dynamic schedule | 4.5 |
| 10 | INT8 error per layer and recipe, with W/X/H attribution | 4.6 |
| 11 | WikiText-2 perplexity | 4.6 |
| 12 | cold cache x page placement x decomposition | 4.4 |
| 13 | fair FP32 baseline and the accurate recipe | 4.1, 4.6 |
| 14 | page-level NUMA placement of the packed weights (`--page-report`) | 4.4 |
| 15 | bare cold read of the weights' size against the kernel (`ffn_coldread`) | 4.3, 4.4 |
| 16 | paired re-check of SDOT against SMMLA on the M2 | 4.2 |
| 17 | write against read eviction, short against settled warm-up | 4.4 |
| 18 | eviction-buffer placement separated from weight placement | 4.3, 4.4, 6.3 |
| 19 | cold FP32 vs INT8 under four eviction protocols | 4.1, 6.2 |
| 20 | layers run in turn, with and without an attention-sized read, against the eviction protocols | 4.7 |
| 21 | GPT-2 small end to end: stock vs native FP32 vs native INT8 FFN | 3.8, 4.8 |

On the cluster, one command submits a step to both machines, and a table script regenerates its tables:

```sh
scripts/arc/submit.sh "rome turin" 00_build_and_tests 13_fair_baseline
scripts/make_tables.sh results/<step>-<partition>
# GPT-2 end to end: set up the Python environment once on the login node (compute nodes never download),
# then run step 21 on the node where step 20 ran
scripts/arc/setup_python.sh
LAYER_CSV=results/20_layer_cycle-turin/layer_cycle.csv NODELIST=<step 20's node> \
  scripts/arc/submit.sh turin 00_build_and_tests 21_e2e_gpt2
python3 scripts/make_figures.py            # every figure, from the recorded CSVs
python3 scripts/build_report_acm.py        # this report in ACM format: report/report_acm.pdf
```

Scripts compute all figures and tables from the CSVs, and no number in the figures is typed in by hand. Each
result folder's `env.txt` records a SHA-256 hash of every source file it was produced with. A result can
therefore be matched to the code that measured it.
