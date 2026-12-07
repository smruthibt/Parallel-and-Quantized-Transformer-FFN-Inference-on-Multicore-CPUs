# 7. Reproducibility

> Draft. The repository is private while the course runs (D-44); state the access arrangement the course
> requires. Replace `<commit>` with the hash of the submitted commit.

## 7.1 Repository layout

| Path | Content |
|---|---|
| `src/`, `include/` | the implementation (about 3,600 lines of C++17) |
| `midterm_ref/` | verbatim copy of the midterm GEMM project (only `tools/stream.c` is built) |
| `scripts/steps/` | one script per experiment; `scripts/arc/` submits them to the cluster |
| `scripts/*.py` | table, roofline, comparison and figure generators |
| `results/<step>[-<partition>]/` | everything one experiment produced |
| `figures/` | the figures of Section 4 (PNG and PDF) |
| `decisions.md`, `flow.md` | every design choice with its alternatives and source; the call flow |
| `report/` | this report's sections and the outline |

## 7.2 What every result folder contains

A copy of the step script; `commands.txt` with every command, shell-quoted, and its exit code; stdout and stderr
of every run (`logs/`); `env.txt` with the date, host, CPU, compiler and flags, the loaded modules, the OMP
and OpenBLAS environment, cache topology and a SHA-256 hash of every source file; the CSVs; the derived tables;
and `summary.txt` with the findings and caveats (D-30, D-36). Re-running a step moves the previous folder
aside rather than deleting it.

## 7.3 Build, test, run

```sh
make                  # build/ffn_bench, ffn_test, ffn_accuracy, ffn_peak, ffn_membw, ffn_coldread, stream
make test             # 4366 checks on the VNNI machine, 3022 on the AVX2 machine
python3 scripts/test_bench_cli.py build/ffn_bench   # eviction options, CSV schema protection
python3 scripts/test_followup_tables.py             # follow-up tables refuse missing/duplicate data
./build/ffn_bench --weights=data/gpt2-medium/layer12.ffnw --tokens=1,8,256 --threads=16 --stages
```

The model data (about 161 MB, not in git) is regenerated with `scripts/export_gpt2.py` in a Python 3.12
environment (`torch 2.15`, `transformers 5.23`); the SHA-256 of every exported file is recorded in
`results/data_export_gpt2/`, and the exported GPT-2 medium layer 12 matches it.

## 7.4 The experiments

| Step | What it measures | Section |
|---|---|---|
| 00 | clean build and the correctness tests | 3.8 |
| 01 | OpenBLAS timing stability on the laptop | 2 |
| 02 | rows, tiles and auto decomposition; naive INT8 vs FP32 | 3.6, 4.5 |
| 03 | midterm kernel tile sweep; best FP32 vs best INT8 | 3.7, 4.1 |
| 04 | model size (small vs medium), tuned FP32 | 4.1 |
| 05 | every INT8 kernel side by side | 4.2 |
| 06 | warm vs cold cache | 4.1, 4.3 |
| 07 | STREAM, bandwidth vs working set, compute peaks, OpenMP overhead, roofline | 2.2, 4.3 |
| 08 | variance between processes; NUMA placement | 2.5, 4.4 |
| 09 | fused vs separate epilogue; static vs dynamic schedule | 4.5 |
| 10 | INT8 error per layer and recipe; W/X/H attribution | 4.6 |
| 11 | WikiText-2 perplexity | 4.6 |
| 12 | cold cache x page placement x decomposition | 4.4 |
| 13 | fair FP32 baseline and the accurate recipe | 4.1, 4.6 |
| 14 | page-level NUMA placement of the packed weights (`--page-report`) | 4.4 |
| 15 | bare cold read of the weights' size against the kernel (`ffn_coldread`) | 4.3, 4.4 |
| 16 | paired re-check of SDOT against SMMLA on the M2 | 4.2 |
| 17 | write against read eviction, short against settled warm-up | 4.4 |
| 18 | eviction-buffer placement separated from weight placement | 4.3, 4.4, 6.3 |
| 19 | cold FP32 vs INT8 under four eviction protocols | 4.1, 6.2 |

On the cluster, one command submits a step to both machines and a table script regenerates its tables:

```sh
scripts/arc/submit.sh "rome turin" 00_build_and_tests 13_fair_baseline
scripts/make_tables.sh results/<step>-<partition>
python3 scripts/make_figures.py        # regenerates every figure from the recorded CSVs
```

All figures and tables are computed from the CSVs by scripts; no number in the figures is typed in.
Code and data at commit `<commit>`.
