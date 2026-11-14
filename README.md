# Parallel and Quantized Transformer FFN Inference on Multicore CPUs

CSC 548 final project. A controlled study of INT8 vs FP32 GPT-2 feed-forward
(FFN) inference on multicore CPUs, built on the midterm's FP32 GEMM work.
See `decisions.md` for every design choice and `flow.md` for the call flow.

## Build and test

```sh
make            # build/ffn_bench, build/ffn_test   (macOS: needs `brew install libomp openblas`)
make test       # run the tests
make OPENBLAS=0 # without the OpenBLAS reference
```

## ARC

```sh
scripts/arc/sync_to_arc.sh                       # on the Mac: copy source + data to ~/Parallel_Project on ARC
ssh arc.csc.ncsu.edu
cd ~/Parallel_Project
scripts/arc/submit.sh "rome turin" 00_build_and_tests 02_decomposition 03_midterm_fp32
squeue -u $USER                                  # job output: results/slurm/ffn-<partition>-<jobid>.out
scripts/arc/fetch_results.sh                     # on the Mac: copy results/*-<partition>/ back
```

Each job takes one exclusive node, loads GCC 12.4 + OpenBLAS 0.3.21, builds with
`-march=native` into `build-<partition>/`, runs the tests (also a no-VNNI build on VNNI
CPUs), then the listed steps, writing `results/<step>-<partition>/`.

## Data

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch transformers numpy matplotlib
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
loop on int8), `opt_int8` (packed weights + SDOT/SMMLA/AVX2/VNNI micro-kernels, fused
epilogue), `openblas`. The midterm source is kept verbatim in `midterm_ref/`.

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
| 04_model_size | GPT-2 small layer 6 vs medium layer 12: serial/midterm FP32, opt_int8, OpenBLAS |
