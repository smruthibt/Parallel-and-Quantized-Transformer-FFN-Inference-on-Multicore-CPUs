# Program flow

Kept in sync with the code: any change that adds, removes or reorders function
calls, threads, entry/exit points or files updates this file in the same change.

## Entry points

| Entry | File | Purpose |
|---|---|---|
| `ffn_bench` `main` | `src/bench_main.cpp` | Time FFN variants over token counts × thread counts; print + CSV |
| `ffn_test` `main` | `src/test_main.cpp` | Unit + integration tests (exit 1 on any failure) |
| `ffn_accuracy` `main` | `src/accuracy_main.cpp` | INT8 error per layer × quantisation config: prefill, decode, W/X/H attribution; optional output dumps (D-50) |
| `ffn_peak` `main` | `src/peak_main.cpp` | Measured multiply-accumulate peaks per SIMD form, 1 and N threads (D-49) |
| `ffn_membw` `main` | `src/membw_main.cpp` | Read bandwidth vs working-set size, per thread count (D-49) |
| `ffn_coldread` `main` | `src/coldread_main.cpp` | Cold read of a working set after a flush: write vs read flush, empty region, warm control, fit t = a + S/B (D-63) |
| `stream` `main` | `midterm_ref/tools/stream.c` (course tool, unchanged) | STREAM copy/scale/add/triad (D-49) |
| `perplexity.py` `main` | `scripts/perplexity.py` | WikiText-2 perplexity with FP32 or emulated-INT8 FFNs; `--validate` vs C++ dumps (D-56) |
| `export_gpt2.py` `main` | `scripts/export_gpt2.py` | Download GPT-2, capture FFN inputs/outputs, write `data/<model>/layer<L>.ffnw/.ffna` |
| `scripts/steps/*.sh` | `scripts/steps/` | One experiment each (`NN_*.sh`, `data_export_gpt2.sh`); records into `results/<step>$STEP_SUFFIX/` via `scripts/lib_record.sh` |
| `sync_to_arc.sh`, `fetch_results.sh` | `scripts/arc/` | Run on the Mac: copy source + data to ARC; copy `results/*-<partition>/` and `results/slurm/` back |
| `submit.sh` → `job.sbatch` | `scripts/arc/` | Run on the ARC login node: one exclusive Slurm job per partition, running step scripts in order |
| `summarize.py` `main` | `scripts/summarize.py` | Tables from `ffn_bench` CSVs |
| `step_tables.py` `main` | `scripts/step_tables.py` | Tables for steps 05–09, 12 (kernels, cold, variance, numa, fusion, schedule, machine, coldnuma; D-55) |
| `roofline.py` `main` | `scripts/roofline.py` | Roofline per M from step 07 ceilings + step 06 CSV (D-58) |
| `best_table.py` `main` | `scripts/best_table.py` | Per shape and M: 1-thread and best-thread medians per variant, ratios |
| `best_vs_best.py` `main` | `scripts/best_vs_best.py` | Fastest FP32 vs fastest INT8 configuration per shape and M, pooled over CSVs |
| `fair_compare.py` `main` | `scripts/fair_compare.py` | Step 13: best FP32 (interleaved pages) vs best INT8 for the default and the accurate quantisation recipe, per shape / warm-cold / M |
| `make_figures.py` `main` | `scripts/make_figures.py` | Report figures fig1-fig6 from the recorded CSVs (`figures/`) |
| `numa_pages_table.py` `main` | `scripts/numa_pages_table.py` | Step 14: page-level placement table from the `--page-report` logs (D-62) |
| `arm_selection_table.py` `main` | `scripts/arm_selection_table.py` | Step 16: paired SDOT/SMMLA latency ratios per cell; fails on a missing or duplicate pair (D-64) |
| `cold_followup_table.py` `main` | `scripts/cold_followup_table.py` | Steps 17-18: medians per flush mode × eviction-buffer placement × warm-up × weight placement, never pooled across them; fails on missing or duplicate evidence (D-65, D-66) |
| `cold_protocol_compare.py` `main` | `scripts/cold_protocol_compare.py` | Step 19: best FP32 vs best INT8 (accurate recipe) per shape × eviction protocol × M, speedup with per-repeat range; never pools protocols; fails on missing/duplicate evidence, warm rows, another recipe (D-67) |
| `test_bench_cli.py` `main` | `scripts/test_bench_cli.py` | `ffn_bench` CLI checks: both flush modes, mapped/local eviction (Linux), unchanged numerical error, CSV append and schema protection, invalid mode rejected |
| `test_followup_tables.py` | `scripts/test_followup_tables.py` | unittest: the three follow-up table scripts reject missing/duplicate evidence and keep protocols separate |
| `make_tables.sh` | `scripts/make_tables.sh` | Regenerate a step folder's tables from its CSVs (summarize.py, best_table.py; numa_pages_table.py, arm_selection_table.py, cold_followup_table.py, cold_protocol_compare.py when their inputs exist), log commands; stops at the first failing command (`set -e`) |

## ARC runs (`scripts/arc/`)

```
Mac:  sync_to_arc.sh ── rsync source, scripts, midterm_ref/, data/ → arc:~/Parallel_Project/
ARC login node:  submit.sh "<partitions>" <step> ... ── per partition: sbatch --exclusive --mem=0 job.sbatch <steps>
                                                     └─ append command + job id to results/slurm/submissions.txt
compute node (job.sbatch):
  module load gnu12 openblas (set +u; no OPENBLAS_DIR → exit 1); CXX=g++ BUILD=build-<p> STEP_SUFFIX=-<p>
  as rejects `{vex} vpdpbusd` → ARCH="-march=native -mno-avxvnni" (D-41); OMP_PLACES=cores OMP_PROC_BIND=spread
  ├─ scripts/steps/00_build_and_tests.sh  → make (-march=native) + ffn_test [+ build-<p>-novnni on VNNI CPUs]
  │    └─ any failing command → exit 1 (later steps skipped)
  └─ scripts/steps/<next>.sh ...          → results/<step>-<p>/
       └─ step script exits non-zero → "step <s> failed; stopping", exit 1 (later steps skipped)
  job stdout → results/slurm/ffn-<p>-<jobid>.out
Mac:  fetch_results.sh ── rsync arc:results/ → results/  (no deletes; ARC folders carry the -<p> suffix)
```

## `ffn_bench`

```
main
├─ parse_args ──────────────── parse_variant / parse_ints / parse_wgran / parse_agran /
│                               parse_kernel / parse_decomp / physical_cores / kernel_available
│                               (--help → usage, exit 0; --list-kernels → available kernels, exit 0;
│                                bad option → return 2; --flush-mode=write|read;
│                                --flush-place=main | mapped|local (Linux with SYS_mbind only))
├─ normalize_omp_schedule      runtime schedule := static unless OMP_SCHEDULE is set
├─ print_system_info(stdout)   cpu_model, physical_cores, caches, compiler+flags (build_info.h),
│                               SIMD macros, resolve_kernel, OpenMP ICVs, OMP_* env, blas_info
├─ [--omp-overhead] omp_overhead_bench → return 0
├─ load_ffn_weights | synthetic_weights
├─ load_ffn_acts    | synthetic_acts      (errors → return 1)
├─ FFNRunner(serial_fp32).run(X, max_M) → Yref         FP32 reference for error columns
├─ open CSV (header if new; existing first line ≠ kCsvHeader → error, return 1)
├─ for variant:
│   ├─ FFNRunner ctor ── INT8: quantize_linear(W1), quantize_linear(W2)
│   │                         └─ basic: keep q[K,N]; opt: pack_b(kernel)   (timed → prep_ms)
│   │                       QAct::allocate(x), QAct::allocate(h)
│   └─ for M in tokens, for t in threads (serial variants: t = 1 only):
│       ├─ set_threads(t); openblas: set_blas_threads(t)
│       ├─ [--flush, --flush-mode=read] 3 × flush_caches   allocate + first-touch the buffer outside timing
│       ├─ warmup × runner.run
│       ├─ reps × { [--flush] flush_caches(MB, read?, flush_place); now_ms; runner.run(..., stage_ms); now_ms }
│       ├─ stats_of(total), stats_of(each stage) → medians
│       ├─ rel_l2 / max_abs_err vs Yref and vs PyTorch Y
│       ├─ runner.memory(M), peak_rss_bytes
│       └─ print row (+ stages), append CSV row (… tile, flush_mode, flush_place; "none" when warm)
├─ [--page-report, --flush] print_node_hist(eviction buffer), vma_huge_kb(eviction buffer)
└─ print peak RSS → return 0

flush_caches(bytes, read_only, place) → flush_buffer.prepare(bytes, place)   (D-65, D-66)
    main    Buffer<uint8_t>::resize: zeroed by the calling thread, inherits the numactl policy (historical default)
    mapped  mmap anonymous + MADV_NOHUGEPAGE, serial first touch, inherits the process policy
    local   mmap anonymous + mbind(MPOL_LOCAL) + MADV_NOHUGEPAGE, [omp] first touch, one slice per worker
            (mapped/local: mapped once and reused; mmap/mbind/madvise failure → exit 1, no fallback)
  → write: [omp] p[i] += 1 every 64 B (dirty lines)  |  read: [omp reduction(+)] sum of p[i] every 64 B → volatile sink
```

## `FFNRunner::run` (src/ffn.cpp) — per variant

Stage timers (`kQuantX … kBias2`) wrap each step.

```
bias_gelu_inplace = per (row, 256-column chunk): h += b1 loop, then gelu_inplace (vectorised gelu_tanh, D-45)

serial_fp32    gemm_f32_serial(X·W1→H) → bias_gelu_inplace(H, serial) → gemm_f32_serial(H·W2→Y) → bias_add_inplace(Y, serial)
parallel_fp32  gemm_f32_parallel(...)  → bias_gelu_inplace(par)        → gemm_f32_parallel(...)  → bias_add_inplace(par)
midterm_fp32   gemm_midterm(..., g_midterm_tile, zero_c) → bias_gelu_inplace(par) → gemm_midterm(...) → bias_add_inplace(par)
openblas       cblas_sgemm(...)        → bias_gelu_inplace(par)        → cblas_sgemm(...)        → bias_add_inplace(par)

quantize_act   = ranges (absmax_of / minmax_of: integer max/min on float bits, D-45) → scales → quantise loop
dequant_epilogue = per (row, 256-column chunk): Epilogue::apply_row (dequantise+bias loop, then gelu_inplace)

serial_int8 /  quantize_act(X→qx) → gemm_s8_{serial|parallel}(qx·W1q→acc1) → dequant_epilogue(acc1→H, +b1, GELU)
parallel_int8  → quantize_act(H→qh) → gemm_s8_{serial|parallel}(qh·W2q→acc2) → dequant_epilogue(acc2→Y, +b2)

opt_int8       quantize_act(X→qx) → gemm_s8_packed(qx, W1 packed, Epilogue{+b1, GELU} → H)
  (fused)      → quantize_act(H→qh) → gemm_s8_packed(qh, W2 packed, Epilogue{+b2} → Y)
opt_int8       as above but gemm_s8_packed writes int32 acc, then dequant_epilogue (same as basic INT8)
  (--no-fuse)
```

Inside the GEMMs:

```
resolve_kernel(auto) → [Apple, SDOT compiled in, cpu_model() == "Apple M2 Pro"] neon_dot (D-64)
                     → else first available of neon_i8mm, neon_dot, x86_vnni512, x86_vnni256, x86_avx2; else scalar
gemm_f32_parallel / gemm_s8_parallel → ikj_parallel → choose_tiling(g_decomp) → [omp tile loop] → ikj_block
gemm_f32_serial   / gemm_s8_serial   → ikj_block (whole matrix)
gemm_midterm → [omp tile×tile loop, collapse(2) schedule(static)] → zero own C tile (zero_c)
               → for k block: for 4-row group: kernel_4x16 (AVX2 original | NEON port) + edge; leftover rows: edge
pack_b (once, in the FFNRunner ctor) → [--place=block: omp parallel for, one column block per thread: memset + fill own block = first touch (D-60)] | [default: calling thread fills all]
gemm_s8_packed → info_of(kernel) (MR, NR, uk[R-1]) → choose_tiling(g_decomp, MR, NR) → [omp tile loop, if parallel]
                 → for column panel, for row group of R ≤ MR rows: uk[R-1](rows, panel, Kp, comp+j, acc)
                   → per row: Epilogue::apply_row (fused) | memcpy int32 (unfused)
  dot layout (rows < MR fed as zero rows): uk_neon_i8mm_4x8 | uk_neon_dot_4x4 | uk_x86_2x4 (dot_acc) | uk_scalar<4,4>
  broadcast layout (k-quad panels, one instance per R = 1..4, D-46):
      uk_avx2_bcast<R> (4x16, |a|·sign(b,a) + maddubs/madd) | uk_vnni256_bcast<R> (4x32) | uk_vnni512_bcast<R> (4x64)
      VNNI: A row quad ^ 0x80 broadcast → vpdpbusd with packed B → acc − comp (128·colsum, from pack_b)
```

## Threads and parallel regions

All threading is OpenMP (LLVM libomp on macOS, GCC libgomp on Linux) except OpenBLAS's own pool.

| Region | Function | Iteration space | Forks when |
|---|---|---|---|
| GEMM tiles | `ikj_parallel` (gemm_basic.cpp), `gemm_s8_packed` (gemm_int8_opt.cpp) | `collapse(2)` row-block × column-block tiles, `schedule(runtime)` | parallel variants (packed: `parallel == true`) |
| Midterm GEMM tiles | `gemm_midterm` (gemm_midterm.cpp) | `collapse(2)` tile×tile C blocks, `schedule(static)` (ignores `--decomp`, `OMP_SCHEDULE`) | `midterm_fp32` (always; 1 thread = serial) |
| Activation ranges | `quantize_act` (quant.cpp) | per-token: rows; per-tensor: rows with `reduction(min,max)` | M·K ≥ `g_par_threshold` |
| Quantise | `quantize_act` | `collapse(2)` rows × 256-column chunks | same |
| Bias+GELU / bias / dequantise | `bias_gelu_inplace`, `bias_add_inplace`, `dequant_epilogue` | `collapse(2)` rows × 256-column chunks | M·N ≥ `g_par_threshold` |
| Weight packing (first touch) | `pack_b` (gemm_int8_opt.cpp) | one column block per thread, `schedule(static)` (D-60) | `--place=block` |
| Cache flush | `flush_caches` (bench_main.cpp) | 64-byte strides, `num_threads(omp_get_num_procs())`; write: increment, read: `reduction(+)` | `--flush` (`--flush-mode`) |
| Eviction-buffer first touch | `FlushBuffer::prepare` (bench_main.cpp) | 64-byte strides, `schedule(static)`, `num_threads(omp_get_num_procs())`, same slices as the flush | `--flush-place=local` (once; `mapped` touches serially) |
| Overhead probe | `omp_overhead_bench` | empty regions, barriers | `--omp-overhead` |
| Peak probe | `ffn_peak` `main` | one register-only loop per thread | every form × thread count |
| Bandwidth probe | `ffn_membw` `main` | first touch, then timed passes per thread, barriers | every working set × thread count |
| OpenBLAS | inside `cblas_sgemm` | OpenBLAS internal (libgomp in the Homebrew build) | `openblas` variant; size via `openblas_set_num_threads` |

Per inference, a parallel INT8 pipeline forks up to 6 regions (opt_int8 fused: 4), an FP32 pipeline (parallel, midterm) up to 4;
each ends in an implicit barrier.

## `ffn_test`

```
main → normalize_omp_schedule; g_par_threshold = 1 (force parallel paths)
     → test_gelu        (gelu_inplace vs scalar gelu_tanh bitwise; vs FP64 x/(1+e^-2u), D-45)
     → test_fp32_gemm   (serial vs FP64; parallel bit-identical to serial; decomp auto/rows/tiles × threads;
                         gemm_midterm bit-identical to serial for tiles 16/48/64/256 × threads, accumulate mode = 2·A·B)
     → test_int8_gemm   (basic + every available packed kernel, incl. x86_avx2 / x86_vnni256 / x86_vnni512,
                         vs int64 reference, bit-exact)
     → test_pack_place  (pack_b --place=block bytes == default, every kernel × threads × shapes, D-60)
     → test_quant       (activation + weight round-trip, ranges, padding, column sums)
     → test_ffn         (all variants vs FP64 FFN; INT8 bit-identical across kernels/fusion/threads)
     → test_real_data   (data/gpt2/layer0.* vs PyTorch, skipped if absent)
     → exit 0 if all checks pass, else 1
```

## Other tools

```
ffn_accuracy main → per layer file: load .ffnw/.ffna → FFNRunner(serial_fp32) → Yfp; FP32 H for |H| stats
                  → per quant config (8): FFNRunner(opt_int8): run(M = n) [prefill, optional dump]; run(M = 1) × n [decode]
                    → fake_quant_weights(W1, W2) → ffn_fake(W | W+X | W+X+H) for prefill and per-token (decode)
                  → print + CSV row per (config, mode, quantised tensors)
ffn_peak main     → per SIMD form: [omp parallel] register-only loop, best of 3 → GMAC/s
ffn_membw main    → per thread count: [omp parallel] first-touch private buffers → per working set: calibrate,
                    3 × ([omp parallel] barrier, timed passes of sum_buf, barrier) → best → GB/s
perplexity.py     → --validate: read .ffnw/.ffna + C++ dumps → Int8MLP per config → relative differences
                  → else: tokenizer + WikiText-2 (hf_hub_download, parquet) → GPT2LMHeadModel → per config:
                    replace every block.mlp by Int8MLP (or keep FP32) → non-overlapping windows → exp(mean NLL) → CSV
```

## Exit points

| Program | Code | Meaning |
|---|---|---|
| `ffn_bench` | 0 | success (also after `--help`, `--omp-overhead`) |
| | 1 | cannot load data / open CSV / no usable token count / existing CSV has another schema / eviction mapping failed (mmap, mbind, madvise) |
| | 2 | bad command-line option (including `--flush-place=mapped|local` where unavailable) |
| | abort | `FFNRunner::run` called with M > max_tokens (programming error) |
| `ffn_test` | 0 / 1 | all checks passed / at least one failed |
| `ffn_accuracy`, `ffn_peak`, `ffn_membw` | 0 / 1 / 2 | success / cannot load or write data / bad command line |
| step scripts | — | each `record` notes its command's exit code in `commands.txt` and returns it; steps 00-15 continue on failure, steps 16-19 (`set -e`) stop at the first failing command |
| `job.sbatch` | 1 | a step script failed, or a step 00 command failed; later steps are skipped |

## Files

| Path | Role |
|---|---|
| `include/common.h` | `Buffer` (aligned), timers, thread helpers, `Rng`, `gelu_tanh`, `g_par_threshold` decl |
| `include/gemm.h`, `src/gemm_basic.cpp` | Tiling/decomposition, FP32 + basic INT8 i-k-j GEMMs |
| `src/gemm_midterm.cpp` | Midterm `gemm_simd.c` adapted to rectangular shapes (+ NEON port), `g_midterm_tile` |
| `src/gemm_int8_opt.cpp` | Packed INT8 kernels (scalar, NEON SDOT, NEON SMMLA, x86 AVX2/VNNI), `pack_b`, `gemm_s8_packed` |
| `include/quant.h`, `src/quant.cpp` | Weight/activation quantisation, element-wise passes |
| `include/ffn.h`, `src/ffn.cpp` | Variants, `FFNRunner`, memory accounting, error metrics |
| `src/io.cpp` | `.ffnw` / `.ffna` loaders, synthetic data |
| `include/sysinfo.h`, `src/sysinfo.cpp` | CPU/cache/compiler/OpenMP info, peak RSS, schedule normalisation |
| `include/numa_report.h`, `src/numa_report.cpp` | `move_pages` / sysfs / smaps helpers for `--page-report` (Linux; stubs elsewhere, D-62) |
| `src/bench_main.cpp` | `ffn_bench` |
| `src/test_main.cpp` | `ffn_test` |
| `src/accuracy_main.cpp`, `src/peak_main.cpp`, `src/membw_main.cpp` | `ffn_accuracy`, `ffn_peak`, `ffn_membw` |
| `scripts/perplexity.py` | WikiText-2 perplexity, INT8 FFN emulation (D-56) |
| `scripts/step_tables.py`, `scripts/roofline.py` | Tables for steps 05–09 and 12; roofline (D-58) |
| `build/build_info.h` | Generated by `make` (compiler + flags) |
| `scripts/export_gpt2.py` | GPT-2 weight/activation export |
| `scripts/lib_record.sh`, `scripts/steps/*.sh` | Experiment recording (`BUILD`, `STEP_SUFFIX` from the environment) |
| `scripts/arc/sync_to_arc.sh`, `fetch_results.sh`, `submit.sh`, `job.sbatch` | Running the steps on ARC (D-35–D-38) |
| `scripts/summarize.py`, `scripts/best_table.py`, `scripts/best_vs_best.py`, `scripts/make_tables.sh` | CSV → tables (full; best per thread count; best FP32 vs best INT8; per-folder driver) |
| `scripts/arm_selection_table.py`, `scripts/cold_followup_table.py`, `scripts/cold_protocol_compare.py` | Tables for steps 16, 17-18 and 19 (D-64-D-67) |
| `scripts/test_bench_cli.py`, `scripts/test_followup_tables.py` | Regression checks for the eviction options and the follow-up tables |
| `midterm_ref/` | Verbatim copy of the midterm GEMM project (reference only; only `tools/stream.c` is built, unchanged); `PROVENANCE.txt` |
| `data/` | Exported GPT-2 data (not source); `data/acc_dumps/` INT8 outputs from step 10 |
| `results/NN_*/` | One folder per experiment (Mac); `results/NN_*-<partition>/` on ARC; `results/slurm/` ARC job logs |
| `build/`, `build-x86/`, `build-<partition>[-novnni]/` | Build outputs (Mac native, Mac x86/Rosetta, ARC per partition) |
| `decisions.md`, `flow.md` | This documentation |
