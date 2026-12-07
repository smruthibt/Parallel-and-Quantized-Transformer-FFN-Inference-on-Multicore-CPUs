# Decisions log

Every meaningful choice made while writing or changing code is recorded here,
in the same change as the code. Superseded entries are kept and marked
"Replaced by D-NN".

## Template

```
### D-NN: <short title>
- **Date:** YYYY-MM-DD
- **Status:** Active | Replaced by D-NN | Pending (<what is missing>)
- **Area:** <files / component>
- **Decision:** <what was chosen>
- **Alternatives:** <what else was considered and why not>
- **Trade-off accepted:** <what we give up>
- **Source:** <user | teammate | professor | proposal | course handout | documentation (<which>) |
              measured (results/<step>) | inferred (my reasoning, not verified)>
```

---

### D-01: Project scope — INT8 FFN study built on the midterm's FP32 work
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** whole project
- **Decision:** Study INT8 vs FP32 GPT-2 FFN inference on multicore CPUs, explaining which hardware limit INT8 relieves at each token count, how kernel / data layout / parallel decomposition must change, and the accuracy cost (FFN error and GPT-2 perplexity). FP32 optimisation is not re-derived: the midterm's optimised kernel and OpenBLAS are the FP32 baselines. Attention is a stretch goal.
- **Alternatives:** Pivot to attention (more novel, more new code, leaves the professor's comment unanswered); keep the proposal unchanged (overlaps midterm problem 1).
- **Trade-off accepted:** FFN GEMMs still resemble the midterm; novelty rests on the INT8-specific analysis.
- **Source:** user + teammate (2026-11-13); professor's comment on the proposal (2026-09-29) about overlap with midterm problem 1.

### D-02: C++17 + OpenMP + plain Makefile
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `Makefile`, all sources
- **Decision:** C++17, OpenMP, one Makefile. macOS: Apple clang + Homebrew libomp (`-Xpreprocessor -fopenmp`). Linux/ARC: `-fopenmp` with the system/module compiler. `OPENMP=0` and `OPENBLAS=0` switches; `BUILD=` for side-by-side builds (e.g. x86 under Rosetta).
- **Alternatives:** CMake (heavier; OpenMP discovery on macOS needs hints anyway); C (the midterm language — templates make the shared FP32/INT8 loop of D-04 simpler in C++).
- **Trade-off accepted:** Midterm C code has to be adapted, not linked unchanged.
- **Source:** proposal (C++ + OpenMP); Makefile over CMake inferred (midterm also used Make).

### D-03: FP32 / basic-INT8 weights stored [K, N] row-major (GPT-2 Conv1D layout)
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/export_gpt2.py`, `src/gemm_basic.cpp`
- **Decision:** Keep HuggingFace Conv1D layout (`W1` = [d_model, d_ff], `W2` = [d_ff, d_model]); y = x·W + b.
- **Alternatives:** nn.Linear layout [out, in] (would need a transpose at export; makes the FP32 kernel a reduction, see D-05).
- **Trade-off accepted:** The optimised INT8 kernels need a one-time repack to [N, K] (D-11).
- **Source:** inferred.

### D-04: One i-k-j loop template for FP32 and basic INT8
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_basic.cpp` (`ikj_block`)
- **Decision:** `serial_fp32`/`parallel_fp32` and `serial_int8`/`parallel_int8` instantiate the same template; only element types differ (float/float/float vs int8/int8/int32).
- **Alternatives:** Separate hand-written loops.
- **Trade-off accepted:** Neither is a tuned kernel; tuned versions are separate variants (midterm FP32 kernel, OpenBLAS, `opt_int8`).
- **Source:** inferred (experimental control: isolates the data-type effect from the optimisation effect).

### D-05: `-ffp-contract=fast` explicitly, no `-ffast-math`
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `Makefile`
- **Decision:** Allow FMA contraction on every compiler; never enable `-ffast-math`. The i-k-j loop vectorises over j without reassociating any floating-point sum.
- **Alternatives:** Compiler default (GCC in ISO mode `-std=c++17` does not contract; clang does — FP32 kernels would differ between the Mac and ARC); `-ffast-math` (lets the compiler reorder FP sums, changes numerics).
- **Trade-off accepted:** FP32 results round once per multiply-add (≈1e-7 differences vs a non-FMA reference).
- **Source:** documentation (GCC manual, `-ffp-contract` defaults — from memory, not re-checked); not yet verified on ARC's GCC.

### D-06: OpenMP `schedule(runtime)`, normalised to static
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_basic.cpp`, `src/gemm_int8_opt.cpp`, `src/sysinfo.cpp` (`normalize_omp_schedule`)
- **Decision:** GEMM tile loops use `schedule(runtime)`; at start-up the program sets the runtime schedule to `static` unless `OMP_SCHEDULE` is set. The schedule in use is printed and stored in every CSV row.
- **Alternatives:** Hard-coded `schedule(static)` (no way to study dynamic/guided without recompiling).
- **Trade-off accepted:** Tiny dispatch overhead of runtime scheduling.
- **Source:** documentation (libgomp's default run-sched-var is `dynamic,1`, LLVM libomp's is `static` — from memory; the printed schedule confirms what each machine uses).

### D-07: Dynamic activation quantisation inside the timed path; weight quantisation timed separately
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/ffn.cpp`, `src/quant.cpp`
- **Decision:** Activation ranges are computed from each input at run time and their cost (quantise X, dequantise, requantise H) is in the timed inference. Weight quantisation + packing happens once in the `FFNRunner` constructor and is reported as `prep_ms`.
- **Alternatives:** Static (calibrated) activation scales — cheaper, but needs a calibration set.
- **Trade-off accepted:** Per-tensor dynamic scales need a reduction over the whole activation (a synchronisation point).
- **Source:** proposal §4.2 ("include activation quantization, requantization, and dequantization in timed inference; report one-time weight preparation separately").

### D-08: Symmetric INT8 weights restricted to [-127, 127]
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/quant.cpp`
- **Decision:** Weight q = clamp(round(w/s), -127, 127); symmetric activations also clamp to -127. Asymmetric activations use the full [-128, 127].
- **Alternatives:** Full [-128, 127] for weights.
- **Trade-off accepted:** One code (of 256) unused.
- **Source:** inferred — required by the x86 sign trick (D-13: negating -128 overflows) and keeps the range symmetric.

### D-09: Default quantisation = per-channel weights, symmetric per-tensor activations
- **Date:** 2026-11-13
- **Status:** Active (expected to be revisited by the accuracy experiment)
- **Area:** `include/quant.h` (`QuantConfig` defaults)
- **Decision:** Defaults as above; per-tensor weights, per-token activations and asymmetric activations are CLI options (`--wq`, `--agran`, `--aq`).
- **Alternatives:** Per-token activations as default.
- **Trade-off accepted:** On real GPT-2 data the default is lossy: layer 0 rel-L2 8.6e-2 vs PyTorch (results/00_build_and_tests, test log); layer 6 ≈0.2–0.27 in a first smoke run (not saved — to be re-measured in the accuracy step). Outlier activations dominate per-tensor scales.
- **Source:** inferred (simplest common baseline) + measured (results/00_build_and_tests).

### D-10: Asymmetric activations via zero point + weight column sums
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/quant.cpp`, `include/gemm.h` (`Epilogue`)
- **Decision:** x ≈ s(q - z); y = s_x·s_w·(Σ q_x q_w − z·Σ_k q_w) + b with Σ_k q_w precomputed per output column. The range always includes 0 so 0 is exact. Granularity per tensor or per token.
- **Alternatives:** uint8 activations (would need different kernels per ISA).
- **Trade-off accepted:** One extra int32 multiply-subtract per output in the epilogue; N int32 column sums stored.
- **Source:** inferred (standard zero-point formulation).

### D-11: Packed weight layouts for the optimised INT8 kernels
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_int8_opt.cpp` (`pack_b`)
- **Decision:** Scalar / NEON SDOT / x86 (first kernel): Bᵀ as [Np, Kp] (each output column's K values contiguous). (Broadcast x86 kernels: k-quad panels, D-46.) NEON SMMLA: pairs of Bᵀ rows interleaved in 8-byte chunks (the 2×8 operand layout SMMLA reads). Kp = K rounded up to 32, Np = N rounded up to the kernel's NR, zero padded. Activations are stored with the same padded K.
- **Alternatives:** Keep [K, N] (dot-product instructions reduce along K in groups of 4/8 bytes, so [K, N] would need gathers).
- **Trade-off accepted:** One-time repack (in `prep_ms`); activations padded to Kp (no padding for GPT-2 sizes, which are multiples of 32).
- **Source:** documentation (instruction semantics: ARM ACLE `vdotq_s32`, `vmmlaq_s32`; Intel intrinsics guide `vpmaddubsw`, `vpdpbusd`) — from memory; correctness verified by bit-exact tests (results/00_build_and_tests).

### D-12: Micro-kernel register blocking (MR × NR)
- **Date:** 2026-11-13
- **Status:** Active (not tuned) for scalar / NEON / the first x86 kernel; the x86 broadcast kernels use 4×16 / 4×32 / 4×64 with one instance per row count (D-46). Measured 2026-11-14 on the M2 Pro (results/05_int8_kernels): SDOT 4×4 is 1.2–1.3× faster than SMMLA 4×8 on one core (both instructions reach 216 GMAC/s, results/07_machine), within noise on 8 threads; auto still picks SMMLA — to re-check on a quiet machine. Re-checked 2026-11-30 with paired processes (results/16_arm_selection-m2-validated): SDOT wins 12/12 cells at 1 thread, 11/12 at 8; auto now picks SDOT on the M2 Pro (D-64)
- **Area:** `src/gemm_int8_opt.cpp`
- **Decision:** SDOT 4×4 (16 accumulators), SMMLA 4×8 (8 accumulators of 2×2), x86 2×4 (8 accumulators), scalar 4×4.
- **Alternatives:** Larger blocks (more reuse, register pressure), smaller (less reuse).
- **Trade-off accepted:** Sizes chosen from register counts (32 NEON / 16 AVX2 vector registers), not measured; rows beyond M are fed from a zero row (wasted work when M < MR, e.g. 3/4 of the SDOT work at M = 1).
- **Source:** inferred.

### D-13: x86 signed×signed INT8 via |a| · sign(b, a)
- **Date:** 2026-11-13
- **Status:** Active on AVX2 (`x86`, `x86_avx2`); the VNNI kernels use the +128 shift with compensation instead (D-46) — possible there because `vpdpbusd` accumulates in int32 and does not saturate
- **Area:** `src/gemm_int8_opt.cpp` (`uk_x86_2x4`)
- **Decision:** `vpmaddubsw`/`vpdpbusd` multiply unsigned×signed bytes, so use `abs(a)` and `sign(b, a)`. `vpmaddubsw` saturates its int16 pair sums, but |a| ≤ 128 and |b| ≤ 127 give ≤ 32512 < 32767.
- **Alternatives:** Shift activations by +128 and subtract 128·Σb (pair sums reach 2·255·127 = 64770 → saturates on AVX2).
- **Trade-off accepted:** Two extra instructions (abs once per row, sign per row×column pair) per 32 bytes.
- **Source:** inferred (saturation arithmetic); verified bit-exact under Rosetta 2 (results/00_build_and_tests).

### D-14: VNNI path = 256-bit `vpdpbusd` (AVX512-VNNI+VL or AVX-VNNI)
- **Date:** 2026-11-13
- **Status:** Replaced by D-46 as the default VNNI kernel (still selectable as `--kernel=x86`). Tested 2026-11-13 on ARC turin (results/00_build_and_tests-turin: bit-exact, 1923 checks). Measured to be slow: 85 GOP/s on one Zen 5 core for the whole FFN, only 1.1–1.8× faster than the best FP32 for M ≥ 8 (results/02_decomposition-turin, results/03_midterm_fp32-turin). **Correction (2026-11-14):** most of that gap was not this kernel: at M = 256 the fused scalar-`tanh` GELU took ~21 of the 29.9 ms of `gemm1` on one turin core (gemm2, same MACs without GELU: 8.4 ms, i.e. ~254 GOP/s for the GEMM itself; results/04_model_size-turin stages) — see D-45.
- **Area:** `src/gemm_int8_opt.cpp` (`dot_acc`)
- **Decision:** When compiled with VNNI, replace `vpmaddubsw + vpmaddwd + vpaddd` by one `vpdpbusd` on 256-bit registers; everything else identical to the tested AVX2 kernel.
- **Alternatives:** 512-bit AVX-512 kernel (needs a mask-based sign trick — AVX-512 has no `vpsignb` — and a separate untested code path).
- **Trade-off accepted:** Does not use 512-bit width on CPUs that have it. No local hardware runs this path (Rosetta 2 emulates AVX2 only); must be validated on an ARC VNNI node with `ffn_test`.
- **Source:** inferred.

### D-15: Fused dequantise + bias + GELU epilogue in `opt_int8`
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_int8_opt.cpp`, `src/ffn.cpp`
- **Decision:** `opt_int8` applies the epilogue while each micro-tile is in registers (no int32 M×N buffer). `--no-fuse` restores the separate pass for comparison.
- **Alternatives:** Separate pass only (basic INT8 does this).
- **Trade-off accepted:** GELU time is attributed to `gemm1` when fused.
- **Source:** inferred.

### D-16: GELU = tanh approximation (`gelu_new`)
- **Date:** 2026-11-13
- **Status:** Active as the function; its evaluation (scalar `std::tanh`) replaced by D-45
- **Area:** `include/common.h`
- **Decision:** 0.5·x·(1 + tanh(√(2/π)(x + 0.044715x³))), scalar `std::tanh`.
- **Alternatives:** erf-based GELU (not what GPT-2 uses); vectorised tanh approximation (faster, changes numerics).
- **Trade-off accepted:** `std::tanh` is not vectorised — bias+GELU is visible in stage timings at large M.
- **Source:** GPT-2 config `activation_function = "gelu_new"` (checked by `export_gpt2.py`); measured agreement with PyTorch 5.8e-7 rel-L2 (results/00_build_and_tests).

### D-17: Element-wise stages parallelised over (row, 256-column chunk) above 8192 elements
- **Date:** 2026-11-13
- **Status:** Active — threshold checked 2026-11-14: one fork/join costs 2.7 µs (turin) / 4.3 µs (rome) at 16 threads (results/07_machine-*), and 8192 elements of the vectorised GELU take ~2.2 µs on one turin core (0.21 ms for 786 K elements, results/02_decomposition-turin), so 8192 is about the break-even point
- **Area:** `src/quant.cpp` (`g_par_threshold`, `kColChunk`)
- **Decision:** Bias/GELU, quantise, dequantise use `collapse(2)` over rows × 256-column chunks so M = 1 still parallelises; they fork threads only when M·N ≥ 8192 (`--par-threshold`).
- **Alternatives:** Parallel over rows only (no parallelism at M = 1); always fork.
- **Trade-off accepted:** 8192 is a guess; to be checked against the measured fork/join cost (`ffn_bench --omp-overhead`).
- **Source:** inferred.

### D-18: Data — GPT-2 small layers 0/6/11, 256 captured tokens
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/export_gpt2.py`, `data/`
- **Decision:** Export FP32 FFN weights and the FFN input/output of a real forward pass over a fixed public-domain text (Dickens, Austen, Melville), 256 tokens, for the first, middle and last layer. GPT-2 medium uses the same script (`--model gpt2-medium`).
- **Alternatives:** Synthetic inputs only (kept for debugging via `--synthetic`).
- **Trade-off accepted:** One text; per-layer results may vary with input. Layer 6 has a 5.8× max/p99.9 activation outlier ratio (results/data_export_gpt2).
- **Source:** proposal §3 (GPT-2 small/medium, 1–256 tokens); layers and text inferred.

### D-19: Python environment — uv venv, Python 3.12
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `.venv/`
- **Decision:** `uv venv --python 3.12` with torch 2.15, transformers 5.23, numpy 2.5, matplotlib.
- **Alternatives:** System Python 3.14 (wheel availability risk).
- **Trade-off accepted:** ~1 GB local environment.
- **Source:** inferred.

### D-20: Own deterministic RNG for synthetic data
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `include/common.h` (`Rng`)
- **Decision:** splitmix64 + Box–Muller.
- **Alternatives:** `std::normal_distribution` (implementation-defined: libc++ on the Mac and libstdc++ on ARC would generate different "fixed" inputs).
- **Trade-off accepted:** None significant.
- **Source:** inferred.

### D-21: Timing methodology
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/bench_main.cpp`
- **Decision:** Per configuration: `--warmup` untimed runs, then `--reps` timed runs; report median, p10, p90, mean, std, min, CV. Warm caches by default; `--flush=MB` touches a large buffer on all cores before each timed run.
- **Alternatives:** Mean only (sensitive to outliers); always cold (unrealistic for repeated layers within one model? — both are reported).
- **Trade-off accepted:** Warm-cache single-layer numbers favour INT8 more than a full model would: one GPT-2 small FFN layer is 18.9 MB in FP32 but 4.7 MB in INT8, so INT8 weights can stay cache-resident between repetitions. Final runs should include `--flush`.
- **Source:** inferred.

### D-22: Error references — serial FP32 output and PyTorch output
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/bench_main.cpp`
- **Decision:** Every run reports rel-L2 and max-abs error vs the serial FP32 output (same inputs) and vs the PyTorch FFN output captured at export.
- **Alternatives:** FP64 reference only (used in unit tests).
- **Trade-off accepted:** FFN output error is not model quality — perplexity is a separate step (D-01).
- **Source:** proposal §4.4.

### D-23: FP32 optimised baseline = adapted midterm kernel + OpenBLAS
- **Date:** 2026-11-13
- **Status:** Active (implemented 2026-11-13 after the VPN was reconnected; earlier the same day the copy was blocked by `arc.csc.ncsu.edu` returning NXDOMAIN)
- **Area:** `src/gemm_midterm.cpp`, `midterm_ref/` (verbatim copy, see `midterm_ref/PROVENANCE.txt`), variant `midterm_fp32`
- **Decision:** Adapt the midterm `gemm_simd.c` (square, C += A·B, n a multiple of 32) to rectangular M×K×N with M down to 1. Kept unchanged: tile³ blocking, `collapse(2) schedule(static)` over 2-D C tiles, in-order k blocks, the 4×16 FMA micro-kernel, the edge code. Changes: separate leading dimensions; per-tile zeroing (D-32); NEON port (D-31).
- **Alternatives:** Use only OpenBLAS as optimised FP32 (loses the "built on the midterm" link); call the midterm `gemm()` unchanged on padded square matrices (pads M = 1 to 768+, absurd cost).
- **Trade-off accepted:** On the M2 the variant runs a port, not the code that was graded; on x86 it runs the midterm micro-kernel as written.
- **Source:** user + teammate; midterm code read from ARC `~/midterm/GEMM/src/gemm_simd.c`.

### D-24: Test invariants
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/test_main.cpp`
- **Decision:** (2026-11-14: + GELU vs FP64 and vectorised-vs-scalar bit identity, D-45; + the x86 broadcast kernels and shapes with several 64-column panels, D-46.) All INT8 GEMMs (basic, every packed kernel, all decompositions, thread counts 1/2/3/4/7/max) must equal an int64 reference bit for bit; the INT8 FFN output must be bit-identical across kernels, fusion and thread counts; parallel FP32 must be bit-identical to serial FP32; FP32 FFN within 1e-5 rel-L2 of FP64; INT8 FFN within 5e-2 (synthetic) / 0.25 (GPT-2 layer 0).
- **Alternatives:** Tolerance-only checks (would hide indexing bugs that happen to be small).
- **Trade-off accepted:** Bit-exact FP32 checks depend on D-05 (same contraction in serial and parallel code).
- **Source:** inferred (integer accumulation is exact and associative); verified results/00_build_and_tests (2403 checks native, 376 under Rosetta, including the midterm kernel: bit-identical to serial FP32 for tiles 16/48/64/256 at every thread count, AVX2 original and NEON port).

### D-25: OpenBLAS reference build on macOS
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `Makefile`, `src/ffn.cpp`
- **Decision:** Use Homebrew OpenBLAS 0.3.29 (DYNAMIC_ARCH, USE_OPENMP, selects `neoversen1` kernels on the M2). It links GCC's libgomp while our code uses LLVM libomp — two OpenMP runtimes in one process. Thread count set per configuration with `openblas_set_num_threads`.
- **Alternatives:** Apple Accelerate (not OpenBLAS, which the proposal names); building OpenBLAS against libomp.
- **Trade-off accepted:** OpenBLAS multi-threaded timings on the Mac are bimodal (M = 64, 8 threads, run alone: median 24.6 ms, p10 2.9 ms, p90 46 ms). The two-runtime interference hypothesis was not supported — the worst run had no libomp work before it. Mac OpenBLAS numbers are not reported; measure it on ARC (D-28).
- **Source:** measured (`otool -L`, `openblas_get_config()`; results/01_openblas_interference).

### D-26: One variant per process for final measurements
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/steps/*.sh`
- **Decision:** Experiment scripts run each variant in its own `ffn_bench` process (CSV rows appended to one file).
- **Alternatives:** All variants in one process (faster to run).
- **Trade-off accepted:** More process start-ups (negligible).
- **Source:** documentation (`getrusage` `ru_maxrss` is a process-lifetime maximum, so per-variant peak memory needs separate processes) + measured: the cross-variant interference that first motivated this was not confirmed (results/01_openblas_interference — OpenBLAS was as erratic alone), so isolation is a precaution, not a demonstrated fix.

### D-27: Default parallel decomposition = `auto`
- **Date:** 2026-11-13
- **Status:** Active (tuned for warm weights; cold on a multi-L3 machine, `tiles` is 2.2–2.5× faster for INT8 at M = 8–32 — results/12_cold_numa-rome, D-59)
- **Area:** `src/gemm_basic.cpp` (`choose_tiling`)
- **Decision:** Row blocks first (full-width rows, at most one per thread), then just enough column blocks that the tile count is a multiple of the thread count. `rows` (never split a row) and `tiles` (fine 2-D, ≥4 tiles/thread, ≤512 columns wide) remain selectable with `--decomp`.
- **Correction (2026-11-13):** This entry first called `rows` "midterm-style". That was wrong — after reading the midterm source, its kernel parallelises over 2-D tile×tile blocks of C (`collapse(2)` over row and column blocks), so at M = 1 it does split columns. `rows` is a generic row-only baseline. The same wording was corrected in `include/gemm.h` and `scripts/steps/02_decomposition.sh`; `results/02_decomposition/summary.txt` carries a correction note.
- **Alternatives:** `tiles` (first default): good at M = 1 but its narrow column tiles slow the i-k-j kernels (parallel_fp32, M = 256, 1 thread: 118.4 ms vs 93.4 ms auto); `rows`: no speedup at M = 1 (opt_int8 0.180 ms at 1 thread → 0.211 ms at 8).
- **Trade-off accepted:** One tile per thread → no slack for load imbalance (relevant on the M2's mixed P/E cores beyond 8 threads); `OMP_SCHEDULE=dynamic` with `tiles` is the alternative to measure.
- **Source:** measured (results/02_decomposition; an earlier ad-hoc run that prompted the change was not saved).

### D-28: Mac numbers are development data; final numbers come from ARC
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** experiment plan
- **Decision:** Use the M2 Pro for development, correctness and ARM-specific (SDOT/SMMLA) results; report scaling/latency conclusions from exclusive ARC nodes (Rome = AVX2 only; a VNNI partition).
- **Alternatives:** Mac only.
- **Trade-off accepted:** macOS has no thread pinning and the M2 Pro mixes 8 performance + 4 efficiency cores; other applications use ~1.3–1.9 cores even with no benchmark running (8-thread medians vary ±20% between equivalent configurations). The load averages in env.txt are not a clean measure of this — they include our own preceding runs.
- **Source:** measured (results/02_decomposition/background_load.txt, summary.txt caveats) + inferred.

### D-29: Default thread list = 1, 2, 4, …, physical cores
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/bench_main.cpp`, `src/sysinfo.cpp` (`physical_cores`)
- **Decision:** Powers of two up to the physical core count, plus the count itself (M2 Pro: 1,2,4,8,12; Linux counts unique physical/core ids in /proc/cpuinfo, so SMT siblings are excluded).
- **Alternatives:** Logical CPUs (would include SMT threads on ARC's x86 nodes).
- **Trade-off accepted:** On the M2 Pro, 12 threads includes the 4 efficiency cores.
- **Source:** proposal §4.1 ("1, 2, 4, and additional available physical-core counts").

### D-30: Experiment recording layout
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/lib_record.sh`, `scripts/steps/`, `results/`
- **Decision:** Each experiment is a script `scripts/steps/NN_name.sh` that writes `results/NN_name/` containing: a copy of the script, `commands.txt` (each exact command, shell-quoted, with exit code), `logs/<run>.stdout.log` and `logs/<run>.stderr.log` for every run, `env.txt` (date, host, load, CPU, compiler, sha256 of every source file), the CSVs, and `summary.txt`. Re-running a step moves the old folder aside (`.old-<timestamp>`) instead of deleting it.
- **Alternatives:** One combined log.
- **Trade-off accepted:** None significant.
- **Source:** user (rule 3).

### D-31: NEON port of the midterm 4×16 micro-kernel for Apple Silicon
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_midterm.cpp` (`MIDTERM_NEON` path)
- **Decision:** Same 4-row × 16-column shape with 128-bit NEON: 16 `float32x4_t` accumulators (4 per row), B loaded as four 4-wide vectors per k, A broadcast with `vdupq_n_f32`, fused `vfmaq_f32`. The edge loop uses 4-wide NEON vectors where the midterm used 8-wide AVX2. On x86 with AVX2+FMA the midterm intrinsics are used as written.
- **Alternatives:** Run the midterm code without SIMD on the M2 (scalar edge path only — not a fair "optimised FP32"); exclude midterm_fp32 on the Mac.
- **Trade-off accepted:** On the M2 the measured kernel is a port, not the graded code; the port keeps the register-blocking idea, not the instruction mix.
- **Source:** inferred; correctness verified (bit-identical to serial FP32, results/00_build_and_tests).

### D-32: midterm kernel zeroes its own C tiles (`zero_c`)
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_midterm.cpp`
- **Decision:** The FFN needs C = A·B, the midterm contract was C += A·B. With `zero_c`, the thread that owns a C tile zeroes it just before its k loop; the accumulate mode is kept (`zero_c = false`) and tested.
- **Alternatives:** `memset` the whole output before the call (an extra serial pass over M×N); initialise C with the bias (would fold the bias into the GEMM and make its stage times incomparable with the other FP32 variants).
- **Trade-off accepted:** Zeroing time is counted inside `gemm1`/`gemm2`.
- **Source:** inferred.

### D-33: midterm tile = `--tile`, default 64; per-machine values from the midterm runs
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_midterm.cpp` (`g_midterm_tile`), `src/bench_main.cpp` (`--tile`), CSV column `tile`
- **Decision:** Default 64 (the midterm harness default). The midterm's own tuning chose 256 on Rome and 48 on Turin (`~/gemm-runs/*/summary.csv`, stage simd, 16 threads). ARC runs pass the machine's midterm-tuned tile and also sweep, because the best tile for FFN shapes differs.
- **Alternatives:** Hard-code one tile.
- **Trade-off accepted:** One more parameter in every comparison.
- **Source:** measured (midterm summary.csv on ARC; results/03_midterm_fp32 tile sweep: best tile is 48 at M = 1, 256 at M = 256 on 1 thread, 96 at M = 256 on 8 threads — tile 256 leaves 12 tiles for 8 threads and is the slowest there). ARC (2026-11-13): on rome the Rome-tuned 256 is the slowest or nearly the slowest tile at every FFN shape. At M = 256 on 16 threads it takes 11.90 ms, against 4.28 ms for tile 64, and the best tiles there are 16–64 (results/03_midterm_fp32-rome). On turin, 48 is 3–18% slower than the best tile. Step 03 part B therefore understates the midterm kernel on rome; `scripts/best_vs_best.py` over the sweep is the fair comparison.

### D-34: midterm_fp32 keeps its own decomposition and `schedule(static)`
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `src/gemm_midterm.cpp`, `src/bench_main.cpp` (CSV `decomp` = `midterm`)
- **Decision:** `--decomp` and `OMP_SCHEDULE` do not apply to midterm_fp32: it parallelises over tile×tile C blocks with `collapse(2) schedule(static)`, as in the midterm. Its bias/GELU stages use the shared element-wise code (parallel).
- **Alternatives:** Re-tile the midterm kernel with `choose_tiling` (would no longer be the midterm's design).
- **Trade-off accepted:** Its parallel behaviour is controlled only by `--tile` and the thread count.
- **Source:** inferred (faithfulness to the midterm design is the point of this baseline, D-01).

### D-35: ARC runs = one exclusive node per partition, all steps in one job, midterm thread placement
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/arc/submit.sh`, `scripts/arc/job.sbatch`
- **Decision:** For each partition, one Slurm job with `--nodes=1 --ntasks=1 --exclusive --mem=0` builds natively and runs step 00, then the benchmark steps, in order on the same node; the benchmarks are skipped if any step 00 command failed. Environment: `OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=FALSE`, as in the midterm harness. On rome, node c33 is excluded, as the midterm harness did. First partitions: rome (AMD EPYC 7302P, AVX2, no VNNI; the midterm's main machine) and turin (AVX-512 VNNI; the midterm's second machine).
- **Alternatives:** One job per step (steps could land on different nodes, so the step 02 and 03 numbers would not be comparable); non-exclusive jobs (other users' jobs would share cores and memory bandwidth); no thread binding (threads migrate; the Mac runs are unbound because macOS has no binding).
- **Trade-off accepted:** Each job holds a whole node for up to 2 h. Only one node per partition is measured, so node-to-node variation is not. With `spread`, small thread counts are placed far apart (e.g. 2 threads on different CCDs), which gives each thread more L3 than packing them close would.
- **Source:** midterm harness (`~/midterm/automation/bench.py` on ARC: `--exclusive --mem=0`, the OMP_* settings, and `exclude = "c33"` for rome). Why the midterm excluded c33 is inferred: it is also the A100 GPU node (`a100` partition in `sinfo`).

### D-36: ARC results go to `results/<step>-<partition>/`, builds to `build-<partition>/`
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/lib_record.sh` (`STEP_SUFFIX`), `scripts/steps/*.sh` (`BUILD`), `scripts/arc/*`
- **Decision:** `step_init` appends `$STEP_SUFFIX` to the step folder, and the step scripts take the build folder from `$BUILD`. The ARC job sets `STEP_SUFFIX=-<partition>` and `BUILD=build-<partition>`, because the home directory is shared by all nodes and each partition needs its own `-march=native` build. Slurm job output goes to `results/slurm/ffn-<partition>-<jobid>.out`, and every `sbatch` command line with its job id goes to `results/slurm/submissions.txt`. The project is copied to ARC with `scripts/arc/sync_to_arc.sh` (source, scripts, data; never results or builds) and the results come back with `scripts/arc/fetch_results.sh`. Neither script deletes anything. `env.txt` now also records `$BUILD`, the OMP_*/OPENBLAS_* environment and the loaded modules, and hashes the step and ARC scripts.
- **Alternatives:** A results tree per machine (`results/rome/02_.../`), which would change the existing paths; running on ARC from a git checkout (the project is not a git repository).
- **Trade-off accepted:** Mac folders have no suffix, so "no suffix" means the M2 Pro.
- **Source:** inferred; user rule 3 (every experiment in its own `results/<step>/` folder).

### D-37: On VNNI nodes, also build and test with VNNI disabled
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/steps/00_build_and_tests.sh`
- **Decision:** When `/proc/cpuinfo` lists `avx512_vnni` or `avx_vnni`, step 00 also builds `$BUILD-novnni` with `-march=native -mno-avx512vnni -mno-avxvnni` and runs the tests there. Both x86 INT8 dot-product paths (vpdpbusd, D-14, and maddubs+madd, D-13) are then tested natively on the same machine, and later steps can time them against each other there.
- **Alternatives:** Runtime dispatch between the two paths (the x86 path is chosen at compile time, `x86_kernel_flavor`, and dispatch would add code); comparing VNNI on turin with AVX2 on rome (different machines confound the instruction with everything else).
- **Trade-off accepted:** A second build in step 00 (under a minute).
- **Source:** inferred. GCC 12 on ARC checked: `-march=znver4` defines `__AVX512VNNI__`, and adding `-mno-avx512vnni -mno-avxvnni` leaves no VNNI macro.

### D-38: ARC toolchain = GCC 12.4 + OpenBLAS 0.3.21 modules, built on the compute node
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/arc/job.sbatch`, `Makefile` (uses `OPENBLAS_DIR` from the module)
- **Decision:** `module load gnu12/12.4.0 openblas/0.3.21`, `CXX=g++`, default flags (`-O3 -march=native -ffp-contract=fast`, D-05), compiled inside the job so `-march=native` matches the node. The OpenHPC OpenBLAS links GCC's libgomp, the same OpenMP runtime as our code (on the Mac they differ, D-25). The midterm was built with `gcc -O3 -march=native -std=gnu99`, and GNU C mode contracts FMAs by default, so its FP32 code got FMA contraction too.
- **Alternatives:** The NVIDIA HPC compilers (`nvhpc` modules; not what the midterm used); a newer GCC (no module available).
- **Trade-off accepted:** GCC 12 predates Zen 5, so on turin `-march=native` enables the detected ISA features but no Zen 5 tuning (that `znver5` arrived in GCC 14 is from memory, not checked).
- **Source:** documentation (`module show openblas/0.3.21`; `ldd` of a GCC 12 build: libopenblas + libgomp only); measured (a compile-only check on the login node with `-march=znver4` had 0 warnings); midterm `Makefile` (`midterm_ref/Makefile`).

### D-39: Step 03 part B also times OpenBLAS; tile sweep threads configurable
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/steps/03_midterm_fp32.sh`
- **Decision:** Part B runs the `openblas` variant as a fourth process. The library is the strongest FP32 baseline, and on ARC it is not affected by the Mac's two-runtime setup (D-25, D-38). The sweep thread list comes from `SWEEP_THREADS`: the default `1,8` matches the Mac run, and the ARC job uses `1,8,16` (16 = full node).
- **Alternatives:** OpenBLAS only in a separate step.
- **Trade-off accepted:** The Mac run of step 03 (results/03_midterm_fp32) was made with the earlier script, which had no OpenBLAS; its folder keeps a copy of the script it actually ran.
- **Source:** inferred.

### D-40: Step 04 compares model sizes on the middle layer; summary tables show the FFN shape
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/steps/04_model_size.sh`, `scripts/summarize.py`
- **Decision:** Run the step 03 part B comparison (serial FP32, midterm FP32 with `TILE_B`, opt_int8, OpenBLAS; M = 1..256; default thread list) on GPT-2 small layer 6 and GPT-2 medium layer 12, the middle layer of each and the one with the strongest outliers (5.8× and 6.8×). Both models go into one CSV in one session. `summarize.py` prints a `shape` column (d_model×d_ff) so rows from different weights can be told apart. Its docstring no longer mentions a `--by` option, which was never implemented.
- **Alternatives:** All three layers of each model. Weight shape, not layer, is what changes performance; the other layers matter for accuracy, which is a separate step.
- **Trade-off accepted:** The small-model rows repeat step 03 part B, kept so the comparison is within one session.
- **Source:** inferred; GPT-2 Medium download approved by the user (2026-11-13).

### D-41: On ARC, build without AVX-VNNI when the assembler rejects it; load modules without `set -u`
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/arc/job.sbatch`
- **Decision:** (1) The job test-assembles `{vex} vpdpbusd`. If the assembler rejects it, the job exports `ARCH="-march=native -mno-avxvnni"`, which the Makefile picks up as it does any `ARCH`. AVX512-VNNI stays on, so the x86 kernel still uses `vpdpbusd` in its EVEX encoding, the same 256-bit instruction (D-14). (2) `module load` runs under `set +u`, and the job stops if `OPENBLAS_DIR` is still unset.
- **Alternatives:** Disable VNNI completely on turin (would lose the path D-37 is meant to test); a newer binutils (no module on ARC); inline assembly that forces the EVEX form (more code for the same result).
- **Trade-off accepted:** On such toolchains the AVX-VNNI encoding is never built. On a CPU with AVX-VNNI but no AVX512-VNNI, the kernel falls back to maddubs+madd.
- **Source:** measured (results/00_build_and_tests-turin.old-*: job 341130 on c59, a Zen 5 turin node, failed to build. GCC 12 emitted `{vex} vpdpbusd`, binutils 2.30-128.el8_10 reported "no such instruction". On the login node that assembler accepts `vpdpbusd` and `{evex} vpdpbusd` with ymm operands but rejects `{vex} vpdpbusd`. Separately, Lmod's init failed with "LD_PRELOAD: unbound variable" under `set -u`, so openblas/0.3.21 was not loaded and `cblas.h` was not found. On rome, job 341129 loaded the modules normally.) My login-node compile check (D-38) used `-march=znver4`, which has no AVX-VNNI, so it did not catch this.

### D-42: `scripts/best_table.py` for "1 thread | best thread count" summary tables
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/best_table.py`
- **Decision:** A stdlib script prints, for each FFN shape and M, each variant's 1-thread median and its best median with the thread count, plus requested ratios of the best medians (e.g. `midterm_fp32/opt_int8`). Summaries cite its output file, and the exact command is the file's first line. Rows of one variant with different kernel, decomposition, tile or quantisation are pooled, and `--where COL=VALUE` filters them.
- **Alternatives:** Ad-hoc inline Python per summary (not reproducible from the results folder).
- **Trade-off accepted:** "Best over thread counts" hides the thread count's variance; the full tables from `summarize.py` stay next to it.
- **Source:** inferred; user rule 3 (the commands that produced each result must be saved).

### D-43: Table scripts for every step folder; cache topology in `env.txt`
- **Date:** 2026-11-13
- **Status:** Active
- **Area:** `scripts/make_tables.sh`, `scripts/best_vs_best.py`, `scripts/lib_record.sh`
- **Decision:** `make_tables.sh <step folders>` regenerates each folder's standard tables from its CSVs: `summarize.py` full tables, and `best_table.py` per decomposition or variant set. It writes the exact commands to `tables_commands.txt` in that folder. `best_vs_best.py <CSVs>` pools CSVs from one machine and one job. For each variant it prints the fastest configuration (any threads, tile, decomposition) and the best-FP32 / best-INT8 ratio. This is the tuned comparison, because the midterm tile in step 03 part B is fixed per machine. On Linux, `env.txt` now also lists each cache level with the CPUs that share one instance (from `/sys/devices/system/cpu/cpu*/cache`), because lscpu on ARC reports only per-instance L3 sizes.
- **Alternatives:** Inline Python per summary (not reproducible).
- **Trade-off accepted:** "Fastest configuration" picks the minimum median over many configurations, which is biased slightly low when configurations are close.
- **Source:** inferred; user rule 3.

### D-44: Version control on GitHub, private while the course runs; what is not committed
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `.gitignore`, repository github.com/smruthibt/Parallel-and-Quantized-Transformer-FFN-Inference-on-Multicore-CPUs
- **Decision:** The project is a git repository pushed to that GitHub repo, which is kept private while the course runs because it contains the midterm solution (`midterm_ref/`, `src/gemm_midterm.cpp`) and logs with the ARC username and host names. Not committed: `data/` (161 MB of GPT-2 exports; regenerated with `scripts/steps/data_export_gpt2.sh`, and the sha256 hashes in `results/data_export_gpt2/` identify the exact files), build folders, `.venv/`, `__pycache__/`, `.DS_Store`, and superseded result folders (`results/*.old-*/`).
- **Alternatives:** A public repo without `midterm_ref/` (the adapted kernel would still be public); committing the old result folders, some of which summaries cite (e.g. the failed turin run in D-41).
- **Trade-off accepted:** Folders such as `results/00_build_and_tests-turin.old-20261113-232110/` that summaries and D-41 refer to exist only locally (and on ARC), not in the repository.
- **Source:** user (2026-11-14: make the repo private before pushing; leave out the old result folders).

### D-45: Vectorised GELU, epilogue and range scans, shared by all variants
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `include/common.h` (`gelu_tanh`, `gelu_inplace`), `include/gemm.h` (`Epilogue::apply_row`), `src/quant.cpp` (`absmax_of`, `minmax_of`, `bias_gelu_inplace`, `dequant_epilogue`)
- **Decision:** GELU keeps the GPT-2 tanh form but is evaluated through the exact identity 0.5·(1 + tanh u) = 1 / (1 + e^(−2u)), with a Cephes-style `expf` (y = n·ln2 + r, degree-6 polynomial, 2^n built in the exponent bits, y clamped to [−87, 88]) and one division — no libm call, so the loop vectorises. Every multiply-add is an explicit `std::fma` and no other multiply feeds an add, so `-ffp-contract=fast` cannot fuse differently in the vector body and the scalar remainder: results are bit-identical (tested). The INT8 epilogue is applied per row segment (`apply_row`: dequantise + bias loop, then the GELU loop) by both the fused micro-tile path and the unfused pass, so the two stay bit-identical. Activation range scans use integer max/min on the float bit patterns (|x|: bits without the sign; signed: low 31 bits flipped for negatives), which is exact and vectorises without `-ffast-math`.
- **Alternatives:** Keep `std::tanh` (scalar; at M = 256 GELU was 17.3 of 37.3 ms of OpenBLAS on one turin core and 27.4 of 73.5 ms on rome — results/04_model_size-*, stage `bias_gelu` — and ~21 of 29.9 ms inside `opt_int8`'s fused `gemm1`); `-ffast-math` (changes numerics everywhere, breaks the bit-identity tests); `#pragma omp simd reduction(max)` for the scans (clang still refused to vectorise the float select).
- **Trade-off accepted:** Different rounding from PyTorch's `tanh` in the last bits (FP32 FFN vs PyTorch rel-L2 on GPT-2 layer 0: 5.85e-7, was 5.8e-7). Relative error vs FP64 ≤ 1e-6 for x ≥ −3 and ≤ 5e-6 where |gelu| ≥ 1e-6; for x ≪ 0 a 1-ulp error of the float argument u becomes a relative error of the tiny result — inherent to evaluating u in float, as PyTorch does. All variants' timings change, so every ARC step was re-run (2026-11-14).
- **Source:** measured (stage times above; Mac M = 256 bias_gelu after the change: 0.71 ms on one core, results/00_build_and_tests + ad-hoc run); Cephes `expf` coefficients from memory (S. Moshier's Cephes library), accuracy verified by `test_gelu`.

### D-46: x86 INT8 kernel redesign: broadcast layout, unsigned activations for VNNI, 512-bit, 4-row tiles
- **Date:** 2026-11-14
- **Status:** Active — `x86_avx2` verified bit-exact under Rosetta 2 (results/00_build_and_tests); the VNNI kernels were compiled but not run locally (no AVX-512 on the Mac) and are tested on ARC turin (results/00_build_and_tests-turin)
- **Area:** `src/gemm_int8_opt.cpp`, `include/gemm.h` (`Int8Kernel`, `PackedB::comp`)
- **Decision:** Three new kernels in a "broadcast" formulation: weights packed in panels of NR columns, inside a panel [k/4][column][k%4] (k-quads), so one vector load holds (vector bytes / 4) columns × 4 k and is multiplied by 4 bytes of one A row broadcast to every lane; each accumulator lane is one output element (no horizontal sums).
  `x86_avx2` 4×16 (2 ymm): keeps |a|·sign(b, a) + `vpmaddubsw`/`vpmaddwd`, because the +128 shift saturates `vpmaddubsw` (D-13).
  `x86_vnni256` 4×32 (4 ymm, EVEX, 32 registers) and `x86_vnni512` 4×64 (4 zmm): A is made unsigned on the fly (a ^ 0x80 = a + 128, on the broadcast int32), multiplied with signed weights by `vpdpbusd`, and pack_b stores comp[j] = 128·Σ_k b[k, j], subtracted once per tile — exact in int32 for Kp < 66 000.
  One template instance per row count R = 1..4 (no work on padding rows at M = 1, unlike D-12's zero rows), and R = 1 / 2 use 4 / 2 interleaved accumulator sets so ≥ 16 / 8 dependency chains are in flight. Auto picks vnni512 > vnni256 > avx2; the first kernel (D-12–D-14) stays as `--kernel=x86` for the comparison (step 05). The `avx2`/`vnni` aliases of `--kernel` were removed (they now name distinct kernels).
- **Alternatives:** Unsigned weights (b + 128) with A as the embedded-broadcast memory operand of `vpdpbusd` (saves the broadcast and the xor, but needs per-row activation sums per call); K-blocking of the B panel for L1 (not needed for these sizes: a 64×3072 int8 panel is 192 KB, L2-resident); int16 widening (`vpmaddwd` only, 2 bytes per weight).
- **Trade-off accepted:** On Zen 2 (AVX2) the new kernel issues the same number of multiply instructions per MAC as the first one (2 per 32 MACs), so the gain there is only at small M (no padding rows); a larger gain needs VNNI. Not tuned (MR, NR, KU from register counts).
- **Source:** inferred (instruction semantics: Intel intrinsics guide for `vpdpbusd`/`vpmaddubsw`, from memory); disassembly of the AVX-512 build checked (4 loads, 4 broadcasts, 16 `vpdpbusd` per k-quad, no spills in the micro-kernels).

### D-47: Bug fix — OMP_SCHEDULE chunk written with ':' in the CSV
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `src/sysinfo.cpp` (`omp_schedule_string`)
- **Decision:** `dynamic:1` instead of `dynamic,1`: the comma split the CSV field and shifted every later column (the median became 0). No earlier run set `OMP_SCHEDULE`, so no recorded CSV was affected.
- **Alternatives:** CSV quoting (the table scripts use Python's csv module, but other readers may not).
- **Trade-off accepted:** None.
- **Source:** measured (smoke run of step 09, 2026-11-14).

### D-48: Step scripts get the core count from ffn_bench
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `scripts/lib_record.sh` (`pcores`, `thread_list`), `scripts/arc/job.sbatch` (`CC=gcc`)
- **Decision:** `pcores BUILD` parses the "# cores : N physical" line ffn_bench prints (SMT siblings excluded, D-29); `thread_list N` gives 1,2,4,…,N. The ARC job exports `CC=gcc` (module GCC) for the C STREAM build.
- **Alternatives:** `nproc` (counts SMT threads on rome).
- **Trade-off accepted:** None.
- **Source:** inferred.

### D-49: Machine ceilings: measured compute peaks, read bandwidth vs working set, course STREAM
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `src/peak_main.cpp` (`ffn_peak`), `src/membw_main.cpp` (`ffn_membw`), `Makefile` (`$(BUILD)/stream` from `midterm_ref/tools/stream.c`, unchanged), `scripts/steps/07_machine.sh`
- **Decision:** `ffn_peak` times register-only loops of every multiply-accumulate form the kernels use (FP32 FMA ymm/zmm/NEON; AVX2 maddubs+madd with and without the sign trick; `vpdpbusd` ymm/zmm; SDOT; SMMLA) on 1 thread and all cores, best of 3; accumulators carried across iterations (12–16 chains), and for the maddubs forms an opaque `a` per iteration and one `b` per chain so the multiplies cannot be hoisted or shared. `ffn_membw` measures read-only bandwidth (the FFN streams weights) for aggregate working sets of 16 KB–1 GB on 1, half and all cores, each thread summing its own first-touched buffer. STREAM (copy/scale/add/triad) is the course tool, built as-is. Plus `ffn_bench --omp-overhead`.
- **Alternatives:** Vendor peak numbers (do not show e.g. that maddubs and madd share one pipe, or that SMMLA has SDOT's MAC rate on the M2); STREAM only (no cache levels, includes writes).
- **Trade-off accepted:** Microbenchmark peaks are upper bounds the kernels cannot reach (loads, broadcasts, epilogue). On macOS threads cannot be pinned, so single-thread numbers can land on an efficiency core (hence best of 3).
- **Source:** inferred; Mac sample (2026-11-14): FP32 FMLA 55 GMAC/s, SDOT 223, SMMLA 222 per P-core.

### D-50: Accuracy tool: prefill vs decode, and attribution to W / X / H
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `src/accuracy_main.cpp` (`ffn_accuracy`), `scripts/steps/10_accuracy.sh`
- **Decision:** For every exported layer and all 8 configurations: opt_int8 on all 256 tokens in one call (prefill: per-tensor scales span the batch) and on each token alone (decode), relative L2 vs FP32 and vs PyTorch over all tokens plus the per-token distribution; then fake quantisation in FP32 of W only, W+X, W+X+H to attribute the error. Decode attribution = prefill with per-token scales (row independence). The int8/prefill outputs are dumped for checking the Python emulation (D-56). Runs on the Mac only (machine-independent, D-24).
- **Alternatives:** Use ffn_bench's error columns (only the first M tokens, so "M = 1" was token 0 alone — GPT-2's first token is an outlier; that is why the earlier M = 1 errors, e.g. 0.27 for small layer 6, were much larger than the per-token decode error over all tokens).
- **Trade-off accepted:** 256 captured tokens from one text per layer.
- **Source:** inferred; consistency checks in results/10_accuracy (decode with per-tensor scales == prefill with per-token scales to all printed digits; fake W+X+H == INT8 to 4 digits).

### D-51: Step 04 tunes FP32 so that "best FP32" is fair
- **Date:** 2026-11-14
- **Status:** Active (replaces the step-04 variant set of D-40)
- **Area:** `scripts/steps/04_model_size.sh`, `scripts/make_tables.sh`
- **Decision:** Step 04 now also runs parallel_fp32 (auto and tiles), midterm_fp32 at tiles 32/64/128 plus the partition's midterm tile TILE_B, and opt_int8 with auto and tiles; `best_vs_best.txt` is generated by make_tables.sh.
- **Alternatives:** Pool step 04 with step 03's tile sweep (different shapes: step 03 is small only).
- **Trade-off accepted:** Longer step (≈ 2× the runs).
- **Source:** previous summary caveat (results/04_model_size-rome: "best FP32 is weaker than in step 03").

### D-52: Cold-cache method
- **Date:** 2026-11-14
- **Status:** Active (still the default); qualified by D-65/D-66: the flush mode and the eviction buffer's allocation change cold times by up to 2.7x (rome) and 1.75x (turin), so cold results must name the protocol
- **Area:** `scripts/steps/06_cold_cache.sh` (uses `ffn_bench --flush`)
- **Decision:** Touch 256 MB on all CPUs before every timed repetition (larger than every LLC: rome 8 × 16 MB, turin 2 × 32 MB); warm (no flush) and cold runs of the same configurations in the same step; variants serial/parallel/midterm (tile 64)/OpenBLAS FP32 and opt_int8; small layer 6 and medium layer 12; table with cold/warm ratio and weight bandwidth (weight bytes / cold median).
- **Alternatives:** Cycle through many layers' weights (closer to a real model, needs more exported data); `clflush` of the weights only (keeps activations warm, x86-only).
- **Trade-off accepted:** The flush also evicts X and H (in a real model X comes from the previous layer, in cache), and leaves dirty lines whose write-back overlaps the timed run.
- **Source:** inferred; LLC sizes from env.txt (lscpu, /sys cache topology).

### D-53: Variance across processes; NUMA placement test
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `scripts/steps/08_variance_numa.sh`
- **Decision:** Six decode/prefill configurations, each in 5 separate processes (spread of per-process medians). On machines with >1 NUMA node: 1 thread pinned to node 0 with memory on node 0 vs the last node (3 processes each), and all cores with first-touch vs `numactl --interleave=all`.
- **Alternatives:** More repetitions within one process (does not capture page placement, which is fixed per process).
- **Trade-off accepted:** 5 processes give a rough spread only.
- **Source:** previous summary caveat (serial_fp32 M = 1 0.862 vs 1.098 ms in two processes on rome).

### D-54: Ablations: fused epilogue, OpenMP schedule
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `scripts/steps/09_fusion_schedule.sh`
- **Decision:** opt_int8 fused vs `--no-fuse` (small and medium, M = 1/8/64/256, 1 thread and all); `OMP_SCHEDULE` static vs dynamic (chunk 1) with the tiles decomposition for parallel_fp32 and opt_int8 (half and all cores).
- **Alternatives:** guided schedule (not run).
- **Trade-off accepted:** Single process per configuration.
- **Source:** D-15, D-27 trade-offs.

### D-55: Table script for steps 05–09
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `scripts/step_tables.py`, `scripts/make_tables.sh`
- **Decision:** One stdlib-only script with sub-commands (kernels, cold, variance, numa, fusion, schedule, machine) called by make_tables.sh per folder, commands logged in tables_commands.txt (as D-43).
- **Alternatives:** One script per table.
- **Trade-off accepted:** None.
- **Source:** inferred; user rule 3.

### D-56: Perplexity protocol and INT8 emulation in PyTorch
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `scripts/perplexity.py`, `scripts/steps/11_perplexity.sh`, `.venv` (+ pyarrow 26.0.1 to read the dataset)
- **Decision:** WikiText-2 raw test split (Hugging Face `Salesforce/wikitext`, parquet; sha256 recorded), joined with "\n\n", GPT-2 tokenizer, non-overlapping 1024-token windows, remainder dropped, perplexity = exp(mean NLL). Every block's MLP is replaced by an emulation of the C++ pipeline (same scale/zero-point/rounding rules, integer GEMM on integer-valued float32, same GELU rewrite); attention, layer norms and LM head stay FP32. Per-tensor activation scales span the whole window (prefill semantics); per-token configurations are also what decode does. Checked against the C++ opt_int8 dumps of step 10 before use.
- **Alternatives:** Strided windows (stride 512, ≈ 2× the compute; lower absolute perplexity, same comparison); calling the C++ library from Python (ctypes; more code, same numbers); float64 GEMM (exact, ~2× slower; float32 is exact below 2^24 and within 6e-8 above).
- **Trade-off accepted:** Perplexity of the FFN-only INT8 model, not of a fully quantised one. Emulation differs from C++ by ≤ 1e-7 relative in 42 of 48 layer×config cases and ≤ 2.4e-4 in the rest (one hidden activation rounded to the neighbouring step after a 1-ulp FP difference).
- **Source:** protocol: GPTQ / SmoothQuant papers' WikiText-2 evaluation (from memory) and the Hugging Face perplexity guide (joining with "\n\n"); emulation agreement measured (results/11_perplexity/logs/validate.stdout.log).

### D-57: Mac re-runs after the 2026-11-14 changes
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `results/00_build_and_tests`, `results/05_int8_kernels`, `results/07_machine`, `results/10_accuracy`, `results/11_perplexity`
- **Decision:** On the Mac, re-run step 00 (tests with the new code) and run steps 05, 07 (ARM kernels and ceilings, cross-ISA), 10 and 11; the older Mac steps 01–04 are not re-run (development data, D-28) and their numbers predate D-45.
- **Alternatives:** Re-run every Mac step (noisy machine; ARC is the reference).
- **Trade-off accepted:** Mac steps 02–04 are not comparable with the new code's timings.
- **Source:** user (2026-11-14: do items 1–6) + D-28.

### D-58: Roofline from measured ceilings
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `scripts/roofline.py`, `results/07_machine-*/roofline.txt`
- **Decision:** For each FFN shape and M: arithmetic intensity on weight bytes only (FP32 M/2, INT8 2M ops/byte), roofs = min(measured peak, AI × measured read bandwidth) for DRAM (1-GB working set) and for the cache level holding the layer (working set ≥ weight bytes), compared with the fastest FP32 and INT8 configurations of step 06, warm and cold. Peaks: widest FP32 FMA form; for INT8 the form the auto kernel uses (VNNI zmm on turin, the sign-trick maddubs sequence on rome).
- **Alternatives:** Vendor peaks / theoretical DRAM bandwidth (would hide that rome's AVX2 INT8 has the FP32 rate, and overstate DRAM by 1.5–2.5×); counting activation bytes (≤ 3% of the bytes for M ≤ 256).
- **Trade-off accepted:** "Measured" FFN throughput includes GELU, quantisation and fork/join, so it understates the GEMMs' fraction of the roof.
- **Source:** inferred (standard roofline, as in the midterm); data from steps 06 and 07.

### D-59: Cold cache × page placement × decomposition (step 12)
- **Date:** 2026-11-14
- **Status:** Active
- **Area:** `scripts/steps/12_cold_numa.sh`, `scripts/step_tables.py coldnuma`
- **Decision:** Medium layer 12, all cores, M = 1/8/32/256, warm and cold: default placement vs `numactl --interleave=all`, and (parallel_fp32, opt_int8) interleave + `--decomp=tiles`. Run on rome (4 NUMA nodes) and turin (1 node, control).
- **Alternatives:** A NUMA-aware weight loader (first touch of each column block by the thread that will read it): the "right" fix for a real system, but it needs the decomposition at load time; not implemented.
- **Trade-off accepted:** Interleaving is a blunt instrument (spreads every page, including activations).
- **Source:** measured (results/06_cold_cache-rome: INT8 cold/warm 3–4× at M ≥ 32 while turin showed ~1×; results/08_variance_numa-rome: interleave 2× faster for 16-thread FP32).

### D-60: NUMA-aware placement of the packed INT8 weights (`--place=block`)
- **Date:** 2026-11-14
- **Status:** Active as an option, measured twice (results/12_cold_numa-rome, -turin); modest benefit, not the best placement, see Measured 2. Qualified by D-66: with a worker-local eviction buffer, block placement beats interleave at cold M = 1 on rome, so "not the best placement" was a property of the cold-cache protocol
- **Area:** `src/gemm_int8_opt.cpp` (`pack_b`, `g_weight_place`), `include/common.h` (`Buffer::resize_uninit`), `src/bench_main.cpp` (`--place`), `scripts/steps/12_cold_numa.sh`
- **Decision:** With `--place=block`, `pack_b` allocates the packed buffer without zeroing and cuts the output columns into one contiguous block per OpenMP thread (`tn = round_up(ceil(N / threads), max(32, NR))`, so no panel is split). Each thread zeroes and fills its own block, so Linux's first-touch policy puts those pages on that thread's NUMA node. This matches the small-M decode GEMM, where the auto/tiles decomposition gives each thread one column block and the thread reads only its block of the weights. The packed bytes are identical to the default (`--place=main`, the calling thread writes everything); `test_pack_place` checks this for every kernel, thread counts 1–max and shapes with edge panels. `ffn_bench` sets the thread count to the largest `--threads` value before packing.
- **Scope:** Packed INT8 weights only. FP32 and basic INT8 weights are [K, N] row-major: a thread's column block is a short strided slice of every row (192 floats at 16 threads on N = 3072, less than a 4 KB page), so page-granular placement cannot follow the decomposition without repacking.
- **Alternatives:** `numactl --interleave=all` (step 12; spreads every page, including activations, and does not make a thread's reads local); `mbind`/libnuma (extra dependency); also placing the activation and workspace buffers (they are small and written by all threads).
- **Trade-off accepted:** Only helps when threads are pinned (`OMP_PROC_BIND`, set by the ARC job) and the run uses the thread count the weights were packed for; at large M (row blocks, every thread reads all weights) block placement is not expected to help and interleave stays the better choice. Pages at block boundaries may sit on a neighbour's node (blocks are rounded to NR columns, not pages). Not measurable on the single-node machines available locally (Windows/WSL, M2 Pro).
- **Source:** inferred (Linux first-touch policy, from memory); correctness verified (results: 4022 checks passed on WSL, x86_vnni512, including `test_pack_place`).
- **Measured (2026-11-14, one process per row, 20 reps, GPT-2 medium layer 12, all 16 cores):** rome, cold cache, `opt_int8` median ms, default / interleave / interleave+tiles / place_block: M = 1: 0.499 / 0.238 / 0.304 / 0.415; M = 8: 1.444 / 0.841 / 0.375 / 0.918; M = 32: 3.814 / 1.656 / 0.905 / 3.046; M = 256: 3.760 / 3.736 / 3.821 / 3.747. `place_block` is 1.2× (M = 1), 1.6× (M = 8), 1.25× (M = 32) faster than default and has no effect at M = 256 or with warm caches (all within 1–3%). Interleave is better at every M ≤ 32 and interleave+tiles best at M = 8 / 32 (3.8× / 4.2× over default). Turin (1 node): all placements within noise, as expected.
- **Correction:** the Decision above says the blocks match the GEMM's decomposition when M < threads. That holds only when the auto decomposition has one row block (M ≤ 4, where nb = threads). At M = 8 it has 2 row blocks (each column block of 512 is read by 2 threads), at M = 32 8 row blocks, so a thread reads a block that 2 or more threads first-touched. The mismatch explains the weaker M = 8 / 32 gains; the decomposition (rows × columns) matters more than placement (interleave+tiles reads each weight once).
- **Unexplained:** at M = 1 the decomposition does match (nb = 16) yet `place_block` gets 1.2× against interleave's 2.1×. Untested hypothesis: transparent huge pages (2 MB first-touch granularity on 4 MB matrices) coarsen the placement. To check: /sys/kernel/mm/transparent_hugepage/enabled on a rome node, `numactl --hardware`, per-node page counts in /proc/<pid>/numa_maps.
- **Not yet done:** `place_block` with `--decomp=tiles`; repeated processes per row (step 08 showed placement varies between processes, so a single run is indicative only).
- **Update (2026-11-14, after the rome run above):** transparent huge pages are `[always]` on rome compute nodes (c57, /sys/kernel/mm/transparent_hugepage/enabled), so a 4 MB packed matrix is two 2 MB pages and one thread's first touch placed a whole page for several threads' blocks. `pack_b` with `--place=block` now calls `madvise(MADV_NOHUGEPAGE)` and then `MADV_DONTNEED` on the whole pages inside the weight buffer before the threads fill it (4 KB pages, and no pages recycled by malloc from an earlier use); best effort, Linux only; packed bytes unchanged (4022 checks pass). The rome results above were measured *without* this and are to be re-measured: step 12 now also runs `place_block` with `--decomp=tiles` and repeats every `opt_int8` row in 3 processes (`REPEATS`).
- **Measured 2 (2026-11-14, with the madvise change; median of 3 processes per label, rome, cold, `opt_int8`, ms; default / interleave / interleave+tiles / place_block / place_block+tiles):** M = 1: 0.505 / 0.284 / 0.325 / 0.423 / 0.423; M = 8: 1.434 / 0.909 / 0.383 / 0.935 / 0.514; M = 32: 3.882 / 1.800 / 1.003 / 3.044 / 1.056; M = 256: 3.745 / 3.858 / 3.829 / 3.764 / 3.785. Turin cold: all within noise. Warm cache: `place_block` is ~20% faster than default at M = 1 on rome (0.0329 vs 0.0428) and 10-20% on turin (0.0152 vs 0.0188) — turin has one NUMA node, so this is not a placement effect; cause unknown.
- **Conclusions:** (1) The huge-page hypothesis is not supported: `place_block` is unchanged by MADV_NOHUGEPAGE/DONTNEED (0.415 -> 0.423, 0.918 -> 0.935, 3.046 -> 3.044 ms at M = 1 / 8 / 32); not checked: whether the madvise calls took effect (`/proc/<pid>/numa_maps`). (2) What matters is that every weight byte is read once (`--decomp=tiles`, one column block per thread) and, secondarily, where it sits: `place_block+tiles` is 2.8x (M = 8) and 3.7x (M = 32) faster than default and within 5% of `interleave+tiles` at M = 32; `interleave+tiles` is still 34% faster at M = 8. (3) `place_block` alone (auto decomposition) gives 1.2-1.3x; interleave beats it at M = 1 (2.1x over default vs 1.2x), reason untested — candidate: block mode places only the weights, while the activations and per-column scale/bias/comp arrays stay on the first node. No effect at M = 256 or warm (NUMA-wise). (4) Practical default for rome-like machines when weights are cold: `--decomp=tiles` with `numactl --interleave=all` (or `--place=block`); the decomposition change alone is the larger lever and needs no NUMA support.
- **Correction 2 (2026-12-07, from a review of the report):** `--decomp=tiles` does not read every weight once at every M. Its tiles are at most 16 rows tall (`choose_tiling`, `src/gemm_basic.cpp`), and `collapse(2)` with a static schedule gives the row tiles of one column block to different threads. So each column block has one reader at M <= 16 and two at M = 32 (auto: two at M = 8, eight at M = 32). DRAM traffic was not measured. The 2.8-3.9x of Measured 2 changes the placement and the decomposition together. With the placement held fixed, tiles alone are 1.8-2.4x (M = 8) and 1.8-2.9x (M = 32), for example interleave 1.800 -> interleave+tiles 1.003 ms at M = 32. With auto held fixed, interleaving alone is 1.6x (M = 8) and 2.2x (M = 32). There is no default-placement row with tiles, so "the decomposition change alone is the larger lever" in Conclusions (4) is not established. The report states both effects (Section 4.4, D-74).

### D-61: Step 13 -- fair FP32 baseline (interleaved pages) and the accurate quantisation recipe
- **Date:** 2026-11-14
- **Status:** Active, measured 2026-11-14 / 15 (results/13_fair_baseline-{rome,turin}: medium layer; results/13_fair_baseline_small-{rome,turin}: small layer, run separately with MODELS=gpt2:6 OUT_TAG=_small)
- **Area:** `scripts/steps/13_fair_baseline.sh`, `scripts/fair_compare.py`, `scripts/make_figures.py` (fig6)
- **Decision:** Two gaps in steps 02-06 are closed in one step with identical settings (all M of step 06 = 1, 8, 32, 64, 128, 256; threads 4, 8, 16; warm and cold; small layer 6 and medium layer 12, each skipped if its data file is missing). (1) FP32 first-touch handicap: on rome all weight pages of the FP32 variants sit on one NUMA node (step 08: interleaving makes 16-thread FP32 up to 2x faster), INT8 is unaffected, so "best FP32" was weak there. Every FP32 variant (parallel auto and tiles, midterm tiles 32 and 64, OpenBLAS) now also runs under `numactl --interleave=all`. (2) Every INT8 timing used the benchmark default recipe (per-channel weights, symmetric per-tensor activations, D-09: +31.6% perplexity on GPT-2 small, step 11); opt_int8 now runs with that recipe and with the accurate one (per-channel, asymmetric, per-token: +0.12%), each under default and interleaved placement and with the auto and tiles decompositions. Labels: `fp32_il`, `int8_<def|acc>_<il|first>`. `fair_compare.py` reports best FP32 / best INT8 for both recipes and the cost of the accurate recipe (acc / def); fig6 plots it.
- **Alternatives:** Pool the interleaved FP32 rows that step 12 already has (medium layer only, M = 1, 8, 32, 256: the best-FP32 line would be inconsistent at M = 64 and 128); a NUMA-aware FP32 weight loader (first touch per column block; needs a repack for the [K, N] layout, D-60 scope note); threads 1..16 as in step 06 (longer; the best FP32 and INT8 are at 4 or more threads, steps 03/04).
- **Trade-off accepted:** Interleaving is a blunt instrument (D-59) but the best placement available for FP32 without a repack; per-token scales add one max-reduction per row in `quantize_act` (step 11), so a small slowdown of the accurate recipe is expected and is what this step measures; thread counts below 4 are not searched.
- **Source:** inferred; gaps from results/08_variance_numa-rome (FP32 placement handicap) and results/11_perplexity (default recipe cost).
- **Measured:** (a) The accurate recipe is as fast as the default: accurate / default time has median 0.997 (rome) and 0.994 (turin) over 144 matched configurations each (p10-p90 0.94-1.02), 5-17% faster at M = 8 (explanation untested: per-token scales need no cross-thread min/max reduction). (b) A fair FP32 baseline changes rome: best FP32 is parallel_fp32 with tiles on interleaved pages; INT8 speedup (accurate recipe, medium layer) warm / cold at M = 1: rome 7.3x / 4.1x (steps 04 / 06: 8.5x / 6.8x with first-touch FP32), turin 6.7x / 3.6x (6.6x / 3.1x); at M = 256: rome 1.9x / 1.7x, turin 4.3x / 3.4x. Cold decode is now the 4x byte ratio on both machines.
- **Measured (small layer, 2026-11-15):** accurate / default time median 1.002 (rome) and 0.985 (turin), 144 configurations each. INT8 speedup over the fair FP32 baseline (accurate recipe), warm / cold at M = 1: rome 1.9x / 4.4x, turin 3.7x / 3.4x; at M = 256: rome 1.8x / 1.8x, turin 3.7x / 3.4x. Cold decode is the 4x byte ratio for both sizes; warm decode on rome is only 1.9x for the small layer because both weight sets fit on chip.
- **Repeat (2026-11-15, results/13_fair_baseline_repeat-{rome,turin}, both sizes in one job; rome on the same node c57, turin on c58 instead of c27):** the 24 headline speedups per machine agree with the first job to a median |change| of 3.1% (rome) and 1.7% (turin); 4 and 2 points move by more than 10% (rome medium cold M = 1-32: 4.1x to 3.4x, 4.2x to 3.5x, 2.7x to 2.4x; turin medium warm M = 8: 5.1x to 6.7x). Quote medium cold decode on rome as 3.4-4.1x and warm decode as 6.7-7.3x. `scripts/repeat_compare.py` reproduces the comparison.

### D-62: Page-level NUMA check (`--page-report`, step 14) to explain the placement residuals of D-60
- **Date:** 2026-11-15
- **Status:** Measured on rome and turin (results/14_numa_pages-{rome,turin}, 3 processes per cell; table: `scripts/numa_pages_table.py`); the M = 1 residual it left open is explained by eviction-buffer placement (D-66)
- **Area:** `include/numa_report.h`, `src/numa_report.cpp`, `src/gemm_int8_opt.cpp` (`report_packed_pages`, `WeightPlace::BlockThp`), `src/ffn.cpp` (`report_placement`), `src/bench_main.cpp` (`--page-report`), `scripts/steps/14_numa_pages.sh`, `scripts/numa_pages_table.py`
- **Decision:** Instead of inferring page placement from timings (D-59, D-60), ask the kernel. `move_pages(2)` in query mode gives the NUMA node of every 4 KB page of the packed weights; for each column block (the block `pack_b --place=block` makes, and the one thread t reads at M = 1) the report lists the node of the reading thread (`sched_getcpu` + sysfs), the node histogram of the block's pages and the share on the reader's node. It also prints the huge pages of the mapping (`/proc/self/smaps` AnonHugePages), the return codes of the `madvise` calls (the earlier runs never checked them), the node of the small arrays (scale, bias, comp, quantised activations, hidden activations), and `/proc/sys/kernel/numa_balancing` (automatic NUMA balancing could migrate pages during a run and make placement differ between processes). `--place=block_thp` is block placement without `MADV_NOHUGEPAGE`. Step 14 runs default first touch, `numactl --interleave`, block and block_thp, short (50 reps) and long (100000 reps, seconds, so that balancing can act), 3 processes each, medium layer 12, M = 1, all cores; the report is printed after packing and after timing.
- **Questions it answers:** (1) Does block placement put pages on the reader's node (local % near 100) or not, and is the madvise effective (rc 0, AnonHugePages 0)? (2) Does block_thp differ (huge pages coarsen the placement)? (3) Where do the small arrays sit, and does interleaving move them? (4) Does placement change between "after packing" and "after timing" (balancing)?
- **Alternatives:** `numastat -p` or reading `/proc/<pid>/numa_maps` (per mapping, not per buffer; mappings of several buffers can merge); libnuma (extra dependency; the raw syscall needs none).
- **Trade-off accepted:** Linux only (stubs elsewhere); assumes thread t reads block t, which holds for the auto and tiles decompositions at M = 1 when there are as many blocks as threads; `move_pages` reports the node of the page as it is at query time.
- **Source:** inferred (`move_pages(2)` man page semantics, from memory); verified only that the plumbing works under WSL (one node, madvise rc 0 in block mode, rc 1 = not called otherwise).
- **Measured (rome, 4 nodes, numa_balancing 1, THP always):** (1) Default first touch puts all pages on node 0: 25% local (1025 of 1025 pages on node 0). In the long runs (100000 reps, seconds) automatic balancing migrates pages: after timing 68-72% local, nodes {0:585, 2:183, 3:257}; the short runs stay at 25%. So default placement depends on how long the process runs. (2) `--place=block` is 100% local in all 3 processes, short and long, after packing and after timing, W1 and W2 spread evenly (about 256 pages per node); madvise(NOHUGEPAGE) rc 0, no huge pages in W1's mapping. Balancing did not move them. (3) `block_thp` (huge pages allowed) is 57-75% local: a 2 MB huge page cannot be split across threads' blocks, so placement is coarse; it changes between packing and timing in the long runs (balancing). (4) `numactl --interleave` gives 12-38% local, i.e. spread rather than local, and not evenly (one node holds 640 of 1025 pages in several runs: interleave works per huge page here, W1 is only 4 MB). (5) The small arrays (scale, bias, activations) all sit on node 0 under default, block and block_thp; under interleave they are spread over the nodes. Turin (1 node, balancing 0): everything 100% local for all placements, as expected.
- **Timings in the same runs (warm: the 4 MB weights fit in cache), M = 1:** rome short 31.3-33.5 us for all placements (block 31.3-31.9 vs default 31.9-33.5); turin short block 13.7-13.9 us, default 14.3-16.3 us, interleave 15.6-18.0 us, with identical (100%) page placement; in the long runs all placements converge (turin 15.8-16.5 us, rome 32.6-34.1 us).
- **Conclusions:** (a) Block placement does what it should (100% local, stable, balancing does not undo it), so the cold M = 1 gap to interleave (1.2x vs 1.8x, step 12) is not a page-placement failure of the weights. Remaining candidate, untested: the small arrays sit on node 0 under block but are spread under interleave. (b) The huge-page request is effective (rc 0, 0 kB huge) and the huge-page variant is measurably worse placed (57-75% local), but the cold timings did not show a large difference, so it is a minor factor. (c) The warm advantage of block placement on one-node turin cannot come from page placement (all placements 100% local there); it is also not persistent (gone in the long runs), so it is a short-run effect, probably that the owning thread wrote its block last and still holds it in its own cache (untested). (d) Default first touch on a multi-node machine is partially repaired by automatic balancing in long runs, which is one source of run-to-run drift in the step 08/12 default-placement numbers.

### D-63: Cold-read probe (`ffn_coldread`, step 15) for the cold M = 1 gap to the DRAM roof
- **Date:** 2026-11-15
- **Status:** Measured on rome and turin (results/15_cold_roof-{rome,turin}, 3 processes per configuration in one job); interpretation qualified by D-65/D-66
- **Area:** `src/coldread_main.cpp`, `Makefile`, `scripts/steps/15_cold_roof.sh`
- **Decision:** The best cold M = 1 time on rome (0.325 ms, interleave + tiles, step 12) moves the 8.4 MB of packed weights at about 26 GB/s, about 28% of the STREAM/membw ceiling (roughly 90-98 GB/s, step 07), although placement (D-62) and decomposition are good. `ffn_coldread` removes the FFN arithmetic and reads a working set once after a cache flush, one private first-touched buffer per thread, and times four modes: `cold_read` (write-touch flush, as `--flush`), `cold_rdflush` (flush by reading, so no dirty lines are written back), `cold_empty` (empty parallel region after a flush: fork/join cost) and `warm_read` (cache-resident control). The size sweep (1-64 MB) is fitted as t = a + S / B (printed for the two cold modes): a is the fixed cost, B the bandwidth a transfer of this size approaches. Threads 1, 4 and all cores; default and `numactl --interleave`; plus the real kernel cold at M = 1 (interleave + tiles) in the same job for comparison. 3 repeats.
- **Questions it answers:** (1) Is the cold read of 8.4 MB itself far below the roof (then the cause is the memory system, not the kernel)? (2) How much of it is the dirty-line write-back of the flush (cold_read vs cold_rdflush)? (3) How much is fixed cost (fit a, cold_empty)? (4) Does bandwidth rise with the thread count (memory-level parallelism)? Not covered: TLB misses after the flush (no clean test without huge pages; left as a candidate).
- **Alternatives:** hardware counters (`perf`; not available to unprivileged ARC jobs as far as known); inferring from the kernel timings alone (cannot separate the candidates).
- **Trade-off accepted:** a synthetic read loop approximates the kernel's access pattern (each thread streams its own contiguous block); the real kernel reads through packed tiles.
- **Source:** inferred. WSL run only checks the tool: 4 threads, 128 MB flush, cold_read 0.60 ms for 8.4 MB against cold_rdflush 0.40 ms (the write-touch flush costs more), which is a hint about write-back on that machine and not a result for ARC.
- **Measured (T = 16, 8.4 MB, median ms, three repeats agree within a few %):**

| | rome | turin |
|---|---|---|
| bare cold read, local pages, read-only flush | 0.094 (about 89 GB/s, near the STREAM ceiling) | 0.019-0.025 |
| bare cold read, local pages, write-touch flush (the benchmark's flush) | 0.132 (64 GB/s) | 0.039-0.050 |
| bare cold read, interleaved pages, write-touch flush | 0.216-0.225 | 0.044-0.047 |
| empty parallel region after a flush | 0.0056 | 0.0032 |
| real kernel cold M = 1, interleave + tiles | 0.28-0.32 | 0.061-0.064 |

- **Findings:** (1) The memory system is not the limit: the same bytes in the same thread layout are read in 0.13 ms (0.094 with a read flush) while the kernel needs about 0.3 ms, so the kernel is about 2.3x (3.3x against the read flush) above a bare read; the 28% of the roof is a property of the kernel's cold execution, not of DRAM. On turin the kernel is 1.4x above the bare write-flush read. (2) The write-touch flush costs: with dirty lines to write back the bare read takes 1.4x (rome) and about 2x (turin) longer than after a read flush, 0.04 ms and 0.02 ms of the kernel's cold time. This is a property of the cold-cache protocol, the same absolute cost for INT8 and FP32, so it slightly understates the INT8:FP32 cold ratio. (3) Fixed cost is negligible: fork/join after a flush is 0.0056 ms (rome), 0.0032 ms (turin); the fitted intercepts are within +-0.05 ms of zero and below 0.015 ms for 4 and 16 threads. (4) Bandwidth needs the threads: rome reads 17 GB/s with 1 thread, 44 with 4, 68 with 16 (write flush) / 102 with 16 (read flush); turin 48, 160-189, 204-320. (5) Interleaving costs the bare read +0.085 ms on rome (remote reads), yet the kernel is faster with interleaving than with block placement in step 12 (0.325 vs 0.423 ms, where block is 100% local, D-62): the opposite of the bare read. That reversal is unexplained and shows the cold kernel time is not governed by where the weight pages are. Left untested: TLB misses after the flush; the two dependent parallel regions (W1, then W2) each ramping up on cold data; the small arrays on node 0.

### D-64: Repeat the ARM comparison and prefer SDOT on the measured M2 Pro
- **Date:** 2026-11-30
- **Status:** Measured; implemented
- **Area:** `src/gemm_int8_opt.cpp`, `scripts/steps/16_arm_selection.sh`, `scripts/arm_selection_table.py`
- **Evidence:** `results/16_arm_selection-m2-validated/`: GPT-2 small layer 6 and medium layer 12; M = 1,8,32,64,128,256; T = 1,8; 80 timed repetitions and 10 warm-ups; five separate processes per kernel/model, alternating kernel and model order. No simultaneous build or benchmark. Machine/load snapshots, exact commands, logs, CSV and paired ratios are retained. macOS threads remain unpinned, so this is not a claim about a dedicated quiet machine.
- **Measured:** Geometric mean of per-cell median SMMLA/SDOT latency ratios = 1.239 at T=1 (SDOT wins all 12 cells), 1.075 at T=8 (11/12 cells). Every single-thread paired ratio exceeds 1. The exception at eight threads is medium M=64 (median ratio 0.823); multicore ratios are less stable. An initial run with a truncated sandbox-denied hardware snapshot agreed at T=1, but the validated run is the evidence used here.
- **Decision:** `auto` selects `neon_dot` when `cpu_model()` identifies Apple M2 Pro and SDOT is compiled in. Explicit `--kernel` choices are preserved. Unmeasured ARM CPUs and unavailable CPU identification retain the previous ISA priority. This closes the step 05 follow-up for this machine without assuming all ARM cores share its performance.

### D-65: Apply the read-flush control to the real FFN and vary warm-up
- **Date:** 2026-11-30
- **Status:** Measured on ARC (Rome c25, job 355428; Turin c1, job 355429); local smoke and regression checks passed
- **Area:** `src/bench_main.cpp`, `scripts/steps/17_cold_followup.sh`, `scripts/cold_followup_table.py`
- **Decision:** Compare `--flush-mode=write` (unchanged default) with `read`, plus warm-cache controls, at M=1 with tiles, main/block/block_thp/interleaved placement, warm-up counts 3 and 1000, three independent processes and 100 timed repetitions. Record W1/W2 stage timings and page placement. Read eviction first initializes and exercises its buffer outside timing; subsequent flushes only read it. This tests whether the bare-read write-back observation in D-63 also affects the real kernel, and whether the short warm-placement advantage persists after settling.
- **Data integrity:** New CSVs append a `flush_mode` column (`none` for warm). An incompatible existing CSV header is rejected before any append. The dedicated follow-up table keeps flush protocols and warm-up counts separate; older cold-comparison scripts must not be used to pool these protocols. Missing/duplicate paired evidence causes table generation to fail.
- **Measured:** 72 configuration/process rows per machine, all commands successful, identical numerical errors across controls. At warm-up 1000, Rome block placement changes from 0.407285 ms (write eviction) to 0.175945 ms (read eviction); interleave changes from 0.292106 to 0.142697 ms. Turin block placement changes from 0.054455 to 0.035465 ms. The write/read difference in the real kernel is substantially larger on Rome than the 0.04 ms inferred from the separate bare-read probe; D-63's constant-cost interpretation does not hold generally.
- **Warm placement:** Turin short warm runs were essentially equal (main 0.013835, block 0.013840 ms); after 1000 warm-ups they were again close (0.014845 vs 0.014925). The earlier short warm block-placement advantage is not a robust persistent benefit. These runs do not isolate the exact source of transient warm variation.
- **Limits:** Stage timing does not identify TLB misses or prove that small-array placement is causal. Process-wide interleave also affects the eviction buffer, so the weight-placement comparison requires D-66's separate control. The Mac smoke run validates tooling only.
- **Related fixes:** `make test` supports absolute build paths; recording continues when optional macOS hardware queries are denied and records failed commands under `set -e`; the ARC wrapper stops on failed steps. The accidental `hi` prefix in the reference naive GEMM was removed, restoring the tracked source.

### D-66: Separate eviction-buffer placement and page policy from weight placement
- **Date:** 2026-11-30
- **Status:** Measured and verified (Rome c25, job 355442; Turin c4, job 355443)
- **Area:** `src/bench_main.cpp`, `scripts/steps/18_flush_placement.sh`, `scripts/cold_followup_table.py`
- **Problem:** `numactl --interleave` changes the eviction buffer as well as weights and metadata. The original `Buffer::resize` zeroes that buffer on the calling thread; its inherited policy and later automatic NUMA migration can affect subsequent eviction traffic. Thus the old block-versus-interleave comparison did not isolate weight placement.
- **Control:** `--flush-place=main` preserves the original malloc allocation. `mapped` uses a fresh anonymous mapping with MADV_NOHUGEPAGE and serial first touch, retaining the process policy. `local` uses the same base-page mapping, adds MPOL_LOCAL, and first-touches each worker's slice on that worker. Only the eviction buffer changes; GEMMs, packed weights, small arrays, thread binding and timed regions remain the same. `mapped` controls for the page-size/allocation difference from malloc. Failures are fatal rather than silently falling back. The page report includes the eviction buffer's node histogram and mapping huge-page count. MPOL_LOCAL semantics: [Linux mbind manual](https://man7.org/linux/man-pages/man2/mbind.2.html).
- **Protocol:** Medium layer 12, M=1, 16 threads, tiles, 1000 warm-ups, 100 repetitions, three processes per configuration; write/read eviction with all three buffer modes and main/block/block_thp/interleaved weights, plus warm controls. 84 CSV rows per machine. The earlier two-mode run is archived separately; these conclusions use the matched-page control.
- **Rome, block weights:** Write eviction is 0.406261 ms with the original buffer, 0.398794 with the mapped control, and 0.149535 with worker-local eviction pages (2.67x versus the matched-page control). Read eviction is 0.181334, 0.178724 and 0.102345 ms respectively. Both mapped and local eviction mappings report zero huge pages, so the matched comparison is not explained by huge-page size. Automatic balancing spreads the serial-touch buffer's pages by the end of some runs; a balanced aggregate node histogram alone does not establish that each worker's range is local.
- **Placement reversal explained:** With the original write-flush buffer, interleaved weights beat block weights (0.258662 vs 0.406261 ms). With a worker-local buffer, block weights beat interleaving (0.149535 vs 0.212283 ms); the read-flush comparison agrees (0.102345 vs 0.141855). This reverses the ordering without changing small-array placement or the GEMM implementation. The earlier reversal and large cold gap were substantially properties of the eviction protocol, not evidence of an intrinsic 0.3 ms kernel floor or a failed packed-weight placement.
- **Turin control:** There is one NUMA node. The matching mapped/local write-flush results agree closely for block weights (0.093876 / 0.094506 ms), while the original allocation gives 0.053580 ms. The original buffer's mapping reports 260096 kB huge pages, versus zero for mapped/local. Allocation/page policy materially changes the cold protocol even on a single-node machine; the measured difference must not be mislabeled a NUMA gain. Hardware-counter attribution to TLB misses was not measured.
- **Decision:** Keep historical defaults and CSVs unchanged, expose both controls for future measurements, and require explicit eviction protocol and allocation when comparing cold results. The major Rome placement residual is resolved by this control. Exact transient cache/TLB effects remain a limitation rather than a claimed mechanism; no speculative small-array loader or GEMM rewrite is justified by these measurements.
- **Verification:** Final ARC core tests: Rome 3022/0, Turin VNNI 4366/0 and no-VNNI 3022/0 (passed/failed). Both machines pass the benchmark CLI checks, including mapped/local eviction and unchanged numerical error, plus eight table/recording regression tests. Local native tests pass 3022/0 and the no-OpenMP/no-OpenBLAS build 565/0. The report and its figures were not edited.

### D-67: Step 19: cold INT8:FP32 speedups under controlled eviction protocols
- **Date:** 2026-12-07
- **Status:** Measured on rome (c20, job 358276) and turin (c2, job 358277), 384 processes each, all exit 0 (results/19_cold_protocol-{rome,turin})
- **Area:** `scripts/steps/19_cold_protocol.sh`, `scripts/cold_protocol_compare.py`, `scripts/test_followup_tables.py`, `scripts/make_tables.sh`
- **Decision:** Close the caveat left by D-66 (FP32 never re-measured under the eviction controls, so the cold speedups of step 13 hold only for the default protocol). In one job per machine, run step 13's five FP32 configurations (parallel auto and tiles, midterm tiles 32 and 64, OpenBLAS) with default and interleaved pages, and `opt_int8` with the accurate recipe (default, block and interleaved pages; auto and tiles), under four protocols: `write:main` (the historical default, which reproduces step 13 inside the same job), `read:main`, `write:local`, `read:local`. Cold only, physical core count (16), M = 1-256, GPT-2 medium layer 12 and small layer 6, 20 repetitions and 3 warm-ups as in step 13, three processes per configuration with protocol and model order reversed on even repeats. The table takes, per shape, protocol and M, the fastest configuration of each side (as `fair_compare.py`), reports FP32 / INT8 with the range of per-repeat ratios, and never pools protocols.
- **Alternatives:** All six protocols including `mapped` (the allocation control of D-66: about 50% more run time for a mechanism question rather than the ratio; available with `PROTOCOLS=`). Threads 4, 8, 16 as in step 13 (every cold winner of step 13 used 16 threads; 3x the run time). 1000 warm-ups as in steps 17-18 (D-65: 3 against 1000 within 9%; 3 keeps the `write:main` rows comparable with step 13). FP32 with interleaved pages only (default first touch is cheap to add and the best is selected anyway).
- **Trade-off accepted:** One job per machine (rome cold numbers drift up to 30% between jobs, step 12); no hardware counters; FP32 has no per-thread block placement (row-major `[K, N]`, D-60), so its best placement is still interleave. About 384 processes per machine (estimated 15-25 minutes).
- **Source:** inferred (my design) from D-61, D-65, D-66; the user asked to set up the run (2026-12-07). Plumbing checked on the Mac (`results/19_cold_protocol-m2-smoke`: 2 protocols, small layer, 2 repeats; no numactl, no local buffers) and the interleave branch with stand-in `numactl`/`uname`; table tests 13/13.
- **Measured (medium layer, speedup FP32 / INT8 over the four protocols):** Rome: the default protocol reproduces step 13 inside the job (3.97 / 3.95 / 2.40 / 2.63 / 1.68x at M = 1 / 8 / 32 / 64 / 256 against 4.09 / 4.23 / 2.74 / 2.59 / 1.67x). Cold decode is 3.97-4.90x (small layer 3.95-5.62x): FP32 does not react to the protocol (0.94-0.99 ms, about 34 GB/s of weights) and INT8 gains from a worker-local eviction buffer, so the controlled protocols give 4.8-4.9x. M = 64: 2.56-2.79x; M = 256: 1.62-1.68x. Turin: M >= 8 reproduces step 13 under the default protocol (6.49 / 6.59 / 8.91 / 4.09x against 5.95 / 6.82 / 8.81 / 3.40x), cold decode does not (2.53x against 3.62x): INT8 at M = 1 takes 0.057 ms against 0.039-0.046 ms in both step 13 jobs (nodes c27, c58) while FP32 is unchanged (0.1435 vs 0.1424 ms); every other turin node measured gives 0.052-0.057 ms (c1 in steps 06 and 17, c4 in step 18). Same CPU model; cause not identified. Over the protocols cold decode is 1.74-3.82x (small 1.88-2.91x), M = 8 2.65-6.72x, M = 64 7.76-8.91x, M = 256 3.73-4.09x. A base-page eviction buffer slows the short INT8 calls far more than FP32 (M = 8: INT8 0.053 -> 0.112 ms, FP32 0.341 -> 0.297 ms). Some turin timings imply more than the 180 GB/s read ceiling of step 07 (FP32 M = 1 under the default protocol 234 GB/s, INT8 under read:main 240 GB/s), so part of the weights may survive the eviction there.
- **Conclusion:** Prefill and mid-size batches (M >= 64) are robust to the eviction protocol (within 20% on every machine and size, within 10% at M = 256). Cold decode on rome is at or above the byte ratio under every protocol. Cold decode on turin has no single value: it depends on the protocol and on the node, and the 3.4-3.6x of step 13 is the high end.
- **Table fix:** The first version of `cold_protocol_compare.py` (the one that ran inside the jobs, `logs/table.stdout.log`) took the range from each repeat's own fastest configurations, so a few medians fell outside their range. The range now uses the two configurations selected by the median, which keeps the median inside it; the tables and `summary.txt` were regenerated with `scripts/make_tables.sh` (medians unchanged).

### D-68: Report assembly: one script, numbered citations, figures by first mention, tags kept with an appendix
- **Date:** 2026-12-07
- **Status:** Active; Appendix A (decisions cited) removed at the user's request on 2026-12-07 (D-74): the build still checks that every cited D-nn exists
- **Area:** `scripts/build_report.py`, `report/references.md`, `report/0?_*.md`, `scripts/make_figures.py` (fig1 subtitle), `report/README.md`
- **Decision:** The sections stay separate Markdown files; `scripts/build_report.py` concatenates them under a title block (author line as given by the user), numbers `[@key]` citations in order of first use against `report/references.md`, appends the references and an Appendix A listing every decision cited (titles from the headings here), and renders HTML (markdown-it-py) and a Letter PDF (headless Chrome, page numbers from CSS page boxes). Figures are embedded in Section 4 with captions and numbered by first mention (file fig6 is Figure 1, fig1 Figure 2, fig4 Figure 3, fig5 Figure 4, fig2 Figure 5, fig3 Figure 6); the files keep their names so `make_figures.py` and the results notes stay valid. fig1's subtitle no longer names "fig6" (and was shortened, which also removed the empty right third of the canvas); its data are unchanged. The `[step NN]` and `D-nn` tags stay in the text, defined once in Section 1 ("Conventions"). The script fails on an unknown citation or decision, a figure referenced without a caption or numbered out of order, a duplicated caption or a missing image, and warns about unreferenced tables and leftover placeholders. The Draft banners and [check]/[cite] markers were removed after the numbers were re-checked against the step summaries.
- **Alternatives:** pandoc or LaTeX (not installed on the Mac; a TeX install for one document is heavy); renaming the figure files to the new numbers (breaks the references in `make_figures.py`, `outline.md` and the results notes); replacing the D-nn tags with footnotes (about 45 decisions; the appendix keeps the text short and the tags searchable in the repository); numbering citations by hand (breaks when a section is edited).
- **Trade-off accepted:** HTML-to-PDF via Chrome gives less typographic control than LaTeX (no floats: a figure or unbreakable table that does not fit moves to the next page and leaves a gap). Decision titles in Appendix A are the log's working titles. The course sets no page limit (user); the PDF is 24 Letter pages at 10.5 pt. The code is submitted as a zip on Moodle (user), so Section 7 names no commit; results are tied to their code by the source hashes in each `env.txt`.
- **Source:** the user asked to finish the report (2026-12-07, items 5-11); tag handling and the HTML/PDF route are my defaults; the user supplied the author line, the Moodle zip submission and the absence of a page limit. Numbers re-verified against `results/*/summary.txt` and tables of steps 02, 05, 07, 09, 10, 11, 12, 13, 19 before the [check] markers were removed; Table 4.1's caption corrected (best of 4, 8, 16 threads; turin's warm FP32 at M = 64 is fastest at 8).

### D-69: A C interface and shared library so GPT-2 can call the native FFN
- **Date:** 2026-12-07
- **Status:** Active; checked on the Mac (`scripts/native_ffn.py --check` PASS), not yet built on ARC
- **Area:** `include/ffn_capi.h`, `src/ffn_capi.cpp`, `Makefile` (`make lib`), `scripts/native_ffn.py`
- **Decision:** Wrap `FFNRunner` in a plain C interface (`ffn_create`, `ffn_run`, `ffn_destroy`, plus size, preparation-time and description queries and the thread count) and build it as `build/libffn.so` / `.dylib` from position-independent copies of the library objects (`build/pic/`), so the benchmark executables keep exactly the flags they were measured with. Python reaches it through `ctypes`. A handle owns one layer: it copies the FP32 weights, takes its settings from one text string (`variant=… decomp=… tile=… wq=… aq=… agran=… place=… kernel=…`), and may hold two paths, one for M <= `split` (decode) and one above (prefill), because the fastest kernel differs between them. Two FP32 variants get two runners sharing one weight copy (the small one's workspace sized for `split` rows); INT8 uses one packed copy for both paths (only the decomposition differs) and frees its FP32 copy after packing (`release_fp32=1`, default), since the packed run path never reads it. `g_decomp`, `g_midterm_tile` and `g_weight_place` are process-wide in the benchmark code, so the handle stores its own values and sets them before construction and before every call. On macOS the library links PyTorch's own `libomp` (`LIB_OMP_LIBS`), so that one OpenMP runtime serves both; loading Homebrew's copy next to PyTorch's aborts the process. `native_ffn.py --check` compares layer 6 of GPT-2 small (the recorded activations) at M = 1, 8 and 256 against PyTorch's MLP (FP32, tolerance 1e-5 relative L2: only the GELU formula differs) and against the INT8 emulation of `perplexity.py` (tolerance 5e-4; step 11 agreement 1e-7 to 2.4e-4) and exits 1 above either.
- **Alternatives:** A PyTorch C++ extension or pybind11 (a build dependency on PyTorch's headers and its exact version, on two platforms); calling `ffn_bench` as a subprocess (cannot sit inside a model's forward pass); one library build shared with the benchmarks (`-fPIC` could change the measured code).
- **Trade-off accepted:** The globals make a handle unsafe to call from two threads at once (a model calls its layers one after another). On Linux the library uses the system's `libgomp` by default while PyTorch's wheel carries its own, so two OpenMP thread pools exist in one process; whether to link PyTorch's copy there is decided when the library is first built on ARC (settled in D-73: PyTorch's copy).
- **Source:** inferred (my design) from the user's request to run GPT-2 with the native FFN (2026-12-07). Check on the Mac: FP32 relative L2 4.6e-7 to 1.2e-6, INT8 against the emulation 3.6e-9 to 6.5e-8, for both the default settings and a two-path INT8 (`decomp=auto`, `large_decomp=tiles`, `place=block`).

### D-70: End-to-end GPT-2 measurement: method, memory accounting and the kernels left out
- **Date:** 2026-12-07
- **Status:** Active; measured on turin c2 (job 358450, `results/21_e2e_gpt2-turin`); Mac smoke `results/21_e2e_gpt2-m2-smoke`
- **Area:** `scripts/e2e_gpt2.py`, `scripts/e2e_table.py`, `scripts/steps/21_e2e_gpt2.sh`, `scripts/native_ffn.py`
- **Decision:** Three configurations of transformers' GPT-2, one per process: stock (PyTorch's FFN), native FP32 and native INT8 (accurate recipe) FFNs, with attention, KV cache, layer norms, embeddings and LM head PyTorch in all three. Prompts are P = 32 and 256 tokens of the WikiText-2 test split from token 2000; each run is one prefill call and 64 greedy decode steps with the KV cache; 2 warm-ups and 5 timed runs per process, 3 processes per configuration with the order reversed on even repeats. Reported: prefill time, median and p95 time per generated token, the FFN's share of each (every block's MLP is wrapped in a timer in the same runs), and the whole-model speedup predicted from that share by Amdahl's law next to the measured one. Memory: bytes of FFN weights held, native workspace, other parameters, and the process's private memory after setup (RssAnon on Linux, the physical footprint on macOS). Quality: WikiText-2 perplexity over all 1024-token windows, in a separate process per configuration so the timing processes size the native workspace for the prompts only, and the greedy tokens compared with stock, with stock's gap between its two best logits at the first difference. Development findings that set this method: (1) transformers 5 maps the safetensors file, so stock's parameters were file-backed, partly non-resident and at unaligned addresses; every configuration now builds its native handles from the mapped tensors and then copies the remaining parameters into ordinary memory, so all three start alike. (2) macOS keeps freed tensor memory in the process, so the Mac process figure cannot show the FP32 FFN weights INT8 releases; on Linux `malloc_trim` returns it. (3) OpenBLAS is left out inside the model: its own thread pool made FP32 prefill 5x slower than the midterm kernel on the Mac (172 against 26 ms at P = 32). (4) INT8's first generated token at P = 256 differs from stock's because stock's three best candidates lie within 0.08 logits (gap between the first two 0.03; INT8's logits move by up to 1.5), so token agreement is reported with that gap and perplexity is the quality measure.
- **Alternatives:** `model.generate` (hides prefill and per-step times and adds sampling logic); timing the FFN in separate runs (the share would come from different runs than the total); peak memory via `ru_maxrss` (counts the mapped checkpoint and the short-lived copies during setup, not what the model holds); perplexity in the timing processes (workspace for 1024 tokens inflates their memory).
- **Trade-off accepted:** One machine for the end-to-end runs; batch size 1; PyTorch's attention and LM head are not optimised here, so they bound the whole-model speedup; the per-call cost of the Python wrapper and ctypes is inside the measured FFN time.
- **Source:** the user's request (2026-12-07): stock vs native FP32 vs native INT8 on GPT-2 small, prompt latency, median and p95 per-token time with the KV cache, peak memory with unused FP32 weights released, WikiText-2 perplexity, the FFN share and an Amdahl prediction; two prompt lengths, one machine, one table, one predicted-vs-measured plot. Method details are mine. Mac smoke: perplexity stock 24.5336, native FP32 24.5336, INT8 24.4977 (2 windows).
- **Measured (turin c2, 16 threads, 3 processes x 5 runs per configuration):** time per generated token 18.7 ms stock, 12.6-13.2 ms native FP32, 10.7-11.6 ms native INT8 (1.61-1.74x faster than stock, 1.14-1.18x than native FP32; p95 at most 4.5% above the median). Prompt: INT8 1.46-1.63x faster than stock; native FP32 0.94x stock at 256 tokens. The FFN is 39-40% of a stock decode step (PyTorch's own FFN takes 0.62 ms per layer for one token, native FP32 0.18) but only 16-17% of a native-FP32 step, which caps INT8's gain over native FP32 at 1.20x. Amdahl against measured: within 8% against native FP32, up to 13% low against stock, because the time outside the FFN was not fixed (11.3-11.5 ms per decode step with stock's FFN, 10.15-11.1 with the native ones; cause not measured). Memory: FFN weights 216.2 -> 54.7 MiB; process private memory 833 / 867 / 717 MiB after setup and 1058 / 1069 / 916 MiB after the runs (stock / FP32 / INT8); packing 139 ms. Perplexity over all 280 windows: 29.9508 stock and native FP32, 29.9821 INT8 (+0.10%; step 11's emulation 29.9859). Native FP32 generates stock's tokens exactly; INT8 departs at near-ties (stock's top-2 logit gap 0.01 and 0.03).

### D-71: Layer cycling (`ffn_bench --cycle`) and step 20
- **Date:** 2026-12-07
- **Status:** Measured on rome (c57, job 358332) and turin (c0, job 358333), 672 processes each, all exit 0 (`results/20_layer_cycle-{rome,turin}`); repeated on a second turin node (c2, job 358371, `results/20_layer_cycle-turin-c2`): every cycle+gap ratio within 4.3% of c0's
- **Area:** `src/bench_main.cpp`, `scripts/steps/20_layer_cycle.sh`, `scripts/cycle_compare.py`, `scripts/test_followup_tables.py`
- **Decision:** A model's decode step evicts each layer's weights by running the other layers, not by a flush. `ffn_bench --cycle=L` builds L independent copies of a layer's weights (FP32 runners read the copies, INT8 runners quantise and pack their own) and calls them in turn; every call is one sample. `--cycle-gap-mb=N` reads a separate N MB buffer per layer with all threads before each call, outside the timed region, standing in for the attention weights between two FFNs (9 MB for GPT-2 small, 16 MB for medium: one block's FP32 attention weights). `--cycle` with `--flush` is refused. The CSV gains `cycle_layers` and `cycle_gap_mb`. Step 20 times GPT-2 small (layer 6, L = 12) and medium (layer 12, L = 24), warm, cycled, cycled with the gap, and under the four eviction protocols of step 19, with step 19's configurations, in one job per machine; `cycle_compare.py` reports best FP32, best INT8 and their ratio per mode and names the protocol closest to cycle+gap.
- **Alternatives:** Timing the FFN inside PyTorch only (cannot separate kernels and placements, and step 19's protocols cannot be applied there); one weight copy with a flush between layers (that is step 19).
- **Trade-off accepted:** L copies of one layer instead of the model's L different layers (same sizes and access pattern; values do not affect timing); the gap buffer is read, not computed on.
- **Source:** the user's request (2026-12-07): a layer-cycling experiment comparing per-layer latencies with the four eviction protocols. Mac smoke (12 threads, small layer): FP32 / INT8 at M = 1 is 2.22x warm, 3.10x cycled, 2.98x cycled with the gap and 2.53x under `write:main`; at M = 256 all modes give 3.6-3.9x.
- **Measured (cycle+gap, best FP32 / best INT8; protocol ranges from the same job):** Rome: the protocols stand in well. FP32 cycled is within 0.88-1.11 of every protocol at every M; INT8 within 0.86-1.03 from M = 64 up, `read:local` closest from M = 32 up. Decode (M = 1) 4.74x medium (protocols 4.19-5.97x), 5.81x small (4.06-4.53x: part of the small model's INT8 and attention working set stays in the eight 16 MB L3s). M = 256: 1.58x and 1.59x. Turin: no protocol reproduces cycling. The 256 MB eviction leaves part of the weights cached (FP32 at M = 1 reads at 156-252 GB/s under the protocols, above the 180 GB/s ceiling of step 07, and at 121-137 GB/s cycled), which answers the open point of D-67. Decode 4.53x medium (protocols 1.76-3.83x) and 5.15x small (1.96-2.75x). From M = 64 up INT8 is 1.5-1.8x slower cycled than under any protocol (FP32 1.0-1.3x), all of it in the two matrix multiplies, and more than the extra weight bytes explain (cause not identified): M = 256 2.62x medium (protocols 3.73-4.10x), 2.46x small (3.35-3.49x). Without the attention-sized read, GPT-2 small's 12 INT8 FFNs (57 MB) fit or nearly fit in the aggregate L3 and the decode speedup is 23.8x (rome) and 10.0x (turin).
- **Conclusion:** For decode inside a model, INT8's advantage is 4.5-5.8x on both machines, at or above the 4x byte ratio; on turin this replaces the protocol-dependent 1.7-3.8x of step 19 as the figure that applies to a model. For prefill-sized M the protocols are right on rome and too optimistic on turin. The attention weights between two FFNs must be part of any cache-state model of a decode step.

### D-72: The native kernels inside GPT-2 come from step 20 on the same machine
- **Date:** 2026-12-07
- **Status:** Active
- **Area:** `scripts/pick_native_config.py`, `scripts/steps/21_e2e_gpt2.sh`, `scripts/e2e_table.py`, `scripts/native_ffn.py` (defaults), `scripts/test_followup_tables.py`
- **Decision:** The first native FP32 settings (`parallel_fp32` with column tiles at M = 1, the cold M = 1 winner of step 13 on turin) were the slowest of the five FP32 configurations when cycled on the Mac (0.87 ms per call against 0.39 ms for the midterm kernel). Native FP32 decode was then slower than stock, and the in-model INT8 / FP32 FFN ratio (7.2x) measured INT8 against a weak FP32 kernel. Step 21 now takes its kernels from step 20's cycle+gap mode on the same machine, at the same thread count: per side, the fastest configuration at M = 1 for decode and at the longest prompt for prefill (INT8's prefill path keeps the decode path's weight placement, because one packed copy serves both). OpenBLAS and interleaved pages are excluded (D-70; `numactl --interleave` would apply to the whole Python process). The isolated prediction in `e2e_table.py` uses the same kernels at each M, and the table says when the model ran others. Without step 20 results, the defaults are the midterm kernel (tile 32 at decode, 64 above) and `opt_int8` with column tiles. The self-test checks the kernels the run will use.
- **Measured (turin c2, step 21):** the picks from step 20 on the same node were `parallel_fp32` (auto) at decode and the midterm kernel (tile 64) above for FP32, `opt_int8` with column tiles at decode and auto above for INT8 (c0's picks except INT8's decode decomposition, a tie). The isolated prediction (step 20's FFN-only speedup with native FP32's in-model FFN share) came within 8% of the measured whole-model speedup over native FP32 (decode 1.16 / 1.15 against 1.18 / 1.14), although the FFN-only speedup inside the model was lower than isolated (3.2-3.5x against 5.3x at decode): each native call costs about 0.02 ms more in the model, which the small FFN share makes nearly irrelevant to the whole-model figure.
- **Alternatives:** Keep step 13's cold winners (a single cold call is not a decode step, D-71); pick by the best over all runnable configurations at every M (needs one path per prompt length).
- **Trade-off accepted:** Step 21 depends on step 20 having run on the same machine and thread count (the picker fails otherwise); P = 32 uses the kernel picked for the longest prompt. On rome (four NUMA nodes) the exclusion of interleaved pages costs FP32 decode about 1.4x (cycle+gap, small layer: 0.95 ms with the main thread's pages against 0.66 ms interleaved), so a rome run would have to interleave the whole process for all three configurations; on turin (one NUMA node) the runnable picks are within 3% of the overall best at M = 1.
- **Source:** found while checking the isolated prediction against the in-model one (2026-12-07). Mac smoke after the change (12 threads, `results/21_e2e_gpt2-m2-smoke`, re-run on mains power after the D-73 changes): native FP32 decode 1.27-1.29x faster than stock, prefill 1.08x (P = 32) and 0.88x (P = 256); INT8 1.78-1.85x faster than stock at decode and 1.84-1.89x at prefill; predicted from the isolated cycle+gap speedups against measured, relative to native FP32: decode 1.35 / 1.46 (P = 32) and 1.30 / 1.38 (P = 256), prefill 1.42 / 1.76 and 1.90 / 2.09. A run on battery power at 1% charge (throttled) gave stock decode 30-45 ms against 18-20 ms and was discarded.

### D-73: The library uses PyTorch's own OpenMP runtime on Linux too; the Python environment on ARC
- **Date:** 2026-12-07
- **Status:** Active; Mac checked in the step 21 smoke (library linked to PyTorch's `libomp` only; 46-47 OS threads with the native FFN against 48 for stock at 12 threads, so no second worker pool). ARC (turin c2, job 358450): the library is linked to PyTorch's `torch/lib/libgomp.so.1`, but the job's GCC module puts its own `lib64` on `LD_LIBRARY_PATH`, which the loader searches before PyTorch's directory, so PyTorch itself loads the module's `libgomp.so.1` (GCC 12.4), and the loader reuses that copy for the library and for OpenBLAS (one copy per file name). The binding check: all 13 OpenMP symbols of the library bind to `/opt/ohpc/pub/compiler/gcc/12.4.0/lib64/libgomp.so.1`; every process of all three configurations, stock included, maps that one runtime only and has 36 OS threads. One runtime serves the whole process, as intended, though it is the compiler's copy rather than PyTorch's bundled one
- **Area:** `Makefile` (link line of `make lib`), `scripts/steps/21_e2e_gpt2.sh`, `scripts/e2e_gpt2.py`, `scripts/e2e_table.py`, `scripts/arc/setup_python.sh`, `scripts/arc/job.sbatch`
- **Decision:** Settles D-69's open point. On Linux, as on macOS, the library links the OpenMP runtime that PyTorch's wheel carries (its own GNU `libgomp` in `torch/lib` or `torch.libs`; on ARC `torch/lib/libgomp.so.1`), so PyTorch's operators and the native FFN share one runtime and one thread pool. The library's link line now uses the base flags instead of the compile flags, because GCC's `-fopenmp` at link time adds the compiler's own `libgomp` whatever `LIB_OMP_LIBS` says; the default build is unchanged. Step 21 relinks the library every time and records its dependencies (`otool -L`, `readelf -d`). On Linux it then checks the binding: a Python process imports PyTorch and loads the library with `LD_BIND_NOW=1 LD_DEBUG=bindings`, and the step stops unless every `GOMP_*` / `omp_*` symbol of the library binds to one file. Each GPT-2 process records the OpenMP runtimes mapped into it and its OS thread count, and the table prints both. On ARC, `scripts/arc/setup_python.sh` (login node, once) creates `.venv` from `requirements.txt` with PyTorch from its CPU-only wheel index, on a standalone CPython 3.12.12 (the Mac's version) that `uv` installs into the shared home: the login node's `/usr/bin/python3.12` does not exist on the compute nodes (3.6-3.11 only), and the first step 21 attempt (job 358371) stopped at its first Python call for that reason. An existing `.venv` is re-pointed to that interpreter (`venv --upgrade` plus an explicit link, because `--upgrade` keeps a link whose target exists) and the script checks the link. It also downloads GPT-2 small and the WikiText-2 test split into the Hugging Face cache and logs the packages and file checksums to `results/slurm/python_setup.txt`. `job.sbatch` sets `HF_HUB_OFFLINE=1`, so compute nodes never download. Step 21 runs its picker and table with the venv's Python (ARC's `python3` is 3.6).
- **Alternatives:** Keep two runtimes, the compiler's `libgomp` for the library and PyTorch's copy for PyTorch: two pools of 16 workers on the same 16 cores, each spinning for a while after its own parallel regions while the other works, the kind of clash that made OpenBLAS's pool slow PyTorch's prefill 5x on the Mac (D-70). Preloading the system `libgomp` (the wheel's copy has another file name, so both would still load). `OMP_WAIT_POLICY=passive` (changes PyTorch's own timing, so stock would no longer be stock PyTorch).
- **Trade-off accepted:** Depends on the wheel's layout: no bundled `libgomp` means PyTorch uses the system one, which the default link then shares; more than one stops the step. OpenBLAS stays linked into the library for the benchmark variant and pulls its own OpenMP runtime into the process on the Mac (Homebrew's `libgomp`; the model never calls OpenBLAS, so that runtime starts no threads); on ARC it shares the one runtime (see Status). Stock PyTorch on ARC runs on the module's `libgomp` rather than its bundled copy, because of the module's library path; all three configurations do the same.
- **Source:** D-69's open point, settled before the first ARC build of the library (2026-12-07); the user approved the Python environment and downloads on ARC and the run on turin (2026-12-07).

### D-74: The report in ACM two-column format, built from the Markdown sections; steps 20 and 21 in the report
- **Date:** 2026-12-07
- **Status:** Active; `report/report_acm.pdf` (20 pages) compiles with no undefined reference and no overfull line
- **Area:** `scripts/build_report_acm.py`, `report/references.bib`, `report/0?_*.md`, `report/acm/` (generated), `report/acm.zip` (generated), `scripts/make_figures.py` (fig7), `scripts/e2e_table.py` (shared `load` / `predictions`)
- **Decision:** The course requires ACM Conference Format, two columns, from the Overleaf acmart template. The Markdown sections stay the single source, and `scripts/build_report_acm.py` converts them to `\documentclass[sigconf]{acmart}`: headings to numbered sections (checked against the Markdown numbers), the abstract to the abstract environment, tables to booktabs floats with the caption above (one column when the plain text fits, else `table*`; long text columns wrap with `tabularx`), figures to `figure*` with the PDF versions, "Table / Figure / Section N" to `\ref`, `[@key]` to `\cite`, ranges to en dashes, `4.5x` to a times sign. It runs `build_report.py`'s checks first and stops on an undefined reference after compiling. The front matter has no ACM copyright block, DOI, ISBN or reference box (`\setcopyright{none}`, `printacmref=false`), page numbers on, the course as the venue, authors with NC State affiliation and `<unity id>@ncsu.edu` addresses, CCS concepts and keywords. References move to `report/references.bib` (same keys as `references.md`, checked); undated sources carry `year = {n.d}` because the ACM style's own `[n.d.]` label breaks natbib's `\bibitem` and left two citations undefined. Output: `report/acm/` (main.tex, references.bib, figures) and `report/acm.zip` for Overleaf's "Upload Project", compiled locally with Tectonic to `report/report_acm.pdf`. The report has no appendix: the user asked to remove Appendix A, the list of decisions cited (both builds; the introduction now points to `decisions.md` in the submitted code archive, and the builds still stop on a D-nn with no entry). House style (user, 2026-12-07): the report is written for the TA and the professor in plain, short sentences and contains no semicolons anywhere the reader sees. `build_report.py` fails on any semicolon in the assembled text (citation lists are numbered first, so `[@a; @b]` in the source is allowed). The figure labels in `make_figures.py` follow the same rule, and the ACM preamble redefines acmart's `\ccsdesc@parse` so the CCS concepts are joined by commas. Undated references carry `year = {n.d}`, and the style adds the final period. The build reports overfull boxes from the last TeX pass only (the first pass has no bibliography). Steps 20 and 21 enter the report as Sections 4.7 and 4.8 (Tables 4.7, 4.8, Figure 7), Section 3.8 (calling the kernels from PyTorch; Correctness and Known limitations become 3.9 and 3.10), and revisions of the abstract, contributions, 2.3-2.4, 4.1, 5, 6 and 7.
- **Revision after a review (2026-12-07):** five claims narrowed to what the data show. (1) Layer cycling is described as a benchmark (copies of one middle layer, an attention-sized read without attention), not as a measurement inside GPT-2. The abstract, 4.1, 4.7, 5 and 6 now give three numbers for the same FFN on turin: 5.3x cycle+gap, 3.2-3.5x inside GPT-2 small, 1.14-1.18x for the whole model against the native FP32 FFN. Cache lines surviving turin's flush are an inference from timings (no counters). (2) Regime 3 (M = 8-64) follows the recorded roofline: rome's INT8 is compute-bound from M = 8, rome's FP32 from M = 32 and turin from M = 64. Cold calls reach 12-55% of their roof, and the time split was not measured. (3) Tiles get their own effect (1.8-2.9x with the placement fixed) apart from the combined 2.8-3.9x, and the two rows without tiles join Table 4.3 (D-60, Correction 2). (4) The end-to-end repeatability uses the three process medians (up to 7.7% apart), not the within-process p95. Native FP32 against stock at P = 256 overlaps between processes. (5) "Any CPU" and "no speed cost" became the tested scope and the median with its spread. Section 5.4's "1.6-3.8x" had no source and is now the measured 1.7-3.8x.
- **Alternatives:** Write the LaTeX by hand once (two copies of every number to keep in step); pandoc (not installed; its LaTeX does not follow acmart's float and caption conventions without a custom template); a TeX Live install for one document (several GB; Tectonic fetches only the packages used).
- **Trade-off accepted:** ACM numbers tables 1, 2, ... while the Markdown and the results notes say "Table 4.2"; inside the PDF every reference follows LaTeX's numbers, and Table 7.4's "Section" column lists section numbers, which are the same in both. Wide figures and tables float to the top of a page (`figure*` / `table*`), sometimes a page after their first mention. The figures keep their in-figure titles. The e-mail addresses are inferred from the unity IDs the user gave for the author line.
- **Source:** the user's request (2026-12-07): add the step 20 and 21 results to the report, prepared in ACM Conference Format, two columns, with the Overleaf acmart template; then remove Appendix A, then write it "in a human way" with "absolutely no semicolons" for the TA and the professor (user, 2026-12-07). Converter, layout rules and front matter are mine.
