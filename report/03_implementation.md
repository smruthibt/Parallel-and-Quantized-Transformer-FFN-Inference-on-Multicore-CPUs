# 3. Implementation

This section describes the code behind the measurements in Section 4. It is about 3,750 lines of C++17 with
OpenMP, built with a plain Makefile (D-02). We first define what is computed. Then we explain how it is
quantised, packed, multiplied and parallelised, and finally how we check it.

## 3.1 What is computed, and the variants compared

A GPT-2 feed-forward block computes `Y = GELU(X W1 + b1) W2 + b2`. Here `X` has shape `M x d_model`, `W1` is
`d_model x d_ff` and `W2` is `d_ff x d_model`. `M` is the number of tokens in the call. It is 1 for decode and
goes up to 256 for prefill in our runs. We use the FFN shapes of GPT-2 small (768 x 3072, layer 6) and GPT-2
medium (1024 x 4096, layer 12). The weights and inputs are real. We exported them from the PyTorch models,
together with the FFN inputs and outputs of a forward pass over a fixed text (D-18).

Seven variants run the same block (D-04, D-23):

| Variant | What it is |
|---|---|
| `serial_fp32`, `parallel_fp32` | one i-k-j loop template, FP32 |
| `serial_int8`, `parallel_int8` | the *same* loop template on int8 with int32 accumulation |
| `midterm_fp32` | the course midterm's tiled, SIMD, OpenMP GEMM adapted to FFN shapes |
| `openblas` | `cblas_sgemm` from OpenBLAS 0.3.21 |
| `opt_int8` | packed weights, register-blocked SIMD micro-kernels, fused epilogue |

The two pairs that share a loop template act as a control. Comparing `parallel_fp32` with `parallel_int8` shows
the effect of the data type alone, without any optimisation. The real comparison is `opt_int8` against
`midterm_fp32` and OpenBLAS. We do not redo the FP32 optimisation. The midterm kernel and OpenBLAS are the FP32
baselines (D-01).

## 3.2 Quantisation

**Weights** are quantised once and symmetrically to int8 values in [-127, 127] (D-08). They use either one scale
per output column (per-channel) or one scale for the whole tensor: `q = clamp(round(w / s), -127, 127)`. We leave
the value -128 unused because the x86 sign trick (Section 3.4) cannot negate it.

**Activations** are quantised dynamically from each input's own range, inside the timed path (D-07). There are
two options:

- Symmetric: `s = max|x| / 127` and `q = clamp(round(x / s), -127, 127)`.
- Asymmetric: `s = (max(x, 0) - min(x, 0)) / 255` and `q = clamp(round(x / s) + z, -128, 127)`. The zero point
  `z` makes 0 exactly representable [@jacob2018] (D-10).

The scale is either per tensor or per token. A GEMM then produces exact int32 sums, and an epilogue converts
them back:

```
out[i, j] = act( s_x[i] * s_w[j] * ( acc[i, j] - z_x[i] * colsum[j] ) + bias[j] )
```

Here `colsum[j]` is the sum over k of the quantised weights in column j. It is computed once, together with the
weights. For symmetric activations `z_x = 0`. The hidden activation `H = GELU(...)` is requantised before the
second GEMM. One FFN call therefore has two quantisations, two integer GEMMs and two epilogues. Quantising,
dequantising and requantising the activations is part of every INT8 timing. The one-time quantisation and
packing of the weights is reported separately as `prep_ms`.

We use two recipes in the evaluation. The *default* recipe uses per-channel weights and symmetric per-tensor
activations. The first rounds of timing used it. The *accurate* recipe uses per-channel weights and asymmetric
per-token activations. Section 4.6 shows why their quality differs, and step 13 shows that they run at the same
speed.

## 3.3 Weight layout and packing

The FP32 and basic INT8 kernels keep the weights as exported, in `[K, N]` row-major order (D-03). The optimised
INT8 kernels use a repacked copy, made once, just as high-performance GEMMs pack their operands [@goto2008]. The
reason is that SIMD dot-product instructions sum along `K` in groups of 4 or 8 bytes. In the `[K, N]` layout
that would need gathers (D-11). `K` is padded with zeros to a multiple of 32, and `N` to the kernel's column
block. The activations are stored with the same padded `K`. There are two packed layouts:

- **Dot layout**, used by the scalar kernel, NEON SDOT/SMMLA and the first x86 kernel. It stores `B^T`, so the `K`
  weights of each output column are contiguous. A kernel computes dot products and sums them horizontally at
  the end.
- **Broadcast layout**, used by the redesigned x86 kernels (D-46). The weights are cut into panels of `NR`
  columns. Inside a panel, for every group of four `k` values (a "k-quad"), the four bytes of each column sit
  next to each other: `panel[k/4][column][k%4]`. One vector load then holds `vector_bytes / 4` columns, with four
  `k` values each.

## 3.4 INT8 micro-kernels

Each micro-kernel computes an `MR x NR` block of int32 accumulators over the whole padded `K`, while the block
stays in registers. Table 3.1 lists the kernels with the x86 [@intelsdm] and Arm [@armarm] instructions they use.

| Kernel | Block | Instruction | Layout |
|---|---|---|---|
| `scalar` | 4x4 | compiler-vectorised dot product | dot |
| `neon_dot` | 4x4 | SDOT (`vdotq_s32`) | dot |
| `neon_i8mm` | 4x8 | SMMLA (`vmmlaq_s32`) | dot, row pairs interleaved |
| `x86` (first kernel) | 2x4 | `vpmaddubsw`+`vpmaddwd`, or 256-bit `vpdpbusd` | dot |
| `x86_avx2` | 4x16 | `vpmaddubsw`+`vpmaddwd` | broadcast |
| `x86_vnni256` | 4x32 | 256-bit `vpdpbusd` | broadcast |
| `x86_vnni512` | 4x64 | 512-bit `vpdpbusd` | broadcast |

*Table 3.1: The optimised INT8 kernels. `--kernel=auto` picks the widest one the build supports.*

**Signed times signed on x86.** The x86 multiply-accumulate instructions multiply an *unsigned* byte by a
*signed* byte. Our first kernels and `x86_avx2` form the signed product as `|a| * (b * sign(a))`. This is exact.
Because `|a| <= 128` and `|b| <= 127`, every `vpmaddubsw` pair sum is at most 32512, which is below the int16
saturation limit (D-13). The VNNI kernels use a cheaper route (D-46). They shift the activations to unsigned
values with `a + 128 = a XOR 0x80`, applied to the broadcast 32-bit word. This works because

```
sum_k (a_k + 128) b_k  =  sum_k a_k b_k  +  128 * sum_k b_k
```

The packer stores `comp[j] = 128 * sum_k b[k, j]`, and the kernel subtracts it once per tile. This is exact in
int32 for `K < 66,000`. It also removes the per-row `abs` and per-pair `sign` instructions of the sign trick.
`vpdpbusd` accumulates directly in int32, without an int16 intermediate, so the shift cannot saturate. On AVX2 it
would saturate, which is why `x86_avx2` keeps the sign trick.

**One kernel instance per row count.** Each broadcast kernel is a template over the number of rows,
`R = 1..4`. At M = 1 it does one row of work. A fixed 4-row kernel would instead process three rows of zero
padding. For `R = 1` and `R = 2` the accumulators are replicated four and two times. This keeps at least 16 and
8 independent dependency chains in flight. Section 4.2 measures what each of these steps gains.

## 3.5 Fused epilogue and vectorised GELU

The epilogue (dequantise, add the bias, apply GELU) runs on each micro-tile while it is still in registers. No
`M x N` int32 buffer is written and read back (D-15). The fused path and the separate pass call the same per-row
routine, so they give identical results. The option `--no-fuse` switches to the separate pass for the ablation
in Section 4.5.

GPT-2 uses the tanh form of GELU [@hendrycks2016], `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. Before we
changed it, the scalar library `tanh` was the largest cost at large `M`. It took about 70% of the first GEMM's
time inside `opt_int8` at M = 256 on one Zen 5 core. We now evaluate the function through the exact identity
`0.5 (1 + tanh u) = 1 / (1 + exp(-2u))`. It uses a Cephes-style [@moshier1989] `expf`, which is a polynomial plus
an exponent built directly in the bit pattern, and one division. This version vectorises (D-45). Every
multiply-add is an explicit `fma`, so the vector body and the scalar remainder round identically. The relative
error against FP64 is at most about 1e-6 for `x >= -3`. The scans for the activation range use integer max and
min on the float bit patterns. This is exact and vectorises without `-ffast-math`. All variants use this code,
so it does not favour FP32 or INT8.

## 3.6 Parallel decomposition

All threading uses OpenMP [@openmp]. The output `C[M, N]` is cut into `tm x tn` tiles, and a `collapse(2)` loop
hands them out (D-06, D-27). There are three decompositions:

- `rows`: one full-width block of rows per thread. This gives no speedup at M = 1.
- `tiles`: fine 2-D tiles, at most 16 rows tall and 512 columns wide, and at least four per thread.
- `auto` (the default): first blocks of rows, at most one per thread, and then just enough column blocks to make
  the tile count a multiple of the thread count.

The schedule is `static` unless `OMP_SCHEDULE` is set. Because `auto` splits rows first, at moderate `M` several
threads share one column block of the weights and each reads it separately. Section 4.4 shows that, on a
machine with several NUMA nodes and cold weights, this costs more than the arithmetic. It also shows that
`tiles` reduces it. At M = 8 each column block then has one reader, and at M = 32 it has two.

The element-wise stages (bias and GELU, quantise, dequantise) use `collapse(2)` over rows and 256-column chunks.
This way M = 1 still runs in parallel. These stages only start threads above 8192 elements. That is about the
break-even point for the measured fork/join cost of 2.7 us (turin) to 4.3 us (rome) at 16 threads (D-17).

The option `--place=block` (D-60) makes each thread first-touch the column block of packed weights it will
later read. Linux then places those pages on that thread's NUMA node [@kleen2005]. The packed bytes are the same,
and only the page placement changes. Section 4.4 shows that this helps only partly.

## 3.7 FP32 baselines

`midterm_fp32` is the course midterm's `gemm_simd.c`, adapted to a rectangular `M x K x N` with `M` down to 1
(D-23). It uses `tile^3` blocking, OpenMP over 2-D tiles of `C`, and a 4x16 FMA micro-kernel. We made three
changes. We added separate leading dimensions. We zero each `C` tile before its `k` loop, because the FFN needs
`C = A B` rather than `C += A B` (D-32). And we wrote a NEON port for the Apple machine (D-31). On x86 the
midterm's intrinsics run as written.

The tile size is a parameter. The midterm's own choice for rome (256) turns out to be the worst one for FFN
shapes, so the baseline always uses the best tile from a sweep (D-33, D-51). OpenBLAS comes from the system
module on ARC (D-38). Both baselines get the same tuning effort as `opt_int8`. The parallel variants also run
with the `tiles` decomposition and, on the NUMA machine, with interleaved pages (Section 4.1, step 13). This
makes sure the reported speedups do not come from a weak FP32 opponent.

## 3.8 Calling the kernels from PyTorch

To run our kernels inside GPT-2 (Section 4.8), we wrap one FFN layer in a plain C interface
(`include/ffn_capi.h`). It provides `ffn_create`, `ffn_run` and `ffn_destroy`, plus queries for sizes,
preparation time and the configuration. `make lib` builds it as a shared library from position-independent
copies of the library objects. The benchmark executables therefore keep exactly the flags they were measured
with (D-69). Python calls the library through `ctypes` (`scripts/native_ffn.py`). A small module replaces the MLP
of each GPT-2 block. Attention, layer norms, embeddings and the LM head remain PyTorch's own.

- **One handle per layer.** A handle copies the layer's FP32 weights. It takes its settings from one text
  string: variant, decomposition, tile size, quantisation recipe, weight placement and kernel. It can hold two
  paths, one for decode-sized calls and one for prompts, because the fastest kernel is different for each. INT8
  packs the weights once and serves both paths from the packed copy. It then frees its FP32 copy, because the
  packed path never reads it. PyTorch's own copy of the FFN weights is released once the handles exist.
- **Process-wide settings.** The benchmark code keeps the decomposition, the midterm tile size and the weight
  placement in global variables. Each handle therefore stores its own values and sets them before every call.
  As a result, a handle is not safe to call from two threads at once. A model never does that.
- **One OpenMP runtime.** PyTorch's package ships its own OpenMP runtime (`libomp` on macOS, GNU `libgomp` on
  Linux). Our library links to that copy instead of the compiler's. PyTorch's operators and our FFN then share
  one thread pool [@openmp]. With two runtimes, two pools of 16 spinning workers would compete for the same 16
  cores. On macOS a second copy even aborts the process. GCC's `-fopenmp` adds the compiler's own `libgomp` at
  link time, whatever else is named. We therefore link the library without that flag (D-73). Step 21 checks the
  result. It traces the dynamic loader's symbol bindings, and every OpenMP symbol of our library must bind to
  one file. Each GPT-2 process also records the OpenMP runtimes it has loaded and its thread count.
- **Agreement with PyTorch.** `native_ffn.py --check` runs layer 6 of GPT-2 small at M = 1, 8 and 256 with the
  configurations the model will use. It compares our FP32 FFN with PyTorch's MLP, with a tolerance of 1e-5
  relative L2. Only the GELU formula differs between the two. It compares our INT8 FFN with the INT8 emulation
  of step 11, with a tolerance of 5e-4. On turin the errors are 4.9e-7 to 1.5e-6 for FP32 and 3.6e-9 to 6.6e-8
  for INT8 [step 21].

## 3.9 Correctness

The tests (`ffn_test`) demand exact results wherever the arithmetic is exact (D-24):

- Every INT8 GEMM matches an int64 reference bit for bit. This covers the basic GEMM, every packed kernel,
  every decomposition, and thread counts of 1, 2, 3, 4, 7 and all cores. The test shapes include odd sizes,
  padding and several 64-column panels.
- The INT8 FFN output is bit-identical across kernels, fused and separate epilogues, and thread counts.
- Parallel FP32 is bit-identical to serial FP32. The midterm kernel is also bit-identical to it for several tile
  sizes. This relies on explicit FMA contraction (D-05).
- The vectorised GELU equals the scalar one bit for bit and agrees with FP64 to the error given above.
- Block-placed packing writes the same bytes as the default packing (D-60).
- The FFNs agree with a PyTorch reference on real GPT-2 layer data. FP32 is within 6e-7 relative L2, and INT8
  is within the quantisation error of the chosen recipe.

On the ARC machines the final code passes with no compiler warnings. It runs 4366 checks on the VNNI machine and
3022 on the AVX2 machine [`results/00_build_and_tests-flush-placement-*`]. To test both x86 dot-product paths on
one machine, we also build and test the VNNI machine with VNNI disabled (D-37, 3022 checks).

Script checks cover the measurement options and the tables. `scripts/test_bench_cli.py` runs both eviction modes
and, on Linux, both controlled eviction buffers. It checks that they leave the numerical results unchanged, and
that the benchmark never appends to a CSV with an older set of columns. `scripts/test_followup_tables.py` checks
that the follow-up tables refuse missing or duplicate measurements and never mix different protocols. The
end-to-end table refuses to run without the stock baseline. It also refuses unequal numbers of processes per
configuration, and runs that differ in prompts, model or thread count.

## 3.10 Known limitations of the implementation

- The `auto` kernel picks SDOT on the M2 Pro, where a paired re-check measured it to be faster (D-64, step 16).
  Other ARM CPUs keep the order based on the instruction set, with SMMLA first. We did not measure them.
- Only the packed weights are NUMA-aware. The FP32 and basic INT8 weights stay in `[K, N]` order, where a thread's
  column block is smaller than a page. They rely on `numactl --interleave` instead (D-60).
- Attention, layer norms and the LM head stay in FP32, and only the FFN is quantised. Inside GPT-2 these parts
  run as PyTorch's own operators, which we did not tune.
- Inside the model the FFN runs on first-touch pages, because `numactl --interleave` would apply to the whole
  Python process. OpenBLAS is left out there. Its own thread pool made PyTorch's prefill five times slower on the
  Mac (D-70).
