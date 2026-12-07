# 3. Implementation

> Draft of report section 3 (see `outline.md`). References "D-nn" point to entries of `decisions.md`, which
> records every design choice with its alternatives and source; replace them with report references or
> footnotes as the format requires. Numbers marked [check] must be re-verified against `results/` when the
> report is finalised.

This section describes the code that the measurements in Section 4 come from: about 3,600 lines of C++17
with OpenMP, built with a plain Makefile (D-02). It first fixes what is computed, then how it is quantised,
packed, multiplied and parallelised, and finally how the code is checked.

## 3.1 What is computed, and the variants compared

A GPT-2 feed-forward block computes `Y = GELU(X W1 + b1) W2 + b2` with `X` of shape `M x d_model`,
`W1` of `d_model x d_ff` and `W2` of `d_ff x d_model`. `M` is the number of tokens in the call: 1 for decode,
up to 256 here for prefill. We use the FFN shapes of GPT-2 small (768 x 3072, layer 6) and GPT-2 medium
(1024 x 4096, layer 12). The weights and the inputs are real: they are exported from the PyTorch models
together with the FFN inputs and outputs of a forward pass over a fixed text (D-18).

Seven variants run the same block (D-04, D-23):

| Variant | What it is |
|---|---|
| `serial_fp32`, `parallel_fp32` | one i-k-j loop template, FP32 |
| `serial_int8`, `parallel_int8` | the *same* loop template on int8 with int32 accumulation |
| `midterm_fp32` | the course midterm's tiled, SIMD, OpenMP GEMM adapted to FFN shapes |
| `openblas` | `cblas_sgemm` from OpenBLAS 0.3.21 |
| `opt_int8` | packed weights, register-blocked SIMD micro-kernels, fused epilogue |

The two pairs that share a loop template form a control: comparing `parallel_fp32` with `parallel_int8`
isolates the effect of the data type from the effect of optimisation. The optimised comparison is
`midterm_fp32` and OpenBLAS against `opt_int8`. FP32 optimisation is not re-derived: the midterm kernel and
OpenBLAS are the FP32 baselines (D-01).

## 3.2 Quantisation

**Weights** are quantised once, symmetrically, to int8 in [-127, 127] (D-08), with one scale per output
column (per-channel) or one for the whole tensor: `q = clamp(round(w / s), -127, 127)`. The value -128 is
left unused because the x86 sign trick (Section 3.4) cannot negate it.

**Activations** are quantised dynamically, from each input's own range, inside the timed path (D-07):

- symmetric: `s = max|x| / 127`, `q = clamp(round(x / s), -127, 127)`;
- asymmetric: `s = (max(x, 0) - min(x, 0)) / 255`, `q = clamp(round(x / s) + z, -128, 127)`, so that 0 is
  exactly representable (D-10).

The scale is per tensor or per token. A GEMM then produces exact int32 sums, and an epilogue converts them
back:

```
out[i, j] = act( s_x[i] * s_w[j] * ( acc[i, j] - z_x[i] * colsum[j] ) + bias[j] )
```

where `colsum[j]` is the sum over k of the quantised weights in column j (precomputed with the weights) and
`z_x = 0` for symmetric activations. The hidden activation `H = GELU(...)` is requantised before the second
GEMM, so one FFN call has two quantisations, two integer GEMMs and two epilogues. The cost of quantising
activations, dequantising and requantising is part of every INT8 timing; the one-time weight quantisation and
packing is reported separately as `prep_ms`.

Two recipes are used in the evaluation: the *default* (per-channel weights, symmetric per-tensor
activations), which the first rounds of timing used, and the *accurate* recipe (per-channel weights,
asymmetric per-token activations). Section 4.6 shows why they differ in quality; step 13 shows they run at
the same speed.

## 3.3 Weight layout and packing

The FP32 and basic-INT8 kernels keep the weights as exported, `[K, N]` row-major (D-03). The optimised INT8
kernels use a one-time repacked copy, because SIMD dot-product instructions reduce along `K` in groups of
4 or 8 bytes, and in `[K, N]` that would need gathers (D-11). `K` is padded to a multiple of 32 and `N` to the
kernel's column block, with zeros; activations are stored with the same padded `K`. Two packed layouts exist:

- **dot layout** (scalar, NEON SDOT/SMMLA, the first x86 kernel): `B^T`, i.e. each output column's `K`
  weights contiguous, so a kernel computes dot products and reduces horizontally at the end;
- **broadcast layout** (the redesigned x86 kernels, D-46): column panels of `NR` columns, and inside a panel,
  for every group of four `k` ("k-quad") the four bytes of each column adjacent: `panel[k/4][column][k%4]`.
  One vector load then holds `vector_bytes / 4` columns times four `k` values.

## 3.4 INT8 micro-kernels

Each micro-kernel computes an `MR x NR` block of int32 accumulators over the whole padded `K` while the
block stays in registers. Table 3.1 lists them.

| Kernel | Block | Instruction | Layout |
|---|---|---|---|
| `scalar` | 4x4 | compiler-vectorised dot product | dot |
| `neon_dot` | 4x4 | SDOT (`vdotq_s32`) | dot |
| `neon_i8mm` | 4x8 | SMMLA (`vmmlaq_s32`) | dot, row pairs interleaved |
| `x86` (first kernel) | 2x4 | `vpmaddubsw`+`vpmaddwd`, or 256-bit `vpdpbusd` | dot |
| `x86_avx2` | 4x16 | `vpmaddubsw`+`vpmaddwd` | broadcast |
| `x86_vnni256` | 4x32 | 256-bit `vpdpbusd` | broadcast |
| `x86_vnni512` | 4x64 | 512-bit `vpdpbusd` | broadcast |

*Table 3.1: the optimised INT8 kernels; `--kernel=auto` picks the widest one the build supports.*

**Signed times signed on x86.** The x86 multiply-accumulate instructions multiply an *unsigned* byte by a
*signed* byte. The first kernels and `x86_avx2` form the signed product as `|a| * (b * sign(a))`, which is
exact because `|a| <= 128` and `|b| <= 127` keep every `vpmaddubsw` pair sum at most 32512, below the int16
saturation limit (D-13). The VNNI kernels use a cheaper route (D-46): the activations are shifted to
unsigned, `a + 128 = a XOR 0x80`, applied to the broadcast 32-bit word, and since

```
sum_k (a_k + 128) b_k  =  sum_k a_k b_k  +  128 * sum_k b_k
```

the packer stores `comp[j] = 128 * sum_k b[k, j]` and the kernel subtracts it once per tile. This is exact in
int32 for `K < 66,000` and removes the per-row `abs` and per-pair `sign` instructions of the sign trick.
`vpdpbusd` accumulates in int32
without the int16 intermediate, so the shift does not saturate (it would on AVX2, which is why `x86_avx2`
keeps the sign trick).

**One kernel instance per row count.** Each broadcast kernel is a template over the number of rows `R = 1..4`.
At M = 1 only one row of work is done instead of feeding three zero-padding rows as a fixed 4-row kernel
would; for `R = 1` and `R = 2` the accumulators are replicated four and two times so that at least 16 and 8
independent dependency chains are in flight. Section 4.2 measures what each of these steps buys.

## 3.5 Fused epilogue and vectorised GELU

The epilogue (dequantise, bias, GELU) runs on each micro-tile while it is still in registers, so no `M x N`
int32 buffer is written and read back (D-15). It is shared code: the fused path and the separate pass call the
same per-row routine, so they produce identical results, and `--no-fuse` switches to the separate pass for the
ablation of Section 4.5.

GPT-2 uses the tanh form of GELU, `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. A scalar library `tanh`
was the dominant cost at large `M` (about 70% of the first GEMM's time inside `opt_int8` at M = 256 on one
Zen 5 core, before the change), so the function is evaluated through the exact identity
`0.5 (1 + tanh u) = 1 / (1 + exp(-2u))` with a Cephes-style `expf` (polynomial plus an exponent built in the
bit pattern) and one division, which vectorises (D-45). Every multiply-add is an explicit `fma`, so the vector
body and the scalar remainder round identically. The relative error against FP64 is at most about 1e-6 for
`x >= -3`. The activation-range scans use integer max and min on the float bit patterns, which is exact and
vectorises without `-ffast-math`. All variants use this code, so the FP32 and INT8 comparisons are not skewed
by it.

## 3.6 Parallel decomposition

All threading is OpenMP. The output `C[M, N]` is cut into `tm x tn` tiles that a `collapse(2)` loop
distributes (D-06, D-27). Three decompositions are selectable:

- `rows`: one full-width row block per thread (no speedup at M = 1);
- `tiles`: fine 2-D tiles, at least four per thread and at most 512 columns wide;
- `auto` (default): row blocks first, at most one per thread, then just enough column blocks that the tile
  count is a multiple of the thread count.

The schedule is `static` unless `OMP_SCHEDULE` is set. Because `auto` splits rows first, at moderate `M` several
threads share one column block of the weights and read it separately; Section 4.4 shows that on a machine
with several NUMA nodes and cold weights this costs more than the arithmetic, and that `tiles` fixes it.
The element-wise stages (bias/GELU, quantise, dequantise) use `collapse(2)` over rows and 256-column chunks so
that M = 1 still parallelises, and fork threads only above 8192 elements, about the break-even against the
measured fork/join cost of 2.7 us (turin) to 4.3 us (rome) at 16 threads (D-17).

Optionally (`--place=block`, D-60) the packed weights are first-touched by the thread that later reads each
column block, so that Linux places those pages on that thread's NUMA node; the packed bytes are identical, only
page placement changes. Section 4.4 reports that it helps only partly.

## 3.7 FP32 baselines

`midterm_fp32` is the course midterm's `gemm_simd.c` adapted to rectangular `M x K x N` with `M` down to 1
(D-23): `tile^3` blocking, OpenMP over 2-D tiles of `C`, a 4x16 FMA micro-kernel. The changes are separate
leading dimensions, zeroing each `C` tile before its `k` loop (the FFN needs `C = A B`, not `C += A B`,
D-32), and a NEON port for the Apple machine (D-31); on x86 the midterm intrinsics run as written. Its tile
size is a parameter: the midterm's own choice for Rome (256) turns out to be the worst for FFN shapes, so the
baseline is always the best tile of a sweep (D-33, D-51). OpenBLAS is built on ARC from the system module
(D-38). Both baselines are given the same tuning effort as `opt_int8`: parallel variants are also run with
the `tiles` decomposition and, on the NUMA machine, with interleaved pages (Section 4.1, step 13), so that the
reported speedups do not come from a weak FP32 opponent.

## 3.8 Correctness

The tests (`ffn_test`) are exact where the arithmetic is exact (D-24):

- every INT8 GEMM (basic, every packed kernel, every decomposition, thread counts 1, 2, 3, 4, 7 and all
  cores) equals an int64 reference bit for bit, on shapes that include odd sizes, padding, and several
  64-column panels;
- the INT8 FFN output is bit-identical across kernels, fused and unfused epilogue, and thread counts;
- parallel FP32 is bit-identical to serial FP32, and the midterm kernel is bit-identical to it for several
  tile sizes (this depends on explicit FMA contraction, D-05);
- vectorised GELU equals the scalar one bitwise and agrees with FP64 to the error above;
- block-placed packing writes the same bytes as default packing (D-60);
- the FFNs agree with a PyTorch reference on real GPT-2 layer data (FP32 within 6e-7 relative L2; INT8
  within the quantisation error of the chosen recipe).

On the ARC machines the final code passes with no compiler warnings: 4366 checks on the VNNI machine and
3022 on the AVX2 machine [`results/00_build_and_tests-flush-placement-*`]. To test both x86 dot-product paths
on one machine, the VNNI machine is also built and tested with VNNI disabled (D-37; 3022 checks). Two script
checks cover the benchmark's measurement options: `scripts/test_bench_cli.py` runs both eviction modes (and,
on Linux, both controlled eviction buffers), checks that they leave the numerical results unchanged and that
a CSV with an older column set is never appended to; `scripts/test_followup_tables.py` checks that the
follow-up tables refuse missing or duplicate measurements and never pool different protocols.

## 3.9 Known limitations of the implementation

- The `auto` kernel picks SDOT on the M2 Pro, where a paired re-check measured it faster (D-64, step 16).
  Other ARM CPUs keep the ISA order (SMMLA first), which was not measured on them.
- Packed weights are the only NUMA-aware part: the FP32 and basic-INT8 weights stay `[K, N]`, where a thread's
  column block is smaller than a page, so they rely on `numactl --interleave` (D-60).
- Attention, layer norms and the LM head stay FP32; only the FFN is quantised.
