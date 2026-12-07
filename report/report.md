# Parallel and Quantized Transformer FFN Inference on Multicore CPUs

<div class="byline">

**Smruthi Bangalore Thandava Murthy (sbangal6) and Vineeta Vishwas Bhujle (vbhujle)**

CSC 548 Parallel Systems, Fall 2026, NC State University

</div>

## Abstract

We compare INT8 and FP32 inference for the feed-forward block (FFN) of GPT-2 on multicore CPUs. The work builds
on the FP32 matrix multiplication from the course midterm. We use two 16-core AMD machines that differ in
their INT8 instructions: Zen 2 with AVX2 and Zen 5 with AVX-512 VNNI. For calls from 1 token (decode) up to
256 tokens (prefill), we ask which hardware limit INT8 relieves.

Decode is limited by memory bandwidth. Benchmarks that flush the cache before every call give INT8 3.4-6.0
times on Zen 2. On Zen 5 they give only 1.7-3.8 times, depending on the flush method and the node. Some of those
Zen 5 timings are faster than the measured DRAM bandwidth allows, which suggests that part of the weights
survives the flush. A second benchmark calls copies of one layer in turn and reads an attention-sized buffer
between calls. It gives 4.5-5.8 times on both machines, at or above the ratio of the bytes moved. Prefill is limited by arithmetic, and there the gain depends on the instruction set. With VNNI-512, INT8 is
3.4-4.3 times faster for one layer and 2.5-2.6 times faster with the layers cycled. With AVX2, where INT8 and
FP32 multiply-adds run at the same rate, it is 1.6-1.9 times faster.

Three changes were needed to reach these numbers. We redesigned the INT8 kernels, which gave up to 3.2 times
over a first kernel. We split the weights into column tiles, so that fewer threads read the same
weights. On Zen 2 with cold weights at 8-32 tokens, the tiles alone gave 1.8-2.9 times, and together with
NUMA-aware page placement 2.8-3.9 times. And we gave FP32 a fair, NUMA-aware baseline, which cut the apparent
cold-decode gain on Zen 2 from 6.8 to 3.4-4.1 times. We also found that the memory placement of the
buffer used to flush the cache changes cold decode times by up to 2.7 times. Every cold measurement therefore
has to say how the cache was flushed.

We then called our kernels from GPT-2 small in PyTorch on one Zen 5 node. There the INT8 FFN is 3.2-3.5 times
faster than our FP32 FFN, against 5.3 times in the layer-cycling benchmark on the same node. Each call costs
about 0.02 ms more inside the model. Each generated token is 1.61-1.74 times faster than with stock PyTorch,
but only 1.14-1.18 times faster than with our FP32 FFN, because that FFN is just 16-17% of a decode step.
Amdahl's law predicts this within 8%. The FFN weights shrink from 216 to 55 MiB.

The quantisation recipe decides accuracy, while its median effect on speed is under 2%. Per-channel weights with asymmetric per-token
activations cost +0.1% WikiText-2 perplexity, both in our emulation and inside the model. A single scale for
all activations costs +6.5% (GPT-2 medium) to +31.6% (GPT-2 small).

## 1. Introduction

Running a language model on a CPU involves two kinds of work. Generating one token (decode) multiplies a
single row of activations by every weight matrix. Each weight is used once per call, so the call is limited
by memory bandwidth. Processing a prompt (prefill) reuses each weight for many tokens, so it is limited by
arithmetic throughput. Quantising weights and activations to 8-bit integers (INT8) is the standard way to
speed up both [1, 2]. INT8 moves a quarter of the bytes. On hardware with integer dot-product
instructions it also multiplies faster than floating point. Yet the benefit is usually reported as a single
number. This project asks a more detailed question:

> For a transformer feed-forward block on a multicore CPU, **which hardware limit does INT8 relieve at each
> token count? How must the kernel, the data layout and the parallel decomposition change to use it? What
> does it cost in accuracy? And how much of the gain reaches the whole model?**

We study the FFN, the feed-forward network of the transformer [3]. It holds about two thirds of a
GPT-2 block's parameters [4] and consists of two large matrix multiplications with a GELU in
between. This is where weight traffic and arithmetic throughput matter most, and it is small enough to
implement and analyse completely.

The course midterm already optimised this kind of FP32 matrix multiplication, and we do not repeat that work.
The midterm's optimised kernel, adapted to FFN shapes, and OpenBLAS serve as the FP32 baselines. The new work
is everything specific to INT8: the quantisation scheme, the packed layouts and micro-kernels, the changes to
the parallel decomposition, the roofline analysis and the accuracy evaluation. Finally, we call our kernels
from a full GPT-2 model in PyTorch to see how much of the FFN's gain survives in the whole model.

**Contributions.**

1. A controlled comparison of FP32 and INT8 FFN inference on two 16-core cluster machines, plus an Apple
   laptop for the ARM kernels and the accuracy study. It covers seven variants, token counts from 1 to 256,
   and warm and cold caches. Both sides get the same tuning effort (Sections 3.1, 3.7, 4.1).
2. A family of INT8 kernels for x86 (AVX2, and AVX-512 VNNI at 256 and 512 bits) and ARM (SDOT, SMMLA). We
   measure the effect of each design step (Sections 3.4, 4.2).
3. A roofline analysis [5] built on measured ceilings instead of vendor figures. It shows that INT8
   relieves DRAM bandwidth at decode. It relieves multiply throughput at prefill only where the instruction
   set allows it (Sections 2.2, 4.3).
4. Evidence that with cold weights on a machine with several NUMA nodes, the parallel decomposition matters as
   much as the arithmetic. An unfair FP32 baseline can overstate the INT8 gain by two thirds or more. The way a
   cold-cache benchmark flushes the cache can change cold times by up to 2.7 times and reverse the ranking of
   two weight placements (Sections 4.1, 4.4).
5. A quality evaluation based on the FFN's output error and on WikiText-2 [6] perplexity. It shows
   that the quantisation recipe decides quality, while its median effect on speed is under 2% (Section 4.6).
6. A layer-cycling benchmark that comes closer to the cache state of a decode step than a flush does. It calls
   copies of one layer in turn and reads a buffer the size of the attention weights between calls. On Zen 5 it
   gives a higher decode gain and a lower prefill gain than the flushing benchmarks (Section 4.7).
7. An end-to-end GPT-2 measurement with our kernels called from PyTorch, through a C interface that shares
   PyTorch's OpenMP runtime. We report latency, memory and perplexity, and we check an Amdahl prediction against
   the measured whole-model speedup. The FFN speedup inside the model is lower than in either benchmark
   (Sections 3.8, 4.8).

**Organisation.** Section 2 describes the machines and how we measure. Section 3 covers the implementation and
Section 4 the results. Section 5 discusses what the results mean in practice, Section 6 lists the limitations,
and Section 7 explains how to reproduce everything.

**Conventions.** The text uses two kinds of tags that point into the code archive. A step tag such as
"[step 13]" after a number names the experiment that measured it. Each step is a script
`scripts/steps/NN_*.sh` with its recorded output in `results/NN_*/`, one folder per machine, and Section 7.4
lists them all. A tag such as "D-67" names an entry in the decision log `decisions.md`. Each entry records a
design choice, the alternatives we considered, the reason and the evidence. Speedups are FP32 time divided by
INT8 time, and "M" is the number of tokens in one call.

**Relation to the midterm.** The midterm studied one FP32 matrix multiplication (GEMM). The FFN contains two of
them. Our extension covers the FFN's shapes, which are rectangular and go down to a single row, and adds an INT8
pipeline on top. The feedback on our proposal pointed out the overlap with the midterm, and we reshaped the
project in response (D-01). The new contribution is the INT8 analysis, not a faster FP32 GEMM.

## 2. Experimental setup

### 2.1 Machines

The final measurements ran on two exclusive nodes of the NC State ARC cluster. We chose them because they
differ in exactly the two things this study is about: the INT8 multiply-add instruction and the memory
system. A third machine, an Apple laptop, was used for development and for the accuracy experiments.
Table 2.1 lists all three.

| | rome (ARC) | turin (ARC) | Apple M2 Pro |
|---|---|---|---|
| CPU | AMD EPYC 7302P, Zen 2 | AMD EPYC 9115, Zen 5 | Apple M2 Pro |
| Cores used | 16, one thread per core | 16, no SMT | 8 performance (+4 efficiency) |
| INT8 multiply-add | AVX2 `vpmaddubsw`+`vpmaddwd` | AVX-512 VNNI `vpdpbusd` | SDOT, SMMLA |
| Max clock | 3.0 GHz | 4.1 GHz | -- |
| L2 per core | 512 KB | 1 MB | -- |
| L3 | 8 x 16 MB (one per 2-core CCX) | 2 x 32 MB (one per 8-core CCD) | 24 MB SLC |
| NUMA nodes | 4 (NPS4) | 1 | 1 |
| Role | AVX2, multi-node memory | VNNI, single node | development, accuracy |

*Table 2.1: Machines, as reported by `lscpu` in the `env.txt` of every step. Table 2.2 gives the measured
ceilings.*

Rome has neither AVX-512 nor VNNI, so its INT8 multiply-accumulate runs at the same rate as FP32 FMA. Turin
has VNNI-512, and the M2 has dot-product instructions. We use the cluster nodes exclusively
(`--exclusive --mem=0`) and pin threads with `OMP_PLACES=cores OMP_PROC_BIND=spread`, as in the midterm (D-35).
macOS cannot pin threads, so the Mac timings are development data only (D-28). The code is built on the compute
node with GCC 12.4.0 and `-O3 -march=native -ffp-contract=fast`. It links against OpenBLAS 0.3.21
[7] and libgomp (D-38). On turin, the assembler of that toolchain cannot encode AVX-VNNI. The
256-bit `vpdpbusd` therefore runs in its AVX-512 encoding (`-mno-avxvnni`, D-41).

### 2.2 Measured machine ceilings

The roofline analysis in Section 4.3 uses ceilings we measured on each machine instead of vendor figures
(D-49). We measured the peak rate of every multiply-accumulate form the kernels use, with loops that only touch
registers (`ffn_peak`). We also measured read bandwidth as a function of working-set size (`ffn_membw`), ran the
course's copy of the STREAM benchmark [8], and timed the OpenMP fork/join cost.

| | rome | turin |
|---|---|---|
| FP32 FMA peak, 16 cores | 827 GMAC/s (ymm) | 1831 GMAC/s (zmm) |
| INT8 multiply-add peak, 16 cores | 813 GMAC/s (maddubs+madd) | 6599 GMAC/s (`vpdpbusd` zmm) |
| INT8 : FP32 compute ratio | **1.0x** | **3.6x** (3.8x per core) |
| DRAM read bandwidth, 16 cores | 125 GB/s | 180 GB/s |
| STREAM triad | ~100 GB/s | ~126 GB/s |
| Aggregate L3 read bandwidth | ~1.05 TB/s | 1.2-1.5 TB/s |
| OpenMP fork/join, 16 threads | 4.3 us | 2.7 us |

*Table 2.2: Ceilings measured in step 07.* The M2 Pro's performance cores reach 216 GMAC/s with SDOT and with
SMMLA, against 50 GMAC/s for FP32 FMA. That is a ratio of 4.3x.

The compute ratio is the key fact. It is 1.0x on Zen 2, 3.6x on Zen 5 and 4.3x on the M2. Any INT8 speedup
beyond that ratio has to come from moving fewer bytes.

### 2.3 Workloads

The unit of work is one GPT-2 FFN (Section 3.1). We use layer 6 of GPT-2 small (768 x 3072, 18.9 MB in FP32,
4.7 MB in INT8) and layer 12 of GPT-2 medium (1024 x 4096, 33.6 MB in FP32, 8.4 MB in INT8). These are the
middle layers of the two models, and they also have the strongest activation outliers (D-40). The weights and
the FFN inputs come from a PyTorch forward pass over a fixed public-domain text. We keep PyTorch's FFN output to
check our results against (D-18, D-22). The token counts are M = 1, 8, 32, 64, 128 and 256, from decode to
prefill, with 1 to 16 threads.

Two later experiments go beyond a single layer. Layer cycling (step 20, Section 4.7) calls 12 or 24 copies of
the same layer in turn. These are the numbers of blocks in GPT-2 small and medium. The end-to-end runs (step 21,
Section 4.8) use the whole GPT-2 small model from Hugging Face transformers [9] on PyTorch
[10]. They use prompts of 32 and 256 tokens from the WikiText-2 test split, and each prompt is followed
by 64 generated tokens.

### 2.4 Measurement protocol

- **Statistic.** Every configuration runs 3 warm-up and 20 timed repetitions in one process. We report the
  median and also record p10, p90 and the coefficient of variation (D-21). Each variant runs in its own process
  (D-26).
- **What is timed.** A call includes the dynamic quantisation of the activations, both GEMMs, the epilogues and
  the requantisation of the hidden activations. The one-time quantisation and packing of the weights is reported
  separately (D-07).
- **Warm and cold.** "Warm" repeats the call back to back, so the weights stay in cache if they fit. "Cold"
  touches a 256 MB buffer on every core before each repetition. The buffer is larger than the last-level cache
  of every machine, so the weights must come from DRAM. This is meant to match a model whose layers stream
  through once per token (D-52). The flush also evicts the activations. We call the way the cache is emptied
  the *eviction protocol*. The default protocol writes one byte per cache line. This leaves dirty lines, and
  their write-back overlaps the timed call. Its buffer is also zeroed by the main thread, so its pages follow
  the process's placement policy. Both details turned out to matter (Section 4.4). Two options control them.
  `--flush-mode=read` evicts by reading instead of writing. `--flush-place=mapped|local` uses a buffer of base
  pages, touched by one thread or by each evicting thread (D-65, D-66). Unless we say otherwise, cold numbers
  use the default protocol for both FP32 and INT8. Step 19 repeats the cold comparison under four protocols
  (Section 4.1, Table 4.2).
- **Layer after layer.** In a model, each layer's weights are evicted by running the other layers. Layer
  cycling builds L independent copies of the weights and calls them in turn. Each call is one sample. Before
  each call it can also read a separate 9 or 16 MB buffer with all threads, outside the timed region. That is
  the size of one block's FP32 attention weights in GPT-2 small or medium (D-71). It is still a benchmark.
  All copies are of one middle layer, and the read stands in for attention without computing it.
- **Best configuration.** The speedups in Section 4 compare the fastest configuration of each side, over every
  thread count, decomposition and tile size. This way neither side is held back by poor tuning. For FP32 the
  candidates include the midterm kernel at several tile sizes, OpenBLAS, and interleaved pages on the NUMA
  machine (D-33, D-51, step 13).
- **Accuracy.** We measure the quantisation error on all 256 captured tokens of six layers (step 10). We measure
  perplexity on the WikiText-2 test set [6], using non-overlapping 1024-token windows as in the
  evaluation of GPTQ [11]. For this, every block's FFN is replaced by an emulation of our C++ INT8
  pipeline, which we checked against the C++ outputs (step 11, D-56).
- **End to end.** Each GPT-2 configuration runs in its own process. A process does 2 warm-up runs and 5 timed
  runs, each with one prompt call and 64 decode steps. We run three processes per configuration in alternating
  order and report the median over processes of each process's median. Every block's MLP is timed inside the
  same runs, so the FFN's share comes from the very runs it is compared with. Memory is the process's private
  resident memory (`RssAnon`) after setup and after the runs. Perplexity runs in separate processes over all
  1024-token windows of the WikiText-2 test set (D-70).

### 2.5 Variation and reproducibility

Between processes of the same configuration, the median varies by 0.1% to 10% (CV). The noisiest case is the
30 us, 16-thread INT8 decode (step 08). Between two jobs on the same node, the cold-cache numbers on the
multi-node machine moved by up to 30-43% in a few configurations (step 12). Ratios inside one job were stable,
and the text says when a conclusion rests on a single job. We ran the headline comparison (step 13) twice. The 24
speedups of each machine agree to a median of 3.1% on rome (same node) and 1.7% on turin (a different node of
the same model).

Every experiment is a script. It records the exact commands, their exit codes and the output of every run. It
also saves a snapshot of the machine, a hash of every source file and the CSV the run produced. Everything goes
into `results/<step>[-<partition>]/` (D-30, D-36). The figures are regenerated from
those CSVs by `scripts/make_figures.py`.

## 3. Implementation

This section describes the code behind the measurements in Section 4. It is about 3,750 lines of C++17 with
OpenMP, built with a plain Makefile (D-02). We first define what is computed. Then we explain how it is
quantised, packed, multiplied and parallelised, and finally how we check it.

### 3.1 What is computed, and the variants compared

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

### 3.2 Quantisation

**Weights** are quantised once and symmetrically to int8 values in [-127, 127] (D-08). They use either one scale
per output column (per-channel) or one scale for the whole tensor: `q = clamp(round(w / s), -127, 127)`. We leave
the value -128 unused because the x86 sign trick (Section 3.4) cannot negate it.

**Activations** are quantised dynamically from each input's own range, inside the timed path (D-07). There are
two options:

- Symmetric: `s = max|x| / 127` and `q = clamp(round(x / s), -127, 127)`.
- Asymmetric: `s = (max(x, 0) - min(x, 0)) / 255` and `q = clamp(round(x / s) + z, -128, 127)`. The zero point
  `z` makes 0 exactly representable [1] (D-10).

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

### 3.3 Weight layout and packing

The FP32 and basic INT8 kernels keep the weights as exported, in `[K, N]` row-major order (D-03). The optimised
INT8 kernels use a repacked copy, made once, just as high-performance GEMMs pack their operands [12]. The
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

### 3.4 INT8 micro-kernels

Each micro-kernel computes an `MR x NR` block of int32 accumulators over the whole padded `K`, while the block
stays in registers. Table 3.1 lists the kernels with the x86 [13] and Arm [14] instructions they use.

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

### 3.5 Fused epilogue and vectorised GELU

The epilogue (dequantise, add the bias, apply GELU) runs on each micro-tile while it is still in registers. No
`M x N` int32 buffer is written and read back (D-15). The fused path and the separate pass call the same per-row
routine, so they give identical results. The option `--no-fuse` switches to the separate pass for the ablation
in Section 4.5.

GPT-2 uses the tanh form of GELU [15], `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. Before we
changed it, the scalar library `tanh` was the largest cost at large `M`. It took about 70% of the first GEMM's
time inside `opt_int8` at M = 256 on one Zen 5 core. We now evaluate the function through the exact identity
`0.5 (1 + tanh u) = 1 / (1 + exp(-2u))`. It uses a Cephes-style [16] `expf`, which is a polynomial plus
an exponent built directly in the bit pattern, and one division. This version vectorises (D-45). Every
multiply-add is an explicit `fma`, so the vector body and the scalar remainder round identically. The relative
error against FP64 is at most about 1e-6 for `x >= -3`. The scans for the activation range use integer max and
min on the float bit patterns. This is exact and vectorises without `-ffast-math`. All variants use this code,
so it does not favour FP32 or INT8.

### 3.6 Parallel decomposition

All threading uses OpenMP [17]. The output `C[M, N]` is cut into `tm x tn` tiles, and a `collapse(2)` loop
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
later read. Linux then places those pages on that thread's NUMA node [18]. The packed bytes are the same,
and only the page placement changes. Section 4.4 shows that this helps only partly.

### 3.7 FP32 baselines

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

### 3.8 Calling the kernels from PyTorch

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
  one thread pool [17]. With two runtimes, two pools of 16 spinning workers would compete for the same 16
  cores. On macOS a second copy even aborts the process. GCC's `-fopenmp` adds the compiler's own `libgomp` at
  link time, whatever else is named. We therefore link the library without that flag (D-73). Step 21 checks the
  result. It traces the dynamic loader's symbol bindings, and every OpenMP symbol of our library must bind to
  one file. Each GPT-2 process also records the OpenMP runtimes it has loaded and its thread count.
- **Agreement with PyTorch.** `native_ffn.py --check` runs layer 6 of GPT-2 small at M = 1, 8 and 256 with the
  configurations the model will use. It compares our FP32 FFN with PyTorch's MLP, with a tolerance of 1e-5
  relative L2. Only the GELU formula differs between the two. It compares our INT8 FFN with the INT8 emulation
  of step 11, with a tolerance of 5e-4. On turin the errors are 4.9e-7 to 1.5e-6 for FP32 and 3.6e-9 to 6.6e-8
  for INT8 [step 21].

### 3.9 Correctness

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

### 3.10 Known limitations of the implementation

- The `auto` kernel picks SDOT on the M2 Pro, where a paired re-check measured it to be faster (D-64, step 16).
  Other ARM CPUs keep the order based on the instruction set, with SMMLA first. We did not measure them.
- Only the packed weights are NUMA-aware. The FP32 and basic INT8 weights stay in `[K, N]` order, where a thread's
  column block is smaller than a page. They rely on `numactl --interleave` instead (D-60).
- Attention, layer norms and the LM head stay in FP32, and only the FFN is quantised. Inside GPT-2 these parts
  run as PyTorch's own operators, which we did not tune.
- Inside the model the FFN runs on first-touch pages, because `numactl --interleave` would apply to the whole
  Python process. OpenBLAS is left out there. Its own thread pool made PyTorch's prefill five times slower on the
  Mac (D-70).

## 4. Results

### 4.1 How much faster is INT8, and why it depends on the token count

Figure 1 compares `opt_int8` with the best FP32 configuration (step 13). INT8 uses the accurate quantisation
recipe. The FP32 variants get interleaved pages, so that NUMA placement does not hold them back (Section 2.4).
Table 4.1 gives the speedups for GPT-2 medium. The small layer follows the same pattern.

| | rome warm | rome cold | turin warm | turin cold |
|---|---|---|---|---|
| M = 1 (decode) | 7.3x | 4.1x | 6.7x | 3.6x |
| M = 8 | 4.4x | 4.2x | 5.1x | 6.0x |
| M = 32 | 3.7x | 2.7x | 7.3x | 6.8x |
| M = 64 | 3.2x | 2.6x | 8.7x | 8.8x |
| M = 256 (prefill) | 1.9x | 1.7x | 4.3x | 3.4x |

*Table 4.1: INT8 speedup over the best FP32 for GPT-2 medium layer 12. Each side uses its best of 4, 8 and 16
threads. That is 16 threads in every cell except turin's warm FP32 at M = 64, which is fastest with 8.*
[step 13, first job]

For GPT-2 small, rome gives 1.9x warm and 4.4x cold at M = 1, and 1.8x at M = 256. Turin gives 3.7x warm and
3.4x cold at M = 1, and 3.4-3.7x at M = 256 [step 13, small].

![INT8 speedup over a fair FP32 baseline by token count](../figures/fig6_fair_comparison.png)

*Figure 1: INT8 speedup over the best FP32 configuration by tokens per call, warm (blue) and cold (orange).
GPT-2 small is on top and GPT-2 medium at the bottom, rome on the left and turin on the right. FP32 runs on
interleaved pages. Dark lines show INT8 with the accurate recipe and light lines with the default recipe. Each
point is the best of 4, 8 and 16 threads. At each end the larger value is labelled above and the smaller below,
or their mean is shown when the two are within 11%. The cold points use the default eviction protocol
(Section 2.4), and Table 4.2 gives the cold speedups under three others. Turin's cold decode here (3.6x,
medium) is at the high end of the 1.7-3.8x we measured over protocols and nodes. With copies of the layer run in
turn, turin's decode speedup is 4.5-5.4x (Section 4.7). Inside GPT-2 small the FFN speedup is 3.2-3.5x
(Section 4.8).* [step 13, first job]

We repeated this job once, with rome on the same node and turin on a different node. The 24 headline points of
each machine changed by a median of 3.1% (rome) and 1.7% (turin). Four rome points and two turin points moved
by more than 10%. The largest changes were rome's medium-layer cold decode (4.1x to 3.4x at M = 1) and turin's
warm M = 8 (5.1x to 6.7x) [step 13 repeat]. Where the text gives a range, it covers both jobs.

**The cold columns under other eviction protocols.** The cold columns of Table 4.1 use the benchmark's default
eviction protocol (Section 2.4). Section 4.4 shows that the protocol can change INT8's cold time by up to 2.7x.
Step 19 therefore re-ran both sides under four protocols, in one job per machine (D-67). The protocols evict
either by writing or by reading. They use either the original eviction buffer (`main`, the default) or a buffer
of base pages that each worker thread touches itself (`local`). The FP32 configurations are those of step 13,
INT8 uses the accurate recipe, and both sides use 16 threads and three processes per configuration.

| medium layer, cold | rome write `main` | read `main` | write `local` | read `local` | turin write `main` | read `main` | write `local` | read `local` |
|---|---|---|---|---|---|---|---|---|
| M = 1 (decode) | 4.0x | 4.0x | 4.9x | 4.8x | 2.5x | 3.8x | 1.7x | 2.8x |
| M = 8 | 4.0x | 3.7x | 4.1x | 4.3x | 6.5x | 6.7x | 2.6x | 3.8x |
| M = 32 | 2.4x | 2.7x | 2.5x | 2.9x | 6.6x | 7.4x | 4.4x | 5.6x |
| M = 64 | 2.6x | 2.6x | 2.6x | 2.8x | 8.9x | 8.6x | 7.8x | 7.9x |
| M = 256 (prefill) | 1.7x | 1.6x | 1.6x | 1.6x | 4.1x | 3.9x | 3.9x | 3.7x |

*Table 4.2: INT8 speedup over the best FP32 with cold weights, by eviction protocol. GPT-2 medium layer 12,
16 threads, median of three processes.* [step 19, one job per machine, rome node c20, turin node c2]

- **Rome:** On a different node, the default protocol reproduces Table 4.1 within 12%. FP32 does not react to
  the protocol (0.94-0.99 ms at M = 1). INT8 does gain from the worker-local eviction buffer, so cold decode
  rises from 4.0x to 4.8-4.9x (4.0-5.6x for the small layer). From M = 64 up, the four protocols agree within
  10%.
- **Turin, M >= 64:** The protocol changes the speedup by at most 15% for the medium layer and 20% for the small
  one. At M = 256 it changes it by at most 10%.
- **Turin, M = 1-32:** Here the protocol changes the speedup by up to 2.5 times. The INT8 calls at M = 1-8 take
  only 35-110 us. A base-page eviction buffer slows them down far more than FP32. At M = 8, INT8 goes from 0.053
  to 0.112 ms, while FP32 goes from 0.341 to 0.297 ms. This is the page-size effect of Section 4.4. Cold decode
  spans 1.7-3.8x (medium) and 1.9-2.9x (small). Section 4.7 shows that all four give a lower decode speedup on
  turin than layer cycling does.
- **Turin cold decode also depends on the node.** Under the default protocol, INT8 at M = 1 took 0.039-0.046 ms
  on the two nodes of step 13 (c27, c58). On the three nodes of every other turin job (c1, c2, c4, in steps 06
  and 17-19) it took 0.052-0.057 ms. FP32 took the same time on both (0.142 ms on c27, 0.144 ms on c2) [steps
  06, 13, 17-19]. The CPU model is the same, and we did not find the cause. Table 4.1's 3.6x is therefore the
  high end. On node c2 the same protocol gives 2.5x.
- **Some turin cold timings exceed the measured DRAM read ceiling** of 180 GB/s (Table 2.2). FP32 at M = 1 moves
  33.6 MB in 0.14 ms (234 GB/s), and INT8 under read eviction moves 8.4 MB in 0.035 ms (240 GB/s). Either part
  of the weights survives the 256 MB eviction on this machine, or the 1 GB read test understates short
  transfers. So turin's cold times at small M may include cache hits. Step 20 fits the first explanation, because
  with the layers run in turn FP32 reads its weights at 121-137 GB/s (Section 4.7). We did not count cache
  hits, so this remains an inference from timings.

Three regimes appear, and the hardware explains each one:

1. **Decode with cold weights (M = 1) follows the byte ratio.** Each weight is used once per call, and INT8
   moves a quarter of the bytes. On rome both sides read their weights at about the same rate, 34 GB/s each at
   M = 1 under the default protocol (step 19). INT8 is 3.4-4.1x (medium) and 4.4-4.5x (small) faster over the
   two step 13 jobs, and 4.0-4.9x and 4.0-5.6x faster over the four protocols of step 19. On turin the INT8
   decode call takes only 35-90 us for the medium layer. In step 06 both sides ran close to the DRAM read
   ceiling of 180 GB/s. The best FP32 read 167-204 GB/s of weights and `opt_int8` 160 GB/s. Step 13 gave
   3.4-3.6x. Over the protocols of step 19, however, the gain is 1.7-3.8x (medium) and 1.9-2.9x (small).
   The timings suggest that those protocols leave part of the weights in turin's caches. With copies of the
   layer run in turn, decode is 4.5x (medium) and 5.2-5.4x (small) faster on turin, and 4.7x and 5.8x faster
   on rome (Section 4.7). Inside GPT-2 small on turin, the FFN is 3.2-3.5x faster (Section 4.8).
2. **Prefill (M = 256) depends on compute, and gains only where the instruction set allows it.** Turin's
   VNNI-512 multiply-add runs at 3.6 times the FMA peak, and the measured speedup at M = 256 is 3.4-4.3x. Rome's
   AVX2 INT8 sequence has exactly the FP32 FMA rate (Table 2.2). Yet INT8 is still 1.6-1.9x faster there under
   every protocol. The arithmetic is not faster, so the gain comes from the four-times smaller weights and from
   register blocking.
3. **In between (M = 8-64), the bound depends on the machine, and cold calls stay far below it.** By the roofline
   (Section 4.3), rome's INT8 is compute-bound from M = 8 and its FP32 from M = 32. On turin both are memory-bound
   up to M = 32 and compute-bound from M = 64. Yet the cold calls reach only 12-55% of their roof in this range
   [step 07]. Warm, only rome's INT8 comes close (48-86%). On turin an INT8 call at M = 8-64 takes only 42-199 us, so fork/join, quantisation and the
   epilogue may be a visible share of it. We did not measure how the time divides between synchronisation,
   quantisation, data movement and the kernel itself. The fused epilogue alone is worth 1.1-1.2x at M = 1-8
   (Section 4.5). Turin's best ratios (up to 8.9x at M = 64) occur here, where FP32 reaches only about 20% of
   its peak.

How much these numbers depend on the FP32 baseline is itself a result. With the default first-touch page
placement, rome's cold decode looked like 6.8x (medium), which is more than the byte ratio. The reason is that
the FP32 kernels run twice as slowly when all weight pages sit on one NUMA node (Section 4.4). Figure 2 shows
those earlier numbers, and Figure 1 shows the fair ones. Tuning the FP32 opponent matters as well. The midterm
kernel's own tile size for rome (256) is the slowest choice for FFN shapes. At M = 256 it is 3.5 times slower
than a 64-wide tile [step 03].

![INT8 speedup with default first-touch pages, before the fair baseline](../figures/fig1_int8_speedup.png)

*Figure 2: The comparison of Figure 1 before we made the baseline fair. Both sides use default first-touch
pages, and INT8 uses the default recipe. Each side uses its best configuration over the thread counts,
decompositions and tile sizes we measured. First touch puts all of FP32's weight pages on one of rome's four
NUMA nodes. This halves FP32's cold speed and inflates rome's cold decode speedup to 6.3x (small) and 6.8x
(medium). Figure 1 has the fair values. Cold points use the default eviction protocol.* [steps 04 and 06]

### 4.2 The kernels

Figure 3 compares the optimised INT8 kernels on the medium layer. The numbers below come from the step 05
tables for the small layer, and the medium layer shows the same picture.

![Throughput of each optimised INT8 kernel on the three machines](../figures/fig4_int8_kernels.png)

*Figure 3: Throughput of the whole INT8 FFN (`opt_int8`, GPT-2 medium layer 12, warm cache) with each optimised
kernel, on one core (top) and on all cores (bottom). On the M2 Pro, all cores means the 8 performance cores.
Throughput counts two operations per multiply-add and includes quantisation, GELU and dequantisation.
`x86 (first)` is the first x86 kernel, and `scalar` is the portable packed kernel. Both scales are logarithmic.
The M2 Pro is a development machine without thread pinning.* [step 05]

**Zen 5 (VNNI).** Each step of the kernel redesign (Section 3.4) pays off where it should [step 05, turin]. One
kernel instance per row count removes the zero-padding rows and gains 1.7-2.2x at M = 1 on one core. Replacing
the sign trick with unsigned activations and a compensation term raises the GEMM from 253 to 354 GOP/s at the
same 256-bit width (1.4x). Moving to 512-bit registers raises it to 625 GOP/s (1.77x). That is 61% of the
measured single-core `vpdpbusd` peak of 1016 GOP/s. Overall, `x86_vnni512` is 2.0-3.2x faster than the first
x86 kernel on one core and 1.5-3.0x faster on 16 cores. At M = 1 the 256-bit and 512-bit versions are within 20%
of each other. Decode is limited by moving the weights, so a wider multiply does not help.

**Zen 2 (AVX2).** The redesign gains 2x at M = 1, from removing the padding rows, but only 1.13-1.20x at M >= 8.
Both kernels issue the same two multiply instructions per 32 multiply-adds, and these run at the FP32 FMA rate.
The GEMM reaches 99 GOP/s, which is 97% of the single-core `vpmaddubsw` peak of 102 GOP/s [step 05, rome]. The
kernel is at the limit of the instruction set. The remaining INT8 advantage on this machine comes from moving
less data.

**Apple M2 Pro (NEON).** SDOT and SMMLA both reach 216 GMAC/s per core, 4.3 times the FP32 FMA rate. On one core
the SDOT 4x4 kernel is 1.2-1.3x faster than the SMMLA 4x8 kernel, at 79% of the SDOT peak [step 05, M2,
development machine]. The first comparison was within noise at 8 threads, so we repeated it more carefully
(step 16). We used five separate processes per kernel in alternating order, both model sizes, M = 1-256 and 80
timed repetitions. SDOT is faster in all 12 cells on one core, with a geometric mean of 1.24x over the per-cell
median ratios. On eight threads it is faster in 11 of 12 cells (1.08x). The exception is the medium layer at
M = 64 (0.82x). The `auto` kernel therefore selects SDOT on this machine (D-64). Other ARM CPUs, which we did not
measure, keep the previous order. The portable scalar kernel is 3-10x slower than any SIMD kernel on the x86
machines and 2-3x slower on the M2.

### 4.3 Which limit binds: the roofline

Figure 4 places the measured throughput of the whole FFN on a roofline [5] built from the measured
ceilings of Table 2.2. Arithmetic intensity is counted per weight byte: M/2 operations per byte for FP32 and 2M
for INT8. The figure uses the step 06 data with default page placement [step 07].

![Roofline of the FFN on rome and turin from measured ceilings](../figures/fig5_roofline.png)

*Figure 4: Roofline of the whole FFN (GPT-2 medium layer 12, all cores) from the measured ceilings of Table 2.2.
The diagonal is the DRAM read bandwidth. The horizontal lines are the INT8 (solid) and FP32 (dashed)
multiply-add peaks, in GOP/s with two operations per multiply-add. Each series runs from M = 1 (left) to
M = 256 (right). Circles show the best FP32 configuration and squares `opt_int8` with the default recipe, both
with default page placement. Warm points can lie above the DRAM roof because the weights stay in cache. Cold
points use the default eviction protocol.* [steps 06 and 07]

- **Turin, cold decode (M = 1), is memory-bound.** The roof is 90 GOP/s for FP32 and 361 GOP/s for INT8. The
  measured values are 83-102 GOP/s (93-113% of the roof) and 319-321 GOP/s (88-89%). Both run at the DRAM limit,
  and INT8's four-times higher intensity is exactly its gain. This holds for the default protocol, whose
  eviction buffer uses huge pages (step 18). With a base-page eviction buffer the same INT8 call is 1.75x slower
  (Section 4.4). Table 4.2 shows what that does to the speedup.
- **Turin, M >= 64, is compute-bound.** The whole FFN includes GELU and requantisation. It reaches
  20-51% of the FMA-512 peak in FP32 and 30-49% of the VNNI-512 peak in INT8. The INT8 GEMM alone reaches 61% of the
  single-core peak (Section 4.2).
- **Rome, warm:** INT8 reaches 80-91% of the compute roof at M >= 64, against 42-46% for FP32 at M >= 128. The
  AVX2 kernel is at the limit of the instruction set.
- **Rome, cold, default placement:** far below the DRAM roof. At M = 1, FP32 reaches 13-14% of it and INT8
  21-24%. The DRAM is not the cause. Part of the gap is the placement and decomposition effect of Section 4.4.
  Much of the rest is the cold-cache protocol. Suppose the eviction buffer is first touched by the threads that
  later evict through it, and the weights use block placement and tiles. Then the INT8 call at M = 1 takes
  0.150 ms instead of 0.41 ms. That is within 15% of a bare cold read of the same 8.4 MB with the same thread
  layout (0.132 ms, step 15) [step 18].

So INT8 relieves DRAM bandwidth at decode, because it moves 4x fewer bytes. Where the hardware has a faster INT8
multiply-add, it also relieves multiply throughput at prefill.

### 4.4 Cold weights, decomposition and NUMA

On rome, which has four NUMA nodes, cold INT8 looked far slower than the roofline allows. Step 12 isolates why.
Figure 5 shows `opt_int8` on GPT-2 medium with cold weights and 16 threads. The default `auto`
decomposition splits rows first. At M = 8 and 32, two and eight threads respectively read the same column block
of the weights. Fine tiles (`tiles`) are at most 16 rows tall. At M = 8 each column block is then read by one
thread, and at M = 32 by two. We did not measure the DRAM traffic itself. Table 4.3 gives the times.

| cold median ms | M = 1 | M = 8 | M = 32 | M = 256 |
|---|---|---|---|---|
| default (first touch, `auto`) | 0.505 | 1.434 | 3.882 | 3.745 |
| interleave, `auto` | 0.284 | 0.909 | 1.800 | 3.858 |
| interleave + tiles | 0.325 | 0.383 | 1.003 | 3.829 |
| first-touch by block, `auto` | 0.423 | 0.935 | 3.044 | 3.764 |
| first-touch by block + tiles | 0.423 | 0.514 | 1.056 | 3.785 |

*Table 4.3: Cold `opt_int8` on rome by page placement and decomposition. GPT-2 medium layer 12, 16 threads,
median of three processes.* [step 12, run-to-run drift between jobs up to 30%]

- **The 2.8-3.9x needs both tiles and placement.** Tiles with interleaved or block-placed pages are 2.8-3.7x
  (M = 8) and 3.7-3.9x (M = 32) faster than the default. With the placement held fixed, tiles alone are
  1.8-2.4x faster at M = 8 and 1.8-2.9x faster at M = 32. For example, with interleaved pages at M = 32 they
  cut the time from 1.800 to 1.003 ms. With the `auto` decomposition held fixed, interleaving alone is 1.6x
  (M = 8) and 2.2x (M = 32) faster. The run has no row with default placement and tiles, so the two effects
  cannot be fully separated. At M = 256 nothing changes, and with warm caches the placements are within 1-3% of
  each other.
- **Placement at M = 1.** Here both decompositions give each column block one reader, so only the placement
  matters. Interleaving the pages with `numactl` helps 1.8x. Our block
  placement, where each thread first-touches the weights it later reads (Section 3.6), gives 1.2-1.5x on its
  own. Under this protocol it does not match interleaving at M = 1. The page-level check below shows that the
  weights are not badly placed. The eviction-buffer control at the end of this section shows that the order
  reverses once the eviction buffer is placed locally [D-60, D-62, D-66].

![Cold INT8 speedup from page placement and decomposition on rome and turin](../figures/fig2_numa_placement.png)

*Figure 5: Cold `opt_int8` speedup over the default configuration (first-touch pages, `auto` decomposition).
Blue bars use interleaved pages (`numactl`) and orange bars use block placement (`--place=block`). Solid bars use
the `auto` decomposition and hatched bars use `tiles`. GPT-2 medium layer 12, 16 threads. Bars are the median of
three processes, and dots show the single processes. Rome has four NUMA nodes. Turin, with one, is the control.
These runs use the default eviction protocol. With a worker-local eviction buffer, block placement overtakes
interleaving (Table 4.5).* [step 12]

**Where the pages really are.** Step 14 asked the kernel where every packed-weight page lives, using
`move_pages(2)` (medium layer 12, 16 threads, three processes per cell). Table 4.4 gives the share of pages that
sit on the NUMA node of the thread that reads their column block at M = 1.

| placement (rome) | pages local to the reader | notes |
|---|---|---|
| default first touch | 25% (all on node 0), 68-72% after a run of several seconds | automatic NUMA balancing migrates pages |
| `numactl --interleave` | 12-38% | spread over the nodes, in coarse chunks (huge pages) |
| block | 100%, every process, before and after timing | `MADV_NOHUGEPAGE` returns 0, and balancing does not move them |
| block, huge pages allowed | 57-75% | a 2 MB page cannot be split between threads' blocks |

*Table 4.4: Placement of the packed INT8 weights on rome* [step 14, D-62]. On turin, which has one node, every
placement is 100% local.

- Block placement does what it is meant to do. So the gap to interleaving at M = 1 (1.2x against 1.8x) is not
  caused by misplaced weights. Table 4.5 below shows where it comes from.
- Automatic NUMA balancing is on for rome and off for turin. On rome it partly repairs the default first touch
  in runs of several seconds, but not in the short timed runs. This is one source of the run-to-run drift of the
  default numbers above.
- On turin, block placement looked faster when warm (13.7-13.9 us against 14.3-16.3 us for the default at
  M = 1). This cannot come from page placement, since every placement is 100% local there, and it disappears in
  longer runs. It did not reproduce in step 17 either, with three processes per placement. Block and default
  placement both took 13.84 us after 3 warm-up calls, and all placements were within 10% (13.6-15.0 us) after
  1000. It is not a robust effect, and we did not isolate its source [D-65]. These timings are warm, because the
  4 MB weights fit in cache, so they say nothing about DRAM.
- Turin, with one NUMA node, is the control. Interleaving and block placement change nothing beyond noise. Tiles
  still help at M = 8 (0.116 to 0.064 ms), which is the same duplicate-read effect.
- The FP32 variants suffer from first-touch placement as well. Interleaving makes 16-thread `parallel_fp32`
  twice as fast at M = 1 [step 08]. That is why
  Section 4.1 gives FP32 interleaved pages.

**The cold-cache protocol.** Before every cold call, the benchmark writes one byte per cache line of a 256 MB
buffer. The main thread allocates and zeroes that buffer once, so its pages follow the process's placement
policy. With first touch they all land on node 0 and are later partly spread by automatic balancing. Under
`numactl --interleave` they are interleaved by the same command that interleaves the weights. Comparing block and
interleaved weights therefore also compared two placements of the eviction buffer. Steps 17 and 18 separate the
two (D-65, D-66). The option `--flush-mode=read` evicts by reading, which leaves no dirty lines. The option
`--flush-place` chooses the eviction buffer. There are three choices. `main` is the original buffer. `mapped` is a
fresh mapping with base pages, touched by one thread under the inherited policy. It is the control for the
allocation. `local` is the same mapping, but each evicting thread touches its own slice first. Nothing else changes. The GEMMs, packed weights,
small arrays and thread binding are all the same.

| rome, cold, M = 1 (ms) | eviction buffer `main` | `mapped` | `local` |
|---|---|---|---|
| block weights, write eviction | 0.406 | 0.399 | 0.150 |
| interleaved weights, write eviction | 0.259 | 0.213 | 0.212 |
| block weights, read eviction | 0.181 | 0.179 | 0.102 |
| interleaved weights, read eviction | 0.145 | 0.140 | 0.142 |

*Table 4.5: Cold `opt_int8` on rome by eviction protocol and eviction-buffer placement. GPT-2 medium layer 12,
16 threads, tiles, 1000 warm-up calls, 100 repetitions, median of three processes. The warm time is
0.032-0.033 ms.* [step 18, one job]

- **The eviction buffer's placement is a large part of the cold time.** With block-placed weights, a
  worker-local buffer makes the call 2.7x faster than the matching base-page control under write eviction (0.150
  against 0.399 ms). Under read eviction it makes the call 1.7x faster.
- **It reverses the placement ranking.** With the original buffer, interleaved weights beat block weights (0.259
  against 0.406 ms). With a worker-local buffer, block weights win (0.150 against 0.212 ms with write eviction,
  0.102 against 0.142 ms with read eviction). The gap between block and interleaved placement in step 12 was a
  property of the eviction protocol, not of where the weights are.
- **Page size does not explain it on rome.** The original buffer uses huge pages and the controls use base
  pages. Yet with block weights, `main` and `mapped` give the same times (0.406 and 0.399 ms, or 0.181 and
  0.179 ms with read eviction).
- **Dirty lines matter as well.** Write eviction is 1.4-2.2x slower than read eviction with the same buffer
  (2.0-2.5x in step 17). That is far more than the 0.04 ms of write-back we estimated from the bare read of
  step 15.
- **With a local eviction buffer, the cold kernel is close to a bare read of its weights.** It takes 0.150 ms
  against 0.132 ms with write eviction, and 0.102 against 0.094 ms with read eviction. The second number of each
  pair is step 15's bare-read probe. Its eviction buffer is also first-touched by all cores, but it is a
  different program and job. The large cold gap to the DRAM roof on rome came mostly from the protocol, not
  from the kernel.
- **Turin, with one node, is again the control, with a twist.** With block weights and write eviction, `mapped` and
  `local` agree at 0.094 and 0.095 ms. That is expected on one node. But the original buffer gives 0.054 ms. Its
  mapping used huge pages and the controls did not. So on turin it is the buffer's page size, not NUMA, that
  changes the cold time by 1.75x. We did not measure the mechanism, for instance the TLB state after the flush.
- These controls ran in one job per machine without hardware counters. Step 19 re-measured FP32 and INT8
  together under four of these protocols (Table 4.2). The other cold numbers in Section 4 and in Figures 1, 2, 4
  and 5 are kept as measured, under the default protocol for both sides.

### 4.5 Ablations

- **Fused epilogue** [step 09]. Fusing makes no difference on one thread. With 16 threads it is 1.1-1.2x faster
  at M = 1-8, because a separate pass costs an extra fork/join and an int32 round trip on a call of only 30-160
  us. At M >= 64 it makes no difference.
- **OpenMP schedule** [step 09]. Dynamic scheduling (chunk 1) is slower than static in every case on turin, and
  in all but one case (a tie) on rome. INT8 is 1.01-1.41x slower and FP32 up to 3.2x slower. The tiles are
  equal and the cores identical, so there is no imbalance for dynamic scheduling to fix.
- **Data type alone** [step 02]. With the *same* naive i-k-j loop, INT8 is slower than FP32 for M >= 8 on Zen 2
  (0.58x at M = 256 on one core). The compiler widens int8 to int16 and then to int32. The packed layout and the
  SIMD micro-kernels are what make INT8 pay off. On one rome core with the small layer, `opt_int8` is 7.7x, 3.8x
  and 2.8x faster than serial FP32 at M = 1, 8 and 256.

### 4.6 Accuracy

**FFN error.** Step 10 measures the relative L2 error against FP32 on six layers of both models with 256 tokens.
Per-tensor weights alone cost 0.05-0.20, because one scale must cover 2.4-4.2 million weights whose columns have
very different ranges. Per-channel weights alone cost 0.006-0.024. The rest of the error comes from activation
outliers [19, 20]. The FFN input of the middle layers has a `max|x| / p99.9|x|` of 5.8 (small,
layer 6) and 6.9 (medium, layer 12). The hidden activations of the first and last layers reach 5.1 and 9.4. A
single per-tensor scale therefore wastes most of the int8 range. Per-token scales fix most of this. Asymmetric
(zero-point) activations then halve what is left, because the hidden activations are GELU outputs and almost all
of them are above -0.17. The default recipe has a prefill error of 0.046-0.233 per layer and a decode error of
0.023-0.079. Per-channel weights with asymmetric per-token activations give 0.013-0.048.

**Perplexity** is the cost that matters in practice (Table 4.6). Step 11 measures it on WikiText-2 with every FFN
replaced by its INT8 emulation. Attention and the LM head stay in FP32.

| | GPT-2 small (FP32 29.95) | GPT-2 medium (FP32 21.71) |
|---|---|---|
| per-tensor weights, symmetric per-tensor activations | +67.1% | +14.3% |
| per-channel, symmetric per-tensor (default recipe) | +31.6% | +6.5% |
| per-channel, symmetric per-token | +0.36% | +0.07% |
| per-channel, asymmetric per-token (accurate recipe) | +0.12% | +0.08% |

*Table 4.6: Perplexity increase over FP32* [step 11]. Figure 6 shows all eight combinations of weight and
activation scales.

![Perplexity increase for each quantisation configuration](../figures/fig3_perplexity.png)

*Figure 6: WikiText-2 perplexity increase over FP32 for the eight combinations of weight scale (per-tensor or
per-channel) and activation scale (symmetric or asymmetric, per-tensor or per-token). Every block's FFN is
replaced by its INT8 emulation, and attention and the LM head stay in FP32. Blue marks the default recipe (D-09),
and the top row is the accurate recipe. The two panels have different scales.* [step 11]

With per-channel weights and per-token scales, an INT8 FFN costs almost nothing in quality. The larger model is
1.5-5 times less sensitive in every configuration. At decode there is only one token per call, so a per-tensor
scale is already a per-token scale, and decode always gets the good case. The accurate recipe also costs no speed
on average. Over 144 configurations per machine and size, its time relative to the default recipe has a median
of 0.985-1.002. Eighty percent of the configurations lie within 0.89-1.04, and the recipe is up to 17% faster at
M = 8. Single configurations vary more. The largest ratios (1.19-1.81) come from very short runs, and some single
configurations also move by more than 30% between two jobs (up to 1.68x on rome) [step 13, step 13 repeat]. The speedups in Section 4.1 and the perplexity above
therefore describe the same configuration.

### 4.7 Layer after layer: the cache state of a decode step

The cold protocols of Sections 4.1 and 4.4 flush the caches before every call. A model does not do that. In a
model, each layer's weights are evicted by the other layers and by the attention weights between two FFNs.
Step 20 therefore builds L copies of one layer (L = 12 for GPT-2 small, 24 for medium) and calls them in turn.
We call this mode *cycle*. The *cycle+gap* mode also reads 9 or 16 MB before each call, which is the size of
one block's FP32 attention weights. This mode is the closest of our benchmarks to a decode step. It is still a benchmark, because all copies are of
one middle layer and the read stands in for attention without computing it. Section 4.8 measures the FFN inside
the real model. Step 20 times the
configurations of step 19 in these modes, under step 19's four protocols, and warm as a reference. It uses 16
threads and three processes per configuration, in one job per machine (D-71). Table 4.7 compares cycle+gap with
the protocols.

| INT8 / FP32 | M = 1 (decode) | M = 8 | M = 32 | M = 64 | M = 256 (prefill) |
|---|---|---|---|---|---|
| rome, medium | 4.7x (4.2-6.0) | 3.9x (4.0-5.2) | 2.9x (2.5-2.9) | 2.7x (2.6-2.8) | 1.6x (1.6-1.7) |
| rome, small | 5.8x (4.1-4.5) | 4.7x (3.7-4.0) | 2.9x (2.2-2.9) | 2.5x (2.4-2.5) | 1.6x (1.6-1.7) |
| turin, medium | 4.5x (1.8-3.8) | 6.7x (2.7-7.1) | 5.0x (4.4-7.7) | 5.8x (7.7-9.0) | 2.6x (3.7-4.1) |
| turin, small | 5.2x (2.0-2.8) | 5.6x (2.6-4.6) | 5.1x (3.2-5.6) | 4.6x (5.3-6.5) | 2.5x (3.4-3.5) |

*Table 4.7: INT8 speedup over the best FP32 with the layers run in turn and an attention-sized read between
calls (cycle+gap). The brackets give the range under the four eviction protocols of step 19, measured in the
same job. GPT-2 medium layer 12 and small layer 6, 16 threads, median of three processes.* [step 20, rome node
c57, turin node c0]

- **With the layers cycled, decode reaches or beats the byte ratio on both machines.** It is 4.7x (medium) and
  5.8x (small) on rome, and 4.5x and 5.2x on turin. On turin at M = 1 the implied read rates are 121-137 GB/s
  for FP32 and 156 GB/s for INT8, below the 180 GB/s ceiling.
- **On rome the protocols are a good stand-in.** FP32 cycled is within 0.88-1.11 of every protocol at every M.
  INT8 is within 0.86-1.03 from M = 64 up. Only the small layer's INT8 decode is 16-29% faster when cycled, at
  M = 1-8. Part of its working set, 12 x (4.7 + 9.4) MB of INT8 weights and attention reads, stays in rome's
  eight 16 MB L3 slices. The medium working set (24 x 25 MB) does not fit.
- **On turin no protocol matches layer cycling.** At M = 1, FP32's implied read rate under the protocols is
  156-252 GB/s, partly above the 180 GB/s read ceiling. When the layers are cycled it is 121-137 GB/s. This
  suggests that the 256 MB eviction leaves part of the weights in turin's caches. We collected no hardware
  counters, so the cache hits are inferred from timings, not measured. With the layers cycled the decode
  speedup is 4.5-5.2x, against 1.7-3.8x under the protocols. Inside GPT-2 small the FFN speedup is lower
  again, 3.2-3.5x (Section 4.8).
- **From M = 64 up, turin's protocols overstate the speedup.** INT8 is 1.5-1.8x slower cycled than under any
  protocol, while FP32 is only 1.0-1.3x slower. The prefill speedup at M = 256 is therefore 2.5-2.6x instead of
  3.4-4.1x. Under the protocols INT8 runs at its warm time (medium, M = 256: 0.70-0.79 ms, against 0.71 ms warm
  and 1.20 ms cycled). The extra time is in both matrix multiplies (0.38 to 0.60 ms and 0.31 to 0.60 ms).
  Fetching INT8's 8.4 MB from memory would add only about 0.06 ms at 150 GB/s, so most of the slowdown is not
  the bytes. We did not find the cause.
- **The attention-sized read matters.** Without it, GPT-2 small's twelve INT8 FFNs (57 MB) fit or nearly fit in
  the combined L3. The decode speedup is then 23.8x on rome and 10.0x on turin, against 5.8x and 5.2x with the
  read. A benchmark that cycles FFN layers alone overstates INT8.
- **A second turin node** (c2, the node of Section 4.8) reproduces every cycle+gap ratio within 4.3%. INT8 is
  again 1.5-1.8x slower cycled from M = 64 up [step 20, c2].

### 4.8 GPT-2 end to end

Step 21 runs GPT-2 small from Hugging Face transformers in three configurations, one per process. The first is
stock PyTorch. The second uses our FP32 FFN and the third our INT8 FFN with the accurate recipe. We call our
kernels *native* to tell them apart from PyTorch's, and Section 3.8 describes how the model calls them.
Attention, the KV cache, layer norms, embeddings and the LM head are PyTorch's in all three configurations.

Each run reads a prompt of P = 32 or 256 WikiText-2 tokens in one call (prefill). It then generates 64 tokens
greedily with the KV cache, one token per call (decode). Each process does 2 warm-up and 5 timed runs, and each
configuration runs in three processes (D-70). Every block's MLP is timed inside the same runs. This gives the
FFN's share of each step, and from it the whole-model speedup that Amdahl's law [21] predicts. The
native kernels are the fastest cycle+gap configurations of step 20 on the same node (D-72). For FP32 these are
`parallel_fp32` at decode and the midterm kernel (tile 64) for prompts. For INT8 they are `opt_int8` with column
tiles at decode and with the `auto` decomposition for prompts, on first-touch pages. All runs use turin node c2,
16 threads and a batch size of 1.

| | stock | native FP32 | native INT8 |
|---|---|---|---|
| decode, median ms per token (P = 32 / 256) | 18.68 / 18.73 | 12.64 / 13.21 | 10.71 / 11.60 |
| decode, 95th percentile of single tokens, ms | 19.53 / 19.50 | 12.77 / 13.35 | 11.03 / 11.83 |
| decode speedup over stock | 1.00 / 1.00 | 1.48 / 1.42 | 1.74 / 1.61 |
| prompt, ms per call | 28.94 / 83.13 | 21.85 / 88.14 | 17.74 / 56.83 |
| prompt speedup over stock | 1.00 / 1.00 | 1.32 / 0.94 | 1.63 / 1.46 |
| FFN share of a decode step | 40% / 39% | 17% / 16% | 6% / 6% |
| FFN, ms per decode step (12 layers) | 7.52 / 7.46 | 2.12 / 2.16 | 0.61 / 0.68 |
| outside the FFN, ms per decode step | 11.28 / 11.48 | 10.54 / 11.09 | 10.15 / 10.86 |
| FFN weights / native workspace, MiB | 216.2 / 0 | 216.2 / 36.1 | 54.7 / 47.3 |
| process private memory after setup / after the runs, MiB | 833 / 1058 | 867 / 1069 | 717 / 916 |
| WikiText-2 perplexity (280 windows) | 29.9508 | 29.9508 | 29.9821 |
| generated tokens equal to stock (of 65) | 65 / 65 | 65 / 65 | 16 / 0 |

*Table 4.8: GPT-2 small end to end with stock PyTorch, the native FP32 FFN and the native INT8 FFN. Pairs of
values are for P = 32 and P = 256 prompt tokens, unless the row says otherwise. Medians over 3 processes x 5
runs on turin node c2, with 16 threads and a batch size of 1.* [step 21]

![Amdahl prediction against the measured whole-model speedup](../figures/fig7_amdahl_e2e.png)

*Figure 7: Whole-model speedup of native INT8 against stock PyTorch (left) and against the native FP32 FFN
(right). Black marks the measured speedup. The other marks are predictions from Amdahl's law,
1 / ((1 - f) + f / s). Here f is the baseline's FFN share (38-42% for stock, 16-40% for native FP32) and s is
the FFN speedup. Blue uses f and s both measured inside the model. Orange takes s from step 20's isolated cycle+gap
times of the same kernels. It exists only against native FP32, because step 20 has no stock FFN.* [steps 20 and
21]

- **Generating text.** INT8 makes each new token 1.61-1.74x faster than stock and 1.14-1.18x faster than the
  native FP32 FFN. Within one process, the 95th percentile of the per-token time is at most 4.5% above the median. The
  medians of the three processes differ by up to 7.7% (stock, P = 32: 17.72, 19.07 and 18.68 ms). Every
  ordering in Table 4.8 holds even between the slowest process of one configuration and the fastest of the
  other, except native FP32 against stock for the 256-token prompt. Most of the gain
  over stock does not come from INT8. PyTorch's own FFN takes 0.62 ms per layer for one token, against 0.18 ms
  for the native FP32 FFN. Native FP32 alone is therefore 1.42-1.48x faster than stock.
- **Reading the prompt.** INT8 is 1.46-1.63x faster than stock. Native FP32 is faster than stock at 32 tokens
  (1.32x). At 256 tokens it is about as fast as stock. The median gives 0.94x, and single processes range from
  0.94x to 1.04x. At 256 tokens, PyTorch's FFN and the midterm kernel take the same
  time (2.94 and 2.93 ms per layer), and the rest of the call is slower with the native kernel.
- **Why INT8 gains little over native FP32 at decode.** INT8 makes the FFN 3.2-3.5x faster inside the model
  (2.12 to 0.61 and 2.16 to 0.68 ms per step). But the FFN is only 16-17% of a native-FP32 decode step, so even
  an infinitely fast FFN would give at most 1.20x. The other 10-11 ms per token now set the floor. They are
  spent in PyTorch's attention, layer norms, embeddings, LM head and Python.
- **Amdahl against measured (Figure 7).** Against native FP32 the prediction is within 8%. At decode it predicts
  1.14 and 1.13 from the in-model FFN speedup, and 1.16 and 1.15 from step 20's isolated one. The measured values
  are 1.18 and 1.14 (P = 32 and 256). Against stock the prediction is up to 13% low (decode 1.58 against 1.74,
  prompt 1.42 against 1.63, at P = 32). Amdahl's law assumes that the time outside the FFN stays fixed, and here
  it does not. It is 11.3-11.5 ms per decode step with stock's FFN, 10.5-11.1 ms with native FP32 and
  10.2-10.9 ms with INT8. We did not measure the cause. Possible causes are the cache contents the FFN leaves
  behind for attention, and the state of the shared thread pool.
- **The cost of calling from Python, and three speedups for one FFN.** Each native FFN call takes about 0.02 ms
  longer inside the model than in step 20's isolated cycle+gap runs on the same node. For INT8 it is 0.051-0.057 ms per layer at decode against 0.030 ms, and for
  FP32 0.177-0.180 ms against 0.161 ms. The difference includes the Python wrapper, the `ctypes` call and the
  model's own cache state. It cuts the FFN-only INT8 / FP32 speedup from 5.3x (isolated) to 3.2-3.5x. The whole model
  is then 1.14-1.18x faster with INT8 than with the FP32 FFN. All three numbers are measured, and each answers a
  different question. At a 16-17% FFN share the extra 0.02 ms moves the whole-model prediction by only
  0.01-0.02.
- **Memory.** The FFN weights shrink from 216.2 to 54.7 MiB (3.95x). INT8 keeps 47.3 MiB of workspace, and FP32
  36.1 MiB. With INT8 the process holds 116 MiB (14%) less than stock after setup and 142 MiB (13%) less after
  the runs. The rest of the process is the other 258.5 MiB of parameters plus about 440 MiB of PyTorch and
  Python at start. Packing the twelve layers takes 139 ms. We did not measure the short peak during setup, when
  the mapped checkpoint and the copies exist at the same time.
- **Quality.** Perplexity over all 280 windows (286,440 scored tokens) is 29.9508 for stock and native FP32 and
  29.9821 for INT8 (+0.10%). This is in line with step 11's emulation (29.9501 and 29.9859, +0.12%). Native FP32
  generates exactly the same 65 tokens as stock for both prompts. INT8 first differs at token 16 (P = 32) and at
  the first token (P = 256). At those points stock's two best logits are only 0.01 and 0.03 apart.
- **One OpenMP runtime.** All 13 OpenMP symbols of the native library bind to the same `libgomp` as PyTorch's.
  Every process of every configuration loads only that file, and each has 36 threads (D-73).

A smoke run on the M2 Pro with 12 threads gives the same ordering. There INT8 is 1.78-1.85x faster than stock at
decode and 1.84-1.89x faster at prefill [step 21, M2 smoke].

## 5. Discussion

### 5.1 Which limit INT8 relieves

Table 5.1 sums up Sections 4.1, 4.7 and 4.8. It lists four regimes for one layer, plus the whole model. For each
it gives the limit that binds, what INT8 changes about it, and the gain we measured.

| Regime | Binding limit | What INT8 changes | Measured gain |
|---|---|---|---|
| Decode, cold weights (M = 1) | DRAM bandwidth | a quarter of the bytes | 4.5-5.8x on both machines with copies of the layer run in turn. Under flush protocols 3.4-6.0x on rome and 1.7-3.8x on turin, depending on the protocol and the node. Inside GPT-2 small on turin 3.2-3.5x for the FFN |
| Decode, warm weights | cache bandwidth and latency | a quarter of the bytes stay in cache | 1.9-7.3x. Small only where both weight sets fit on chip (rome, small layer: 1.9x) |
| Small batch (M = 8-64) | mixed by the roofline. Compute-bound from M = 8 for rome's INT8, from M = 32 for rome's FP32 and from M = 64 on turin. Cold calls stay far below their roof | fewer bytes, a faster multiply-add on turin, fused epilogue | up to 8.9x on turin, 1.9-4.6x on rome |
| Prefill (M = 256) | arithmetic throughput | faster multiply-add *if the ISA has one* | 3.4-4.3x with VNNI-512 (2.5-2.6x with the layers run in turn), 1.6-1.9x with AVX2 |
| Whole GPT-2 small, decode (turin) | the time outside the FFN: attention, LM head, Python | the FFN's 16-17% of a step | 1.14-1.18x over the native FP32 FFN, 1.61-1.74x over stock PyTorch |

*Table 5.1: Summary of Sections 4.1, 4.7 and 4.8, with the accurate recipe and a fair FP32 baseline. The cold
rows cover both step 13 jobs, the four eviction protocols of step 19 and the layer cycling of step 20 (Tables
4.1, 4.2 and 4.7). The in-model FFN speedup and the whole-model row come from Section 4.8.*

The instruction set explains both ends. With VNNI-512 the integer multiply-add runs at 3.6 times the FP32 FMA
rate, so prefill is faster by about that factor. With AVX2 the two rates are equal (1.0x). Prefill is then
faster only because INT8 moves fewer bytes and its kernel blocks registers better, which gives less than 2x.
Someone who only knows that "INT8 is 4x smaller" would predict 4x everywhere. Someone who only knows that "INT8
has faster dot products" would predict gains only at prefill. Both are partly wrong, and the roofline in
Figure 4 shows where each view holds.

### 5.2 What had to change in the code

Section 3 describes the changes, and the measurements rank them.

- **Layout and kernel (up to 3.2x on one core).** We packed the weights so that one vector load matches the
  instruction. We removed the padding rows at M = 1, replaced the sign trick with unsigned activations and a
  compensation term, and widened the kernel to 512 bits. On AVX2 the kernel reaches 97% of the instruction-set
  limit, so only data movement is left to improve.
- **Decomposition (1.8-2.9x alone with cold weights on the NUMA machine).** The default split by rows makes up
  to eight threads read the same column block of the weights. Tiles at most 16 rows tall cut that to one
  thread at M = 8 and two at M = 32. This makes no difference with warm caches. With cold weights at 8-32
  tokens it is one of the two largest levers.
- **Placement (about 2x for FP32, 1.2-2.2x for cold INT8 on rome).** When one thread touches all pages first,
  they all end up on one NUMA node. Together with tiles, a better placement makes cold INT8 2.8-3.9x faster
  than the default at M = 8-32. Under the default cold protocol, interleaving looked like the better fix, and
  having each thread first-touch its own packed weights helped only partly. Part of that difference came from
  the eviction buffer, which `numactl` interleaved as well. Once the eviction buffer is placed locally, per-thread first touch becomes
  the faster placement (0.150 against 0.212 ms at M = 1 on rome, Section 4.4).
- **Epilogue and schedule (about 1.1-1.2x at small M, and static beats dynamic).** Fusing the
  dequantise-bias-GELU epilogue helps when a call takes only tens of microseconds. Dynamic scheduling hurts,
  because the tiles are equal.

### 5.3 What a deployment should do

1. Use INT8 weights for decode on CPUs like these. On both cluster machines the four-times reduction in bytes
   was the main gain at M = 1, and a smoke run on the M2 Pro showed the same ordering. The whole-model check
   covers only GPT-2 small, a batch size of 1, two prompt lengths and one turin node. We did not test other
   CPUs, larger models or batches.
2. Quantise weights per output channel and activations per token, with a zero point. On these machines this
   costs +0.1% perplexity. Its median time is within 1.5% of the default recipe, though single configurations
   vary by more (Section 4.6). Per-tensor activation scales are easy to implement but expensive in
   quality (+6.5% to +31.6%), because a few outlier tokens and channels set the scale.
3. Expect a large prefill gain only on hardware with a fast INT8 multiply-add, such as VNNI or SDOT/SMMLA. On
   AVX2, expect less than 2x, and keep in mind that the quantisation work eats into it.
4. On a machine with several NUMA nodes, split the work into tiles so that few threads share a column block of
   the weights, and let each thread first-touch the weights it reads. On rome this was the fastest combination
   once the cold protocol was controlled, in one job (Section 4.4). Where the layout does not allow it, interleave the pages. Compare against an FP32
   baseline that gets the same care.
5. Measure the FFN's share of the whole step before promising its speedup. With stock PyTorch the FFN is 39-40%
   of a GPT-2 small decode step on turin. With a tuned FP32 FFN it is only 16-17%, so a faster FFN can add at
   most 1.2x there. Most of INT8's gain over stock PyTorch at decode (1.61-1.74x) is already available from a
   good FP32 FFN (1.42-1.48x). The next limit is attention, the LM head and the framework.
6. Expect the memory saving in the weights, not in the whole process. The FFN weights of GPT-2 small shrink
   from 216 to 55 MiB, but the process shrinks by only 13-14%, because the other parameters and the framework
   stay.

### 5.4 Lessons about measuring

The most instructive result is how much the answer depended on the baseline and on the measurement protocol.
A first-touch FP32 baseline made rome's cold-decode gain look like 6.8x instead of a fair 3.4-4.1x. The
midterm's own tile size was the slowest one for FFN shapes. The benchmark's default quantisation recipe looked
fine in speed tests but cost 31.6% perplexity. Cold-cache NUMA numbers moved by up to 30% between two jobs on
the same node.

The cold-cache protocol itself was the largest hidden variable. Where the pages of the eviction buffer lived
made rome's cold decode up to 2.7 times slower and reversed the ranking of two weight placements. The buffer's
page size changed turin's cold decode by 1.75 times. Even the node mattered. Under the same protocol, turin's
cold decode speedup was 3.6x on two nodes and 2.5x on another node of the same model. And flushing the caches
before every call is not what a model does. On turin the timings suggest that it left part of the weights in
cache. It gave a decode speedup of 1.7-3.8x, where running the layers in turn gave 4.5-5.2x. Inside GPT-2 small
the FFN speedup was lower again, 3.2-3.5x, because each call from Python costs about 0.02 ms more. From 64
tokens up the flush let INT8 run 1.5-1.8 times faster than with the layers in turn.

Inside the model, finally, the time outside the FFN changed with the FFN's implementation. Amdahl's law, which
assumes that this time is fixed, was therefore up to 13% low against stock PyTorch. None of these effects is
visible in a single warm-cache table. We found each one by adding a control: a machine with one NUMA node, a
tuned opponent, a second recipe, a repeated job, a second eviction buffer, a third node, layer cycling and the
whole model.

### 5.5 Conclusion

INT8 relieves two different limits. At decode it relieves memory bandwidth. With copies of one layer run in
turn, INT8 is 4.5-5.8x faster than the best FP32 on both machines, at or above the 4x byte ratio. Inside GPT-2
small on turin the FFN gain is 3.2-3.5x, because each call from Python costs about 0.02 ms more. At prefill it relieves arithmetic throughput, but only where the instruction set has a fast INT8
multiply-add. There it gives 3.4-4.3x per layer, or 2.5-2.6x with the layers run in turn. Without such an
instruction it gives 1.6-1.9x.

Getting there needs a kernel built around the data layout, a decomposition that keeps threads from reading the same
weights, and a quantisation recipe chosen for quality. With these, the speed comes at almost no cost in accuracy (+0.1%
perplexity, in emulation and inside the model).

Inside GPT-2 small, the INT8 FFN makes each generated token 1.61-1.74x faster than stock PyTorch. Compared with a
tuned FP32 FFN, the gain is only 1.14-1.18x. Amdahl's law predicts this, because the FFN is then only about a
sixth of the step. Once the FFN is fast, the rest of the model becomes the limit.

Finally, cold-cache measurements must state their eviction protocol, and a flush is not the same as a model's
cache state. Changing only where the eviction buffer lives moved rome's cold decode by 2.7 times. On turin the flush
gave a decode gain of 1.7-3.8x and layer cycling 4.5-5.2x, and the FFN inside the model gained 3.2-3.5x. Each of
these is a valid measurement, but they answer different questions. A benchmark number should say which one it
answers.

## 6. Limitations and future work

### 6.1 Scope

- **FFN only.** Only the FFN is quantised, and only the FFN has native kernels. In the end-to-end runs,
  attention, layer norms, embeddings and the LM head are PyTorch's FP32 operators. They set the floor of 10-11 ms
  per generated token. The perplexity we report is that of a model where only the FFN is INT8. Native attention,
  including the KV cache that dominates long-context decode, was a stretch goal and was not started.
- **Two model sizes with one layer each, and one model end to end.** The kernel timings use the middle layer of
  GPT-2 small and medium, and layer cycling uses copies of that layer. Performance depends on the weight shape,
  not on which layer it is. The accuracy results do vary by layer (Section 4.6), which is why step 10 covers six
  layers. The end-to-end runs use only GPT-2 small, on one turin node, with a batch size of 1 and two prompt lengths.
- **Token counts from 1 to 256, and 1 to 16 threads.** We did not measure longer prompts, batches of several
  sequences or more threads. We did not measure energy or power either.

### 6.2 Measurement limits

- **One node per partition, and one job per number.** On the multi-node machine, cold-cache numbers moved by up
  to 30-43% between two jobs on the same node, and 7 of 80 rows moved by more than 10%. The three processes inside
  one job agreed closely. The orderings and the 2-4x effects are stable, but differences of a few percent are not
  conclusions. A repeat of step 13 (rome on the same node, turin on a different one) reproduced the 24 headline
  speedups of each machine to a median of 3.1% (rome) and 1.7% (turin). A few points moved by 13-32%, namely
  rome's medium cold decode and turin's warm M = 8. On a third node for each machine (step 19, default
  protocol), rome's cold speedups agreed within 12%. Turin's cold decode, however, fell from 3.6x to 2.5x. The
  INT8 call at M = 1 takes 0.039-0.046 ms on the two step 13 nodes and 0.052-0.057 ms on the three other turin
  nodes we used. The CPU model and the FP32 time are the same on all of them.
- **The cold-cache protocol** touches 256 MB before each call. It also evicts the activations. It approximates a
  model whose layers stream through once per token, but it is not a full-model measurement. How it evicts
  matters (Section 4.4). Dirty lines, the eviction buffer's NUMA placement and its page size change cold times by
  up to 2.7x on rome and 1.75x on turin. Step 19 re-measured both sides under four protocols, in one job per
  machine (Table 4.2). From M = 64 up the speedups changed by at most 20%. Rome's cold decode stayed at 4.0-4.9x,
  and turin's spanned 1.7-3.8x. Some turin cold timings imply more than the measured read ceiling of 180 GB/s
  (234-240 GB/s). Step 20 replaced the flush by running the layers in turn (Section 4.7). On rome the protocols
  agree with it. On turin the timings suggest that they leave part of the weights in cache. Layer cycling uses
  copies of one layer, and it reads the attention-sized buffer without computing on it. Inside GPT-2 small the
  FFN speedup was 3.2-3.5x, lower than in either benchmark (Section 4.8). We did not collect hardware counters,
  so cache hits are inferred from timings.
- **The microbenchmark peaks are upper bounds**, because they do no loads and no epilogue. The 1 GB read test is a
  lower bound on what the memory system delivers. The DRAM roof is therefore accurate to about 15%.
- **The Apple machine is a development machine.** It has no thread pinning and runs background load. We
  therefore repeated its kernel comparison with five alternating processes per cell (step 16). SDOT wins every
  cell on one core and 11 of 12 on eight threads, where the ratios are less stable. Its steps 02-04 predate the
  final code, and the ARC numbers are the reference.
- **Accuracy by emulation, later confirmed in the model.** Step 11 computes perplexity with a PyTorch emulation of
  the INT8 pipeline. We checked the emulation against the C++ outputs, and it agrees to 1e-7 in 42 of 48 cases and
  to 2.4e-4 in the rest. Step 21 repeats the measurement for GPT-2 small with the native kernels and gets 29.9821,
  against the emulation's 29.9859. The windows do not overlap, so the absolute perplexities are higher than with
  a sliding window [22]. The FP32 versus INT8 comparison is still like for like.
- **The end-to-end run happened once.** Step 21 ran in one job on one node, with the native kernels picked on the
  same node 20 minutes earlier. The medians of its three processes per configuration differ by up to 7.7% (stock,
  32-token prompt: 17.72, 19.07 and 18.68 ms per token). Every speed ordering holds between single processes,
  except native FP32 against stock for the 256-token prompt. The 95th percentile, at most 4.5% above the median,
  describes the spread between tokens inside one process, not between processes. We did not measure how it varies between nodes. Memory is the private memory after setup and
  after the runs. We did not measure the short peak during setup, when the mapped checkpoint and the copies exist
  at the same time. Each native FFN time includes about 0.02 ms of call overhead from the Python wrapper and
  `ctypes`.

### 6.3 Results explained late, and what is still open

Four results looked unexplained until the follow-up steps 16-20:

- *Block placement trailed interleaving at cold M = 1, and rome's cold decode ran at about a fifth of the DRAM
  read ceiling* (21-24% of 125 GB/s, Section 4.3). Both came mostly from the cold-cache protocol. The main
  thread zeroed the eviction buffer, so the buffer inherited the process's page policy. Changing the weights'
  placement with `numactl` therefore also changed the eviction buffer's placement. With a worker-local eviction
  buffer, block placement is the fastest. The cold call is then within 15% of a bare cold read of its weights
  (Section 4.4, step 18, D-66). The page-level check of step 14 had already shown that the weights themselves
  were placed correctly. The bare-read probe of step 15 had shown that DRAM and fork/join were not the limit.
- *Block placement looked faster when warm on turin* (6-17% in step 14). This did not reproduce in step 17,
  where all placements are within 10% (D-65).
- *SDOT against SMMLA on the M2.* A paired re-check confirmed that SDOT is faster, and `auto` now selects SDOT
  there (step 16, D-64).
- *Turin cold timings above the DRAM read ceiling, and turin's protocol-dependent cold decode.* The most likely
  explanation is that part of the weights survives the 256 MB eviction on that machine. With the layers run in
  turn, FP32 reads its weights at 121-137 GB/s instead of 156-252 GB/s, and the decode speedup is 4.5-5.4x on
  two nodes (Section 4.7, step 20). This is an inference from timings, because we collected no hardware
  counters.

Still open:

- Why the eviction buffer's placement (rome) and page size (turin) have such large effects. Remote write-backs
  of dirty lines and the TLB state after the flush are plausible mechanisms. We collected no hardware counters,
  so we do not claim either one.
- Why turin's cold INT8 decode takes 0.039-0.046 ms on two nodes and 0.052-0.057 ms on three others of the same
  model, while FP32 takes the same time on all of them.
- Why INT8 on turin is 1.5-1.8x slower with the layers run in turn than under any flush protocol from M = 64 up.
  This is more than its extra weight traffic explains (Section 4.7).
- Why the time outside the FFN in GPT-2 depends on which FFN runs. It is 11.3-11.5 ms per decode step with
  PyTorch's FFN and 10.2-11.1 ms with the native ones. This makes Amdahl's law up to 13% low against stock
  PyTorch (Section 4.8).
- What causes the short-lived warm differences between placements on turin.

### 6.4 Future work

1. **Native attention and LM head.** In the end-to-end runs they take 10-11 ms of the 11-13 ms per generated
   token, so they are now the limit. Quantised attention and a quantised KV cache would matter most for long
   contexts.
2. **Static (calibrated) activation scales.** These would remove the range scan in every call, and we could
   compare them with the dynamic scales used here. Outlier-aware methods, such as smoothing or per-group scales,
   would help where per-token scales are not enough [11, 19, 20].
3. **A NUMA-aware loader for all variants.** Each column block of the FP32 and INT8 weights would be placed by
   the thread that reads it, replacing `numactl --interleave`. This needs the weights to be repacked, because a
   thread's block of a row-major matrix is smaller than a page.
4. **Other instruction sets and sizes.** Examples are ARM server cores with SMMLA, AMX on recent Intel parts
   [13], and larger models whose weights never fit in cache.
5. **Hardware counters.** TLB, remote-memory and L3 counters could explain the eviction effects of Section 4.4,
   the difference between turin nodes, and INT8's slowdown on turin with the layers run in turn.
6. **Larger end-to-end runs.** These would cover GPT-2 medium and larger models, batches of several sequences,
   rome as a second machine, and the peak memory while loading.

## 7. Reproducibility

### 7.1 Repository layout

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

### 7.2 What every result folder contains

Each result folder holds a copy of the step script and `commands.txt`, which lists every command, shell-quoted,
with its exit code. The `logs/` folder has the stdout and stderr of every run. `env.txt` records the date, host,
CPU, compiler and flags, the loaded modules, the OpenMP and OpenBLAS environment, the cache topology and a
SHA-256 hash of every source file. The folder also holds the CSVs, the derived tables, and `summary.txt` with the
findings and caveats (D-30, D-36). Re-running a step moves the previous folder aside instead of deleting it.

### 7.3 Build, test, run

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

### 7.4 The experiments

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

## References

<div class="references">

[1] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam and D. Kalenichenko. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition* (CVPR), pp. 2704-2713, 2018.

[2] H. Wu, P. Judd, X. Zhang, M. Isaev and P. Micikevicius. Integer quantization for deep learning inference: principles and empirical evaluation. arXiv:2004.09602, 2020.

[3] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin. Attention is all you need. In *Advances in Neural Information Processing Systems 30* (NeurIPS), 2017.

[4] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever. Language models are unsupervised multitask learners. OpenAI technical report, 2019.

[5] S. Williams, A. Waterman and D. Patterson. Roofline: an insightful visual performance model for multicore architectures. *Communications of the ACM* 52(4), pp. 65-76, 2009.

[6] S. Merity, C. Xiong, J. Bradbury and R. Socher. Pointer sentinel mixture models. In *Proc. International Conference on Learning Representations* (ICLR), 2017.

[7] Z. Xianyi, W. Qian and Z. Yunquan. Model-driven level 3 BLAS performance optimization on Loongson 3A processor. In *Proc. IEEE 18th International Conference on Parallel and Distributed Systems* (ICPADS), pp. 684-691, 2012. OpenBLAS: <https://www.openblas.net>

[8] J. D. McCalpin. Memory bandwidth and machine balance in current high performance computers. *IEEE Computer Society Technical Committee on Computer Architecture (TCCA) Newsletter*, pp. 19-25, December 1995.

[9] T. Wolf, L. Debut, V. Sanh et al. Transformers: state-of-the-art natural language processing. In *Proc. 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (EMNLP), pp. 38-45, 2020.

[10] A. Paszke, S. Gross, F. Massa et al. PyTorch: an imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32* (NeurIPS), 2019.

[11] E. Frantar, S. Ashkboos, T. Hoefler and D. Alistarh. GPTQ: accurate post-training quantization for generative pre-trained transformers. In *Proc. International Conference on Learning Representations* (ICLR), 2023.

[12] K. Goto and R. A. van de Geijn. Anatomy of high-performance matrix multiplication. *ACM Transactions on Mathematical Software* 34(3), article 12, 2008.

[13] Intel Corporation. *Intel 64 and IA-32 Architectures Software Developer's Manual*, volume 2 (instruction set reference: VPMADDUBSW, VPMADDWD, VPDPBUSD).

[14] Arm Ltd. *Arm Architecture Reference Manual for A-profile architecture* (SDOT, SMMLA).

[15] D. Hendrycks and K. Gimpel. Gaussian error linear units (GELUs). arXiv:1606.08415, 2016.

[16] S. L. Moshier. *Methods and Programs for Mathematical Functions*. Ellis Horwood, 1989 (the Cephes library).

[17] OpenMP Architecture Review Board. *OpenMP Application Programming Interface*, version 5.2, 2021.

[18] A. Kleen. A NUMA API for Linux. Novell technical white paper, 2005 (libnuma and numactl).

[19] T. Dettmers, M. Lewis, Y. Belkada and L. Zettlemoyer. LLM.int8(): 8-bit matrix multiplication for transformers at scale. In *Advances in Neural Information Processing Systems 35* (NeurIPS), 2022.

[20] G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth and S. Han. SmoothQuant: accurate and efficient post-training quantization for large language models. In *Proc. 40th International Conference on Machine Learning* (ICML), PMLR 202, 2023.

[21] G. M. Amdahl. Validity of the single processor approach to achieving large scale computing capabilities. In *Proc. AFIPS Spring Joint Computer Conference*, pp. 483-485, 1967.

[22] Hugging Face. Perplexity of fixed-length models. Transformers documentation, <https://huggingface.co/docs/transformers/perplexity>

</div>
