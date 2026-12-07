# Abstract and 1. Introduction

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
speed up both [@jacob2018; @wu2020]. INT8 moves a quarter of the bytes. On hardware with integer dot-product
instructions it also multiplies faster than floating point. Yet the benefit is usually reported as a single
number. This project asks a more detailed question:

> For a transformer feed-forward block on a multicore CPU, **which hardware limit does INT8 relieve at each
> token count? How must the kernel, the data layout and the parallel decomposition change to use it? What
> does it cost in accuracy? And how much of the gain reaches the whole model?**

We study the FFN, the feed-forward network of the transformer [@vaswani2017]. It holds about two thirds of a
GPT-2 block's parameters [@radford2019] and consists of two large matrix multiplications with a GELU in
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
3. A roofline analysis [@williams2009] built on measured ceilings instead of vendor figures. It shows that INT8
   relieves DRAM bandwidth at decode. It relieves multiply throughput at prefill only where the instruction
   set allows it (Sections 2.2, 4.3).
4. Evidence that with cold weights on a machine with several NUMA nodes, the parallel decomposition matters as
   much as the arithmetic. An unfair FP32 baseline can overstate the INT8 gain by two thirds or more. The way a
   cold-cache benchmark flushes the cache can change cold times by up to 2.7 times and reverse the ranking of
   two weight placements (Sections 4.1, 4.4).
5. A quality evaluation based on the FFN's output error and on WikiText-2 [@merity2017] perplexity. It shows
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
