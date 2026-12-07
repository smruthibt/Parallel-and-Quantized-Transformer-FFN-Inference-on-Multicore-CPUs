# Abstract and 1. Introduction

> Draft. Citations are marked [cite]: add the bibliography entries (the decisions log refers to the
> GPTQ and SmoothQuant papers' evaluation protocol and to the Hugging Face perplexity guide, D-56). Numbers
> are those of Section 4; re-check them when the report is finalised.

## Abstract

We study INT8 against FP32 inference of the GPT-2 feed-forward block (FFN) on multicore CPUs, built on the
FP32 GEMM work of the course midterm. On two 16-core AMD machines that differ in the INT8 multiply-add
instruction (Zen 2 with AVX2, Zen 5 with AVX-512 VNNI) we measure, for token counts from 1 (decode) to 256
(prefill), which hardware limit INT8 relieves. With cold weights, decode on the Zen 2 machine is bandwidth-
bound and INT8 is 3.4-5.6 times faster than the best FP32, about the ratio of the bytes moved, under every
cache-eviction protocol we tested; on Zen 5 the INT8 decode call takes only 35-90 microseconds and its gain,
1.7-3.8 times, depends on how the caches were emptied and on the node. At prefill the gain is a compute result
that depends on the instruction set: 3.4-4.3 times with VNNI-512, 1.6-1.9 times with AVX2, where INT8 and FP32
multiply-adds run at the same rate. Reaching these numbers required redesigning the kernels (x86 broadcast
layout, unsigned activations with compensation, 512-bit registers, one instance per row count: up to 3.2 times
over a first kernel), splitting columns instead of rows so that each weight is read once (2.8-3.9 times when
the weights are cold), and a fair, NUMA-aware FP32 baseline, which cut the apparent cold-decode gain on one
machine from 6.8 to 3.4-4.1 times. A control on the cold-cache protocol itself showed that where the eviction
buffer's pages live changes cold decode times by up to 2.7 times and reverses the ranking of two weight
placements, so cold numbers must name their protocol; re-measured under four protocols, the speedups from 64
tokens up change by at most 20%. The quantisation recipe decides quality, not speed: per-channel weights with
asymmetric per-token activations cost +0.1% WikiText-2 perplexity at no speed penalty, while the common per-
tensor activation scale costs +6.5% (GPT-2 medium) to +31.6% (GPT-2 small).

## 1. Introduction

Language-model inference on CPUs alternates between two regimes. Generating one token (decode) multiplies a
single activation row by every weight matrix, so each weight is used once per call and the call is limited by
memory bandwidth; processing a prompt (prefill) reuses each weight for many tokens and is limited by
arithmetic throughput. Quantising weights and activations to 8-bit integers is the standard way to speed up
both: it moves a quarter of the bytes and, on hardware with integer dot-product instructions, multiplies
faster than floating point [cite]. Yet the benefit is usually reported as one number. This project asks the
finer question:

> For a transformer feed-forward block on a multicore CPU, **which hardware limit does INT8 relieve at each
> token count, how must the kernel, the data layout and the parallel decomposition change to exploit it, and
> what does it cost in accuracy?**

We study the FFN (about two thirds of a GPT-2 block's parameters) because it consists of two large matrix
multiplications with a GELU in between: the part of the model where weight traffic and arithmetic throughput
matter most, and small enough to be implemented and analysed completely. The FP32 optimisation of the same
matrix multiplication was the subject of the course midterm; we do not re-derive it. The midterm's optimised
kernel (adapted to FFN shapes) and OpenBLAS are the FP32 baselines, and the new work is everything INT8
specific: the quantisation scheme, the packed layouts and micro-kernels, the changes to the parallel
decomposition, the roofline analysis, and the accuracy evaluation.

**Contributions.**

1. A controlled comparison of FP32 and INT8 FFN inference on two 16-core cluster machines (plus an Apple
   laptop for the ARM kernels and the accuracy study), seven variants, and token counts 1 to 256, with warm and cold caches, in which both sides get equal tuning
   effort (Sections 3.1, 3.7, 4.1).
2. An INT8 kernel family for x86 (AVX2, AVX-512 VNNI 256- and 512-bit) and ARM (SDOT, SMMLA) whose design
   steps are each measured (Sections 3.4, 4.2).
3. A roofline analysis built on measured, not nominal, compute and bandwidth ceilings, which shows that INT8
   relieves DRAM bandwidth at decode and multiply throughput at prefill only where the ISA provides it
   (Sections 2.2, 4.3).
4. Evidence that the parallel decomposition matters as much as the arithmetic when weights are cold on a
   machine with several NUMA nodes, that an unfair FP32 baseline can overstate the INT8 gain by two thirds or more,
   and that the eviction protocol of a cold-cache benchmark can change cold times by up to 2.7 times and reverse
   a placement ranking (Sections 4.1, 4.4).
5. A quantisation-quality evaluation at the level of FFN error and WikiText-2 perplexity, showing that the
   recipe decides quality and costs nothing in speed (Section 4.6).

**Relation to the midterm.** The midterm studied an FP32 GEMM; the FFN contains two such multiplications, so
FFN shapes (rectangular, down to one row) with an INT8 pipeline on top are the extension. The proposal's
overlap with the midterm was raised in feedback, and the project was reshaped accordingly (D-01): the novelty
is the INT8-specific analysis, not a faster FP32 GEMM.

**Organisation.** Section 2 describes the machines and the measurement protocol, Section 3 the implementation,
Section 4 the results, Section 5 what they mean for a deployment, Section 6 the limitations, and Section 7 how
to reproduce everything.
