# 2. Experimental setup

## 2.1 Machines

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
[@openblas2012] and libgomp (D-38). On turin, the assembler of that toolchain cannot encode AVX-VNNI. The
256-bit `vpdpbusd` therefore runs in its AVX-512 encoding (`-mno-avxvnni`, D-41).

## 2.2 Measured machine ceilings

The roofline analysis in Section 4.3 uses ceilings we measured on each machine instead of vendor figures
(D-49). We measured the peak rate of every multiply-accumulate form the kernels use, with loops that only touch
registers (`ffn_peak`). We also measured read bandwidth as a function of working-set size (`ffn_membw`), ran the
course's copy of the STREAM benchmark [@mccalpin1995], and timed the OpenMP fork/join cost.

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

## 2.3 Workloads

The unit of work is one GPT-2 FFN (Section 3.1). We use layer 6 of GPT-2 small (768 x 3072, 18.9 MB in FP32,
4.7 MB in INT8) and layer 12 of GPT-2 medium (1024 x 4096, 33.6 MB in FP32, 8.4 MB in INT8). These are the
middle layers of the two models, and they also have the strongest activation outliers (D-40). The weights and
the FFN inputs come from a PyTorch forward pass over a fixed public-domain text. We keep PyTorch's FFN output to
check our results against (D-18, D-22). The token counts are M = 1, 8, 32, 64, 128 and 256, from decode to
prefill, with 1 to 16 threads.

Two later experiments go beyond a single layer. Layer cycling (step 20, Section 4.7) calls 12 or 24 copies of
the same layer in turn. These are the numbers of blocks in GPT-2 small and medium. The end-to-end runs (step 21,
Section 4.8) use the whole GPT-2 small model from Hugging Face transformers [@wolf2020] on PyTorch
[@paszke2019]. They use prompts of 32 and 256 tokens from the WikiText-2 test split, and each prompt is followed
by 64 generated tokens.

## 2.4 Measurement protocol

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
  perplexity on the WikiText-2 test set [@merity2017], using non-overlapping 1024-token windows as in the
  evaluation of GPTQ [@frantar2023]. For this, every block's FFN is replaced by an emulation of our C++ INT8
  pipeline, which we checked against the C++ outputs (step 11, D-56).
- **End to end.** Each GPT-2 configuration runs in its own process. A process does 2 warm-up runs and 5 timed
  runs, each with one prompt call and 64 decode steps. We run three processes per configuration in alternating
  order and report the median over processes of each process's median. Every block's MLP is timed inside the
  same runs, so the FFN's share comes from the very runs it is compared with. Memory is the process's private
  resident memory (`RssAnon`) after setup and after the runs. Perplexity runs in separate processes over all
  1024-token windows of the WikiText-2 test set (D-70).

## 2.5 Variation and reproducibility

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
