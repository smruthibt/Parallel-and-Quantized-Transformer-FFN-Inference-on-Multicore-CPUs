# 2. Experimental setup

> Draft of report section 2. Numbers marked [check] must be re-verified against `results/` when the report
> is finalised; "step NN" refers to `results/NN_*/` and `scripts/steps/NN_*.sh`.

## 2.1 Machines

Final measurements were taken on two exclusive nodes of the NC State ARC cluster, chosen because they
differ in exactly the properties the study is about: the INT8 multiply-add instruction and the memory
system. A third machine, an Apple laptop, was used for development and for the accuracy experiments.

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

*Table 2.1: machines. Measured ceilings are in Table 2.2.* [check against `results/00_build_and_tests-*/summary.txt`]

Rome has no AVX-512 and no VNNI, so its INT8 multiply-accumulate has the same rate as FP32 FMA; turin has
VNNI-512; the M2 has dot-product instructions. The cluster nodes are used exclusively (`--exclusive --mem=0`),
with `OMP_PLACES=cores OMP_PROC_BIND=spread` as in the midterm harness (D-35); macOS cannot pin threads, so
Mac timings are development data only (D-28). Code is built on the compute node with GCC 12.4.0,
`-O3 -march=native -ffp-contract=fast`, and linked against OpenBLAS 0.3.21 and libgomp (D-38). On turin the
assembler of that toolchain cannot encode AVX-VNNI, so the 256-bit `vpdpbusd` runs in its AVX-512 encoding
(`-mno-avxvnni`, D-41).

## 2.2 Measured machine ceilings

The roofline analysis (Section 4.3) uses ceilings measured on each machine, not vendor figures (D-49): the
peak of every multiply-accumulate form the kernels use (register-only loops, `ffn_peak`), read bandwidth as a
function of working-set size (`ffn_membw`), the course STREAM benchmark, and the OpenMP fork/join cost.

| | rome | turin |
|---|---|---|
| FP32 FMA peak, 16 cores | 827 GMAC/s (ymm) | 1831 GMAC/s (zmm) |
| INT8 multiply-add peak, 16 cores | 813 GMAC/s (maddubs+madd) | 6599 GMAC/s (`vpdpbusd` zmm) |
| INT8 : FP32 compute ratio | **1.0x** | **3.6x** (3.8x per core) |
| DRAM read bandwidth, 16 cores | 125 GB/s | 180 GB/s |
| STREAM triad | ~100 GB/s | ~126 GB/s |
| Aggregate L3 read bandwidth | ~1.05 TB/s | 1.2-1.5 TB/s |
| OpenMP fork/join, 16 threads | 4.3 us | 2.7 us |

*Table 2.2: ceilings measured in step 07* [check]. The M2 Pro's performance cores reach 216 GMAC/s for SDOT
and for SMMLA against 50 GMAC/s for FP32 FMA, a ratio of 4.3x.

The compute ratio is the central fact: it is 1.0x on Zen 2, 3.6x on Zen 5 and 4.3x on the M2. Whatever
speedup INT8 shows beyond that must come from moving fewer bytes.

## 2.3 Workloads

The unit of work is one GPT-2 FFN (Section 3.1): GPT-2 small layer 6 (768 x 3072; 18.9 MB FP32, 4.7 MB INT8)
and GPT-2 medium layer 12 (1024 x 4096; 33.6 MB FP32, 8.4 MB INT8), the middle layer of each, which also has
the strongest activation outliers (D-40). The weights and the FFN inputs come from a PyTorch forward pass over
a fixed public-domain text; the PyTorch FFN output is kept for checking (D-18, D-22). Token counts are
M = 1, 8, 32, 64, 128 and 256 (decode to prefill), with 1 to 16 threads.

## 2.4 Measurement protocol

- **Statistic.** Every configuration runs 3 warm-up and 20 timed repetitions in one process; the reported
  value is the median, with p10, p90 and the coefficient of variation recorded (D-21). Each variant runs in
  its own process (D-26).
- **What is timed.** A call includes dynamic activation quantisation, both GEMMs, the epilogues and the
  requantisation of the hidden activations. One-time weight quantisation and packing are reported separately
  (D-07).
- **Warm and cold.** "Warm" repeats the call back to back, so the weights are cache-resident if they fit.
  "Cold" touches a 256 MB buffer on every core before each repetition (larger than the last-level cache of
  every machine), so the weights must come from DRAM, as for a model whose layers stream through once per
  token (D-52). The flush also evicts the activations. This default protocol writes one byte per cache line,
  so it leaves dirty lines whose write-back overlaps the timed call, and its buffer is zeroed by the main
  thread, so its pages follow the process's placement policy. Both details turned out to matter
  (Section 4.4): `--flush-mode=read` (evict by reading) and `--flush-place=mapped|local` (a base-page
  eviction buffer, touched serially or by each evicting thread) control them (D-65, D-66). Unless stated
  otherwise, cold numbers use the default protocol, for FP32 and INT8 alike; step 19 repeats the cold
  comparison under four protocols (Section 4.1, Table 4.2).
- **Best configuration.** The speedups of Section 4 compare the fastest configuration of each side (any
  thread count, decomposition and tile size), so that neither side is held back by its tuning. For FP32 this
  includes the midterm kernel at several tile sizes, OpenBLAS, and, on the NUMA machine, interleaved pages
  (D-33, D-51; step 13).
- **Accuracy.** Quantisation error is measured on all 256 captured tokens of six layers (step 10), and
  perplexity on the WikiText-2 test set with every block's FFN replaced by an emulation of the C++ INT8
  pipeline that was checked against the C++ outputs (step 11, D-56).

## 2.5 Variation and reproducibility

Between processes of the same configuration the median varies by 0.1% to 10% (CV), the noisiest case being
the 30 us, 16-thread INT8 decode (step 08). Between two jobs on the same node the cold-cache, multi-node
numbers moved by up to 30-43% in a few configurations (step 12), while ratios inside one job were stable; the
text states when a conclusion rests on a single job. The headline comparison (step 13) was run twice: the 24
speedups of each machine agree to a median of 3.1% (rome, same node) and 1.7% (turin, different node of the
same model). Every experiment is a script that records the exact
commands and exit codes, the stdout and stderr of every run, a machine and source snapshot (including a hash
of every source file) and the CSV it produced, in `results/<step>[-<partition>]/` (D-30, D-36); the figures
are regenerated from those CSVs by `scripts/make_figures.py`.
