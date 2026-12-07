# 4. Results

> Draft of report section 4. Figures are in `figures/` (regenerate with `python3 scripts/make_figures.py`);
> every number comes from the `summary.txt` or table of the step named in brackets. Numbers marked [check]
> should be re-verified when the report is finalised.

## 4.1 How much faster is INT8, and why it depends on the token count

Figure 6 compares `opt_int8` with the best FP32 configuration, for the accurate quantisation recipe and with
the FP32 variants given interleaved pages so that they are not held back by NUMA placement (Section 2.4;
step 13). Table 4.1 gives the speedups for GPT-2 medium; the small layer follows the same pattern.

| | rome warm | rome cold | turin warm | turin cold |
|---|---|---|---|---|
| M = 1 (decode) | 7.3x | 4.1x | 6.7x | 3.6x |
| M = 8 | 4.4x | 4.2x | 5.1x | 6.0x |
| M = 32 | 3.7x | 2.7x | 7.3x | 6.8x |
| M = 64 | 3.2x | 2.6x | 8.7x | 8.8x |
| M = 256 (prefill) | 1.9x | 1.7x | 4.3x | 3.4x |

*Table 4.1: INT8 speedup over the best FP32, GPT-2 medium layer 12, 16 threads* [step 13, first job].
For GPT-2 small: rome 1.9x warm and 4.4x cold at M = 1, 1.8x at M = 256; turin 3.7x warm and 3.4x cold at
M = 1, 3.4-3.7x at M = 256 [step 13, small].

A second job (rome on the same node, turin on a different node) reproduces the 24 headline points of each
machine to a median change of 3.1% (rome) and 1.7% (turin); 4 and 2 points move by more than 10%, the
largest being rome's medium-layer cold decode (4.1x to 3.4x at M = 1) and turin's warm M = 8 (5.1x to 6.7x)
[step 13 repeat]. Where the text quotes a range it spans both jobs.

**The cold columns under other eviction protocols.** Table 4.1's cold columns use the benchmark's default
eviction protocol (Section 2.4), and Section 4.4 shows that the protocol changes INT8's cold time by up to
2.7x. Step 19 therefore re-ran both sides under four protocols in one job per machine: write or read
eviction, with the original eviction buffer (`main`, the default) or a worker-local base-page buffer
(`local`); the same FP32 configurations as step 13, the accurate recipe, 16 threads, three processes per
configuration (D-67).

| medium layer, cold | rome write `main` | read `main` | write `local` | read `local` | turin write `main` | read `main` | write `local` | read `local` |
|---|---|---|---|---|---|---|---|---|
| M = 1 (decode) | 4.0x | 4.0x | 4.9x | 4.8x | 2.5x | 3.8x | 1.7x | 2.8x |
| M = 8 | 4.0x | 3.7x | 4.1x | 4.3x | 6.5x | 6.7x | 2.6x | 3.8x |
| M = 32 | 2.4x | 2.7x | 2.5x | 2.9x | 6.6x | 7.4x | 4.4x | 5.6x |
| M = 64 | 2.6x | 2.6x | 2.6x | 2.8x | 8.9x | 8.6x | 7.8x | 7.9x |
| M = 256 (prefill) | 1.7x | 1.6x | 1.6x | 1.6x | 4.1x | 3.9x | 3.9x | 3.7x |

*Table 4.2: INT8 speedup over the best FP32 with cold weights, by eviction protocol; GPT-2 medium layer 12,
16 threads, median of three processes* [step 19; one job per machine, rome node c20, turin node c2].

- **Rome:** the default protocol reproduces Table 4.1 within 12% on a different node. FP32 does not react to
  the protocol (0.94-0.99 ms at M = 1), while INT8 gains from the worker-local eviction buffer, so cold
  decode rises from 4.0x to 4.8-4.9x (small layer: 4.0-5.6x). From M = 64 up the four protocols agree within
  10%.
- **Turin, M >= 64:** the protocol changes the speedup by at most 15% for the medium layer and 20% for the
  small one, and by at most 10% at M = 256.
- **Turin, M = 1-32:** the protocol changes the speedup by up to 2.5 times. The INT8 calls at M = 1-8 take
  only 35-110 us, and a base-page eviction buffer slows them far more than FP32 (M = 8: INT8 0.053 to
  0.112 ms, FP32 0.341 to 0.297 ms), the page-size effect of Section 4.4. Cold decode spans 1.7-3.8x (medium)
  and 1.9-2.9x (small).
- **Turin cold decode also depends on the node.** Under the default protocol INT8 at M = 1 took 0.039-0.046 ms
  on the two nodes of step 13 (c27, c58) and 0.052-0.057 ms on the three nodes of every other turin job (c1,
  c2, c4; steps 06 and 17-19), while FP32 took the same time (0.142 ms on c27, 0.144 ms on c2) [steps 06, 13,
  17-19]. The
  CPU model is the same and the cause was not identified. Table 4.1's 3.6x is therefore the high end; on
  node c2 the same protocol gives 2.5x.
- **Some turin cold timings exceed the measured DRAM read ceiling** of 180 GB/s (Table 2.2): FP32 at M = 1
  moves 33.6 MB in 0.14 ms (234 GB/s) and INT8 under read eviction 8.4 MB in 0.035 ms (240 GB/s). Either part
  of the weights survives the 256 MB eviction on this machine or the 1 GB read test understates short
  transfers, so turin cold times at small M may include cache hits.

Three regimes appear, and the hardware explains each:

1. **Decode with cold weights (M = 1) is a byte-ratio result on rome; on turin it depends on the protocol and
   the node.** Each weight is used once per call and INT8 moves a quarter of the bytes. On rome both sides
   move their weights at about the same rate (34 GB/s each at M = 1 under the default protocol, step 19), and
   INT8 is 3.4-4.1x (medium) and 4.4-4.5x (small) faster over the two step 13 jobs, 4.0-4.9x and 4.0-5.6x over
   the four protocols of step 19. On turin the INT8 decode call takes only 35-90 us (medium layer). In step 06
   both sides ran close to the DRAM read ceiling (the best FP32 167-204 GB/s of weights, `opt_int8` 160 GB/s,
   against 180 GB/s), and step 13 gave 3.4-3.6x, but over the protocols of step 19 the gain is 1.7-3.8x
   (medium) and 1.9-2.9x (small).
2. **Prefill (M = 256) is a compute result, and only where the ISA allows it.** Turin's VNNI-512 multiply-add
   is 3.6 times the FMA peak, and the measured speedup at M = 256 is 3.4-4.3x. Rome's AVX2 INT8 sequence has
   exactly the FP32 FMA rate (Table 2.2), yet INT8 is still 1.6-1.9x faster there under every protocol: the
   arithmetic is no faster, so the gain comes from the four-times smaller weights and from register blocking.
3. **In between, per-call overhead dominates.** At M = 8-64 the roofline says the call is memory-bound, but
   a run takes only 30-300 us, and fork/join, quantisation and the epilogue cost a visible fraction; turin's
   best ratios (up to 8.9x at M = 64) occur here.

The sensitivity of these numbers to the FP32 baseline is itself a result. With the default first-touch page
placement, rome's cold decode looked like 6.8x (medium), more than the byte ratio, because the FP32 kernels run twice
as slowly when all weight pages sit on one NUMA node (Section 4.4); Figure 1 shows those earlier numbers and
Figure 6 the fair ones. The tuned FP32 opponent matters as well: the midterm kernel's own tile size for Rome
(256) is the slowest choice for FFN shapes, 3.5 times slower than a 64-wide tile at M = 256 [step 03].

## 4.2 The kernels

Figure 4 compares the optimised INT8 kernels on the medium layer; the numbers below are from the tables of
step 05 for the small layer, and the medium layer shows the same picture.

**Zen 5 (VNNI).** Each step of the kernel redesign (Section 3.4) pays where it should [step 05, turin]:
one kernel instance per row count removes the zero-padding rows and gains 1.7-2.2x at M = 1 on one core;
dropping the sign trick for unsigned activations plus compensation raises the GEMM from 253 to 354 GOP/s at
the same 256-bit width (1.4x); 512-bit registers raise it to 625 GOP/s (1.77x), 61% of the measured
single-core `vpdpbusd` peak of 1016 GOP/s. Overall `x86_vnni512` is 2.0-3.2x faster than the first x86 kernel
on one core and 1.5-3.0x on 16 cores. At M = 1 the 256-bit and 512-bit versions are within 20% of each
other: decode is bound by moving the weights, so the wider multiply buys nothing.

**Zen 2 (AVX2).** The redesign gains 2x at M = 1 (the padding rows) but only 1.13-1.20x at M >= 8, because
both kernels issue the same two multiply instructions per 32 multiply-adds, which run at the FP32 FMA rate:
the GEMM reaches 99 GOP/s, 97% of the single-core `vpmaddubsw` peak of 102 GOP/s [step 05, rome]. The kernel
is at the limit of the instruction set; the remaining INT8 advantage on this machine is data movement.

**Apple M2 Pro (NEON).** SDOT and SMMLA both reach 216 GMAC/s per core, 4.3 times the FP32 FMA rate. On one
core the SDOT 4x4 kernel is 1.2-1.3x faster than the SMMLA 4x8 kernel (79% of the SDOT peak) [step 05, M2;
development machine]. Because the first comparison was within noise at 8 threads, it was repeated with five
separate processes per kernel in alternating order, both model sizes, M = 1-256 and 80 timed repetitions
(step 16): SDOT is faster in all 12 cells on one core (geometric mean of the per-cell median ratios 1.24x)
and in 11 of 12 on eight threads (1.08x; the exception is the medium layer at M = 64, 0.82x). The `auto`
kernel therefore selects SDOT on this machine (D-64); other ARM CPUs, which were not measured, keep the
previous order. The portable scalar kernel is 3-10x slower than any SIMD
kernel on the x86 machines (2-3x on the M2).

## 4.3 Which limit binds: the roofline

Figure 5 places the measured throughput of the whole FFN on a roofline built from the measured ceilings of
Table 2.2, with arithmetic intensity counted on weight bytes (FP32: M/2, INT8: 2M operations per byte).
The figure uses the step 06 data (default page placement) [step 07].

- **Turin, cold decode (M = 1):** memory-bound. The roof is 90 GOP/s for FP32 and 361 GOP/s for INT8, and the
  measured values are 83-102 (93-113%) and 319-321 GOP/s (88-89%): both run at the DRAM limit, and INT8's
  four-times higher intensity is exactly its gain. This holds for the default protocol, whose eviction
  buffer is backed by huge pages (step 18); with a base-page eviction buffer the same INT8 call is 1.75x slower
  (Section 4.4), and Table 4.2 shows what that does to the speedup.
- **Turin, M >= 64:** compute-bound; FP32 reaches 20-51% of the FMA-512 peak and INT8 30-49% of the VNNI-512
  peak for the whole FFN including GELU and requantisation (the INT8 GEMM alone reaches 61% of the
  single-core peak, Section 4.2).
- **Rome, warm:** INT8 reaches 80-91% of the compute roof at M >= 64 against 42-46% for FP32 at M >= 128:
  the AVX2 kernel is at the instruction-set limit.
- **Rome, cold, default placement:** far below the DRAM roof (M = 1: FP32 13-14%, INT8 21-24%). This is not
  the DRAM. Part of it is the placement and decomposition effect of Section 4.4, and much of the rest is the
  cold-cache protocol: with the eviction buffer first-touched by the threads that later evict through it,
  block placement and tiles, the INT8 call at M = 1 takes 0.150 ms instead of 0.41 ms, within 15% of a bare
  cold read of the same 8.4 MB in the same thread layout (0.132 ms, step 15) [step 18].

So INT8 relieves the DRAM bandwidth at decode (4x fewer bytes) and, where the hardware has a faster INT8
multiply-add, the multiply throughput at prefill.

## 4.4 Cold weights, decomposition and NUMA

On rome (four NUMA nodes) cold INT8 looked far slower than the roofline allows, and step 12 isolates why
(Figure 2, `opt_int8`, GPT-2 medium, cold, 16 threads; median of three processes). The default `auto`
decomposition splits rows first, so at M = 8 and 32 two and eight threads respectively read the same
column block of the weights from DRAM; fine column tiles (`tiles`) read every weight once.

| cold median ms | M = 1 | M = 8 | M = 32 | M = 256 |
|---|---|---|---|---|
| default | 0.505 | 1.434 | 3.882 | 3.745 |
| interleave + tiles | 0.325 | 0.383 | 1.003 | 3.829 |
| first-touch by block + tiles | 0.423 | 0.514 | 1.056 | 3.785 |

*Table 4.3: cold `opt_int8` on rome* [step 12; run-to-run drift between jobs up to 30%].

- The decomposition is the largest lever: tiles with interleaved or block-placed pages are 2.8-3.7x (M = 8)
  and 3.7-3.9x (M = 32) faster than the default. At M = 256 nothing changes, and with warm caches the placements are
  equal within 1-3%.
- Placement alone is a smaller lever: interleaving the pages (`numactl`) helps 1.8x at M = 1; our block
  placement (each thread first-touches the weights it later reads, Section 3.6) gives 1.2-1.5x on its own
  and does not match interleaving at M = 1 under this protocol. The page-level check below shows that this
  is not because the weights are badly placed, and the eviction-buffer control at the end of this section
  shows that the ordering reverses once the eviction buffer is placed locally [D-60, D-62, D-66].

Where the pages really are (step 14, `move_pages(2)` query, medium layer 12, 16 threads, three processes per
cell; Table 4.4). The share is the fraction of the packed-weight pages on the NUMA node of the thread that
reads their column block at M = 1.

| placement (rome) | pages local to the reader | notes |
|---|---|---|
| default first touch | 25% (all on node 0); 68-72% after a run of several seconds | automatic NUMA balancing migrates pages |
| `numactl --interleave` | 12-38% | spread over the nodes, in coarse chunks (huge pages) |
| block | 100%, every process, before and after timing | `MADV_NOHUGEPAGE` returns 0; balancing does not move them |
| block, huge pages allowed | 57-75% | a 2 MB page cannot be split between threads' blocks |

*Table 4.4: placement of the packed INT8 weights on rome* [step 14, D-62]. On turin (one node) every
placement is 100% local.

- Block placement does what it is meant to do, so the gap to interleaving at M = 1 (1.2x against 1.8x) is not
  a placement failure of the weights; Table 4.5 below shows where it comes from.
- Default first touch is partly repaired by automatic balancing (it is on on rome, off on turin) in runs of
  seconds but not in the short timed runs, which is one source of the run-to-run drift of the default
  numbers above.
- The warm advantage of block placement on turin (13.7-13.9 us against 14.3-16.3 us for the default at M = 1)
  cannot come from page placement, since every placement is 100% local there, and it disappears in longer runs.
  It did not reproduce in step 17 either (three processes per placement): 13.84 us for both block and default
  placement after 3 warm-up calls, and all placements within 10% (13.6-15.0 us) after 1000. It is not a robust
  effect, and its source was not isolated [D-65]. These timings are warm (the 4 MB weights fit in cache) and
  say nothing about DRAM behaviour.

- Turin, one NUMA node, is the control: interleaving and block placement change nothing beyond noise, while
  tiles still help at M = 8 (0.116 to 0.064 ms), the same duplicate-read effect.
- The FP32 variants are hurt more by first-touch placement than INT8 is (INT8's 8.4 MB stays in the L3
  slices): interleaving makes 16-thread `parallel_fp32` twice as fast at M = 1 [step 08], which is why
  Section 4.1 gives FP32 interleaved pages.

**The cold-cache protocol.** Before every cold call the benchmark writes one byte per cache line of a 256 MB
buffer. That buffer is allocated once and zeroed by the main thread, so its pages follow the process's
policy: on node 0 by first touch (later partly spread by automatic balancing), or interleaved under
`numactl --interleave`, the same command that interleaves the weights. Comparing block and interleaved
weights therefore also compared two placements of the eviction buffer. Steps 17 and 18 separate the two:
`--flush-mode=read` evicts by reading (no dirty lines), and `--flush-place` allocates the eviction buffer as
before (`main`), as a fresh base-page mapping touched serially under the inherited policy (`mapped`, the
allocation control), or as the same mapping with each evicting thread first-touching its own slice
(`local`). Nothing else changes: the GEMMs, packed weights, small arrays and thread binding are the same
(D-65, D-66).

| rome, cold, M = 1 (ms) | eviction buffer `main` | `mapped` | `local` |
|---|---|---|---|
| block weights, write eviction | 0.406 | 0.399 | 0.150 |
| interleaved weights, write eviction | 0.259 | 0.213 | 0.212 |
| block weights, read eviction | 0.181 | 0.179 | 0.102 |
| interleaved weights, read eviction | 0.145 | 0.140 | 0.142 |

*Table 4.5: cold `opt_int8` on rome by eviction protocol and eviction-buffer placement; GPT-2 medium layer 12,
16 threads, tiles, 1000 warm-up calls, 100 repetitions, median of three processes; warm: 0.032-0.033 ms*
[step 18, one job].

- **The eviction buffer's placement is a large part of the cold time.** With block-placed weights a
  worker-local buffer makes the call 2.7x faster than the matched base-page control under write eviction
  (0.150 against 0.399 ms) and 1.7x faster under read eviction.
- **It reverses the placement ranking.** With the original buffer, interleaved weights beat block weights
  (0.259 against 0.406 ms); with a worker-local buffer block weights win (0.150 against 0.212 ms with write
  eviction, 0.102 against 0.142 ms with read eviction). The block-versus-interleave gap of step 12 was a
  property of the eviction protocol, not of where the weights are.
- **Page size does not explain it on rome:** the original buffer is backed by huge pages and the controls by
  base pages, yet with block weights `main` and `mapped` give the same times (0.406 and 0.399 ms; 0.181 and
  0.179 ms with read eviction).
- **Dirty lines matter as well:** write eviction is 1.4-2.2x slower than read eviction with the same buffer
  (2.0-2.5x in step 17), far more than the 0.04 ms of write-back estimated from the bare read of step 15.
- **With the eviction buffer local, the cold kernel is close to a bare read of its weights:** 0.150 against
  0.132 ms with write eviction and 0.102 against 0.094 ms with read eviction. The second number of each pair
  is step 15's bare-read probe, whose eviction buffer is also first-touched by all cores (a different program
  and job). The large cold gap to the DRAM roof on rome was mostly the protocol, not the kernel.
- **Turin (one node) is again the control, with a twist.** `mapped` and `local` agree (0.094 and 0.095 ms,
  block weights, write eviction), as they should on one node, but the original buffer gives 0.054 ms. Its
  mapping had huge pages and the controls did not, so on turin the buffer's page size, not NUMA, changes the
  cold time by 1.75x. The mechanism (for instance TLB state after the flush) was not measured.
- These controls ran in one job per machine without hardware counters. Step 19 re-measured FP32 and INT8
  together under four of these protocols (Table 4.2); the other cold numbers in Section 4 and in Figures 1,
  2, 5 and 6 are kept as measured, under the default protocol for both sides.

## 4.5 Ablations

- **Fused epilogue** [step 09]: neutral on one thread; with 16 threads fusing is 1.1-1.2x faster at M = 1-8
  (a separate pass costs an extra fork/join and an int32 round trip on a 30-160 us call), neutral at M >= 64.
- **OpenMP schedule** [step 09]: dynamic (chunk 1) is slower than static in every case on turin and in all
  but one (a tie) on rome (INT8 1.01-1.41x, FP32 up to 3.2x); tiles are equal and cores identical, so there is no imbalance to repair.
- **Data type alone** [step 02]: with the *same* naive i-k-j loop INT8 is slower than FP32 for M >= 8 on
  Zen 2 (0.58x at M = 256 on one core), because the compiler widens int8 to int16 to int32. The packed
  layout and SIMD micro-kernels are what make INT8 pay: `opt_int8` is 7.7x, 3.8x and 2.8x faster than serial
  FP32 at M = 1, 8 and 256 on one rome core (small layer).

## 4.6 Accuracy

**FFN error** (step 10, relative L2 against FP32, six layers of both models, 256 tokens). Per-tensor weights
alone cost 0.05-0.20 because one scale covers 2.4-4.2 million weights with very different column ranges;
per-channel weights alone cost 0.006-0.024. The rest comes from activation outliers: the FFN input of the
middle layers has `max|x| / p99.9|x|` of 5.8 (small, layer 6) and 6.9 (medium, layer 12), and the hidden
activations of the first and last layers reach 5.1 and 9.4, so one per-tensor scale wastes most of the int8
range. Per-token scales fix most of it, and asymmetric (zero-point) activations halve the rest, because the
hidden activations are GELU outputs that are almost all above -0.17. The default recipe has prefill error
0.046-0.233 per layer and decode error 0.023-0.079; per-channel weights with asymmetric per-token
activations give 0.013-0.048.

**Perplexity** (step 11, WikiText-2, every FFN replaced by its INT8 emulation; attention and the LM head stay
FP32) is the cost that matters for use:

| | GPT-2 small (FP32 29.95) | GPT-2 medium (FP32 21.71) |
|---|---|---|
| per-tensor weights, symmetric per-tensor activations | +67.1% | +14.3% |
| per-channel, symmetric per-tensor (default recipe) | +31.6% | +6.5% |
| per-channel, symmetric per-token | +0.36% | +0.07% |
| per-channel, asymmetric per-token (accurate recipe) | +0.12% | +0.08% |

*Table 4.6: perplexity increase over FP32* [step 11] [check].
With per-channel weights and per-token scales an INT8 FFN costs almost nothing, and the larger model is
1.5-5 times less sensitive in every configuration. Decode is per-token by construction, so decode runs in the
good case. The accurate recipe has no speed price: its time relative to the default recipe has a median of
0.985-1.002 over 144 configurations per machine and size, and it is up to 17% faster at M = 8 [step 13], so
the speedups of Section 4.1 and the perplexity above refer to the same configuration.
