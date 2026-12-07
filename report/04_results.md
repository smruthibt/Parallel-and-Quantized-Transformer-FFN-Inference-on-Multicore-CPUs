# 4. Results

## 4.1 How much faster is INT8, and why it depends on the token count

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

## 4.2 The kernels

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

## 4.3 Which limit binds: the roofline

Figure 4 places the measured throughput of the whole FFN on a roofline [@williams2009] built from the measured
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

## 4.4 Cold weights, decomposition and NUMA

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

## 4.5 Ablations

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

## 4.6 Accuracy

**FFN error.** Step 10 measures the relative L2 error against FP32 on six layers of both models with 256 tokens.
Per-tensor weights alone cost 0.05-0.20, because one scale must cover 2.4-4.2 million weights whose columns have
very different ranges. Per-channel weights alone cost 0.006-0.024. The rest of the error comes from activation
outliers [@dettmers2022; @xiao2023]. The FFN input of the middle layers has a `max|x| / p99.9|x|` of 5.8 (small,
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

## 4.7 Layer after layer: the cache state of a decode step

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

## 4.8 GPT-2 end to end

Step 21 runs GPT-2 small from Hugging Face transformers in three configurations, one per process. The first is
stock PyTorch. The second uses our FP32 FFN and the third our INT8 FFN with the accurate recipe. We call our
kernels *native* to tell them apart from PyTorch's, and Section 3.8 describes how the model calls them.
Attention, the KV cache, layer norms, embeddings and the LM head are PyTorch's in all three configurations.

Each run reads a prompt of P = 32 or 256 WikiText-2 tokens in one call (prefill). It then generates 64 tokens
greedily with the KV cache, one token per call (decode). Each process does 2 warm-up and 5 timed runs, and each
configuration runs in three processes (D-70). Every block's MLP is timed inside the same runs. This gives the
FFN's share of each step, and from it the whole-model speedup that Amdahl's law [@amdahl1967] predicts. The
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
