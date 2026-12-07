# 5. Discussion

> Draft. Everything here restates numbers of Section 4; re-check them when the report is finalised.

## 5.1 Which limit INT8 relieves

| Regime | Binding limit | What INT8 changes | Measured gain |
|---|---|---|---|
| Decode, cold weights (M = 1) | DRAM bandwidth | a quarter of the bytes | 3.4-5.6x on rome under every eviction protocol; 1.7-3.8x on turin, depending on the protocol and the node |
| Decode, warm weights | cache bandwidth and latency | a quarter of the bytes stay in cache | 1.9-7.3x; small only where both weight sets fit on chip (rome, small layer: 1.9x) |
| Small batch (M = 8-64) | memory-bound by the roofline, but per-call overhead is a visible share | fewer bytes, fused epilogue | up to 8.9x on turin, 1.9-4.6x on rome |
| Prefill (M = 256) | arithmetic throughput | faster multiply-add *if the ISA has one* | 3.4-4.3x with VNNI-512; 1.6-1.9x with AVX2 |

*Table 5.1: summary of Section 4.1 (accurate recipe, fair FP32 baseline; cold rows over both step 13 jobs and
the four eviction protocols of step 19, Tables 4.1 and 4.2).*

The same instruction set explains both ends. With VNNI-512 the integer multiply-add is 3.6 times the FP32 FMA
rate, so prefill is faster by about that factor; with AVX2 the two rates are equal (1.0x), so prefill is faster
only because INT8 also moves fewer bytes and its kernel blocks registers better, which gives under 2x. A
reader who knows only "INT8 is 4x smaller" would predict 4x everywhere; a reader who knows only "INT8 has
faster dot products" would predict gains only at prefill. Both are partly wrong, and the roofline of Figure 5
shows where each holds.

## 5.2 What had to change in the code

Section 3 describes the changes; the measurements rank them.

- **Layout and kernel (up to 3.2x on one core).** Packing the weights so a vector load matches the
  instruction, removing the padding rows at M = 1, replacing the sign trick by unsigned activations with a
  compensation term, and widening to 512 bits. On AVX2 the kernel reaches 97% of the instruction-set limit,
  after which only data movement is left to gain.
- **Decomposition (2.8-3.9x when cold, NUMA machine).** The default rows-first split makes several threads
  read the same column block of the weights; one column block per thread reads each weight once. This is
  invisible with warm caches and decisive with cold weights, which is the decode case in a real model.
- **Placement (up to about 2x for FP32, small for INT8).** First-touch from one thread puts all pages on one
  NUMA node. FP32 suffers; the quarter-sized INT8 weights mostly do not. Under the default cold protocol
  interleaving looked like the better fix and our per-thread first-touch of packed weights helped only
  partly; once the eviction buffer is placed locally, per-thread first-touch is the faster placement
  (0.150 against 0.212 ms at M = 1 on rome, Section 4.4).
- **Epilogue and schedule (about 1.1-1.2x at small M; static over dynamic).** Fusing the dequantise-bias-GELU
  epilogue helps where the call is only tens of microseconds; dynamic scheduling hurts because tiles are equal.

## 5.3 What a deployment should do

1. Use INT8 weights for decode on any CPU: the four-times byte reduction is available everywhere and is the
   dominant gain at M = 1.
2. Quantise weights per output channel and activations per token, asymmetric: perplexity +0.1% at no speed
   cost on these machines. Per-tensor activation scales are cheap to write and expensive in quality
   (+6.5% to +31.6%), because a few outlier tokens and channels set the scale.
3. Expect a large prefill gain only on hardware with a fast INT8 multiply-add (VNNI, SDOT/SMMLA); on AVX2 expect
   under 2x and consider that the quantisation work competes with it.
4. On a machine with several NUMA nodes, split the weight matrices by columns (one block per thread) and let
   each thread first-touch its own block, which was the fastest placement once the cold protocol was
   controlled (Section 4.4), or interleave where the layout does not allow it; compare against an FP32
   baseline given the same care.

## 5.4 Lessons about measuring

The most instructive result is how much the answer depended on the baseline and the protocol. A first-touch
FP32 baseline overstated rome's cold-decode gain at 6.8x against a fair 3.4-4.1x. The midterm's own tile size was
the slowest for FFN shapes. The benchmark's default quantisation recipe looked fine in speed tests and cost
31.6% perplexity. Cold-cache NUMA numbers moved by up to 30% between two jobs on the same node. The cold-cache
protocol itself was the largest hidden variable: where the pages of the eviction buffer lived made rome's cold
decode up to 2.7 times slower and reversed the ranking of two weight placements, and the buffer's page size
changed turin's by 1.75 times. Even the node mattered: under the same protocol, turin's cold decode speedup
was 3.6x on two nodes and 2.5x on another of the same model. None of these is visible in a single warm-cache
table; each was found by adding a control (a one-NUMA-node machine, a tuned opponent, a second recipe, a
repeated job, a second eviction buffer, a third node).

## 5.5 Conclusion

INT8 relieves memory bandwidth at decode, giving about the 4x byte ratio on the Zen 2 machine (3.4-5.6x under
every eviction protocol) and 1.7-3.8x on Zen 5, where the 35-90 us call depends on the protocol and the node,
and arithmetic throughput at prefill, giving 3.4-4.3x where the ISA has a fast INT8 multiply-add and 1.6-1.9x
where it does not. Getting there needs a layout-aware kernel, a decomposition that reads each weight once, and
a quantisation recipe chosen for quality; with those, the speed is also free of accuracy cost (+0.1%
perplexity). Cold-cache measurements, finally, must name their eviction protocol: changing only where the
eviction buffer lives moved rome's cold decode by 2.7 times.
