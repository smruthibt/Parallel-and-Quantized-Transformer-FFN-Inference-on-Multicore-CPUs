# 5. Discussion

## 5.1 Which limit INT8 relieves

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

## 5.2 What had to change in the code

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

## 5.3 What a deployment should do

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

## 5.4 Lessons about measuring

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

## 5.5 Conclusion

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
