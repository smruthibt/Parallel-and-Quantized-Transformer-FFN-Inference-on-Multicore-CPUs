# 6. Limitations and future work

> Draft. Each item is backed by a caveat recorded in the `summary.txt` of the step it concerns.

## 6.1 Scope

- **FFN only.** Attention, layer norms, embeddings and the LM head stay FP32, and perplexity is that of the
  FFN-only INT8 model. Attention (including the KV cache, which dominates long-context decode) is not
  implemented; it was a stretch goal and was not started.
- **Two model sizes, one layer each.** Timings use the middle layer of GPT-2 small and medium. Weight shape,
  not layer identity, drives performance, but the accuracy results do vary by layer (Section 4.6), which is why
  step 10 covers six layers.
- **Token counts 1 to 256, 1 to 16 threads.** Longer prompts, batches of several sequences and more threads
  were not measured. Energy and power were not measured.

## 6.2 Measurement limits

- **One node per partition, one job per number.** Cold-cache numbers on the multi-node machine moved by up
  to 30-43% between two jobs on the same node (7 of 80 rows by more than 10%), while the three processes
  inside one job agreed closely. Orderings and the 2-4x effects are stable; single-digit percentages are not
  conclusions. A repeat of step 13 (rome on the same node, turin on a different one) reproduced the 24
  headline speedups of each machine to a median of 3.1% (rome) and 1.7% (turin), with a few points moving
  13-32% (rome's medium cold decode, turin's warm M = 8). On a third node each (step 19, default protocol)
  rome's cold speedups agreed within 12%, but turin's cold decode fell from 3.6x to 2.5x: the INT8 call at
  M = 1 takes 0.039-0.046 ms on the two step 13 nodes and 0.052-0.057 ms on the three other turin nodes
  measured, with the same CPU model and the same FP32 time.
- **The cold-cache protocol** touches 256 MB before each call. It also evicts the activations; it
  approximates a model whose layers stream through once per token and is not a full-model measurement. How
  it evicts matters (Section 4.4): dirty lines, the eviction buffer's NUMA placement and its page size change
  cold times by up to 2.7x (rome) and 1.75x (turin). Step 19 re-measured both sides under four protocols in
  one job per machine (Table 4.2): from M = 64 up the speedups change by at most 20%, rome's cold decode stays
  at 4.0-4.9x, and turin's cold decode spans 1.7-3.8x. Some turin cold timings imply more than the measured
  180 GB/s read ceiling (234-240 GB/s), so they may include cache hits. No hardware counters were collected.
- **Microbenchmark peaks are upper bounds** (no loads, no epilogue), and the 1 GB read test is a lower bound
  of what the memory system delivers, so the DRAM roof is good to about 15%.
- **The Apple machine is a development machine**: no thread pinning and background load. Its kernel
  comparison was therefore repeated with five alternating processes per cell (step 16): SDOT wins every cell
  on one core and 11 of 12 on eight threads, where the ratios are less stable. Its steps 02-04 predate the
  final code; ARC numbers are the reference.
- **Accuracy by emulation.** Perplexity is computed with a PyTorch emulation of the INT8 pipeline that was
  checked against the C++ outputs (agreement to 1e-7 in 42 of 48 cases, 2.4e-4 in the rest, step 11); the
  windows are non-overlapping, so absolute perplexities are higher than with a sliding window, but the FP32
  versus INT8 comparison is like for like.

## 6.3 Results explained late, and what is still open

Three results looked unexplained until the follow-up steps 16-18:

- *Block placement trailing interleave at cold M = 1, and cold decode at about 28% of the DRAM roof on rome.*
  Both came mostly from the cold-cache protocol. The eviction buffer was zeroed by the main thread and
  inherited the process's page policy, so changing the weights' placement with `numactl` also changed the
  eviction buffer's. With a worker-local eviction buffer, block placement is the fastest and the cold call
  is within 15% of a bare cold read of its weights (Section 4.4; step 18, D-66). The page-level check of
  step 14 had already shown that the weights themselves were placed correctly, and the bare-read probe of
  step 15 that DRAM and fork/join were not the limit.
- *The warm advantage of block placement on turin* (6-17% in step 14) did not reproduce in step 17: all
  placements are within 10% (D-65).
- *SDOT against SMMLA on the M2* was confirmed by a paired re-check, and `auto` now selects SDOT there
  (step 16, D-64).

Still open:

- Why the eviction buffer's placement (rome) and page size (turin) have such large effects. Remote
  write-backs of dirty lines and TLB state after the flush are plausible mechanisms, but no hardware
  counters were collected, so neither is claimed.
- Why turin's cold INT8 decode is 0.039-0.046 ms on two nodes and 0.052-0.057 ms on three others of the same
  model while FP32 is the same, and whether part of the weights survives the eviction on that machine.
- The source of the transient warm differences between placements on turin.

## 6.4 Future work

1. **Attention and the full model**, to move from "FFN" to tokens per second, and to see the effect of
   quantised attention and a quantised KV cache.
2. **Static (calibrated) activation scales**, to remove the per-call range scan and compare with the dynamic
   scales used here; outlier-aware methods (smoothing, per-group scales) for the cases where per-token scales
   are not enough [cite].
3. **A NUMA-aware loader for all variants**, so that FP32 and INT8 are placed by the thread that reads each
   column block (needs the weights repacked, since a thread's block of a row-major matrix is smaller than a
   page), replacing `numactl --interleave`.
4. **Other ISAs and sizes**: ARM server cores with SMMLA, AMX on recent Intel parts, larger models whose
   weights never fit in cache.
5. **Hardware counters for the cold protocol**: TLB, remote-memory and L3 counters to attribute the eviction
   effects of Section 4.4, the node-to-node difference on turin, and whether some weights survive the
   eviction there; and a cold protocol closer to a real model, which evicts a layer by running the others.
