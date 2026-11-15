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
  conclusions. A repeat of step 13 (rome on the same node, turin on a different one) reproduced the 24 headline speedups of
  each machine to a median of 3.1% (rome) and 1.7% (turin), with a few points moving 13-32% (rome's medium
  cold decode, turin's warm M = 8); a second rome node was not measured.
- **The cold-cache protocol** touches 256 MB before each call. It also evicts the activations and leaves
  dirty lines whose write-back overlaps the timed call; it approximates a model whose layers stream through
  once per token and is not a full-model measurement.
- **Microbenchmark peaks are upper bounds** (no loads, no epilogue), and the 1 GB read test is a lower bound
  of what the memory system delivers, so the DRAM roof is good to about 15%.
- **The Apple machine is a development machine**: no thread pinning and background load. Its kernel
  comparison (SDOT vs SMMLA) is within the machine's noise at 8 threads, and its steps 02-04 predate the final
  code; ARC numbers are the reference.
- **Accuracy by emulation.** Perplexity is computed with a PyTorch emulation of the INT8 pipeline that was
  checked against the C++ outputs (agreement to 1e-7 in 42 of 48 cases, 2.4e-4 in the rest, step 11); the
  windows are non-overlapping, so absolute perplexities are higher than with a sliding window, but the FP32
  versus INT8 comparison is like for like.

## 6.3 Results we could not explain

- Block placement of the packed weights trails `numactl --interleave` at M = 1 (1.2x against 1.8x over the
  default) although the decomposition matches there. A page-level check (`move_pages`, step 14) shows that block
  placement puts 100% of the weight pages on the node of the thread that reads them and that automatic NUMA
  balancing does not move them, so the gap is not a placement failure of the weights. The huge-page request
  works (NOHUGEPAGE returns 0, no huge pages), and allowing huge pages places worse (57-75% local) without a large
  timing change. The remaining candidate, untested, is that the small per-column and activation arrays stay on
  node 0 under block placement but are spread under interleave.
- Block placement is up to 6-17% faster with warm caches on the one-node machine, where all placements are 100%
  local (step 14), so page placement is not the cause; the advantage disappears in runs of several seconds. We
  suspect cache state left by the thread that wrote each block (untested).
- Cold decode on the multi-node machine reaches only about 28% of the DRAM roof, even with good placement and
  decomposition. A probe that reads the same 8.4 MB once after a flush (`ffn_coldread`, step 15) reaches 64%
  of the roof with the benchmark's write flush and about 90% with a read-only flush, and fork/join costs
  under 0.006 ms; so DRAM and start-up cost are not the limit, and the kernel's cold M = 1 call is about
  2.3x slower than a bare read of its weights (1.4x on turin). The flush by writing also adds 0.04 ms of
  write-back (rome) to every cold time. Not explained: why the kernel is faster with interleaved pages although
  the bare read is faster with local ones. Untested candidates: TLB misses after the flush and the two
  dependent parallel regions (W1, W2) each starting on cold data.
- On the Apple machine `auto` selects SMMLA although SDOT measured 1.2-1.3x faster on one core; a re-check on
  a quiet machine is pending.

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
5. **Understanding the placement residual** with page-level inspection (`numa_maps`) and a placement of the
   activations as well.
