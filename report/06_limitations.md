# 6. Limitations and future work

## 6.1 Scope

- **FFN only.** Only the FFN is quantised, and only the FFN has native kernels. In the end-to-end runs,
  attention, layer norms, embeddings and the LM head are PyTorch's FP32 operators. They set the floor of 10-11 ms
  per generated token. The perplexity we report is that of a model where only the FFN is INT8. Native attention,
  including the KV cache that dominates long-context decode, was a stretch goal and was not started.
- **Two model sizes with one layer each, and one model end to end.** The kernel timings use the middle layer of
  GPT-2 small and medium, and layer cycling uses copies of that layer. Performance depends on the weight shape,
  not on which layer it is. The accuracy results do vary by layer (Section 4.6), which is why step 10 covers six
  layers. The end-to-end runs use only GPT-2 small, on one turin node, with a batch size of 1 and two prompt lengths.
- **Token counts from 1 to 256, and 1 to 16 threads.** We did not measure longer prompts, batches of several
  sequences or more threads. We did not measure energy or power either.

## 6.2 Measurement limits

- **One node per partition, and one job per number.** On the multi-node machine, cold-cache numbers moved by up
  to 30-43% between two jobs on the same node, and 7 of 80 rows moved by more than 10%. The three processes inside
  one job agreed closely. The orderings and the 2-4x effects are stable, but differences of a few percent are not
  conclusions. A repeat of step 13 (rome on the same node, turin on a different one) reproduced the 24 headline
  speedups of each machine to a median of 3.1% (rome) and 1.7% (turin). A few points moved by 13-32%, namely
  rome's medium cold decode and turin's warm M = 8. On a third node for each machine (step 19, default
  protocol), rome's cold speedups agreed within 12%. Turin's cold decode, however, fell from 3.6x to 2.5x. The
  INT8 call at M = 1 takes 0.039-0.046 ms on the two step 13 nodes and 0.052-0.057 ms on the three other turin
  nodes we used. The CPU model and the FP32 time are the same on all of them.
- **The cold-cache protocol** touches 256 MB before each call. It also evicts the activations. It approximates a
  model whose layers stream through once per token, but it is not a full-model measurement. How it evicts
  matters (Section 4.4). Dirty lines, the eviction buffer's NUMA placement and its page size change cold times by
  up to 2.7x on rome and 1.75x on turin. Step 19 re-measured both sides under four protocols, in one job per
  machine (Table 4.2). From M = 64 up the speedups changed by at most 20%. Rome's cold decode stayed at 4.0-4.9x,
  and turin's spanned 1.7-3.8x. Some turin cold timings imply more than the measured read ceiling of 180 GB/s
  (234-240 GB/s). Step 20 replaced the flush by running the layers in turn (Section 4.7). On rome the protocols
  agree with it. On turin the timings suggest that they leave part of the weights in cache. Layer cycling uses
  copies of one layer, and it reads the attention-sized buffer without computing on it. Inside GPT-2 small the
  FFN speedup was 3.2-3.5x, lower than in either benchmark (Section 4.8). We did not collect hardware counters,
  so cache hits are inferred from timings.
- **The microbenchmark peaks are upper bounds**, because they do no loads and no epilogue. The 1 GB read test is a
  lower bound on what the memory system delivers. The DRAM roof is therefore accurate to about 15%.
- **The Apple machine is a development machine.** It has no thread pinning and runs background load. We
  therefore repeated its kernel comparison with five alternating processes per cell (step 16). SDOT wins every
  cell on one core and 11 of 12 on eight threads, where the ratios are less stable. Its steps 02-04 predate the
  final code, and the ARC numbers are the reference.
- **Accuracy by emulation, later confirmed in the model.** Step 11 computes perplexity with a PyTorch emulation of
  the INT8 pipeline. We checked the emulation against the C++ outputs, and it agrees to 1e-7 in 42 of 48 cases and
  to 2.4e-4 in the rest. Step 21 repeats the measurement for GPT-2 small with the native kernels and gets 29.9821,
  against the emulation's 29.9859. The windows do not overlap, so the absolute perplexities are higher than with
  a sliding window [@hfperplexity]. The FP32 versus INT8 comparison is still like for like.
- **The end-to-end run happened once.** Step 21 ran in one job on one node, with the native kernels picked on the
  same node 20 minutes earlier. The medians of its three processes per configuration differ by up to 7.7% (stock,
  32-token prompt: 17.72, 19.07 and 18.68 ms per token). Every speed ordering holds between single processes,
  except native FP32 against stock for the 256-token prompt. The 95th percentile, at most 4.5% above the median,
  describes the spread between tokens inside one process, not between processes. We did not measure how it varies between nodes. Memory is the private memory after setup and
  after the runs. We did not measure the short peak during setup, when the mapped checkpoint and the copies exist
  at the same time. Each native FFN time includes about 0.02 ms of call overhead from the Python wrapper and
  `ctypes`.

## 6.3 Results explained late, and what is still open

Four results looked unexplained until the follow-up steps 16-20:

- *Block placement trailed interleaving at cold M = 1, and rome's cold decode ran at about a fifth of the DRAM
  read ceiling* (21-24% of 125 GB/s, Section 4.3). Both came mostly from the cold-cache protocol. The main
  thread zeroed the eviction buffer, so the buffer inherited the process's page policy. Changing the weights'
  placement with `numactl` therefore also changed the eviction buffer's placement. With a worker-local eviction
  buffer, block placement is the fastest. The cold call is then within 15% of a bare cold read of its weights
  (Section 4.4, step 18, D-66). The page-level check of step 14 had already shown that the weights themselves
  were placed correctly. The bare-read probe of step 15 had shown that DRAM and fork/join were not the limit.
- *Block placement looked faster when warm on turin* (6-17% in step 14). This did not reproduce in step 17,
  where all placements are within 10% (D-65).
- *SDOT against SMMLA on the M2.* A paired re-check confirmed that SDOT is faster, and `auto` now selects SDOT
  there (step 16, D-64).
- *Turin cold timings above the DRAM read ceiling, and turin's protocol-dependent cold decode.* The most likely
  explanation is that part of the weights survives the 256 MB eviction on that machine. With the layers run in
  turn, FP32 reads its weights at 121-137 GB/s instead of 156-252 GB/s, and the decode speedup is 4.5-5.4x on
  two nodes (Section 4.7, step 20). This is an inference from timings, because we collected no hardware
  counters.

Still open:

- Why the eviction buffer's placement (rome) and page size (turin) have such large effects. Remote write-backs
  of dirty lines and the TLB state after the flush are plausible mechanisms. We collected no hardware counters,
  so we do not claim either one.
- Why turin's cold INT8 decode takes 0.039-0.046 ms on two nodes and 0.052-0.057 ms on three others of the same
  model, while FP32 takes the same time on all of them.
- Why INT8 on turin is 1.5-1.8x slower with the layers run in turn than under any flush protocol from M = 64 up.
  This is more than its extra weight traffic explains (Section 4.7).
- Why the time outside the FFN in GPT-2 depends on which FFN runs. It is 11.3-11.5 ms per decode step with
  PyTorch's FFN and 10.2-11.1 ms with the native ones. This makes Amdahl's law up to 13% low against stock
  PyTorch (Section 4.8).
- What causes the short-lived warm differences between placements on turin.

## 6.4 Future work

1. **Native attention and LM head.** In the end-to-end runs they take 10-11 ms of the 11-13 ms per generated
   token, so they are now the limit. Quantised attention and a quantised KV cache would matter most for long
   contexts.
2. **Static (calibrated) activation scales.** These would remove the range scan in every call, and we could
   compare them with the dynamic scales used here. Outlier-aware methods, such as smoothing or per-group scales,
   would help where per-token scales are not enough [@dettmers2022; @xiao2023; @frantar2023].
3. **A NUMA-aware loader for all variants.** Each column block of the FP32 and INT8 weights would be placed by
   the thread that reads it, replacing `numactl --interleave`. This needs the weights to be repacked, because a
   thread's block of a row-major matrix is smaller than a page.
4. **Other instruction sets and sizes.** Examples are ARM server cores with SMMLA, AMX on recent Intel parts
   [@intelsdm], and larger models whose weights never fit in cache.
5. **Hardware counters.** TLB, remote-memory and L3 counters could explain the eviction effects of Section 4.4,
   the difference between turin nodes, and INT8's slowdown on turin with the layers run in turn.
6. **Larger end-to-end runs.** These would cover GPT-2 medium and larger models, batches of several sequences,
   rome as a second machine, and the peak memory while loading.
