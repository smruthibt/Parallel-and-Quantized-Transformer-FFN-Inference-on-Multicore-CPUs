#!/usr/bin/env python3
"""End-to-end GPT-2 with the native FFN: prompt latency, time per generated token, memory, quality (D-70).

One configuration per process (as one variant per process in the benchmarks, D-26):
  stock        transformers' GPT-2, FP32, PyTorch's own FFN
  fp32         every block's FFN replaced by the native FP32 FFN (scripts/native_ffn.py)
  int8         every block's FFN replaced by the native INT8 FFN (accurate recipe)
The native settings are native_ffn.CONFIGS unless --native-config is given; step 21 passes the ones
scripts/pick_native_config.py chooses from step 20 on the same machine (D-72).
Attention (with its KV cache), layer norms, embeddings and the LM head stay PyTorch in all three.

For each prompt length P (the prompt is P tokens of the WikiText-2 test split, from a fixed offset):
  --warmup runs, then --runs timed runs of: one prefill call on the P tokens (use_cache=True), then
  --gen greedy decode steps of one token each with the KV cache. Every block's MLP is wrapped in a
  timer, so the FFN's share of each phase is measured in the same runs. The decode step time is the
  model call only (the argmax that picks the next token is outside it).
Every parameter is first copied out of the memory-mapped checkpoint into ordinary (aligned, resident)
memory, in all three configurations: transformers maps the safetensors file, so the stock weights would
otherwise be file-backed, partly non-resident and at unaligned addresses (D-70).
Memory: resident set size after setup (PyTorch's FFN weights released for fp32/int8, then gc), the bytes of
FFN weights held (PyTorch parameters or the native handles' copies) and the native handles' workspace.
Quality: the generated token ids and each one's top-two logit gap (compare with stock across processes). --ppl-windows N instead measures
WikiText-2 perplexity over the first N 1024-token windows (the protocol of scripts/perplexity.py) and no
timing, so that the timing processes size the native workspace for the prompts only.

  .venv/bin/python scripts/e2e_gpt2.py --config int8 --threads 8 --prompts 32,256 --out r.json
"""
import argparse
import ctypes
import gc
import json
import os
import platform
import re
import statistics as st
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_ffn import CONFIGS, NativeLib, Timed, patch_model  # noqa: E402
from perplexity import HF_IDS, perplexity, wikitext_ids  # noqa: E402


def rss_mib():
    """Current private memory of this process in MiB (not the peak), without file-backed pages, which the
    memory-mapped checkpoint would add unpredictably: RssAnon on Linux, the physical footprint on macOS."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    if sys.platform == "darwin":
        class RusageInfoV0(ctypes.Structure):
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
                "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
                "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime")]
        info = RusageInfoV0()
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 0, ctypes.byref(info)) == 0:
            return info.phys_footprint / 2**20
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], stdout=subprocess.PIPE,
                         universal_newlines=True).stdout
    return int(out.strip()) / 1024


def release_free_memory():
    """gc, then hand freed heap memory back to the OS (glibc malloc_trim). macOS keeps freed tensor memory
    in the process regardless, so its process figure cannot show freed weights (D-70)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


OMP_LIB = re.compile(r"^lib(gomp|omp|iomp5)([-.]|$)")


def omp_runtimes():
    """Files of the OpenMP runtimes loaded in this process. The native FFN is linked against PyTorch's own
    runtime so that both use one thread pool (D-69, D-73); a second entry means a second runtime is loaded
    (it may sit idle, e.g. pulled in by OpenBLAS: see os_threads)."""
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        names = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
    else:
        try:
            with open("/proc/self/maps") as f:
                names = [line.split()[-1] for line in f if "/" in line]
        except OSError:
            return []
    return sorted({os.path.realpath(n) for n in names if OMP_LIB.search(os.path.basename(n))})


def os_threads():
    """Threads of this process: about one per OpenMP worker plus a few of Python's and PyTorch's own, so two
    active thread pools would show as roughly twice the thread count."""
    if os.path.isdir("/proc/self/task"):
        return len(os.listdir("/proc/self/task"))
    out = subprocess.run(["ps", "-M", "-p", str(os.getpid())], stdout=subprocess.PIPE, universal_newlines=True).stdout
    return max(len(out.splitlines()) - 1, 0)


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def generate(model, timers, prompt, gen):
    for t in timers:
        t.seconds, t.calls = 0.0, 0
    with torch.inference_mode():
        t0 = time.perf_counter()
        out = model(prompt, use_cache=True)
        prefill = time.perf_counter() - t0
        ffn_prefill = sum(t.seconds for t in timers)
        for t in timers:
            t.seconds = 0.0
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        tokens, margins, steps = [nxt.item()], [margin(out.logits)], []
        for _ in range(gen):
            t0 = time.perf_counter()
            out = model(nxt, past_key_values=past, use_cache=True)
            steps.append(time.perf_counter() - t0)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            tokens.append(nxt.item())
            margins.append(margin(out.logits))
        ffn_decode = sum(t.seconds for t in timers)
    return dict(prefill_s=prefill, ffn_prefill_s=ffn_prefill, step_s=steps, ffn_decode_s=ffn_decode, tokens=tokens,
                margins=margins)


def margin(logits):
    """Gap between the best and second-best next-token logit: how close the greedy choice was to a tie."""
    top = torch.topk(logits[0, -1].float(), 2).values
    return float(top[0] - top[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=["stock", "fp32", "int8"])
    ap.add_argument("--native-config", help="override the native handle settings (native_ffn.CONFIGS)")
    ap.add_argument("--model", default="gpt2", choices=sorted(HF_IDS))
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--prompts", default="32,256", help="prompt lengths in tokens")
    ap.add_argument("--gen", type=int, default=64, help="decode steps per run")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--offset", type=int, default=2000, help="first WikiText-2 test token of every prompt")
    ap.add_argument("--ppl-windows", type=int, default=0, help="WikiText-2 perplexity over N windows (0: skip)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True, help="JSON file to write")
    args = ap.parse_args()

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    prompts = [int(p) for p in args.prompts.split(",")]
    tok = GPT2TokenizerFast.from_pretrained(HF_IDS[args.model])
    ids, _, ds_sha = wikitext_ids(tok)
    rec = dict(config=args.config, model=args.model, threads=args.threads, label=args.label, gen=args.gen,
               runs=args.runs, warmup=args.warmup, offset=args.offset, dataset_sha256=ds_sha,
               host=platform.node(), platform=platform.platform(), python=platform.python_version(),
               torch=torch.__version__, torch_threads=torch.get_num_threads(),
               torch_parallel=torch.__config__.parallel_info(),
               env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                                                   "GOMP_SPINCOUNT", "KMP_BLOCKTIME", "OPENBLAS_NUM_THREADS")})

    rss_start = rss_mib()
    model = GPT2LMHeadModel.from_pretrained(HF_IDS[args.model], torch_dtype=torch.float32).eval()  # mmap'd
    mlp_param_bytes = sum(p.numel() * p.element_size() for b in model.transformer.h for p in b.mlp.parameters())
    max_tokens = 1024 if args.ppl_windows else max(prompts)
    workspace = 0
    if args.config == "stock":
        ffn_bytes, prep_ms = mlp_param_bytes, 0.0
    else:  # built from the mapped checkpoint, so PyTorch's FFN weights never get a private copy
        lib = NativeLib()
        lib.set_threads(args.threads)
        cfg = args.native_config or CONFIGS[args.config]
        natives = patch_model(model, lib, cfg, max_tokens)
        rec.update(native_config=cfg, native_describe=natives[0].describe(), native_build=lib.build_info(),
                   native_threads=lib.threads(), native_library=lib.path)
        ffn_bytes = sum(n.resident_bytes() for n in natives)
        workspace = sum(n.workspace_bytes() for n in natives)
        prep_ms = sum(n.prep_ms() for n in natives)
    with torch.no_grad():
        for p in model.parameters():  # the remaining parameters: out of the mapping into aligned, private memory
            p.data = p.data.clone()
    release_free_memory()
    rec.update(rss_start_mib=rss_start, rss_setup_mib=rss_mib(), ffn_weight_bytes=ffn_bytes,
               other_param_bytes=sum(p.numel() * p.element_size() for p in model.parameters()) -
               (mlp_param_bytes if args.config == "stock" else 0),
               native_workspace_bytes=workspace, max_tokens=max_tokens, prep_ms=prep_ms)
    if args.ppl_windows:
        t0 = time.time()
        ppl, n_win, count = perplexity(model, ids, 1024, args.ppl_windows)
        rec.update(perplexity=ppl, ppl_windows=n_win, ppl_tokens=count, ppl_seconds=time.time() - t0,
                   omp_runtimes=omp_runtimes(), os_threads=os_threads())
        print(f"{args.config:<6} perplexity {ppl:.4f} ({n_win} windows, {time.time() - t0:.0f} s)", flush=True)
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=1)
        return
    timers = []
    for blk in model.transformer.h:
        blk.mlp = Timed(blk.mlp)
        timers.append(blk.mlp)

    rec["prompts"] = {}
    for P in prompts:
        prompt = ids[args.offset:args.offset + P].unsqueeze(0)
        for _ in range(args.warmup):
            generate(model, timers, prompt, args.gen)
        runs = [generate(model, timers, prompt, args.gen) for _ in range(args.runs)]
        steps = [s for r in runs for s in r["step_s"]]
        summary = dict(
            prefill_ms=st.median(r["prefill_s"] for r in runs) * 1e3,
            prefill_ffn_share=st.median(r["ffn_prefill_s"] / r["prefill_s"] for r in runs),
            decode_ms_median=st.median(steps) * 1e3, decode_ms_p95=pct(steps, 0.95) * 1e3,
            decode_ffn_share=st.median(r["ffn_decode_s"] / sum(r["step_s"]) for r in runs),
            decode_ffn_ms_per_token=st.median(r["ffn_decode_s"] / len(r["step_s"]) for r in runs) * 1e3,
            tokens=runs[0]["tokens"], margins=runs[0]["margins"], tokens_identical_across_runs=all(r["tokens"] == runs[0]["tokens"] for r in runs))
        rec["prompts"][str(P)] = dict(summary=summary, runs=runs)
        print(f"{args.config:<6} P={P:<4} prefill {summary['prefill_ms']:8.2f} ms (FFN {summary['prefill_ffn_share']:.0%})"
              f"  decode median {summary['decode_ms_median']:7.3f} ms  p95 {summary['decode_ms_p95']:7.3f} ms"
              f"  (FFN {summary['decode_ffn_share']:.0%}, {summary['decode_ffn_ms_per_token']:.3f} ms/token)", flush=True)
    rec.update(rss_after_runs_mib=rss_mib(), omp_runtimes=omp_runtimes(), os_threads=os_threads())
    print(f"{args.config:<6} OpenMP runtimes {', '.join(rec['omp_runtimes']) or '(none found)'}; "
          f"{rec['os_threads']} threads", flush=True)
    print(f"{args.config:<6} FFN weights {ffn_bytes / 2**20:.1f} MiB, workspace {workspace / 2**20:.1f} MiB, other "
          f"parameters {rec['other_param_bytes'] / 2**20:.1f} MiB, process memory at start {rss_start:.0f} / after setup "
          f"{rec['rss_setup_mib']:.0f} / after runs {rec['rss_after_runs_mib']:.0f} MiB, prep {prep_ms:.0f} ms")
    with open(args.out, "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
