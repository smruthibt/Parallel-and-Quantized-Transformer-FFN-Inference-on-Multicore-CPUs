#!/usr/bin/env python3
"""Tables for steps 05-09 (stdlib only; called by scripts/make_tables.sh, D-55).

  python3 scripts/step_tables.py kernels  results/05_int8_kernels-turin/kernels.csv
  python3 scripts/step_tables.py cold     results/06_cold_cache-turin/cold.csv
  python3 scripts/step_tables.py variance results/08_variance_numa-rome/variance.csv
  python3 scripts/step_tables.py numa     results/08_variance_numa-rome/numa.csv
  python3 scripts/step_tables.py fusion   results/09_fusion_schedule-rome/fusion.csv
  python3 scripts/step_tables.py schedule results/09_fusion_schedule-rome/schedule.csv
  python3 scripts/step_tables.py machine  results/07_machine-rome        (parses the logs/)
  python3 scripts/step_tables.py coldnuma results/12_cold_numa-rome/cold_numa.csv

All times are the per-process medians ffn_bench reports (ms). "GEMM GOP/s" uses the gemm2 stage
(H x W2, no GELU): 2 * M * d_ff * d_model / t_gemm2.
"""
import csv
import glob
import math
import os
import re
import statistics
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        sys.exit("no rows")
    return rows


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def shape(r):
    return f"{r['d_model']}x{r['d_ff']}"


def shapes_of(rows):
    return list(dict.fromkeys(shape(r) for r in rows))


def gemm2_gops(r):
    t = f(r["t_gemm2"])
    return 2.0 * int(r["M"]) * int(r["d_ff"]) * int(r["d_model"]) / (t * 1e6) if t > 0 else math.nan


# ----------------------------------------------------------------------------------- kernels
def kernels(rows):
    ks = list(dict.fromkeys(r["kernel"] for r in rows))
    thr = sorted({int(r["threads"]) for r in rows})
    tN = thr[-1]
    ref = "x86" if "x86" in ks else ks[0]
    for sh in shapes_of(rows):
        print(f"== {sh}: opt_int8 per kernel; median ms at 1 | {tN} threads; GEMM GOP/s (gemm2 stage) at 1 | {tN}")
        print(f"   speedup = first kernel ({ref}) / this kernel, at the same M and thread count")
        hdr = f"{'M':>5} {'kernel':<12} {'ms 1thr':>9} {'ms ' + str(tN) + 'thr':>9} {'GOP/s 1':>9} {'GOP/s ' + str(tN):>9} {'x' + ref + ' 1':>9} {'x' + ref + ' ' + str(tN):>9}"
        print(hdr)
        print("-" * len(hdr))
        cell = {}
        for r in rows:
            if shape(r) == sh:
                cell[(int(r["M"]), r["kernel"], int(r["threads"]))] = r
        for M in sorted({k[0] for k in cell}):
            for k in ks:
                a, b = cell.get((M, k, 1)), cell.get((M, k, tN))
                ra, rb = cell.get((M, ref, 1)), cell.get((M, ref, tN))
                if not a and not b:
                    continue
                def ms(x):
                    return f"{f(x['median_ms']):9.4f}" if x else f"{'-':>9}"
                def gp(x):
                    return f"{gemm2_gops(x):9.1f}" if x else f"{'-':>9}"
                def sp(x, y):
                    return f"{f(y['median_ms']) / f(x['median_ms']):8.2f}x" if x and y else f"{'-':>9}"
                print(f"{M:>5} {k:<12} {ms(a)} {ms(b)} {gp(a)} {gp(b)} {sp(a, ra)} {sp(b, rb)}")
        print()


# -------------------------------------------------------------------------------------- cold
def cold(rows):
    def best(sel):
        return min(sel, key=lambda r: f(r["median_ms"])) if sel else None

    groups = defaultdict(list)
    for r in rows:
        groups[(shape(r), int(r["M"]), r["variant"], int(r["flush_mb"]) > 0)].append(r)
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    for sh in shapes_of(rows):
        print(f"== {sh}: fastest thread count per variant, warm vs cold (flush before every repetition)")
        print("   weight GB/s = bytes of the layer's weights as stored / cold median")
        hdr = f"{'M':>5} {'variant':<14} {'warm ms (thr)':>16} {'cold ms (thr)':>16} {'cold/warm':>9} {'cold wGB/s':>10}"
        print(hdr)
        print("-" * len(hdr))
        for M in sorted({int(r["M"]) for r in rows if shape(r) == sh}):
            bw = {}
            for v in variants:
                w, c = best(groups.get((sh, M, v, False))), best(groups.get((sh, M, v, True)))
                if not w and not c:
                    continue
                ws = f"{f(w['median_ms']):.4f} ({w['threads']})" if w else "-"
                cs = f"{f(c['median_ms']):.4f} ({c['threads']})" if c else "-"
                ratio = f"{f(c['median_ms']) / f(w['median_ms']):.2f}" if w and c else "-"
                gbs = f"{int(c['weight_bytes']) / (f(c['median_ms']) * 1e6):.1f}" if c else "-"
                bw[v] = (w, c)
                print(f"{M:>5} {v:<14} {ws:>16} {cs:>16} {ratio:>9} {gbs:>10}")
            for label, idx in (("warm", 0), ("cold", 1)):
                fp = [bw[v][idx] for v in bw if not v.endswith("int8") and bw[v][idx]]
                i8 = [bw[v][idx] for v in bw if v.endswith("int8") and bw[v][idx]]
                if fp and i8:
                    bf, bi = best(fp), best(i8)
                    print(f"{'':>5} -> {label}: best FP32 {bf['variant']} {f(bf['median_ms']):.4f} / best INT8 "
                          f"{f(bi['median_ms']):.4f} = INT8 {f(bf['median_ms']) / f(bi['median_ms']):.2f}x faster")
        print()


# ---------------------------------------------------------------------------------- variance
def spread(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(f(r["median_ms"]))
    return g


def variance(rows):
    g = spread(rows, lambda r: (shape(r), r["variant"], int(r["M"]), int(r["threads"])))
    hdr = f"{'shape':<10} {'variant':<14} {'M':>4} {'thr':>4} {'runs':>4} {'mean ms':>10} {'min':>10} {'max':>10} {'max/min':>8} {'CV%':>6}"
    print("Per-process medians of the same configuration (each process: 20 repetitions)")
    print(hdr)
    print("-" * len(hdr))
    for k, v in g.items():
        m = statistics.mean(v)
        cv = 100 * statistics.stdev(v) / m if len(v) > 1 else 0.0
        print(f"{k[0]:<10} {k[1]:<14} {k[2]:>4} {k[3]:>4} {len(v):>4} {m:>10.4f} {min(v):>10.4f} {max(v):>10.4f} "
              f"{max(v) / min(v):>8.3f} {cv:>6.1f}")


def numa(rows):
    g = spread(rows, lambda r: (r["label"], shape(r), r["variant"], int(r["M"]), int(r["threads"])))
    hdr = f"{'placement':<14} {'shape':<10} {'variant':<14} {'M':>4} {'thr':>4} {'runs':>4} {'mean ms':>10} {'min':>10} {'max':>10}"
    print("NUMA placement (labels: cpu0-memN = 1 thread on node 0, memory on node N; tN-default = first touch, "
          "tN-interleave = numactl --interleave=all)")
    print(hdr)
    print("-" * len(hdr))
    for k in sorted(g, key=lambda k: (k[2], k[3], k[4], k[0])):
        v = g[k]
        print(f"{k[0]:<14} {k[1]:<10} {k[2]:<14} {k[3]:>4} {k[4]:>4} {len(v):>4} {statistics.mean(v):>10.4f} "
              f"{min(v):>10.4f} {max(v):>10.4f}")


# ----------------------------------------------------------------------------- fusion / sched
def pair_table(rows, key_col, a, b, title):
    g = {}
    for r in rows:
        g[(shape(r), r["variant"], int(r["M"]), int(r["threads"]), r[key_col].split(":")[0])] = r
    print(title)
    hdr = f"{'shape':<10} {'variant':<14} {'M':>4} {'thr':>4} {a + ' ms':>12} {b + ' ms':>12} {b + '/' + a:>10}"
    print(hdr)
    print("-" * len(hdr))
    for k in sorted({k[:4] for k in g}):
        ra, rb = g.get(k + (a,)), g.get(k + (b,))
        if ra and rb:
            print(f"{k[0]:<10} {k[1]:<14} {k[2]:>4} {k[3]:>4} {f(ra['median_ms']):>12.4f} {f(rb['median_ms']):>12.4f} "
                  f"{f(rb['median_ms']) / f(ra['median_ms']):>10.3f}")


def fusion(rows):
    pair_table(rows, "fused", "1", "0", "opt_int8: fused epilogue (fused=1) vs separate dequantise/bias/GELU pass (fused=0)")


def schedule(rows):
    pair_table(rows, "omp_schedule", "static", "dynamic", "decomp=tiles: OMP_SCHEDULE static vs dynamic")


def coldnuma(rows):
    # A label can appear several times (REPEATS processes, step 12): report the median of the per-process
    # medians and, when n > 1, the min-max spread in a second table.
    g = defaultdict(list)
    for r in rows:
        g[(r["variant"], int(r["M"]), r["label"], int(r["flush_mb"]) > 0)].append(f(r["median_ms"]))
    labels = list(dict.fromkeys(r["label"] for r in rows))
    nmax = max(len(v) for v in g.values())
    print(f"GPT-2 {shape(rows[0])}, {rows[0]['threads']} threads: median ms, warm | cold, per page placement / decomposition"
          + (f" (median of up to {nmax} processes per cell)" if nmax > 1 else ""))
    hdr = f"{'variant':<14} {'M':>4} " + " ".join(f"{l:>24}" for l in labels)
    print(hdr)
    print("-" * len(hdr))
    keys = sorted({(k[0], k[1]) for k in g}, key=lambda x: (x[0], x[1]))

    def ms(v, M, l, cold):
        xs = g.get((v, M, l, cold))
        return f"{statistics.median(xs):.4f}" if xs else "-"

    for v, M in keys:
        cells = [f"{ms(v, M, l, False):>11} | {ms(v, M, l, True):<10}" for l in labels]
        print(f"{v:<14} {M:>4} " + " ".join(f"{c:>24}" for c in cells))
    if nmax > 1:
        print("\nSpread over processes (min-max ms, cold only; rows with more than one process)")
        print(hdr)
        print("-" * len(hdr))
        for v, M in keys:
            cells = []
            for l in labels:
                xs = g.get((v, M, l, True))
                cells.append(f"{min(xs):.3f}-{max(xs):.3f}" if xs and len(xs) > 1 else "-")
            if any(c != "-" for c in cells):
                print(f"{v:<14} {M:>4} " + " ".join(f"{c:>24}" for c in cells))


# ----------------------------------------------------------------------------------- machine
def machine(folder):
    logs = os.path.join(folder, "logs")
    print("STREAM (course tool), best of 10, GB/s")
    print(f"{'threads':>7} {'Copy':>8} {'Scale':>8} {'Add':>8} {'Triad':>8}")
    for p in sorted(glob.glob(os.path.join(logs, "stream_t*.stdout.log")), key=lambda p: int(re.search(r"_t(\d+)", p).group(1))):
        t = re.search(r"_t(\d+)", p).group(1)
        vals = dict(re.findall(r"^(Copy|Scale|Add|Triad)\s+([\d.]+)", open(p).read(), re.M))
        print(f"{t:>7} " + " ".join(f"{vals.get(k, '-'):>8}" for k in ("Copy", "Scale", "Add", "Triad")))
    p = os.path.join(logs, "membw.stdout.log")
    if os.path.exists(p):
        print("\nRead bandwidth vs working set (ffn_membw), GB/s aggregate")
        data = defaultdict(dict)
        for m in re.finditer(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+\d+\s*$", open(p).read(), re.M):
            data[int(m.group(1))][int(m.group(2))] = float(m.group(3))
        ts = sorted(data)
        sizes = sorted({s for t in ts for s in data[t]})
        print(f"{'working set':>12} " + " ".join(f"{str(t) + ' thr':>9}" for t in ts))
        for s in sizes:
            lab = f"{s} KB" if s < 1024 else f"{s // 1024} MB"
            print(f"{lab:>12} " + " ".join(f"{data[t].get(s, math.nan):>9.1f}" for t in ts))
    p = os.path.join(logs, "peak.stdout.log")
    if os.path.exists(p):
        print("\nCompute peaks (ffn_peak)")
        for line in open(p):
            if re.match(r"^(form|fp32_|int8_)", line):
                print(line.rstrip())
    p = os.path.join(logs, "omp_overhead.stdout.log")
    if os.path.exists(p):
        print("\nOpenMP overhead (ffn_bench --omp-overhead)")
        for line in open(p):
            if re.match(r"^\s*(threads|\d+)\s", line):
                print(line.rstrip())


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "machine":
        machine(args[0])
        return
    fn = {"kernels": kernels, "cold": cold, "variance": variance, "numa": numa, "fusion": fusion,
          "schedule": schedule, "coldnuma": coldnuma}.get(cmd)
    if not fn:
        sys.exit(f"unknown table {cmd}")
    fn(load(args))


if __name__ == "__main__":
    main()
