#!/usr/bin/env python3
"""Fair FP32 baseline vs INT8 with both quantisation recipes (step 13, D-61). Stdlib only.

  python3 scripts/fair_compare.py results/13_fair_baseline-rome/fair.csv [more.csv ...]

Per FFN shape, warm / cold and M (fastest configuration over thread counts, decompositions and tiles):
  FP32   best of every non-INT8 row (step 13: interleaved pages)
  INT8-d the benchmark's default recipe (per-channel weights, symmetric per-tensor activations)
  INT8-a the accurate recipe (per-channel, asymmetric, per-token)
and the ratios FP32 / INT8-d, FP32 / INT8-a, plus INT8-a / INT8-d (what the accurate recipe costs).
Rows of any CSV with the same columns work (e.g. step 06 has no accurate recipe: INT8-a shows "-").
"""
import csv
import math
import sys
from collections import defaultdict


def recipe(r):
    if r["wq"] == "per_channel" and r["aq"] == "asym" and r["agran"] == "per_token":
        return "acc"
    if r["wq"] == "per_channel" and r["aq"] == "sym" and r["agran"] == "per_tensor":
        return "def"
    return "other"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = []
    for p in sys.argv[1:]:
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))
    best = defaultdict(lambda: [math.inf, ""])
    for r in rows:
        kind = "fp32" if r["variant"] != "opt_int8" and "int8" not in r["variant"] else (
            "int8_" + recipe(r) if r["variant"] == "opt_int8" else None)
        if kind is None:
            continue
        key = (f"{r['d_model']}x{r['d_ff']}", int(r["flush_mb"]) > 0, int(r["M"]), kind)
        t = float(r["median_ms"])
        if t < best[key][0]:
            best[key] = [t, f"{r['variant']} {r['decomp']} t{r['threads']}" + (f" tile{r['tile']}" if r["tile"] not in ("0", "") else "")]
    shapes = sorted({k[0] for k in best})
    for sh in shapes:
        for cold in (False, True):
            Ms = sorted({k[2] for k in best if k[0] == sh and k[1] == cold})
            if not Ms:
                continue
            print(f"== {sh}, {'cold' if cold else 'warm'} (median ms; speedup = FP32 / INT8)")
            hdr = f"{'M':>4} {'FP32':>8} {'INT8-d':>8} {'INT8-a':>8} {'x def':>7} {'x acc':>7} {'acc/def':>8}   best FP32 configuration"
            print(hdr)
            print("-" * len(hdr))
            for M in Ms:
                g = lambda kind: best.get((sh, cold, M, kind), [math.nan, ""])  # noqa: E731
                f32, d, a = g("fp32"), g("int8_def"), g("int8_acc")
                fmt = lambda x: f"{x:8.4f}" if x == x else f"{'-':>8}"  # noqa: E731
                ratio = lambda x, y: f"{x / y:7.2f}" if (x == x and y == y) else f"{'-':>7}"  # noqa: E731
                print(f"{M:>4} {fmt(f32[0])} {fmt(d[0])} {fmt(a[0])} {ratio(f32[0], d[0])} {ratio(f32[0], a[0])} "
                      f"{ratio(a[0], d[0]):>8}   {f32[1]}")
            print()


if __name__ == "__main__":
    main()
