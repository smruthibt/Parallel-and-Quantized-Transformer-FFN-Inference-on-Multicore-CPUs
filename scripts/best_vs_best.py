#!/usr/bin/env python3
"""Fastest FP32 configuration vs fastest INT8 configuration, per FFN shape and M (stdlib only).

  python3 scripts/best_vs_best.py results/02_decomposition-rome/decomp.csv \
      results/03_midterm_fp32-rome/tile_sweep.csv results/03_midterm_fp32-rome/compare.csv

Pools every row of the given CSVs (use CSVs from one machine and one job/session). For each FP32
variant (names ending in _fp32, and openblas) and for each INT8 variant it takes the fastest
configuration -- any thread count, tile, decomposition -- and prints it with that configuration,
then best FP32 / best INT8.
"""
import csv
import math
import sys


def describe(r):
    v = r["variant"]
    extra = ""
    if v == "midterm_fp32":
        extra = f" tile {r.get('tile', '?')}"
    elif v in ("parallel_fp32", "parallel_int8", "opt_int8"):
        extra = f" {r['decomp']}"
    if v.endswith("int8"):
        extra += f" {r['kernel']}" if v == "opt_int8" else ""
    return f"{float(r['median_ms']):.3f} ({extra.strip()}, {r['threads']} thr)".replace("(, ", "(")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = []
    for path in sys.argv[1:]:
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    fp32 = sorted({r["variant"] for r in rows if r["variant"].endswith("_fp32") or r["variant"] == "openblas"})
    int8 = sorted({r["variant"] for r in rows if r["variant"].endswith("_int8")})
    best = {}
    for r in rows:
        k = (r["d_model"], r["d_ff"], int(r["M"]), r["variant"])
        if k not in best or float(r["median_ms"]) < float(best[k]["median_ms"]):
            best[k] = r
    for d, f in dict.fromkeys((r["d_model"], r["d_ff"]) for r in rows):
        print(f"== {d} x {f}: fastest configuration per variant, median ms")
        for M in sorted({int(r["M"]) for r in rows if (r["d_model"], r["d_ff"]) == (d, f)}):
            print(f"M = {M}")
            for v in fp32 + int8:
                if (d, f, M, v) in best:
                    print(f"    {v:<14} {describe(best[(d, f, M, v)])}")
            bf = min((best[(d, f, M, v)] for v in fp32 if (d, f, M, v) in best), key=lambda r: float(r["median_ms"]), default=None)
            bi = min((best[(d, f, M, v)] for v in int8 if (d, f, M, v) in best), key=lambda r: float(r["median_ms"]), default=None)
            if bf and bi:
                ratio = float(bf["median_ms"]) / float(bi["median_ms"])
                print(f"    -> best FP32 = {bf['variant']}, best INT8 = {bi['variant']}: INT8 {ratio:.2f}x faster")
        print()


if __name__ == "__main__":
    main()
