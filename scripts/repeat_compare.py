#!/usr/bin/env python3
"""Job-to-job stability of step 13: compare two runs of the same step (stdlib only).

  python3 scripts/repeat_compare.py --a RUN1.csv [RUN1b.csv ...] --b RUN2.csv [RUN2b.csv ...]

For every FFN shape, warm/cold and M it prints the headline speedup (best FP32 / best INT8 with the accurate
recipe) of both runs and their relative change, then the drift of the individual configurations (median
|difference| of median_ms, the share of rows that differ by more than 10%, the largest differences).
"""
import csv
import math
import statistics as st
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def is_acc(r):
    return r["wq"] == "per_channel" and r["aq"] == "asym" and r["agran"] == "per_token"


def headline(rows):
    best = defaultdict(lambda: math.inf)
    for r in rows:
        if r["variant"] == "opt_int8":
            if not is_acc(r):
                continue
            kind = "int8"
        else:
            kind = "fp32"
        k = (f"{r['d_model']}x{r['d_ff']}", int(r["flush_mb"]) > 0, int(r["M"]), kind)
        best[k] = min(best[k], float(r["median_ms"]))
    out = {}
    for k in list(best):
        if k[3] == "fp32" and (k[0], k[1], k[2], "int8") in best:
            out[k[:3]] = best[k] / best[(k[0], k[1], k[2], "int8")]
    return out


def cfg_key(r):
    return (r["d_ff"], r["label"], r["variant"], r["decomp"], r["tile"], r["wq"], r["aq"], r["agran"], r["M"], r["threads"],
            r["flush_mb"])


def main():
    a = b = None
    args = sys.argv[1:]
    if "--a" not in args or "--b" not in args:
        sys.exit(__doc__)
    ia, ib = args.index("--a"), args.index("--b")
    pa, pb = (args[ia + 1:ib], args[ib + 1:]) if ia < ib else (args[ia + 1:], args[ib + 1:ia])
    ra, rb = load(pa), load(pb)
    ha, hb = headline(ra), headline(rb)
    print(f"{'shape':<10} {'cache':<5} {'M':>4} {'run A':>7} {'run B':>7} {'change':>8}")
    changes = []
    for k in sorted(ha):
        if k in hb:
            ch = 100 * (hb[k] / ha[k] - 1)
            changes.append(ch)
            print(f"{k[0]:<10} {'cold' if k[1] else 'warm':<5} {k[2]:>4} {ha[k]:>6.2f}x {hb[k]:>6.2f}x {ch:>+7.1f}%")
    ac = [abs(x) for x in changes]
    print(f"\nheadline speedups: {len(changes)} points, median |change| {st.median(ac):.1f}%, max {max(ac):.1f}%, "
          f"{sum(x > 10 for x in ac)} above 10%")
    da = {cfg_key(r): float(r["median_ms"]) for r in ra}
    db = {cfg_key(r): float(r["median_ms"]) for r in rb}
    diffs = sorted(((100 * (db[k] / da[k] - 1), k) for k in da if k in db), key=lambda x: -abs(x[0]))
    ad = [abs(x) for x, _ in diffs]
    print(f"configurations: {len(diffs)} matched, median |diff| {st.median(ad):.1f}%, "
          f"{sum(x > 10 for x in ad)} ({100 * sum(x > 10 for x in ad) / len(ad):.0f}%) above 10%, "
          f"{sum(x > 30 for x in ad)} above 30%")
    print("largest differences (ms in A -> B):")
    for x, k in diffs[:6]:
        print(f"  {x:+7.1f}%  d_ff={k[0]} {k[1]} {k[2]} {k[3]} M={k[8]} t={k[9]} flush={k[10]}  {da[k]:.4f} -> {db[k]:.4f}")


if __name__ == "__main__":
    main()
