#!/usr/bin/env python3
"""Best-configuration tables from ffn_bench CSVs (stdlib only).

  python3 scripts/best_table.py results/04_model_size/model_size.csv
  python3 scripts/best_table.py FILE.csv --variants serial_fp32,midterm_fp32,openblas,opt_int8 \
      --ratio midterm_fp32/opt_int8 --ratio openblas/opt_int8

For each FFN shape (d_model x d_ff) and token count M, every variant gets one cell
"<1-thread median> | <best median> (<threads>)", i.e. the 1-thread time and the
fastest thread count. Rows of the same variant with different kernel, decomposition,
tile or quantisation are pooled -- filter the CSV first (or use --where) if that is not
wanted. --ratio A/B prints best(A) / best(B), e.g. the INT8 speedup over FP32.
"""
import argparse
import csv
import math
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--variants", help="comma-separated, in column order (default: as found)")
    ap.add_argument("--ratio", action="append", default=[], metavar="A/B")
    ap.add_argument("--where", action="append", default=[], metavar="COL=VALUE",
                    help="keep only rows with this column value (repeatable)")
    args = ap.parse_args()

    rows = []
    for path in args.csv:
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    for cond in args.where:
        col, _, val = cond.partition("=")
        rows = [r for r in rows if r.get(col) == val]
    if not rows:
        sys.exit("no rows")

    variants = args.variants.split(",") if args.variants else list(dict.fromkeys(r["variant"] for r in rows))
    ratios = [tuple(x.split("/", 1)) for x in args.ratio]

    best, one = {}, {}
    for r in rows:
        key = (r["d_model"], r["d_ff"], r["variant"], int(r["M"]))
        med, t = float(r["median_ms"]), int(r["threads"])
        if key not in best or med < best[key][0]:
            best[key] = (med, t)
        if t == 1:
            one[key] = min(med, one.get(key, math.inf))

    shapes = list(dict.fromkeys((r["d_model"], r["d_ff"]) for r in rows))
    for d, f in shapes:
        print(f"{d} x {f}   median ms: 1 thread | best (threads)")
        head = f"{'M':>5}" + "".join(f"  {v:>24}" for v in variants) + "".join(f"  {a + '/' + b:>{len(a) + len(b) + 1}}" for a, b in ratios)
        print(head)
        print("-" * len(head))
        for M in sorted({int(r["M"]) for r in rows if (r["d_model"], r["d_ff"]) == (d, f)}):
            line = f"{M:>5}"
            for v in variants:
                b = best.get((d, f, v, M))
                o = one.get((d, f, v, M))
                cell = "" if b is None else (f"{o:.3f}" if o is not None else "-") + f" | {b[0]:.3f} ({b[1]})"
                line += f"  {cell:>24}"
            for a, bb in ratios:
                x, y = best.get((d, f, a, M)), best.get((d, f, bb, M))
                line += f"  {(f'{x[0] / y[0]:.2f}x' if x and y else '-'):>{len(a) + len(bb) + 1}}"
            print(line)
        print()


if __name__ == "__main__":
    main()
