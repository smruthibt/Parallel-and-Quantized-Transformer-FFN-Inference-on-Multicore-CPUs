#!/usr/bin/env python3
"""Compare two ffn_bench CSVs row by row (same label/variant/decomp/M/threads/flush_mb).

Usage: compare_runs.py REAL.csv OTHER.csv [--label default]

Prints, for every matching configuration, the median_ms of both files and the relative
difference (OTHER - REAL) / REAL, then a summary (median / max |diff|). Used to check how far
step 12's synthetic-weights run is from the real-weights run (same shape, different values).
"""
import csv
import statistics
import sys

KEY = ("label", "variant", "kernel", "decomp", "M", "threads", "flush_mb")


def load(path):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[tuple(r[k] for k in KEY)] = float(r["median_ms"])
    return rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    only = None
    if "--label" in sys.argv:
        only = sys.argv[sys.argv.index("--label") + 1]
        args = [a for a in args if a != only]
    a, b = load(args[0]), load(args[1])
    keys = sorted(k for k in a if k in b and (only is None or k[0] == only))
    if not keys:
        print("no matching configurations (labels/variants differ?)")
        return 1
    print(f"{'label':<18}{'variant':<14}{'decomp':<8}{'M':>4}{'flush':>6}{'real_ms':>10}{'other_ms':>10}{'diff%':>8}")
    diffs = []
    for k in keys:
        label, variant, _, decomp, M, _, flush = k
        d = 100.0 * (b[k] - a[k]) / a[k]
        diffs.append(d)
        print(f"{label:<18}{variant:<14}{decomp:<8}{M:>4}{flush:>6}{a[k]:>10.4f}{b[k]:>10.4f}{d:>+8.1f}")
    ad = [abs(d) for d in diffs]
    print(f"\n{len(diffs)} configurations; median |diff| {statistics.median(ad):.1f}%, "
          f"mean diff {statistics.mean(diffs):+.1f}%, max |diff| {max(ad):.1f}%")
    only_a = [k for k in a if k not in b]
    if only_a:
        print(f"{len(only_a)} real-run rows have no match (e.g. new labels such as place_block exist only in one file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
