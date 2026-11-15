#!/usr/bin/env python3
"""Table for step 14 (page-level NUMA placement). Stdlib only.

  python3 scripts/numa_pages_table.py results/14_numa_pages-rome

Reads logs/<placement>_<short|long>_r<k>.stdout.log written by `ffn_bench --page-report` and prints, per
placement and duration, the share of the packed-weight pages that sit on the NUMA node of the thread reading their
block ("local %"), the node histogram, the huge pages of the mapping and the madvise return codes, after
packing and after timing; the small arrays are listed from the first process of each placement.
"""
import glob
import os
import re
import statistics as st
import sys
from collections import defaultdict


def parse(path):
    out = {"when": {}}
    cur = None
    for line in open(path, errors="replace"):
        m = re.match(r"^# placement (after \w+): place=(\S+) threads=(\d+) numa_balancing=(\S*) transparent_hugepage=(.*)$", line)
        if m:
            cur = m.group(1)
            out["when"][cur] = {"mat": {}, "small": {}}
            out["threads"], out["balancing"], out["thp"] = m.group(3), m.group(4) or "n/a", m.group(5).strip()
            continue
        if cur is None:
            continue
        m = re.match(r"^#   (W\d) packed: \d+ B, \d+ pages, huge pages in its mapping (-?\d+) kB, "
                     r"madvise\(NOHUGEPAGE\) rc (-?\d+), madvise\(DONTNEED\) rc (-?\d+)", line)
        if m:
            out["when"][cur]["mat"].setdefault(m.group(1), {}).update(huge=int(m.group(2)), nh=m.group(3), dn=m.group(4))
            continue
        m = re.match(r"^#     (W\d) packed: nodes \{([^}]*)\}; (\d+)% of the pages", line)
        if m:
            out["when"][cur]["mat"].setdefault(m.group(1), {}).update(nodes=m.group(2), local=int(m.group(3)))
            continue
        m = re.match(r"^#   (scale1|bias1|comp1|x quantised|h quantised|h fp32) +\d+ B, +\d+ pages, nodes \{([^}]*)\}", line)
        if m:
            out["when"][cur]["small"][m.group(1)] = m.group(2)
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    logs = sorted(glob.glob(os.path.join(sys.argv[1], "logs", "*_r*.stdout.log")))
    if not logs:
        sys.exit("no logs found")
    groups = defaultdict(list)
    for p in logs:
        m = re.match(r"(.+)_(short|long)_r(\d+)\.stdout\.log$", os.path.basename(p))
        if m:
            groups[(m.group(1), m.group(2))].append(parse(p))
    first = next(iter(groups.values()))[0]
    print(f"threads {first.get('threads', '?')}, numa_balancing {first.get('balancing', '?')}, "
          f"transparent_hugepage {first.get('thp', '?')}\n")
    hdr = f"{'placement':<10} {'run':<6} {'when':<14} {'matrix':<4} {'local % per process':<22} {'median':>6}  {'huge kB':>8} {'madvise rc':>11}  nodes (first process)"
    print(hdr)
    print("-" * len(hdr))
    for key in sorted(groups, key=lambda k: (["first", "il", "block", "block_thp"].index(k[0]) if k[0] in ("first", "il", "block", "block_thp") else 9, k[1] != "short")):
        runs = groups[key]
        for when in ("after packing", "after timing"):
            for mat in ("W1", "W2"):
                vals = [r["when"].get(when, {}).get("mat", {}).get(mat, {}) for r in runs]
                locs = [v["local"] for v in vals if "local" in v]
                if not locs:
                    continue
                v0 = vals[0]
                print(f"{key[0]:<10} {key[1]:<6} {when:<14} {mat:<4} {','.join(map(str, locs)):<22} {st.median(locs):>6.0f}  "
                      f"{v0.get('huge', -1):>8} {v0.get('nh', '?') + '/' + v0.get('dn', '?'):>11}  {v0.get('nodes', '')}")
    print("\nsmall arrays (first process of each placement, after timing):")
    seen = set()
    for key in sorted(groups):
        if key[0] in seen or key[1] != "short":
            continue
        seen.add(key[0])
        small = groups[key][0]["when"].get("after timing", {}).get("small", {})
        print(f"  {key[0]:<10} " + "; ".join(f"{k} {v}" for k, v in small.items()))


if __name__ == "__main__":
    main()
