#!/usr/bin/env python3
"""Print compact tables from ffn_bench CSV files (stdlib only).

  python3 scripts/summarize.py results/02_decomposition/decomp.csv
  python3 scripts/summarize.py FILE.csv --stages           # per-stage medians

For each (variant, kernel, decomp, quantisation, weights, M, threads) row it shows
the FFN shape (d_model x d_ff), median latency, p10-p90 spread, speedup vs
serial_fp32 at the same M and weights (if present in the file), parallel
efficiency vs the same configuration at 1 thread, and error vs FP32 and PyTorch.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict

STAGES = ["t_quant_x", "t_gemm1", "t_bias_gelu", "t_quant_h", "t_gemm2", "t_bias2"]


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--stages", action="store_true")
    args = ap.parse_args()

    rows = []
    for path in args.csv:
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        sys.exit("no rows")

    def cfg(r):
        return (r["variant"], r["kernel"], r["decomp"], r["fused"], r["wq"], r["aq"], r["agran"], r["weights"],
                r.get("tile", ""))

    serial = {}
    one_thread = {}
    for r in rows:
        M = int(r["M"])
        if r["variant"] == "serial_fp32":
            serial[(r["weights"], M)] = fnum(r["median_ms"])
        if int(r["threads"]) == 1:
            one_thread[(cfg(r), M)] = fnum(r["median_ms"])

    hdr = (f"{'variant':<14} {'shape':<9} {'kernel':<9} {'decomp':<6} {'quant':<28} {'M':>4} {'thr':>4} "
           f"{'median_ms':>10} {'p10-p90 ms':>17} {'x_sfp32':>8} {'eff':>6} {'relL2_fp32':>10} {'relL2_torch':>11}")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: (cfg(r), int(r["M"]), int(r["threads"]))):
        M, t = int(r["M"]), int(r["threads"])
        med = fnum(r["median_ms"])
        base = serial.get((r["weights"], M), math.nan)
        t1 = one_thread.get((cfg(r), M), math.nan)
        eff = t1 / (med * t) if t > 1 else 1.0
        quant = f"{r['wq']}/{r['aq']}/{r['agran']}" if r["variant"].endswith("int8") else "-"
        if r["variant"] == "midterm_fp32":
            dec = f"t{r.get('tile', '?')}"
        elif "parallel" in r["variant"] or r["variant"] == "opt_int8":
            dec = r["decomp"]
        else:
            dec = "-"
        shape = f"{r['d_model']}x{r['d_ff']}"
        print(f"{r['variant']:<14} {shape:<9} {r['kernel']:<9} {dec:<6} {quant:<28} {M:>4} {t:>4} {med:>10.4f} "
              f"{fnum(r['p10_ms']):>8.4f}-{fnum(r['p90_ms']):<8.4f} {base / med:>8.2f} {eff:>6.2f} "
              f"{fnum(r['rel_l2_vs_fp32']):>10.2e} {fnum(r['rel_l2_vs_torch']):>11.2e}")
        if args.stages:
            parts = [f"{s[2:]}={fnum(r[s]):.4f}" for s in STAGES if fnum(r[s]) > 0]
            print(f"{'':>20} stages(ms): " + " ".join(parts))


if __name__ == "__main__":
    main()
