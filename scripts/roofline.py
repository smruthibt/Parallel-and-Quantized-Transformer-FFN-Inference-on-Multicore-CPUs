#!/usr/bin/env python3
"""Roofline of the FFN per token count M, from measured ceilings (stdlib only; D-58).

  python3 scripts/roofline.py results/07_machine-turin results/06_cold_cache-turin/cold.csv

Ceilings (all measured in step 07, at the given thread count):
  compute  ffn_peak: FP32 = widest FMA form; INT8 = the form the auto kernel uses
           (vpdpbusd zmm if present, else ymm; else |a|*sign(b,a) maddubs on AVX2; SMMLA/SDOT on ARM)
  memory   ffn_membw read bandwidth: DRAM = the 1 GB working set; "in cache" = the working set
           closest to (at least) the layer's weight bytes
Arithmetic intensity counts only weight bytes (activations are small next to them for M <= 256):
  ops = 4 M d f (two GEMMs, 2 ops per multiply-add), weight bytes = 2 d f x (4 FP32 | 1 INT8),
  so AI = M/2 ops/byte for FP32 and 2M for INT8.
Measured = fastest thread count of each family in step 06 (FP32: any FP32 variant; INT8: opt_int8),
  whole FFN (GELU and quantisation included), warm and cold (256 MB flush before every repetition).
"""
import csv
import math
import os
import re
import sys
from collections import defaultdict


def parse_peak(path):
    peaks = defaultdict(dict)  # form -> threads -> GMAC/s
    for line in open(path):
        m = re.match(r"^(\w+)\s+.*?\s(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
        if m and (m.group(1).startswith("fp32_") or m.group(1).startswith("int8_")):
            peaks[m.group(1)][int(m.group(2))] = float(m.group(3))
    return peaks


def parse_membw(path):
    bw = defaultdict(dict)  # threads -> KB -> GB/s
    for m in re.finditer(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+\d+\s*$", open(path).read(), re.M):
        bw[int(m.group(1))][int(m.group(2))] = float(m.group(3))
    return bw


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    mdir, cold_csv = sys.argv[1], sys.argv[2]
    peaks = parse_peak(os.path.join(mdir, "logs", "peak.stdout.log"))
    bw = parse_membw(os.path.join(mdir, "logs", "membw.stdout.log"))
    rows = list(csv.DictReader(open(cold_csv, newline="")))
    T = max(bw)  # all cores
    fp_form = next(f for f in ("fp32_fma_512", "fp32_fma_256", "fp32_fmla_128") if f in peaks)
    i8_form = next(f for f in ("int8_vnni_512", "int8_vnni_256", "int8_smmla_128", "int8_sign_maddubs_256",
                               "int8_sdot_128") if f in peaks)
    dram = {t: bw[t][max(bw[t])] for t in bw}

    def bw_at(t, nbytes):
        sizes = sorted(bw[t])
        kb = next((s for s in sizes if s * 1024 >= nbytes), sizes[-1])
        return bw[t][kb], kb

    print(f"Ceilings on {T} threads (and 1 thread):")
    for t in sorted({1, T}):
        print(f"  {t:>2} thr  FP32 {fp_form} {2 * peaks[fp_form].get(t, math.nan):8.0f} GOP/s   "
              f"INT8 {i8_form} {2 * peaks[i8_form].get(t, math.nan):8.0f} GOP/s   DRAM read {dram[t]:6.1f} GB/s")
    best = {}
    for r in rows:
        fam = "INT8" if r["variant"].endswith("int8") else "FP32"
        k = (r["d_model"], r["d_ff"], int(r["M"]), fam, int(r["flush_mb"]) > 0)
        if k not in best or float(r["median_ms"]) < float(best[k]["median_ms"]):
            best[k] = r
    for d, f in dict.fromkeys((r["d_model"], r["d_ff"]) for r in rows):
        d_, f_ = int(d), int(f)
        print(f"\n== {d} x {f} on {T} threads: attainable = min(compute peak, AI x bandwidth); GOP/s")
        for fam, wb, form in (("FP32", 4, fp_form), ("INT8", 1, i8_form)):
            wbytes = 2 * d_ * f_ * wb
            cache_bw, kb = bw_at(T, wbytes)
            print(f"  {fam}: weights {wbytes / 1e6:.1f} MB; in-cache read BW {cache_bw:.0f} GB/s (working set {kb // 1024} MB), "
                  f"DRAM {dram[T]:.0f} GB/s, peak {2 * peaks[form][T]:.0f} GOP/s")
            print(f"  {'M':>5} {'AI op/B':>8} {'roof cache':>10} {'meas warm':>10} {'%':>5} {'roof DRAM':>10} {'meas cold':>10} {'%':>5}  bound (cold)")
            for M in sorted({int(r["M"]) for r in rows if (r["d_model"], r["d_ff"]) == (d, f)}):
                ops = 4.0 * M * d_ * f_
                ai = ops / wbytes
                peak = 2 * peaks[form][T]
                roof_c, roof_d = min(peak, ai * cache_bw), min(peak, ai * dram[T])
                w, c = best.get((d, f, M, fam, False)), best.get((d, f, M, fam, True))
                gw = ops / (float(w["median_ms"]) * 1e6) if w else math.nan
                gc = ops / (float(c["median_ms"]) * 1e6) if c else math.nan
                bound = "memory" if ai * dram[T] < peak else "compute"
                print(f"  {M:>5} {ai:>8.1f} {roof_c:>10.0f} {gw:>10.0f} {100 * gw / roof_c:>5.0f} {roof_d:>10.0f} {gc:>10.0f} "
                      f"{100 * gc / roof_d:>5.0f}  {bound}")


if __name__ == "__main__":
    main()
