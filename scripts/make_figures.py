#!/usr/bin/env python3
"""Report figures drawn from the recorded results (results/*/ CSVs). Writes figures/*.png and *.pdf.

  python3 scripts/make_figures.py            # all figures
  python3 scripts/make_figures.py fig1 fig3  # a subset

fig1  INT8 speedup over the best FP32 by token count        (step 06: rome, turin; warm and cold)
fig2  What speeds up cold INT8: placement x decomposition   (step 12: rome, turin)
fig3  Perplexity cost of INT8 FFNs, per quantisation config (step 11)
fig4  Optimised INT8 kernels side by side                       (step 05: rome, turin, M2 Pro)
fig5  Roofline of the FFN from measured ceilings            (steps 06, 07: rome, turin)
fig6  INT8 (accurate recipe) vs FP32 on interleaved pages    (step 13: rome, turin; skipped until step 13 has run)
fig7  Amdahl's prediction vs the measured GPT-2 speedup    (step 21 on turin, isolated speedups from step 20)

Every number is recomputed from the CSVs each time; nothing is typed in. Colours: two categorical
hues (blue, orange) validated with the dataviz skill's validate_palette.js (light mode, ALL CHECKS
PASS, worst CVD delta-E 24.7); text uses neutral ink tokens, never the series colour. Texture
(hatching) carries the second encoding where hue is already used, so the figures survive greyscale.
"""
import csv
import math
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#767571"
GRID = "#e4e3de"
GRAY = "#b9b8b2"
BLUE = "#2a78d6"  # categorical slot 1
ORANGE = "#eb6834"  # categorical slot 2


def tint(hex_color, amount=0.30):
    """The colour at `amount` opacity over the surface (a wash, for hatched bars)."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], float)
    s = np.array([int(SURFACE[i:i + 2], 16) for i in (1, 3, 5)], float)
    r = (amount * c + (1 - amount) * s).round().astype(int)
    return "#%02x%02x%02x" % tuple(r)


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.linewidth": 1.0, "axes.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 3, "ytick.major.size": 0,
        "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
        "font.size": 9.5, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 9,
        "hatch.linewidth": 1.4,
    })


def load(rel):
    with open(os.path.join(ROOT, rel), newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/%s.png / .pdf" % name)


def title_block(fig, title, sub):
    fig.text(0.01, 1.0, title, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    fig.text(0.01, 0.965, sub, fontsize=9, color=INK2, va="bottom")


# ------------------------------------------------------------------------------------------ fig 1
def fig1():
    machines = [("rome", "rome: EPYC 7302P (Zen 2), AVX2"), ("turin", "turin: EPYC 9115 (Zen 5), AVX-512 VNNI")]
    shapes = [("3072", "GPT-2 small, 768x3072"), ("4096", "GPT-2 medium, 1024x4096")]
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 6.6), sharex=True, sharey=True)
    for ci, (mach, mtitle) in enumerate(machines):
        rows = load(f"results/06_cold_cache-{mach}/cold.csv")
        # warm: also pool step 04 (same job; it tunes FP32 further: parallel tiles, more midterm tiles), so "best FP32"
        # is as strong as the recorded runs allow; cold uses step 06 only (the only cold data of that sweep)
        rows = rows + [r for r in load(f"results/04_model_size-{mach}/model_size.csv") if int(r["flush_mb"]) == 0]
        for ri, (dff, stitle) in enumerate(shapes):
            ax = axs[ri][ci]
            fp32, int8 = defaultdict(lambda: math.inf), defaultdict(lambda: math.inf)
            for r in rows:
                if r["d_ff"] != dff:
                    continue
                key = (int(r["flush_mb"]) > 0, int(r["M"]))
                t = float(r["median_ms"])
                tgt = int8 if r["variant"] == "opt_int8" else fp32
                tgt[key] = min(tgt[key], t)
            Ms = sorted({k[1] for k in fp32})
            xs = [math.log2(m) for m in Ms]
            ax.axhline(1.0, color=GRAY, linewidth=1.0, zorder=1)
            ys = {}
            for cold, color in ((False, BLUE), (True, ORANGE)):
                y = [fp32[(cold, m)] / int8[(cold, m)] for m in Ms]
                ys[cold] = y
                ax.plot(xs, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
                ax.plot(xs, y, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
            for idx in (0, len(Ms) - 1):  # label the two ends; the larger value above, the smaller below
                a, b = ys[False][idx], ys[True][idx]
                if abs(math.log2(a / b)) < 0.15:
                    ax.annotate(f"{(a + b) / 2:.1f}x", (xs[idx], max(a, b)), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=8.5, color=INK2)
                else:
                    hi, lo = (a, b) if a > b else (b, a)
                    ax.annotate(f"{hi:.1f}x", (xs[idx], hi), xytext=(0, 9), textcoords="offset points", ha="center",
                                fontsize=8.5, color=INK2)
                    ax.annotate(f"{lo:.1f}x", (xs[idx], lo), xytext=(0, -15), textcoords="offset points", ha="center",
                                fontsize=8.5, color=INK2)
            ax.set_yscale("log", base=2)
            ax.set_yticks([1, 2, 4, 8, 16])
            ax.set_yticklabels(["1x", "2x", "4x", "8x", "16x"])
            ax.minorticks_off()
            ax.set_ylim(0.8, 20)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(m) for m in Ms])
            ax.set_xlim(-0.5, xs[-1] + 0.5)
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            ax.set_title(f"{mtitle}\n{stitle}" if ri == 0 else stitle, loc="left", fontsize=9.5)
            if ri == 1:
                ax.set_xlabel("tokens per call M (1 = decode, 256 = prefill)")
            if ci == 0:
                ax.set_ylabel("speedup of INT8 over best FP32")
    handles = [Line2D([0], [0], color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE,
                      label="warm cache"),
               Line2D([0], [0], color=ORANGE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE,
                      label="cold cache (256 MB flushed before every call)")]
    fig.legend(handles=handles, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 0.945), borderaxespad=0)
    title_block(fig, "INT8 speedup over the best FP32, by token count",
                "Best configuration of each side per point. Default first-touch pages, which handicap FP32 on rome. "
                "Source: steps 04, 06.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig1_int8_speedup")


# ------------------------------------------------------------------------------------------ fig 2
def fig2():
    machines = [("rome", "rome (4 NUMA nodes)"), ("turin", "turin (1 NUMA node, control)")]
    Ms = [1, 8, 32, 256]
    series = [("interleave", BLUE, False), ("interleave+tiles", BLUE, True),
              ("place_block", ORANGE, False), ("place_block+tiles", ORANGE, True)]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    w = 0.19
    for ax, (mach, mtitle) in zip(axs, machines):
        rows = load(f"results/12_cold_numa-{mach}/cold_numa.csv")
        ms = defaultdict(list)
        for r in rows:
            if r["variant"] == "opt_int8" and int(r["flush_mb"]) > 0:
                ms[(r["label"], int(r["M"]))].append(float(r["median_ms"]))
        ax.axhline(1.0, color=INK2, linewidth=1.0, zorder=5)
        for gi, M in enumerate(Ms):
            base = st.median(ms[("default", M)])
            best = (0, None, 0)
            for si, (lab, color, tiles) in enumerate(series):
                x = gi + (si - 1.5) * (w + 0.02)
                vals = ms[(lab, M)]
                h = base / st.median(vals)
                if tiles:
                    ax.bar(x, h, w, color=tint(color), edgecolor="none", zorder=2)
                    ax.bar(x, h, w, facecolor="none", edgecolor=color, hatch="////", linewidth=0, zorder=3)
                else:
                    ax.bar(x, h, w, color=color, edgecolor="none", zorder=2)
                for v in vals:  # each process
                    ax.plot([x], [base / v], "o", color=INK, markersize=3.2, markeredgecolor=SURFACE,
                            markeredgewidth=0.8, zorder=6)
                if h > best[0]:
                    best = (h, x, max(h, base / min(vals)))
            ax.annotate(f"{best[0]:.1f}x", (best[1], best[2]), xytext=(0, 6), textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK2)
        ax.set_xticks(range(len(Ms)))
        ax.set_xticklabels([f"M = {m}" for m in Ms])
        ax.set_xlim(-0.6, len(Ms) - 0.4)
        ax.set_ylim(0, 5.3)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_title(mtitle, loc="left")
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("cold-cache speedup over default placement")
    legend = [Patch(facecolor=BLUE, label="interleave (numactl)"), Patch(facecolor=ORANGE, label="place_block (first touch)"),
              Patch(facecolor=tint(GRAY, 0.45), edgecolor=INK2, hatch="////", linewidth=0, label="+ tiles decomposition"),
              Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor=SURFACE, markersize=5,
                     label="one process (3 per bar)")]
    fig.legend(handles=legend, loc="upper left", ncol=4, bbox_to_anchor=(0.0, 0.945), borderaxespad=0, columnspacing=1.6)
    title_block(fig, "What speeds up cold INT8 on a NUMA machine: placement and decomposition",
                "opt_int8, GPT-2 medium layer 12, 16 threads. Bars are the median of 3 processes. The line marks the default (1x). Source: step 12.")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, "fig2_numa_placement")


# ------------------------------------------------------------------------------------------ fig 3
def fig3():
    rows = load("results/11_perplexity/perplexity.csv")
    models = [("gpt2", "GPT-2 small"), ("gpt2-medium", "GPT-2 medium")]

    def name(r):
        w = "W per-channel" if r["wq"] == "per_channel" else "W per-tensor"
        a = ("sym" if r["aq"] == "sym" else "asym") + (" per-token" if r["agran"] == "per_token" else " per-tensor")
        return f"{w}, A {a}"

    ppl = {m: {r["config"]: float(r["perplexity"]) for r in rows if r["model"] == m} for m, _ in models}
    base = {m: ppl[m]["fp32"] for m, _ in models}
    cfgs = [r["config"] for r in rows if r["model"] == "gpt2" and r["config"] != "fp32"]
    label = {r["config"]: name(r) for r in rows if r["config"] != "fp32"}
    default_cfg = "int8:per_channel:sym:per_tensor"  # D-09: the pipeline's default quantisation
    inc = {m: {c: 100 * (ppl[m][c] / base[m] - 1) for c in cfgs} for m, _ in models}
    order = sorted(cfgs, key=lambda c: inc["gpt2"][c])  # best first, by the small model
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True)
    for ax, (m, mname) in zip(axs, models):
        ys = np.arange(len(order))[::-1]
        for y, c in zip(ys, order):
            color = BLUE if c == default_cfg else GRAY
            ax.barh(y, inc[m][c], height=0.55, color=color, edgecolor="none", zorder=2)
            ax.annotate(f"+{inc[m][c]:.1f}%", (inc[m][c], y), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK2)
        ax.set_yticks(ys)
        ax.set_yticklabels([label[c] for c in order])
        ax.set_xlim(0, max(inc[m].values()) * 1.18)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{mname} (FP32 perplexity {base[m]:.2f})", loc="left")
        ax.set_xlabel("perplexity increase over FP32 (%), WikiText-2")
    legend = [Patch(facecolor=BLUE, label="pipeline default (D-09)"), Patch(facecolor=GRAY, label="other configurations")]
    fig.legend(handles=legend, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 0.945), borderaxespad=0)
    title_block(fig, "Quality cost of INT8 FFNs, by quantisation configuration",
                "Perplexity with every block's FFN replaced by its INT8 emulation. Attention and the LM head stay FP32. "
                "Ordered by the small model. Source: step 11.")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, "fig3_perplexity")


# ------------------------------------------------------------------------------------------ fig 4
KERNEL_SLOTS = [BLUE, ORANGE, "#1baf7a", "#eda100"]  # categorical slots 1-4, in order (validated, labels required)


def fig4():
    machines = [("rome", "results/05_int8_kernels-rome", "rome: EPYC 7302P (AVX2)", 16),
                ("turin", "results/05_int8_kernels-turin", "turin: EPYC 9115 (AVX-512 VNNI)", 16),
                ("m2", "results/05_int8_kernels", "M2 Pro (NEON, 8 performance cores)", 8)]
    fig, axs = plt.subplots(2, 3, figsize=(12.6, 6.8), sharex=True)
    for ci, (mach, rel, mtitle, nthr) in enumerate(machines):
        rows = [r for r in load(rel + "/kernels.csv") if r["d_ff"] == "4096"]
        kernels = list(dict.fromkeys(r["kernel"] for r in rows))
        colored = [k for k in kernels if k != "scalar"]
        color = {k: KERNEL_SLOTS[i] for i, k in enumerate(colored)}
        color["scalar"] = GRAY
        for ri, thr in enumerate((1, nthr)):
            ax = axs[ri][ci]
            ends = []
            for k in kernels:
                pts = sorted((int(r["M"]), float(r["gops"])) for r in rows if r["kernel"] == k and int(r["threads"]) == thr)
                xs = [math.log2(m) for m, _ in pts]
                ys = [g for _, g in pts]
                ax.plot(xs, ys, color=color[k], linewidth=2, solid_capstyle="round", zorder=3)
                ax.plot(xs, ys, "o", color=color[k], markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=4)
                ends.append((ys[-1], k, xs[-1]))
            # direct labels right of the last point, pushed apart in log space so they never overlap
            ends.sort()
            lys = []
            for y, k, x in ends:
                ly = y
                if lys and math.log10(ly / lys[-1]) < 0.085:
                    ly = lys[-1] * 10 ** 0.085
                lys.append(ly)
                ax.text(x + 0.35, ly, k + (" (first)" if k == "x86" else ""), fontsize=8.5, color=INK2, va="center", ha="left")
                ax.plot([x + 0.28, x + 0.33], [y, ly], color=GRID, linewidth=1.0, zorder=1)  # small leader when nudged
            ax.set_yscale("log")
            ax.yaxis.grid(True, which="major")
            ax.set_axisbelow(True)
            ax.set_xticks([math.log2(m) for m in (1, 8, 32, 64, 128, 256)])
            ax.set_xticklabels(["1", "8", "32", "64", "128", "256"], fontsize=8.5)
            ax.set_xlim(-0.4, 8 + 3.4)
            ax.minorticks_off()
            ax.tick_params(axis="y", length=0)
            ax.set_title((mtitle + "\n" if ri == 0 else "") + ("1 thread" if thr == 1 else f"{thr} threads"), loc="left",
                         fontsize=9.5)
            if ri == 1:
                ax.set_xlabel("tokens per call (M)")
            if ci == 0:
                ax.set_ylabel("FFN throughput (GOP/s, whole layer)")
    title_block(fig, "Optimised INT8 kernels side by side (opt_int8, GPT-2 medium layer 12)",
                "Whole-FFN throughput with warm caches, including quantisation, GELU and dequantisation. "
                "Scalar (grey) is the portable packed kernel. Source: step 05.")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig4_int8_kernels")


# ------------------------------------------------------------------------------------------ fig 5
def fig5():
    import roofline as rl  # scripts/roofline.py: same parsers, so the ceilings are the ones the text report uses

    machines = [("rome", "rome: EPYC 7302P (Zen 2, AVX2)"), ("turin", "turin: EPYC 9115 (Zen 5, AVX-512 VNNI)")]
    d, f = 1024, 4096
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 5.0), sharey=False)
    for ax, (mach, mtitle) in zip(axs, machines):
        mdir = os.path.join(ROOT, f"results/07_machine-{mach}")
        peaks = rl.parse_peak(os.path.join(mdir, "logs", "peak.stdout.log"))
        bw = rl.parse_membw(os.path.join(mdir, "logs", "membw.stdout.log"))
        T = max(bw)
        fp_form = next(x for x in ("fp32_fma_512", "fp32_fma_256", "fp32_fmla_128") if x in peaks)
        i8_form = next(x for x in ("int8_vnni_512", "int8_vnni_256", "int8_smmla_128", "int8_sign_maddubs_256",
                                   "int8_sdot_128") if x in peaks)
        dram = bw[T][max(bw[T])]  # GB/s at the 1 GB working set
        peak = {"FP32": 2 * peaks[fp_form][T], "INT8": 2 * peaks[i8_form][T]}
        rows = [r for r in load(f"results/06_cold_cache-{mach}/cold.csv") if r["d_ff"] == str(f)]
        best = {}
        for r in rows:
            fam = "INT8" if r["variant"].endswith("int8") else "FP32"
            k = (int(r["M"]), fam, int(r["flush_mb"]) > 0)
            t = float(r["median_ms"])
            if k not in best or t < best[k]:
                best[k] = t
        Ms = sorted({k[0] for k in best})
        xlo, xhi = 0.3, 1000.0
        xs = np.array([xlo, xhi])
        # roofs: DRAM bandwidth slope, then the compute ceilings (thin, neutral, labelled directly)
        ax.plot(xs, xs * dram, color=INK2, linewidth=1.6, zorder=2)
        for fam, ls in (("FP32", (0, (5, 3))), ("INT8", "-")):
            ax.plot([peak[fam] / dram, xhi], [peak[fam]] * 2, color=INK2, linewidth=1.6, linestyle=ls, zorder=2)
        if abs(math.log(peak["INT8"] / peak["FP32"])) < 0.1:  # nearly the same ceiling (AVX2 machine): one label
            ax.annotate(f"INT8 {peak['INT8']:,.0f} | FP32 {peak['FP32']:,.0f} peak", (xhi, max(peak.values())), xytext=(-4, 7),
                        textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
        else:
            for fam, dy in (("INT8", 6), ("FP32", -14)):
                ax.annotate(f"{fam} peak {peak[fam]:,.0f}", (xhi, peak[fam]), xytext=(-4, dy), textcoords="offset points",
                            ha="right", fontsize=8.5, color=INK2)
        ax.text(0.03, 0.95, f"diagonal: DRAM read {dram:.0f} GB/s", transform=ax.transAxes, ha="left", va="top",
                fontsize=8.5, color=INK2)
        for fam, marker, wbytes in (("FP32", "o", 4), ("INT8", "s", 1)):
            for cold, color in ((False, BLUE), (True, ORANGE)):
                ai = [4.0 * M * d * f / (2 * d * f * wbytes) for M in Ms]
                gops = [4.0 * M * d * f / (best[(M, fam, cold)] * 1e6) for M in Ms]
                ax.plot(ai, gops, color=color, linewidth=1.3, alpha=0.55, zorder=3)
                ax.plot(ai, gops, marker, color=color, markersize=7.5, markeredgecolor=SURFACE, markeredgewidth=1.2,
                        linestyle="none", zorder=4)
                if cold:  # label the token count at both ends of each cold path
                    for M, a, g in ((Ms[0], ai[0], gops[0]), (Ms[-1], ai[-1], gops[-1])):
                        ax.annotate(f"M={M}", (a, g), xytext=(0, -14), textcoords="offset points", ha="center",
                                    fontsize=7.8, color=MUTED)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(5, peak["INT8"] * 2.2)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.minorticks_off()
        ax.set_xticks([0.5, 2, 8, 32, 128, 512])
        ax.set_xticklabels(["0.5", "2", "8", "32", "128", "512"])
        ax.tick_params(axis="y", length=0)
        ax.set_title(mtitle, loc="left")
        ax.set_xlabel("arithmetic intensity (ops per weight byte)")
        ax.set_ylabel("GOP/s for the whole FFN (peaks labelled in GOP/s)")
    legend = [Line2D([0], [0], marker="o", color="none", markerfacecolor=INK2, markeredgecolor=SURFACE, markersize=8,
                     label="FP32 (best variant)"),
              Line2D([0], [0], marker="s", color="none", markerfacecolor=INK2, markeredgecolor=SURFACE, markersize=8,
                     label="INT8 (opt_int8)"),
              Patch(facecolor=BLUE, label="warm cache"), Patch(facecolor=ORANGE, label="cold cache")]
    fig.legend(handles=legend, loc="upper left", ncol=4, bbox_to_anchor=(0.0, 0.945), borderaxespad=0, columnspacing=1.6)
    title_block(fig, "Roofline of the FFN from measured ceilings (GPT-2 medium layer 12, all cores)",
                "Weight-byte intensity: FP32 M/2, INT8 2M ops per byte. Warm points can sit above the DRAM slope because "
                "the weights are cache-resident. Source: steps 06, 07.")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, "fig5_roofline")


# ------------------------------------------------------------------------------------------ fig 6
def fig6():
    """Fair comparison (step 13): FP32 on interleaved pages vs INT8 with the accurate quantisation recipe."""
    machines = [("rome", "rome: EPYC 7302P (Zen 2), AVX2"), ("turin", "turin: EPYC 9115 (Zen 5), AVX-512 VNNI")]
    paths = {m: os.path.join(ROOT, f"results/13_fair_baseline-{m}/fair.csv") for m, _ in machines}
    if not all(os.path.exists(p) for p in paths.values()):
        print("skip fig6: results/13_fair_baseline-{rome,turin}/fair.csv not found (run step 13 on ARC)")
        return
    data = {m: load(f"results/13_fair_baseline-{m}/fair.csv") for m, _ in machines}
    for m, _ in machines:  # the small layer may have been run separately (OUT_TAG=_small)
        extra = f"results/13_fair_baseline_small-{m}/fair.csv"
        if os.path.exists(os.path.join(ROOT, extra)):
            data[m] = data[m] + load(extra)
    shapes = [(dff, t) for dff, t in (("3072", "GPT-2 small, 768x3072"), ("4096", "GPT-2 medium, 1024x4096"))
              if any(r["d_ff"] == dff for rows in data.values() for r in rows)]  # only shapes that were run
    fig, axs = plt.subplots(len(shapes), 2, figsize=(9.4, 3.6 * len(shapes) + 0.9), sharex=True, sharey=True, squeeze=False)
    for ci, (mach, mtitle) in enumerate(machines):
        for ri, (dff, stitle) in enumerate(shapes):
            ax = axs[ri][ci]
            best = defaultdict(lambda: math.inf)  # (kind, cold, M) -> ms
            for r in data[mach]:
                if r["d_ff"] != dff:
                    continue
                if r["variant"] == "opt_int8":
                    acc = r["wq"] == "per_channel" and r["aq"] == "asym" and r["agran"] == "per_token"
                    dfl = r["wq"] == "per_channel" and r["aq"] == "sym" and r["agran"] == "per_tensor"
                    kind = "acc" if acc else "def" if dfl else None
                else:
                    kind = "fp32"
                if kind is None:
                    continue
                k = (kind, int(r["flush_mb"]) > 0, int(r["M"]))
                best[k] = min(best[k], float(r["median_ms"]))
            Ms = sorted({k[2] for k in best if k[0] == "fp32"})
            xs = [math.log2(m) for m in Ms]
            ax.axhline(1.0, color=GRAY, linewidth=1.0, zorder=1)
            ys = {}
            for cold, color in ((False, BLUE), (True, ORANGE)):
                for kind, lw, alpha, marker in (("def", 1.4, 0.45, False), ("acc", 2.0, 1.0, True)):
                    y = [best[("fp32", cold, m)] / best[(kind, cold, m)] for m in Ms]
                    ax.plot(xs, y, color=color, linewidth=lw, alpha=alpha, solid_capstyle="round", zorder=3)
                    if marker:
                        ys[cold] = y
                        ax.plot(xs, y, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
            for idx in (0, len(Ms) - 1):  # label the two ends: the larger value above, the smaller below
                a, b = ys[False][idx], ys[True][idx]
                if abs(math.log2(a / b)) < 0.15:
                    ax.annotate(f"{(a + b) / 2:.1f}x", (xs[idx], max(a, b)), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=8.5, color=INK2)
                else:
                    hi, lo = (a, b) if a > b else (b, a)
                    ax.annotate(f"{hi:.1f}x", (xs[idx], hi), xytext=(0, 9), textcoords="offset points", ha="center",
                                fontsize=8.5, color=INK2)
                    ax.annotate(f"{lo:.1f}x", (xs[idx], lo), xytext=(0, -15), textcoords="offset points", ha="center",
                                fontsize=8.5, color=INK2)
            ax.set_yscale("log", base=2)
            ax.set_yticks([1, 2, 4, 8, 16])
            ax.set_yticklabels(["1x", "2x", "4x", "8x", "16x"])
            ax.minorticks_off()
            ax.set_ylim(0.8, 20)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(m) for m in Ms])
            ax.set_xlim(-0.5, xs[-1] + 0.5)
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            ax.set_title(f"{mtitle}\n{stitle}" if ri == 0 else stitle, loc="left", fontsize=9.5)
            if ri == len(shapes) - 1:
                ax.set_xlabel("tokens per call M (1 = decode, 256 = prefill)")
            if ci == 0:
                ax.set_ylabel("speedup of INT8 over best FP32")
    handles = [Line2D([0], [0], color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, label="warm"),
               Line2D([0], [0], color=ORANGE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, label="cold"),
               Line2D([0], [0], color=INK2, linewidth=2, label="INT8 accurate recipe (per-token, asymmetric)"),
               Line2D([0], [0], color=INK2, linewidth=1.4, alpha=0.45, label="INT8 default recipe")]
    fig.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0.0, 0.945), borderaxespad=0, columnspacing=1.4)
    title_block(fig, "INT8 speedup against a fair FP32 baseline, with the accurate quantisation recipe",
                "FP32 variants run on interleaved pages. Each point is the best configuration of each side. Source: step 13.")
    fig.tight_layout(rect=(0, 0, 1, 0.84 if len(shapes) == 1 else 0.87))
    save(fig, "fig6_fair_comparison")


# ------------------------------------------------------------------------------------------ fig 7
E2E_DIR = "results/21_e2e_gpt2-turin"
E2E_LAYER_CSV = "results/20_layer_cycle-turin-c2/layer_cycle.csv"   # step 20 on the same node (D-72)


def fig7():
    """Amdahl's prediction against the measured whole-model speedup of INT8, GPT-2 small on turin (step 21)."""
    from e2e_table import isolated_speedups, load as load_e2e, predictions
    if not os.path.isdir(os.path.join(ROOT, E2E_DIR)):
        print(f"skip fig7: no {E2E_DIR}")
        return
    runs, _, configs, prompts = load_e2e(os.path.join(ROOT, E2E_DIR))
    first = runs["stock"][0]
    iso, _ = isolated_speedups(os.path.join(ROOT, E2E_LAYER_CSV), first["model"], max(int(P) for P in prompts),
                               first["threads"])
    rows = predictions(runs, configs, prompts, iso)
    order = [("decode", 32, "Decode, 32-token prompt"), ("decode", 256, "Decode, 256-token prompt"),
             ("prefill", 32, "Prompt of 32 tokens"), ("prefill", 256, "Prompt of 256 tokens")]
    panels = [("stock", "Against stock PyTorch"), ("fp32", "Against the native FP32 FFN")]
    kinds = {"in-model": (BLUE, "o", "predicted: FFN share and speedup measured in the model"),
             "isolated": (ORANGE, "D", "predicted: FFN-only speedup from step 20")}
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4), sharex=True, sharey=True)
    for ax, (base, title) in zip(axs, panels):
        ax.set_title(title, fontsize=9.5)
        ax.axvline(1.0, color=GRAY, linewidth=1.0, zorder=1)
        ax.grid(axis="x", zorder=0)
        for i, (phase, P, _) in enumerate(order):
            y = len(order) - 1 - i
            sel = [r for r in rows if r["baseline"] == base and r["phase"] == phase and r["P"] == P]
            measured = sel[0]["measured"]
            for k, r in enumerate(sorted(sel, key=lambda r: r["kind"] != "in-model")):
                color, marker, _ = kinds[r["kind"]]
                dy = -0.17 * (k - (len(sel) - 1) / 2)         # in-model above, isolated below the measured row
                ax.plot([r["predicted"], measured], [y + dy, y], color=GRID, linewidth=2, zorder=2,
                        solid_capstyle="round")
                ax.plot(r["predicted"], y + dy, marker, color=color, markersize=8 if marker == "o" else 7,
                        markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=4)
            ax.plot(measured, y, "o", color=INK, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=5)
            right = max([measured] + [r["predicted"] for r in sel])  # label clear of every marker in the row
            ax.annotate(f"{measured:.2f}x", (right, y), xytext=(9, 0), textcoords="offset points", va="center",
                        ha="left", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([lab for _, _, lab in reversed(order)])
        ax.set_xlim(0.95, 2.0)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("whole-model speedup of INT8 (baseline time / INT8 time), labelled with the measured value", fontsize=9,
                  color=INK2, y=0.03)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor=SURFACE, markersize=8,
                      label="measured")]
    handles += [Line2D([0], [0], marker=m, color="none", markerfacecolor=c, markeredgecolor=SURFACE,
                       markersize=8 if m == "o" else 7, label=lab) for c, m, lab in kinds.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.925), ncol=3, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.2)
    title_block(fig, "Amdahl's law against the measured speedup of the whole model",
                "GPT-2 small on turin, 16 threads. Prediction: 1 / ((1 - f) + f / s), with FFN share f and FFN speedup s.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.84))
    save(fig, "fig7_amdahl_e2e")


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    style()
    figs = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "fig7": fig7}
    want = sys.argv[1:] or list(figs)
    for k in want:
        if k not in figs:
            sys.exit(f"unknown figure {k}; choose from {', '.join(figs)}")
        figs[k]()


if __name__ == "__main__":
    main()
