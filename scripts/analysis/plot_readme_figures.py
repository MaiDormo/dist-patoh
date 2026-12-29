#!/usr/bin/env python3
"""Generate publication-grade README & BENCHMARKS figures for GLADIUS.

All 4x H200 NVL GPU measurements (quality, strong scaling, runtime, and
billion-pin bars) come from commit 562e4b4 (2026-12-28, eps=0.05). CPU rows
are from the archived 2026-12-12 suite (same node, seed 1, load excluded).
"""

import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_theme import (
    C_COARSEN, C_COMM, C_GLADIUS, C_INIT, C_INK, C_MTK_D, C_MTK_Q,
    C_MUTED, C_PANEL, C_REFINE, C_SPINE, C_SUBTEXT, C_ZOLTAN,
    add_footer, apply_theme, save_fig, style_axes,
)

apply_theme()


def plot_sota_quality():
    # Verified 5-seed SOTA data (np=4, eps=0.05, 4x H200 NVL, commit 562e4b4)
    # vs Zoltan PHG (np=4) & Mt-KaHyPar (8t CPU).
    graphs = [
        ("web-Google\n(k=2)",       [4856, 5416, 5088, 5305, 5237],     6431,   6547,   4884),
        ("web-Google\n(k=16, km1)", [22502, 22006, 22299, 22459, 22177], 34234, 23020, 21679),
        ("as-Skitter\n(k=2)",       [128620, 122960, 118313, 124223, 120718], 147037, 129886, 121123),
        ("delaunay_n23\n(k=2)",     [5529, 5706, 5556, 5493, 5564],     6113,   5617,   5532),
        ("nlpkkt120\n(k=2)",        [74866, 69668, 72130, 71640, 78399], 73939, 60566,  58560),
        ("soc-LiveJournal1\n(k=2)", [647365, 647694, 647058, 654273, 655310], 907248, 694900, 688002),
    ]

    labels = [g[0] for g in graphs] + ["Geomean\n(all 6)"]
    dp_ratios, dp_stds, mtk_d_ratios, mtk_q_ratios = [], [], [], []
    for _, vals, zol, mtk_d, mtk_q in graphs:
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        dp_ratios.append(mu / zol)
        dp_stds.append(sd / zol)
        mtk_d_ratios.append(mtk_d / zol)
        mtk_q_ratios.append(mtk_q / zol)

    gm = lambda arr: math.exp(sum(math.log(v) for v in arr) / len(arr))
    z_gm = gm(dp_ratios)
    d_gm = gm([float(np.mean(vals)) / mtk_d for _, vals, _, mtk_d, _ in graphs])
    dp_ratios.append(z_gm)
    dp_stds.append(0.0)
    mtk_d_ratios.append(gm(mtk_d_ratios))
    mtk_q_ratios.append(gm(mtk_q_ratios))

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(11.0, 4.55))
    b1 = ax.bar(
        x - w, dp_ratios, w, yerr=dp_stds, capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": C_INK},
        color=C_GLADIUS, edgecolor="white", linewidth=0.6,
        label="GLADIUS (4× H200, 5-seed mean ± std)", zorder=3,
    )
    b2 = ax.bar(
        x, mtk_d_ratios, w, color=C_MTK_D, alpha=0.90,
        edgecolor="white", linewidth=0.6,
        label="Mt-KaHyPar-D (8t CPU)", zorder=3,
    )
    ax.bar(
        x + w, mtk_q_ratios, w, color=C_MTK_Q, alpha=0.86,
        edgecolor="white", linewidth=0.6,
        label="Mt-KaHyPar-Q (8t CPU)", zorder=3,
    )

    ax.axhline(1.0, color=C_ZOLTAN, linestyle="--", linewidth=1.45, zorder=2,
               label="Zoltan PHG (np=4, baseline = 1.00×)")
    ax.axvline(len(labels) - 1.5, color="#94a3b8", linestyle=":", linewidth=1.2, zorder=2)
    ax.axvspan(len(labels) - 1.5, len(labels) - 0.35, color="#e2e8f0", alpha=0.45, zorder=1)

    for bar, val, sd in zip(b1, dp_ratios, dp_stds):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.015, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_GLADIUS)
    for bar, val, dp, sd in zip(b2, mtk_d_ratios, dp_ratios, dp_stds):
        y = val + 0.015
        if abs((dp + sd) - val) < 0.065:
            y = max(dp + sd, val) + 0.10
        if 0.94 <= y <= 1.03:
            y = 1.028
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.6, color="#0369a1",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#f5f7fa", edgecolor="none", alpha=0.88))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Cut / km1 Relative to Zoltan PHG (lower is better)")
    style_axes(ax, grid_axis="y")

    fig.suptitle(
        f"Cut Quality vs. SOTA Baselines  ({z_gm:.3f}× Zoltan · {d_gm:.3f}× MtK-Default Geomean)",
        fontsize=12.4, fontweight="bold", y=0.965,
    )
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=8.6,
               bbox_to_anchor=(0.5, 0.055), handletextpad=0.5, columnspacing=1.4)
    add_footer(
        fig,
        "4× H200 NVL (commit 562e4b4), np=4, ε = 0.05, adaptive V-cycles (cap 12).  "
        "GLADIUS wins 6/6 vs. Zoltan PHG and 5/6 vs. 8-thread Mt-KaHyPar Default (lower is better).",
        y=0.012,
    )
    fig.tight_layout(rect=[0, 0.105, 1, 0.925])
    save_fig(fig, "sota_quality")
    plt.close(fig)


def plot_scaling_4gpu():
    # np=1, 2, 4 (commit 562e4b4, 4x H200 NVL, seed=1, eps=0.05, --vcycles 2).
    # Tuple: label, np1 tot, np4 tot, np1 coa, np4 coa, np1 ref, np4 ref, hbm GB np1/2/4.
    graphs = [
        ("kmer_V2a\n(k=64, 117M)", 12561.4,  6597.9,  3852.9,  1138.7, 6819.7, 4303.0,  5.529,  3.143,  1.635),
        ("GAP-twitter\n(1.46B)",   51238.9, 21520.2, 37686.3, 12261.5, 9709.7, 7358.6, 39.399, 32.950, 20.851),
        ("sk-2005\n(1.94B)",       19142.6,  8853.6,  8312.7,  3550.4, 9198.3, 4403.1, 30.149, 16.176,  8.757),
        ("mycielskian20\n(2.71B)", 15134.5,  5464.1,  9075.1,  3091.5, 5634.0, 2077.4, 46.249, 23.545, 11.513),
    ]

    labels = [g[0] for g in graphs]
    sp_tot = [g[1] / g[2] for g in graphs]
    sp_coa = [g[3] / g[4] for g in graphs]
    sp_ref = [g[5] / g[6] for g in graphs]
    hbm_red = [g[7] / g[9] for g in graphs]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.8, 5.05), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    x = np.arange(len(labels))
    w = 0.26
    bt = ax1.bar(x - w, sp_tot, w, color=C_GLADIUS, edgecolor="white", linewidth=0.6,
                 label="End-to-End Total", zorder=3)
    bc = ax1.bar(x, sp_coa, w, color=C_COARSEN, alpha=0.92, edgecolor="white", linewidth=0.6,
                 label="Coarsening", zorder=3)
    br = ax1.bar(x + w, sp_ref, w, color=C_REFINE, alpha=0.92, edgecolor="white", linewidth=0.6,
                 label="Refinement", zorder=3)

    ax1.axhline(4.0, color=C_INK, linestyle="--", linewidth=1.2, alpha=0.75, zorder=2,
                label="Ideal linear (4.0×)")
    ax1.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=2)

    for bars, col in ((bt, C_GLADIUS), (bc, "#b45309"), (br, "#0f766e")):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    for b, sp in zip(bt, sp_tot):
        eff = 100.0 * sp / 4.0
        ax1.text(b.get_x() + b.get_width() / 2, sp * 0.50, f"E={eff:.0f}%",
                 ha="center", va="center", fontsize=6.9, color="white", fontweight="bold",
                 rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Speedup (np=1 → np=4)")
    ax1.set_ylim(0, 4.45)
    ax1.set_title("A.  Strong Scaling & Parallel Efficiency (1 → 4× H200)", loc="left", pad=8)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.95, columnspacing=0.9)
    style_axes(ax1, grid_axis="y")

    h1 = [g[7] for g in graphs]
    h2 = [g[8] for g in graphs]
    h4 = [g[9] for g in graphs]
    w2 = 0.25
    ax2.bar(x - w2, h1, w2, color=C_MUTED, edgecolor="white", linewidth=0.6, label="np=1", zorder=3)
    ax2.bar(x, h2, w2, color="#38bdf8", edgecolor="white", linewidth=0.6, label="np=2", zorder=3)
    ax2.bar(x + w2, h4, w2, color=C_GLADIUS, edgecolor="white", linewidth=0.6, label="np=4", zorder=3)

    ax2.axhline(64.0, color=C_COMM, linestyle="--", linewidth=1.15, alpha=0.82, zorder=2,
                label="A100 64 GB (Leonardo)")

    for i, (red, g1, g4) in enumerate(zip(hbm_red, h1, h4)):
        top = max(g1, g4)
        ax2.text(x[i], top + 1.6, f"{red:.2f}× less\n({g4:.1f} GB)",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_GLADIUS)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Peak Device HBM per GPU (GB)")
    ax2.set_ylim(0, 71)
    ax2.set_title("B.  Zero-[n] Per-GPU HBM Capacity Scaling", loc="left", pad=8)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.95, columnspacing=0.9)
    style_axes(ax2, grid_axis="y")

    fig.suptitle(
        "Single-Node Multi-GPU Strong Scaling & Memory Reduction (4× H200 NVL)",
        fontsize=12.4, fontweight="bold", y=0.968,
    )
    add_footer(
        fig,
        "Commit 562e4b4, controlled --vcycles 2, seed = 1, ε = 0.05.  "
        "E = S / 4 (end-to-end parallel efficiency).  "
        "com-Friendster (3.60B pins) OOMs on np=1 (>141 GB) and scales 1.49× total (1.96× coarsen) from np=2→4.",
        y=0.012,
    )
    fig.tight_layout(rect=[0, 0.048, 1, 0.935])
    save_fig(fig, "scaling_4gpu")
    plt.close(fig)


def plot_billion_pin_profile():
    # Adaptive loop, np=4, eps=0.05, commit 562e4b4 (Friendster is seed 42).
    items = [
        ("kmer_V2a (k=64)\n55.0M vtx · 117M pins",     2.775, 1.138, 11.750,  15.698,  1.64, "km1 = 654,532"),
        ("sk-2005 (k=2)\n50.6M vtx · 1.94B pins",     19.450, 0.436, 22.009,  42.901,  8.78, "cut = 21,471"),
        ("GAP-twitter (k=2)\n61.6M vtx · 1.46B pins", 34.142, 1.325, 27.678,  64.141, 20.85, "cut = 439,426"),
        ("com-Friendster (k=2)\n65.6M vtx · 3.60B pins", 53.834, 4.149, 42.106, 101.671, 36.63, "cut = 11.89M"),
    ]

    labels = [it[0] for it in items]
    c_s = np.array([it[1] for it in items])
    i_s = np.array([it[2] for it in items])
    r_s = np.array([it[3] for it in items])
    tot_s = np.array([it[4] for it in items])
    hbm = np.array([it[5] for it in items])
    notes = [it[6] for it in items]
    y = np.arange(len(items))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 4.45), gridspec_kw={"width_ratios": [1.42, 1.0]}
    )

    ax1.barh(y, c_s, height=0.52, color=C_COARSEN, alpha=0.92, edgecolor="white", linewidth=0.6,
             label="Coarsen", zorder=3)
    ax1.barh(y, i_s, left=c_s, height=0.52, color=C_INIT, alpha=0.92, edgecolor="white", linewidth=0.6,
             label="Coarsest Init", zorder=3)
    ax1.barh(y, r_s, left=c_s + i_s, height=0.52, color=C_REFINE, alpha=0.92, edgecolor="white", linewidth=0.6,
             label="Refine (Jet + Loc-FM)", zorder=3)

    bar_end = c_s + i_s + r_s
    for yi, be, t, note in zip(y, bar_end, tot_s, notes):
        ax1.text(be + 2.2, yi, f"{t:.1f} s  ({note})", va="center", ha="left",
                 fontsize=8.2, fontweight="bold", color=C_INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Partitioning Runtime on 4× H200 NVL (s, load excluded)")
    ax1.set_xlim(0, 142)
    ax1.set_title("A.  Billion-Pin & High-k Phase Breakdown (np=4)", loc="left", pad=8)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.95)
    style_axes(ax1, grid_axis="x")

    bars = ax2.barh(y, hbm, height=0.52, color=C_GLADIUS, alpha=0.92, edgecolor="white", linewidth=0.6,
                    zorder=3)
    ax2.axvline(64.0, color=C_COARSEN, linestyle="--", linewidth=1.25, zorder=2,
                label="A100 64 GB (Leonardo)")
    ax2.axvline(141.0, color=C_COMM, linestyle="--", linewidth=1.25, zorder=2,
                label="H200 141 GB")
    for b, m in zip(bars, hbm):
        pct_h = 100.0 * m / 141.0
        pct_a = 100.0 * m / 64.0
        ax2.text(m + 2.2, b.get_y() + b.get_height() / 2,
                 f"{m:.1f} GB  ({pct_h:.0f}% H200 · {pct_a:.0f}% A100)",
                 va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_GLADIUS,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#f5f7fa", edgecolor="none", alpha=0.92),
                 zorder=4)

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(items))
    ax2.invert_yaxis()
    ax2.set_xlabel("Peak Device HBM per GPU (GB)")
    ax2.set_xlim(0, 155)
    ax2.set_title("B.  Peak Per-GPU Memory Footprint (np=4)", loc="left", pad=8)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.95)
    style_axes(ax2, grid_axis="x")

    fig.suptitle(
        "Billion-Pin Hypergraph Runtime & Device Memory Footprint (4× H200 NVL, np=4)",
        fontsize=12.4, fontweight="bold", y=0.968,
    )
    add_footer(
        fig,
        "Commit 562e4b4, adaptive V-cycles (cap 12), ε = 0.05, seed 1 (com-Friendster seed 42).  "
        "All four graphs fit comfortably within both H200 (141 GB) and Leonardo A100 (64 GB) per-GPU memory.",
        y=0.012,
    )
    fig.tight_layout(rect=[0, 0.048, 1, 0.935])
    save_fig(fig, "billion_pin_profile")
    plt.close(fig)


def plot_cpu_runtime():
    # Archived 2026-12-12 32-core CPU runs vs commit 562e4b4 4x H200 NVL.
    rows = [
        ("web-Google",       "k = 2",  1.5676,   2.603,    1.580,   10.972),
        ("web-Google",       "k = 16", 2.5648,   4.539,    1.711,   20.005),
        ("as-Skitter",       "k = 2",  2.9726,   5.263,    5.473,   54.405),
        ("delaunay_n23",     "k = 2",  0.9374,   9.908,    4.027,    6.314),
        ("nlpkkt120",        "k = 2",  1.4052,   7.997,    3.816,   33.427),
        ("soc-LiveJournal1", "k = 2",  7.3423,  28.648,   38.237,   68.158),
        ("kmer_V2a",         "k = 64", 15.6975, 111.473,  31.405,   96.683),
        ("sk-2005",          "k = 2",  42.9007, "OOM",  7593.197, 3927.840),
        ("GAP-twitter",      "k = 2",  64.1407, "skipped", 2462.066, 2931.637),
    ]
    series = [
        ("GLADIUS (4× H200)",    2, C_GLADIUS, "o"),
        ("Zoltan (32r)",         3, C_ZOLTAN,  "^"),
        ("Mt-KaHyPar-D (32c)",   4, C_MTK_D,   "s"),
        ("Mt-KaHyPar-Q (32c)",   5, C_MTK_Q,   "D"),
    ]
    offsets = {2: 1.5, 3: 0.5, 4: -0.5, 5: -1.5}

    def fmt_t(s):
        if s >= 1000:
            return f"{s:,.0f} s"
        if s >= 10:
            return f"{s:.1f} s"
        return f"{s:.2f} s"

    def fmt_sp(r):
        if r >= 100:
            return f"{r:.0f}×"
        if r >= 10:
            return f"{r:.1f}×"
        return f"{r:.2f}×"

    fig, ax = plt.subplots(figsize=(11.8, 7.6))
    ax.set_xscale("log")
    y = np.arange(len(rows))[::-1] * 2.55
    pitch = 0.54

    for i, yi in enumerate(y):
        if i % 2 == 0:
            ax.axhspan(yi - 1.15, yi + 1.15, color="#e8edf5", alpha=0.65, zorder=0, linewidth=0)

    handles = []
    for name, idx, color, marker in series:
        xs, ys = [], []
        for i, row in enumerate(rows):
            gpu = row[2]
            v = row[idx]
            ypos = y[i] + offsets[idx] * pitch
            y_top = y[i] + offsets[2] * pitch
            y_bot = y[i] + offsets[5] * pitch
            if idx == 2:
                ax.plot([gpu, gpu], [y_bot, y_top], color="#94a3b8", lw=0.95, zorder=1)
                ax.text(gpu * 1.13, ypos, fmt_t(gpu), va="center", ha="left",
                        fontsize=7.6, fontweight="bold", color=C_GLADIUS, zorder=4)
            if isinstance(v, str):
                ax.text(0.86, ypos, v, va="center", ha="left", fontsize=7.6,
                        fontweight="bold", color=C_COMM,
                        bbox=dict(boxstyle="round,pad=0.18", facecolor="#fee2e2",
                                  edgecolor="#fca5a5", linewidth=0.7),
                        zorder=4)
                continue
            if idx != 2:
                ax.plot([gpu, v], [ypos, ypos], color="#cbd5e1", lw=1.05, zorder=1)
                ratio = v / gpu
                txt = f"{fmt_t(v)} ({fmt_sp(ratio)})"
                anchor = gpu if v < gpu else v
                ax.text(anchor * 1.14, ypos, txt, va="center", ha="left",
                        fontsize=7.3, color="#1e293b", zorder=4)
            xs.append(v)
            ys.append(ypos)
        h = ax.scatter(xs, ys, s=48 if idx == 2 else 42, color=color, marker=marker,
                       edgecolors="white", linewidths=0.7, zorder=3, label=name)
        handles.append(h)

    ax.set_xlim(0.62, 5.2e4)
    ax.set_ylim(y[-1] - 1.35, y[0] + 1.35)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{name}   {k}" for name, k, *_ in rows], fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Partition Time (s, log₁₀ scale, load excluded — lower is faster)")
    style_axes(ax, grid_axis="x")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", which="minor", length=0)

    fig.suptitle(
        "Partition Runtime: GLADIUS (4× H200 NVL) vs. 32-Core CPU Baselines",
        fontsize=12.4, fontweight="bold", y=0.968,
    )
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8.8, bbox_to_anchor=(0.5, 0.042), handletextpad=0.45, columnspacing=1.5)
    add_footer(
        fig,
        "Same node, commit 562e4b4 vs. 32-core CPU archive, seed 1, ε = 0.05, load excluded.  "
        "Speedup = CPU / GLADIUS (e.g., 91.6× = 91.6× faster).\n"
        "com-Friendster (3.60B pins, omitted from rows): GLADIUS 101.7 s (seed 42); Mt-KaHyPar segfaulted.",
        y=0.008,
    )
    fig.tight_layout(rect=[0, 0.085, 1, 0.935])
    save_fig(fig, "runtime_vs_cpu")
    plt.close(fig)


def plot_tradeoff_quadrant_svg_only():
    """Keep typst-doc/figures/speed_quality_quadrants.svg intact (referenced by main.typ)."""
    rows = [
        ("web-Google k=2",   1.5676,   4856, 2.60297,   6632,    1.5801,   5642,   10.9716,   5690),
        ("web-Google k=16",  2.5648,  22502,    None,   None,    1.7110,  23355,   20.0049,  20611),
        ("as-Skitter",       2.9726, 128620, 5.26292, 171001,    5.4729, 124407,   54.4050, 127059),
        ("delaunay_n23",     0.9374,   5529, 9.90839,   6856,    4.0267,   5462,    6.3144,   4904),
        ("nlpkkt120",        1.4052,  74866, 7.99653,  66269,    3.8164,  68306,   33.4270,  58560),
        ("soc-LiveJournal1", 7.3423, 647365,  28.648, 859435,   38.2367, 711221,   68.1576, 639582),
        ("kmer_V2a k=64",   15.6975, 654532,    None,   None,   31.4050, 636491,   96.6832, 616218),
        ("sk-2005",         42.9007,  21471,    None,   None, 7593.1969,  45245, 3927.8397,  27295),
        ("GAP-twitter",     64.1407, 439426,    None,   None, 2462.0661, 637726, 2931.6370, 660425),
    ]
    four = [
        ("GLADIUS", 1, 2, C_GLADIUS, "o"),
        ("Zoltan", 3, 4, C_ZOLTAN, "^"),
        ("Mt-KaHyPar-D", 5, 6, C_MTK_D, "s"),
        ("Mt-KaHyPar-Q", 7, 8, C_MTK_Q, "D"),
    ]
    three = [s for s in four if s[0] != "Zoltan"]
    gm = lambda vals: math.exp(sum(math.log(v) for v in vals) / len(vals))

    def rel_best(solvers):
        rt = {n: [] for n, *_ in solvers}
        rq = {n: [] for n, *_ in solvers}
        for r in rows:
            if any(r[it] is None or r[iq] is None for _, it, iq, *_ in solvers):
                continue
            bt = min(r[it] for _, it, iq, *_ in solvers)
            bq = min(r[iq] for _, it, iq, *_ in solvers)
            for n, it, iq, *_ in solvers:
                rt[n].append(r[it] / bt)
                rq[n].append(r[iq] / bq)
        return {n: (gm(rt[n]), gm(rq[n])) for n, *_ in solvers}

    nudge = {
        "A": {"GLADIUS": (8, -11), "Zoltan": (8, 7), "Mt-KaHyPar-D": (8, 6), "Mt-KaHyPar-Q": (8, -12)},
        "B": {"GLADIUS": (8, -11), "Mt-KaHyPar-D": (8, 7), "Mt-KaHyPar-Q": (-6, 11)},
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    for ax, solvers, title, key in (
        (axes[0], four, "A.  Five k = 2 graphs, Zoltan included", "A"),
        (axes[1], three, "B.  Nine graphs, GPU and Mt-KaHyPar", "B"),
    ):
        pts = rel_best(solvers)
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.8, max(6.0, max(p[0] for p in pts.values()) * 1.85))
        ax.set_ylim(0.985, max(p[1] for p in pts.values()) + 0.055)
        for name, _, _, color, marker in solvers:
            xv, yv = pts[name]
            ax.scatter([xv], [yv], s=64, color=color, marker=marker, zorder=3,
                       linewidths=0.6, edgecolors="white")
            dx, dy = nudge[key][name]
            ax.annotate(name, (xv, yv), textcoords="offset points", xytext=(dx, dy),
                        ha="left" if dx > 0 else "right", va="center", fontsize=8.5, color=color)
        ax.set_xlabel("Relative running time to best")
        ax.set_ylabel("Relative quality to best")
        ax.set_title(title, loc="left", fontsize=11)
        style_axes(ax, grid_axis="both")
    handles = [
        plt.Line2D([0], [0], marker=m, color="none", markerfacecolor=c,
                   markeredgecolor="white", markersize=8, label=n)
        for n, _, _, c, m in four
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Speed and cut quality, relative to the best solver on each graph",
                 fontsize=12.4, fontweight="bold", y=1.02)
    add_footer(
        fig,
        "Lower left is best.  Geometric mean of seed-1 runs, load excluded, ε = 0.05.  k > 2 uses km1.",
        y=-0.06,
    )
    fig.tight_layout()
    save_fig(fig, "speed_quality_quadrants", save_png=False, save_svg=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_sota_quality()
    plot_scaling_4gpu()
    plot_billion_pin_profile()
    plot_cpu_runtime()
    plot_tradeoff_quadrant_svg_only()
