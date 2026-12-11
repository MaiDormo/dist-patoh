#!/usr/bin/env python3
"""Generate the README figures.

Quality, scaling, and the kmer / sk-2005 / Friendster bars are main @ 5b59098.
The GAP-twitter bar is optimization-and-improvements @ 0dccfbc (same cut).
"""

import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#e2e8f0",
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

C_NAVY = "#1d4ed8"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_SLATE = "#64748b"
C_ROSE = "#be123c"
C_LIGHT = "#94a3b8"


def plot_sota_quality():
    # Verified 5-seed SOTA data (np=4, eps=0.05, 4x H200 NVL) vs Zoltan PHG (np=4) & Mt-KaHyPar (8t)
    graphs = [
        ("web-Google\n(k=2)", [5703, 5636, 5702, 5462, 4812], 6431, 6547, 4884),
        ("web-Google\n(k=16, km1)", [23190, 23375, 24035, 23725, 23260], 34234, 23020, 21679),
        ("as-Skitter\n(k=2)", [133381, 133403, 130043, 125089, 129985], 147037, 129886, 121123),
        ("delaunay_n23\n(k=2)", [5699, 5621, 5664, 5538, 5973], 6113, 5617, 5532),
        ("nlpkkt120\n(k=2)", [75585, 74677, 76705, 75807, 73175], 73939, 60566, 58560),
        ("soc-LiveJournal1\n(k=2)", [683558, 703923, 710109, 722373, 685929], 907248, 694900, 688002),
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

    gm = lambda arr: math.exp(sum(math.log(x) for x in arr) / len(arr))
    dp_ratios.append(gm(dp_ratios))
    dp_stds.append(0.0)
    mtk_d_ratios.append(gm(mtk_d_ratios))
    mtk_q_ratios.append(gm(mtk_q_ratios))

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    b1 = ax.bar(x - w, dp_ratios, w, yerr=dp_stds, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#0f172a"},
                color=C_NAVY, label="dist-patoh GPU (np=4, 5-seed mean ± std)", zorder=3)
    b2 = ax.bar(x, mtk_d_ratios, w, color=C_TEAL, alpha=0.88, label="Mt-KaHyPar Default (8t CPU)", zorder=3)
    b3 = ax.bar(x + w, mtk_q_ratios, w, color=C_LIGHT, alpha=0.88, label="Mt-KaHyPar Quality (8t CPU)", zorder=3)

    ax.axhline(1.0, color=C_ROSE, linestyle="--", linewidth=1.2, zorder=2, label="Zoltan PHG (np=4, baseline = 1.00×)")
    ax.axvline(len(labels) - 1.5, color="#cbd5e1", linestyle=":", linewidth=1.2, zorder=2)

    for bar, val, sd in zip(b1, dp_ratios, dp_stds):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.018, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_NAVY)
    for bar, val in zip(b2, mtk_d_ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.5, color="#0f766e")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Cut / km1 Relative to Zoltan PHG (lower is better)")
    ax.set_ylim(0, 1.30)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Cut Quality vs. SOTA Baselines (ε = 0.05; 5-Seed Mean Geomean = 0.851× Zoltan, 1.014× MtK-Default)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.95)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "sota_quality.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


def plot_scaling_4gpu():
    # Controlled np=1, 2, 4 scaling on main @ 5b59098 (4x H200 NVL, seed=1, eps=0.05)
    graphs = [
        ("delaunay_n23\n(50M)", 1686.8, 1127.4, 905.0, 549.7, 715.3, 518.3, 2.504, 1.478, 0.733),
        ("LiveJournal1\n(68M)", 10563.3, 5610.4, 4556.5, 2503.4, 5127.7, 2747.3, 5.314, 3.313, 2.266),
        ("nlpkkt120\n(97M)", 3461.4, 1757.8, 1476.8, 637.5, 1863.9, 999.2, 2.898, 1.792, 0.893),
        ("rmat23\n(627M)", 57433.2, 29012.2, 33383.6, 16729.5, 18429.7, 8992.2, 37.104, 23.887, 13.897),
        ("sk-2005\n(1.94B)", 70394.4, 34219.1, 42008.0, 22997.9, 23042.0, 6914.9, 45.627, 22.063, 12.771),
    ]

    labels = [g[0] for g in graphs]
    sp_tot = [g[1] / g[2] for g in graphs]
    sp_coa = [g[3] / g[4] for g in graphs]
    sp_ref = [g[5] / g[6] for g in graphs]
    hbm_red = [g[7] / g[9] for g in graphs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: 1 -> 4 GPU phase speedup
    x = np.arange(len(labels))
    w = 0.27
    bt = ax1.bar(x - w, sp_tot, w, color=C_NAVY, label="End-to-End Total", zorder=3)
    bc = ax1.bar(x, sp_coa, w, color=C_AMBER, alpha=0.9, label="Coarsening", zorder=3)
    br = ax1.bar(x + w, sp_ref, w, color=C_TEAL, alpha=0.9, label="Refinement", zorder=3)

    ax1.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=1.0, zorder=2)
    for bars, col in ((bt, C_NAVY), (bc, "#b45309"), (br, "#0f766e")):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Speedup (np=1 → np=4)")
    ax1.set_ylim(0, 3.85)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Strong Scaling by Phase (1 → 4× H200 NVL)")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right: Per-GPU Peak HBM scaling (np=1, 2, 4) for large graphs + reduction ratios
    x2 = np.arange(len(labels))
    w2 = 0.25
    h1 = [g[7] for g in graphs]
    h2 = [g[8] for g in graphs]
    h4 = [g[9] for g in graphs]

    ax2.bar(x2 - w2, h1, w2, color="#94a3b8", label="np=1", zorder=3)
    ax2.bar(x2, h2, w2, color="#38bdf8", label="np=2", zorder=3)
    b4 = ax2.bar(x2 + w2, h4, w2, color=C_NAVY, label="np=4", zorder=3)

    for i, (b, red, g1, g4) in enumerate(zip(b4, hbm_red, h1, h4)):
        top = max(g1, g4)
        ax2.text(x2[i], top + 1.5, f"{red:.2f}× less\n({g4:.1f} GB)",
                 ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Peak Device HBM per GPU (GB)")
    ax2.set_ylim(0, 56)
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Zero-[n] Per-GPU HBM Capacity Scaling")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "scaling_4gpu.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


def plot_billion_pin_profile():
    # Flagship billion-pin & high-k runs on 4x H200 NVL (np=4, eps=0.05, vcycles=2)
    items = [
        ("kmer_V2a (k=64)\n55.0M vtx · 117M pins", 2.03, 4.25, 6.21, 12.52, 2.57, "km1 = 740,656"),
        ("sk-2005 (k=2)\n50.6M vtx · 1.94B pins", 23.00, 1.59, 6.91, 34.22, 12.77, "cut = 34,071"),
        # 0dccfbc, seed 1, vcycles=2. Cut and peak HBM match 5b59098.
        # Phases: coarsen 36.61 s, init 6.38 s, refine 14.29 s, total 60.39 s.
        ("GAP-twitter (k=2)\n61.6M vtx · 1.46B pins", 36.61, 6.38, 14.29, 60.39, 42.72, "cut = 1,902,786"),
        ("com-Friendster (k=2)\n65.6M vtx · 3.60B pins", 114.35, 16.43, 30.58, 161.86, 59.04, "cut = 12,457,106"),
    ]

    labels = [it[0] for it in items]
    c_s = np.array([it[1] for it in items])
    i_s = np.array([it[2] for it in items])
    r_s = np.array([it[3] for it in items])
    tot_s = np.array([it[4] for it in items])
    hbm = np.array([it[5] for it in items])
    notes = [it[6] for it in items]
    y = np.arange(len(items))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 3.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ax1.barh(y, c_s, height=0.52, color=C_AMBER, alpha=0.92, label="Coarsen", zorder=3)
    ax1.barh(y, i_s, left=c_s, height=0.52, color=C_SLATE, alpha=0.92, label="Coarsest Init", zorder=3)
    ax1.barh(y, r_s, left=c_s + i_s, height=0.52, color=C_TEAL, alpha=0.92, label="Refine (Jet + Loc-FM)", zorder=3)

    bar_end = c_s + i_s + r_s
    for yi, be, t, note in zip(y, bar_end, tot_s, notes):
        ax1.text(be + 3.0, yi, f"{t:.1f} s  ({note})", va="center", ha="left", fontsize=8.3, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Partitioning Runtime on 4× H200 NVL (seconds, excl. I/O)")
    ax1.set_xlim(0, 268)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Billion-Pin & High-k Phase Breakdown (np=4)")
    ax1.legend(loc="upper right", fontsize=8.4)

    bars = ax2.barh(y, hbm, height=0.52, color=C_NAVY, alpha=0.92, zorder=3)
    ax2.axvline(141.0, color=C_ROSE, linestyle="--", linewidth=1.2, zorder=2, label="H200 HBM limit (141 GB)")
    for b, m in zip(bars, hbm):
        pct = 100.0 * m / 141.0
        ax2.text(m + 2.0, b.get_y() + b.get_height() / 2, f"{m:.1f} GB ({pct:.0f}%)",
                 va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_NAVY)

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(items))
    ax2.invert_yaxis()
    ax2.set_xlabel("Peak Device HBM per GPU (GB)")
    ax2.set_xlim(0, 158)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Peak Per-GPU Memory Footprint (np=4)")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "billion_pin_profile.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    plot_sota_quality()
    plot_scaling_4gpu()
    plot_billion_pin_profile()
