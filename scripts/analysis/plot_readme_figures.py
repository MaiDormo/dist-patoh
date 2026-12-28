#!/usr/bin/env python3
"""Generate the README figures.

All GPU measurements (quality, strong scaling, runtime, speed/quality, and
billion-pin bars) were remeasured on 2026-12-28 (commit 5ca1619, 4x H200 NVL,
eps=0.05). Quality, runtime, speed/quality, and billion-pin bars use the
adaptive V-cycle loop (balanced gain under 1% stops the loop; hard cap 12,
np=4); strong scaling uses controlled two-cycle runs (--vcycles 2, np=1..4)
on four large real graphs. CPU rows are the 2026-12-12 archive and are not rerun.
"""

import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "figures")
SVG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "typst-doc", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(fig, stem, **kwargs):
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(png_path, dpi=220, **kwargs)
    print("Wrote", png_path)
    if os.path.isdir(SVG_DIR):
        svg_path = os.path.join(SVG_DIR, f"{stem}.svg")
        fig.savefig(svg_path, **kwargs)
        print("Wrote", svg_path)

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
    # Verified 5-seed SOTA data (np=4, eps=0.05, 4x H200 NVL, 2026-12-28, commit 5ca1619) vs Zoltan PHG (np=4) & Mt-KaHyPar (8t)
    graphs = [
        ("web-Google\n(k=2)", [5479, 5084, 5325, 5196, 5441], 6431, 6547, 4884),
        ("web-Google\n(k=16, km1)", [22452, 22336, 22468, 22283, 22080], 34234, 23020, 21679),
        ("as-Skitter\n(k=2)", [134353, 133249, 128512, 122939, 133078], 147037, 129886, 121123),
        ("delaunay_n23\n(k=2)", [5456, 5434, 5578, 5692, 5450], 6113, 5617, 5532),
        ("nlpkkt120\n(k=2)", [72479, 73821, 73562, 73673, 76683], 73939, 60566, 58560),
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

    gm = lambda arr: math.exp(sum(math.log(x) for x in arr) / len(arr))
    z_gm = gm(dp_ratios)
    d_gm = gm([float(np.mean(vals)) / mtk_d for _, vals, _, mtk_d, _ in graphs])
    dp_ratios.append(z_gm)
    dp_stds.append(0.0)
    mtk_d_ratios.append(gm(mtk_d_ratios))
    mtk_q_ratios.append(gm(mtk_q_ratios))

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    b1 = ax.bar(x - w, dp_ratios, w, yerr=dp_stds, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#0f172a"},
                color=C_NAVY, label="GLADIUS GPU (np=4, 5-seed mean ± std)", zorder=3)
    b2 = ax.bar(x, mtk_d_ratios, w, color=C_TEAL, alpha=0.88, label="Mt-KaHyPar Default (8t CPU)", zorder=3)
    b3 = ax.bar(x + w, mtk_q_ratios, w, color=C_LIGHT, alpha=0.88, label="Mt-KaHyPar Quality (8t CPU)", zorder=3)

    ax.axhline(1.0, color=C_ROSE, linestyle="--", linewidth=1.2, zorder=2, label="Zoltan PHG (np=4, baseline = 1.00×)")
    ax.axvline(len(labels) - 1.5, color="#cbd5e1", linestyle=":", linewidth=1.2, zorder=2)

    for bar, val, sd in zip(b1, dp_ratios, dp_stds):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.012, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_NAVY)
    for bar, val, dp, sd in zip(b2, mtk_d_ratios, dp_ratios, dp_stds):
        y = val + 0.012
        # The two means sit on top of each other on as-Skitter and delaunay.
        if abs((dp + sd) - val) < 0.06:
            y = max(dp + sd, val) + 0.12
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.5, color="#0f766e")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Cut / km1 Relative to Zoltan PHG (lower is better)")
    ax.set_ylim(0, 1.45)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "Cut Quality vs. SOTA Baselines "
        f"(ε = 0.05; 5-Seed Mean Geomean = {z_gm:.3f}× Zoltan, {d_gm:.3f}× MtK-Default)"
    )
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "sota_quality")
    plt.close(fig)


def plot_scaling_4gpu():
    # np=1, 2, 4 on 2026-12-28 (commit 5ca1619, 4x H200 NVL, seed=1, eps=0.05, vcycles=2)
    # on four large real graphs (com-Friendster 3.60B OOMs at np=1 and scales 1.44x total / 1.92x coarsen from np=2->4).
    # Tuple: label, np1 total, np4 total, np1 coarsen, np4 coarsen, np1 refine, np4 refine,
    # peak HBM GB (MiB/1024) at np=1, 2, 4.
    graphs = [
        ("kmer_V2a\n(k=64, 117M)", 12253.3, 7029.8, 3395.1, 1145.1, 6921.4, 3778.0, 6.867, 3.852, 2.022),
        ("GAP-twitter\n(1.46B)", 52510.4, 21325.0, 38551.3, 11971.0, 8241.6, 5887.5, 61.272, 57.578, 34.729),
        ("sk-2005\n(1.94B)", 19234.8, 8611.0, 8472.5, 3686.5, 8604.5, 3618.7, 40.551, 22.131, 12.266),
        ("mycielskian20\n(2.71B)", 14724.1, 5451.8, 8664.8, 2983.2, 4613.8, 1651.1, 67.075, 33.919, 16.487),
    ]

    labels = [g[0] for g in graphs]
    sp_tot = [g[1] / g[2] for g in graphs]
    sp_coa = [g[3] / g[4] for g in graphs]
    sp_ref = [g[5] / g[6] for g in graphs]
    hbm_red = [g[7] / g[9] for g in graphs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.65), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Left: 1 -> 4 GPU phase speedup
    x = np.arange(len(labels))
    w = 0.26
    bt = ax1.bar(x - w, sp_tot, w, color=C_NAVY, label="End-to-End Total", zorder=3)
    bc = ax1.bar(x, sp_coa, w, color=C_AMBER, alpha=0.9, label="Coarsening", zorder=3)
    br = ax1.bar(x + w, sp_ref, w, color=C_TEAL, alpha=0.9, label="Refinement", zorder=3)

    ax1.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=1.0, zorder=2)
    for bars, col in ((bt, C_NAVY), (bc, "#b45309"), (br, "#0f766e")):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{h:.2f}×",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Speedup (np=1 → np=4)")
    ax1.set_ylim(0, 3.85)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Strong Scaling by Phase on Large Real Graphs (1 → 4× H200)")
    ax1.legend(loc="upper right", ncol=3, fontsize=7.9, columnspacing=0.9, handletextpad=0.4)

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
        ax2.text(x2[i], top + 2.0, f"{red:.2f}× less\n({g4:.1f} GB)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Peak Device HBM per GPU (GB)")
    ax2.set_ylim(0, 84)
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Zero-[n] Per-GPU HBM Capacity Scaling")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.text(
        0.5, 0.008,
        "Controlled --vcycles 2, seed=1, ε=0.05.  com-Friendster (3.60B pins) OOMs on np=1 (>141 GB H200) and scales 1.44× total (1.92× coarsen) from np=2→4.",
        ha="center", fontsize=8.0, color="#64748b",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_fig(fig, "scaling_4gpu")
    plt.close(fig)


def plot_billion_pin_profile():
    # Adaptive loop, np=4, eps=0.05, 2026-12-28 (commit 5ca1619). Friendster is seed 42.
    # Phases and peak HBM come from that run's GPU_BENCH line. HBM is MiB/1024.
    items = [
        ("kmer_V2a (k=64)\n55.0M vtx · 117M pins", 2.828, 2.034, 11.002, 16.080, 2.02, "km1 = 654,189"),
        ("sk-2005 (k=2)\n50.6M vtx · 1.94B pins", 18.478, 0.389, 16.508, 38.268, 12.33, "cut = 23,122"),
        ("GAP-twitter (k=2)\n61.6M vtx · 1.46B pins", 30.299, 1.468, 22.566, 59.076, 34.73, "cut = 439,426"),
        ("com-Friendster (k=2)\n65.6M vtx · 3.60B pins", 53.018, 4.151, 37.017, 100.277, 60.68, "cut = 11,892,417"),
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
    ax1.set_xlim(0, 210)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Billion-Pin & High-k Phase Breakdown (np=4)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.50, 0.86), fontsize=8.2, framealpha=0.95)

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
    save_fig(fig, "billion_pin_profile")
    plt.close(fig)


def plot_cpu_runtime():
    # Copied from docs/data/cpu32_vs_gpu_2026-12-12.csv. Do not rerun the
    # CPU rows to refresh this figure. A string is a missing-run label, not a time.
    # sk-2005 Zoltan was OOM-killed. Quality finished at cut 27295 in 3928 s.
    rows = [
        ("web-Google", "k = 2", 2.0327, 2.603, 1.580, 10.972),
        ("web-Google", "k = 16", 2.8272, 4.539, 1.711, 20.005),
        ("as-Skitter", "k = 2", 1.8235, 5.263, 5.473, 54.405),
        ("delaunay_n23", "k = 2", 0.7192, 9.908, 4.027, 6.314),
        ("nlpkkt120", "k = 2", 1.5612, 7.997, 3.816, 33.427),
        ("soc-LiveJournal1", "k = 2", 7.5087, 28.648, 38.237, 68.158),
        ("kmer_V2a", "k = 64", 16.0797, 111.473, 31.405, 96.683),
        ("sk-2005", "k = 2", 38.2676, "OOM", 7593.197, 3927.840),
        ("GAP-twitter", "k = 2", 59.0763, "skipped", 2462.066, 2931.637),
    ]
    # Top-to-bottom within a group matches this legend order.
    series = [
        ("GLADIUS, 4× H200", 2, C_NAVY),
        ("Zoltan, 32 ranks", 3, C_ROSE),
        ("Mt-KaHyPar Default, 32 threads", 4, C_TEAL),
        ("Mt-KaHyPar Quality, 32 threads", 5, C_SLATE),
    ]
    offsets = {2: 1.5, 3: 0.5, 4: -0.5, 5: -1.5}

    def time_label(seconds):
        if seconds >= 1000:
            return f"{seconds:,.0f} s"
        if seconds >= 10:
            return f"{seconds:.1f} s"
        return f"{seconds:.2f} s"

    def speedup_label(ratio):
        if ratio >= 100:
            return f"{ratio:.0f}×"
        if ratio >= 10:
            return f"{ratio:.1f}×"
        return f"{ratio:.2f}×"

    fig, ax = plt.subplots(figsize=(12.4, 11.2))
    ax.set_xscale("log")
    y = np.arange(len(rows))[::-1] * 2.8
    pitch = 0.62
    for i, yi in enumerate(y):
        if i % 2 == 0:
            ax.axhspan(yi - 1.28, yi + 1.28, color="#f1f5f9", zorder=0, linewidth=0)
    handles = []
    for name, idx, color in series:
        ys, xs = [], []
        for i, row in enumerate(rows):
            gpu = row[2]
            v = row[idx]
            ypos = y[i] + offsets[idx] * pitch
            y_top = y[i] + offsets[2] * pitch
            y_bot = y[i] + offsets[5] * pitch
            if idx == 2:
                ax.plot([gpu, gpu], [y_bot, y_top], color="#cbd5e1", lw=0.8, zorder=1)
                ax.text(gpu * 1.12, ypos, time_label(gpu), va="center", ha="left",
                        fontsize=7.5, color="#0f172a", zorder=4)
            if isinstance(v, str):
                ax.text(0.95, ypos, v, va="center", ha="left", fontsize=8,
                        color=color, fontstyle="italic", zorder=4)
                continue
            if isinstance(v, tuple) and v[0] == "cap":
                ax.plot([gpu, v[1]], [ypos, ypos], color="#cbd5e1", lw=0.8,
                        ls=(0, (2, 2)), zorder=1)
                ax.scatter([v[1]], [ypos], s=46, facecolors="none", edgecolors=color,
                           linewidths=1.3, zorder=4)
                ax.text(v[1] * 1.06, ypos, f"cap {v[1]:,.0f} s", va="center", ha="left",
                        fontsize=8, color=color, fontstyle="italic", zorder=4)
                continue
            if idx != 2:
                ax.plot([gpu, v], [ypos, ypos], color="#cbd5e1", lw=0.9, zorder=1)
                ratio = v / gpu
                text = f"{time_label(v)}  ({speedup_label(ratio)})"
                # A faster CPU dot sits left of GLADIUS. Keep its label on the
                # right of the reference tick so it does not run into the row name.
                anchor = gpu if v < gpu else v
                ax.text(anchor * 1.14, ypos, text, va="center", ha="left",
                        fontsize=7.5, color="#0f172a", zorder=4)
            ys.append(ypos)
            xs.append(v)
        if xs:
            handle = ax.scatter(xs, ys, s=42, color=color, zorder=3, linewidths=0)
            handles.append(handle)

    ax.set_xlim(0.55, 7.0e4)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{name}    {k}" for name, k, *_ in rows], fontsize=9.5)
    ax.set_xlabel("Partition time (s), load excluded")
    ax.grid(axis="x", which="major", zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    fig.suptitle("Partition time, with the GLADIUS speedup on each CPU run",
                 x=0.20, ha="left", y=0.965, fontsize=12, fontweight="bold")
    fig.legend(handles, [name for name, _, _ in series],
               loc="lower left", bbox_to_anchor=(0.20, 0.885),
               ncol=4, fontsize=8.0, frameon=False, borderaxespad=0,
               columnspacing=1.0, handletextpad=0.4)
    fig.text(0.20, 0.015,
             "Same node, seed 1, ε = 0.05.  "
             "8.1× means GLADIUS is that many times faster than that run.",
             fontsize=8, color="#64748b")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.84, bottom=0.10)
    save_fig(fig, "runtime_vs_cpu")
    plt.close(fig)


def _geomean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _relative_to_best(rows, solvers):
    """Geometric mean of per-graph ratios to the best time and best cut on that graph."""
    rel_t = {name: [] for name, *_ in solvers}
    rel_q = {name: [] for name, *_ in solvers}
    used = 0
    for row in rows:
        present = []
        for name, it, iq, _color, _marker in solvers:
            if row[it] is None or row[iq] is None:
                present = []
                break
            present.append((name, row[it], row[iq]))
        if not present:
            continue
        best_t = min(t for _, t, _ in present)
        best_q = min(q for _, _, q in present)
        for name, t, q in present:
            rel_t[name].append(t / best_t)
            rel_q[name].append(q / best_q)
        used += 1
    return {name: (_geomean(rel_t[name]), _geomean(rel_q[name])) for name, *_ in solvers}, used


def plot_tradeoff_quadrant():
    # Finished rows from docs/data/cpu32_vs_gpu_2026-12-12.csv.
    # (name, gpu_t, gpu_q, z_t, z_q, d_t, d_q, q_t, q_q)
    # k>2 quality is km1. Zoltan does not report km1.
    rows = [
        ("web-Google k=2", 2.0327, 5479, 2.60297, 6632, 1.5801, 5642, 10.9716, 5690),
        ("web-Google k=16", 2.8272, 22452, None, None, 1.7110, 23355, 20.0049, 20611),
        ("as-Skitter", 1.8235, 134353, 5.26292, 171001, 5.4729, 124407, 54.4050, 127059),
        ("delaunay_n23", 0.7192, 5456, 9.90839, 6856, 4.0267, 5462, 6.3144, 4904),
        ("nlpkkt120", 1.5612, 72479, 7.99653, 66269, 3.8164, 68306, 33.4270, 58560),
        ("soc-LiveJournal1", 7.5087, 647365, 28.648, 859435, 38.2367, 711221, 68.1576, 639582),
        ("kmer_V2a k=64", 16.0797, 654189, None, None, 31.4050, 636491, 96.6832, 616218),
        ("sk-2005", 38.2676, 23122, None, None, 7593.1969, 45245, 3927.8397, 27295),
        ("GAP-twitter", 59.0763, 439426, None, None, 2462.0661, 637726, 2931.637, 660425),
    ]
    four = [
        ("GLADIUS", 1, 2, C_NAVY, "o"),
        ("Zoltan", 3, 4, "#15803d", "o"),
        ("Mt-KaHyPar-D", 5, 6, "#0284c7", "s"),
        ("Mt-KaHyPar-Q", 7, 8, "#7c3aed", "D"),
    ]
    three = [s for s in four if s[0] != "Zoltan"]
    nudge = {
        "A": {
            "GLADIUS": (8, -11),
            "Zoltan": (8, 7),
            "Mt-KaHyPar-D": (8, 6),
            "Mt-KaHyPar-Q": (8, -12),
        },
        "B": {
            "GLADIUS": (8, -11),
            "Mt-KaHyPar-D": (8, 7),
            # Quality sits on the bottom edge once sk-2005 is included.
            "Mt-KaHyPar-Q": (-6, 11),
        },
    }

    def draw(ax, solvers, title, key):
        points, n = _relative_to_best(rows, solvers)
        print(key, "n=", n)
        for name, (x, yv) in points.items():
            print(f"  {name:16s}  time {x:.3f}  quality {yv:.3f}")
        ax.set_xscale("log", base=2)
        xmax = max(pt[0] for pt in points.values())
        ymax = max(pt[1] for pt in points.values())
        ax.set_xlim(0.8, max(6.0, xmax * 1.85))
        ax.set_ylim(0.985, ymax + 0.055)
        for name, _, _, color, marker in solvers:
            x, yv = points[name]
            ax.scatter([x], [yv], s=64, color=color, marker=marker, zorder=3,
                       linewidths=0.6, edgecolors="white")
            dx, dy = nudge[key][name]
            ax.annotate(name, (x, yv), textcoords="offset points", xytext=(dx, dy),
                        ha="left" if dx > 0 else "right", va="center",
                        fontsize=8.5, color=color, zorder=4)
        ax.set_xlabel("Relative running time to best")
        ax.set_ylabel("Relative quality to best")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(which="major", zorder=0)
        ax.tick_params(which="minor", length=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.2))
    draw(axes[0], four, "A.  Five k = 2 graphs, Zoltan included", "A")
    draw(axes[1], three, "B.  Nine graphs, GPU and Mt-KaHyPar", "B")
    handles = [
        plt.Line2D([0], [0], marker=marker, color="none", markerfacecolor=color,
                   markeredgecolor="white", markersize=8, label=name)
        for name, _, _, color, marker in four
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.04), handletextpad=0.35, columnspacing=1.5)
    fig.suptitle("Speed and cut quality, relative to the best solver on each graph",
                 fontsize=12.5, fontweight="bold", y=1.04)
    fig.text(0.5, -0.12,
             "Lower left is best.  Geometric mean of seed-1 runs, load excluded, ε = 0.05.  "
             "k > 2 uses km1.  Panel A excludes sk-2005 and GAP-twitter because Zoltan did not finish.",
             ha="center", fontsize=8, color="#64748b")
    fig.tight_layout()
    save_fig(fig, "speed_quality_quadrants", bbox_inches="tight")
    plt.close(fig)



if __name__ == "__main__":
    plot_sota_quality()
    plot_scaling_4gpu()
    plot_billion_pin_profile()
    plot_cpu_runtime()
    plot_tradeoff_quadrant()
