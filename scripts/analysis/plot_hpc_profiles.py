#!/usr/bin/env python3
"""Generate Dolan-More performance profiles, throughput, and NCU kernel DRAM% figures.

All data come verbatim from:
- docs/data/cpu32_vs_gpu_2026-12-12.csv & commit 562e4b4 (same rows as plot_pareto_frontier.py)
- docs/data/readme_refresh_2026-12-28.txt (np=1,2,4 --vcycles 2 pins & ms_total)
- notes/opt_log_2026-12-27.md (H200 sm_90 NCU DRAM% & occupancy measurements)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_theme import (
    C_COARSEN, C_COMM, C_GLADIUS, C_INK, C_MTK_D, C_MTK_Q,
    C_MUTED, C_REFINE, C_SPINE, C_ZOLTAN,
    add_footer, apply_theme, save_fig, style_axes,
)

apply_theme()

# (name, gpu_t, gpu_q, z_t, z_q, d_t, d_q, q_t, q_q)
ROWS = [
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

SOLVERS = [
    ("GLADIUS (4× H200)",  1, 2, C_GLADIUS, "-",  2.4),
    ("Zoltan (32r)",       3, 4, C_ZOLTAN,  "--", 1.9),
    ("Mt-KaHyPar-D (32c)", 5, 6, C_MTK_D,   "-",  2.0),
    ("Mt-KaHyPar-Q (32c)", 7, 8, C_MTK_Q,   "-.", 2.0),
]


def dolan_more_curve(ratios, tau_max, n_total):
    """Return step-function (xs, ys) for P(ratio <= tau) with failed/missing runs as inf."""
    finite = sorted(r for r in ratios if r is not None)
    xs = [1.0]
    ys = [0.0]
    for r in finite:
        if r > tau_max:
            break
        xs.append(r)
        ys.append(ys[-1])
        xs.append(r)
        ys.append(ys[-1] + 100.0 / n_total)
    xs.append(tau_max)
    ys.append(ys[-1])
    return np.array(xs), np.array(ys)


def plot_performance_profiles():
    n = len(ROWS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.05))

    # Panel A: Runtime Dolan-More (tau in [1, 128], log2)
    tau_t_max = 128.0
    ax1.set_xscale("log", base=2)
    for name, it, _iq, color, ls, lw in SOLVERS:
        ratios = []
        for row in ROWS:
            best = min(row[s[1]] for s in SOLVERS if row[s[1]] is not None)
            ratios.append(None if row[it] is None else row[it] / best)
        xs, ys = dolan_more_curve(ratios, tau_t_max, n)
        best_pct = 100.0 * sum(1 for r in ratios if r is not None and r <= 1.0001) / n
        ax1.plot(xs, ys, color=color, linestyle=ls, linewidth=lw,
                 label=f"{name}  (best on {best_pct:.0f}%)", zorder=4 if "GLADIUS" in name else 3)

    ax1.set_xlim(1.0, tau_t_max)
    ax1.set_ylim(-2, 106)
    ax1.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax1.set_xticklabels(["1×", "2×", "4×", "8×", "16×", "32×", "64×", "128×"])
    ax1.set_xlabel("Runtime Ratio τ to Fastest Solver (log₂ scale)")
    ax1.set_ylabel("Graphs Solved Within τ × Best (%)")
    ax1.set_title("A.  Runtime Performance Profile (All 9 Graphs)", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.95)
    style_axes(ax1, grid_axis="both")
    ax1.tick_params(axis="x", which="minor", length=0)

    # Panel B: Cut / km1 Quality Dolan-More (tau in [1, 1.55] so MtK-Q finishes 100%)
    tau_q_max = 1.55
    for name, _it, iq, color, ls, lw in SOLVERS:
        ratios = []
        for row in ROWS:
            # For each graph, compare against the best solver that produced a valid score.
            best = min(row[s[2]] for s in SOLVERS if row[s[2]] is not None)
            ratios.append(None if row[iq] is None else row[iq] / best)
        xs, ys = dolan_more_curve(ratios, tau_q_max, n)
        fin = sum(1 for r in ratios if r is not None)
        lbl = name if fin == n else f"{name}  ({fin}/{n} graphs)"
        ax2.plot(xs, ys, color=color, linestyle=ls, linewidth=lw,
                 label=lbl, zorder=4 if "GLADIUS" in name else 3)

    for tx in (1.05, 1.10):
        ax2.axvline(tx, color="#94a3b8", linestyle=":", linewidth=1.1, zorder=2)
        ax2.text(tx, 102.0, f"{tx:.2f}×", fontsize=7.0, color="#475569", ha="center", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="#ffffff", edgecolor="none", alpha=0.9))

    ax2.set_xlim(1.0, tau_q_max)
    ax2.set_ylim(-2, 109)
    ax2.set_xlabel("Cut / km1 Ratio τ to Best Solver")
    ax2.set_ylabel("Graphs Within τ × Best Cut (%)")
    ax2.set_title("B.  Cut / km1 Performance Profile (All 9 Graphs)", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.95)
    style_axes(ax2, grid_axis="both")

    fig.suptitle(
        "Dolan-Moré Performance Profiles (4× H200 NVL vs. 32-Core CPU, Higher Is Better)",
        fontsize=12.4, fontweight="bold", y=0.968,
    )
    add_footer(
        fig,
        "Commit 562e4b4 vs. 32-core CPU archive, seed 1, ε = 0.05, load excluded (km1 for k > 2).  "
        "Zoltan omitted on k > 2 (no km1) and OOM/skipped on sk-2005 & GAP-twitter (counted as ∞).",
        y=0.012,
    )
    fig.tight_layout(rect=[0, 0.048, 1, 0.935])
    save_fig(fig, "performance_profiles")
    plt.close(fig)


def plot_throughput_and_kernels():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 4.95), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel A: Effective Throughput (Mpins/s) vs np=1, 2, 4 (--vcycles 2, readme_refresh_2026-12-28.txt)
    series = [
        ("mycielskian20 (2.71B)", 2710.370560, [1, 2, 4], [15134.5, 8567.3, 5464.1], C_GLADIUS, "o"),
        ("sk-2005 (1.94B)",       1935.066653, [1, 2, 4], [19142.6, 12169.3, 8853.6], C_REFINE, "s"),
        ("GAP-twitter (1.46B)",   1461.791892, [1, 2, 4], [51238.9, 47616.8, 21520.2], C_COARSEN, "^"),
        ("com-Friendster (3.60B)",3598.478008, [2, 4],    [76174.1, 50957.3], C_MTK_Q, "D"),
        ("kmer_V2a k=64 (117M)",   116.850145, [1, 2, 4], [12561.4, 11380.5, 6597.9], C_MTK_D, "v"),
    ]
    for label, mpins, nps, ms_list, color, marker in series:
        thr = [mpins / (ms / 1000.0) for ms in ms_list]
        ax1.plot(nps, thr, color=color, marker=marker, markersize=6.2, linewidth=2.0,
                 markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=4)
        # End label at np=4
        dy = 0
        if "GAP-twitter" in label:
            dy = -14
        elif "com-Friendster" in label:
            dy = 14
        elif "kmer_V2a" in label:
            dy = -2
        ax1.text(nps[-1] + 0.08, thr[-1] + dy, f"{thr[-1]:.0f}", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=color)

    ax1.set_xticks([1, 2, 4])
    ax1.set_xticklabels(["np=1", "np=2", "np=4"], fontsize=9.0, fontweight="bold")
    ax1.set_xlim(0.75, 4.55)
    ax1.set_ylim(0, 560)
    ax1.set_xlabel("GPU Count (4× H200 NVL, --vcycles 2)")
    ax1.set_ylabel("Effective Throughput (Mpins/s)")
    ax1.set_title("A.  End-to-End Pin Throughput (np = 1 → 4)", loc="left", pad=8)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.95)
    style_axes(ax1, grid_axis="both")

    # Panel B: H200 sm_90 NCU DRAM% & key bottlenecks (notes/opt_log_2026-12-27.md)
    kernels = [
        "k_arb_accept_count\n(sk-2005 r0, pre-Batch D)",
        "k_propose_root_warp\n(GAP-twitter r3, pre-Batch K)",
        "k_propose_root_warp\n(GAP-twitter r3, post-Batch K)",
        "k_hub_local_anchors_tiled\n(MOLIERE_2016, HBM-bound)",
    ]
    dram_pct = [0.01, 12.99, 24.25, 70.0]
    notes = [
        "0.01%  (545 MB/s · 1.95/32 active lanes)",
        "13.0%  (610 GB/s · 15.8% occ · 113 ms)",
        "24.3%  (1.14 TB/s · 62.5% occ · 63 ms, 1.81×)",
        "70.0%  (~3.4 TB/s · 21% L2 hit · HBM3e roof)",
    ]
    bar_colors = [C_COMM, C_MUTED, C_GLADIUS, C_REFINE]

    yk = np.arange(len(kernels))
    bars = ax2.barh(yk, dram_pct, height=0.52, color=bar_colors, edgecolor="white",
                    linewidth=0.7, zorder=3)
    ax2.axvline(100.0, color=C_INK, linestyle="--", linewidth=1.1, alpha=0.6, zorder=2)

    for b, pct, note, col in zip(bars, dram_pct, notes, bar_colors):
        x_txt = max(pct, 0.8) + 2.0
        ha = "left"
        if pct >= 60:
            x_txt = pct - 2.0
            ha = "right"
            txt_col = "white"
        else:
            txt_col = C_INK
        ax2.text(x_txt, b.get_y() + b.get_height() / 2, note, va="center", ha=ha,
                 fontsize=7.1, fontweight="bold", color=txt_col, zorder=4)

    ax2.set_yticks(yk)
    ax2.set_yticklabels(kernels, fontsize=8.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Achieved HBM3e DRAM Throughput (% of Peak)")
    ax2.set_title("B.  NCU Kernel Memory Roofline Snapshot (H200)", loc="left", pad=8)
    style_axes(ax2, grid_axis="x")

    fig.suptitle(
        "End-to-End Partitioning Throughput & H200 NCU Kernel DRAM Utilization",
        fontsize=12.4, fontweight="bold", y=0.968,
    )
    add_footer(
        fig,
        "Panel A: commit 562e4b4, controlled --vcycles 2, seed 1 (com-Friendster OOMs at np=1).  "
        "Panel B: Nsight Compute on H200 NVL (sm_90, 4.8 TB/s HBM3e); k_arb_accept_count was replaced with O(1) run bounds + warp overflow.",
        y=0.012,
    )
    fig.tight_layout(rect=[0, 0.048, 1, 0.935])
    save_fig(fig, "throughput_and_kernels")
    plt.close(fig)


if __name__ == "__main__":
    plot_performance_profiles()
    plot_throughput_and_kernels()
