#!/usr/bin/env python3
"""Publication-grade plots for cuSPARSE SpMM (k=4, 2+2 IB) and multi-node topology
(k=16, S=4) benchmarks vs. Mt-KaHyPar (unit & deg+diag) and Zoltan PHG.
Matches the exact aesthetic of sota_quality.png, pareto_frontier.png, and runtime_vs_cpu.png.
"""

import math
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from plot_theme import (
    apply_theme,
    style_axes,
    add_footer,
    save_fig,
    C_GLADIUS,
    C_ZOLTAN,
    C_MTK_D,
    C_INK,
    C_COARSEN,
    C_INIT,
    C_MUTED,
    C_SPINE,
    C_SUBTEXT,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CSV_PATH = os.path.join(REPO_ROOT, "docs", "data", "spmm_and_multinode_2026-12-31.csv")


def load_rows():
    spmm, topo = {}, {}
    with open(CSV_PATH) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split(",")
            rec = {
                "suite": p[0],
                "graph": p[1],
                "solver": p[2],
                "k": int(p[3]),
                "node_size": int(p[4]),
                "part_s": float(p[5]),
                "F": int(p[6]),
                "km1": int(p[7]),
                "intra_km1": int(p[8]),
                "inter_km1": int(p[9]),
                "inter_pct": float(p[10]),
                "node_km1": int(p[11]),
                "max_s_inter": int(p[12]),
                "max_s_tot": int(p[13]),
                "nnz_skew": float(p[14]),
                "byte_skew": float(p[15]),
                "comm_ms": float(p[16]),
                "comp_ms": float(p[17]),
                "iter_ms": float(p[18]),
            }
            if rec["suite"] == "spmm_k4":
                spmm[(rec["graph"], rec["solver"], rec["F"])] = rec
            elif rec["suite"] == "topo_k16":
                topo[(rec["graph"], rec["solver"])] = rec
    return spmm, topo


def geomean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def fmt_time(s):
    if s < 1.0:
        return f"{s:.2f} s"
    if s < 10.0:
        return f"{s:.2f} s"
    if s < 100.0:
        return f"{s:.1f} s"
    return f"{s:.0f} s"


def plot_spmm_k4_latency(spmm):
    """Style: sota_quality.png — single wide normalized grouped bar chart (F=64 vs Block=1.00×)."""
    graphs = ["web-Google", "soc-LiveJournal1", "kmer_V2a", "sk-2005"]
    xlabels = [
        "web-Google\n(4.8M nnz)",
        "soc-LiveJournal1\n(68.0M nnz)",
        "kmer_V2a\n(116.9M nnz)",
        "sk-2005\n(1.94B nnz, gated)",
        "Geomean\n(3 partitioned)",
    ]
    solvers = [
        ("gladius_spmm", "GLADIUS (--mode spmm)", C_GLADIUS),
        ("mtk_spmm", "Mt-KaHyPar (deg+diag, 32t)", C_MTK_D),
        ("gladius_unit", "GLADIUS (unit)", "#93c5fd"),
        ("mtk_unit", "Mt-KaHyPar (unit, 32t)", C_COARSEN),
        ("zoltan_unit", "Zoltan PHG (unit, np=4)", C_ZOLTAN),
    ]

    # Precompute ratios relative to Block (iter_ms / block_iter_ms)
    ratios = {s: [] for s, _, _ in solvers}
    for g in graphs:
        blk = spmm[(g, "block", 64)]["iter_ms"]
        for s, _, _ in solvers:
            key = (g, s, 64)
            ratios[s].append(spmm[key]["iter_ms"] / blk if key in spmm else None)
    # Geomean across the 3 partitioned graphs (web-Google, soc-LiveJournal1, kmer_V2a)
    for s, _, _ in solvers:
        vals = [ratios[s][i] for i in range(3) if ratios[s][i] is not None]
        ratios[s].append(geomean(vals))

    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.86, bottom=0.22)
    style_axes(ax, "y")

    # Baseline dashed line = Block (1.00×)
    ax.axhline(1.0, color=C_INIT, linestyle="--", linewidth=1.6, zorder=2)
    ax.text(
        4.48,
        1.03,
        "Block = 1.00×",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=C_INIT,
        fontweight="bold",
    )

    # Shaded Geomean column + dotted divider
    ax.axvline(3.5, color="#94a3b8", linestyle=":", linewidth=1.4, zorder=2)
    ax.axvspan(3.5, 4.55, color="#e8eef7", alpha=0.55, zorder=0)

    gx = np.arange(5)
    # Plot sk-2005 with only the 2 GLADIUS bars centered cleanly
    full_w = 0.78
    for gi in range(5):
        present = [(i, s, lbl, col) for i, (s, lbl, col) in enumerate(solvers) if ratios[s][gi] is not None]
        ns = len(present)
        bw = (full_w / ns) if ns >= 4 else 0.22
        for k, (_, s, lbl, col) in enumerate(present):
            val = ratios[s][gi]
            xpos = gx[gi] + (k - (ns - 1) / 2.0) * bw
            ax.bar(
                xpos,
                val,
                width=bw * 0.90,
                color=col,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            txt = f"{val:.2f}×"
            is_gl = s == "gladius_spmm"
            ax.text(
                xpos,
                val + 0.035 if val < 1.2 else val + 0.04,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.6 if ns >= 4 else 8.4,
                fontweight="bold" if is_gl else "normal",
                color=C_GLADIUS if is_gl else "#334155",
            )

    ax.set_xlim(-0.52, 4.55)
    ax.set_ylim(0, 3.30)
    ax.set_xticks(gx)
    ax.set_xticklabels(xlabels, fontsize=9.4)
    ax.set_ylabel("cuSPARSE SpMM F=64 Iter Time\nRelative to Block (lower is better)", fontsize=10.2)

    # Subtle raw ms callout for GLADIUS (--mode spmm) speedup vs block
    gm_gl = 1.0 / ratios["gladius_spmm"][4]
    gm_mtk_d = 1.0 / ratios["mtk_spmm"][4]
    fig.suptitle(
        f"cuSPARSE SpMM F=64 vs. Block (k=4, 2+2 IB):  GLADIUS {gm_gl:.1f}× Geomean Speedup  ·  Matches MtK deg+diag ({gm_mtk_d:.1f}×)",
        fontsize=12.2,
        fontweight="bold",
        y=0.955,
    )

    # Subtle note cleanly above sk-2005 GLADIUS (unit) bar (2.65×)
    ax.text(
        3.0,
        3.16,
        "Auto-skipped in 0.21 s (vs. 76.0 s unit)",
        ha="center",
        va="top",
        fontsize=7.6,
        color=C_GLADIUS,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#bfdbfe", lw=0.8),
    )

    handles = [
        Line2D([0], [0], color=C_INIT, linestyle="--", linewidth=1.6, label="Block order (baseline = 1.00×)"),
    ] + [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in solvers]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=3,
        fontsize=8.6,
        frameon=False,
    )
    add_footer(
        fig,
        "isarco01+isarco02 (2+2 IB, 200 Gb/s HDR, cuSPARSE 32I/32I, ε=0.05, seed=1, warmup=15, iters=100). "
        "Mt-KaHyPar (deg+diag) given identical weights + diagonal self-pins.  "
        "Raw GLADIUS F=64: 0.26 ms / 8.16 ms / 6.60 ms / 28.9 ms.",
        y=0.012,
    )
    save_fig(fig, "spmm_k4_ib_latency", save_png=True, save_svg=False, dpi=220)
    plt.close(fig)


def plot_multinode_k16_topo(topo):
    """Style: sota_quality.png — clean 2-panel A/B relative to Mt-KaHyPar (deg+diag) = 1.00×."""
    graphs = ["web-Google", "soc-LiveJournal1", "kmer_V2a"]
    xlabels = ["web-Google\n(916K verts)", "soc-LiveJournal1\n(4.8M verts)", "kmer_V2a\n(55.0M verts)", "Geomean\n(all 3)"]
    solvers = [
        ("gladius_spmm_auto", "GLADIUS (spmm, auto β=4)", C_GLADIUS),
        ("gladius_spmm_flat", "GLADIUS (spmm, flat β=0)", "#93c5fd"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.80, bottom=0.22, wspace=0.22)

    panels = [
        ("node_km1", "A. Inter-Node Fanout  node_km1 = Σ(λ_nodes − 1)", "Relative to MtK (deg+diag)  ↓", (0, 1.28)),
        ("max_s_inter", "B. Worst-Rank Cross-Node Sends  (max_s_inter)", "Relative to MtK (deg+diag)  ↓", (0, 1.28)),
    ]

    gx = np.arange(4)
    for ax, (metric, ptitle, ylabel, ylim) in zip(axes, panels):
        style_axes(ax, "y")
        ax.axhline(1.0, color=C_MTK_D, linestyle="--", linewidth=1.6, zorder=2)
        ax.axvline(2.5, color="#94a3b8", linestyle=":", linewidth=1.4, zorder=2)
        ax.axvspan(2.5, 3.55, color="#e8eef7", alpha=0.55, zorder=0)

        bw = 0.32
        for idx, (s, lbl, col) in enumerate(solvers):
            vals = [topo[(g, s)][metric] / topo[(g, "mtk_spmm")][metric] for g in graphs]
            vals.append(geomean(vals))
            xpos = gx + (idx - 0.5) * bw
            ax.bar(xpos, vals, width=bw * 0.90, color=col, edgecolor="white", linewidth=0.7, zorder=3)
            for x0, v in zip(xpos, vals):
                is_a = s == "gladius_spmm_auto"
                ax.text(
                    x0,
                    v - 0.065,
                    f"{v:.2f}×",
                    ha="center",
                    va="top",
                    fontsize=8.3,
                    fontweight="bold" if is_a else "normal",
                    color="#ffffff" if is_a else "#0f172a",
                    zorder=4,
                )

        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(*ylim)
        ax.set_xticks(gx)
        ax.set_xticklabels(xlabels, fontsize=9.0)
        ax.set_ylabel(ylabel, fontsize=9.8)
        ax.set_title(ptitle, fontsize=10.6, pad=10, loc="left")

    fig.suptitle(
        "Multi-Node Inter-Node Traffic (k=16, 4 Nodes × 4 GPUs):  GLADIUS Auto-Topo Beats Mt-KaHyPar (deg+diag) 3/3",
        fontsize=12.3,
        fontweight="bold",
        y=0.955,
    )
    handles = [
        Line2D([0], [0], color=C_MTK_D, linestyle="--", linewidth=1.6, label="Mt-KaHyPar (deg+diag, 32t, baseline = 1.00×)"),
    ] + [Patch(facecolor=col, edgecolor="white", label=lbl) for _, lbl, col in solvers]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.062),
        ncol=3,
        fontsize=8.6,
        frameon=False,
    )
    add_footer(
        fig,
        "Commit a502302, ε=0.05, seed=1. --mode spmm auto-enables topo_beta = min(node_size, 4) on ≥4 nodes.  "
        "Geomean vs MtK (deg+diag): node_km1 −4.4% (0.96×), max_s_inter −14.3% (0.86×).\n"
        "Unit baselines omitted (off-scale): MtK (unit) 1.5×–29.7×, Zoltan PHG 1.8×–42.4× higher node_km1.",
        y=0.008,
    )
    save_fig(fig, "multinode_k16_topo", save_png=True, save_svg=False, dpi=220)
    plt.close(fig)


def plot_part_time_dumbbell(spmm, topo):
    """Style: runtime_vs_cpu.png — crisp horizontal log-scale lollipop comparison (k=4 & k=16)."""
    rows = [
        ("web-Google  k = 4", "k4", "web-Google"),
        ("soc-LiveJournal1  k = 4", "k4", "soc-LiveJournal1"),
        ("kmer_V2a  k = 4", "k4", "kmer_V2a"),
        ("sk-2005  k = 4 (gated)", "k4", "sk-2005"),
        ("web-Google  k = 16, S = 4", "k16", "web-Google"),
        ("soc-LiveJournal1  k = 16, S = 4", "k16", "soc-LiveJournal1"),
        ("kmer_V2a  k = 16, S = 4", "k16", "kmer_V2a"),
    ]

    fig, ax = plt.subplots(figsize=(12.2, 7.2))
    fig.subplots_adjust(left=0.22, right=0.96, top=0.88, bottom=0.15)
    style_axes(ax, "x")
    ax.set_xscale("log")

    # Alternating soft row stripes like runtime_vs_cpu.png
    n = len(rows)
    for idx in range(n):
        y = n - 1 - idx
        if idx % 2 == 0:
            ax.axhspan(y - 0.46, y + 0.46, color="#eef2f8", alpha=0.55, zorder=0)

    offsets = {
        "gl": +0.29,
        "mtk_d": +0.09,
        "mtk_u": -0.11,
        "zol": -0.31,
    }

    for idx, (label, kind, g) in enumerate(rows):
        y = n - 1 - idx
        if kind == "k4":
            gl_t = spmm[(g, "gladius_spmm", 64)]["part_s"]
            mtk_d = spmm[(g, "mtk_spmm", 64)]["part_s"] if (g, "mtk_spmm", 64) in spmm else None
            mtk_u = spmm[(g, "mtk_unit", 64)]["part_s"] if (g, "mtk_unit", 64) in spmm else None
            zol = spmm[(g, "zoltan_unit", 64)]["part_s"] if (g, "zoltan_unit", 64) in spmm else None
        else:
            gl_t = topo[(g, "gladius_spmm_auto")]["part_s"]
            mtk_d = topo[(g, "mtk_spmm")]["part_s"]
            mtk_u = topo[(g, "mtk_unit")]["part_s"]
            zol = topo[(g, "zoltan_unit")]["part_s"]

        # GLADIUS anchor dot
        ax.scatter(gl_t, y + offsets["gl"], s=62, color=C_GLADIUS, marker="o", zorder=5)
        ax.text(gl_t * 1.13, y + offsets["gl"], fmt_time(gl_t), va="center", ha="left",
                fontsize=8.2, fontweight="bold", color=C_GLADIUS)

        if g == "sk-2005":
            # Show GLADIUS unit for context instead of 2h CPU run
            gl_u = spmm[(g, "gladius_unit", 64)]["part_s"]
            ax.plot([gl_t, gl_u], [y + offsets["gl"], y + offsets["mtk_d"]], color="#cbd5e1", lw=1.0, zorder=2)
            ax.scatter(gl_u, y + offsets["mtk_d"], s=52, color="#93c5fd", marker="o", edgecolor=C_GLADIUS, lw=0.6, zorder=4)
            ax.text(gl_u * 1.13, y + offsets["mtk_d"], f"GL (unit): {fmt_time(gl_u)}  ({gl_u/gl_t:.0f}× slower)",
                    va="center", ha="left", fontsize=7.8, color="#334155")
            continue

        for key, val, col, mk, sz in [
            ("mtk_d", mtk_d, C_MTK_D, "s", 46),
            ("mtk_u", mtk_u, C_COARSEN, "D", 42),
            ("zol", zol, C_ZOLTAN, "^", 54),
        ]:
            if val is None:
                continue
            yp = y + offsets[key]
            # L-shaped connector like runtime_vs_cpu.png
            ax.plot([gl_t, gl_t], [y + offsets["gl"], yp], color="#cbd5e1", lw=0.85, zorder=2)
            ax.plot([gl_t, val], [yp, yp], color="#cbd5e1", lw=0.85, zorder=2)
            ax.scatter(val, yp, s=sz, color=col, marker=mk, zorder=4)
            ratio = val / gl_t
            ax.text(val * 1.13, yp, f"{fmt_time(val)} ({ratio:.2f}×)" if ratio < 10 else f"{fmt_time(val)} ({ratio:.1f}×)",
                    va="center", ha="left", fontsize=7.6, color="#334155")

    ax.axhline(2.5, color="#94a3b8", linestyle=":", linewidth=1.2, zorder=2)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.6, fontweight="bold", color=C_INK)
    ax.set_xlim(0.14, 900)
    ax.set_ylim(-0.55, n - 0.45)
    ax.set_xlabel("Partition Time (s, log₁₀ scale, load excluded, lower is better)", fontsize=10.2)

    fig.suptitle(
        "Partition Runtime: GLADIUS (--mode spmm) vs. Mt-KaHyPar (32t) & Zoltan PHG (np=4)",
        fontsize=12.6,
        fontweight="bold",
        y=0.955,
    )
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GLADIUS, markersize=8.5, label="GLADIUS (--mode spmm, 4 GPUs)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_MTK_D, markersize=7.8, label="Mt-KaHyPar (deg+diag, 32t)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_COARSEN, markersize=7.2, label="Mt-KaHyPar (unit, 32t)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_ZOLTAN, markersize=8.5, label="Zoltan PHG (unit, np=4)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.048),
        ncol=4,
        fontsize=8.4,
        frameon=False,
    )
    add_footer(
        fig,
        "Commit a502302, ε=0.05, seed=1, load excluded.  k=4 GLADIUS ran on 2+2 IB; k=16 ran on 4× NVLink with auto topo_beta=4.  "
        "Speedup = baseline / GLADIUS (>1× means GLADIUS is faster).",
        y=0.010,
    )
    save_fig(fig, "spmm_part_time_vs_speed", save_png=True, save_svg=False, dpi=220)
    plt.close(fig)


def main():
    apply_theme()
    spmm, topo = load_rows()
    plot_spmm_k4_latency(spmm)
    plot_multinode_k16_topo(topo)
    plot_part_time_dumbbell(spmm, topo)


if __name__ == "__main__":
    main()
