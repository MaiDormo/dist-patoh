#!/usr/bin/env python3
"""Generate fresh SpMM (k=4, 2+2 IB) and multi-node topology (k=16, S=4) plots
comparing GLADIUS against Mt-KaHyPar (unit & deg+diag), Zoltan PHG, block, and RCM.
Reads docs/data/spmm_and_multinode_2026-12-31.csv and writes 4 PNGs to docs/figures/.
"""

import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from plot_theme import (
    apply_theme,
    style_axes,
    add_footer,
    save_fig,
    C_GLADIUS,
    C_ZOLTAN,
    C_MTK_D,
    C_MTK_Q,
    C_INK,
    C_COARSEN,
    C_INIT,
    C_REFINE,
    C_COMM,
    C_SKEW,
    C_MUTED,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CSV_PATH = os.path.join(REPO_ROOT, "docs", "data", "spmm_and_multinode_2026-12-31.csv")

# Consistent palette across all 4 plots
COLOR = {
    "block": "#94a3b8",
    "rcm_row": "#64748b",
    "zoltan_unit": C_ZOLTAN,
    "mtk_unit": "#38bdf8",
    "mtk_spmm": C_MTK_D,
    "gladius_unit": "#93c5fd",
    "gladius_spmm": C_GLADIUS,
    "gladius_spmm_flat": "#60a5fa",
    "gladius_spmm_auto": C_GLADIUS,
}

LABEL = {
    "block": "Block",
    "rcm_row": "RCM (row)",
    "zoltan_unit": "Zoltan (unit, np=4)",
    "mtk_unit": "Mt-KaHyPar (unit, 32t)",
    "mtk_spmm": "Mt-KaHyPar (deg+diag, 32t)",
    "gladius_unit": "GLADIUS (unit)",
    "gladius_spmm": "GLADIUS (--mode spmm)",
    "gladius_spmm_flat": "GLADIUS (spmm, β=0 flat)",
    "gladius_spmm_auto": "GLADIUS (spmm, auto β=4)",
}


def load_rows():
    spmm = {}
    topo = {}
    with open(CSV_PATH) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            suite, graph, solver = parts[0], parts[1], parts[2]
            rec = {
                "suite": suite,
                "graph": graph,
                "solver": solver,
                "k": int(parts[3]),
                "node_size": int(parts[4]),
                "part_s": float(parts[5]),
                "F": int(parts[6]),
                "km1": int(parts[7]),
                "intra_km1": int(parts[8]),
                "inter_km1": int(parts[9]),
                "inter_pct": float(parts[10]),
                "node_km1": int(parts[11]),
                "max_s_inter": int(parts[12]),
                "max_s_tot": int(parts[13]),
                "nnz_skew": float(parts[14]),
                "byte_skew": float(parts[15]),
                "comm_ms": float(parts[16]),
                "comp_ms": float(parts[17]),
                "iter_ms": float(parts[18]),
                "notes": parts[19] if len(parts) > 19 else "",
            }
            if suite == "spmm_k4":
                spmm[(graph, solver, rec["F"])] = rec
            elif suite == "topo_k16":
                topo[(graph, solver)] = rec
    return spmm, topo


def fmt_short(v):
    if v >= 1e6:
        return f"{v/1e6:.2f}M"
    if v >= 1e3:
        return f"{v/1e3:.1f}K"
    return f"{v:.0f}"


def plot_spmm_k4(spmm):
    """Figure 1: Distributed GPU SpMM k=4 (2+2 IB, F=64 & F=1) + nnz_skew."""
    graphs = ["web-Google", "soc-LiveJournal1", "kmer_V2a", "sk-2005"]
    titles = [
        "web-Google (4.8M nnz)",
        "soc-LiveJournal1 (68.0M nnz)",
        "kmer_V2a (116.9M nnz)",
        "sk-2005 (1.94B nnz, auto-skipped)",
    ]
    all_solvers = [
        "block",
        "rcm_row",
        "zoltan_unit",
        "mtk_unit",
        "mtk_spmm",
        "gladius_unit",
        "gladius_spmm",
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), sharex=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.24, hspace=0.40)

    for col, (g, ttl) in enumerate(zip(graphs, titles)):
        sols = [s for s in all_solvers if (g, s, 64) in spmm]
        x = np.arange(len(sols))

        # Top row: F=64 iter_ms (stacked comm + comp overlay? Use clean iter_ms bar with label)
        ax_top = axes[0, col]
        style_axes(ax_top, "y")
        vals64 = [spmm[(g, s, 64)]["iter_ms"] for s in sols]
        bars = ax_top.bar(
            x,
            vals64,
            color=[COLOR[s] for s in sols],
            edgecolor="white",
            linewidth=0.7,
            width=0.72,
            zorder=3,
        )
        ymax = max(vals64) * 1.24
        ax_top.set_ylim(0, ymax)
        for b, v, s in zip(bars, vals64, sols):
            lbl = f"{v:.2f}" if v < 10 else f"{v:.1f}"
            ax_top.text(
                b.get_x() + b.get_width() / 2,
                v + ymax * 0.02,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if s == "gladius_spmm" else "normal",
                color=C_GLADIUS if s == "gladius_spmm" else C_INK,
            )
        ax_top.set_title(ttl, fontsize=10.0, pad=8)
        if col == 0:
            ax_top.set_ylabel("SpMM F=64 iter (ms)  ↓")
        ax_top.set_xticks(x)
        short = {
            "block": "Blk",
            "rcm_row": "RCM",
            "zoltan_unit": "Zol\n(u)",
            "mtk_unit": "MtK\n(u)",
            "mtk_spmm": "MtK\n(d+d)",
            "gladius_unit": "GL\n(u)",
            "gladius_spmm": "GL\nspmm",
        }
        ax_top.set_xticklabels([short[s] for s in sols], fontsize=7.6)

        # Speedup badge vs block
        blk = spmm[(g, "block", 64)]["iter_ms"]
        gl = spmm[(g, "gladius_spmm", 64)]["iter_ms"]
        sp_txt = (
            "gate: 0.21 s\n(vs 76 s unit)"
            if g == "sk-2005"
            else f"{blk/gl:.1f}× vs block"
        )
        ax_top.text(
            0.97,
            0.93,
            sp_txt,
            transform=ax_top.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=C_GLADIUS,
            bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#bfdbfe", lw=0.8),
        )

        # Bottom row: F=1 (SpMV) iter_ms
        ax_bot = axes[1, col]
        style_axes(ax_bot, "y")
        vals1 = [spmm[(g, s, 1)]["iter_ms"] for s in sols]
        bars1 = ax_bot.bar(
            x,
            vals1,
            color=[COLOR[s] for s in sols],
            edgecolor="white",
            linewidth=0.7,
            width=0.72,
            zorder=3,
        )
        ymax1 = max(vals1) * 1.24
        ax_bot.set_ylim(0, ymax1)
        for b, v, s in zip(bars1, vals1, sols):
            lbl = f"{v:.2f}" if v < 10 else f"{v:.1f}"
            ax_bot.text(
                b.get_x() + b.get_width() / 2,
                v + ymax1 * 0.02,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if s == "gladius_spmm" else "normal",
                color=C_GLADIUS if s == "gladius_spmm" else C_INK,
            )
        if col == 0:
            ax_bot.set_ylabel("SpMV F=1 iter (ms)  ↓")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([short[s] for s in sols], fontsize=7.6)

        # nnz_skew annotation for gladius_spmm vs unit
        sk_g = spmm[(g, "gladius_spmm", 64)]["nnz_skew"]
        sk_u = spmm[(g, "gladius_unit", 64)]["nnz_skew"]
        ax_bot.text(
            0.97,
            0.93,
            f"nnz_skew:\nGL spmm {sk_g:.2f}\nGL unit {sk_u:.2f}",
            transform=ax_bot.transAxes,
            ha="right",
            va="top",
            fontsize=6.9,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
        )

    handles = [Patch(facecolor=COLOR[s], edgecolor="white", label=LABEL[s]) for s in all_solvers]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=4,
        fontsize=8.3,
        frameon=True,
    )
    fig.suptitle(
        "Distributed GPU SpMM / SpMV Latency (k=4, 2+2 IB, cuSPARSE + Real NCCL Halo Exchange)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    add_footer(
        fig,
        "isarco01+isarco02 (2+2 IB, 200 Gb/s HDR, cuSPARSE 32I/32I, ε=0.05, seed=1, warmup=15, iters=100). "
        "d+d = degree weights + diagonal self-pins (matches --mode spmm). "
        "sk-2005 auto-skips partitioning (0.21 s vs 76.0 s).",
        y=0.015,
    )
    save_fig(fig, "spmm_k4_ib_latency", save_png=True, save_svg=False, dpi=220)
    plt.close(fig)


def plot_multinode_k16_topo(topo):
    """Figure 2: Multi-node k=16, S=4 (M=4 nodes) — node_km1, max_s_inter, inter%."""
    graphs = ["web-Google", "soc-LiveJournal1", "kmer_V2a"]
    solvers = [
        "zoltan_unit",
        "mtk_unit",
        "mtk_spmm",
        "gladius_spmm_flat",
        "gladius_spmm_auto",
    ]
    short = {
        "zoltan_unit": "Zoltan\n(unit)",
        "mtk_unit": "MtK\n(unit)",
        "mtk_spmm": "MtK\n(d+d)",
        "gladius_spmm_flat": "GL spmm\n(β=0)",
        "gladius_spmm_auto": "GL spmm\n(auto β=4)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.2))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14, wspace=0.23, hspace=0.40)

    for col, g in enumerate(graphs):
        x = np.arange(len(solvers))
        # Row 0: node_km1 = Σ(λ_nodes - 1) (log scale because unit is 10-45x worse!)
        ax = axes[0, col]
        style_axes(ax, "y")
        nvals = [topo[(g, s)]["node_km1"] for s in solvers]
        bars = ax.bar(
            x, nvals, color=[COLOR[s] for s in solvers], edgecolor="white", width=0.68, zorder=3
        )
        ax.set_yscale("log")
        ymin = min(nvals) * 0.45
        ymax = max(nvals) * 2.8
        ax.set_ylim(ymin, ymax)
        for b, v, s in zip(bars, nvals, solvers):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v * 1.15,
                fmt_short(v),
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if s == "gladius_spmm_auto" else "normal",
                color=C_GLADIUS if s == "gladius_spmm_auto" else C_INK,
            )
        ax.set_title(f"{g}  (k=16, 4 nodes × 4 GPUs)", fontsize=10.2, pad=8)
        if col == 0:
            ax.set_ylabel("node_km1 = Σ(λ_nodes − 1)  ↓  (log)")
        ax.set_xticks(x)
        ax.set_xticklabels([short[s] for s in solvers], fontsize=7.6)

        mtk_n = topo[(g, "mtk_spmm")]["node_km1"]
        gl_n = topo[(g, "gladius_spmm_auto")]["node_km1"]
        pct_vs_mtk = 100.0 * (gl_n - mtk_n) / mtk_n
        ax.text(
            0.97,
            0.94,
            f"auto β=4 vs MtK(d+d):\n{pct_vs_mtk:+.1f}% node_km1",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=C_GLADIUS,
            bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#bfdbfe", lw=0.7),
        )

        # Row 1: Focus on spmm-aware solvers only (linear scale!) for max_s_inter
        s_focus = ["mtk_spmm", "gladius_spmm_flat", "gladius_spmm_auto"]
        xf = np.arange(len(s_focus))
        ax2 = axes[1, col]
        style_axes(ax2, "y")
        mvals = [topo[(g, s)]["max_s_inter"] for s in s_focus]
        bars2 = ax2.bar(
            xf, mvals, color=[COLOR[s] for s in s_focus], edgecolor="white", width=0.56, zorder=3
        )
        ymax2 = max(mvals) * 1.44
        ax2.set_ylim(0, ymax2)
        for b, v, s in zip(bars2, mvals, s_focus):
            ipct = topo[(g, s)]["inter_pct"]
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + ymax2 * 0.025,
                f"{fmt_short(v)}\n({ipct:.1f}% IB)",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold" if s == "gladius_spmm_auto" else "normal",
                color=C_GLADIUS if s == "gladius_spmm_auto" else C_INK,
            )
        if col == 0:
            ax2.set_ylabel("Worst-rank IB sends  ↓")
        ax2.set_xticks(xf)
        ax2.set_xticklabels([short[s] for s in s_focus], fontsize=8.0)

        mtk_m = topo[(g, "mtk_spmm")]["max_s_inter"]
        gl_m = topo[(g, "gladius_spmm_auto")]["max_s_inter"]
        pct_m = 100.0 * (gl_m - mtk_m) / mtk_m
        ax2.text(
            0.97,
            0.94,
            f"auto β=4 vs MtK(d+d):\n{pct_m:+.1f}% max_s_inter",
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=C_GLADIUS,
            bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#bfdbfe", lw=0.7),
        )

    handles = [Patch(facecolor=COLOR[s], edgecolor="white", label=LABEL[s]) for s in solvers]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=5,
        fontsize=8.2,
        frameon=True,
    )
    fig.suptitle(
        "Multi-Node Inter-Node Traffic (k=16, S=4 GPUs/node): GLADIUS Auto-Topo Wins 3/3 vs Mt-KaHyPar & Zoltan",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    add_footer(
        fig,
        "Top: exact node-level fanout node_km1 = Σ(λ_nodes − 1) (log scale). Bottom: worst-rank cross-node sends (max_s_inter) and % of km1 crossing IB.\n"
        "Mt-KaHyPar (32t), Zoltan PHG (np=4), GLADIUS (4× NVLink, commit a502302).",
        y=0.012,
    )
    save_fig(fig, "multinode_k16_topo", save_png=True, save_svg=False, dpi=220)
    plt.close(fig)


def plot_part_time_vs_speed(spmm):
    """Figure 3: Partitioning Time (s) vs SpMM F=64 iter (ms) scatter per graph."""
    graphs = ["web-Google", "soc-LiveJournal1", "kmer_V2a"]
    solvers = ["zoltan_unit", "mtk_unit", "mtk_spmm", "gladius_unit", "gladius_spmm"]
    markers = {
        "zoltan_unit": "^",
        "mtk_unit": "s",
        "mtk_spmm": "D",
        "gladius_unit": "o",
        "gladius_spmm": "*",
    }
    sizes = {
        "zoltan_unit": 95,
        "mtk_unit": 90,
        "mtk_spmm": 95,
        "gladius_unit": 95,
        "gladius_spmm": 210,
    }

    fig = plt.figure(figsize=(13.8, 4.8))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.18, wspace=0.23)

    for col, g in enumerate(graphs):
        ax = axes[col]
        style_axes(ax, "both")
        xs, ys = [], []
        for s in solvers:
            r = spmm[(g, s, 64)]
            t = max(r["part_s"], 0.1)
            it = r["iter_ms"]
            xs.append(t)
            ys.append(it)
            ax.scatter(
                t,
                it,
                s=sizes[s],
                c=COLOR[s],
                marker=markers[s],
                edgecolors="white" if s != "gladius_spmm" else C_INK,
                linewidths=0.9,
                zorder=5 if s == "gladius_spmm" else 4,
                label=LABEL[s] if col == 0 else None,
            )
            dy = 1.13 if s in ("gladius_spmm", "zoltan_unit") else 0.80
            if g == "web-Google" and s == "mtk_spmm":
                dy = 0.78
            if g == "kmer_V2a" and s == "mtk_spmm":
                dy = 0.78
            if g == "kmer_V2a" and s == "gladius_spmm":
                dy = 1.24
            if g == "soc-LiveJournal1" and s == "gladius_spmm":
                dy = 0.78
            tag = {
                "zoltan_unit": "Zoltan",
                "mtk_unit": "MtK(u)",
                "mtk_spmm": "MtK(d+d)",
                "gladius_unit": "GL(u)",
                "gladius_spmm": "GL(spmm)",
            }[s]
            ox, oy = 0, (11 if dy > 1 else -14)
            if g == "kmer_V2a" and s == "mtk_spmm":
                ox, oy = 26, -3
            ax.annotate(
                tag,
                (t, it),
                xytext=(ox, oy),
                textcoords="offset points",
                ha="center",
                fontsize=7.3,
                fontweight="bold" if s == "gladius_spmm" else "normal",
                color=C_GLADIUS if s == "gladius_spmm" else C_INK,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(min(xs) * 0.55, max(xs) * 1.9)
        ax.set_ylim(min(ys) * 0.55, max(ys) * 1.75)
        ax.set_title(f"{g}  (k=4, 2+2 IB)", fontsize=10.4, pad=8)
        ax.set_xlabel("Partitioning time (s)  ← faster")
        if col == 0:
            ax.set_ylabel("SpMM F=64 iter time (ms)  ← faster")

        # Shade "better = bottom-left" hint
        ax.text(
            0.04,
            0.05,
            "↙ Pareto ideal\n(fast part + fast SpMM)",
            transform=ax.transAxes,
            fontsize=7.0,
            color="#475569",
            va="bottom",
            ha="left",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=5,
        fontsize=8.2,
        frameon=True,
    )
    fig.suptitle(
        "Partitioning Time vs. cuSPARSE SpMM F=64 Iteration Time (k=4, 2+2 IB)",
        fontsize=12.8,
        fontweight="bold",
        y=0.97,
    )
    add_footer(
        fig,
        "Log–log axes: bottom-left is best. GLADIUS --mode spmm (4 GPUs, 2+2 IB) matches "
        "Mt-KaHyPar (deg+diag, 32c) iteration time while partitioning 2.5× faster on soc-LiveJournal1 "
        "and crushing unit-weight baselines.",
        y=0.02,
    )
    save_fig(fig, "spmm_part_time_vs_speed", save_png=True, save_svg=False, dpi=220)
    plt.close(fig)


def plot_solver_summary(spmm, topo):
    """Figure 4: Partitioning time (s) and exact km1 across k=4 and k=16."""
    graphs = ["web-Google", "soc-LiveJournal1", "kmer_V2a"]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.12, wspace=0.20, hspace=0.36)

    # Panel (0,0): k=4 part_s
    # Panel (0,1): k=16 part_s
    # Panel (1,0): k=4 km1 (exact SpMM)
    # Panel (1,1): k=16 km1 (exact SpMM)
    k4_sols = ["zoltan_unit", "mtk_unit", "mtk_spmm", "gladius_spmm"]
    k16_sols = ["zoltan_unit", "mtk_unit", "mtk_spmm", "gladius_spmm_flat", "gladius_spmm_auto"]

    def draw_group(ax, sols, get_val, title, ylabel, log=True, fmt_fn=None):
        style_axes(ax, "y")
        ng = len(graphs)
        ns = len(sols)
        w = 0.78 / ns
        gx = np.arange(ng)
        all_v = []
        for i, s in enumerate(sols):
            vals = [get_val(g, s) for g in graphs]
            all_v.extend(vals)
            off = (i - (ns - 1) / 2.0) * w
            bars = ax.bar(
                gx + off,
                vals,
                width=w * 0.92,
                color=COLOR[s],
                edgecolor="white",
                linewidth=0.6,
                label=LABEL[s],
                zorder=3,
            )
            for b, v in zip(bars, vals):
                txt = fmt_fn(v) if fmt_fn else fmt_short(v)
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v * (1.13 if log else 1.03),
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.1 if ns >= 5 else 6.0,
                    rotation=90 if ns >= 5 else 0,
                    fontweight="bold" if s in ("gladius_spmm", "gladius_spmm_auto") else "normal",
                    color=C_GLADIUS if s in ("gladius_spmm", "gladius_spmm_auto") else C_INK,
                )
        if log:
            ax.set_yscale("log")
            ax.set_ylim(min(all_v) * 0.5, max(all_v) * 3.4)
        else:
            ax.set_ylim(0, max(all_v) * 1.28)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(gx)
        ax.set_xticklabels(graphs, fontsize=9.0)

    draw_group(
        axes[0, 0],
        k4_sols,
        lambda g, s: spmm[(g, s, 64)]["part_s"],
        "Partitioning Time — k=4  (2+2 IB vs 32t/np=4 CPU)",
        "Time (s)  ↓  (log)",
        log=True,
        fmt_fn=lambda v: f"{v:.1f}s" if v < 100 else f"{v:.0f}s",
    )
    draw_group(
        axes[0, 1],
        k16_sols,
        lambda g, s: topo[(g, s)]["part_s"],
        "Partitioning Time — k=16, S=4  (4× NVLink vs 32t/np=4 CPU)",
        "Time (s)  ↓  (log)",
        log=True,
        fmt_fn=lambda v: f"{v:.1f}s" if v < 100 else f"{v:.0f}s",
    )
    draw_group(
        axes[1, 0],
        k4_sols,
        lambda g, s: spmm[(g, s, 64)]["km1"],
        "Exact SpMM km1 — k=4",
        "Remote column fetches  ↓  (log)",
        log=True,
    )
    draw_group(
        axes[1, 1],
        k16_sols,
        lambda g, s: topo[(g, s)]["km1"],
        "Exact SpMM km1 — k=16",
        "Remote column fetches  ↓  (log)",
        log=True,
    )

    handles = [
        Patch(facecolor=COLOR[s], edgecolor="white", label=LABEL[s])
        for s in ["zoltan_unit", "mtk_unit", "mtk_spmm", "gladius_spmm_flat", "gladius_spmm"]
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=5,
        fontsize=8.2,
        frameon=True,
    )
    fig.suptitle(
        "GLADIUS vs. Mt-KaHyPar & Zoltan PHG: Partitioning Time & Exact SpMM km1",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    add_footer(
        fig,
        "All km1 values are exact SpMM remote column fetches (without self-pins). "
        "Note: GLADIUS auto β=4 trades ~2–3% total km1 for −9% to −13% node_km1 and −10% to −20% max_s_inter (see multinode_k16_topo.png).",
        y=0.015,
    )
    save_fig(fig, "solver_summary_k4_k16", save_png=True, save_svg=False, dpi=220)
    plt.close(fig)


def main():
    apply_theme()
    spmm, topo = load_rows()
    plot_spmm_k4(spmm)
    plot_multinode_k16_topo(topo)
    plot_part_time_vs_speed(spmm)
    plot_solver_summary(spmm, topo)


if __name__ == "__main__":
    main()
