#!/usr/bin/env python3
"""Generate the Speed vs. Quality Pareto Frontier figure for GLADIUS.

Uses verified 4x H200 NVL adaptive measurements (commit 562e4b4, 2026-12-28)
and archived 32-core CPU baselines (2026-12-12, seed=1, eps=0.05, load excluded).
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

C_NAVY = "#1d4ed8"
C_GREEN = "#15803d"
C_SKY = "#0284c7"
C_PURPLE = "#7c3aed"
C_FRONTIER = "#0f172a"

# (name, gpu_t, gpu_q, z_t, z_q, d_t, d_q, q_t, q_q)
# Commit 562e4b4 (4x H200 NVL, adaptive, np=4) vs 32-core CPU archive (2026-12-12).
# k > 2 uses km1 (Zoltan does not report km1 and OOMs/skipped on billion-pin).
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

SOLVERS_ALL = [
    ("GLADIUS (4× H200)",     1, 2, C_NAVY,   "o"),
    ("Zoltan (32r)",          3, 4, C_GREEN,  "^"),
    ("Mt-KaHyPar-D (32c)",    5, 6, C_SKY,    "s"),
    ("Mt-KaHyPar-Q (32c)",    7, 8, C_PURPLE, "D"),
]


def geomean(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def relative_to_best(rows, solvers):
    rel_t = {name: [] for name, *_ in solvers}
    rel_q = {name: [] for name, *_ in solvers}
    used = 0
    for row in rows:
        present = []
        for name, it, iq, _, _ in solvers:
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
    return {name: (geomean(rel_t[name]), geomean(rel_q[name])) for name, *_ in solvers}, used


def pareto_non_dominated(points_dict):
    """Return sorted list of (name, x, y) on the lower-left Pareto frontier."""
    items = sorted([(name, pt[0], pt[1]) for name, pt in points_dict.items()], key=lambda p: (p[1], p[2]))
    frontier = []
    best_y = float("inf")
    for name, x, y in items:
        if y < best_y - 1e-12:
            frontier.append((name, x, y))
            best_y = y
    return frontier


def per_graph_pareto_counts():
    counts = {name: [0, 0, 0] for name, *_ in SOLVERS_ALL}  # [on_frontier, total_present, sole_winner]
    for row in ROWS:
        pts = {}
        for name, it, iq, _, _ in SOLVERS_ALL:
            if row[it] is not None and row[iq] is not None:
                pts[name] = (row[it], row[iq])
                counts[name][1] += 1
        front = pareto_non_dominated(pts)
        for name, _, _ in front:
            counts[name][0] += 1
            if len(front) == 1:
                counts[name][2] += 1
    return counts


def draw_panel(ax, solvers, title, xlim, ylim, label_cfg, dom_label, dom_pos, show_counts=False):
    points, n_used = relative_to_best(ROWS, solvers)
    frontier = pareto_non_dominated(points)
    frontier_names = {name for name, _, _ in frontier}

    print(f"{title} (n={n_used}):")
    for name, (x, y) in points.items():
        tag = "PARETO" if name in frontier_names else "dominated"
        print(f"  {name:20s}  time={x:.3f}x  quality={y:.3f}x  [{tag}]")

    ax.set_xscale("log", base=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    # Build step-function Pareto frontier from top edge -> frontier points -> right edge
    step_x = [frontier[0][1]]
    step_y = [ylim[1]]
    for i, (_, fx, fy) in enumerate(frontier):
        step_x.append(fx)
        step_y.append(fy)
        if i + 1 < len(frontier):
            step_x.append(frontier[i + 1][1])
            step_y.append(fy)
    step_x.append(xlim[1])
    step_y.append(frontier[-1][2])

    # Shade dominated region (upper-right of Pareto frontier)
    poly_x = step_x + [xlim[1], frontier[0][1]]
    poly_y = step_y + [ylim[1], ylim[1]]
    ax.fill(poly_x, poly_y, color="#e2e8f0", alpha=0.45, zorder=1, label="_nolegend_")

    # Draw Pareto frontier step curve
    ax.plot(step_x, step_y, color=C_FRONTIER, linestyle="--", linewidth=1.5, alpha=0.82, zorder=2)

    # Label dominated region
    ax.text(dom_pos[0], dom_pos[1], dom_label, fontsize=8.6, fontstyle="italic",
            color="#475569", ha="center", va="center", zorder=2)

    # Plot points
    for name, _, _, color, marker in solvers:
        x, y = points[name]
        is_opt = name in frontier_names
        if is_opt:
            ax.scatter([x], [y], s=185, facecolors="none", edgecolors=color,
                       linewidths=1.8, alpha=0.55, zorder=3)
            ax.scatter([x], [y], s=78, color=color, marker=marker, zorder=4,
                       linewidths=0.9, edgecolors="white")
        else:
            ax.scatter([x], [y], s=66, color=color, marker=marker, alpha=0.88, zorder=4,
                       linewidths=0.8, edgecolors="white")

        dx, dy, ha = label_cfg[name]
        short = name.split(" (")[0]
        t_str = f"{x:.2f}×" if x < 10 else f"{x:.1f}×"
        q_str = f"{y:.2f}×"
        badge = " ★" if is_opt else ""
        lbl = f"{short}{badge}\n({t_str} time, {q_str} cut)"
        need_leader = abs(dy) >= 24
        ax.annotate(
            lbl, (x, y), textcoords="offset points", xytext=(dx, dy),
            ha=ha, va="center",
            fontsize=8.3, fontweight="bold" if is_opt else "normal",
            color=color, zorder=5,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.55) if need_leader else None,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="none", alpha=0.88),
        )

    # Corner "Better" guide
    ax.annotate(
        "Better\n(faster & lower cut)",
        xy=(xlim[0] * 1.07, ylim[0] + 0.006),
        xytext=(xlim[0] * 1.48, ylim[0] + 0.036),
        fontsize=7.8, color="#334155", ha="left", va="bottom",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.1),
        zorder=5,
    )

    if show_counts:
        counts = per_graph_pareto_counts()
        lines = ["Per-graph Pareto frontier (9 graphs):"]
        for name, *_ in SOLVERS_ALL:
            on_f, tot, sole = counts[name]
            short = name.split(" (")[0]
            extra = f" ({sole}× sole winner)" if sole > 0 else ""
            lines.append(f"  {short:<13s} {on_f}/{tot}{extra}")
        ax.text(
            0.97, 0.05, "\n".join(lines),
            transform=ax.transAxes, ha="right", va="bottom", multialignment="left",
            fontsize=7.7, family="monospace", color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.95),
            zorder=6,
        )

    ax.set_xlabel("Relative Runtime to Best (log₂ scale, lower is faster)")
    ax.set_ylabel("Relative Cut / km1 to Best (lower is better)")
    ax.set_title(title, loc="left", pad=8)
    ax.grid(which="major", zorder=0)
    ax.tick_params(which="minor", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.5))

    three = [s for s in SOLVERS_ALL if "Zoltan" not in s[0]]

    draw_panel(
        ax1,
        SOLVERS_ALL,
        "A.  Five Common k = 2 Graphs (All 4 Solvers)",
        xlim=(0.78, 28.0),
        ylim=(0.985, 1.385),
        label_cfg={
            "GLADIUS (4× H200)":   (10,  46, "left"),
            "Zoltan (32r)":        (12,   4, "left"),
            "Mt-KaHyPar-D (32c)":  (12,   6, "left"),
            "Mt-KaHyPar-Q (32c)":  (-12, 18, "right"),
        },
        dom_label="Dominated region",
        dom_pos=(10.5, 1.24),
        show_counts=False,
    )

    draw_panel(
        ax2,
        three,
        "B.  All 9 Graphs incl. Billion-Pin & High-k",
        xlim=(0.78, 34.0),
        ylim=(0.985, 1.285),
        label_cfg={
            "GLADIUS (4× H200)":   (12,  16, "left"),
            "Mt-KaHyPar-D (32c)":  (12,   6, "left"),
            "Mt-KaHyPar-Q (32c)":  (-12, 18, "right"),
        },
        dom_label="Dominated by GLADIUS",
        dom_pos=(11.5, 1.185),
        show_counts=True,
    )

    handles = [
        plt.Line2D([0], [0], marker=marker, color="none", markerfacecolor=color,
                   markeredgecolor="white", markersize=8.5, label=name)
        for name, _, _, color, marker in SOLVERS_ALL
    ] + [
        plt.Line2D([0], [0], color=C_FRONTIER, linestyle="--", linewidth=1.5, label="Pareto frontier (★ = non-dominated)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=5, frameon=False,
        fontsize=8.6, bbox_to_anchor=(0.5, 0.045), handletextpad=0.45, columnspacing=1.2,
    )
    fig.suptitle(
        "GLADIUS Speed vs. Cut Quality Pareto Frontier (4× H200 NVL vs. 32-Core CPU)",
        fontsize=12.6, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.008,
        "Commit 562e4b4 vs. 32-core CPU archive, seed 1, ε = 0.05, load excluded.  "
        "Geomean of per-graph ratios to best runtime and best cut (km1 for k > 2).  "
        "Zoltan omitted from Panel B (no km1; OOM/skipped on billion-pin).",
        ha="center", fontsize=8.0, color="#64748b",
    )
    fig.tight_layout(rect=[0, 0.095, 1, 0.945])

    png_path = os.path.join(OUT_DIR, "pareto_frontier.png")
    fig.savefig(png_path, dpi=220)
    print("Wrote", png_path)
    if os.path.isdir(SVG_DIR):
        svg_path = os.path.join(SVG_DIR, "pareto_frontier.svg")
        fig.savefig(svg_path)
        print("Wrote", svg_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
