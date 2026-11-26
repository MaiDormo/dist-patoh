#!/usr/bin/env python3
"""Quality-focused baseline plots for Dist-GPU-PaToH.

The comparison is deliberately about solution quality (connectivity cut), not
wall-clock time: the GPU timings are emulated and only become meaningful on
the real HPC centre.  Runtime columns stay in the CSV for reproducibility, but
the default figures do not use them.

Generated figures
-----------------
  fig1_cut_comparison.png   absolute connectivity cut per instance
  fig2_cut_ratio.png        cut relative to the best classical baseline
  fig3_quality_summary.png  geometric-mean ratio + number of wins
  fig4_v3_hardware_locality.png  v3 locality / slack statistics

Optional (``--with-runtime``)
  fig2b_runtime_comparison.png
  fig3b_pareto_quality_vs_time.png
"""

import argparse
import csv
import math
import os
import sys

os.environ["MPLCONFIGDIR"] = "/tmp"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TESTDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(TESTDIR, "results_full_comparison")
CSV_PATH = os.path.join(OUTDIR, "results_baselines_vs_dist_patoh.csv")

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "figure.titlesize": 14,
})
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass

# (label, csv prefix, colour)
TOOLS = [
    ("PaToH (serial)", "patoh", "#7f7f7f"),
    ("KaHyPar (serial)", "kahypar", "#00a6a6"),
    ("Mt-KaHyPar (parallel)", "mtkahypar", "#2ca02c"),
    ("METIS (volume)", "metis", "#1f77b4"),
    ("Zoltan PHG (dist-MPI)", "zoltan", "#9467bd"),
    ("Parkway (dist-MPI)", "parkway", "#8c564b"),
    ("Dist-GPU v1 (LSH)", "v1", "#ff7f0e"),
    ("Dist-GPU v3 (ours)", "v3", "#d62728"),
]
BASELINES = ["patoh", "kahypar", "mtkahypar", "metis", "zoltan", "parkway"]
OURS = ["v1", "v3"]


def load_data(path):
    if not os.path.exists(path):
        print(f"Error: CSV file not found at {path}")
        sys.exit(1)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def value(row, prefix, field="cut"):
    raw = row.get(f"{prefix}_{field}", "")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def best_baseline(row):
    vals = [value(row, t) for t in BASELINES]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def plot_cut_comparison(rows, outdir):
    labels = [r["matrix"] for r in rows]
    x = np.arange(len(labels))
    width = 0.8 / len(TOOLS)

    fig, ax = plt.subplots(figsize=(16, 6))
    for i, (label, prefix, colour) in enumerate(TOOLS):
        vals = [value(r, prefix) or np.nan for r in rows]
        ax.bar(x + (i - (len(TOOLS) - 1) / 2) * width, vals, width,
               label=label, color=colour,
               alpha=0.95 if prefix in OURS else 0.85,
               zorder=3 if prefix in OURS else 2)

    ax.set_ylabel("Connectivity cut  $\\sum_e (\\lambda_e-1)$   (lower is better)")
    ax.set_title("Partitioning quality at $k=2$ ($\\varepsilon=0.05$)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontweight="bold")
    ax.set_yscale("log")
    ax.legend(frameon=True, facecolor="white", ncol=4, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(outdir, "fig1_cut_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")


def plot_cut_ratio(rows, outdir):
    """Cut normalised by the best classical baseline on each instance."""
    labels, series = [], {t: [] for t in BASELINES + OURS}
    for r in rows:
        best = best_baseline(r)
        if not best:
            continue
        labels.append(r["matrix"])
        for t in BASELINES + OURS:
            v = value(r, t)
            series[t].append(v / best if v else np.nan)

    x = np.arange(len(labels))
    width = 0.8 / len(TOOLS)
    fig, ax = plt.subplots(figsize=(16, 6))
    for i, (label, prefix, colour) in enumerate(TOOLS):
        if prefix not in series:
            continue
        ax.bar(x + (i - (len(TOOLS) - 1) / 2) * width, series[prefix], width,
               label=label, color=colour,
               alpha=0.95 if prefix in OURS else 0.85,
               zorder=3 if prefix in OURS else 2)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0,
               label="best classical baseline", zorder=4)
    ax.set_ylabel("Cut / best baseline cut  (1.0 = best baseline)")
    ax.set_title("Quality gap to the best classical partitioner per instance ($k=2$)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontweight="bold")
    ax.set_yscale("log")
    ax.legend(frameon=True, facecolor="white", ncol=4, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(outdir, "fig2_cut_ratio.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")


def plot_quality_summary(rows, outdir):
    """Geometric-mean ratio to the best baseline and number of wins."""
    ratios = {t: [] for t in BASELINES + OURS}
    wins = {t: 0 for t in BASELINES + OURS}
    for r in rows:
        best = best_baseline(r)
        if not best:
            continue
        all_vals = {t: value(r, t) for t in BASELINES + OURS}
        all_vals = {t: v for t, v in all_vals.items() if v is not None}
        if not all_vals:
            continue
        winner = min(all_vals, key=all_vals.get)
        wins[winner] += 1
        for t, v in all_vals.items():
            ratios[t].append(v / best)

    labels, means, ns, colours = [], [], [], []
    for label, prefix, colour in TOOLS:
        if not ratios[prefix]:
            continue
        gm = math.exp(sum(math.log(v) for v in ratios[prefix]) / len(ratios[prefix]))
        labels.append(label)
        means.append(gm)
        ns.append(len(ratios[prefix]))
        colours.append(colour)

    order = np.argsort(means)
    labels = [labels[i] for i in order]
    means = [means[i] for i in order]
    ns = [ns[i] for i in order]
    colours = [colours[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(labels, means, color=colours, alpha=0.9)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Geometric mean of (cut / best baseline cut)   lower is better")
    ax.set_title("Overall quality summary at $k=2$")
    ax.invert_yaxis()
    for bar, gm, n in zip(bars, means, ns):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{gm:.2f}x  (n={n})", va="center", fontsize=9)
    ax.set_xlim(0, max(means) * 1.25)
    fig.tight_layout()
    path = os.path.join(outdir, "fig3_quality_summary.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")
    print("  wins:", {label: wins[p] for label, p, _ in TOOLS})


def plot_v3_hardware_locality(rows, outdir):
    labels = [r["matrix"] for r in rows]
    x = np.arange(len(labels))

    intra_node = [float(r["v3_intra_node_pct"]) for r in rows]
    slack_saved = [float(r["v3_slack_saved_pct"]) for r in rows]
    nvlink_bytes = [float(r["v3_nvlink_B"]) for r in rows]
    fabric_bytes = [float(r["v3_fabric_B"]) for r in rows]
    nvlink_shares = [(100.0 * nv / (nv + fb)) if (nv + fb) > 0 else 100.0
                     for nv, fb in zip(nvlink_bytes, fabric_bytes)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))

    width = 0.35
    ax1.bar(x - width / 2, intra_node, width,
            label="Intra-node merges (%)", color="#1f77b4", alpha=0.9)
    ax1.bar(x + width / 2, nvlink_shares, width,
            label="NVLink traffic share (%)", color="#2ca02c", alpha=0.9)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Hardware locality in v3 (NVLink dominated)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.axhline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax1.legend(loc="lower left", frameon=True, facecolor="white")

    ax2.bar(x, slack_saved, width=0.5, color="#d62728", alpha=0.85)
    ax2.set_ylabel("Mirror updates filtered (%)")
    ax2.set_title("3-state refinement slack filtering")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=35, ha="right", fontweight="bold")
    ax2.set_ylim(0, 100)
    for i, v in enumerate(slack_saved):
        ax2.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=8,
                 fontweight="bold")

    fig.tight_layout()
    path = os.path.join(outdir, "fig4_v3_hardware_locality.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")


def plot_runtime(rows, outdir):
    """Optional: wall-clock comparison (emulated GPU numbers, for reference)."""
    labels = [r["matrix"] for r in rows]
    x = np.arange(len(labels))
    width = 0.15
    runtime_tools = [
        ("PaToH", "patoh", "#7f7f7f"),
        ("KaHyPar", "kahypar", "#00a6a6"),
        ("Mt-KaHyPar", "mtkahypar", "#2ca02c"),
        ("METIS", "metis", "#1f77b4"),
        ("Zoltan PHG", "zoltan", "#9467bd"),
        ("Dist-GPU v3", "v3", "#d62728"),
    ]

    fig, ax = plt.subplots(figsize=(16, 6))
    for i, (label, prefix, colour) in enumerate(runtime_tools):
        vals = [value(r, prefix, "ms") or np.nan for r in rows]
        ax.bar(x + (i - (len(runtime_tools) - 1) / 2) * width, vals, width,
               label=label, color=colour, alpha=0.85)
    ax.set_ylabel("Wall-clock time (ms, log scale)")
    ax.set_title("Runtime (reference only; GPU timings are emulated)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontweight="bold")
    ax.set_yscale("log")
    ax.legend(frameon=True, facecolor="white", loc="upper left")
    fig.tight_layout()
    path = os.path.join(outdir, "fig2b_runtime_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV_PATH)
    ap.add_argument("--with-runtime", action="store_true",
                    help="also emit the wall-clock reference figure")
    args = ap.parse_args()

    rows = load_data(args.csv)
    plot_cut_comparison(rows, OUTDIR)
    plot_cut_ratio(rows, OUTDIR)
    plot_quality_summary(rows, OUTDIR)
    plot_v3_hardware_locality(rows, OUTDIR)
    if args.with_runtime:
        plot_runtime(rows, OUTDIR)
    print("All quality-focused comparison plots generated.")


if __name__ == "__main__":
    main()
