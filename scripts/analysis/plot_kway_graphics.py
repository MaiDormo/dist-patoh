#!/usr/bin/env python3
"""Quality-focused multi-way plots (k=4 and k=8).

Reads the same CSVs that the benchmark scripts write:
  results_baselines_vs_dist_patoh.csv  (k=2)
  results_kway_k4.csv                  (k=4)
  results_kway_k8.csv                  (k=8)

Figures
  fig5_k4_quality_comparison.png  absolute cut at k=4
  fig6_kway_scaling_curve.png     cut vs k for torso1 and cant
  fig7_k4_quality_summary.png     geometric-mean ratio to best baseline at k=4

Runtime is intentionally not plotted: the GPU timings are emulated and only
meaningful on the real HPC centre.
"""

import csv
import math
import os

os.environ["MPLCONFIGDIR"] = "/tmp"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TESTDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(TESTDIR, "results_full_comparison")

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

TOOLS = [
    ("PaToH (serial)", "patoh", "#7f7f7f", "s"),
    ("KaHyPar (serial)", "kahypar", "#00a6a6", "P"),
    ("Mt-KaHyPar (parallel)", "mtkahypar", "#2ca02c", "^"),
    ("METIS (volume)", "metis", "#1f77b4", "D"),
    ("Zoltan PHG (dist-MPI)", "zoltan", "#9467bd", "v"),
    ("Parkway (dist-MPI)", "parkway", "#8c564b", "h"),
    ("Dist-GPU v3 (ours)", "v3", "#d62728", "*"),
]
BASELINES = ["patoh", "kahypar", "mtkahypar", "metis", "zoltan", "parkway"]


def load_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def get(row, prefix, field="cut"):
    try:
        v = float(row.get(f"{prefix}_{field}", ""))
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def best_baseline(row):
    vals = [get(row, t) for t in BASELINES]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


def plot_k4_quality(rows, outdir):
    labels = [r["matrix"] for r in rows]
    x = np.arange(len(labels))
    width = 0.8 / len(TOOLS)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, (label, prefix, colour, _) in enumerate(TOOLS):
        vals = [get(r, prefix) or np.nan for r in rows]
        ax.bar(x + (i - (len(TOOLS) - 1) / 2) * width, vals, width,
               label=label, color=colour,
               alpha=0.95 if prefix == "v3" else 0.85)

    ax.set_ylabel("Connectivity cut  $\\sum_e (\\lambda_e-1)$   (lower is better)")
    ax.set_title("Multi-way partitioning quality at $k=4$ ($\\varepsilon=0.05$)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_yscale("log")
    ax.legend(frameon=True, facecolor="white", ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(outdir, "fig5_k4_quality_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")


def collect_scaling(name, k2_rows, k4_rows, k8_rows):
    sources = {2: k2_rows, 4: k4_rows, 8: k8_rows}
    out = {}
    for _, prefix, *_ in TOOLS:
        pts = []
        for k, rows in sources.items():
            row = next((r for r in rows if r["matrix"] == name), None)
            if row is not None:
                v = get(row, prefix)
                if v is not None:
                    pts.append((k, v))
        if pts:
            out[prefix] = pts
    return out


def plot_kway_scaling(k2_rows, k4_rows, k8_rows, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, name, title in zip(
            axes, ["torso1", "cant"],
            ["torso1 (116k vertices)", "cant (62k vertices)"]):
        data = collect_scaling(name, k2_rows, k4_rows, k8_rows)
        for label, prefix, colour, marker in TOOLS:
            if prefix not in data:
                continue
            pts = data[prefix]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker=marker, color=colour,
                    lw=2.5 if prefix == "v3" else 1.8,
                    markersize=10 if prefix == "v3" else 7,
                    label=label)
        ax.set_xlabel("Number of partitions $k$")
        ax.set_ylabel("Connectivity cut (lower is better)")
        ax.set_title(f"Cut scaling on {title}")
        ax.set_xticks([2, 4, 8])
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    path = os.path.join(outdir, "fig6_kway_scaling_curve.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")


def plot_k4_summary(rows, outdir):
    ratios = {t: [] for _, t, *_ in TOOLS}
    wins = {t: 0 for _, t, *_ in TOOLS}
    for r in rows:
        best = best_baseline(r)
        if not best:
            continue
        vals = {t: get(r, t) for _, t, *_ in TOOLS}
        vals = {t: v for t, v in vals.items() if v is not None}
        if not vals:
            continue
        wins[min(vals, key=vals.get)] += 1
        for t, v in vals.items():
            ratios[t].append(v / best)

    labels, means, ns, colours = [], [], [], []
    for label, prefix, colour, _ in TOOLS:
        if not ratios[prefix]:
            continue
        gm = math.exp(sum(math.log(v) for v in ratios[prefix])
                      / len(ratios[prefix]))
        labels.append(label)
        means.append(gm)
        ns.append(len(ratios[prefix]))
        colours.append(colour)

    order = np.argsort(means)
    labels = [labels[i] for i in order]
    means = [means[i] for i in order]
    ns = [ns[i] for i in order]
    colours = [colours[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(labels, means, color=colours, alpha=0.9)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Geometric mean of (cut / best baseline cut)   lower is better")
    ax.set_title("Overall quality summary at $k=4$")
    ax.invert_yaxis()
    for bar, gm, n in zip(bars, means, ns):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{gm:.2f}x  (n={n})", va="center", fontsize=9)
    ax.set_xlim(0, max(means) * 1.25)
    fig.tight_layout()
    path = os.path.join(outdir, "fig7_k4_quality_summary.png")
    plt.savefig(path)
    plt.close()
    print(f"Generated {path}")
    print("  k=4 wins:", {label: wins[p] for label, p, *_ in TOOLS})


def main():
    k2 = load_rows(os.path.join(OUTDIR, "results_baselines_vs_dist_patoh.csv"))
    k4 = load_rows(os.path.join(OUTDIR, "results_kway_k4.csv"))
    k8 = load_rows(os.path.join(OUTDIR, "results_kway_k8.csv"))
    plot_k4_quality(k4, OUTDIR)
    plot_kway_scaling(k2, k4, k8, OUTDIR)
    plot_k4_summary(k4, OUTDIR)


if __name__ == "__main__":
    main()
