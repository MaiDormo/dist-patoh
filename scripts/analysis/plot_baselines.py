#!/usr/bin/env python3
"""Baseline comparison plots (workstream E): METIS vs ours, RCM density.

Reads baseline_full.csv + density.csv (as produced by run_baseline_table.py
and rcm_density.py). Writes PNGs next to the input CSVs (or --outdir).
Usage: plot_baselines.py <baseline_csv> <density_csv> [--outdir D]
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

bcsv, dcsv = sys.argv[1], sys.argv[2]
outdir = sys.argv[sys.argv.index("--outdir") + 1] \
    if "--outdir" in sys.argv else os.path.dirname(os.path.abspath(bcsv))

rows = list(csv.DictReader(open(bcsv)))
for r in rows:
    for k in ("k", "metis_ms", "metis_cutnet", "metis_conn", "metis_imb",
              "ours_ms", "ours_cutnet", "ours_conn", "ours_imb"):
        try:
            r[k] = float(r[k])
        except (ValueError, TypeError):
            r[k] = None


def short(m):
    return m.replace(".mtx", "")


k2 = [r for r in rows if r["k"] == 2 and r["metis_conn"] and r["ours_conn"]]
k8 = [r for r in rows if r["k"] == 8 and r["metis_conn"] and r["ours_conn"]]

# B1: connectivity ratio ours/METIS
fig, ax = plt.subplots(figsize=(10, 4))
xs = list(range(len(k2)))
ax.bar([x - 0.2 for x in xs], [r["ours_conn"] / r["metis_conn"] for r in k2],
       width=0.4, label="k=2")
xs8 = list(range(len(k8)))
ax.bar([x + 0.2 for x in xs8], [r["ours_conn"] / r["metis_conn"] for r in k8],
       width=0.4, label="k=8")
ax.axhline(1.0, color="k", linewidth=1)
ax.set_xticks(xs)
ax.set_xticklabels([short(r["matrix"]) for r in k2], rotation=20, fontsize=8)
ax.set_ylabel("ours / METIS connectivity (<1 wins)")
ax.legend()
plt.title("Cut quality vs METIS (unified scorer, objtype=vol, seed=42)")
fig.savefig(os.path.join(outdir, "baseline_cut_ratio.png"), dpi=120,
            bbox_inches="tight")
plt.close(fig)

# B2: time ratio (log)
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar([x - 0.2 for x in xs], [r["ours_ms"] / max(r["metis_ms"], 1) for r in k2],
       width=0.4, label="k=2")
ax.bar([x + 0.2 for x in xs8], [r["ours_ms"] / max(r["metis_ms"], 1) for r in k8],
       width=0.4, label="k=8")
ax.set_yscale("log")
ax.set_xticks(xs)
ax.set_xticklabels([short(r["matrix"]) for r in k2], rotation=20, fontsize=8)
ax.set_ylabel("ours / METIS wall time (log)")
ax.legend()
plt.title("Time ratio vs METIS (reference C++ vs tuned C, same box)")
fig.savefig(os.path.join(outdir, "baseline_time_ratio.png"), dpi=120,
            bbox_inches="tight")
plt.close(fig)

# B3: k=8 imbalance (honest: ours violates 0.10 on some inputs)
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar([x - 0.2 for x in xs8], [r["metis_imb"] for r in k8], width=0.4,
       label="METIS (ufactor=100)")
ax.bar([x + 0.2 for x in xs8], [r["ours_imb"] for r in k8], width=0.4,
       label="ours (eps=0.10)")
ax.axhline(0.10, color="r", linewidth=1, linestyle="--", label="target")
ax.set_xticks(xs8)
ax.set_xticklabels([short(r["matrix"]) for r in k8], rotation=20, fontsize=8)
ax.set_ylabel("max part/avg - 1")
ax.legend(fontsize=8)
plt.title("k=8 balance: METIS holds the bound, ours drifts (no global repair)")
fig.savefig(os.path.join(outdir, "baseline_imbalance_k8.png"), dpi=120,
            bbox_inches="tight")
plt.close(fig)

# B4: density curves
drows = list(csv.DictReader(open(dcsv)))
mats = []
for r in drows:
    if r["matrix"] not in mats:
        mats.append(r["matrix"])
fig, axes = plt.subplots(1, len(mats), figsize=(4 * len(mats), 3.5),
                         sharey=True)
if len(mats) == 1:
    axes = [axes]
widths = [8, 16, 32, 64]
for ax, m in zip(axes, mats):
    for order in ("natural", "rcm", "ours"):
        rr = [r for r in drows if r["matrix"] == m and r["order"] == order]
        if rr and rr[0]["d8"] != "na":
            ax.plot(widths, [float(rr[0][f"d{w}"]) for w in widths], "o-",
                    label=order)
    ax.set_xscale("log", base=2)
    ax.set_title(m.replace(".mtx", ""))
    ax.set_xlabel("tile W")
axes[0].set_ylabel("block density")
axes[0].legend(fontsize=8)
plt.suptitle("Tile density: RCM wins on torso1/consph, loses on cant")
fig.savefig(os.path.join(outdir, "density_orders.png"), dpi=120,
            bbox_inches="tight")
plt.close(fig)
print("wrote baseline plots to", outdir)
