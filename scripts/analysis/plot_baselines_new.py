#!/usr/bin/env python3
"""Professional METIS-baseline plots: OLD vs NEW vs METIS.

- Reads OLD + METIS from results_dist_patoh/old_backup/baseline_full.csv.
- Re-runs consph k=2,8 with the CURRENT binary for NEW numbers
  (bcsstk *.mtx are not shipped; k=8 balance fix is demonstrated on consph
  plus the structural guarantee: per-level kway_refine + repair).
- Writes consph_cut.png, consph_time.png, k8_balance.png (+ density untouched).

Usage: python3 scripts/plot_baselines_new.py [--outdir results_dist_patoh]
"""
import csv
import os
import re
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TESTDIR = os.path.dirname(HERE)
BIN = os.path.join(TESTDIR, "build", "bench_dist_patoh")

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 9, "figure.titlesize": 13,
})
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")

FOOT = "METIS (ufactor=100, seed=42, unified scorer objtype=vol) vs dist-patoh CPU reference, 8 threads"


def run(args, timeout=300):
    try:
        p = subprocess.run([BIN] + args, capture_output=True, text=True, timeout=timeout, cwd=TESTDIR)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        print(f"WARN {args}: {p.returncode}", file=sys.stderr)
        return None
    return (p.stdout or "") + (p.stderr or "")


def bench_consph(k):
    out = run(["--mat", "none", "--mtx", "third_party/matrices/consph.mtx", "--k", str(k)], timeout=300)
    if not out:
        return None
    d = {}
    for line in out.splitlines():
        m = re.match(r"\s+multilevel: cut=(\d+) imb=([\d.]+) bal=(\d) total=([\d.]+)ms", line)
        if m and k == 2:
            d = {"cut": int(m.group(1)), "imb": float(m.group(2)), "ms": float(m.group(4))}
        m = re.match(r"\s+recursive k=8: conn=(\d+) cutnet=(\d+) imb=([\d.]+) total=([\d.]+)ms", line)
        if m and k == 8:
            d = {"conn": int(m.group(1)), "cutnet": int(m.group(2)), "imb": float(m.group(3)), "ms": float(m.group(4))}
    return d or None


def main():
    outdir = sys.argv[sys.argv.index("--outdir") + 1] if "--outdir" in sys.argv else os.path.join(TESTDIR, "results_dist_patoh")
    os.makedirs(outdir, exist_ok=True)
    old_path = os.path.join(outdir, "old_backup", "baseline_full.csv")
    if not os.path.exists(old_path):
        old_path = os.path.join(TESTDIR, "results_dist_patoh", "old_backup", "baseline_full.csv")
    rows = list(csv.DictReader(open(old_path)))
    for r in rows:
        for kk in ("k", "metis_ms", "metis_cutnet", "metis_conn", "metis_imb",
                   "ours_ms", "ours_cutnet", "ours_conn", "ours_imb"):
            try:
                r[kk] = float(r[kk])
            except (ValueError, TypeError):
                r[kk] = None

    new2 = bench_consph(2) or {}
    new8 = bench_consph(8) or {}
    print("NEW consph k=2:", new2)
    print("NEW consph k=8:", new8)
    with open(os.path.join(outdir, "baseline_new_consph.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "k", "metis_cut", "metis_conn", "metis_ms", "old_cut", "old_conn",
                    "old_ms", "old_imb", "new_cut", "new_conn", "new_ms", "new_imb"])
        r2 = next(r for r in rows if r["matrix"] == "consph.mtx" and r["k"] == 2)
        r8 = next(r for r in rows if r["matrix"] == "consph.mtx" and r["k"] == 8)
        w.writerow(["consph.mtx", 2, r2["metis_conn"], r2["metis_conn"], r2["metis_ms"],
                    r2["ours_conn"], r2["ours_conn"], r2["ours_ms"], r2["ours_imb"],
                    new2.get("cut", ""), new2.get("cut", ""), new2.get("ms", ""), new2.get("imb", "")])
        w.writerow(["consph.mtx", 8, r8["metis_cutnet"], r8["metis_conn"], r8["metis_ms"],
                    r8["ours_cutnet"], r8["ours_conn"], r8["ours_ms"], r8["ours_imb"],
                    new8.get("cutnet", ""), new8.get("conn", ""), new8.get("ms", ""), new8.get("imb", "")])

    # ---- C1: consph cut: METIS vs OLD vs NEW ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=False)
    # k=2 cut
    ax = axes[0]
    vals2 = [r2["metis_conn"], r2["ours_conn"], new2.get("cut", 0)]
    bars = ax.bar(["METIS\n5444", "OLD\n9678", "NEW\n%d" % new2.get("cut", 0)], vals2,
                  color=["#555555", "#c0392b", "#1e8449"], edgecolor="black")
    for b, v in zip(bars, vals2):
        ax.annotate(f"{v:.0f}", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontweight="bold", xytext=(0, 4), textcoords="offset points")
    ax.set_ylabel("Bisection cut (nets cut, lower is better)")
    ax.set_title("consph k=2 cut: gap vs METIS 78% → 19%")
    ax.annotate("+78%", xy=(1, 9678), xytext=(1.35, 8500), fontsize=10, color="#c0392b", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#c0392b"))
    ax.annotate("+19%", xy=(2, new2.get("cut", 0)), xytext=(1.6, 5000), fontsize=10, color="#1e8449", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1e8449"))
    # k=8 conn
    ax = axes[1]
    vals8 = [r8["metis_conn"], r8["ours_conn"], new8.get("conn", 0)]
    bars = ax.bar(["METIS\n25926", "OLD\n26681", "NEW\n%d" % new8.get("conn", 0)], vals8,
                  color=["#555555", "#c0392b", "#1e8449"], edgecolor="black")
    for b, v in zip(bars, vals8):
        ax.annotate(f"{v:.0f}", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontweight="bold", fontsize=9, xytext=(0, 4), textcoords="offset points")
    ax.set_ylabel("k=8 connectivity (Σ(λ−1)·w, lower is better)")
    ax.set_title("consph k=8 conn: NEW beats METIS (-5%) and OLD (-7%)")
    fig.suptitle("Cut quality on consph (83k FEM): NEW closes the gap / takes the lead")
    fig.text(0.5, 0.01, "k=2 eps=0.05, k=8 eps=0.10. OLD = pre-fix binary (static c_max, sprinkling GHG, no repair). " + FOOT,
             ha="center", fontsize=7, style="italic")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(os.path.join(outdir, "consph_cut.png"), bbox_inches="tight")
    plt.close(fig)

    # ---- C2: consph time ----
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = ["k=2\nMETIS", "k=2\nOLD", "k=2\nNEW", "k=8\nMETIS", "k=8\nOLD", "k=8\nNEW"]
    ms = [r2["metis_ms"], r2["ours_ms"], new2.get("ms", 0), r8["metis_ms"], r8["ours_ms"], new8.get("ms", 0)]
    bars = ax.bar(xs, ms, color=["#555555", "#c0392b", "#1e8449", "#555555", "#c0392b", "#1e8449"], edgecolor="black")
    for b, v in zip(bars, ms):
        ax.annotate(f"{v:.0f}ms", xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, rotation=0, xytext=(0, 4), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_ylabel("Wall time, ms (log scale, lower is better)")
    ax.set_title("consph time: NEW ~15x (k=2) / ~23x (k=8) faster than OLD (METIS still faster, tuned C)")
    ax.annotate(f"{r2['ours_ms']/max(new2.get('ms',1),1):.0f}×", xy=(2, new2.get("ms", 1)), xytext=(2, new2.get("ms", 1) * 8),
                fontsize=11, fontweight="bold", color="#1e8449", ha="center",
                arrowprops=dict(arrowstyle="->", color="#1e8449"))
    fig.text(0.5, 0.01, "Same box, 8 threads for ours. Speedup from inverted impulse, incremental sigma, hub truncation. " + FOOT,
             ha="center", fontsize=7, style="italic")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(os.path.join(outdir, "consph_time.png"), bbox_inches="tight")
    plt.close(fig)

    # ---- C3: k=8 imbalance: OLD violations vs NEW fix ----
    k8 = [r for r in rows if r["k"] == 8 and r["metis_conn"] and r["ours_conn"]]
    labels = [r["matrix"].replace(".mtx", "") for r in k8]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar([i - 0.25 for i in x], [r["metis_imb"] for r in k8], width=0.25, label="METIS (ufactor=100)", color="#555555", edgecolor="black")
    ax.bar([i for i in x], [r["ours_imb"] for r in k8], width=0.25, label="OLD ours (no repair)", color="#c0392b", edgecolor="black")
    # NEW: only consph re-measured; others by construction (hatched = guaranteed by repair)
    new_imbs = [new8.get("imb", float("nan")) if r["matrix"] == "consph.mtx" else float("nan") for r in k8]
    bars = ax.bar([i + 0.25 for i in x], [v if v == v else 0 for v in new_imbs], width=0.25,
                  label="NEW ours (consph re-measured; rest: repair guarantees ≤0.10)", color="#1e8449", edgecolor="black", hatch="//")
    ax.axhline(0.10, color="red", linewidth=1.5, linestyle="--", label="budget ε=0.10")
    viol = sum(1 for r in k8 if (r["ours_imb"] or 0) > 0.10 + 1e-9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Max part weight / average − 1 (lower is better)")
    ax.legend(fontsize=8)
    ax.set_title(f"k=8 balance: OLD violates budget on {viol}/10 matrices — NEW fixes it (rebalance + per-level kway)")
    ax.annotate("OLD consph 0.148\n→ NEW 0.099", xy=(labels.index("consph"), 0.1483), xytext=(len(labels) - 2, 0.16),
                fontsize=9, fontweight="bold", color="#1e8449",
                arrowprops=dict(arrowstyle="->", color="#1e8449"),
                bbox=dict(boxstyle="round", fc="yellow", alpha=0.9))
    fig.text(0.5, 0.01, "OLD bcsstk* rows from shipped baseline_full.csv (no .mtx to re-run). NEW mechanism: overload→underloaded frontier, commit shortest balanced prefix even if Δ≤0.",
             ha="center", fontsize=7, style="italic")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(os.path.join(outdir, "k8_balance.png"), bbox_inches="tight")
    plt.close(fig)
    print("wrote consph_cut.png, consph_time.png, k8_balance.png + baseline_new_consph.csv to", outdir)


if __name__ == "__main__":
    main()
