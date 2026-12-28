#!/usr/bin/env python3
"""Generate figures for the FRESHPart-lite coarsest solver ablation (2026-12-24).

Reads raw measurements directly from docs/data/freshpart_ab_2026-12-24.jsonl and
matches the palette and typography of plot_readme_figures.py. Writes PNGs to
docs/figures/ and SVG mirrors to typst-doc/figures/ (when present).
"""

import json
import math
import os
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DATA_PATH = os.path.join(REPO_ROOT, "docs", "data", "freshpart_ab_2026-12-24.jsonl")
ADAPTIVE_DATA_PATH = os.path.join(REPO_ROOT, "docs", "data", "fresh_adaptive_ab_2026-12-28.txt")
OUT_DIR = os.path.join(REPO_ROOT, "docs", "figures")
SVG_DIR = os.path.join(REPO_ROOT, "typst-doc", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(fig, stem, **kwargs):
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(png_path, dpi=220, bbox_inches="tight", **kwargs)
    print("Wrote", png_path)
    if os.path.isdir(SVG_DIR):
        svg_path = os.path.join(SVG_DIR, f"{stem}.svg")
        fig.savefig(svg_path, bbox_inches="tight", **kwargs)
        print("Wrote", svg_path)


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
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
C_VIOLET = "#6d28d9"

CFGS = ["4D", "8D", "16D", "32D_64"]
CFG_LABELS = ["4D\n(32 projs)", "8D\n(32 projs\ndefault)", "16D\n(32 projs)", "32D\n(64 projs)"]
CFG_SHORT = ["4D", "8D", "16D", "32D_64"]
BYPASSED = {"sx-stackoverflow", "soc-LiveJournal1"}


def gm(vals):
    return math.exp(sum(math.log(x) for x in vals) / len(vals))


def load_data():
    rows = [json.loads(line) for line in open(DATA_PATH, "r", encoding="utf-8")]
    by_key = {}
    graphs = []
    for r in rows:
        if r["graph"] not in graphs:
            graphs.append(r["graph"])
        if r.get("bench") is not None:
            by_key[(r["graph"], r["seed"], r["cfg"])] = r
    return rows, by_key, graphs


def plot_overview(rows, by_key, graphs):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.28)
    fig.suptitle(
        "FRESHPart-lite Coarsest Solver Ablation & Dimension Sweep  (4× H200 NVL, np=4, eps=0.05)",
        fontsize=13, fontweight="bold", y=0.985,
    )

    # --- Panel A: Winner attribution (8D) ---
    ax = axes[0, 0]
    win_cnt = Counter()
    topk_cnt = [0, 0, 0, 0]
    snames = ["spec", "gggp", "fr1", "fr2"]
    n_solves = 0
    for r in rows:
        if r["cfg"] != "8D":
            continue
        for w in r["wins"]:
            n_solves += 1
            win_cnt[w["win_src"]] += 1
            tk = [int(x) for x in w["topk"].split(",")]
            for i in range(4):
                topk_cnt[i] += tk[i]
    tot_tk = sum(topk_cnt)
    win_pct = [100.0 * win_cnt[s] / n_solves for s in snames]
    tk_pct = [100.0 * topk_cnt[i] / tot_tk for i in range(4)]

    labels_a = [
        "1D Spectral\n(spec)",
        "GGGP\n(greedy)",
        "FRESH Stage 1\n(Base + Geo)",
        "FRESH Stage 2\n(Search FB)",
    ]
    y = np.arange(len(snames))[::-1]
    h = 0.34
    b1 = ax.barh(y + h / 2, win_pct, height=h, color=C_NAVY, label=f"Final winner ({n_solves} solves)")
    b2 = ax.barh(y - h / 2, tk_pct, height=h, color=C_TEAL, alpha=0.88, label=f"K_top slots ({tot_tk} total)")
    for rect, cnt, pct in zip(b1, [win_cnt[s] for s in snames], win_pct):
        ax.text(pct + 1.0, rect.get_y() + rect.get_height() / 2,
                f"{pct:.1f}% ({cnt})", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0f172a")
    for rect, cnt, pct in zip(b2, topk_cnt, tk_pct):
        ax.text(pct + 1.0, rect.get_y() + rect.get_height() / 2,
                f"{pct:.1f}% ({cnt})", va="center", ha="left", fontsize=8.2, color="#334155")
    ax.set_yticks(y)
    ax.set_yticklabels(labels_a, fontsize=9)
    ax.set_xlim(0, 62)
    ax.set_xlabel("Share (%)")
    ax.set_title("A. Coarsest Winner Attribution (8D Default)")
    ax.grid(axis="x", linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5)
    # Callout for combined FRESHPart-lite
    fr_win = win_cnt["fr1"] + win_cnt["fr2"]
    ax.text(
        0.98, 0.42,
        f"FRESHPart-lite combined:\n{fr_win}/{n_solves} wins ({100*fr_win/n_solves:.1f}%)",
        transform=ax.transAxes, ha="right", va="center", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor=C_TEAL, lw=0.9),
    )

    # --- Panel B: ms_init slowdown vs OFF across dimensions ---
    ax = axes[0, 1]
    x = np.arange(len(CFGS))
    init_by_cfg = defaultdict(list)
    active_graphs = [g for g in graphs if g not in BYPASSED]
    for g in active_graphs:
        rs_off = [by_key[(g, s, "OFF")] for s in [1, 2, 3] if (g, s, "OFF") in by_key]
        mu_off = float(np.mean([float(r["bench"]["ms_init"]) for r in rs_off]))
        xs, ys = [], []
        for i, cfg in enumerate(CFGS):
            rs = [by_key[(g, s, cfg)] for s in [1, 2, 3] if (g, s, cfg) in by_key]
            if not rs:
                continue
            mu = float(np.mean([float(r["bench"]["ms_init"]) for r in rs]))
            rat = mu / mu_off
            xs.append(i)
            ys.append(rat)
            init_by_cfg[cfg].append(rat)
        # Highlight top two steepest curves
        if g == "rgg_n_2_22_s0":
            ax.plot(xs, ys, color=C_ROSE, lw=1.6, alpha=0.85, marker="o", ms=4, zorder=3)
            ax.text(xs[-1] + 0.06, ys[-1], "rgg_n_2_22\n(4.20×)", fontsize=7.8, color=C_ROSE, va="center")
        elif g == "delaunay_n23":
            ax.plot(xs, ys, color=C_AMBER, lw=1.5, alpha=0.85, marker="o", ms=4, zorder=3)
            ax.text(xs[-1] + 0.06, ys[-1], "delaunay_n23\n(3.00×)", fontsize=7.8, color=C_AMBER, va="center")
        else:
            ax.plot(xs, ys, color=C_LIGHT, lw=1.0, alpha=0.65, marker=".", ms=4, zorder=2)

    # Also compute geomean over ALL 12 graphs (matching report table)
    all_init_gm = []
    for cfg in CFGS:
        rats = []
        for g in graphs:
            rs_off = [by_key[(g, s, "OFF")] for s in [1, 2, 3] if (g, s, "OFF") in by_key]
            rs = [by_key[(g, s, cfg)] for s in [1, 2, 3] if (g, s, cfg) in by_key]
            if rs_off and rs:
                rats.append(
                    float(np.mean([float(r["bench"]["ms_init"]) for r in rs]))
                    / float(np.mean([float(r["bench"]["ms_init"]) for r in rs_off]))
                )
        all_init_gm.append(gm(rats))

    ax.plot(x, all_init_gm, color=C_NAVY, lw=2.6, marker="o", ms=7, zorder=5, label="Geomean (all benchmarks)")
    ax.axhline(1.0, color=C_SLATE, ls="--", lw=0.9, label="OFF baseline (1.0×)")
    for i, val in enumerate(all_init_gm):
        dy = -0.22 if i == 1 else (0.14 if i != 3 else 0.16)
        ax.text(i, val + dy, f"{val:.2f}×", ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#eff6ff", edgecolor="none", alpha=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(CFG_LABELS, fontsize=8.8)
    ax.set_xlim(-0.25, 3.68)
    ax.set_ylim(0.82, 4.55)
    ax.set_ylabel("ms_init Ratio vs. OFF (lower = faster)")
    ax.set_title("B. Coarsest Solver Time Scaling: O(d²·n) Knee")
    ax.grid(axis="y", linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.3)

    # --- Panel C: Per-run cut delta vs OFF (strip plot) ---
    ax = axes[1, 0]
    rng = np.random.default_rng(42)
    gm_all_list, gm_no_yt_list = [], []
    for i, cfg in enumerate(CFGS):
        deltas = []
        ratios_all, ratios_no_yt = [], []
        yt3_delta = None
        for g in active_graphs:
            for s in [1, 2, 3]:
                if (g, s, "OFF") not in by_key or (g, s, cfg) not in by_key:
                    continue
                c_off = int(by_key[(g, s, "OFF")]["bench"]["cut"])
                c_new = int(by_key[(g, s, cfg)]["bench"]["cut"])
                rat = c_new / c_off
                pct = (rat - 1.0) * 100.0
                ratios_all.append(rat)
                if g == "com-Youtube" and s == 3:
                    yt3_delta = pct
                else:
                    ratios_no_yt.append(rat)
                    deltas.append(pct)
        gm_all_list.append((gm(ratios_all) - 1.0) * 100.0)
        gm_no_yt_list.append((gm(ratios_no_yt) - 1.0) * 100.0)

        jitter = rng.uniform(-0.17, 0.17, size=len(deltas))
        ax.scatter(
            np.full(len(deltas), i) + jitter, deltas,
            s=30, alpha=0.72, color=C_TEAL, edgecolors="#ffffff", linewidths=0.4, zorder=3,
            label="Active runs (excl. YT s=3)" if i == 0 else None,
        )
        if yt3_delta is not None:
            ax.scatter(
                [i], [yt3_delta], s=78, color=C_ROSE, marker="D", edgecolors="#ffffff", linewidths=0.7, zorder=5,
                label="com-Youtube s=3" if i == 0 else None,
            )

    ax.axhline(0.0, color=C_SLATE, ls="--", lw=1.0, zorder=1)
    ax.plot(x, gm_all_list, color=C_NAVY, lw=2.0, marker="s", ms=6, zorder=4, label="Geomean (all active)")
    ax.plot(x, gm_no_yt_list, color=C_AMBER, lw=1.6, ls=":", marker="^", ms=5.5, zorder=4, label="Geomean (excl. YT s=3)")

    # Annotate the rescue clearly
    ax.annotate(
        "missed\n(96,486)",
        xy=(0, 0.0), xytext=(0.18, -15.5),
        fontsize=7.8, color=C_ROSE, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=0.9),
    )
    ax.annotate(
        "com-Youtube s=3 rescued\n(-39.0% to -39.7%, ~58.5k)",
        xy=(1, -39.13), xytext=(2.05, -30.5),
        fontsize=7.9, color=C_ROSE, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff1f2", edgecolor=C_ROSE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=0.9),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(CFG_LABELS, fontsize=8.8)
    ax.set_ylim(-44.5, 11.5)
    ax.set_ylabel("Cut Change vs. OFF (%  |  lower = better)")
    ax.set_title("C. Per-Run Final Cut Delta vs. OFF (27 active runs)")
    ax.grid(axis="y", linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", fontsize=7.6, ncol=1, bbox_to_anchor=(0.99, 0.56))

    # --- Panel D: Pareto tradeoff (ms_init ratio vs cut geomean) ---
    ax = axes[1, 1]
    colors_cfg = [C_AMBER, C_NAVY, C_TEAL, C_ROSE]
    ax.scatter([1.0], [0.0], s=110, color=C_SLATE, marker="o", zorder=4, label="OFF baseline")
    ax.text(1.015, 0.14, "OFF\n(1.00×, 0.00%)", fontsize=8.0, color=C_SLATE, va="bottom", ha="left")
    ax.axhline(0.0, color=C_SLATE, ls="--", lw=0.8, zorder=1)
    ax.axvline(1.0, color=C_SLATE, ls="--", lw=0.8, zorder=1)

    # All-active Pareto line
    ax.plot(all_init_gm, gm_all_list, color="#94a3b8", lw=1.2, ls="-", zorder=2)
    for i, (cfg, rx, cy, ccol) in enumerate(zip(CFGS, all_init_gm, gm_all_list, colors_cfg)):
        sz = 165 if cfg == "8D" else 115
        mk = "*" if cfg == "8D" else "o"
        ax.scatter([rx], [cy], s=sz, color=ccol, marker=mk, edgecolors="#ffffff", linewidths=0.8, zorder=5)
        ax.scatter([rx], [gm_no_yt_list[i]], s=48, facecolors="none", edgecolors=ccol, linewidths=1.3, zorder=4)

    offsets = {
        "4D": (-0.01, -0.46, "center", "top"),
        "8D": (0.0, -0.22, "center", "top"),
        "16D": (0.02, 0.22, "left", "bottom"),
        "32D_64": (-0.02, 0.22, "right", "bottom"),
    }
    for i, cfg in enumerate(CFGS):
        dx, dy, ha, va = offsets[cfg]
        lbl = f"{cfg}\n({all_init_gm[i]:.2f}×, {gm_all_list[i]:+.2f}%)"
        if cfg == "8D":
            lbl = f"8D default (sweet spot)\n({all_init_gm[i]:.2f}×, {gm_all_list[i]:+.2f}%)"
        ax.text(
            all_init_gm[i] + dx, gm_all_list[i] + dy, lbl,
            fontsize=8.0, fontweight="bold" if cfg == "8D" else "normal",
            color=colors_cfg[i], ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#eff6ff", edgecolor=C_NAVY, lw=0.8) if cfg == "8D" else None,
        )

    # Small legend note explaining filled vs hollow markers
    ax.scatter([], [], s=65, color="#334155", label="Filled = all active runs")
    ax.scatter([], [], s=48, facecolors="none", edgecolors="#334155", linewidths=1.2, label="Hollow = excl. YT s=3")
    ax.set_xlim(0.92, 2.04)
    ax.set_ylim(-2.68, 0.65)
    ax.set_xlabel("Geomean ms_init Ratio vs. OFF  (← faster)")
    ax.set_ylabel("Geomean Cut Change vs. OFF (%)  (↓ better)")
    ax.set_title("D. Cost vs. Quality Tradeoff (Lower-Left = Best)")
    ax.grid(True, linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), fontsize=8.0)

    save_fig(fig, "freshpart_ablation")
    plt.close(fig)


def plot_per_graph(rows, by_key, graphs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1.0, 1.18]})
    fig.subplots_adjust(wspace=0.34)
    fig.suptitle(
        "FRESHPart-lite Per-Graph Winner Breakdown & Init-Time Overhead Heatmap",
        fontsize=12.8, fontweight="bold", y=0.985,
    )

    # --- Panel A: Winner breakdown per graph (8D) ---
    snames = ["spec", "gggp", "fr1", "fr2"]
    scols = [C_NAVY, C_SLATE, C_TEAL, C_AMBER]
    slabels = ["spec (1D spectral)", "gggp (greedy)", "fr1 (Stage 1: Geo)", "fr2 (Stage 2: Search)"]
    per_g = {g: Counter() for g in graphs}
    for r in rows:
        if r["cfg"] != "8D":
            continue
        for w in r["wins"]:
            per_g[r["graph"]][w["win_src"]] += 1

    y = np.arange(len(graphs))[::-1]
    left = np.zeros(len(graphs))
    for s, col, lbl in zip(snames, scols, slabels):
        vals = np.array([per_g[g][s] for g in graphs], dtype=float)
        # Normalize to % for active graphs so web-Google_k16 (30 solves) doesn't dwarf 3-solve graphs
        tots = np.array([max(1, sum(per_g[g].values())) for g in graphs], dtype=float)
        pcts = np.where([sum(per_g[g].values()) > 0 for g in graphs], 100.0 * vals / tots, 0.0)
        bars = ax1.barh(y, pcts, left=left, height=0.66, color=col, edgecolor="#ffffff", linewidth=0.6, label=lbl)
        for rect, cnt, pct in zip(bars, vals, pcts):
            if pct >= 5.5:
                ax1.text(
                    rect.get_x() + rect.get_width() / 2,
                    rect.get_y() + rect.get_height() / 2,
                    f"{int(cnt)}", ha="center", va="center", fontsize=8.0, color="#ffffff", fontweight="bold",
                )
        left += pcts

    for idx, g in enumerate(graphs):
        tot = sum(per_g[g].values())
        if tot == 0:
            ax1.text(50, y[idx], "bypassed (guard at device_coarsest_gpu.cu:550)",
                     ha="center", va="center", fontsize=7.6, style="italic", color="#64748b",
                     bbox=dict(boxstyle="round,pad=0.18", facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=0.7))
        else:
            ax1.text(101.5, y[idx], f"n={tot}", va="center", ha="left", fontsize=7.9, color="#475569")

    ax1.set_yticks(y)
    ax1.set_yticklabels(graphs, fontsize=9)
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Share of Coarsest Bisection Winners (%)")
    ax1.set_title("A. 8D Winning Family by Graph")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.46, -0.11), ncol=2, fontsize=8.1)

    # --- Panel B: ms_init ratio heatmap ---
    mat = np.full((len(graphs), len(CFGS)), np.nan)
    for gi, g in enumerate(graphs):
        rs_off = [by_key[(g, s, "OFF")] for s in [1, 2, 3] if (g, s, "OFF") in by_key]
        if not rs_off:
            continue
        mu_off = float(np.mean([float(r["bench"]["ms_init"]) for r in rs_off]))
        for ci, cfg in enumerate(CFGS):
            rs = [by_key[(g, s, cfg)] for s in [1, 2, 3] if (g, s, cfg) in by_key]
            if rs:
                mu = float(np.mean([float(r["bench"]["ms_init"]) for r in rs]))
                mat[gi, ci] = mu / mu_off

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax2.imshow(mat, aspect="auto", cmap=cmap, vmin=0.95, vmax=3.2)
    for gi in range(len(graphs)):
        for ci in range(len(CFGS)):
            val = mat[gi, ci]
            if np.isnan(val):
                ax2.text(ci, gi, "—", ha="center", va="center", fontsize=8.5, color="#94a3b8")
            else:
                txt_col = "#ffffff" if val >= 2.2 else "#0f172a"
                ax2.text(ci, gi, f"{val:.2f}×", ha="center", va="center",
                         fontsize=8.3, fontweight="bold" if ci == 1 or val >= 2.0 else "normal", color=txt_col)

    ax2.set_xticks(np.arange(len(CFGS)))
    ax2.set_xticklabels(CFG_SHORT, fontsize=9)
    ax2.set_yticks(np.arange(len(graphs)))
    ax2.set_yticklabels(graphs, fontsize=9)
    ax2.set_title("B. Mean ms_init Ratio vs. OFF")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("ms_init / OFF", fontsize=9)
    cbar.ax.tick_params(labelsize=8.2)
    ax2.set_xlabel("FRESHPart-lite Config")

    save_fig(fig, "freshpart_per_graph")
    plt.close(fig)


def load_adaptive_data():
    by_key = defaultdict(dict)
    order = []
    cur = None
    with open(ADAPTIVE_DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            m = re.match(r"^\[(\S+)\s+s=(\d+)\s+fresh=(ON|OFF)\]$", line)
            if m:
                cur = (m.group(1), int(m.group(2)), m.group(3))
                continue
            if cur and line.startswith("GPU_BENCH "):
                kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
                glabel, s, mode = cur
                k = int(kv["k"])
                gk = (glabel, k)
                if gk not in order:
                    order.append(gk)
                by_key[(glabel, k, s)][mode] = kv
    return order, by_key


def plot_adaptive_ab():
    if not os.path.exists(ADAPTIVE_DATA_PATH):
        return
    order, by_key = load_adaptive_data()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.48]}
    )
    fig.subplots_adjust(wspace=0.40, top=0.84, bottom=0.14)
    fig.suptitle(
        "FRESHPart-lite Under Adaptive V-Cycles (92 Runs, --vcycles 12, 4× H200 NVL, eps=0.05)",
        fontsize=12.5, fontweight="bold", y=0.97,
    )

    # --- Panel A: Fixed (--vcycles 2) vs Adaptive (--vcycles 12) W/T/L & geomeans ---
    regimes = ["Fixed\n--vcycles 2\n(33 pairs)", "Adaptive\n--vcycles 12\n(46 pairs)"]
    # Counts: ON better, Tie, OFF better
    w_pct = np.array([100.0 * 5 / 33, 100.0 * 6 / 46])
    t_pct = np.array([100.0 * 25 / 33, 100.0 * 29 / 46])
    l_pct = np.array([100.0 * 3 / 33, 100.0 * 11 / 46])
    w_cnt = [5, 6]
    t_cnt = [25, 29]
    l_cnt = [3, 11]

    x = np.arange(len(regimes))
    width = 0.46
    b1 = ax1.bar(x, w_pct, width, color=C_TEAL, label="ON better", zorder=3)
    b2 = ax1.bar(x, t_pct, width, bottom=w_pct, color="#cbd5e1", label="Exact tie", zorder=3)
    b3 = ax1.bar(x, l_pct, width, bottom=w_pct + t_pct, color=C_ROSE, label="OFF better", zorder=3)

    for i in range(len(regimes)):
        ax1.text(x[i], w_pct[i] / 2, f"{w_cnt[i]} ({w_pct[i]:.0f}%)",
                 ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff")
        ax1.text(x[i], w_pct[i] + t_pct[i] / 2, f"{t_cnt[i]} ({t_pct[i]:.0f}%)",
                 ha="center", va="center", fontsize=8.5, fontweight="bold", color="#334155")
        ax1.text(x[i], w_pct[i] + t_pct[i] + l_pct[i] / 2, f"{l_cnt[i]} ({l_pct[i]:.0f}%)",
                 ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff")

    annots = [
        "All: 0.982× (-1.85%)\nNo YT s=3: 1.000×\nms_init: 1.27×",
        "All: 0.996× (-0.45%)\nNo YT s=3: 1.007× (+0.70%)\nms_init: 1.37×",
    ]
    for i, txt in enumerate(annots):
        ax1.text(x[i], 103.5, txt, ha="center", va="bottom", fontsize=7.9, color="#0f172a",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=9)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Share of Paired Runs (%)")
    ax1.set_title("A. Fixed vs. Adaptive V-Cycle Outcome")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=8.2)

    # --- Panel B: Per-graph mean cut/km1 % delta (ON vs OFF) + ms_init ratio ---
    g_labels, pct_deltas, wtl_strs, init_ratios = [], [], [], []
    for glabel, k in order:
        seeds = sorted(s for (g, kk, s) in by_key if g == glabel and kk == k)
        obj_key = "km1" if k > 2 else "cut"
        on_o = [float(by_key[(glabel, k, s)]["ON"][obj_key]) for s in seeds]
        off_o = [float(by_key[(glabel, k, s)]["OFF"][obj_key]) for s in seeds]
        on_i = [float(by_key[(glabel, k, s)]["ON"]["ms_init"]) for s in seeds]
        off_i = [float(by_key[(glabel, k, s)]["OFF"]["ms_init"]) for s in seeds]
        w = sum(1 for a, b in zip(on_o, off_o) if a < b)
        t = sum(1 for a, b in zip(on_o, off_o) if a == b)
        l = sum(1 for a, b in zip(on_o, off_o) if a > b)
        g_labels.append(glabel.replace("_k2", " (k=2)").replace("_k16", " (k=16)"))
        pct_deltas.append(100.0 * (np.mean(on_o) / np.mean(off_o) - 1.0))
        wtl_strs.append(f"{w}/{t}/{l}")
        init_ratios.append(np.mean(on_i) / np.mean(off_i))

    y = np.arange(len(g_labels))
    cols = [C_TEAL if d < -0.005 else (C_ROSE if d > 0.005 else C_SLATE) for d in pct_deltas]
    ax2.barh(y, pct_deltas, height=0.62, color=cols, alpha=0.9, zorder=3)
    ax2.axvline(0.0, color="#334155", linewidth=1.0, zorder=4)

    for yi, d, wtl, ir in zip(y, pct_deltas, wtl_strs, init_ratios):
        lbl = f"{d:+.2f}%  [{wtl}]  init {ir:.2f}×"
        ax2.text(max(d, 0.0) + 0.45, yi, lbl, va="center", ha="left", fontsize=8.0, color="#0f172a")

    ax2.set_yticks(y)
    ax2.set_yticklabels(g_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(-13.5, 24.5)
    ax2.set_xlabel("Mean Cut / km1 Change: ON vs. OFF (%)   (negative = ON better)")
    ax2.set_title("B. Per-Graph Mean Delta, [W/T/L], and ms_init Overhead")
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "freshpart_adaptive_ab")
    plt.close(fig)


def main():
    rows, by_key, graphs = load_data()
    plot_overview(rows, by_key, graphs)
    plot_per_graph(rows, by_key, graphs)
    plot_adaptive_ab()


if __name__ == "__main__":
    main()
