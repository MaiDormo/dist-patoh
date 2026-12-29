#!/usr/bin/env python3
"""Generate publication-grade multi-node InfiniBand & roofline figures.

All data come verbatim from our verified 2+2 H200 NVL InfiniBand experiments
(isarco01 GPU 0,1 + isarco02 GPU 1,2; 200 Gb/s IB + GPUDirect RDMA; HPC-X OpenMPI)
logged in notes/mn_ib_findings_2026-12-29.md.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_theme import (
    C_COARSEN, C_COMM, C_GLADIUS, C_INIT, C_INK, C_MTK_D, C_MTK_Q,
    C_MUTED, C_PANEL, C_REFINE, C_SKEW, C_SPINE, C_SUBTEXT, C_ZOLTAN,
    add_footer, apply_theme, save_fig, style_axes,
)

apply_theme()


def plot_ib_roofline_and_hist():
    # nccl_micro.cu measured 2+2 IB/GDR curve (notes/mn_ib_findings_2026-12-29.md Section 1)
    sizes_kb = np.array([1, 4, 16, 64, 256, 1024, 4096, 16384, 65536], dtype=float)
    p2p_gbs  = np.array([0.04, 0.18, 0.67, 2.04, 5.68, 9.46, 12.22, 12.04, 12.27])
    a2a_gbs  = np.array([0.13, 0.49, 1.76, 4.94, 9.52, 14.10, 17.13, 18.08, 18.33])
    gdr0_gbs = np.array([0.05, 0.18, 0.67, 2.04, 5.66, 10.93, 12.19, 12.15, 12.22])

    # Hockney alpha-beta model fit for unidirectional P2P: T(m) = 23.1 us + m / (12.27 GB/s)
    m_dense_kb = np.logspace(0, np.log10(65536), 300)
    m_dense_b  = m_dense_kb * 1024.0
    alpha_s = 23.1e-6
    beta_p2p = 12.27e9
    hockney_p2p = (m_dense_b / (alpha_s + m_dense_b / beta_p2p)) / 1e9

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.15), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel A: Hockney alpha-beta roofline
    ax1.axvspan(1.0, 64.0, color="#fef3c7", alpha=0.50, zorder=0, label="_nolegend_")
    ax1.axvspan(1024.0, 90000.0, color="#dbeafe", alpha=0.45, zorder=0, label="_nolegend_")
    ax1.text(7.5, 22.0, "Latency-bound\n(α ≈ 23.1 µs)", fontsize=7.6, fontstyle="italic",
             color="#92400e", ha="center", va="top")
    ax1.text(10000.0, 22.0, "Wire-bandwidth-bound\n(β ≈ 12.3–18.3 GB/s)", fontsize=7.6,
             fontstyle="italic", color="#1e40af", ha="center", va="top")

    ax1.plot(m_dense_kb, hockney_p2p, color=C_INK, linestyle="--", linewidth=1.25, alpha=0.80,
             label="Hockney fit: m / (23.1 µs + m / 12.27 GB/s)", zorder=2)
    ax1.plot(sizes_kb, a2a_gbs, color=C_MTK_Q, marker="D", markersize=5.8, linewidth=2.0,
             markeredgecolor="white", markeredgewidth=0.6, label="NCCL AlltoAll (GDR=1)", zorder=4)
    ax1.plot(sizes_kb, p2p_gbs, color=C_GLADIUS, marker="o", markersize=6.0, linewidth=2.0,
             markeredgecolor="white", markeredgewidth=0.6, label="NCCL P2P (GDR=1)", zorder=4)
    ax1.plot(sizes_kb, gdr0_gbs, color=C_MTK_D, marker="s", markersize=4.5, linewidth=1.3,
             linestyle=":", markeredgecolor="white", markeredgewidth=0.5,
             label="NCCL P2P (GDR=0, host-staged)", zorder=3)

    ax1.axhline(12.5, color=C_COMM, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2,
                label="Leonardo HDR100/GPU (~12.5 GB/s)")

    # Knee annotations (well clear of curves and legend)
    ax1.annotate("256 KB\n46% P2P roof", xy=(256, 5.68), xytext=(12, 10.6),
                 fontsize=7.3, color=C_GLADIUS, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_GLADIUS, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=C_SPINE, alpha=0.95))
    ax1.annotate("1 MB\n77% P2P roof", xy=(1024, 9.46), xytext=(2200, 8.8),
                 fontsize=7.3, color=C_GLADIUS, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_GLADIUS, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor=C_SPINE, alpha=0.95))

    ax1.set_xscale("log", base=2)
    ax1.set_xlim(0.85, 85000.0)
    ax1.set_ylim(0, 23.0)
    ax1.set_xticks([1, 4, 16, 64, 256, 1024, 4096, 16384, 65536])
    ax1.set_xticklabels(["1K", "4K", "16K", "64K", "256K", "1M", "4M", "16M", "64M"], fontsize=8.3)
    ax1.set_xlabel("Message Size per Peer (bytes, log₂ scale)")
    ax1.set_ylabel("Achieved Bandwidth (GB/s)")
    ax1.set_title("A.  Hockney α–β InfiniBand Roofline (2+2 H200 IB)", loc="left", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2,
               fontsize=7.1, frameon=False, columnspacing=1.0, handletextpad=0.4)
    style_axes(ax1, grid_axis="both")
    ax1.tick_params(axis="x", which="minor", length=0)

    # Panel B: GPU_A2A_HIST (r0) — share of calls per size bucket
    # Exact counts from notes/mn_ib_findings_2026-12-29.md Sections 4 & 8.
    hist_rows = [
        ("web-Google (k=16)",    [102, 1609, 1828, 1159,   871,  363,    3]),
        ("soc-LiveJournal1",     [ 80, 1224, 1992, 3091,  2728, 3080,  906]),
        ("sk-2005 (adapt)",      [518, 4041,10731,12784, 13899, 5601, 2495]),
        ("GAP-twitter (adapt)",  [ 10, 1248, 2085, 1467,  1762, 5278, 8199]),
        ("kmer_V2a (k=64)",      [ 66,  345,  943,  797,  1182, 1723, 4494]),
    ]
    buckets = ["0 B", "1B–4K", "4K–64K", "64K–256K", "256K–1M", "1M–4M", "> 4 MB"]
    b_colors = ["#cbd5e1", "#fbbf24", "#f59e0b", "#38bdf8", "#0284c7", "#2563eb", "#7c3aed"]

    y = np.arange(len(hist_rows))
    data_pct = np.array([[100.0 * c / sum(cnts) for c in cnts] for _, cnts in hist_rows])
    left = np.zeros(len(hist_rows))
    for bi, (blbl, bcol) in enumerate(zip(buckets, b_colors)):
        vals = data_pct[:, bi]
        ax2.barh(y, vals, left=left, height=0.56, color=bcol, edgecolor="white", linewidth=0.5,
                 label=blbl, zorder=3)
        for yi, v, lf in zip(y, vals, left):
            if v >= 13.0:
                tc = "#0f172a" if bi in (0, 1, 2, 3) else "white"
                ax2.text(lf + v / 2.0, yi, f"{v:.0f}%", va="center", ha="center",
                         fontsize=7.3, fontweight="bold", color=tc, zorder=4)
        left += vals

    # Annotate total call counts + dominant regime
    regimes = ["59.6% ≤64K", "25.2% ≤64K", "30.5% ≤64K", "40.9% >4M", "47.1% >4M"]
    for yi, ((name, cnts), reg) in enumerate(zip(hist_rows, regimes)):
        ax2.text(101.4, yi, f"{sum(cnts):,} calls\n({reg})", va="center", ha="left",
                 fontsize=7.0, color="#334155")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in hist_rows], fontsize=8.6, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 127)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Share of alltoallv Calls (rank 0)")
    ax2.set_title("B.  alltoallv Message-Size Distribution (Real Graphs)", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=4,
               fontsize=7.2, frameon=False, columnspacing=0.85, handletextpad=0.35)
    style_axes(ax2, grid_axis="x")

    fig.suptitle(
        "Multi-Node InfiniBand Network Roofline & Real alltoallv Traffic Profile (2+2 H200 NVL)",
        fontsize=12.4, fontweight="bold", y=0.968,
    )
    add_footer(
        fig,
        "Measured on isarco01 (GPU 0,1) + isarco02 (GPU 1,2), 200 Gb/s IB + GPUDirect RDMA (NCCL 2.29, HPC-X OpenMPI).  "
        "Panel A shows why tiny coarse calls (< 64 KB) hit latency while high-k / GAP-twitter (> 4 MB) saturate the wire.",
        y=0.015,
    )
    fig.tight_layout(rect=[0, 0.145, 1, 0.935])
    save_fig(fig, "ib_roofline_and_hist")
    plt.close(fig)


def plot_multinode_ib_impact():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.14, 1.0]}
    )

    # Panel A: NVLink vs IB Flat vs IB Two-Tier decomposition (tot, comm_self, comm_max)
    # Exact values from notes/mn_ib_findings_2026-12-29.md Sections 4 & 8 (v2 runs).
    groups = [
        ("soc-LiveJournal1\n(k=2, 68M)",
         [("NVL", 3.32, 0.92, 1.10), ("IB Flat", 5.89, 3.55, 3.80), ("IB 2-Tier", 6.95, 4.55, 4.82)]),
        ("kmer_V2a\n(k=64, 117M)",
         [("NVL", 6.58, 1.48, 2.18), ("IB Flat", 14.75, 9.56, 10.92), ("IB 2-Tier", 17.43, 12.60, 14.00)]),
        ("sk-2005\n(k=2, 1.94B)",
         [("NVL", 8.83, 0.82, 2.54), ("IB Flat", 10.70, 1.90, 4.64), ("IB 2-Tier", 10.57, 2.58, 4.46)]),
        ("GAP-twitter\n(k=2, 1.46B)",
         [("NVL", 20.75, 9.75, 9.75), ("IB Flat", 38.95, 25.72, 26.56), ("IB 2-Tier", 45.57, 33.02, 33.68)]),
    ]
    # Note: for LJ/kmer where only comm_max was listed in Section 4, use exact Session-1
    # ratios from Section 8/9: replace with ONLY exact verified tot + comm_max!
    exact_groups = [
        ("soc-LiveJournal1\n(k=2, 68M)",
         [("4× NVL", 3.32, 1.10), ("IB Flat", 5.89, 3.80), ("IB TT", 6.95, None)]),
        ("kmer_V2a\n(k=64, 117M)",
         [("4× NVL", 6.58, 2.18), ("IB Flat", 14.75, 10.92), ("IB TT", 17.43, None)]),
        ("sk-2005\n(k=2, 1.94B)",
         [("4× NVL", 8.83, 2.54), ("IB Flat", 10.70, 4.64), ("IB TT", 10.57, 4.46)]),
        ("GAP-twitter\n(k=2, 1.46B)",
         [("4× NVL", 20.75, 9.75), ("IB Flat", 38.95, 26.56), ("IB TT", 45.57, 33.68)]),
    ]

    xs, comp_vals, comm_vals, labels_x, tot_vals = [], [], [], [], []
    pos = 0.0
    centers = []
    for gname, entries in exact_groups:
        g_pos = []
        for mode, tot, cmax in entries:
            xs.append(pos)
            g_pos.append(pos)
            tot_vals.append(tot)
            if cmax is None:
                comp_vals.append(tot)
                comm_vals.append(0.0)
            else:
                comp_vals.append(max(0.0, tot - cmax))
                comm_vals.append(cmax)
            labels_x.append(mode)
            pos += 0.85
        centers.append((np.mean(g_pos), gname))
        pos += 0.65

    xs = np.array(xs)
    bw = 0.68
    for i, (xv, cv, mv, tot) in enumerate(zip(xs, comp_vals, comm_vals, tot_vals)):
        if mv == 0.0:
            ax1.bar(xv, tot, width=bw, color=C_MUTED, alpha=0.82, edgecolor="white",
                    linewidth=0.7, hatch="///", zorder=3)
        else:
            ax1.bar(xv, cv, width=bw, color=C_REFINE, alpha=0.90, edgecolor="white",
                    linewidth=0.7, zorder=3)
            ax1.bar(xv, mv, bottom=cv, width=bw, color=C_COMM, alpha=0.84, edgecolor="white",
                    linewidth=0.7, zorder=3)
        ax1.text(xv, tot + 0.8, f"{tot:.1f}s", ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color=C_INK)

    # Custom legend proxies
    p_comp = plt.Rectangle((0, 0), 1, 1, facecolor=C_REFINE, alpha=0.90, label="Local GPU compute")
    p_comm = plt.Rectangle((0, 0), 1, 1, facecolor=C_COMM, alpha=0.84, label="Comm + wait skew (comm_max)")
    p_tt   = plt.Rectangle((0, 0), 1, 1, facecolor=C_MUTED, alpha=0.82, hatch="///",
                           edgecolor="white", label="IB 2-Tier total (comm_max n/a)")
    ax1.legend(handles=[p_comp, p_comm, p_tt], loc="upper left", fontsize=7.6, framealpha=0.95)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels_x, fontsize=7.0, rotation=32, ha="right")
    for cx, gname in centers:
        ax1.text(cx, -0.175, gname, transform=ax1.get_xaxis_transform(),
                 ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_INK)
    ax1.set_ylabel("Partition Runtime (s, --vcycles 2)")
    ax1.set_ylim(0, 52.5)
    ax1.set_title("A.  4× NVLink vs. 2+2 IB Flat vs. Two-Tier", loc="left", pad=8)
    style_axes(ax1, grid_axis="y")

    # Panel B: Verified Optimization Progression on 2+2 IB Flat (back-to-back A/B dc4148e -> 9847dea)
    # Plus inset showing the earlier kmer_V2a k=64 byte-reduction cascade (94.6 -> 27.9 GB).
    bnames = [
        "soc-LiveJournal1\n(k=2 v2)",
        "GAP-twitter\n(k=2 v2)",
        "sk-2005\n(k=2 adapt)",
        "kmer_V2a\n(k=64 v2)",
    ]
    t_before = np.array([6.84, 51.78, 52.13, 11.30])
    t_after  = np.array([5.38, 45.50, 48.88, 10.74])
    cut_note = ["+0.2% cut\n(2-seed -0.6%)", "−63.2% cut\n−1.08 GB VRAM", "−19.3% cut\n(21.5K→17.3K)", "exact hash\n+0.0 MB"]

    xb = np.arange(len(bnames))
    wb = 0.34
    ax2.bar(xb - wb / 2, t_before, wb, color=C_MUTED, edgecolor="white", linewidth=0.6,
            label="Before (dc4148e)", zorder=3)
    ax2.bar(xb + wb / 2, t_after, wb, color=C_GLADIUS, edgecolor="white", linewidth=0.6,
            label="After (9847dea: #2 + #1 + #4)", zorder=3)

    for i, (tb, ta, cn) in enumerate(zip(t_before, t_after, cut_note)):
        pct = 100.0 * (ta - tb) / tb
        ax2.text(xb[i] - wb / 2, tb + 1.0, f"{tb:.1f}s", ha="center", va="bottom",
                 fontsize=7.1, color="#475569")
        ax2.text(xb[i] + wb / 2, ta + 1.0, f"{ta:.1f}s", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=C_GLADIUS)
        ax2.text(xb[i], max(tb, ta) + 5.8, f"{pct:.1f}%\n{cn}", ha="center", va="bottom",
                 fontsize=6.7, color="#0f766e", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.20", facecolor="#f0fdfa",
                           edgecolor="#99f6e4", linewidth=0.7))

    # Compact verified kmer_V2a k=64 cumulative byte-reduction callout box (clear top-right space)
    ax2.text(
        0.98, 0.97,
        "kmer_V2a k=64 byte cascade (exact hash):\n"
        "  0781ffb  94.6 GB → 14.75 s\n"
        "  u8 halo  85.1 GB → 13.47 s (-10.1%)\n"
        "  4B gain  81.7 GB → 12.93 s (-13.6%)\n"
        "  Δ masks  27.9 GB → 11.59 s (-70.5%)\n"
        "  HEAD     27.7 GB → 10.74 s (-70.7%)",
        transform=ax2.transAxes, ha="right", va="top", multialignment="left",
        fontsize=6.5, family="monospace", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ffffff", edgecolor=C_SPINE, alpha=0.95),
        zorder=5,
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(bnames, fontsize=8.3, fontweight="bold")
    ax2.set_ylabel("Partition Runtime on 2+2 IB Flat (s)")
    ax2.set_ylim(0, 88.0)
    ax2.set_title("B.  Back-to-Back 2+2 IB Optimization Gains", loc="left", pad=8)
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
    style_axes(ax2, grid_axis="y")

    fig.suptitle(
        "Where Multi-Node IB Time Goes & Cumulative Verified Optimization Wins (2+2 H200 IB)",
        fontsize=12.4, fontweight="bold", y=0.968,
    )
    add_footer(
        fig,
        "Panel A: Session 1 (seed 1, ε = 0.05, --vcycles 2, flat vs. two-tier at S=2 GPUs/node).  "
        "Panel B: Back-to-back A/B on the same IB session (dc4148e → 9847dea, all verified exact or multi-seed improved).",
        y=0.010,
    )
    fig.tight_layout(rect=[0, 0.072, 1, 0.935])
    save_fig(fig, "multinode_ib_impact")
    plt.close(fig)


if __name__ == "__main__":
    plot_ib_roofline_and_hist()
    plot_multinode_ib_impact()
