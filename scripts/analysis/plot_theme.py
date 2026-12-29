#!/usr/bin/env python3
"""Shared publication-grade plotting theme matching GLADIUS pareto_frontier.png."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "docs", "figures")
SVG_DIR = os.path.join(REPO_ROOT, "typst-doc", "figures")

# Unified solver palette (colorblind-safe, identical across every figure)
C_GLADIUS = "#1d4ed8"   # Royal blue
C_ZOLTAN  = "#15803d"   # Forest green
C_MTK_D   = "#0284c7"   # Sky cyan
C_MTK_Q   = "#7c3aed"   # Violet
C_INK     = "#0f172a"   # Deep slate title/frontier ink

# Phase & accent palette
C_COARSEN = "#d97706"   # Warm amber
C_INIT    = "#64748b"   # Slate
C_REFINE  = "#0d9488"   # Teal
C_COMM    = "#dc2626"   # Crimson (network / IB / limits)
C_SKEW    = "#f59e0b"   # Gold (tail wait skew)
C_MUTED   = "#94a3b8"   # Cool grey baseline
C_PANEL   = "#f5f7fa"   # Soft cool panel tint (matches pareto_frontier)
C_GRID    = "#dde3ec"   # Subtle crisp grid
C_SPINE   = "#cbd5e1"   # Subtle axis spine
C_SUBTEXT = "#64748b"   # Muted footer/caption text


def apply_theme():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.6,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": C_INK,
        "axes.labelsize": 9.8,
        "axes.labelcolor": "#1e293b",
        "axes.edgecolor": C_SPINE,
        "axes.linewidth": 0.9,
        "axes.facecolor": C_PANEL,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": C_INK,
        "grid.color": C_GRID,
        "grid.linewidth": 0.75,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": C_SPINE,
        "figure.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
    })


def style_axes(ax, grid_axis="both"):
    ax.set_facecolor(C_PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_SPINE)
    ax.spines["bottom"].set_color(C_SPINE)
    ax.grid(axis=grid_axis, which="major", color=C_GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def add_footer(fig, text, y=0.010):
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=7.9, color=C_SUBTEXT)


def save_fig(fig, stem, save_png=True, save_svg=True, dpi=220, **kwargs):
    os.makedirs(OUT_DIR, exist_ok=True)
    if save_png:
        png_path = os.path.join(OUT_DIR, f"{stem}.png")
        fig.savefig(png_path, dpi=dpi, **kwargs)
        print("Wrote", png_path)
    if save_svg and os.path.isdir(SVG_DIR):
        svg_path = os.path.join(SVG_DIR, f"{stem}.svg")
        fig.savefig(svg_path, **kwargs)
        print("Wrote", svg_path)
