#!/usr/bin/env python3
"""
journal_style.py
----------------
Shared publication-grade Matplotlib styling helper following AGU / Water Research /
Hydrology and Earth System Sciences (HESS) visual standards:
- Clean white background, removed top/right spines, outward ticks
- Colorblind-safe Okabe-Ito / Tol academic palette
- Consistent sans-serif typography and lowercase bold panel labels (a), (b), (c)...
- Subtle gridlines, crisp legends, and restrained callout styling
"""

import matplotlib as mpl
import matplotlib.pyplot as plt

# Academic Colorblind-Safe Palette (Okabe-Ito / Nature / HESS inspired)
NAVY = "#1B365D"
BLUE = "#2B6CB0"
SKY = "#5698C4"
TEAL = "#1B8A6B"
GREEN = "#2E7D5B"
AMBER = "#D97706"
ORANGE = "#C85A17"
VERMILION = "#B83227"
CRIMSON = "#8B1E24"
PURPLE = "#6C4F9E"
SLATE = "#4A5568"
MUTED = "#718096"
GRID_COL = "#CBD5E1"
BAND_RED = "#E8B4B0"
BAND_AMBER = "#F2D7A7"
BAND_TEAL = "#B7DFD3"
BAND_BLUE = "#C6DCF0"


def apply_journal_rcparams():
    """Configure Matplotlib rcParams to journal publication quality (300 DPI)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.0,
        "font.weight": "normal",
        "axes.titlesize": 10.0,
        "axes.titleweight": "normal",
        "axes.titlecolor": "#1A202C",
        "axes.labelsize": 9.2,
        "axes.labelweight": "normal",
        "figure.titleweight": "normal",
        "axes.labelcolor": "#1A202C",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "grid.color": GRID_COL,
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.55,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.92,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
        "patch.linewidth": 0.6,
        "mathtext.default": "regular",
    })


def style_ax(ax, grid_axis: str = "both", keep_right: bool = False):
    """Apply clean journal spine and grid styling to an Axes."""
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    else:
        ax.spines["right"].set_color("#334155")
        ax.spines["right"].set_linewidth(0.8)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.set_axisbelow(True)
    if grid_axis in ("both", "x", "y"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.55, color=GRID_COL, alpha=0.55)
    else:
        ax.grid(False)


def style_twin_ax(ax_r, color: str = "#334155"):
    """Apply clean journal spine styling to a secondary right y-axis."""
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(color)
    ax_r.spines["right"].set_linewidth(0.8)
    ax_r.tick_params(axis="y", colors=color, direction="out", length=3.5, width=0.75, labelsize=8.3)
    ax_r.grid(False)


def panel_title(ax, label: str, title: str):
    """Set left-aligned journal-style panel header: '(a) Title text' (regular font)."""
    ax.set_title(f"({label})  {title}", loc="left", fontsize=9.8, fontweight="normal", color=NAVY, pad=7)


def note_bbox(edge_color: str = "#CBD5E1", face_color: str = "#FFFFFF"):
    """Restrained publication-grade annotation box styling."""
    return dict(boxstyle="round,pad=0.3", facecolor=face_color, edgecolor=edge_color, linewidth=0.75, alpha=0.94)
