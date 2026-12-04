"""Shared palette and matplotlib style for the report figures, diagrams and slides."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = Path(__file__).resolve().parent / "figures"

BG = "#FAF9F5"
PANEL = "#F0EEE6"
INK = "#141413"
MUTED = "#6B6A64"
GRID = "#E3E0D6"
RULE = "#D1CFC5"

RTX = "#D97757"  # clay: RTX 4050 / CUDA
RTX_DARK = "#B4552F"
MLX = "#4F7CAC"  # blue: M4 Pro / MLX
MLX_LIGHT = "#9DB9D8"
GREEN = "#788C5D"
GOLD = "#C9A227"
PLUM = "#8E6C8A"
GREY = "#B0AEA5"

FONT_STACK = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]


def use_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_STACK,
            "font.size": 10.5,
            "axes.edgecolor": RULE,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "svg.fonttype": "path",
            "svg.hashsalt": "sixgig",
            "lines.linewidth": 2,
        }
    )
