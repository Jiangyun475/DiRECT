#!/usr/bin/env python3
"""Shared plotting helpers for the DIRECT supplementary figure package."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-direct-si")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


BLUE = "#253494"
BLUE2 = "#225AA6"
TEAL = "#1F82B9"
CYAN = "#37ACC3"
CYAN2 = "#48B9C3"
GREEN = "#A8D98A"
PALE = "#E6F5B2"
SOFT = "#E8EDF2"
GRID = "#E5E8EB"
TEXT = "#2F3437"
MUTED = "#6B7480"
EDGE = "#40464A"
RED = "#C34A36"
ORANGE = "#D38349"
PURPLE = "#75649A"

CELL_COLORS = {
    "A375": "#74834B",
    "A549": "#C47A45",
    "HT29": "#C3A23D",
    "MCF7": "#75649A",
}


def apply_style(base_size: float = 7.2) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": base_size,
            "axes.labelsize": base_size,
            "axes.titlesize": base_size + 0.8,
            "xtick.labelsize": base_size - 0.4,
            "ytick.labelsize": base_size - 0.4,
            "legend.fontsize": base_size - 0.4,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 400,
        }
    )


def panel_title(ax: plt.Axes, label: str, title: str, pad: float = 6) -> None:
    ax.set_title(f"{label}  {title}", loc="left", fontweight="bold", pad=pad)


def style_axis(ax: plt.Axes, grid_axis: str | None = "x") -> None:
    ax.spines["left"].set_color("#AEB7C1")
    ax.spines["bottom"].set_color("#AEB7C1")
    ax.tick_params(color="#89939E", labelcolor=TEXT, width=0.7, length=2.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.65)
        ax.set_axisbelow(True)


def deterministic_jitter(n: int, width: float = 0.11) -> np.ndarray:
    if n <= 1:
        return np.zeros(n)
    return np.linspace(-width, width, n)


def add_box_strip(
    ax: plt.Axes,
    groups: list[np.ndarray],
    labels: list[str],
    colors: list[str],
    horizontal: bool = True,
    show_mean: bool = True,
) -> None:
    positions = np.arange(len(groups))
    bp = ax.boxplot(
        groups,
        positions=positions,
        vert=not horizontal,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": EDGE, "lw": 1.0},
        whiskerprops={"color": "#8C949B", "lw": 0.8},
        capprops={"color": "#8C949B", "lw": 0.8},
    )
    for box, color in zip(bp["boxes"], colors):
        box.set(facecolor=color, edgecolor=color, alpha=0.20, linewidth=1.0)
    for pos, values, color in zip(positions, groups, colors):
        values = np.asarray(values, dtype=float)
        jitter = deterministic_jitter(len(values))
        if horizontal:
            ax.scatter(values, pos + jitter, s=12, color=color, alpha=0.64,
                       edgecolor="white", linewidth=0.3, zorder=3)
            if show_mean:
                ax.scatter(np.nanmean(values), pos, s=45, marker="D", color=color,
                           edgecolor="white", linewidth=0.8, zorder=4)
        else:
            ax.scatter(pos + jitter, values, s=12, color=color, alpha=0.64,
                       edgecolor="white", linewidth=0.3, zorder=3)
            if show_mean:
                ax.scatter(pos, np.nanmean(values), s=45, marker="D", color=color,
                           edgecolor="white", linewidth=0.8, zorder=4)
    if horizontal:
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
    else:
        ax.set_xticks(positions, labels)


def save_figure(fig: plt.Figure, out_base: Path, dpi: int = 400) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
