#!/usr/bin/env python3
"""Shared typography and semantic colors for the current Figure 5 assembly."""

from __future__ import annotations

import matplotlib as mpl


FONT = {
    "panel_letter": 9.0,
    "panel_title": 8.0,
    "axis_label": 6.5,
    "body": 6.0,
    "tick": 6.0,
    "legend": 6.0,
    "annotation": 5.8,
    "micro": 5.6,
}

# High-saturation blue chosen to match the visual strength of RDKit nitrogen labels.
DOWN_BLUE = "#146CFF"
DOWN_BLUE_LIGHT = "#B9D2FF"


def apply_typography() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": FONT["body"],
            "axes.titlesize": FONT["panel_title"],
            "axes.labelsize": FONT["axis_label"],
            "xtick.labelsize": FONT["tick"],
            "ytick.labelsize": FONT["tick"],
            "legend.fontsize": FONT["legend"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def draw_panel_title(ax, letter: str, title: str, color: str) -> None:
    ax.text(
        -0.02,
        0.98,
        letter.lower(),
        transform=ax.transAxes,
        fontsize=FONT["panel_letter"],
        fontweight="bold",
        va="top",
        color=color,
    )
    ax.text(
        0.055,
        0.98,
        title,
        transform=ax.transAxes,
        fontsize=FONT["panel_title"],
        fontweight="bold",
        va="top",
        color=color,
    )
