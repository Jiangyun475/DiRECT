#!/usr/bin/env python3
"""Render Figure 3 V7 with a restrained NMI-style blue/grey palette.

This script intentionally writes only to manuscript_initial_draft_figures/V7.
It does not modify the original figure folder or earlier polished versions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "manuscript_initial_draft_figures" / "V7"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plot_figure3_ablation as f3
import plot_figure3_design_variants as f3v


PRIMARY = "#C44E2D"
PRIMARY_DARK = "#9E3F24"
PRIMARY_SOFT = "#E7B6A6"
STEEL_BLUE = "#4E79A7"
STEEL_BLUE_SOFT = "#8AA7C2"
STEEL_BLUE_PALE = "#C7D6E2"
INK = "#4A4A4A"
MUTED = "#5B6472"
AXIS = "#4A4A4A"
GRID = "#EAECEF"
CONTROL = "#7A7A7A"
PANEL_A_CONTROL = STEEL_BLUE_SOFT
PANEL_A_GENEID_CONCAT = "#D4DCE3"
GENEID_CONCAT = "#C9D3D8"
GENEID_OPERATOR = STEEL_BLUE
BAR_FILL = "#C9D3D8"
BAR_EDGE = "#7D8D99"
ERROR = "#4A4A4A"

PANEL_C_COLORS = {
    "training": ("#D7A08D", "#A85C43"),
    "routing": ("#9FBBD3", "#4E79A7"),
    "readout": ("#9BCBC2", "#5B9E91"),
    "localization": ("#B9A6B8", "#8E6C8A"),
}

PANEL_C_LABELS = {
    "training": "Regularization",
    "routing": "Region selection",
    "readout": "Encoder/readout",
    "localization": "Input localization",
}


METHOD_COLORS = {
    "DIRECT": PRIMARY,
    "Matched concat reference": PANEL_A_CONTROL,
    "Morgan fingerprint encoder": PANEL_A_CONTROL,
    "Gene-ID operator": PANEL_A_CONTROL,
    "No operator": PANEL_A_CONTROL,
    "Gene-ID concat": PANEL_A_GENEID_CONCAT,
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 5.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.62,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def restyle_imported_modules() -> None:
    f3.COLORS.update(METHOD_COLORS)
    f3v.COLORS.update(METHOD_COLORS)
    f3.INK = INK
    f3.GRID = GRID
    f3.TEXT_GREY = MUTED
    f3v.INK = INK
    f3v.GRID = GRID
    f3v.TEXT_GREY = MUTED


def panel_label(ax: plt.Axes, letter: str, title: str, x: float = -0.11) -> None:
    ax.text(
        x,
        1.05,
        letter.lower(),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.0,
        1.05,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=INK,
    )


def style_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.62)
    ax.tick_params(colors=INK, width=0.55, length=2.4)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def draw_panel_c_restrained(ax: plt.Axes, secondary: pd.DataFrame) -> None:
    panel_label(ax, "c", "Auxiliary controls", x=-0.11)
    rows = f3.secondary_gain_table(secondary)
    y = np.arange(len(rows))

    for yi, row in enumerate(rows.itertuples(index=False)):
        gain = float(row.gain)
        sem = float(row.sem)
        fill, edge = PANEL_C_COLORS[str(row.auxiliary_class)]
        ax.barh(
            yi,
            gain,
            xerr=sem,
            height=0.56,
            color=fill,
            edgecolor=edge,
            linewidth=0.44,
            capsize=2.0,
            error_kw={"elinewidth": 0.9, "ecolor": ERROR, "capthick": 0.9},
            zorder=3,
        )
        ax.text(
            gain + sem + 0.13,
            yi,
            f"{gain:.1f}",
            ha="left",
            va="center",
            fontsize=6.5,
            color=INK,
        )

    ax.axvline(0, color=INK, linewidth=0.70)
    legend_handles = [
        mpl.patches.Patch(
            facecolor=PANEL_C_COLORS[key][0],
            edgecolor=PANEL_C_COLORS[key][1],
            label=PANEL_C_LABELS[key],
        )
        for key in ["training", "routing", "readout", "localization"]
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.16),
        ncol=2,
        frameon=False,
        fontsize=5.6,
        handlelength=0.9,
        handletextpad=0.32,
        columnspacing=0.75,
        borderpad=0.1,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(rows["design"], fontsize=7.8)
    ax.set_xlim(0, 4.75)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"Full DIRECT AUROC advantage over control ($\times 10^{-3}$)", fontsize=7.8)
    style_axis(ax, "x")


def draw_panel_b_restrained(ax: plt.Axes, pair: pd.DataFrame) -> None:
    panel_label(ax, "b", "Gene-ID control ladder", x=-0.11)
    stats = f3.direct_control_stats(pair)
    y_base = np.arange(len(f3.CELL_ORDER))[::-1]
    y_pos = {cell: y for cell, y in zip(f3.CELL_ORDER, y_base, strict=True)}
    ladder_order = ["Gene-ID concat", "Gene-ID operator", "DIRECT"]
    colors = {
        "Gene-ID concat": GENEID_CONCAT,
        "Gene-ID operator": GENEID_OPERATOR,
        "DIRECT": PRIMARY,
    }

    for cell in f3.CELL_ORDER:
        cell_stats = stats.loc[stats["cell"].eq(cell)].set_index("label")
        y = y_pos[cell]
        xs = [float(cell_stats.loc[label, "mean"]) for label in ladder_order]
        ax.plot(xs, [y] * len(xs), color="#D9DEE2", linewidth=2.2, alpha=0.95, zorder=1)
        ax.plot(xs[1:], [y, y], color=PRIMARY_SOFT, linewidth=2.2, alpha=0.95, zorder=2)

        for label in ladder_order:
            rec = cell_stats.loc[label]
            is_full = label == "DIRECT"
            ax.errorbar(
                rec["mean"],
                y,
                xerr=rec["se"],
                marker="o",
                markersize=7.2 if is_full else 5.8,
                color=colors[label],
                ecolor=colors[label],
                elinewidth=1.0 if is_full else 0.9,
                capsize=2.0,
                markeredgecolor="white",
                markeredgewidth=0.55,
                linestyle="",
                zorder=4 if is_full else 3,
            )

        total_gain = (xs[-1] - xs[0]) * 1000
        ax.text(
            xs[-1] + 0.0032,
            y,
            f"+{total_gain:.1f}",
            ha="left",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=PRIMARY,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 0.6},
            clip_on=False,
            zorder=6,
        )

    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=colors["Gene-ID concat"],
            markeredgecolor="white",
            markersize=5.8,
            label="Gene-ID concat",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=colors["Gene-ID operator"],
            markeredgecolor="white",
            markersize=5.8,
            label="Gene-ID operator",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=colors["DIRECT"],
            markeredgecolor="white",
            markersize=6.4,
            label="DIRECT",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, -0.17),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        handletextpad=0.35,
        columnspacing=0.80,
        borderpad=0.1,
    )
    ax.set_yticks(y_base)
    ax.set_yticklabels(f3.CELL_ORDER, fontsize=7.9)
    ax.set_ylim(-0.55, len(f3.CELL_ORDER) - 0.45)
    ax.set_xlim(0.826, 0.935)
    ax.set_xticks([0.84, 0.88, 0.92])
    ax.set_xlabel("Mean AUROC (higher is better)", fontsize=7.8)
    style_axis(ax, "x")


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.045}
        if ext == "png":
            kwargs["dpi"] = 600
        fig.savefig(OUT / f"{stem}.{ext}", **kwargs)


def main() -> None:
    apply_style()
    restyle_imported_modules()
    source, pair, secondary = f3.load_data()

    fig = plt.figure(figsize=(9.4, 6.45), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.16], width_ratios=[1.02, 0.98])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.16, right=0.98, top=0.90, bottom=0.13, hspace=0.50, wspace=0.44)

    f3v.draw_overall_bar_panel(ax_a, source, title="Core model and controls", show_note=True)
    draw_panel_b_restrained(ax_b, pair)
    draw_panel_c_restrained(ax_c, secondary)

    save_all(fig, "Figure3_ablation_NMI_polished")
    plt.close(fig)
    print(OUT / "Figure3_ablation_NMI_polished.png")
    print(OUT / "Figure3_ablation_NMI_polished.pdf")
    print(OUT / "Figure3_ablation_NMI_polished.svg")


if __name__ == "__main__":
    main()
