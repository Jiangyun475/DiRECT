#!/usr/bin/env python3
"""Render a restrained, quantitative-only Figure 3 candidate.

The existing manuscript Figure 3 is not modified. This script reuses the
locked matched cell-fold data and replaces the presentation-style architecture
cards with conventional journal plots.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_figure3_interaction_ladder_v2 as source


ROOT = Path(__file__).resolve().parent
OUT_STEM = ROOT / "figure3_ablation" / "figure3_interaction_ladder_v3_restrained"

INK = "#30343A"
MUTED = "#6E747B"
GRID = "#E6E9EC"
NO_OPERATOR = "#9AA3AC"
BILINEAR = "#4E79A7"
DIRECT = "#C4512E"

METHOD_COLORS = {
    "No operator": NO_OPERATOR,
    "Bilinear interaction": BILINEAR,
    "DIRECT": DIRECT,
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_heading(ax: plt.Axes, letter: str, title: str, *, x: float = -0.10) -> None:
    ax.text(
        x,
        1.055,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.0,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0,
        1.055,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=INK,
    )


def style_axis(ax: plt.Axes, *, grid: bool = True, left_spine: bool = False) -> None:
    ax.spines["bottom"].set_color(INK)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.spines["left"].set_visible(left_spine)
    if left_spine:
        ax.spines["left"].set_color(INK)
        ax.spines["left"].set_linewidth(0.65)
    ax.tick_params(axis="x", width=0.6, length=2.5, color=INK)
    ax.tick_params(axis="y", width=0, length=0, pad=5)
    if grid:
        ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def point_y(row: pd.Series | object, y0: float) -> float:
    cell_offsets = {"A375": 0.135, "A549": 0.045, "HT29": -0.045, "MCF7": -0.135}
    fold_offsets = np.linspace(-0.018, 0.018, 5)
    cell = str(row.cell)
    fold = int(row.fold)
    return y0 + cell_offsets[cell] + float(fold_offsets[fold])


def draw_panel_a(ax: plt.Axes, data: pd.DataFrame) -> None:
    panel_heading(ax, "a", "Matched interaction architectures", x=-0.075)
    ax.text(
        1.0,
        1.065,
        "n = 20 matched cell-folds",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=MUTED,
    )

    rows = [
        ("DIRECT", "direct"),
        ("Bilinear interaction", "bilinear"),
        ("No operator", "no_operator"),
    ]
    y_positions = {label: 2 - idx for idx, (label, _) in enumerate(rows)}

    for label, column in rows:
        y0 = y_positions[label]
        for rec in data.itertuples(index=False):
            cell = str(rec.cell)
            ax.scatter(
                float(getattr(rec, column)),
                point_y(rec, y0),
                s=17,
                color=source.CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.35,
                alpha=0.82,
                zorder=3,
            )

        mean = float(data[column].mean())
        ax.scatter(
            mean,
            y0,
            marker="D",
            s=58,
            color=METHOD_COLORS[label],
            edgecolor="white",
            linewidth=0.75,
            zorder=5,
        )
        ax.text(
            0.923,
            y0,
            f"{mean:.4f}",
            ha="right",
            va="center",
            fontsize=6.8,
            fontweight="bold" if label == "DIRECT" else "normal",
            color=METHOD_COLORS[label],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 0.35},
            zorder=6,
        )

    ax.text(0.923, 2.42, "Mean", ha="right", va="bottom", fontsize=5.9, color=MUTED)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["DIRECT", "Bilinear interaction", "No operator"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color(DIRECT)
    ax.set_ylim(-0.42, 2.42)
    ax.set_xlim(0.842, 0.925)
    ax.set_xticks([0.85, 0.87, 0.89, 0.91])
    ax.set_xlabel("AUROC")
    style_axis(ax)


def draw_delta_panel(
    ax: plt.Axes,
    *,
    deltas: pd.DataFrame,
    summary: pd.DataFrame,
    panel_name: str,
    letter: str,
    title: str,
    comparisons: list[str],
    display_labels: dict[str, str],
    mean_colors: dict[str, str],
    xlim: tuple[float, float],
    xticks: list[float],
    summary_x: float,
) -> None:
    panel_heading(ax, letter, title)
    panel_rows = deltas.loc[deltas["panel"].eq(panel_name)]
    summary_rows = summary.set_index("comparison")
    y_positions = {comparison: len(comparisons) - 1 - idx for idx, comparison in enumerate(comparisons)}

    for comparison in comparisons:
        y0 = y_positions[comparison]
        part = panel_rows.loc[panel_rows["comparison"].eq(comparison)]
        for rec in part.itertuples(index=False):
            cell = str(rec.cell)
            ax.scatter(
                float(rec.delta_auroc) * 1000,
                point_y(rec, y0),
                s=17,
                color=source.CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.35,
                alpha=0.82,
                zorder=3,
            )

        rec = summary_rows.loc[comparison]
        mean = float(rec["mean_delta_auroc"]) * 1000
        low = float(rec["ci95_low"]) * 1000
        high = float(rec["ci95_high"]) * 1000
        color = mean_colors[comparison]
        ax.errorbar(
            mean,
            y0,
            xerr=np.array([[mean - low], [high - mean]]),
            fmt="D",
            markersize=6.8,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.7,
            ecolor=INK,
            elinewidth=1.15,
            capsize=2.6,
            capthick=1.0,
            zorder=5,
        )
        ax.text(
            summary_x,
            y0,
            f"{mean:+.2f}  ({int(rec['positive_cell_folds'])}/20)",
            ha="right",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 0.35},
            zorder=6,
        )

    ax.axvline(0, color="#969CA2", linewidth=0.8, linestyle=(0, (3, 2.5)), zorder=1)
    ax.set_yticks([y_positions[c] for c in comparisons])
    ax.set_yticklabels([display_labels[c] for c in comparisons])
    ax.set_ylim(-0.48, len(comparisons) - 0.52)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel(r"Paired AUROC difference ($\times 10^{-3}$)")
    style_axis(ax)


def save_all(fig: plt.Figure) -> None:
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        OUT_STEM.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    apply_style()
    data = source.load_locked_data()
    deltas = source.make_deltas(data)
    summary = source.summarize_deltas(deltas)

    fig = plt.figure(figsize=(7.2, 4.85), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[0.72, 1.0],
        width_ratios=[1.12, 0.88],
        left=0.125,
        right=0.985,
        top=0.925,
        bottom=0.135,
        hspace=0.52,
        wspace=0.50,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_a, data)
    draw_delta_panel(
        ax_b,
        deltas=deltas,
        summary=summary,
        panel_name="interaction",
        letter="b",
        title="Paired interaction gains",
        comparisons=["Bilinear − No operator", "DIRECT − Bilinear"],
        display_labels={
            "Bilinear − No operator": "Bilinear −\nNo operator",
            "DIRECT − Bilinear": "DIRECT −\nBilinear",
        },
        mean_colors={
            "Bilinear − No operator": BILINEAR,
            "DIRECT − Bilinear": DIRECT,
        },
        xlim=(-2.0, 16.8),
        xticks=[0, 4, 8, 12],
        summary_x=16.45,
    )
    draw_delta_panel(
        ax_c,
        deltas=deltas,
        summary=summary,
        panel_name="representation_operator",
        letter="c",
        title="Representation/operator controls",
        comparisons=[
            "DIRECT − Morgan fingerprint encoder",
            "DIRECT − Gene-ID operator",
            "Gene-ID operator − Gene-ID concat",
        ],
        display_labels={
            "DIRECT − Morgan fingerprint encoder": "DIRECT − Morgan\nfingerprint encoder",
            "DIRECT − Gene-ID operator": "DIRECT −\nGene-ID operator",
            "Gene-ID operator − Gene-ID concat": "Gene-ID operator −\nGene-ID concat",
        },
        mean_colors={
            "DIRECT − Morgan fingerprint encoder": DIRECT,
            "DIRECT − Gene-ID operator": DIRECT,
            "Gene-ID operator − Gene-ID concat": BILINEAR,
        },
        xlim=(-4.0, 33.0),
        xticks=[0, 10, 20],
        summary_x=32.5,
    )

    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=source.CELL_COLORS[cell],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=5.0,
            label=cell,
        )
        for cell in source.CELL_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.025),
        ncol=4,
        handletextpad=0.35,
        columnspacing=1.15,
    )

    save_all(fig)
    plt.close(fig)
    for suffix in (".png", ".pdf", ".svg", ".tiff"):
        print(OUT_STEM.with_suffix(suffix))


if __name__ == "__main__":
    main()
