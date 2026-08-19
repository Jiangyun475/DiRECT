#!/usr/bin/env python3
"""Draw the simplified two-panel Figure 3 interaction ladder.

Panel a shows absolute fold-matched AUROC for Matched concat, Bilinear
interaction and DIRECT. Panel b shows the two successive paired differences.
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

import plot_figure3_macro_interaction_geneid as source


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"
OUT_STEM = FIG_DIR / "figure3_interaction_ladder_v3"
OUT_A = FIG_DIR / "figure3_interaction_ladder_v3_panel_a_source.csv"
OUT_B = FIG_DIR / "figure3_interaction_ladder_v3_panel_b_source.csv"
OUT_SUMMARY = FIG_DIR / "figure3_interaction_ladder_v3_paired_summary.csv"

INK = "#222222"
AXIS = "#343434"
GRID = "#D9D9D9"
RAW_LINE = "#B9B9B9"

MATCHED = "#57449A"
BILINEAR = "#D95F02"
DIRECT = "#E31A1C"

METHODS = ["Matched concat", "Bilinear interaction", "DIRECT"]
COLUMNS = ["matched_concat", "bilinear", "direct"]
METHOD_COLORS = [MATCHED, BILINEAR, DIRECT]


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.72,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.72)
    ax.spines["bottom"].set_linewidth(0.72)
    ax.tick_params(width=0.65, length=2.8, color=AXIS)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, linestyle=(0, (3, 3)), zorder=0)
        ax.set_axisbelow(True)


def panel_heading(ax: plt.Axes, letter: str, title: str, *, x: float) -> None:
    ax.text(
        x,
        1.075,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        x + 0.105,
        1.075,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=INK,
    )


def draw_panel_a(ax: plt.Axes, data: pd.DataFrame) -> pd.DataFrame:
    panel_heading(ax, "a", "Fold-matched AUROC across interaction models", x=-0.17)
    x = np.arange(3, dtype=float)

    for rec in data.itertuples(index=False):
        values = np.array([rec.matched_concat, rec.bilinear, rec.direct], dtype=float)
        ax.plot(x, values, color=RAW_LINE, linewidth=0.55, alpha=0.52, zorder=1)
        for xi, value, color in zip(x, values, METHOD_COLORS, strict=True):
            ax.scatter(
                xi,
                value,
                s=12,
                marker="o",
                facecolor=color,
                edgecolor="white",
                linewidth=0.3,
                alpha=0.68,
                zorder=2,
            )

    means = data[COLUMNS].mean(axis=0).to_numpy(dtype=float)
    ax.plot(x, means, color=INK, linewidth=1.25, zorder=4)
    for xi, mean, color in zip(x, means, METHOD_COLORS, strict=True):
        ax.scatter(
            xi,
            mean,
            s=66,
            marker="D",
            facecolor=color,
            edgecolor="white",
            linewidth=0.75,
            zorder=5,
        )
        ax.text(
            xi,
            mean + 0.0062,
            f"{mean:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.25},
            zorder=6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["Matched\nconcat", "Bilinear\ninteraction", "DIRECT"])
    for tick, color in zip(ax.get_xticklabels(), METHOD_COLORS, strict=True):
        tick.set_color(color)
        tick.set_fontweight("bold")
    ax.set_xlim(-0.28, 2.28)
    ax.set_ylim(0.80, 0.94)
    ax.set_yticks([0.80, 0.84, 0.88, 0.92])
    ax.set_ylabel("AUROC", fontweight="bold")
    style_axis(ax, grid_axis="y")

    return data[["cell", "fold", *COLUMNS]].copy()


def paired_y_jitter(cell: str, fold: int) -> float:
    cell_offset = {"A375": 0.105, "A549": 0.035, "HT29": -0.035, "MCF7": -0.105}[cell]
    fold_offset = float(np.linspace(-0.018, 0.018, 5)[fold])
    return cell_offset + fold_offset


def draw_panel_b(ax: plt.Axes, deltas: pd.DataFrame, summary: pd.DataFrame) -> None:
    panel_heading(ax, "b", "Fold-matched interaction gains", x=-0.31)
    comparisons = [
        "Bilinear interaction − Matched concat",
        "DIRECT − Bilinear interaction",
    ]
    display = {
        comparisons[0]: "Bilinear interaction −\nMatched concat",
        comparisons[1]: "DIRECT −\nBilinear interaction",
    }
    colors = {comparisons[0]: BILINEAR, comparisons[1]: DIRECT}
    y_map = {comparisons[0]: 1.0, comparisons[1]: 0.0}
    summary_idx = summary.set_index("comparison")

    for comparison in comparisons:
        y0 = y_map[comparison]
        color = colors[comparison]
        part = deltas.loc[deltas["comparison"].eq(comparison)]
        for rec in part.itertuples(index=False):
            ax.scatter(
                float(rec.delta_auroc),
                y0 + paired_y_jitter(str(rec.cell), int(rec.fold)),
                s=19,
                marker="o",
                facecolor=color,
                edgecolor="white",
                linewidth=0.4,
                alpha=0.70,
                zorder=3,
            )

        rec = summary_idx.loc[comparison]
        mean = float(rec["mean_delta_auroc"])
        low = float(rec["hierarchical_bootstrap_ci95_low"])
        high = float(rec["hierarchical_bootstrap_ci95_high"])
        ax.errorbar(
            mean,
            y0,
            xerr=np.array([[mean - low], [high - mean]]),
            fmt="D",
            markersize=6.4,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.65,
            ecolor=INK,
            elinewidth=1.0,
            capsize=2.5,
            capthick=0.9,
            zorder=5,
        )
        ax.text(
            0.0118,
            y0,
            f"{mean:+.6f}; {int(rec['positive_cell_folds'])}/20 positive",
            ha="left",
            va="center",
            fontsize=6.25,
            fontweight="bold",
            color=color,
            zorder=6,
        )

    ax.axvline(0, color="#858585", linewidth=0.75, linestyle=(0, (3, 3)), zorder=1)
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels([display[c] for c in comparisons])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_xlim(-0.0030, 0.0205)
    ax.set_xticks([0.000, 0.004, 0.008, 0.012, 0.016, 0.020])
    ax.set_ylim(-0.43, 1.43)
    ax.set_xlabel(r"Paired $\Delta$AUROC", fontweight="bold")
    style_axis(ax)


def save_all(fig: plt.Figure) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.045)
    fig.savefig(
        OUT_STEM.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.045,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    apply_style()
    data, _gene_id, _auxiliary = source.load_locked_data()
    _macro, deltas, summary = source.build_output_tables(data)

    fig = plt.figure(figsize=(7.25, 3.15), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 0.98])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.105, right=0.965, top=0.84, bottom=0.21, wspace=0.54)

    panel_a_source = draw_panel_a(ax_a, data)
    draw_panel_b(ax_b, deltas, summary)
    save_all(fig)
    plt.close(fig)

    panel_a_source.to_csv(OUT_A, index=False)
    deltas.to_csv(OUT_B, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print(OUT_STEM.with_suffix(".png"))
    print(OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".svg"))
    print(OUT_A)
    print(OUT_B)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
