#!/usr/bin/env python3
"""Recreate the GPT reference Figure 3 using locked real evaluation data."""

from __future__ import annotations

import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import plot_figure3_macro_interaction_geneid as source


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"
OUT_STEM = FIG_DIR / "figure3_gpt_template_real_data_v7"
OUT_A = FIG_DIR / "figure3_gpt_template_real_data_v7_panel_a_source.csv"
OUT_B = FIG_DIR / "figure3_gpt_template_real_data_v7_panel_b_source.csv"
OUT_CELL_MEANS = FIG_DIR / "figure3_gpt_template_real_data_v7_cell_means.csv"
OUT_SUMMARY = FIG_DIR / "figure3_gpt_template_real_data_v7_paired_summary.csv"

INK = "#222222"
AXIS = "#333333"
GRID = "#D5D5D5"
RAW_FACE = "#D4D4D4"
RAW_EDGE = "#737373"

DIRECT = "#FF2B10"
BILINEAR = "#E66101"
MATCHED = "#4F3D8F"
NO_OPERATOR = "#123F7A"

CELL_COLORS = {
    "A375": "#2166AC",
    "A549": "#009E49",
    "HT29": "#B32A90",
    "MCF7": "#E31A1C",
}

METHODS = ["DIRECT", "Bilinear interaction", "Matched concat", "No operator"]
METHOD_COLUMNS = {
    "DIRECT": "direct",
    "Bilinear interaction": "bilinear",
    "Matched concat": "matched_concat",
    "No operator": "no_operator",
}
METHOD_COLORS = {
    "DIRECT": DIRECT,
    "Bilinear interaction": BILINEAR,
    "Matched concat": MATCHED,
    "No operator": NO_OPERATOR,
}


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
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "axes.linewidth": 0.72,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def format_delta(value: float) -> str:
    rounded = Decimal(f"{value:.8f}").quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return f"{rounded:.4f}".replace("-", "−")


def draw_panel_a(ax: plt.Axes, ax_delta: plt.Axes, macro: pd.DataFrame) -> None:
    idx = macro.set_index("method")
    positions = {"DIRECT": 3.0, "Bilinear interaction": 2.0, "Matched concat": 1.0, "No operator": 0.0}
    labels = {
        "DIRECT": "DIRECT",
        "Bilinear interaction": "Bilinear\ninteraction",
        "Matched concat": "Matched\nconcat",
        "No operator": "No operator",
    }

    for method in METHODS:
        rec = idx.loc[method]
        mean = float(rec["mean_auroc"])
        y = positions[method]
        color = METHOD_COLORS[method]
        ax.plot([mean, 0.925], [y, y], color="#AFAFAF", linewidth=0.65, linestyle=(0, (1.5, 2.2)), zorder=1)
        ax.scatter(mean, y, s=72 if method == "DIRECT" else 62, facecolor=color, edgecolor="white", linewidth=0.65, zorder=4)
        ax.text(0.927, y, f"{mean:.4f}", ha="left", va="center", fontsize=6.4, color=INK)

    ax.set_yticks([positions[m] for m in METHODS])
    ax.set_yticklabels([labels[m] for m in METHODS])
    ax.tick_params(axis="y", length=0, pad=7)
    for tick, method in zip(ax.get_yticklabels(), METHODS, strict=True):
        tick.set_color(METHOD_COLORS[method])
        tick.set_fontweight("bold")

    ax.set_xlim(0.82, 0.94)
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92])
    ax.set_ylim(-0.35, 3.35)
    ax.grid(axis="x", color=GRID, linewidth=0.55, linestyle=(0, (2, 3)), zorder=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="x", width=0.65, length=3.0, color=AXIS)

    direct_mean = float(idx.loc["DIRECT", "mean_auroc"])
    ax_delta.set_xlim(0, 1)
    ax_delta.set_ylim(ax.get_ylim())
    ax_delta.axis("off")
    ax_delta.plot([0.04, 0.04], [-0.32, 3.32], color=AXIS, linewidth=0.72, clip_on=False)
    ax_delta.text(
        0.54,
        1.015,
        r"$\Delta$AUROC vs DIRECT",
        transform=ax_delta.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
    )
    for method in METHODS:
        mean = float(idx.loc[method, "mean_auroc"])
        text = "reference" if method == "DIRECT" else format_delta(mean - direct_mean)
        ax_delta.text(0.55, positions[method], text, ha="center", va="center", fontsize=6.3, color=INK)


def fold_x_jitter(fold: int) -> float:
    return float(np.linspace(-0.035, 0.035, 5)[fold])


def draw_gain_axis(
    ax: plt.Axes,
    deltas: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    comparison: str,
    title_color: str,
    show_ylabel: bool,
) -> pd.DataFrame:
    part = deltas.loc[deltas["comparison"].eq(comparison)].copy()
    part["cell"] = pd.Categorical(part["cell"], source.CELL_ORDER, ordered=True)
    part = part.sort_values(["cell", "fold"]).reset_index(drop=True)
    cell_means = part.groupby("cell", observed=True)["delta_auroc"].mean().reindex(source.CELL_ORDER)
    x = np.arange(len(source.CELL_ORDER), dtype=float)

    for xi, cell in zip(x, source.CELL_ORDER, strict=True):
        cell_rows = part.loc[part["cell"].astype(str).eq(cell)].sort_values("fold")
        for rec in cell_rows.itertuples(index=False):
            ax.scatter(
                xi + fold_x_jitter(int(rec.fold)),
                float(rec.delta_auroc),
                s=18,
                marker="o",
                facecolor=RAW_FACE,
                edgecolor=RAW_EDGE,
                linewidth=0.45,
                alpha=0.95,
                zorder=3,
            )
        ax.scatter(
            xi,
            float(cell_means.loc[cell]),
            s=54,
            marker="D",
            facecolor=CELL_COLORS[cell],
            edgecolor="white",
            linewidth=0.65,
            zorder=5,
        )

    rec = summary.set_index("comparison").loc[comparison]
    short_name = (
        "Bilinear − matched concat"
        if comparison.startswith("Bilinear")
        else "DIRECT − bilinear"
    )
    ax.set_title(
        f"{short_name}\n{float(rec['mean_delta_auroc']):+.4f}  ({int(rec['positive_cell_folds'])}/20 positive)",
        fontsize=6.2,
        color=title_color,
        pad=11,
        linespacing=1.12,
    )
    ax.axhline(0, color="#7F7F7F", linewidth=0.7, linestyle=(0, (3, 3)), zorder=1)
    ax.set_xlim(-0.42, 3.42)
    ax.set_ylim(-0.005, 0.015)
    ax.set_yticks([-0.005, 0.000, 0.005, 0.010, 0.015])
    ax.set_xticks(x)
    ax.set_xticklabels(source.CELL_ORDER)
    for tick, cell in zip(ax.get_xticklabels(), source.CELL_ORDER, strict=True):
        tick.set_color(CELL_COLORS[cell])
        tick.set_fontweight("bold")
    if show_ylabel:
        ax.set_ylabel(r"$\Delta$AUROC", fontweight="bold")
    ax.grid(axis="y", color=GRID, linewidth=0.55, linestyle=(0, (2.5, 2.5)), zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(width=0.65, length=2.8, color=AXIS)

    result = cell_means.rename("cell_mean_delta_auroc").reset_index()
    result["comparison"] = comparison
    return result[["comparison", "cell", "cell_mean_delta_auroc"]]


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
    macro, deltas, summary = source.build_output_tables(data)
    macro["method"] = macro["method"].replace({"DIRECT": "DIRECT", "DiRECT": "DIRECT"})
    macro = macro.rename(columns={"delta_vs_direct": "delta_vs_direct"})
    comparison_labels = {
        "DIRECT − Bilinear interaction": "DIRECT − Bilinear interaction",
        "DiRECT − Bilinear interaction": "DIRECT − Bilinear interaction",
    }
    deltas["comparison"] = deltas["comparison"].replace(comparison_labels)
    summary["comparison"] = summary["comparison"].replace(comparison_labels)
    deltas["higher_method"] = deltas["higher_method"].replace({"direct": "direct"})

    fig = plt.figure(figsize=(7.55, 4.23), facecolor="white")
    outer = fig.add_gridspec(1, 2, width_ratios=[0.47, 0.53])
    left = outer[0, 0].subgridspec(1, 2, width_ratios=[0.76, 0.24], wspace=0.12)
    right = outer[0, 1].subgridspec(1, 2, wspace=0.36)
    ax_a = fig.add_subplot(left[0, 0])
    ax_delta = fig.add_subplot(left[0, 1], sharey=ax_a)
    ax_b1 = fig.add_subplot(right[0, 0])
    ax_b2 = fig.add_subplot(right[0, 1], sharex=ax_b1, sharey=ax_b1)
    fig.subplots_adjust(left=0.13, right=0.975, top=0.79, bottom=0.19, wspace=0.40)

    # Keep the plotting rectangles aligned across panels. The two gain axes
    # also share categorical x positions and an identical y scale.
    ax_b2.tick_params(axis="y", labelleft=True)

    fig.text(0.018, 0.945, "a", ha="left", va="top", fontsize=9.5, fontweight="bold", color=INK)
    fig.text(0.055, 0.945, "Interaction-structure controls", ha="left", va="top", fontsize=8.2, fontweight="bold", color=INK)
    fig.text(0.525, 0.945, "b", ha="left", va="top", fontsize=9.5, fontweight="bold", color=INK)
    fig.text(0.582, 0.945, "Fold-matched AUROC differences", ha="left", va="top", fontsize=8.2, fontweight="bold", color=INK)

    interaction_macro = macro.loc[macro["method"].isin(METHODS)].copy()
    draw_panel_a(ax_a, ax_delta, interaction_macro)

    comparison_1 = "Bilinear interaction − Matched concat"
    comparison_2 = "DIRECT − Bilinear interaction"
    means_1 = draw_gain_axis(
        ax_b1,
        deltas,
        summary,
        comparison=comparison_1,
        title_color=BILINEAR,
        show_ylabel=True,
    )
    means_2 = draw_gain_axis(
        ax_b2,
        deltas,
        summary,
        comparison=comparison_2,
        title_color=DIRECT,
        show_ylabel=False,
    )

    fold_handle = Line2D(
        [0],
        [0],
        marker="o",
        linestyle="",
        markerfacecolor=RAW_FACE,
        markeredgecolor=RAW_EDGE,
        markeredgewidth=0.45,
        markersize=4.6,
        label="Fold (compound-disjoint; n = 5)",
    )
    mean_handle = Line2D(
        [0],
        [0],
        marker="D",
        linestyle="",
        markerfacecolor="#777777",
        markeredgecolor="white",
        markeredgewidth=0.55,
        markersize=5.8,
        label="Mean across folds",
    )
    # Use one shared bottom alignment row for the left x-axis label and the
    # right-panel legend. Both elements are figure-level artists with the same
    # vertical center, avoiding the mismatch between an axes label and legend.
    bottom_row_y = 0.105
    left_label_x = (ax_a.get_position().x0 + ax_a.get_position().x1) / 2
    right_legend_x = (ax_b1.get_position().x0 + ax_b2.get_position().x1) / 2
    fig.text(
        left_label_x,
        bottom_row_y,
        "Mean AUROC",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=INK,
    )
    fig.legend(
        handles=[fold_handle, mean_handle],
        loc="center",
        bbox_to_anchor=(right_legend_x, bottom_row_y),
        ncol=2,
        fontsize=6.1,
        handletextpad=0.45,
        columnspacing=1.8,
        borderaxespad=0,
    )

    save_all(fig)
    plt.close(fig)

    interaction_macro.to_csv(OUT_A, index=False)
    deltas.to_csv(OUT_B, index=False)
    pd.concat([means_1, means_2], ignore_index=True).to_csv(OUT_CELL_MEANS, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print(OUT_STEM.with_suffix(".png"))
    print(OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".svg"))
    print(OUT_A)
    print(OUT_B)
    print(OUT_CELL_MEANS)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
