#!/usr/bin/env python3
"""Render the refined Figure 3 in an asymmetric reference-style layout.

The scientific content and locked source tables are inherited from
plot_figure3_macro_interaction_geneid.py. This version changes only the visual
hierarchy: a macro-control dot panel spans the left column, fold-matched
interaction trajectories occupy the upper right, and the aggregate Gene-ID
ladder occupies the lower right.
"""

from __future__ import annotations

import os
from decimal import Decimal, ROUND_HALF_UP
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
OUT_STEM = FIG_DIR / "figure3_macro_interaction_geneid_v2_refined"

INK = "#222222"
MUTED = "#666666"
AXIS = "#303030"
GRID = "#D7D7D7"

DIRECT = "#E31A1C"
BILINEAR = "#D95F02"
MATCHED_CONCAT = "#4F3D88"
NO_OPERATOR = "#173B78"
MORGAN = "#745F87"
GENE_ID_OPERATOR = "#4D6B8A"
GENE_ID_CONCAT = "#7892AD"

CELL_COLORS = {
    "A375": "#2166AC",
    "A549": "#1B9E77",
    "HT29": "#AE3A8E",
    "MCF7": "#E31A1C",
}

METHOD_COLORS = {
    "DIRECT": DIRECT,
    "Bilinear interaction": BILINEAR,
    "Matched concat": MATCHED_CONCAT,
    "No operator": NO_OPERATOR,
    "Morgan fingerprint encoder": MORGAN,
    "Gene-ID operator": GENE_ID_OPERATOR,
    "Gene-ID concat": GENE_ID_CONCAT,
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
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_heading(ax: plt.Axes, letter: str, title: str, *, x: float) -> None:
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
        x + 0.105,
        1.055,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color=INK,
    )


def clean_axis(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.72)
    ax.spines["bottom"].set_linewidth(0.72)
    ax.tick_params(width=0.65, length=2.7, color=AXIS)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, linestyle=(0, (3, 3)), zorder=0)
        ax.set_axisbelow(True)


def draw_group_bracket(
    ax: plt.Axes,
    *,
    y_top: float,
    y_bottom: float,
    label: str,
    x: float = -0.72,
) -> None:
    trans = ax.get_yaxis_transform()
    ax.plot([x, x], [y_bottom, y_top], transform=trans, color="#777777", linewidth=0.8, clip_on=False)
    ax.plot([x, x + 0.035], [y_top, y_top], transform=trans, color="#777777", linewidth=0.8, clip_on=False)
    ax.plot([x, x + 0.035], [y_bottom, y_bottom], transform=trans, color="#777777", linewidth=0.8, clip_on=False)
    ax.text(
        x - 0.25,
        (y_top + y_bottom) / 2,
        label,
        transform=trans,
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=MUTED,
        linespacing=1.1,
        clip_on=False,
    )


def format_four_decimals(value: float) -> str:
    rounded = Decimal(f"{value:.8f}").quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return f"{rounded:.4f}".replace("-", "−")


def draw_panel_a(ax: plt.Axes, macro: pd.DataFrame) -> None:
    panel_heading(ax, "a", "Macro-level architecture controls", x=-0.98)
    macro_idx = macro.set_index("method")
    methods = [
        "DIRECT",
        "Bilinear interaction",
        "Matched concat",
        "No operator",
        "Morgan fingerprint encoder",
        "Gene-ID operator",
        "Gene-ID concat",
    ]
    positions = {
        "DIRECT": 6.5,
        "Bilinear interaction": 5.5,
        "Matched concat": 4.5,
        "No operator": 3.5,
        "Morgan fingerprint encoder": 2.1,
        "Gene-ID operator": 1.1,
        "Gene-ID concat": 0.1,
    }
    label_alias = {
        "Morgan fingerprint encoder": "Morgan fingerprint",
    }

    for method in methods:
        rec = macro_idx.loc[method]
        mean = float(rec["mean_auroc"])
        delta = float(rec["delta_vs_direct"])
        y = positions[method]
        ax.scatter(
            mean,
            y,
            s=63 if method == "DIRECT" else 54,
            marker="o",
            facecolor=METHOD_COLORS[method],
            edgecolor="white",
            linewidth=0.65,
            zorder=4,
        )
        delta_text = "reference" if method == "DIRECT" else format_four_decimals(delta)
        ax.text(
            1.12,
            y,
            delta_text,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6.25,
            color=INK,
            clip_on=False,
        )

    ax.text(
        1.05,
        7.12,
        r"$\Delta$ vs DIRECT",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )
    ax.set_yticks([positions[m] for m in methods])
    ax.set_yticklabels([label_alias.get(m, m) for m in methods])
    ax.tick_params(axis="y", length=0, pad=6)
    for tick, method in zip(ax.get_yticklabels(), methods, strict=True):
        tick.set_color(METHOD_COLORS[method])
        tick.set_fontweight("bold")

    draw_group_bracket(ax, y_top=6.75, y_bottom=3.25, label="Interaction\nstructure")
    draw_group_bracket(ax, y_top=2.35, y_bottom=-0.15, label="Input\nrepresentation")
    ax.axhline(2.8, color="#A7A7A7", linewidth=0.55, linestyle=(0, (2.5, 2.5)), xmin=-1.10, xmax=1.30, clip_on=False)

    ax.set_xlim(0.84, 0.92)
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92])
    ax.set_ylim(-0.55, 7.45)
    ax.set_xlabel("Mean AUROC", fontweight="bold")
    clean_axis(ax, grid_axis="x")


def trajectory_x_offset(cell: str, fold: int) -> float:
    """Small fixed horizontal offset so all 20 paired paths remain visible."""
    cell_offset = {"A375": -0.030, "A549": -0.010, "HT29": 0.010, "MCF7": 0.030}[cell]
    fold_offset = float(np.linspace(-0.006, 0.006, 5)[fold])
    return cell_offset + fold_offset


def p_text(value: float) -> str:
    exponent = int(np.floor(np.log10(value)))
    coefficient = value / (10**exponent)
    return rf"$P={coefficient:.2f}\times 10^{{{exponent}}}$"


def draw_panel_b(ax: plt.Axes, data: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    panel_heading(ax, "b", "Fold-matched interaction gains by cell line", x=-0.12)
    summary_idx = summary.set_index("comparison")
    stages = ["Matched concat", "Bilinear", "DIRECT"]
    x = np.arange(3, dtype=float)

    trajectories = data[["cell", "fold"]].copy()
    trajectories["Matched concat"] = 0.0
    trajectories["Bilinear"] = data["bilinear"].astype(float) - data["matched_concat"].astype(float)
    trajectories["DIRECT"] = data["direct"].astype(float) - data["matched_concat"].astype(float)

    bilinear_rec = summary_idx.loc["Bilinear interaction − Matched concat"]
    direct_rec = summary_idx.loc["DIRECT − Bilinear interaction"]
    ax.text(
        0.24,
        0.955,
        f"Matched concat → Bilinear\n+{float(bilinear_rec['mean_delta_auroc']):.4f}  ({int(bilinear_rec['positive_cell_folds'])}/20)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=5.65,
        color=BILINEAR,
        linespacing=1.15,
    )
    ax.text(
        0.76,
        0.955,
        f"Bilinear → DIRECT\n+{float(direct_rec['mean_delta_auroc']):.4f}  ({int(direct_rec['positive_cell_folds'])}/20)",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=5.65,
        color=DIRECT,
        linespacing=1.15,
    )

    # Four small multiples prevent the 20 fold paths from competing in one axis.
    inset_positions = [
        (0.02, 0.51, 0.43, 0.31),
        (0.55, 0.51, 0.43, 0.31),
        (0.02, 0.07, 0.43, 0.31),
        (0.55, 0.07, 0.43, 0.31),
    ]
    for idx, (cell, bounds) in enumerate(zip(source.CELL_ORDER, inset_positions, strict=True)):
        sub = ax.inset_axes(bounds)
        part = trajectories.loc[trajectories["cell"].astype(str).eq(cell)].sort_values("fold")
        for _, rec in part.iterrows():
            sub.plot(
                x,
                rec[stages].to_numpy(dtype=float),
                color="#A7A7A7",
                linewidth=0.55,
                alpha=0.72,
                marker="o",
                markersize=2.0,
                markerfacecolor="white",
                markeredgecolor="#999999",
                markeredgewidth=0.35,
                zorder=2,
            )
        means = part[stages].mean(axis=0).to_numpy(dtype=float)
        sub.plot(x, means, color=CELL_COLORS[cell], linewidth=1.3, zorder=4)
        sub.scatter(
            x,
            means,
            s=17,
            marker="D",
            facecolor=CELL_COLORS[cell],
            edgecolor="white",
            linewidth=0.4,
            zorder=5,
        )
        sub.set_title(cell, loc="left", pad=1.0, fontsize=5.9, fontweight="bold", color=CELL_COLORS[cell])
        sub.axhline(0, color="#8A8A8A", linewidth=0.55, linestyle=(0, (3, 3)), zorder=1)
        sub.set_xlim(-0.15, 2.15)
        sub.set_ylim(-0.0013, 0.0180)
        sub.set_yticks([0.00, 0.01])
        sub.tick_params(axis="both", labelsize=4.8, width=0.5, length=2.0, pad=1.5)
        if idx % 2 == 1:
            sub.set_yticklabels([])
            sub.spines["left"].set_visible(False)
            sub.tick_params(axis="y", length=0)
        if idx < 2:
            sub.set_xticklabels([])
        else:
            sub.set_xticks(x)
            sub.set_xticklabels(["Matched\nconcat", "Bilinear", "DIRECT"])
        sub.spines["top"].set_visible(False)
        sub.spines["right"].set_visible(False)
        sub.spines["left"].set_linewidth(0.55)
        sub.spines["bottom"].set_linewidth(0.55)
        sub.grid(axis="y", color="#E1E1E1", linewidth=0.45, linestyle=(0, (3, 3)))
        sub.set_axisbelow(True)

    ax.text(
        -0.065,
        0.43,
        r"$\Delta$AUROC vs matched concat",
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.2,
        fontweight="bold",
        color=INK,
    )
    ax.set_axis_off()
    return trajectories


def draw_gain_arrow(ax: plt.Axes, x0: float, x1: float, y: float, label: str) -> None:
    ax.plot([x0, x0], [y - 0.006, y], color="#777777", linewidth=0.65, zorder=2)
    ax.annotate(
        "",
        xy=(x1 - 0.05, y),
        xytext=(x0, y),
        arrowprops={"arrowstyle": "-|>", "lw": 0.65, "color": "#777777", "shrinkA": 0, "shrinkB": 0},
        zorder=2,
    )
    ax.text((x0 + x1) / 2, y + 0.0012, label, ha="center", va="bottom", fontsize=6.2, color=INK)


def draw_panel_c(ax: plt.Axes, macro: pd.DataFrame) -> None:
    panel_heading(ax, "c", "Gene-identity control ladder", x=-0.24)
    macro_idx = macro.set_index("method")
    methods = ["Gene-ID concat", "Gene-ID operator", "DIRECT"]
    means = [float(macro_idx.loc[m, "mean_auroc"]) for m in methods]
    colors = [GENE_ID_CONCAT, GENE_ID_OPERATOR, DIRECT]
    x = np.arange(3)

    ax.plot(x, means, color="#202020", linewidth=0.8, zorder=2)
    for xi, mean, method, color in zip(x, means, methods, colors, strict=True):
        ax.scatter(
            xi,
            mean,
            s=68,
            marker="o",
            facecolor=color,
            edgecolor="black" if method == "DIRECT" else "white",
            linewidth=0.55,
            zorder=4,
        )
        dx = -0.10 if method == "Gene-ID concat" else 0.0
        ax.text(
            xi + dx,
            mean + 0.0040,
            f"{mean:.4f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=INK,
        )

    gain_1 = means[1] - means[0]
    gain_2 = means[2] - means[1]
    draw_gain_arrow(ax, 0.06, 0.86, 0.8840, f"+{gain_1:.4f}")
    draw_gain_arrow(ax, 1.15, 1.84, 0.8970, f"+{gain_2:.4f}")

    ax.set_xticks(x)
    ax.set_xticklabels(["Gene-ID\nconcat", "Gene-ID\noperator", "DIRECT"])
    for tick, method in zip(ax.get_xticklabels(), methods, strict=True):
        tick.set_fontweight("bold")
        if method == "DIRECT":
            tick.set_color(DIRECT)
    ax.set_xlim(-0.32, 2.32)
    ax.set_ylim(0.86, 0.902)
    ax.set_yticks([0.86, 0.87, 0.88, 0.89, 0.90])
    ax.set_ylabel("Mean AUROC", fontweight="bold")
    clean_axis(ax, grid_axis="y")


def save_all(fig: plt.Figure) -> None:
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

    fig = plt.figure(figsize=(7.35, 5.20), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[0.49, 0.51], height_ratios=[0.58, 0.42])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.265, right=0.955, top=0.91, bottom=0.12, wspace=0.83, hspace=0.72)

    draw_panel_a(ax_a, macro)
    trajectories = draw_panel_b(ax_b, data, summary)
    draw_panel_c(ax_c, macro)
    save_all(fig)
    trajectories.to_csv(FIG_DIR / "figure3_macro_interaction_geneid_v2_panel_b_trajectories.csv", index=False)
    plt.close(fig)

    print(OUT_STEM.with_suffix(".png"))
    print(OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".svg"))


if __name__ == "__main__":
    main()
