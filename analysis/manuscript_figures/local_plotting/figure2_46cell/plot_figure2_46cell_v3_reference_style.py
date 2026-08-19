#!/usr/bin/env python3
"""Figure 2 v3, organized after the information hierarchy of XPert Fig. 2."""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / ".cache"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr


DATA = HERE / "data"
OUTPUT = HERE / "outputs"

DIRECT = "#B74A2A"
REFERENCE = "#4E79A7"
GENE = "#3A9D8F"
CLASSICAL = "#8E6C8A"
NEURAL = "#345995"
STRUCTURAL = "#D17C3F"
GREY = "#A8ADB1"
INK = "#252525"
MID = "#747474"
GRID = "#E8E4DF"

CELLS = ["A375", "A549", "HT29", "MCF7"]
TISSUES = {"A375": "melanoma", "A549": "lung", "HT29": "colon", "MCF7": "breast"}
METHODS = [
    "DrugOnly", "GeneOnly", "RF_ECFP_GeneKmer",
    "XGBoostLight_ECFP_GeneKmer", "CIGER_NeuralFP_direction",
    "DeepCE_direction_strictP0", "GNN_CNN_Concat", "PRNet_direction",
    "DIRECT",
]
LABELS = {
    "DrugOnly": "Chemical-only", "GeneOnly": "Gene-only",
    "RF_ECFP_GeneKmer": "Random forest",
    "XGBoostLight_ECFP_GeneKmer": "XGBoost",
    "CIGER_NeuralFP_direction": "CIGER",
    "DeepCE_direction_strictP0": "DeepCE",
    "GNN_CNN_Concat": "GNN–CNN concat", "PRNet_direction": "PRNet",
    "DIRECT": "DIRECT",
}
COLORS = {
    "DrugOnly": REFERENCE, "GeneOnly": GENE,
    "RF_ECFP_GeneKmer": CLASSICAL, "XGBoostLight_ECFP_GeneKmer": CLASSICAL,
    "CIGER_NeuralFP_direction": NEURAL, "DeepCE_direction_strictP0": NEURAL,
    "GNN_CNN_Concat": STRUCTURAL, "PRNet_direction": NEURAL,
    "DIRECT": DIRECT,
}
METRICS = [
    ("auroc", "AUROC", (0.52, 0.93), [0.6, 0.8]),
    ("auprc", "AUPRC", (0.52, 0.93), [0.6, 0.8]),
    ("balanced_accuracy", "Balanced accuracy", (0.50, 0.84), [0.6, 0.8]),
    ("macro_f1", "Macro-F1", (0.50, 0.84), [0.6, 0.8]),
]


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.0,
        "axes.labelsize": 7.4, "axes.titlesize": 8.0,
        "axes.linewidth": 0.6, "xtick.labelsize": 6.0,
        "ytick.labelsize": 5.8, "xtick.major.size": 2.2,
        "ytick.major.size": 2.2, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none",
    })


def clean(ax: plt.Axes, grid: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(color=INK, labelcolor=INK, pad=1.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.55, zorder=0)


def panel_title(fig: plt.Figure, ax: plt.Axes, letter: str, title: str) -> None:
    box = ax.get_position()
    fig.text(box.x0, box.y1 + 0.013, letter, fontsize=11.2,
             fontweight="bold", va="bottom")
    fig.text(box.x0 + 0.025, box.y1 + 0.013, title, fontsize=9.0,
             fontweight="bold", va="bottom")


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(DATA / "direct_46cell_fold_metrics.csv"),
        pd.read_csv(DATA / "direct_46cell_summary.csv"),
        pd.read_csv(DATA / "core4_method_benchmark.csv"),
    )


def benchmark_matrix(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    benchmark: pd.DataFrame,
) -> list[list[plt.Axes]]:
    grid = spec.subgridspec(4, 4, wspace=0.16, hspace=0.20)
    axes: list[list[plt.Axes]] = []
    x = np.arange(len(METHODS))
    fold_jitter = np.linspace(-0.20, 0.20, 5)
    for ri, cell in enumerate(CELLS):
        row_axes = []
        for ci, (metric, title, limits, ticks) in enumerate(METRICS):
            ax = fig.add_subplot(grid[ri, ci])
            cell_df = benchmark[benchmark["cell"].eq(cell)]
            means = cell_df.groupby("method")[metric].mean()
            values = np.array([means.loc[m] for m in METHODS])
            colors = [COLORS[m] for m in METHODS]
            ax.bar(x, values - limits[0], bottom=limits[0], width=0.68,
                   color=colors, alpha=0.72, edgecolor=colors,
                   linewidth=0.45, zorder=2)
            for xi, method, color in zip(x, METHODS, colors):
                folds = (
                    cell_df[cell_df["method"].eq(method)]
                    .sort_values("fold")[metric].to_numpy()
                )
                ax.scatter(xi + fold_jitter, folds, s=5.8, marker="s",
                           facecolor="white", edgecolor=color,
                           linewidth=0.45, zorder=3)
            ax.set_xlim(-0.7, len(METHODS) - 0.3)
            ax.set_ylim(*limits)
            ax.set_yticks(ticks)
            ax.set_xticks([])
            if ri == 0:
                ax.set_title(title, fontweight="bold", pad=4)
            if ci == 0:
                ax.set_ylabel(f"{cell}\n{TISSUES[cell]}", rotation=0,
                              ha="right", va="center", labelpad=13,
                              fontsize=6.5, fontweight="bold")
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)
            clean(ax, "y")
            row_axes.append(ax)
        axes.append(row_axes)

    legend_handles = [Patch(facecolor=COLORS[m], edgecolor="none", label=LABELS[m]) for m in METHODS]
    left = axes[-1][0].get_position().x0
    right = axes[-1][-1].get_position().x1
    bottom = axes[-1][0].get_position().y0
    fig.legend(handles=legend_handles, loc="upper center",
               bbox_to_anchor=((left + right) / 2, bottom - 0.012),
               ncol=5, frameon=False, fontsize=5.9,
               handlelength=1.0, handletextpad=0.35, columnspacing=0.8)
    return axes


def rank_polar(ax: plt.Axes, benchmark: pd.DataFrame) -> None:
    metric_names = [m[0] for m in METRICS]
    metric_labels = [m[1] for m in METRICS]
    metric_colors = ["#E8C6B9", "#D99A83", "#C56747", "#87351F"]
    means = benchmark.groupby("method")[metric_names].mean()
    ranks = means.rank(ascending=False, method="min")
    n_methods = len(METHODS)
    theta_centres = np.linspace(0, 2 * np.pi, n_methods, endpoint=False)
    sector = 2 * np.pi / n_methods
    width = sector * 0.17
    offsets = (np.arange(4) - 1.5) * width
    for mi, method in enumerate(METHODS):
        for ki, (metric, color) in enumerate(zip(metric_names, metric_colors)):
            score = n_methods + 1 - ranks.loc[method, metric]
            ax.bar(theta_centres[mi] + offsets[ki], score, width=width * 0.92,
                   bottom=0, color=color, edgecolor="white", linewidth=0.35,
                   alpha=0.95)
    # Put a gap, rather than a method label, at 12 o'clock so the polar labels
    # cannot collide with the panel title above the axis.
    ax.set_theta_offset(np.pi / 2 - sector / 2)
    ax.set_theta_direction(-1)
    polar_labels = {
        "DrugOnly": "Chemical", "GeneOnly": "Gene-only",
        "RF_ECFP_GeneKmer": "RF", "XGBoostLight_ECFP_GeneKmer": "XGBoost",
        "CIGER_NeuralFP_direction": "CIGER", "DeepCE_direction_strictP0": "DeepCE",
        "GNN_CNN_Concat": "GNN–CNN", "PRNet_direction": "PRNet",
        "DIRECT": "DIRECT",
    }
    ax.set_xticks(theta_centres, [polar_labels[m] for m in METHODS])
    ax.tick_params(axis="x", pad=2, labelsize=5.7)
    ax.set_ylim(0, n_methods)
    ax.set_yticks([1, 3, 5, 7, 9], ["9", "7", "5", "3", "1"])
    ax.set_rlabel_position(350)
    ax.tick_params(axis="y", labelsize=5.2, pad=0)
    ax.grid(color=GRID, lw=0.5)
    ax.spines["polar"].set_visible(False)
    handles = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(metric_colors, metric_labels)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, frameon=False, fontsize=5.6, handlelength=0.9,
              handletextpad=0.3, columnspacing=0.7)


def metric_landscape(ax: plt.Axes, summary: pd.DataFrame) -> None:
    core_mask = summary["cell"].isin(CELLS)
    ax.scatter(summary.loc[~core_mask, "auroc_mean"], summary.loc[~core_mask, "auprc_mean"],
               s=23, color=DIRECT, alpha=0.82, edgecolor="white", linewidth=0.45, zorder=2)
    ax.scatter(summary.loc[core_mask, "auroc_mean"], summary.loc[core_mask, "auprc_mean"],
               s=42, marker="D", color=REFERENCE, edgecolor="white", linewidth=0.65, zorder=3)
    ax.plot([0.79, 0.985], [0.79, 0.985], color=GRID, lw=0.75, ls=(0, (3, 2)))
    offsets = {"A375": (4, -8), "A549": (4, 3), "HT29": (4, 3), "MCF7": (4, 3),
               "HUVEC": (-30, 4), "VCAP": (4, -2)}
    for _, row in summary[summary["cell"].isin(offsets)].iterrows():
        ax.annotate(row["cell"], (row["auroc_mean"], row["auprc_mean"]),
                    xytext=offsets[row["cell"]], textcoords="offset points",
                    fontsize=6.2, fontweight="bold" if row["cell"] in CELLS else "normal",
                    color=REFERENCE if row["cell"] in CELLS else INK)
    rho, p = spearmanr(summary["auroc_mean"], summary["auprc_mean"])
    ax.text(0.04, 0.95, f"ρ = {rho:.2f}; P = {p:.1e}", transform=ax.transAxes,
            va="top", fontsize=6.0)
    ax.set_xlim(0.79, 0.985)
    ax.set_ylim(0.79, 0.985)
    ax.set_xlabel("Mean AUROC")
    ax.set_ylabel("Mean AUPRC")
    ax.set_title("Metric concordance", fontweight="bold", pad=4)
    clean(ax, "both")


def support_landscape(ax: plt.Axes, summary: pd.DataFrame) -> None:
    qx = summary["chemicals"].quantile(0.75)
    qy = summary["observations"].quantile(0.75)
    x_max = summary["chemicals"].max() * 1.30
    y_max = summary["observations"].max() * 1.18
    ax.add_patch(Rectangle((qx, qy), x_max - qx, y_max - qy,
                           facecolor="#F5EFE9", edgecolor="none", zorder=0))
    core_mask = summary["cell"].isin(CELLS)
    ax.scatter(summary.loc[~core_mask, "chemicals"], summary.loc[~core_mask, "observations"],
               s=22, color="#8E969C", alpha=0.82, edgecolor="white", linewidth=0.4, zorder=2)
    ax.scatter(summary.loc[core_mask, "chemicals"], summary.loc[core_mask, "observations"],
               s=58, marker="*", color=REFERENCE, edgecolor="white", linewidth=0.6, zorder=3)
    offsets = {"A375": (-28, -12), "A549": (4, 4), "HT29": (-15, 4), "MCF7": (4, -12)}
    for _, row in summary[core_mask].iterrows():
        ax.annotate(row["cell"], (row["chemicals"], row["observations"]),
                    xytext=offsets[row["cell"]], textcoords="offset points",
                    fontsize=5.9, color=REFERENCE, fontweight="bold")
    ax.axvline(qx, color="#CFC7BF", lw=0.65, ls=(0, (3, 2)))
    ax.axhline(qy, color="#CFC7BF", lw=0.65, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(summary["chemicals"].min() * 0.8, x_max)
    ax.set_ylim(summary["observations"].min() * 0.8, y_max)
    ax.set_xlabel("Unique chemicals")
    ax.set_ylabel("Usable observations")
    ax.set_title("Reference-panel data support", fontweight="bold", pad=4)
    clean(ax, "both")


def performance_distribution(ax: plt.Axes, summary: pd.DataFrame) -> None:
    rng = np.random.default_rng(20260801)
    for pos, metric, label in [(1, "auroc_mean", "AUROC"), (0, "auprc_mean", "AUPRC")]:
        vals = summary[metric].to_numpy()
        violin = ax.violinplot(vals, positions=[pos], vert=False, widths=0.58,
                               showextrema=False)
        violin["bodies"][0].set_facecolor("#DFAE9C")
        violin["bodies"][0].set_edgecolor("none")
        violin["bodies"][0].set_alpha(0.86)
        ax.scatter(vals, pos + rng.uniform(-0.12, 0.12, len(vals)), s=10,
                   color=DIRECT, alpha=0.80, edgecolor="white", linewidth=0.3)
        core = summary[summary["cell"].isin(CELLS)]
        ax.scatter(core[metric], np.full(4, pos), s=27, marker="D",
                   color=REFERENCE, edgecolor="white", linewidth=0.45, zorder=3)
        ax.vlines(np.median(vals), pos - 0.27, pos + 0.27, color=INK, lw=1.0)
    ax.set_yticks([1, 0], ["AUROC", "AUPRC"])
    ax.set_xlim(0.79, 0.985)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Cell-level mean")
    ax.set_title("Performance distribution", fontweight="bold", pad=4)
    ax.text(0.98, 0.93, "blue: reference panel", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.8, color=REFERENCE)
    clean(ax, "x")


def main() -> None:
    set_style()
    _, summary, benchmark = load()
    OUTPUT.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14.6, 10.8), facecolor="white")
    outer = fig.add_gridspec(
        2, 2, width_ratios=[3.65, 1.25], height_ratios=[2.18, 1.0],
        left=0.085, right=0.985, top=0.945, bottom=0.075,
        wspace=0.20, hspace=0.29,
    )
    axes_a = benchmark_matrix(fig, outer[0, 0], benchmark)
    ax_b = fig.add_subplot(outer[0, 1], projection="polar")
    rank_polar(ax_b, benchmark)
    lower = outer[1, :].subgridspec(1, 3, width_ratios=[1.05, 1.05, 0.90], wspace=0.28)
    ax_c1 = fig.add_subplot(lower[0, 0])
    ax_c2 = fig.add_subplot(lower[0, 1])
    ax_c3 = fig.add_subplot(lower[0, 2])
    metric_landscape(ax_c1, summary)
    support_landscape(ax_c2, summary)
    performance_distribution(ax_c3, summary)

    panel_title(fig, axes_a[0][0], "a", "Cell-resolved benchmark across four metrics")
    panel_title(fig, ax_b, "b", "Compact rank summary")
    panel_title(fig, ax_c1, "c", "Breadth and positioning across 46 cell contexts")
    fig.text(
        0.085, 0.028,
        "a, Bars are five-fold means and squares are individual chemical-disjoint folds.  "
        "b, Radial extent encodes metric-specific model rank.  "
        "c, Each point represents one cell context; blue marks the predefined four-cell reference panel.",
        fontsize=6.2, color=MID,
    )
    for ext in ("png", "pdf", "svg"):
        path = OUTPUT / f"figure2_46cell_v3_reference_style.{ext}"
        fig.savefig(path, dpi=350 if ext == "png" else None, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
