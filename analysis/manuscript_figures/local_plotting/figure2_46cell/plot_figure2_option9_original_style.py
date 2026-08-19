#!/usr/bin/env python3
"""Redraw Figure 2 using the visual grammar of the original manuscript draft."""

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
from scipy.stats import spearmanr


DATA = HERE / "data"
OUTPUT = HERE / "outputs"

CHEMICAL = "#1F6FD2"
GENE = "#10A990"
CLASSICAL = "#8F44A5"
NEURAL = "#003F8F"
STRUCTURAL = "#B5421E"
DIRECT = "#FF2B10"
REFERENCE = "#4E79A7"
INK = "#252525"
MID = "#777777"
GRID = "#E3E3E3"

CELLS = ["A375", "A549", "HT29", "MCF7"]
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
    "DrugOnly": CHEMICAL, "GeneOnly": GENE,
    "RF_ECFP_GeneKmer": CLASSICAL,
    "XGBoostLight_ECFP_GeneKmer": CLASSICAL,
    "CIGER_NeuralFP_direction": NEURAL,
    "DeepCE_direction_strictP0": NEURAL,
    "GNN_CNN_Concat": STRUCTURAL,
    "PRNet_direction": NEURAL,
    "DIRECT": DIRECT,
}
METRICS = [
    ("auroc", "AUROC", (0.52, 0.92), [0.6, 0.7, 0.8, 0.9]),
    ("auprc", "AUPRC", (0.52, 0.92), [0.6, 0.7, 0.8, 0.9]),
    ("balanced_accuracy", "Balanced accuracy", (0.50, 0.84), [0.5, 0.6, 0.7, 0.8]),
    ("macro_f1", "Macro-F1", (0.50, 0.84), [0.5, 0.6, 0.7, 0.8]),
]


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.4,
        "axes.labelsize": 7.8, "axes.titlesize": 8.6,
        "axes.linewidth": 0.7, "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.8, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none",
    })


def clean(ax: plt.Axes, grid: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(color=INK, labelcolor=INK, pad=2)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.65, ls=(0, (3, 3)), zorder=0)


def panel_header(fig: plt.Figure, ax: plt.Axes, letter: str, title: str) -> None:
    box = ax.get_position()
    y = box.y1 + 0.018
    fig.text(box.x0, y, letter, fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(box.x0 + 0.025, y, title, fontsize=9.4, fontweight="bold", va="bottom")


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(DATA / "core4_method_benchmark.csv"),
        pd.read_csv(DATA / "direct_46cell_summary.csv"),
    )


def overall_benchmark(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> list[plt.Axes]:
    grid = spec.subgridspec(1, 4, wspace=0.18)
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    y = np.arange(len(METHODS))
    for index, (ax, (metric, title, limits, ticks)) in enumerate(zip(axes, METRICS)):
        means = benchmark.groupby("method")[metric].mean()
        values = np.array([means.loc[m] for m in METHODS])
        colors = [COLORS[m] for m in METHODS]
        sizes = [58 if m == "DIRECT" else 38 for m in METHODS]
        ax.scatter(values, y, s=sizes, c=colors, edgecolor="white",
                   linewidth=0.55, zorder=3)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_ylim(len(METHODS) - 0.45, -0.55)
        ax.set_yticks(y)
        if index == 0:
            ax.set_yticklabels([LABELS[m] for m in METHODS])
            for tick, method in zip(ax.get_yticklabels(), METHODS):
                if method == "DIRECT":
                    tick.set_color(DIRECT)
                    tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=2.2)
        ax.set_title(title, fontsize=8.4, fontweight="bold", pad=1.5)
        clean(ax, "x")
    return axes


def category_legend(fig: plt.Figure) -> None:
    entries = [
        (CHEMICAL, "Chemical-only"), (GENE, "Gene-only"),
        (CLASSICAL, "Classical ML"), (NEURAL, "Adapted neural"),
        (STRUCTURAL, "Structural reference"), (DIRECT, "DIRECT"),
    ]
    handles = [mpl.lines.Line2D([], [], marker="o", ls="", ms=5,
                                color=color, label=label) for color, label in entries]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.982),
               ncol=6, frameon=False, fontsize=6.8,
               handletextpad=0.35, columnspacing=1.0)


def cell_landscape(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> list[plt.Axes]:
    grid = spec.subgridspec(2, 2, wspace=0.27, hspace=0.31)
    axes: list[plt.Axes] = []
    top_methods = [
        "CIGER_NeuralFP_direction", "DeepCE_direction_strictP0",
        "GNN_CNN_Concat", "PRNet_direction", "DIRECT",
    ]
    markers = {
        "CIGER_NeuralFP_direction": "o", "DeepCE_direction_strictP0": "s",
        "GNN_CNN_Concat": "D", "PRNet_direction": "^",
        "DIRECT": "o",
    }
    local_colors = {
        "CIGER_NeuralFP_direction": "#2E75B6",
        "DeepCE_direction_strictP0": "#174A8B",
        "GNN_CNN_Concat": STRUCTURAL,
        "PRNet_direction": CLASSICAL,
        "DIRECT": DIRECT,
    }
    for index, cell in enumerate(CELLS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        sub = benchmark[benchmark["cell"].eq(cell)]
        rows = []
        for method in top_methods:
            model = sub[sub["method"].eq(method)]
            rows.append({
                "method": method,
                "x": model["auroc"].mean(), "y": model["auprc"].mean(),
                "xerr": model["auroc"].std(), "yerr": model["auprc"].std(),
            })
        frame = pd.DataFrame(rows)
        xmin, xmax = frame["x"].min() - 0.012, frame["x"].max() + 0.018
        ymin, ymax = frame["y"].min() - 0.012, frame["y"].max() + 0.018
        for _, row in frame.iterrows():
            method = row["method"]
            color = local_colors[method]
            ax.errorbar(row["x"], row["y"], xerr=row["xerr"], yerr=row["yerr"],
                        fmt=markers[method], ms=5.2 if method.endswith("V2") else 4.0,
                        mfc=color, mec="white", mew=0.45, ecolor=color,
                        elinewidth=0.7, capsize=1.4, alpha=0.95, zorder=3)
            if method == "DIRECT":
                ax.annotate("DIRECT", (row["x"], row["y"]), xytext=(6, -1),
                            textcoords="offset points", fontsize=6.2,
                            color=DIRECT, fontweight="bold", va="center")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_title(cell, loc="left", fontsize=7.4, fontweight="bold", pad=2)
        if index % 2 == 0: ax.set_ylabel("AUPRC")
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(INK)
        ax.grid(color=GRID, lw=0.55, zorder=0)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        axes.append(ax)

    handles = [mpl.lines.Line2D([], [], marker=markers[m], ls="", ms=4.2,
                                color=local_colors[m], label=LABELS[m]) for m in top_methods]
    left = axes[2].get_position().x0
    right = axes[3].get_position().x1
    bottom = axes[2].get_position().y0
    fig.text((left + right) / 2, bottom - 0.027, "AUROC",
             ha="center", va="top", fontsize=7.8, color=INK)
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=((left + right) / 2, bottom - 0.047),
               ncol=5, frameon=False, fontsize=5.6,
               handletextpad=0.25, columnspacing=0.6)
    return axes


def all_cell_landscape(ax: plt.Axes, summary: pd.DataFrame) -> None:
    core = summary[summary["cell"].isin(CELLS)]
    other = summary[~summary["cell"].isin(CELLS)]
    ax.scatter(other["auroc_mean"], other["auprc_mean"], s=24,
               color=DIRECT, alpha=0.70, edgecolor="white", linewidth=0.45,
               label="Additional contexts", zorder=2)
    ax.scatter(core["auroc_mean"], core["auprc_mean"], s=43, marker="D",
               color=REFERENCE, edgecolor="white", linewidth=0.6,
               label="Four reference cells", zorder=3)
    ax.plot([0.79, 0.985], [0.79, 0.985], color=GRID, lw=0.8, ls=(0, (3, 3)))
    ax.axvline(summary["auroc_mean"].mean(), color="#B8B8B8", lw=0.65, ls=(0, (2, 2)))
    ax.axhline(summary["auprc_mean"].mean(), color="#B8B8B8", lw=0.65, ls=(0, (2, 2)))
    offsets = {
        "A375": (5, -8), "A549": (5, 4), "HT29": (5, 4), "MCF7": (5, 4),
        "HUVEC": (-34, 5), "VCAP": (5, -2),
    }
    for _, row in summary[summary["cell"].isin(offsets)].iterrows():
        is_core = row["cell"] in CELLS
        ax.annotate(row["cell"], (row["auroc_mean"], row["auprc_mean"]),
                    xytext=offsets[row["cell"]], textcoords="offset points",
                    fontsize=6.2, color=REFERENCE if is_core else INK,
                    fontweight="bold" if is_core else "normal")
    rho, p = spearmanr(summary["auroc_mean"], summary["auprc_mean"])
    ax.text(0.04, 0.96, f"n = 46\nSpearman ρ = {rho:.2f}\nP = {p:.1e}",
            transform=ax.transAxes, va="top", fontsize=6.5)
    ax.set_xlim(0.79, 0.985); ax.set_ylim(0.79, 0.985)
    ax.set_xlabel("Mean AUROC across five folds")
    ax.set_ylabel("Mean AUPRC across five folds")
    ax.spines["left"].set_visible(True); ax.spines["left"].set_color(INK)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=6.2,
              handletextpad=0.35, borderaxespad=0.3)


def main() -> None:
    set_style()
    benchmark, summary = load()
    OUTPUT.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(12.8, 8.3), facecolor="white")
    outer = fig.add_gridspec(
        2, 1, height_ratios=[0.90, 1.35],
        left=0.105, right=0.985, top=0.925, bottom=0.105,
        hspace=0.28,
    )
    axes_a = overall_benchmark(fig, outer[0, 0], benchmark)
    lower = outer[1, 0].subgridspec(1, 2, width_ratios=[1.18, 0.92], wspace=0.25)
    axes_b = cell_landscape(fig, lower[0, 0], benchmark)
    ax_c = fig.add_subplot(lower[0, 1])
    all_cell_landscape(ax_c, summary)

    category_legend(fig)
    panel_header(fig, axes_a[0], "a", "Overall multi-metric benchmark")
    panel_header(fig, axes_b[0], "b", "Cell-line performance landscape")
    panel_header(fig, ax_c, "c", "DIRECT performance across 46 cell contexts")
    fig.text(
        0.105, 0.022,
        "a, Points are unweighted means across 20 matched cell–fold evaluations.  "
        "b, Points and error bars are five-fold mean ± s.d.  "
        "c, Each point is one cell context evaluated with DIRECT; blue diamonds mark the reference panel.",
        fontsize=6.3, color=MID,
    )
    for ext in ("pdf", "svg"):
        path = OUTPUT / f"figure2_46cell_option9_original_draft_style.{ext}"
        fig.savefig(path, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
