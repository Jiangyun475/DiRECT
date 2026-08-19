#!/usr/bin/env python3
"""Plot the redesigned Figure 2 for 46 cell contexts."""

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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.stats import spearmanr


DATA_DIR = HERE / "data"
OUT_DIR = HERE / "outputs"

DIRECT = "#B74A2A"
CHEMICAL = "#4E79A7"
GENE = "#3A9D8F"
OPERATOR = "#8E6C8A"
NEURAL = "#345995"
STRUCTURAL = "#D17C3F"
INK = "#252525"
MID = "#747474"
LIGHT = "#D7D7D7"
GRID = "#E7E3DE"
CORE_CELLS = {"A375", "A549", "HT29", "MCF7"}

METHOD_ORDER = [
    "DrugOnly",
    "GeneOnly",
    "RF_ECFP_GeneKmer",
    "XGBoostLight_ECFP_GeneKmer",
    "CIGER_NeuralFP_direction",
    "DeepCE_direction_strictP0",
    "GNN_CNN_Concat",
    "PRNet_direction",
    "DIRECT",
]
METHOD_LABELS = {
    "DrugOnly": "Chemical-only",
    "GeneOnly": "Gene-only",
    "RF_ECFP_GeneKmer": "Random forest",
    "XGBoostLight_ECFP_GeneKmer": "XGBoost",
    "CIGER_NeuralFP_direction": "CIGER",
    "DeepCE_direction_strictP0": "DeepCE",
    "GNN_CNN_Concat": "GNN–CNN concat",
    "PRNet_direction": "PRNet",
    "DIRECT": "DIRECT",
}
METHOD_COLORS = {
    "DrugOnly": CHEMICAL,
    "GeneOnly": GENE,
    "RF_ECFP_GeneKmer": OPERATOR,
    "XGBoostLight_ECFP_GeneKmer": OPERATOR,
    "CIGER_NeuralFP_direction": NEURAL,
    "DeepCE_direction_strictP0": NEURAL,
    "GNN_CNN_Concat": STRUCTURAL,
    "PRNet_direction": NEURAL,
    "DIRECT": DIRECT,
}
METRICS = [
    ("auroc", "AUROC", (0.52, 0.92)),
    ("auprc", "AUPRC", (0.52, 0.92)),
    ("balanced_accuracy", "Balanced accuracy", (0.50, 0.84)),
    ("macro_f1", "Macro-F1", (0.50, 0.84)),
]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.labelsize": 8.2,
            "axes.titlesize": 9.2,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.65, zorder=0)
    ax.tick_params(color=INK, labelcolor=INK, pad=2)


def panel_title(fig: plt.Figure, ax: plt.Axes, letter: str, title: str) -> None:
    box = ax.get_position()
    y = box.y1 + 0.015
    fig.text(box.x0, y, letter, fontsize=12, fontweight="bold", va="bottom")
    fig.text(box.x0 + 0.025, y, title, fontsize=9.5, fontweight="bold", va="bottom")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folds = pd.read_csv(DATA_DIR / "direct_46cell_fold_metrics.csv")
    summary = pd.read_csv(DATA_DIR / "direct_46cell_summary.csv")
    benchmark = pd.read_csv(DATA_DIR / "core4_method_benchmark.csv")
    return folds, summary, benchmark


def draw_atlas(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    folds: pd.DataFrame,
    summary: pd.DataFrame,
) -> tuple[plt.Axes, plt.Axes]:
    inner = spec.subgridspec(1, 2, width_ratios=[1.50, 1.05], wspace=0.08)
    ax_hm = fig.add_subplot(inner[0, 0])
    ax_mean = fig.add_subplot(inner[0, 1], sharey=ax_hm)

    ordered = summary.sort_values(["auroc_mean", "cell"], ascending=[False, True])
    cells = ordered["cell"].tolist()
    matrix = (
        folds.pivot(index="cell", columns="fold", values="auroc")
        .loc[cells, list(range(5))]
        .to_numpy()
    )
    cmap = LinearSegmentedColormap.from_list(
        "direct_atlas", ["#F6F1EC", "#E3B7A7", DIRECT, "#71301F"]
    )
    image = ax_hm.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=Normalize(0.80, 0.98),
    )
    ax_hm.set_xticks(range(5), [f"F{i}" for i in range(5)])
    ax_hm.xaxis.tick_top()
    ax_hm.tick_params(axis="x", top=False, pad=3)
    ax_hm.set_yticks(range(len(cells)), cells)
    ax_hm.tick_params(axis="y", length=0, pad=3, labelsize=6.7)
    for tick, cell in zip(ax_hm.get_yticklabels(), cells):
        if cell in CORE_CELLS:
            tick.set_color(CHEMICAL)
            tick.set_fontweight("bold")
    for spine in ax_hm.spines.values():
        spine.set_visible(False)
    ax_hm.set_title("Chemical-disjoint folds", fontsize=8.1, pad=11)

    y = np.arange(len(cells))
    means = ordered["auroc_mean"].to_numpy()
    sds = ordered["auroc_sd"].to_numpy()
    colors = [CHEMICAL if cell in CORE_CELLS else DIRECT for cell in cells]
    ax_mean.hlines(y, means - sds, means + sds, color=LIGHT, lw=1.15, zorder=1)
    ax_mean.scatter(means, y, s=13, c=colors, edgecolor="white", linewidth=0.35, zorder=2)
    ax_mean.axvline(means.mean(), color=MID, lw=0.75, ls=(0, (2.5, 2.5)), zorder=0)
    ax_mean.set_xlim(0.79, 0.985)
    ax_mean.set_xticks([0.80, 0.85, 0.90, 0.95])
    ax_mean.xaxis.tick_top()
    ax_mean.tick_params(axis="x", top=False, pad=3)
    ax_mean.tick_params(axis="y", left=False, labelleft=False)
    ax_mean.set_title("Mean AUROC ± s.d.", fontsize=8.1, pad=11)
    ax_mean.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    for spine in ax_mean.spines.values():
        spine.set_visible(False)
    ax_mean.text(
        means.mean() + 0.002,
        len(cells) - 0.4,
        f"46-cell mean {means.mean():.3f}",
        fontsize=6.5,
        color=MID,
        rotation=90,
        ha="left",
        va="bottom",
    )

    cax = ax_hm.inset_axes([0.08, -0.055, 0.78, 0.012])
    cb = fig.colorbar(image, cax=cax, orientation="horizontal")
    cb.set_ticks([0.80, 0.85, 0.90, 0.95])
    cb.ax.tick_params(labelsize=6.2, length=2, pad=1)
    cb.outline.set_visible(False)
    return ax_hm, ax_mean


def draw_concordance(ax: plt.Axes, summary: pd.DataFrame) -> None:
    rest = summary[~summary["cell"].isin(CORE_CELLS)]
    core = summary[summary["cell"].isin(CORE_CELLS)]
    ax.scatter(
        rest["auroc_mean"], rest["auprc_mean"], s=24, c=DIRECT,
        alpha=0.72, edgecolor="white", linewidth=0.45, zorder=2,
    )
    ax.scatter(
        core["auroc_mean"], core["auprc_mean"], s=34, c=CHEMICAL,
        edgecolor="white", linewidth=0.6, zorder=3,
    )
    lo, hi = 0.79, 0.985
    ax.plot([lo, hi], [lo, hi], color=LIGHT, lw=0.8, ls=(0, (3, 3)), zorder=0)
    offsets = {
        "HUVEC": (-4, 5), "VCAP": (5, -1), "A375": (5, -6),
        "A549": (5, 4), "HT29": (5, -8), "MCF7": (5, 4),
    }
    for _, row in summary[summary["cell"].isin(offsets)].iterrows():
        ax.annotate(
            row["cell"], (row["auroc_mean"], row["auprc_mean"]),
            xytext=offsets[row["cell"]], textcoords="offset points",
            fontsize=6.6, color=CHEMICAL if row["cell"] in CORE_CELLS else INK,
        )
    rho, p = spearmanr(summary["auroc_mean"], summary["auprc_mean"])
    ax.text(0.04, 0.95, f"Spearman ρ = {rho:.2f}\nP = {p:.1e}",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.79, 0.985)
    ax.set_xlabel("Mean AUROC")
    ax.set_ylabel("Mean AUPRC")
    clean_axis(ax, "both")


def draw_support(ax: plt.Axes, summary: pd.DataFrame, x: str, label: str) -> None:
    rest = summary[~summary["cell"].isin(CORE_CELLS)]
    core = summary[summary["cell"].isin(CORE_CELLS)]
    ax.scatter(rest[x], rest["auroc_mean"], s=22, c=DIRECT, alpha=0.70,
               edgecolor="white", linewidth=0.4, zorder=2)
    ax.scatter(core[x], core["auroc_mean"], s=32, c=CHEMICAL,
               edgecolor="white", linewidth=0.55, zorder=3)
    lx = np.log10(summary[x].to_numpy())
    slope, intercept = np.polyfit(lx, summary["auroc_mean"], 1)
    grid = np.linspace(lx.min(), lx.max(), 100)
    ax.plot(10**grid, intercept + slope * grid, color=MID, lw=0.9, ls=(0, (3, 2)))
    rho, p = spearmanr(summary[x], summary["auroc_mean"])
    ax.text(0.04, 0.95, f"ρ = {rho:.2f}; P = {p:.2g}", transform=ax.transAxes,
            va="top", fontsize=6.8)
    ax.set_xscale("log")
    ax.set_ylim(0.79, 0.985)
    ax.set_xlabel(label)
    clean_axis(ax, "both")


def draw_benchmark(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    benchmark: pd.DataFrame,
) -> list[plt.Axes]:
    inner = spec.subgridspec(1, 4, wspace=0.16)
    axes = [fig.add_subplot(inner[0, i]) for i in range(4)]
    y = np.arange(len(METHOD_ORDER))
    for index, (ax, (metric, title, limits)) in enumerate(zip(axes, METRICS)):
        grouped = benchmark.groupby("method")[metric].agg(["mean", "sem"])
        means = np.array([grouped.loc[m, "mean"] for m in METHOD_ORDER])
        sems = np.array([grouped.loc[m, "sem"] for m in METHOD_ORDER])
        colors = [METHOD_COLORS[m] for m in METHOD_ORDER]
        ax.hlines(y, limits[0], means, color=GRID, lw=1.1, zorder=1)
        for yi, mean, error, color in zip(y, means, sems, colors):
            ax.errorbar(mean, yi, xerr=error, fmt="none", ecolor=color,
                        elinewidth=0.85, capsize=1.7, capthick=0.7, zorder=2)
        ax.scatter(means, y, s=23, c=colors, edgecolor="white",
                   linewidth=0.45, zorder=3)
        ax.set_xlim(*limits)
        ax.set_ylim(len(METHOD_ORDER) - 0.35, -0.65)
        ax.set_title(title, fontsize=8.5, pad=6)
        ax.set_xlabel("Mean across 4 cells × 5 folds", fontsize=6.8)
        ax.set_yticks(y)
        if index == 0:
            ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], fontsize=7.1)
            for tick, method in zip(ax.get_yticklabels(), METHOD_ORDER):
                if method == "DIRECT":
                    tick.set_color(DIRECT)
                    tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        clean_axis(ax, "x")
    return axes


def add_legend(fig: plt.Figure) -> None:
    handles = [
        mpl.lines.Line2D([], [], marker="o", ls="", color=DIRECT, label="DIRECT / extended cells"),
        mpl.lines.Line2D([], [], marker="o", ls="", color=CHEMICAL, label="Four reference cells / chemical-only"),
        mpl.lines.Line2D([], [], marker="o", ls="", color=GENE, label="Gene-only"),
        mpl.lines.Line2D([], [], marker="o", ls="", color=OPERATOR, label="Classical ML"),
        mpl.lines.Line2D([], [], marker="o", ls="", color=NEURAL, label="Adapted neural models"),
        mpl.lines.Line2D([], [], marker="o", ls="", color=STRUCTURAL, label="Structural reference"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.991),
               ncol=6, frameon=False, fontsize=6.9, handletextpad=0.35,
               columnspacing=0.9)


def main() -> None:
    set_style()
    folds, summary, benchmark = load_data()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14.8, 12.4), facecolor="white")
    outer = fig.add_gridspec(
        2, 2, width_ratios=[1.48, 1.0], height_ratios=[2.25, 1.0],
        left=0.075, right=0.985, top=0.945, bottom=0.065,
        wspace=0.19, hspace=0.20,
    )
    ax_hm, _ = draw_atlas(fig, outer[0, 0], folds, summary)

    right = outer[0, 1].subgridspec(2, 1, height_ratios=[1.02, 0.98], hspace=0.30)
    ax_b = fig.add_subplot(right[0, 0])
    draw_concordance(ax_b, summary)
    support_spec = right[1, 0].subgridspec(1, 2, wspace=0.28)
    ax_c1 = fig.add_subplot(support_spec[0, 0])
    ax_c2 = fig.add_subplot(support_spec[0, 1], sharey=ax_c1)
    draw_support(ax_c1, summary, "chemicals", "Unique chemicals")
    draw_support(ax_c2, summary, "observations", "Usable observations")
    ax_c1.set_ylabel("Mean AUROC")
    ax_c2.tick_params(labelleft=False)

    axes_d = draw_benchmark(fig, outer[1, :], benchmark)
    panel_title(fig, ax_hm, "a", "DIRECT performance across 46 cell contexts")
    panel_title(fig, ax_b, "b", "Metric concordance across cell contexts")
    panel_title(fig, ax_c1, "c", "Performance is not determined by data volume")
    panel_title(fig, axes_d[0], "d", "Complete benchmark in four reference cell lines")
    add_legend(fig)

    note = (
        "a–c, cell-level means from five chemical-disjoint folds; error intervals in a denote fold s.d.  "
        "d, points and error bars denote mean ± s.e.m. across 20 cell–fold evaluations."
    )
    fig.text(0.075, 0.022, note, fontsize=6.8, color=MID, ha="left")

    for suffix in ("png", "pdf", "svg"):
        path = OUT_DIR / f"figure2_46cell_v1.{suffix}"
        fig.savefig(path, dpi=350 if suffix == "png" else None, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
