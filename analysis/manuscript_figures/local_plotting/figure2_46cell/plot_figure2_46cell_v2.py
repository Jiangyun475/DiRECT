#!/usr/bin/env python3
"""Figure 2 v2: readable breadth-to-depth design without a heatmap."""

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
from matplotlib.patches import Rectangle


DATA = HERE / "data"
OUTPUT = HERE / "outputs"

DIRECT = "#B74A2A"
REFERENCE = "#4E79A7"
GENE = "#3A9D8F"
CLASSICAL = "#8E6C8A"
NEURAL = "#345995"
STRUCTURAL = "#D17C3F"
INK = "#252525"
MID = "#767676"
PALE = "#D9D4CF"
GRID = "#EAE6E1"
REFERENCE_BG = "#EDF3F8"

CORE_CELLS = ["A375", "A549", "HT29", "MCF7"]
TISSUES = {
    "A375": "melanoma",
    "A549": "lung",
    "HT29": "colon",
    "MCF7": "breast",
}

METHOD_ORDER = [
    "DrugOnly", "GeneOnly", "RF_ECFP_GeneKmer",
    "XGBoostLight_ECFP_GeneKmer", "CIGER_NeuralFP_direction",
    "DeepCE_direction_strictP0", "GNN_CNN_Concat", "PRNet_direction",
    "DIRECT",
]
METHOD_LABELS = {
    "DrugOnly": "Chemical-only", "GeneOnly": "Gene-only",
    "RF_ECFP_GeneKmer": "Random forest",
    "XGBoostLight_ECFP_GeneKmer": "XGBoost",
    "CIGER_NeuralFP_direction": "CIGER",
    "DeepCE_direction_strictP0": "DeepCE",
    "GNN_CNN_Concat": "GNN–CNN concat", "PRNet_direction": "PRNet",
    "DIRECT": "DIRECT",
}
METHOD_COLORS = {
    "DrugOnly": REFERENCE, "GeneOnly": GENE,
    "RF_ECFP_GeneKmer": CLASSICAL,
    "XGBoostLight_ECFP_GeneKmer": CLASSICAL,
    "CIGER_NeuralFP_direction": NEURAL,
    "DeepCE_direction_strictP0": NEURAL,
    "GNN_CNN_Concat": STRUCTURAL, "PRNet_direction": NEURAL,
    "DIRECT": DIRECT,
}
BENCHMARK_METRICS = [
    ("auroc", "AUROC", (0.52, 0.92)),
    ("auprc", "AUPRC", (0.52, 0.92)),
    ("balanced_accuracy", "Balanced accuracy", (0.50, 0.84)),
    ("macro_f1", "Macro-F1", (0.50, 0.84)),
]


def style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.4,
        "axes.labelsize": 8.0, "axes.titlesize": 8.8,
        "axes.linewidth": 0.65, "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.5, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none",
    })


def clean(ax: plt.Axes, grid: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(color=INK, labelcolor=INK, pad=2)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.65, zorder=0)


def add_panel_title(fig: plt.Figure, ax: plt.Axes, letter: str, title: str) -> None:
    box = ax.get_position()
    y = box.y1 + 0.013
    fig.text(box.x0, y, letter, fontsize=11.5, fontweight="bold", va="bottom")
    fig.text(box.x0 + 0.025, y, title, fontsize=9.3, fontweight="bold", va="bottom")


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folds = pd.read_csv(DATA / "direct_46cell_fold_metrics.csv")
    summary = pd.read_csv(DATA / "direct_46cell_summary.csv")
    benchmark = pd.read_csv(DATA / "core4_method_benchmark.csv")
    return folds, summary, benchmark


def draw_cell_forest(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    folds: pd.DataFrame,
    summary: pd.DataFrame,
) -> list[plt.Axes]:
    inner = spec.subgridspec(1, 2, wspace=0.12)
    axes = [fig.add_subplot(inner[0, i]) for i in range(2)]
    ordered = summary.sort_values(["auroc_mean", "cell"], ascending=[False, True])
    cells = ordered["cell"].tolist()
    y = np.arange(len(cells))
    jitter = np.linspace(-0.17, 0.17, 5)

    settings = [
        ("auroc", "auroc_mean", "auroc_sd", "AUROC"),
        ("auprc", "auprc_mean", "auprc_sd", "AUPRC"),
    ]
    for ai, (ax, (fold_metric, mean_metric, sd_metric, title)) in enumerate(zip(axes, settings)):
        for yi, cell in enumerate(cells):
            if cell in CORE_CELLS:
                ax.axhspan(yi - 0.45, yi + 0.45, color=REFERENCE_BG, zorder=0)
            values = (
                folds[folds["cell"].eq(cell)]
                .sort_values("fold")[fold_metric]
                .to_numpy()
            )
            ax.scatter(values, yi + jitter, s=7.5, color=PALE,
                       edgecolor="white", linewidth=0.25, zorder=2)
        means = ordered[mean_metric].to_numpy()
        sds = ordered[sd_metric].to_numpy()
        colors = [REFERENCE if cell in CORE_CELLS else DIRECT for cell in cells]
        ax.hlines(y, means - sds, means + sds, color=colors, lw=0.9, zorder=3)
        ax.scatter(means, y, s=21, marker="D", c=colors, edgecolor="white",
                   linewidth=0.45, zorder=4)
        ax.axvline(means.mean(), color=MID, lw=0.75, ls=(0, (3, 2)), zorder=1)
        ax.text(means.mean() + 0.0015, 45.0, f"46-cell mean {means.mean():.3f}",
                fontsize=6.2, color=MID, rotation=90, va="bottom")
        ax.set_xlim(0.79, 0.985)
        ax.set_ylim(45.6, -0.6)
        ax.set_xticks([0.80, 0.85, 0.90, 0.95])
        ax.set_xlabel(f"Mean {title} across five folds")
        ax.set_title(title, fontsize=8.8, pad=5, fontweight="bold")
        ax.set_yticks(y)
        if ai == 0:
            ax.set_yticklabels(cells)
            ax.tick_params(axis="y", length=0, pad=3)
            for tick, cell in zip(ax.get_yticklabels(), cells):
                if cell in CORE_CELLS:
                    tick.set_color(REFERENCE)
                    tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        clean(ax, "x")

    return axes


def draw_support(ax: plt.Axes, summary: pd.DataFrame) -> None:
    qx = summary["chemicals"].quantile(0.75)
    qy = summary["observations"].quantile(0.75)
    xmax = summary["chemicals"].max() * 1.35
    ymax = summary["observations"].max() * 1.20
    ax.add_patch(Rectangle((qx, qy), xmax - qx, ymax - qy,
                           facecolor="#F5EFE9", edgecolor="none", zorder=0))
    other = summary[~summary["cell"].isin(CORE_CELLS)]
    core = summary[summary["cell"].isin(CORE_CELLS)]
    ax.scatter(other["chemicals"], other["observations"], s=22,
               color="#B7B7B7", alpha=0.75, edgecolor="white",
               linewidth=0.4, zorder=2)
    ax.scatter(core["chemicals"], core["observations"], s=62, marker="*",
               color=REFERENCE, edgecolor="white", linewidth=0.6, zorder=3)
    offsets = {"A375": (-48, -18), "A549": (5, 6), "HT29": (-20, 6), "MCF7": (8, -18)}
    for _, row in core.iterrows():
        label = f"{row['cell']} · {TISSUES[row['cell']]}"
        ax.annotate(label, (row["chemicals"], row["observations"]),
                    xytext=offsets[row["cell"]], textcoords="offset points",
                    fontsize=6.5, color=REFERENCE, fontweight="bold")
    ax.text(qx * 1.05, ymax / 1.10, "Upper-quartile support in both dimensions",
            fontsize=6.4, color=MID, va="top")
    ax.axvline(qx, color="#CFC7BF", lw=0.7, ls=(0, (3, 2)))
    ax.axhline(qy, color="#CFC7BF", lw=0.7, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(summary["chemicals"].min() * 0.8, xmax)
    ax.set_ylim(summary["observations"].min() * 0.8, ymax)
    ax.set_xlabel("Unique chemicals")
    ax.set_ylabel("Usable chemical–gene observations")
    ax.set_title("Data support", fontsize=8.4, fontweight="bold", pad=5)
    clean(ax, "both")


def draw_distributions(ax: plt.Axes, summary: pd.DataFrame) -> None:
    metrics = [("auroc_mean", "AUROC", 1.0), ("auprc_mean", "AUPRC", 0.0)]
    rng = np.random.default_rng(20260801)
    for metric, label, pos in metrics:
        values = summary[metric].to_numpy()
        violin = ax.violinplot(values, positions=[pos], vert=False, widths=0.62,
                               showextrema=False, showmedians=False)
        for body in violin["bodies"]:
            body.set_facecolor("#E7C7BA")
            body.set_edgecolor("none")
            body.set_alpha(0.70)
        jitter = rng.uniform(-0.13, 0.13, len(values))
        ax.scatter(values, pos + jitter, s=12, color=DIRECT, alpha=0.65,
                   edgecolor="white", linewidth=0.3, zorder=2)
        core = summary[summary["cell"].isin(CORE_CELLS)]
        ax.scatter(core[metric], np.full(len(core), pos), s=32, marker="D",
                   color=REFERENCE, edgecolor="white", linewidth=0.5, zorder=3)
        ax.plot([np.median(values), np.median(values)], [pos - 0.29, pos + 0.29],
                color=INK, lw=1.1, zorder=4)
    ax.set_yticks([1, 0], ["AUROC", "AUPRC"])
    ax.set_xlim(0.79, 0.985)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel("Cell-level mean across five folds")
    ax.set_title("46-cell performance distribution", fontsize=8.4,
                 fontweight="bold", pad=5)
    ax.text(0.985, 1.46, "Blue diamonds: four-cell reference panel",
            ha="right", va="top", fontsize=6.4, color=REFERENCE)
    clean(ax, "x")


def draw_benchmark(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    benchmark: pd.DataFrame,
) -> list[plt.Axes]:
    inner = spec.subgridspec(1, 4, wspace=0.16)
    axes = [fig.add_subplot(inner[0, i]) for i in range(4)]
    y = np.arange(len(METHOD_ORDER))
    for ai, (ax, (metric, title, limits)) in enumerate(zip(axes, BENCHMARK_METRICS)):
        grouped = benchmark.groupby("method")[metric].agg(["mean", "sem"])
        means = np.array([grouped.loc[m, "mean"] for m in METHOD_ORDER])
        sems = np.array([grouped.loc[m, "sem"] for m in METHOD_ORDER])
        colors = [METHOD_COLORS[m] for m in METHOD_ORDER]
        ax.hlines(y, limits[0], means, color=GRID, lw=1.0, zorder=1)
        for yi, mean, error, color in zip(y, means, sems, colors):
            ax.errorbar(mean, yi, xerr=error, fmt="none", ecolor=color,
                        elinewidth=0.85, capsize=1.6, capthick=0.7, zorder=2)
        ax.scatter(means, y, s=22, c=colors, edgecolor="white",
                   linewidth=0.45, zorder=3)
        ax.set_xlim(*limits)
        ax.set_ylim(len(METHOD_ORDER) - 0.35, -0.65)
        ax.set_title(title, fontsize=8.4, fontweight="bold", pad=5)
        ax.set_xlabel("Mean across 4 cells × 5 folds", fontsize=6.5)
        ax.set_yticks(y)
        if ai == 0:
            ax.set_yticklabels([METHOD_LABELS[m] for m in METHOD_ORDER])
            for tick, method in zip(ax.get_yticklabels(), METHOD_ORDER):
                if method == "DIRECT":
                    tick.set_color(DIRECT)
                    tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        clean(ax, "x")
    return axes


def main() -> None:
    style()
    folds, summary, benchmark = load()
    OUTPUT.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(14.6, 12.0), facecolor="white")
    outer = fig.add_gridspec(
        3, 1, height_ratios=[2.55, 0.90, 1.05],
        left=0.085, right=0.985, top=0.955, bottom=0.055, hspace=0.22,
    )
    axes_a = draw_cell_forest(fig, outer[0, 0], folds, summary)
    middle = outer[1, 0].subgridspec(1, 2, width_ratios=[1.05, 0.95], wspace=0.23)
    ax_b1 = fig.add_subplot(middle[0, 0])
    ax_b2 = fig.add_subplot(middle[0, 1])
    draw_support(ax_b1, summary)
    draw_distributions(ax_b2, summary)
    axes_c = draw_benchmark(fig, outer[2, 0], benchmark)

    add_panel_title(fig, axes_a[0], "a", "Breadth across 46 cell contexts")
    add_panel_title(fig, ax_b1, "b", "Positioning the predefined four-cell reference panel")
    add_panel_title(fig, axes_c[0], "c", "Depth: complete benchmark in the four reference cell lines")
    fig.text(
        0.085, 0.018,
        "a, Pale points are individual chemical-disjoint folds; diamonds and intervals are mean ± s.d.  "
        "b, Stars identify the data-rich reference panel; blue diamonds show its location in the full performance distribution.  "
        "c, Mean ± s.e.m. across 20 matched cell–fold evaluations.",
        fontsize=6.5, color=MID,
    )

    for ext in ("png", "pdf", "svg"):
        path = OUTPUT / f"figure2_46cell_v2.{ext}"
        fig.savefig(path, dpi=350 if ext == "png" else None, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
