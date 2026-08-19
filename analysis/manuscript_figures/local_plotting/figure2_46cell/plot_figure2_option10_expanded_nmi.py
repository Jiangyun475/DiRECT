#!/usr/bin/env python3
"""Expanded, information-dense Figure 2 using only the available benchmark data."""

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

import plot_figure2_option9_original_style as base


OUTPUT = HERE / "outputs"
INK = base.INK
MID = base.MID
GRID = base.GRID
RED = base.DIRECT
BLUE = base.REFERENCE
OTHER_CELL = "#6B7280"
REPRESENTATIVE_CELL = RED
NAVY = base.NEURAL
TEAL = base.GENE
PURPLE = base.CLASSICAL
CELLS = base.CELLS
CELL_TYPES = {
    "A375": "Melanoma",
    "A549": "Lung",
    "HT29": "Colorectal",
    "MCF7": "Breast",
}

FOLD_METRICS = [
    ("auroc", "AUROC", RED),
    ("auprc", "AUPRC", NAVY),
    ("f1_at_0_5", "F1 at 0.5", TEAL),
]


def style() -> None:
    base.set_style()
    mpl.rcParams.update({
        "font.size": 7.0,
        "axes.labelsize": 7.2,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
    })


def header(fig: plt.Figure, ax: plt.Axes, letter: str, title: str, dy: float = 0.012) -> None:
    p = ax.get_position()
    fig.text(p.x0, p.y1 + dy, letter, fontsize=11.2, fontweight="bold", va="bottom")
    fig.text(p.x0 + 0.023, p.y1 + dy, title, fontsize=8.9,
             fontweight="bold", va="bottom")


def representative_landscapes(fig, spec, benchmark: pd.DataFrame) -> list[plt.Axes]:
    gs = spec.subgridspec(1, 4, wspace=0.33)
    methods = [
        "CIGER_NeuralFP_direction", "DeepCE_direction_strictP0",
        "GNN_CNN_Concat", "PRNet_direction", "DIRECT",
    ]
    markers = ["o", "s", "D", "^", "o"]
    colors = ["#2E75B6", "#174A8B", base.STRUCTURAL, PURPLE, RED]
    axes = []
    for i, cell in enumerate(CELLS):
        ax = fig.add_subplot(gs[0, i])
        sub = benchmark[benchmark["cell"].eq(cell)]
        stats = sub.groupby("method")[["auroc", "auprc"]].agg(["mean", "std"])
        for method, marker, color in zip(methods, markers, colors):
            row = stats.loc[method]
            ax.errorbar(
                row[("auroc", "mean")], row[("auprc", "mean")],
                xerr=row[("auroc", "std")], yerr=row[("auprc", "std")],
                fmt=marker, ms=5.0 if method.endswith("V2") else 3.6,
                mfc=color, mec="white", mew=0.4, ecolor=color,
                elinewidth=0.65, capsize=1.2, zorder=3,
            )
            if method.endswith("V2"):
                ax.annotate("DIRECT", (row[("auroc", "mean")], row[("auprc", "mean")]),
                            xytext=(5, -1), textcoords="offset points",
                            fontsize=5.7, color=RED, fontweight="bold", va="center")
        view = stats.loc[methods]
        ax.set_xlim(view[("auroc", "mean")].min() - 0.012,
                    view[("auroc", "mean")].max() + 0.020)
        ax.set_ylim(view[("auprc", "mean")].min() - 0.012,
                    view[("auprc", "mean")].max() + 0.018)
        ax.set_title(f"{cell}  ·  {CELL_TYPES[cell]}", loc="left",
                     fontweight="bold", pad=8)
        ax.set_xlabel("AUROC")
        if i == 0:
            ax.set_ylabel("AUPRC")
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        axes.append(ax)
    handles = [mpl.lines.Line2D([], [], marker=m, ls="", ms=4, color=c,
                                label=base.LABELS[k])
               for k, m, c in zip(methods, markers, colors)]
    p0, p1 = axes[0].get_position(), axes[-1].get_position()
    fig.legend(handles=handles, ncol=5, frameon=False, fontsize=5.8,
               loc="upper right", bbox_to_anchor=(p1.x1, p0.y1 + 0.030),
               handletextpad=0.25, columnspacing=0.65)
    return axes


def complete_cell_profiles(fig, spec, fold: pd.DataFrame) -> list[plt.Axes]:
    """Three aligned dot profiles; every one of the 46 cell contexts is visible."""
    gs = spec.subgridspec(1, 3, wspace=0.16)
    means = fold.groupby("cell")[[m[0] for m in FOLD_METRICS]].mean()
    order = means["auroc"].sort_values(ascending=True).index.tolist()
    y = np.arange(len(order))
    axes = []
    for j, (metric, label, color) in enumerate(FOLD_METRICS):
        ax = fig.add_subplot(gs[0, j])
        vals = means.loc[order, metric].to_numpy()
        ax.hlines(y, vals.min() - 0.008, vals, color="#E7E7E7", lw=0.55, zorder=0)
        other = np.array([c not in CELLS for c in order])
        core = ~other
        ax.scatter(vals[other], y[other], s=13, color=OTHER_CELL, alpha=0.78,
                   edgecolor="white", linewidth=0.3, zorder=2)
        ax.scatter(vals[core], y[core], s=28, color=REPRESENTATIVE_CELL, marker="D",
                   edgecolor="white", linewidth=0.45, zorder=3)
        ax.axvline(vals.mean(), color="#AFAFAF", lw=0.65, ls=(0, (2, 2)))
        pad = max(0.012, (vals.max() - vals.min()) * 0.12)
        ax.set_xlim(vals.min() - pad, vals.max() + pad)
        ax.set_ylim(-0.8, len(order) - 0.2)
        ax.set_yticks(y)
        if j == 0:
            ax.set_yticklabels(order, fontsize=4.7)
            for tick in ax.get_yticklabels():
                if tick.get_text() in CELLS:
                    tick.set_color(REPRESENTATIVE_CELL)
                    tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(f"Mean {label}")
        ax.set_title(label, fontweight="bold", pad=3)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=1.5)
        axes.append(ax)
    return axes


def coverage_ecdf(ax: plt.Axes, fold: pd.DataFrame) -> None:
    means = fold.groupby("cell")[[m[0] for m in FOLD_METRICS]].mean()
    for metric, label, color in FOLD_METRICS:
        x = np.sort(means[metric].to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", lw=1.7, color=color, label=label)
        median = np.median(x)
        ax.plot(median, 0.5, "o", ms=3.7, color=color, mec="white", mew=0.4)
    ax.set_xlabel("Mean score per cell context")
    ax.set_ylabel("Cumulative fraction")
    ax.set_xlim(0.72, 0.99)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")


def scale_dependence(fig, spec, summary: pd.DataFrame) -> list[plt.Axes]:
    gs = spec.subgridspec(1, 2, wspace=0.42)
    configs = [
        ("observations", "auroc_mean", "Observations", "AUROC", RED),
        ("chemicals", "auprc_mean", "Chemicals", "AUPRC", NAVY),
    ]
    axes = []
    for i, (xcol, ycol, xlabel, ylabel, color) in enumerate(configs):
        ax = fig.add_subplot(gs[0, i])
        other = ~summary["cell"].isin(CELLS)
        core = ~other
        ax.scatter(summary.loc[other, xcol], summary.loc[other, ycol],
                   s=15, color=color, alpha=0.62, edgecolor="white", lw=0.3)
        ax.scatter(summary.loc[core, xcol], summary.loc[core, ycol],
                   s=30, color=REPRESENTATIVE_CELL, marker="D",
                   edgecolor="white", lw=0.45, zorder=3)
        rho, p = spearmanr(summary[xcol], summary[ycol])
        ax.text(0.05, 0.07, f"ρ = {rho:.2f}\nP = {p:.2g}", transform=ax.transAxes,
                va="bottom", fontsize=5.8, linespacing=1.75,
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "white",
                      "edgecolor": "#D8D8D8", "linewidth": 0.5, "alpha": 0.96})
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        axes.append(ax)
    return axes


def stability_views(fig, spec, fold: pd.DataFrame) -> list[plt.Axes]:
    gs = spec.subgridspec(1, 2, width_ratios=[1.25, 0.85], wspace=0.38)
    ax_sd = fig.add_subplot(gs[0, 0])
    cell_sd = fold.groupby("cell")[[m[0] for m in FOLD_METRICS]].std()
    arrays = [cell_sd[m[0]].to_numpy() for m in FOLD_METRICS]
    bp = ax_sd.boxplot(arrays, widths=0.52, patch_artist=True, showfliers=False,
                       medianprops={"color": INK, "lw": 0.9},
                       whiskerprops={"color": MID, "lw": 0.7},
                       capprops={"color": MID, "lw": 0.7})
    for patch, (_, _, color) in zip(bp["boxes"], FOLD_METRICS):
        patch.set_facecolor(color); patch.set_alpha(0.24); patch.set_edgecolor(color)
    rng = np.random.default_rng(12)
    for x, (values, (_, _, color)) in enumerate(zip(arrays, FOLD_METRICS), start=1):
        ax_sd.scatter(x + rng.uniform(-0.13, 0.13, len(values)), values,
                      s=6, color=color, alpha=0.45, edgecolor="none")
    ax_sd.set_xticks([1, 2, 3], [m[1] for m in FOLD_METRICS])
    ax_sd.set_ylabel("Across-fold s.d.")
    ax_sd.grid(axis="y", color=GRID, lw=0.5)
    ax_sd.spines[["top", "right"]].set_visible(False)

    ax_epoch = fig.add_subplot(gs[0, 1])
    bins = np.arange(5, 85, 5)
    ax_epoch.hist(fold["selected_epoch"], bins=bins, color=PURPLE,
                  alpha=0.78, edgecolor="white", lw=0.5)
    ax_epoch.axvline(fold["selected_epoch"].median(), color=INK, lw=0.8,
                     ls=(0, (2, 2)))
    ax_epoch.text(0.96, 0.94, f"median = {fold['selected_epoch'].median():.0f}",
                  transform=ax_epoch.transAxes, ha="right", va="top", fontsize=5.8)
    ax_epoch.set_xlabel("Selected epoch")
    ax_epoch.set_ylabel("Cell–fold runs")
    ax_epoch.grid(axis="y", color=GRID, lw=0.5)
    ax_epoch.spines[["top", "right"]].set_visible(False)
    return [ax_sd, ax_epoch]


def main() -> None:
    style()
    benchmark = pd.read_csv(HERE / "data" / "core4_method_benchmark.csv")
    fold = pd.read_csv(HERE / "data" / "direct_46cell_fold_metrics.csv")
    summary = pd.read_csv(HERE / "data" / "direct_46cell_summary.csv")
    OUTPUT.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(13.6, 13.1), facecolor="white")
    outer = fig.add_gridspec(
        4, 1, height_ratios=[1.0, 1.0, 2.6, 1.05],
        left=0.105, right=0.985, top=0.925, bottom=0.055, hspace=0.37,
    )
    axes_a = base.overall_benchmark(fig, outer[0], benchmark)
    axes_b = representative_landscapes(fig, outer[1], benchmark)
    axes_c = complete_cell_profiles(fig, outer[2], fold)
    lower = outer[3].subgridspec(1, 3, width_ratios=[0.82, 1.12, 1.22], wspace=0.35)
    ax_d = fig.add_subplot(lower[0])
    coverage_ecdf(ax_d, fold)
    axes_e = scale_dependence(fig, lower[1], summary)
    axes_f = stability_views(fig, lower[2], fold)

    base.category_legend(fig)
    header(fig, axes_a[0], "a", "Overall multi-metric benchmark", dy=0.024)
    header(fig, axes_b[0], "b", "Representative cell-line landscapes", dy=0.020)
    header(fig, axes_c[0], "c", "Complete 46-cell performance atlas")
    header(fig, ax_d, "d", "Performance coverage")
    header(fig, axes_e[0], "e", "Dependence on evaluation scale")
    header(fig, axes_f[0], "f", "Fold and training stability")

    for ext in ("pdf", "svg"):
        path = OUTPUT / f"figure2_46cell_option10_expanded_nmi.{ext}"
        fig.savefig(path, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
