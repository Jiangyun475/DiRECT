#!/usr/bin/env python3
"""Supplementary Fig. S1: complete compound-disjoint fold-level benchmark."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DIRECT_PIPELINE_ROOT", HERE.parents[3]))
OUT_ROOT = Path(os.environ.get("DIRECT_SI_OUT_ROOT", HERE.parent))
sys.path.insert(0, str(HERE))

from si_common import (  # noqa: E402
    BLUE,
    BLUE2,
    CYAN,
    CYAN2,
    GREEN,
    GRID,
    MUTED,
    PALE,
    PURPLE,
    RED,
    SOFT,
    TEAL,
    TEXT,
    add_box_strip,
    apply_style,
    panel_title,
    save_figure,
    style_axis,
)

SOURCE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure2_model_comparison/figure2_model_comparison_long.csv"
DELTA_SOURCE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure2_model_comparison/figure2_model_comparison_paired_deltas.csv"
OUT = OUT_ROOT / "figures/Supplementary_Fig_S1_complete_fold_benchmark"
DATA_OUT = OUT_ROOT / "source_data"
FOLD46_SOURCE = DATA_OUT / "S1_46cell_fold_metrics.csv"

METHODS = [
    "Chemical-only",
    "Gene-only",
    "Random forest",
    "XGBoost",
    "CIGER",
    "DeepCE",
    "GNN-CNN concat",
    "PRNet",
    "DIRECT",
]
COLORS = [SOFT, "#D6DDE4", "#AEB8C2", "#93A6B5", TEAL, CYAN, PURPLE, BLUE2, RED]
CELLS = ["A375", "A549", "HT29", "MCF7"]
LANDSCAPE_METHODS = ["CIGER", "DeepCE", "GNN-CNN concat", "PRNet", "DIRECT"]
LANDSCAPE_MARKERS = ["o", "s", "D", "^", "o"]
LANDSCAPE_COLORS = [TEAL, CYAN, PURPLE, BLUE2, RED]
CELL_TYPES = {
    "A375": "Melanoma",
    "A549": "Lung",
    "HT29": "Colorectal",
    "MCF7": "Breast",
}


def method_groups(df: pd.DataFrame, metric: str) -> list[np.ndarray]:
    return [
        df.loc[df["method_label"].eq(method), metric].dropna().to_numpy()
        for method in METHODS
    ]


def add_representative_landscapes(
    fig: plt.Figure, spec, complete: pd.DataFrame
) -> list[plt.Axes]:
    """Mean AUROC–AUPRC landscapes with across-fold uncertainty."""
    sub = spec.subgridspec(2, 2, wspace=0.28, hspace=0.38)
    axes: list[plt.Axes] = []
    for idx, cell in enumerate(CELLS):
        ax = fig.add_subplot(sub[idx // 2, idx % 2])
        cell_df = complete.loc[complete["cell"].eq(cell)]
        stats = cell_df.groupby("method_label")[["auroc", "auprc"]].agg(["mean", "std"])
        for method, marker, color in zip(
            LANDSCAPE_METHODS, LANDSCAPE_MARKERS, LANDSCAPE_COLORS
        ):
            row = stats.loc[method]
            ax.errorbar(
                row[("auroc", "mean")],
                row[("auprc", "mean")],
                xerr=row[("auroc", "std")],
                yerr=row[("auprc", "std")],
                fmt=marker,
                ms=5.0 if method == "DIRECT" else 3.8,
                mfc=color,
                mec="white",
                mew=0.45,
                ecolor=color,
                elinewidth=0.7,
                capsize=1.4,
                zorder=3,
            )
            if method == "DIRECT":
                ax.annotate(
                    "DIRECT",
                    (row[("auroc", "mean")], row[("auprc", "mean")]),
                    xytext=(7, 6),
                    textcoords="offset points",
                    fontsize=5.8,
                    color=RED,
                    fontweight="bold",
                    va="bottom",
                    ha="left",
                    zorder=5,
                    bbox={
                        "boxstyle": "round,pad=0.12",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.90,
                    },
                )
        view = stats.loc[LANDSCAPE_METHODS]
        ax.set_xlim(
            view[("auroc", "mean")].min() - 0.015,
            view[("auroc", "mean")].max() + 0.025,
        )
        ax.set_ylim(
            view[("auprc", "mean")].min() - 0.015,
            view[("auprc", "mean")].max() + 0.030,
        )
        ax.set_title(f"{cell}  ·  {CELL_TYPES[cell]}", loc="left", fontweight="bold", pad=3)
        ax.set_xlabel("AUROC")
        ax.set_ylabel("AUPRC")
        style_axis(ax, None)
        ax.grid(color=GRID, lw=0.65)
        axes.append(ax)

    handles = [
        plt.Line2D([], [], marker=marker, ls="", ms=4.5, color=color, label=method)
        for method, marker, color in zip(
            LANDSCAPE_METHODS, LANDSCAPE_MARKERS, LANDSCAPE_COLORS
        )
    ]
    left = axes[0].get_position().x0
    right = axes[1].get_position().x1
    top = axes[0].get_position().y1
    bottom = axes[-1].get_position().y0
    fig.text(left, top + 0.025, "e  Representative cell-line landscapes",
             ha="left", va="bottom", fontsize=7.6, fontweight="bold")
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=((left + right) / 2, bottom - 0.026),
        ncol=5,
        frameon=False,
        handletextpad=0.30,
        columnspacing=0.85,
    )
    return axes


def add_performance_coverage(ax: plt.Axes, fold46: pd.DataFrame) -> None:
    """Coverage across all 46 cell contexts, moved from main Figure 2c."""
    metrics = [
        ("auroc", "AUROC", "#FF2B10"),
        ("auprc", "AUPRC", "#003F8F"),
        ("f1_at_0_5", "F1 at 0.5", "#10A990"),
    ]
    means = fold46.groupby("cell")[[metric for metric, _, _ in metrics]].mean()
    for metric, label, color in metrics:
        x = np.sort(means[metric].to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", lw=1.7, color=color, label=label)
        ax.plot(np.median(x), 0.5, "o", ms=3.7, color=color,
                mec="white", mew=0.4)
    panel_title(ax, "g", "Performance coverage across 46 cell contexts")
    ax.set_xlabel("Mean score per cell context")
    ax.set_ylabel("Cumulative fraction")
    ax.set_xlim(0.72, 0.99)
    ax.set_ylim(0, 1.02)
    style_axis(ax, None)
    ax.grid(color=GRID, lw=0.65)
    ax.legend(frameon=False, loc="upper left")


def main() -> None:
    apply_style(6.8)
    df = pd.read_csv(SOURCE)
    df["method_label"] = df["method_label"].replace(
        {
            "DIRECT": "DIRECT",
            "DIRECT": "DIRECT",
            "DiRECT": "DIRECT",
            "CIGER-NeuralFP-dir": "CIGER",
            "DeepCE-dir": "DeepCE",
            "GNN-CNN concat (structural baseline; ours-ablated)": "GNN-CNN concat",
            "PRNet-dir": "PRNet",
            "XGBoostLight": "XGBoost",
        }
    )
    df = df[df["method_label"].isin(METHODS)].copy()
    complete = df.groupby("method_label").filter(lambda x: len(x) == 20)
    complete.to_csv(DATA_OUT / "S1_complete_fold_metrics.csv", index=False)
    fold46 = pd.read_csv(FOLD46_SOURCE)

    fig = plt.figure(figsize=(7.2, 12.7))
    gs = fig.add_gridspec(
        5,
        2,
        height_ratios=[1.05, 1.05, 1.42, 0.82, 0.72],
        left=0.105,
        right=0.975,
        top=0.975,
        bottom=0.07,
        hspace=0.46,
        wspace=0.34,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    add_box_strip(ax_a, method_groups(complete, "auroc"), METHODS, COLORS)
    panel_title(ax_a, "a", "AUROC across 20 cell-line–fold units")
    ax_a.set_xlabel("AUROC")
    ax_a.set_xlim(0.50, 0.93)
    style_axis(ax_a, "x")
    ax_a.axvline(0.5, color="#8E969E", ls="--", lw=0.7)

    ax_b = fig.add_subplot(gs[0, 1])
    add_box_strip(ax_b, method_groups(complete, "auprc"), METHODS, COLORS)
    panel_title(ax_b, "b", "AUPRC across 20 cell-line–fold units")
    ax_b.set_xlabel("AUPRC")
    ax_b.set_xlim(0.50, 0.93)
    style_axis(ax_b, "x")
    ax_b.axvline(0.5, color="#8E969E", ls="--", lw=0.7)

    sub = gs[1, 0].subgridspec(1, 2, wspace=0.28)
    for idx, (metric, label) in enumerate(
        [("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1")]
    ):
        ax = fig.add_subplot(sub[0, idx])
        add_box_strip(ax, method_groups(complete, metric), METHODS, COLORS)
        if idx == 0:
            panel_title(ax, "c", "Additional fold-level metrics")
        else:
            ax.set_title(" ", pad=6)
        ax.set_xlabel(label)
        ax.set_xlim(0.50, 0.91)
        style_axis(ax, "x")
        if idx == 1:
            ax.set_yticklabels([])
            ax.set_ylabel("")

    ax_d = fig.add_subplot(gs[1, 1])
    heat = (
        complete.pivot_table(index="method_label", columns="cell", values="auroc", aggfunc="mean")
        .reindex(index=METHODS, columns=CELLS)
    )
    cmap = LinearSegmentedColormap.from_list(
        "direct_si", ["#F6F8FA", PALE, GREEN, CYAN2, TEAL, BLUE]
    )
    im = ax_d.imshow(heat.to_numpy(), aspect="auto", cmap=cmap, vmin=0.50, vmax=0.92)
    panel_title(ax_d, "d", "Mean AUROC by cell line")
    ax_d.set_xticks(np.arange(len(CELLS)), CELLS)
    ax_d.set_yticks(np.arange(len(METHODS)), METHODS)
    for i in range(len(METHODS)):
        for j in range(len(CELLS)):
            value = heat.iloc[i, j]
            color = "white" if value >= 0.84 else TEXT
            ax_d.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=5.8,
                      color=color, fontweight="bold" if METHODS[i] == "DIRECT" else "normal")
    ax_d.tick_params(length=0)
    for spine in ax_d.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.040, pad=0.025)
    cbar.set_label("AUROC")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=5.8)

    add_representative_landscapes(fig, gs[2, :], complete)

    ax_e = fig.add_subplot(gs[3, :])
    direct = complete.loc[complete["method_label"].eq("DIRECT"), ["cell", "fold", "auroc"]]
    comps = ["CIGER", "DeepCE", "PRNet"]
    delta_rows = []
    positions = np.arange(len(comps))
    for pos, (comp, color) in enumerate(zip(comps, [TEAL, CYAN, PURPLE])):
        other = complete.loc[complete["method_label"].eq(comp), ["cell", "fold", "auroc"]]
        merged = direct.merge(other, on=["cell", "fold"], suffixes=("_direct", "_other"))
        merged["delta"] = merged["auroc_direct"] - merged["auroc_other"]
        merged["comparison"] = f"DIRECT − {comp}"
        delta_rows.append(merged)
        y = merged["delta"].to_numpy()
        ax_e.scatter(pos + np.linspace(-0.13, 0.13, len(y)), y, s=18, color=color,
                     alpha=0.72, edgecolor="white", linewidth=0.35, zorder=3)
        mean = y.mean()
        ci = 1.96 * y.std(ddof=1) / np.sqrt(len(y))
        ax_e.errorbar(pos, mean, yerr=ci, fmt="D", ms=5.2, color=RED,
                      mfc=RED, mec="white", mew=0.7, capsize=3, lw=1.0, zorder=4)
        positive = int((y > 0).sum())
        ax_e.text(pos, ax_e.get_ylim()[1] if False else max(y) + 0.001,
                  f"{positive}/20 positive", ha="center", va="bottom", fontsize=6.2, color=MUTED)
    delta_df = pd.concat(delta_rows, ignore_index=True)
    delta_df.to_csv(DATA_OUT / "S1_direct_paired_auroc_deltas.csv", index=False)
    panel_title(ax_e, "f", "Fold-matched AUROC differences against adapted baselines")
    ax_e.axhline(0, color="#727B84", lw=0.8, ls="--")
    ax_e.set_xticks(positions, [f"DIRECT − {x}" for x in comps])
    ax_e.set_ylabel("Paired AUROC difference")
    ax_e.set_ylim(min(-0.004, delta_df["delta"].min() - 0.002),
                  delta_df["delta"].max() + 0.006)
    style_axis(ax_e, "y")
    ax_e.text(
        0.995,
        0.03,
        "Points: matched cell-line–fold units; diamonds: mean ± 95% CI",
        transform=ax_e.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.9,
        color=MUTED,
    )

    coverage_spec = gs[4, :].subgridspec(
        1, 3, width_ratios=[0.42, 1.0, 0.42], wspace=0.0
    )
    ax_g = fig.add_subplot(coverage_spec[0, 1])
    add_performance_coverage(ax_g, fold46)

    save_figure(fig, OUT)


if __name__ == "__main__":
    main()
