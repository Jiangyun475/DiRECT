#!/usr/bin/env python3
"""Figure 2 v4: XPert Fig. 4/6-inspired rank matrix and distributions."""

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

from plot_figure2_46cell_v3_reference_style import (
    CELLS,
    COLORS,
    DIRECT,
    DATA,
    GRID,
    INK,
    LABELS,
    METHODS,
    MID,
    OUTPUT,
    clean,
    load,
    metric_landscape,
    panel_title,
    performance_distribution,
    support_landscape,
)


METRICS = [
    ("auroc", "AUROC", (0.52, 0.93), "#4E79A7"),
    ("auprc", "AUPRC", (0.52, 0.93), "#3A9D8F"),
    ("balanced_accuracy", "Balanced\naccuracy", (0.50, 0.84), "#8E6C8A"),
    ("macro_f1", "Macro-F1", (0.50, 0.84), "#D17C3F"),
]


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.0,
        "axes.labelsize": 7.4, "axes.titlesize": 8.0,
        "axes.linewidth": 0.6, "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.2, "xtick.major.size": 2.2,
        "ytick.major.size": 2.2, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none",
    })


def bubble_rank_matrix(ax: plt.Axes, benchmark: pd.DataFrame) -> None:
    summary = benchmark.groupby(["cell", "method"], as_index=False)[
        [m[0] for m in METRICS]
    ].mean()
    records = []
    for cell in CELLS:
        sub = summary[summary["cell"].eq(cell)].set_index("method")
        for metric, label, _, color in METRICS:
            ranks = sub[metric].rank(ascending=False, method="min")
            for method in METHODS:
                records.append({
                    "cell": cell, "metric": metric, "metric_label": label,
                    "metric_color": color, "method": method,
                    "rank": int(ranks.loc[method]), "value": sub.loc[method, metric],
                })
    rank_df = pd.DataFrame(records)
    x_labels = []
    x = 0
    for cell_i, cell in enumerate(CELLS):
        if cell_i % 2 == 0:
            ax.axvspan(x - 0.5, x + 3.5, color="#F7F4F1", zorder=0)
        for _, metric_label, _, _ in METRICS:
            x_labels.append(metric_label)
            x += 1
    direct_y = METHODS.index("DIRECT")
    ax.axhspan(direct_y - 0.48, direct_y + 0.48, color="#F7EDE9", zorder=0.5)

    for xi, (cell, metric_info) in enumerate(
        (cell, metric_info) for cell in CELLS for metric_info in METRICS
    ):
        metric, _, _, color = metric_info
        sub = rank_df[(rank_df["cell"].eq(cell)) & (rank_df["metric"].eq(metric))]
        for yi, method in enumerate(METHODS):
            row = sub[sub["method"].eq(method)].iloc[0]
            rank = int(row["rank"])
            size = 18 + (9 - rank) ** 1.55 * 8.2
            edge = DIRECT if method == "DIRECT" else "white"
            width = 1.15 if method == "DIRECT" else 0.45
            ax.scatter(xi, yi, s=size, color=color, alpha=0.78,
                       edgecolor=edge, linewidth=width, zorder=2)
            ax.text(xi, yi, str(rank), ha="center", va="center",
                    fontsize=4.8 if rank > 5 else 5.2,
                    color="white" if rank <= 5 else INK,
                    fontweight="bold", zorder=3)

    for boundary in [3.5, 7.5, 11.5]:
        ax.axvline(boundary, color="#C9C4BF", lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(-0.6, 15.6)
    ax.set_ylim(len(METHODS) - 0.55, -0.55)
    ax.set_xticks(np.arange(16), x_labels)
    ax.tick_params(axis="x", length=0, pad=3)
    for tick, (_, _, _, color) in zip(ax.get_xticklabels(), METRICS * 4):
        tick.set_color(color)
        tick.set_fontweight("bold")
    ax.set_yticks(np.arange(len(METHODS)), [LABELS[m] for m in METHODS])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.get_yticklabels()[-1].set_color(DIRECT)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    for ci, cell in enumerate(CELLS):
        ax.text(ci * 4 + 1.5, -0.88, cell, ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", clip_on=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Compact visual scale: unlike the reference paper, rank numerals are also
    # printed so the encoding remains interpretable in grayscale.
    legend_x = [12.5, 13.5, 14.5, 15.5]
    legend_ranks = [9, 6, 3, 1]
    for lx, rank in zip(legend_x, legend_ranks):
        size = 18 + (9 - rank) ** 1.55 * 8.2
        ax.scatter(lx, 9.45, s=size, color="#B7B7B7", edgecolor="white",
                   linewidth=0.4, clip_on=False)
        ax.text(lx, 9.45, str(rank), ha="center", va="center", fontsize=4.8,
                clip_on=False)
    ax.text(11.5, 9.45, "Rank", ha="right", va="center", fontsize=6.0,
            color=MID, clip_on=False)


def metric_boxplots(
    fig: plt.Figure,
    spec: mpl.gridspec.SubplotSpec,
    benchmark: pd.DataFrame,
) -> list[plt.Axes]:
    grid = spec.subgridspec(1, 4, wspace=0.18)
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    rng = np.random.default_rng(20260801)
    short = ["Chem", "Gene", "RF", "XGB", "CIGER", "DeepCE", "Concat", "PRNet", "DIRECT"]
    for ai, (ax, (metric, label, limits, _)) in enumerate(zip(axes, METRICS)):
        arrays = [benchmark[benchmark["method"].eq(method)][metric].dropna().to_numpy()
                  for method in METHODS]
        bp = ax.boxplot(arrays, positions=np.arange(9), widths=0.55,
                        patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "linewidth": 0.8},
                        whiskerprops={"linewidth": 0.65},
                        capprops={"linewidth": 0.65})
        for patch, method in zip(bp["boxes"], METHODS):
            patch.set_facecolor(COLORS[method])
            patch.set_edgecolor(COLORS[method])
            patch.set_alpha(0.33)
            patch.set_linewidth(0.7)
        for xi, (values, method) in enumerate(zip(arrays, METHODS)):
            jitter = rng.uniform(-0.18, 0.18, len(values))
            ax.scatter(xi + jitter, values, s=5.5, marker="s",
                       facecolor="white", edgecolor=COLORS[method],
                       linewidth=0.4, alpha=0.85, zorder=3)
        means = benchmark.groupby("method")[metric].mean()
        direct_mean = means.loc["DIRECT"]
        competitor = means.drop("DIRECT").idxmax()
        delta = direct_mean - means.loc[competitor]
        ax.text(0.03, 0.95, f"DIRECT – best alt.\n{delta:+.3f}",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=5.8, color=DIRECT, fontweight="bold")
        ax.set_ylim(*limits)
        ax.set_xlim(-0.6, 8.6)
        ax.set_title(label.replace("\n", " "), fontweight="bold", pad=4)
        ax.set_xticks(np.arange(9), short, rotation=52, ha="right")
        ax.tick_params(axis="x", length=0, pad=2, labelsize=5.4)
        if ai > 0:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        clean(ax, "y")
    return axes


def main() -> None:
    set_style()
    _, summary, benchmark = load()
    OUTPUT.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14.6, 12.0), facecolor="white")
    outer = fig.add_gridspec(
        3, 1, height_ratios=[1.15, 1.10, 1.05],
        left=0.085, right=0.985, top=0.945, bottom=0.065, hspace=0.30,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    bubble_rank_matrix(ax_a, benchmark)
    axes_b = metric_boxplots(fig, outer[1, 0], benchmark)
    lower = outer[2, 0].subgridspec(1, 3, width_ratios=[1.05, 1.05, 0.90], wspace=0.28)
    ax_c1 = fig.add_subplot(lower[0, 0])
    ax_c2 = fig.add_subplot(lower[0, 1])
    ax_c3 = fig.add_subplot(lower[0, 2])
    metric_landscape(ax_c1, summary)
    support_landscape(ax_c2, summary)
    performance_distribution(ax_c3, summary)

    panel_title(fig, ax_a, "a", "Rank landscape across cells and metrics")
    panel_title(fig, axes_b[0], "b", "Absolute performance and fold-level variation")
    panel_title(fig, ax_c1, "c", "Breadth and reference-panel positioning across 46 cell contexts")
    fig.text(
        0.085, 0.021,
        "a, Circle area and inset numerals encode within-cell, within-metric model rank; DIRECT is outlined.  "
        "b, Boxes summarize 20 matched cell–fold evaluations and open squares show individual evaluations.  "
        "c, Each point represents one cell context; blue marks the predefined reference panel.",
        fontsize=6.2, color=MID,
    )
    for ext in ("png", "pdf", "svg"):
        path = OUTPUT / f"figure2_46cell_v4_bubble_matrix.{ext}"
        fig.savefig(path, dpi=350 if ext == "png" else None, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
