#!/usr/bin/env python3
"""Figure 2 v5: replace only panel a with an XPert Fig. 4c-style heatmap."""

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
from matplotlib.patches import Rectangle

from plot_figure2_46cell_v3_reference_style import (
    CELLS,
    DIRECT,
    MID,
    OUTPUT,
    load,
    metric_landscape,
    panel_title,
    performance_distribution,
    support_landscape,
)
from plot_figure2_46cell_v4_bubble_matrix import metric_boxplots, set_style


REFERENCE = "#4E79A7"


def performance_heatmap(
    fig: plt.Figure,
    ax: plt.Axes,
    folds: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    ordered = summary.sort_values(["auroc_mean", "cell"], ascending=[False, True])
    cells = ordered["cell"].tolist()
    auroc = (
        folds.pivot(index="cell", columns="fold", values="auroc")
        .loc[cells, range(5)].to_numpy()
    )
    auprc = (
        folds.pivot(index="cell", columns="fold", values="auprc")
        .loc[cells, range(5)].to_numpy()
    )
    matrix = np.column_stack([
        auroc,
        auroc.mean(axis=1),
        np.full(len(cells), np.nan),
        auprc,
        auprc.mean(axis=1),
    ])
    cmap = LinearSegmentedColormap.from_list(
        "direct_heat", ["#F7F3EF", "#EACABB", "#D98568", DIRECT, "#74301F"]
    )
    cmap.set_bad("white")
    norm = Normalize(0.79, 0.98)
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest",
                      cmap=cmap, norm=norm)

    # Mean columns are visually separated from individual folds, as in the
    # block structure of the reference heatmap.
    for x in [5, 12]:
        ax.add_patch(Rectangle((x - 0.5, -0.5), 1, len(cells), fill=False,
                               edgecolor="#5F5A55", linewidth=0.75, zorder=3))
    ax.axvline(6, color="#BDB7B1", lw=0.8, ls=(0, (3, 2)))

    xlabels = ["F0", "F1", "F2", "F3", "F4", "Mean", "",
               "F0", "F1", "F2", "F3", "F4", "Mean"]
    ax.set_xticks(np.arange(13), xlabels)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", top=False, bottom=False, pad=3, labelsize=6.4)
    ax.set_yticks(np.arange(len(cells)), cells)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=6.2)
    for tick, cell in zip(ax.get_yticklabels(), cells):
        if cell in CELLS:
            tick.set_color(REFERENCE)
            tick.set_fontweight("bold")
    for yi, cell in enumerate(cells):
        if cell in CELLS:
            ax.scatter(-0.72, yi, s=11, marker="D", color=REFERENCE,
                       edgecolor="white", linewidth=0.35, clip_on=False, zorder=4)

    ax.text(2.5, -1.65, "AUROC", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#5A4037", clip_on=False)
    ax.text(9.5, -1.65, "AUPRC", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#5A4037", clip_on=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cax = ax.inset_axes([0.28, -0.105, 0.44, 0.022])
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.80, 0.85, 0.90, 0.95])
    cbar.ax.tick_params(labelsize=5.9, length=2, pad=1)
    cbar.set_label("Fold-level performance", fontsize=6.2, labelpad=2)
    cbar.outline.set_visible(False)


def main() -> None:
    set_style()
    folds, summary, benchmark = load()
    OUTPUT.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(14.6, 12.0), facecolor="white")
    outer = fig.add_gridspec(
        3, 1, height_ratios=[1.38, 1.10, 1.05],
        left=0.085, right=0.985, top=0.935, bottom=0.065, hspace=0.32,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    performance_heatmap(fig, ax_a, folds, summary)

    # Panels b and c deliberately reuse the approved v4 implementations
    # unchanged.
    axes_b = metric_boxplots(fig, outer[1, 0], benchmark)
    lower = outer[2, 0].subgridspec(1, 3, width_ratios=[1.05, 1.05, 0.90], wspace=0.28)
    ax_c1 = fig.add_subplot(lower[0, 0])
    ax_c2 = fig.add_subplot(lower[0, 1])
    ax_c3 = fig.add_subplot(lower[0, 2])
    metric_landscape(ax_c1, summary)
    support_landscape(ax_c2, summary)
    performance_distribution(ax_c3, summary)

    panel_title(fig, ax_a, "a", "DIRECT performance across 46 cell contexts")
    panel_title(fig, axes_b[0], "b", "Absolute performance and fold-level variation")
    panel_title(fig, ax_c1, "c", "Breadth and reference-panel positioning across 46 cell contexts")
    fig.text(
        0.085, 0.021,
        "a, Rows are cell contexts and columns are individual folds plus the cell-level mean; blue diamonds identify the four-cell reference panel.  "
        "b, Boxes summarize 20 matched cell–fold evaluations and open squares show individual evaluations.  "
        "c, Each point represents one cell context.",
        fontsize=6.2, color=MID,
    )
    for ext in ("png", "pdf", "svg"):
        path = OUTPUT / f"figure2_46cell_v5_heatmap_a.{ext}"
        fig.savefig(path, dpi=350 if ext == "png" else None, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
