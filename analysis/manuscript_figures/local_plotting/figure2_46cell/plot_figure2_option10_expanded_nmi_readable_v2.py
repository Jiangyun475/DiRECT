#!/usr/bin/env python3
"""Publication-size, readable redraw of the selected option-10 Figure 2.

The original option-10 artwork used a 13.6-inch-wide canvas.  When reduced to
manuscript page width, its already small labels became difficult to read.  This
version builds the same six panels directly at full-page publication size,
increases the effective type sizes, and exports with a tight bounding box.
"""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / ".cache"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

import plot_figure2_option10_expanded_nmi as source


OUTPUT = HERE / "outputs"
OUT_STEM = "figure2_46cell_option10_expanded_nmi_readable_v2"


def readable_style() -> None:
    source.base.set_style()
    mpl.rcParams.update(
        {
            "font.size": 7.6,
            "axes.labelsize": 7.8,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.75,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
        }
    )


def enlarge_small_text(fig: plt.Figure) -> None:
    """Raise tiny annotations while keeping the dense 46-cell labels distinct."""
    for text in fig.findobj(mpl.text.Text):
        size = text.get_fontsize()
        if size < 6.4:
            text.set_fontsize(6.4)


def add_header(
    fig: plt.Figure,
    ax: plt.Axes,
    letter: str,
    title: str,
    *,
    dy: float = 0.010,
) -> None:
    box = ax.get_position()
    fig.text(box.x0, box.y1 + dy, letter, fontsize=10.5,
             fontweight="bold", va="bottom")
    fig.text(box.x0 + 0.035, box.y1 + dy, title, fontsize=8.8,
             fontweight="bold", va="bottom")


def main() -> None:
    readable_style()
    benchmark = pd.read_csv(HERE / "data" / "core4_method_benchmark.csv")
    fold = pd.read_csv(HERE / "data" / "direct_46cell_fold_metrics.csv")
    summary = pd.read_csv(HERE / "data" / "direct_46cell_summary.csv")
    OUTPUT.mkdir(exist_ok=True)

    # Build at final full-page size.  This avoids the ~45% type reduction caused
    # by shrinking the old 13.6-inch canvas to a manuscript page.
    fig = plt.figure(figsize=(8.3, 11.7), facecolor="white")
    outer = fig.add_gridspec(
        4,
        1,
        height_ratios=[1.05, 1.12, 3.05, 1.30],
        left=0.125,
        right=0.995,
        top=0.910,
        bottom=0.052,
        hspace=0.43,
    )

    axes_a = source.base.overall_benchmark(fig, outer[0], benchmark)
    axes_b = source.representative_landscapes(fig, outer[1], benchmark)
    axes_c = source.complete_cell_profiles(fig, outer[2], fold)

    lower = outer[3].subgridspec(
        1, 3, width_ratios=[0.76, 1.35, 1.52], wspace=0.40
    )
    ax_d = fig.add_subplot(lower[0])
    source.coverage_ecdf(ax_d, fold)
    axes_e = source.scale_dependence(fig, lower[1], summary)
    axes_f = source.stability_views(fig, lower[2], fold)

    source.base.category_legend(fig)
    # Keep the global legend in its own band above the panel-a heading.
    fig.legends[0].set_bbox_to_anchor((0.53, 0.989))
    add_header(fig, axes_a[0], "a", "Overall multi-metric benchmark", dy=0.010)
    add_header(fig, axes_b[0], "b", "Representative cell-line landscapes", dy=0.015)
    add_header(fig, axes_c[0], "c", "Complete 46-cell performance atlas")
    add_header(fig, ax_d, "d", "Performance coverage")
    add_header(fig, axes_e[0], "e", "Scale dependence")
    add_header(fig, axes_f[0], "f", "Training stability")

    # The left-side cell labels need a little less leading than other text but
    # remain substantially larger than in the original (4.7 pt).
    # Panels e and f contain many observations in comparatively small axes.
    # Smaller marks restore visual hierarchy and prevent the lower row from
    # looking heavier than the performance atlas above it.
    for ax in axes_e:
        for collection in ax.collections:
            sizes = collection.get_sizes()
            if len(sizes):
                collection.set_sizes(sizes * 0.58)
    for ax in axes_f:
        for collection in ax.collections:
            sizes = collection.get_sizes()
            if len(sizes):
                collection.set_sizes(sizes * 0.58)
    axes_f[0].set_xticks([1, 2, 3], ["AUROC", "AUPRC", "F1"])
    axes_f[0].tick_params(axis="x", labelsize=6.5)
    axes_f[1].set_xlabel("Selected epoch", fontsize=7.0)
    enlarge_small_text(fig)
    for tick in axes_c[0].get_yticklabels():
        tick.set_fontsize(5.6)

    for ext in ("png", "pdf", "svg"):
        path = OUTPUT / f"{OUT_STEM}.{ext}"
        kwargs = {
            "facecolor": "white",
            "bbox_inches": "tight",
            "pad_inches": 0.025,
        }
        if ext == "png":
            kwargs["dpi"] = 360
        fig.savefig(path, **kwargs)
        print(f"Wrote {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
