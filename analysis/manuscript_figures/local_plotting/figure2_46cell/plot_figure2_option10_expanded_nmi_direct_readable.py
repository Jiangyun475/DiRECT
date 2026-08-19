#!/usr/bin/env python3
"""Readable DiRECT redraw retaining the selected option-10 figure width."""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / ".cache"))

import matplotlib as mpl
from matplotlib.text import Text
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_figure2_option10_expanded_nmi as source


OUTPUT = HERE / "outputs"
OUT_STEM = "figure2_46cell_option10_expanded_nmi_DiRECT_readable"


def style() -> None:
    source.style()
    # A restrained increase over the original 7.0/7.2/6.1-pt hierarchy.
    mpl.rcParams.update(
        {
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
        }
    )


def enlarge_data_markers(fig: plt.Figure, factor: float = 1.16) -> None:
    """Increase point area consistently without thickening curves or bars."""
    for ax in fig.axes:
        for collection in ax.collections:
            if isinstance(collection, mpl.collections.PathCollection):
                sizes = collection.get_sizes()
                if len(sizes):
                    collection.set_sizes(sizes * factor)
        for line in ax.lines:
            if line.get_marker() in {"o", "s", "D", "^"}:
                line.set_markersize(line.get_markersize() * factor ** 0.5)


def enlarge_legends(fig: plt.Figure) -> None:
    """Use one readable legend scale throughout the retained panels."""
    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_fontsize(8.4)
        for handle in getattr(legend, "legend_handles", []):
            if hasattr(handle, "set_markersize"):
                handle.set_markersize(6.2)
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(8.2)
            for handle in getattr(legend, "legend_handles", []):
                if hasattr(handle, "set_markersize"):
                    handle.set_markersize(6.0)


def panel_header(
    fig: plt.Figure,
    axes: list[plt.Axes],
    letter: str,
    title: str,
    *,
    letter_x: float | None = None,
    title_dy: float = 0.038,
) -> tuple[float, float, float, float]:
    """Add a borderless heading centered over its panel group."""
    x0 = min(ax.get_position().x0 for ax in axes)
    x1 = max(ax.get_position().x1 for ax in axes)
    y0 = min(ax.get_position().y0 for ax in axes)
    y1 = max(ax.get_position().y1 for ax in axes)
    heading_y = y1 + title_dy
    heading_x = x0 - 0.025 if letter_x is None else letter_x
    fig.text(
        heading_x, heading_y, letter,
        fontsize=11.5, fontweight="bold", va="center", ha="left",
    )
    fig.text(
        heading_x + 0.028, heading_y, title,
        fontsize=9.4, fontweight="bold", va="center", ha="left",
    )
    return x0, x1, y0, y1


def category_legend_below(fig: plt.Figure, axes: list[plt.Axes], y: float) -> None:
    """Place the benchmark category key below the plots, inside panel a."""
    entries = [
        (source.base.CHEMICAL, "Chemical-only"),
        (source.base.GENE, "Gene-only"),
        (source.base.CLASSICAL, "Classical ML"),
        (source.base.NEURAL, "Adapted neural"),
        (source.base.STRUCTURAL, "Structural reference"),
        (source.base.DIRECT, "DiRECT"),
    ]
    handles = [
        mpl.lines.Line2D([], [], marker="o", ls="", ms=5.5, color=color, label=label)
        for color, label in entries
    ]
    x = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(x, y),
        ncol=6, frameon=False, fontsize=8.4,
        handletextpad=0.38, columnspacing=1.15, borderaxespad=0.0,
    )


def atlas_legend_below(fig: plt.Figure, axes: list[plt.Axes], y: float) -> None:
    """Explain the atlas symbols in a centered key inside panel b."""
    handles = [
        mpl.lines.Line2D([], [], marker="o", ls="", ms=5.5,
                         color=source.OTHER_CELL, alpha=0.78,
                         label="Other cell contexts"),
        mpl.lines.Line2D([], [], marker="D", ls="", ms=5.5,
                         color=source.REPRESENTATIVE_CELL,
                         label="Representative cell lines"),
        mpl.lines.Line2D([], [], ls=(0, (2, 2)), lw=1.0,
                         color="#AFAFAF", label="Overall mean"),
    ]
    x = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(x, y),
        ncol=3, frameon=False, fontsize=8.2,
        handletextpad=0.45, columnspacing=1.35, borderaxespad=0.0,
    )


def fold_variability(ax: plt.Axes, fold: pd.DataFrame) -> None:
    """Across-fold variability, separated from the epoch distribution."""
    cell_sd = fold.groupby("cell")[[m[0] for m in source.FOLD_METRICS]].std()
    arrays = [cell_sd[m[0]].to_numpy() for m in source.FOLD_METRICS]
    bp = ax.boxplot(
        arrays, widths=0.52, patch_artist=True, showfliers=False,
        medianprops={"color": source.INK, "lw": 0.9},
        whiskerprops={"color": source.MID, "lw": 0.7},
        capprops={"color": source.MID, "lw": 0.7},
    )
    for patch, (_, _, color) in zip(bp["boxes"], source.FOLD_METRICS):
        patch.set_facecolor(color)
        patch.set_alpha(0.24)
        patch.set_edgecolor(color)
    rng = np.random.default_rng(12)
    for x, (values, (_, _, color)) in enumerate(
        zip(arrays, source.FOLD_METRICS), start=1
    ):
        ax.scatter(
            x + rng.uniform(-0.13, 0.13, len(values)), values,
            s=6, color=color, alpha=0.45, edgecolor="none",
        )
    ax.set_xticks([1, 2, 3], [m[1] for m in source.FOLD_METRICS])
    ax.set_ylabel("Across-fold s.d.")
    ax.grid(axis="y", color=source.GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def epoch_distribution(ax: plt.Axes, fold: pd.DataFrame) -> None:
    """Selected-epoch distribution as its own named panel."""
    bins = np.arange(5, 85, 5)
    ax.hist(
        fold["selected_epoch"], bins=bins, color=source.PURPLE,
        alpha=0.78, edgecolor="white", lw=0.5,
    )
    median = fold["selected_epoch"].median()
    ax.axvline(median, color=source.INK, lw=0.8, ls=(0, (2, 2)))
    ax.text(
        0.96, 0.94, f"median = {median:.0f}", transform=ax.transAxes,
        ha="right", va="top", fontsize=7.2,
    )
    ax.set_xlabel("Selected epoch")
    ax.set_ylabel("Cell–fold runs")
    ax.grid(axis="y", color=source.GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    original_set_text = Text.set_text

    def direct_set_text(self: Text, text) -> None:
        if isinstance(text, str):
            text = text.replace("DIRECT", "DiRECT")
        original_set_text(self, text)

    Text.set_text = direct_set_text
    try:
        style()
        benchmark = pd.read_csv(HERE / "data" / "core4_method_benchmark.csv")
        fold = pd.read_csv(HERE / "data" / "direct_46cell_fold_metrics.csv")
        summary = pd.read_csv(HERE / "data" / "direct_46cell_summary.csv")
        OUTPUT.mkdir(exist_ok=True)

        # Panel 2b (representative landscapes) was removed.  The retained
        # material is reflowed into three clearly separated, centered bands.
        fig = plt.figure(figsize=(13.6, 12.0), facecolor="white")
        outer = fig.add_gridspec(
            3,
            1,
            height_ratios=[1.0, 2.55, 1.18],
            left=0.095,
            right=0.990,
            top=0.930,
            bottom=0.070,
            hspace=0.62,
        )
        axes_a = source.base.overall_benchmark(fig, outer[0], benchmark)
        axes_b = source.complete_cell_profiles(fig, outer[1], fold)

        lower = outer[2].subgridspec(
            1, 3, width_ratios=[1.55, 0.92, 0.78], wspace=0.34
        )
        axes_d = source.scale_dependence(fig, lower[0], summary)
        # Enlarge the rho/P annotation boxes in panel c without changing axes text.
        for ax in axes_d:
            for text in ax.texts:
                if "ρ =" in text.get_text() and "P =" in text.get_text():
                    text.set_fontsize(7.2)
        ax_e = fig.add_subplot(lower[1])
        fold_variability(ax_e, fold)
        ax_f = fig.add_subplot(lower[2])
        epoch_distribution(ax_f, fold)

        # The two full-width panels share one exact left alignment.
        left_letter_x = 0.045
        a_span = panel_header(
            fig, axes_a, "a", "Overall multi-metric benchmark",
            letter_x=left_letter_x,
        )
        b_span = panel_header(
            fig, axes_b, "b", "Complete 46-cell performance atlas",
            letter_x=left_letter_x,
        )
        panel_header(fig, axes_d, "c", "Dependence on evaluation scale")
        panel_header(fig, [ax_e], "d", "Fold stability")
        panel_header(fig, [ax_f], "e", "Training stability")

        category_legend_below(fig, axes_a, a_span[2] - 0.040)
        atlas_legend_below(fig, axes_b, b_span[2] - 0.050)

        enlarge_data_markers(fig)
        enlarge_legends(fig)

        # Explicitly sized text in the source needs a small matching lift.
        for text in fig.findobj(Text):
            if text.get_fontsize() < 6.5:
                text.set_fontsize(6.5)
        # The 46-row label column remains dense, so use a moderate size here.
        for tick in axes_b[0].get_yticklabels():
            tick.set_fontsize(5.4)

        for ext in ("png", "pdf", "svg"):
            path = OUTPUT / f"{OUT_STEM}.{ext}"
            kwargs = {"facecolor": "white"}
            if ext == "png":
                kwargs["dpi"] = 300
            fig.savefig(path, **kwargs)
            print(f"Wrote {path}")
        plt.close(fig)
    finally:
        Text.set_text = original_set_text


if __name__ == "__main__":
    main()
