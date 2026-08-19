#!/usr/bin/env python3
"""Generate five alternative Figure 2 designs with a smaller panel a.

Panels b and c follow the accepted v3 structure.  Only panel a changes so the
alternatives can be compared on equal terms.  Outputs are vector PDF and SVG.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / ".cache"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Rectangle

import plot_figure2_46cell_v3_reference_style as base


OUTPUT = HERE / "outputs"

# A softer, XPert-inspired pastel family.  DIRECT remains the only dark warm
# accent; all competing models are quieter so the visual hierarchy is clear.
PALETTE = {
    "DrugOnly": "#B8CAD8",
    "GeneOnly": "#9FC8B3",
    "RF_ECFP_GeneKmer": "#D3C2AE",
    "XGBoostLight_ECFP_GeneKmer": "#C9B5CB",
    "CIGER_NeuralFP_direction": "#AFCBE3",
    "DeepCE_direction_strictP0": "#8FB5D8",
    "GNN_CNN_Concat": "#E1B879",
    "PRNet_direction": "#A991BD",
    "DIRECT": "#B45B4A",
}
EDGE = {method: mpl.colors.to_hex(mpl.colors.to_rgba(color)) for method, color in PALETTE.items()}
FOLD_MARKERS = ["o", "s", "^", "D"]
CELL_COLORS = {"A375": "#7A9CC6", "A549": "#83B7A0", "HT29": "#D5A15C", "MCF7": "#A98DB6"}

# Stronger version of the original project palette, used for the selected
# boxplot design.  Related neural/classical methods share a hue family but are
# still individually distinguishable.
OPTION5_PALETTE = {
    "DrugOnly": "#2F6FA3",
    "GeneOnly": "#238A78",
    "RF_ECFP_GeneKmer": "#916397",
    "XGBoostLight_ECFP_GeneKmer": "#704676",
    "CIGER_NeuralFP_direction": "#5E8DBB",
    "DeepCE_direction_strictP0": "#356D9D",
    "GNN_CNN_Concat": "#D0712F",
    "PRNet_direction": "#193F6C",
    "DIRECT": "#B53E25",
}


def method_legend(fig: plt.Figure, axes: list[plt.Axes], ncol: int = 5) -> None:
    handles = [Patch(facecolor=PALETTE[m], edgecolor="none", label=base.LABELS[m]) for m in base.METHODS]
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    bottom = min(ax.get_position().y0 for ax in axes)
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=((left + right) / 2, bottom - 0.012),
               ncol=ncol, frameon=False, fontsize=5.8,
               handlelength=1.0, handletextpad=0.3, columnspacing=0.75)


def option1_xpert_bars(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """Closest analogue to XPert: mean bars plus all matched-unit squares."""
    grid = spec.subgridspec(2, 2, wspace=0.18, hspace=0.28)
    axes: list[plt.Axes] = []
    rng = np.random.default_rng(11)
    x = np.arange(len(base.METHODS))
    for index, (metric, title, limits, ticks) in enumerate(base.METRICS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        grouped = benchmark.groupby("method")[metric]
        means = grouped.mean()
        values = np.array([means.loc[m] for m in base.METHODS])
        colors = [PALETTE[m] for m in base.METHODS]
        ax.bar(x, values - limits[0], bottom=limits[0], width=0.68,
               color=colors, edgecolor=colors, alpha=0.82, linewidth=0.5, zorder=2)
        for xi, method, color in zip(x, base.METHODS, colors):
            vals = benchmark[benchmark["method"].eq(method)][metric].to_numpy()
            jitter = rng.uniform(-0.22, 0.22, len(vals))
            ax.scatter(xi + jitter, vals, marker="s", s=5.8,
                       facecolor="white", edgecolor=color, linewidth=0.4, zorder=3)
        ax.set_xlim(-0.7, len(base.METHODS) - 0.3)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.set_xticks([])
        ax.set_title(title, fontweight="bold", pad=3)
        base.clean(ax, "y")
        axes.append(ax)
    method_legend(fig, axes)
    return axes[0], axes


def option2_forest(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """Cleveland-style summaries: most accurate comparison on common axes."""
    grid = spec.subgridspec(2, 2, wspace=0.16, hspace=0.27)
    axes: list[plt.Axes] = []
    y = np.arange(len(base.METHODS))
    for index, (metric, title, limits, _) in enumerate(base.METRICS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        grouped = benchmark.groupby("method")[metric].agg(["mean", "sem"])
        cell_means = benchmark.groupby(["method", "cell"])[metric].mean()
        for yi, method in enumerate(base.METHODS):
            mean, sem = grouped.loc[method, ["mean", "sem"]]
            color = PALETTE[method]
            ax.hlines(yi, limits[0], mean, color=base.GRID, lw=0.9, zorder=1)
            ax.errorbar(mean, yi, xerr=sem, fmt="D", ms=3.5,
                        mfc=color, mec="white", mew=0.4, ecolor=color,
                        elinewidth=0.8, capsize=1.5, zorder=3)
            for cell, marker in zip(base.CELLS, FOLD_MARKERS):
                ax.scatter(cell_means.loc[(method, cell)], yi, s=9, marker=marker,
                           facecolor="white", edgecolor=color, linewidth=0.45, zorder=2)
        ax.set_xlim(*limits)
        ax.set_ylim(len(base.METHODS) - 0.35, -0.65)
        ax.set_yticks(y)
        if index % 2 == 0:
            ax.set_yticklabels([base.LABELS[m] for m in base.METHODS])
            for tick, method in zip(ax.get_yticklabels(), base.METHODS):
                if method == "DIRECT":
                    tick.set_color(PALETTE[method]); tick.set_fontweight("bold")
        else:
            ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontweight="bold", pad=3)
        ax.set_xlabel("Mean ± s.e.m.", fontsize=6.0)
        base.clean(ax, "x")
        axes.append(ax)
    cell_handles = [mpl.lines.Line2D([], [], marker=marker, ls="", mfc="white",
                                    mec=base.MID, ms=3.7, label=cell)
                    for cell, marker in zip(base.CELLS, FOLD_MARKERS)]
    axes[1].legend(handles=cell_handles, loc="upper right", frameon=False,
                   ncol=4, fontsize=5.5, handletextpad=0.2, columnspacing=0.5)
    return axes[0], axes


def option3_heatmaps(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """Compact mean table encoded as four small, annotated heatmaps."""
    grid = spec.subgridspec(2, 2, wspace=0.18, hspace=0.27)
    axes: list[plt.Axes] = []
    cmap = LinearSegmentedColormap.from_list("soft_metric", ["#F7F4EF", "#D9C8DC", "#8F668F"])
    for index, (metric, title, limits, _) in enumerate(base.METRICS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        table = (benchmark.groupby(["method", "cell"])[metric].mean()
                 .unstack("cell").loc[base.METHODS, base.CELLS])
        image = ax.imshow(table.to_numpy(), aspect="auto", cmap=cmap,
                          norm=Normalize(*limits), interpolation="nearest")
        for yi in range(len(base.METHODS)):
            for xi in range(len(base.CELLS)):
                value = table.iloc[yi, xi]
                ax.text(xi, yi, f"{value:.2f}", ha="center", va="center",
                        fontsize=5.2, color="white" if value > limits[0] + 0.72 * (limits[1] - limits[0]) else base.INK)
        ax.add_patch(Rectangle((-0.48, len(base.METHODS) - 1.48), len(base.CELLS) - 0.04, 0.96,
                               fill=False, edgecolor=PALETTE["DIRECT"], lw=1.3))
        ax.set_xticks(range(4), base.CELLS)
        ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=2)
        ax.set_yticks(range(len(base.METHODS)))
        if index % 2 == 0:
            ax.set_yticklabels([base.LABELS[m] for m in base.METHODS])
            ax.get_yticklabels()[-1].set_color(PALETTE["DIRECT"])
            ax.get_yticklabels()[-1].set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0, pad=2)
        ax.set_title(title, fontweight="bold", pad=15)
        for spine in ax.spines.values(): spine.set_visible(False)
        cax = ax.inset_axes([1.02, 0.12, 0.018, 0.76])
        cb = fig.colorbar(image, cax=cax)
        cb.set_ticks([limits[0], limits[1]])
        cb.ax.tick_params(labelsize=4.9, length=1.5, pad=1)
        cb.outline.set_visible(False)
        axes.append(ax)
    return axes[0], axes


def option4_profiles(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """Four cell-specific metric profiles with DIRECT strongly emphasized."""
    grid = spec.subgridspec(2, 2, wspace=0.16, hspace=0.25)
    axes: list[plt.Axes] = []
    metric_names = [m[0] for m in base.METRICS]
    metric_labels = ["AUROC", "AUPRC", "Bal. acc.", "Macro-F1"]
    x = np.arange(4)
    for index, cell in enumerate(base.CELLS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        sub = benchmark[benchmark["cell"].eq(cell)]
        for method in base.METHODS:
            model = sub[sub["method"].eq(method)]
            means = model[metric_names].mean().to_numpy()
            sems = model[metric_names].sem().to_numpy()
            primary = method == "DIRECT"
            top_tier = method in {"CIGER_NeuralFP_direction", "DeepCE_direction_strictP0",
                                  "GNN_CNN_Concat", "PRNet_direction"}
            ax.plot(x, means, marker="o", ms=3.6 if primary else 2.5,
                    color=PALETTE[method] if (primary or top_tier) else "#C8C8C8",
                    lw=1.8 if primary else (0.9 if top_tier else 0.55),
                    alpha=1.0 if primary else (0.85 if top_tier else 0.55),
                    zorder=4 if primary else 2)
            if primary:
                ax.errorbar(x, means, yerr=sems, fmt="none", ecolor=PALETTE[method],
                            elinewidth=0.7, capsize=1.4, zorder=3)
        ax.set_xticks(x, metric_labels)
        ax.set_ylim(0.50, 0.94)
        ax.set_yticks([0.6, 0.8, 0.9])
        ax.set_title(f"{cell} · {base.TISSUES[cell]}", fontweight="bold", pad=3)
        if index % 2 == 1: ax.set_yticklabels([])
        base.clean(ax, "y")
        axes.append(ax)
    handles = [mpl.lines.Line2D([], [], color=PALETTE[m], marker="o", ms=3, lw=1.1,
                                label=base.LABELS[m]) for m in base.METHODS]
    left, right = axes[0].get_position().x0, axes[-1].get_position().x1
    bottom = min(ax.get_position().y0 for ax in axes)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=((left + right) / 2, bottom - 0.012),
               ncol=5, frameon=False, fontsize=5.7, handlelength=1.3,
               handletextpad=0.3, columnspacing=0.65)
    return axes[0], axes


def option5_boxplots(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """Distribution-first analogue to XPert panel c using all 20 units."""
    grid = spec.subgridspec(2, 2, wspace=0.16, hspace=0.27)
    axes: list[plt.Axes] = []
    rng = np.random.default_rng(25)
    positions = np.arange(1, len(base.METHODS) + 1)
    for index, (metric, title, limits, _) in enumerate(base.METRICS):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        arrays = [benchmark[benchmark["method"].eq(m)][metric].to_numpy() for m in base.METHODS]
        ax.axhspan(len(base.METHODS) - 0.42, len(base.METHODS) + 0.42,
                   color="#F7E8E2", zorder=0)
        bp = ax.boxplot(arrays, positions=positions, vert=False, widths=0.58,
                        patch_artist=True, showfliers=False,
                        medianprops={"color": "#FFFFFF", "linewidth": 1.0},
                        whiskerprops={"color": base.MID, "linewidth": 0.85},
                        capprops={"color": base.MID, "linewidth": 0.85})
        for patch, method in zip(bp["boxes"], base.METHODS):
            color = OPTION5_PALETTE[method]
            patch.set_facecolor(color); patch.set_edgecolor(color)
            patch.set_alpha(0.88); patch.set_linewidth(0.8)
        for method_index, method in enumerate(base.METHODS):
            for artist in bp["whiskers"][2 * method_index:2 * method_index + 2]:
                artist.set_color(OPTION5_PALETTE[method])
            for artist in bp["caps"][2 * method_index:2 * method_index + 2]:
                artist.set_color(OPTION5_PALETTE[method])
        cell_offsets = dict(zip(base.CELLS, [-0.15, -0.05, 0.05, 0.15]))
        for yi, (method, vals) in enumerate(zip(base.METHODS, arrays), start=1):
            color = OPTION5_PALETTE[method]
            # All 20 matched units remain visible, but use one quiet encoding
            # so they do not compete with the cell-level summaries.
            ax.scatter(vals, yi + rng.uniform(-0.20, 0.20, len(vals)), s=4.2,
                       marker="o", facecolor="#4E4E4E", edgecolor="none",
                       alpha=0.38, zorder=3)
            for cell, marker in zip(base.CELLS, FOLD_MARKERS):
                cell_vals = (benchmark[
                    benchmark["method"].eq(method) & benchmark["cell"].eq(cell)
                ].sort_values("fold")[metric].to_numpy())
                ax.scatter(np.mean(cell_vals), yi + cell_offsets[cell], s=17,
                           marker=marker, facecolor="white",
                           edgecolor=base.REFERENCE, linewidth=0.85, zorder=4)
        ax.set_xlim(*limits)
        ax.set_ylim(len(base.METHODS) + 0.6, 0.4)
        ax.set_yticks(positions)
        if index % 2 == 0:
            ax.set_yticklabels([base.LABELS[m] for m in base.METHODS])
            ax.get_yticklabels()[-1].set_color(OPTION5_PALETTE["DIRECT"])
            ax.get_yticklabels()[-1].set_fontweight("bold")
        else:
            ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontweight="bold", pad=3)
        ax.set_xlabel("20 matched cell–fold units", fontsize=5.9)
        base.clean(ax, "x")
        axes.append(ax)
    cell_handles = [
        mpl.lines.Line2D([], [], marker=marker, ls="", ms=4.2,
                         markerfacecolor="white", markeredgecolor=base.REFERENCE,
                         markeredgewidth=0.8,
                         label=f"{cell} · {base.TISSUES[cell]}")
        for cell, marker in zip(base.CELLS, FOLD_MARKERS)
    ]
    left = axes[0].get_position().x0
    right = axes[-1].get_position().x1
    bottom = min(ax.get_position().y0 for ax in axes)
    legend = fig.legend(handles=cell_handles, loc="upper center",
                        bbox_to_anchor=((left + right) / 2, bottom - 0.055),
                        ncol=4, frameon=False, fontsize=6.2,
                        handletextpad=0.35, columnspacing=1.1)
    for text in legend.get_texts():
        text.set_color(base.REFERENCE)
        text.set_fontweight("bold")
    return axes[0], axes


def option6_4x4_dotmatrix(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """A restrained 4-cell × 4-metric matrix using mean ± fold s.d."""
    grid = spec.subgridspec(4, 4, wspace=0.15, hspace=0.18)
    axes: list[plt.Axes] = []
    x = np.arange(len(base.METHODS))
    for row, cell in enumerate(base.CELLS):
        cell_df = benchmark[benchmark["cell"].eq(cell)]
        for col, (metric, title, limits, ticks) in enumerate(base.METRICS):
            ax = fig.add_subplot(grid[row, col])
            ax.axvspan(7.55, 8.45, color="#F7E8E2", zorder=0)
            grouped = cell_df.groupby("method")[metric].agg(["mean", "std"])
            ordered_means = np.array([grouped.loc[m, "mean"] for m in base.METHODS])
            ax.plot(x, ordered_means, color="#D8D3CE", lw=0.65, zorder=1)
            for xi, method in enumerate(base.METHODS):
                mean = grouped.loc[method, "mean"]
                sd = grouped.loc[method, "std"]
                color = OPTION5_PALETTE[method]
                is_direct = method == "DIRECT"
                ax.errorbar(
                    xi, mean, yerr=sd, fmt="D" if is_direct else "o",
                    ms=4.5 if is_direct else 3.0,
                    mfc=color, mec="white", mew=0.45,
                    ecolor=color, elinewidth=0.75 if is_direct else 0.55,
                    capsize=1.5 if is_direct else 1.1,
                    capthick=0.7, alpha=1.0 if is_direct else 0.88,
                    zorder=3 if is_direct else 2,
                )
            ax.set_xlim(-0.55, len(base.METHODS) - 0.45)
            ax.set_ylim(*limits)
            ax.set_xticks([])
            ax.set_yticks(ticks)
            if row == 0:
                ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)
            if col == 0:
                ax.set_ylabel(
                    f"{cell}\n{base.TISSUES[cell]}", rotation=0,
                    ha="right", va="center", labelpad=12,
                    fontsize=6.3, fontweight="bold", color=base.REFERENCE,
                )
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)
            base.clean(ax, "y")
            axes.append(ax)

    handles = [
        mpl.lines.Line2D([], [], marker="D" if m == "DIRECT" else "o",
                         ls="", ms=4.0 if m == "DIRECT" else 3.2,
                         markerfacecolor=OPTION5_PALETTE[m], markeredgecolor="white",
                         label=base.LABELS[m])
        for m in base.METHODS
    ]
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    bottom = min(ax.get_position().y0 for ax in axes)
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=((left + right) / 2, bottom - 0.010),
               ncol=5, frameon=False, fontsize=5.7,
               handletextpad=0.3, columnspacing=0.75)
    return axes[0], axes


def option7_4x4_boxmatrix(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """A high-contrast 4 × 4 matrix of compact five-fold boxplots."""
    grid = spec.subgridspec(4, 4, wspace=0.15, hspace=0.18)
    axes: list[plt.Axes] = []
    x = np.arange(1, len(base.METHODS) + 1)
    jitter = np.linspace(-0.18, 0.18, 5)
    for row, cell in enumerate(base.CELLS):
        cell_df = benchmark[benchmark["cell"].eq(cell)]
        for col, (metric, title, limits, ticks) in enumerate(base.METRICS):
            ax = fig.add_subplot(grid[row, col])
            ax.axvspan(8.55, 9.45, color="#F3DCD4", zorder=0)
            arrays = [
                cell_df[cell_df["method"].eq(method)].sort_values("fold")[metric].to_numpy()
                for method in base.METHODS
            ]
            bp = ax.boxplot(
                arrays, positions=x, widths=0.62, patch_artist=True,
                showfliers=False,
                medianprops={"color": "#FFFFFF", "linewidth": 0.9},
                whiskerprops={"linewidth": 0.65},
                capprops={"linewidth": 0.65},
            )
            for mi, (box, method, values) in enumerate(zip(bp["boxes"], base.METHODS, arrays)):
                color = OPTION5_PALETTE[method]
                box.set_facecolor(color)
                box.set_edgecolor(color)
                box.set_alpha(0.94)
                box.set_linewidth(0.75)
                for artist in bp["whiskers"][2 * mi:2 * mi + 2]:
                    artist.set_color(color)
                for artist in bp["caps"][2 * mi:2 * mi + 2]:
                    artist.set_color(color)
                ax.scatter(
                    x[mi] + jitter, values, s=4.8, marker="s",
                    facecolor="white", edgecolor=color, linewidth=0.35,
                    zorder=3,
                )
            ax.set_xlim(0.45, len(base.METHODS) + 0.55)
            ax.set_ylim(*limits)
            ax.set_xticks([])
            ax.set_yticks(ticks)
            if row == 0:
                ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)
            if col == 0:
                ax.set_ylabel(
                    f"{cell}\n{base.TISSUES[cell]}", rotation=0,
                    ha="right", va="center", labelpad=12,
                    fontsize=6.3, fontweight="bold", color=base.REFERENCE,
                )
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", length=0)
            base.clean(ax, "y")
            axes.append(ax)

    handles = [
        Patch(facecolor=OPTION5_PALETTE[m], edgecolor="none", label=base.LABELS[m])
        for m in base.METHODS
    ]
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    bottom = min(ax.get_position().y0 for ax in axes)
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=((left + right) / 2, bottom - 0.010),
               ncol=5, frameon=False, fontsize=5.7,
               handlelength=0.9, handletextpad=0.3, columnspacing=0.75)
    return axes[0], axes


def option8_4x4_zoomed_boxes(
    fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, benchmark: pd.DataFrame
) -> tuple[plt.Axes, list[plt.Axes]]:
    """Zoomed 4 × 4 box matrix for the seven competitive multi-input models."""
    methods = [
        "RF_ECFP_GeneKmer", "XGBoostLight_ECFP_GeneKmer",
        "CIGER_NeuralFP_direction", "DeepCE_direction_strictP0",
        "GNN_CNN_Concat", "PRNet_direction", "DIRECT",
    ]
    colors = {
        "RF_ECFP_GeneKmer": "#7D5485",
        "XGBoostLight_ECFP_GeneKmer": "#A06FA8",
        "CIGER_NeuralFP_direction": "#668CB5",
        "DeepCE_direction_strictP0": "#3473A5",
        "GNN_CNN_Concat": "#DE762F",
        "PRNet_direction": "#214A75",
        "DIRECT": "#C13F25",
    }
    zoom = {
        "auroc": ((0.77, 0.925), [0.78, 0.85, 0.92]),
        "auprc": ((0.76, 0.92), [0.77, 0.84, 0.91]),
        "balanced_accuracy": ((0.72, 0.85), [0.73, 0.79, 0.85]),
        "macro_f1": ((0.72, 0.85), [0.73, 0.79, 0.85]),
    }
    grid = spec.subgridspec(4, 4, wspace=0.15, hspace=0.18)
    axes: list[plt.Axes] = []
    x = np.arange(1, len(methods) + 1)
    jitter = np.linspace(-0.17, 0.17, 5)
    for row, cell in enumerate(base.CELLS):
        cell_df = benchmark[benchmark["cell"].eq(cell)]
        for col, (metric, title, _, _) in enumerate(base.METRICS):
            ax = fig.add_subplot(grid[row, col])
            limits, ticks = zoom[metric]
            ax.axvspan(6.55, 7.45, color="#F1D5CB", zorder=0)
            arrays = [
                cell_df[cell_df["method"].eq(method)].sort_values("fold")[metric].to_numpy()
                for method in methods
            ]
            bp = ax.boxplot(
                arrays, positions=x, widths=0.68, patch_artist=True,
                showfliers=False,
                medianprops={"color": "#FFFFFF", "linewidth": 1.0},
                whiskerprops={"linewidth": 0.75},
                capprops={"linewidth": 0.75},
            )
            for mi, (box, method, values) in enumerate(zip(bp["boxes"], methods, arrays)):
                color = colors[method]
                box.set_facecolor(color); box.set_edgecolor(color)
                box.set_alpha(0.96); box.set_linewidth(0.85)
                for artist in bp["whiskers"][2 * mi:2 * mi + 2]: artist.set_color(color)
                for artist in bp["caps"][2 * mi:2 * mi + 2]: artist.set_color(color)
                ax.scatter(x[mi] + jitter, values, s=5.5, marker="s",
                           facecolor="white", edgecolor=color,
                           linewidth=0.4, zorder=3)
            ax.set_xlim(0.45, len(methods) + 0.55)
            ax.set_ylim(*limits)
            ax.set_xticks([])
            ax.set_yticks(ticks)
            if row == 0:
                ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3)
            if col == 0:
                ax.set_ylabel(f"{cell}\n{base.TISSUES[cell]}", rotation=0,
                              ha="right", va="center", labelpad=12,
                              fontsize=6.3, fontweight="bold", color=base.REFERENCE)
            else:
                ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
            base.clean(ax, "y")
            axes.append(ax)

    handles = [Patch(facecolor=colors[m], edgecolor="none", label=base.LABELS[m]) for m in methods]
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    bottom = min(ax.get_position().y0 for ax in axes)
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=((left + right) / 2, bottom - 0.010),
               ncol=4, frameon=False, fontsize=5.9,
               handlelength=0.95, handletextpad=0.3, columnspacing=0.85)
    return axes[0], axes


OPTIONS: list[tuple[str, str, Callable]] = [
    ("option1_xpert_bars", "Compact mean-and-fold benchmark", option1_xpert_bars),
    ("option2_forest", "Direct model comparison", option2_forest),
    ("option3_heatmaps", "Compact cell-resolved performance tables", option3_heatmaps),
    ("option4_profiles", "Cell-specific metric profiles", option4_profiles),
    ("option5_boxplots", "Reference-cell benchmark: A375 · A549 · HT29 · MCF7", option5_boxplots),
    ("option6_4x4_dotmatrix", "Reference-cell benchmark (five-fold mean ± s.d.)", option6_4x4_dotmatrix),
    ("option7_4x4_boxmatrix", "Reference-cell benchmark across four metrics", option7_4x4_boxmatrix),
    ("option8_4x4_zoomed_boxes", "Competitive-model benchmark (column-wise shared scales)", option8_4x4_zoomed_boxes),
]


def render_one(name: str, title: str, draw_a: Callable, summary: pd.DataFrame,
               benchmark: pd.DataFrame) -> None:
    is_4x4 = name in {
        "option6_4x4_dotmatrix", "option7_4x4_boxmatrix",
        "option8_4x4_zoomed_boxes",
    }
    fig = plt.figure(figsize=(14.6, 10.0 if is_4x4 else 9.4), facecolor="white")
    outer = fig.add_gridspec(
        2, 2, width_ratios=[3.65, 1.25],
        height_ratios=[1.95 if is_4x4 else 1.72, 1.0],
        left=0.085, right=0.985, top=0.94, bottom=0.08,
        wspace=0.20, hspace=0.28 if is_4x4 else 0.31,
    )
    anchor_a, _ = draw_a(fig, outer[0, 0], benchmark)
    ax_b = fig.add_subplot(outer[0, 1], projection="polar")
    base.rank_polar(ax_b, benchmark)
    lower = outer[1, :].subgridspec(1, 3, width_ratios=[1.05, 1.05, 0.90], wspace=0.28)
    ax_c1 = fig.add_subplot(lower[0, 0]); base.metric_landscape(ax_c1, summary)
    ax_c2 = fig.add_subplot(lower[0, 1]); base.support_landscape(ax_c2, summary)
    ax_c3 = fig.add_subplot(lower[0, 2]); base.performance_distribution(ax_c3, summary)
    base.panel_title(fig, anchor_a, "a", title)
    base.panel_title(fig, ax_b, "b", "Compact rank summary")
    base.panel_title(fig, ax_c1, "c", "Complete results across 46 cell contexts")
    note_a = (
        "a, Boxes summarize 20 matched cell–fold units; grey points are individual units and blue shapes are cell means.  "
        if name == "option5_boxplots" else ""
    )
    if is_4x4:
        note_a = "a, Points and intervals show the five-fold mean ± s.d. within each reference cell line.  "
    if name == "option7_4x4_boxmatrix":
        note_a = "a, Boxes summarize five chemical-disjoint folds; white squares are the individual fold values.  "
    if name == "option8_4x4_zoomed_boxes":
        note_a = (
            "a, Zoomed scales are shared down each metric column; boxes summarize five folds. "
            "Single-input controls remain included in b.  "
        )
    fig.text(0.085, 0.028,
             note_a + "b, Radial extent encodes metric-specific model rank.  "
             "c, Every point represents one of the 46 cell contexts; blue marks the predefined four-cell reference panel.",
             fontsize=6.1, color=base.MID)
    for ext in ("pdf", "svg"):
        path = OUTPUT / f"figure2_46cell_{name}.{ext}"
        fig.savefig(path, facecolor="white")
        print(f"Wrote {path}")
    plt.close(fig)


def main() -> None:
    base.set_style()
    _, summary, benchmark = base.load()
    OUTPUT.mkdir(exist_ok=True)
    for name, title, drawer in OPTIONS:
        render_one(name, title, drawer, summary, benchmark)


if __name__ == "__main__":
    main()
