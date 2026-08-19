#!/usr/bin/env python3
"""Plot Figure 2 model-comparison benchmark."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7/05_BASELINES_ABLATIONS/p0_sota")
DATA_DIR = ROOT / "figure2_model_comparison"

CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]

MODEL_ORDER = [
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

TOP_TIER_ORDER = [
    "CIGER_NeuralFP_direction",
    "DeepCE_direction_strictP0",
    "GNN_CNN_Concat",
    "PRNet_direction",
    "DIRECT",
]

PAIRED_ORDER = [
    "CIGER_NeuralFP_direction",
    "DeepCE_direction_strictP0",
    "PRNet_direction",
]

PANEL_A_METRICS = [
    ("auroc", "AUROC", 0.52, 0.92, MODEL_ORDER),
    ("auprc", "AUPRC", 0.52, 0.92, MODEL_ORDER),
    (
        "balanced_accuracy",
        "Balanced accuracy",
        0.50,
        0.84,
        MODEL_ORDER,
    ),
    ("macro_f1", "Macro-F1", 0.50, 0.84, MODEL_ORDER),
]

LABELS = {
    "DrugOnly": "Chemical-only",
    "GeneOnly": "Gene-only",
    "RF_ECFP_GeneKmer": "Random forest",
    "XGBoostLight_ECFP_GeneKmer": "XGBoost",
    "CIGER_NeuralFP_direction": "CIGER",
    "DeepCE_direction_strictP0": "DeepCE",
    "GNN_CNN_Concat": "GNN-CNN concat",
    "PRNet_direction": "PRNet",
    "DIRECT": "DIRECT",
}

COLORS = {
    "DrugOnly": "#1F6FD2",
    "GeneOnly": "#10A990",
    "RF_ECFP_GeneKmer": "#8F44A5",
    "XGBoostLight_ECFP_GeneKmer": "#8F44A5",
    "CIGER_NeuralFP_direction": "#003F8F",
    "DeepCE_direction_strictP0": "#003F8F",
    "GNN_CNN_Concat": "#B5421E",
    "PRNet_direction": "#003F8F",
    "DIRECT": "#FF2B10",
}

MARKERS = {
    "DrugOnly": "o",
    "GeneOnly": "o",
    "RF_ECFP_GeneKmer": "o",
    "XGBoostLight_ECFP_GeneKmer": "o",
    "CIGER_NeuralFP_direction": "o",
    "DeepCE_direction_strictP0": "o",
    "GNN_CNN_Concat": "o",
    "PRNet_direction": "o",
    "DIRECT": "o",
}

LABEL_OFFSETS = {
    "DrugOnly": (0.006, -0.010),
    "GeneOnly": (0.006, 0.010),
    "RF_ECFP_GeneKmer": (-0.030, -0.010),
    "XGBoostLight_ECFP_GeneKmer": (-0.032, 0.009),
    "CIGER_NeuralFP_direction": (-0.050, -0.013),
    "DeepCE_direction_strictP0": (-0.042, 0.013),
    "GNN_CNN_Concat": (0.007, -0.012),
    "PRNet_direction": (0.007, 0.007),
    "DIRECT": (0.007, 0.010),
}


def sem(values: pd.Series | np.ndarray) -> float:
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if len(vals) < 2:
        return np.nan
    return float(vals.std(ddof=1) / np.sqrt(len(vals)))


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    long = pd.read_csv(DATA_DIR / "figure2_model_comparison_long.csv")
    delta_summary = pd.read_csv(DATA_DIR / "figure2_model_comparison_paired_delta_summary.csv")
    if "cell" in long:
        long["cell"] = pd.Categorical(long["cell"], CELL_ORDER, ordered=True)
    return long, delta_summary


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.70)
        ax.spines[side].set_color("#222222")
    ax.tick_params(length=2.8, width=0.70, color="#222222", pad=2)


def add_panel_header(fig: plt.Figure, x: float, y: float, label: str, title: str) -> None:
    """Place panel labels and titles on one shared figure-coordinate baseline."""
    fig.text(
        x,
        y,
        label,
        ha="left",
        va="baseline",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.text(
        x + 0.026,
        y,
        title,
        ha="left",
        va="baseline",
        fontsize=10.2,
        fontweight="bold",
    )


def marker_legend_handles() -> list[mpl.lines.Line2D]:
    return [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["DrugOnly"],
            markeredgecolor=COLORS["DrugOnly"],
            markeredgewidth=0,
            markersize=5.8,
            label="Chemical-only",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["GeneOnly"],
            markeredgecolor=COLORS["GeneOnly"],
            markeredgewidth=0,
            markersize=5.8,
            label="Gene-only",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["RF_ECFP_GeneKmer"],
            markeredgecolor=COLORS["RF_ECFP_GeneKmer"],
            markeredgewidth=0,
            markersize=5.8,
            label="Classical ML",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["DeepCE_direction_strictP0"],
            markeredgecolor=COLORS["DeepCE_direction_strictP0"],
            markeredgewidth=0,
            markersize=5.8,
            label="Adapted neural",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["GNN_CNN_Concat"],
            markeredgecolor=COLORS["GNN_CNN_Concat"],
            markeredgewidth=0,
            markersize=5.8,
            label="Structural reference",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["DIRECT"],
            markeredgecolor=COLORS["DIRECT"],
            markeredgewidth=0,
            markersize=6.2,
            label="DIRECT",
        ),
    ]


def add_marker_legend(fig: plt.Figure) -> None:
    handles = marker_legend_handles()
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.500, 0.975),
        ncol=6,
        frameon=False,
        fontsize=7.2,
        handletextpad=0.35,
        columnspacing=0.95,
        borderaxespad=0.0,
    )


def metric_stats(df: pd.DataFrame, method: str, metric: str) -> dict[str, float]:
    sub = df[df["method"].eq(method)]
    values = pd.to_numeric(sub[metric], errors="coerce").dropna()
    return {
        "mean": float(values.mean()) if len(values) else np.nan,
        "sem": sem(values),
    }


def method_stats(df: pd.DataFrame, method: str) -> dict[str, float]:
    auroc = metric_stats(df, method, "auroc")
    auprc = metric_stats(df, method, "auprc")
    return {
        "auroc": auroc["mean"],
        "auroc_sem": auroc["sem"],
        "auprc": auprc["mean"],
        "auprc_sem": auprc["sem"],
    }


def draw_landscape_point(
    ax: plt.Axes,
    x: float,
    y: float,
    xerr: float,
    yerr: float,
    method: str,
    *,
    label: bool,
    compact: bool = False,
) -> None:
    color = COLORS[method]
    is_main = method == "DIRECT"
    is_signal = method in {"DrugOnly", "GeneOnly"}
    size = 52 if is_main else 29 if not compact else 24
    alpha = 1.0 if is_main else 0.96 if not is_signal else 0.94
    zorder = 5 if is_main else 4 if method in TOP_TIER_ORDER else 3

    ax.errorbar(
        x,
        y,
        xerr=xerr,
        yerr=yerr,
        marker=MARKERS[method],
        markersize=np.sqrt(size),
        color=color,
        ecolor=color,
        elinewidth=1.10 if is_main else 0.80,
        capsize=1.8 if is_main else 1.5,
        markeredgecolor=color,
        markeredgewidth=0.0,
        alpha=alpha,
        linestyle="",
        zorder=zorder,
    )
    if not label:
        return

    dx, dy = LABEL_OFFSETS.get(method, (0.006, 0.006))
    ax.text(
        x + dx,
        y + dy,
        LABELS[method],
        ha="left" if dx >= 0 else "right",
        va="center",
        fontsize=7.2 if not compact else 6.8,
        color=color if is_main else "#2F2F2F",
        fontweight="bold" if is_main else "normal",
    )


def plot_overall_multimetric(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, long: pd.DataFrame) -> list[plt.Axes]:
    subgs = spec.subgridspec(1, 4, wspace=0.16)
    axes: list[plt.Axes] = []
    y_pos = {method: idx for idx, method in enumerate(MODEL_ORDER)}
    for metric_idx, (metric, title, xmin, xmax, methods) in enumerate(PANEL_A_METRICS):
        ax = fig.add_subplot(subgs[0, metric_idx])
        axes.append(ax)
        for method in methods:
            stats = metric_stats(long, method, metric)
            if not np.isfinite(stats["mean"]):
                continue
            is_main = method == "DIRECT"
            ax.errorbar(
                stats["mean"],
                y_pos[method],
                xerr=stats["sem"],
                marker=MARKERS[method],
                markersize=6.4 if is_main else 5.5,
                color=COLORS[method],
                ecolor=COLORS[method],
                elinewidth=0.90 if is_main else 0.55,
                capsize=1.5,
                markeredgecolor=COLORS[method],
                markeredgewidth=0.0,
                alpha=1.0,
                linestyle="",
                zorder=5 if is_main else 3,
            )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.55, len(MODEL_ORDER) - 0.45)
        ax.set_title(title, loc="center", fontsize=8.7, fontweight="bold", pad=5)
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.55, linestyle=(0, (4, 4)), zorder=0)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.10 if xmax - xmin > 0.2 else 0.04))
        ax.tick_params(axis="x", labelsize=7.0)
        ax.tick_params(axis="y", length=0, pad=3)
        style_axis(ax)
        ax.spines["left"].set_visible(False)

        if metric_idx == 0:
            ax.set_yticks(range(len(MODEL_ORDER)))
            ax.set_yticklabels([LABELS[m] for m in MODEL_ORDER], fontsize=7.2)
            for tick, method in zip(ax.get_yticklabels(), MODEL_ORDER):
                if method == "DIRECT":
                    tick.set_fontweight("bold")
                    tick.set_color(COLORS[method])
        else:
            ax.set_yticks(range(len(MODEL_ORDER)))
            ax.set_yticklabels([])

    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.invert_yaxis()
    return axes


def cell_method_stats(long: pd.DataFrame, cell: str, method: str) -> dict[str, float]:
    sub = long[(long["cell"].astype(str).eq(cell)) & (long["method"].eq(method))]
    auroc = pd.to_numeric(sub["auroc"], errors="coerce").dropna()
    auprc = pd.to_numeric(sub["auprc"], errors="coerce").dropna()
    return {
        "auroc": float(auroc.mean()),
        "auroc_sem": sem(auroc),
        "auprc": float(auprc.mean()),
        "auprc_sem": sem(auprc),
    }


def cell_zoom_limits(long: pd.DataFrame, cell: str) -> tuple[float, float, float, float]:
    records = [cell_method_stats(long, cell, method) for method in TOP_TIER_ORDER]
    x_low = min(r["auroc"] - r["auroc_sem"] for r in records)
    x_high = max(r["auroc"] + r["auroc_sem"] for r in records)
    y_low = min(r["auprc"] - r["auprc_sem"] for r in records)
    y_high = max(r["auprc"] + r["auprc_sem"] for r in records)

    x_mid = (x_low + x_high) / 2
    y_mid = (y_low + y_high) / 2
    span = max(x_high - x_low, y_high - y_low, 0.044)
    pad_span = span * 1.55
    return (
        x_mid - pad_span / 2,
        x_mid + pad_span / 2,
        y_mid - pad_span / 2,
        y_mid + pad_span / 2,
    )


def plot_cell_line_landscapes(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, long: pd.DataFrame) -> list[plt.Axes]:
    subgs = spec.subgridspec(2, 2, hspace=0.52, wspace=0.30)
    axes: list[plt.Axes] = []
    for idx, cell in enumerate(CELL_ORDER):
        ax = fig.add_subplot(subgs[idx // 2, idx % 2])
        axes.append(ax)
        for method in TOP_TIER_ORDER:
            stats = cell_method_stats(long, cell, method)
            draw_landscape_point(
                ax,
                stats["auroc"],
                stats["auprc"],
                stats["auroc_sem"],
                stats["auprc_sem"],
                method,
                label=False,
                compact=True,
            )
        direct_stats = cell_method_stats(long, cell, "DIRECT")
        ax.text(
            direct_stats["auroc"] + 0.0048,
            direct_stats["auprc"],
            "DIRECT",
            ha="left",
            va="center",
            fontsize=7.0,
            color=COLORS["DIRECT"],
            fontweight="bold",
        )
        xmin, xmax, ymin, ymax = cell_zoom_limits(long, cell)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_title(cell, loc="left", fontsize=8.0, fontweight="bold", pad=2)
        ax.grid(color="#ECECEC", linewidth=0.55, zorder=0)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.tick_params(labelsize=6.6)
        style_axis(ax)
        if idx in {2, 3}:
            ax.set_xlabel("AUROC", fontsize=7.4, fontweight="bold", labelpad=1)
        if idx in {0, 2}:
            ax.set_ylabel("AUPRC", fontsize=7.4, fontweight="bold", labelpad=2)
    return axes


def plot_consistency_cards(ax: plt.Axes, delta_summary: pd.DataFrame) -> None:
    panel = delta_summary[delta_summary["competitor"].isin(PAIRED_ORDER)].copy()
    panel["competitor"] = pd.Categorical(panel["competitor"], PAIRED_ORDER, ordered=True)
    panel = panel.sort_values("competitor")
    y_positions = np.arange(len(PAIRED_ORDER))[::-1]
    ax.set_xlim(-0.0035, 0.034)
    ax.set_ylim(-0.75, len(PAIRED_ORDER) - 0.25)
    ax.axvline(0, color="#222222", linewidth=0.70, zorder=1)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.65, linestyle=(0, (3, 3)), zorder=0)
    ax.set_axisbelow(True)

    for y, method in zip(y_positions, PAIRED_ORDER):
        row = panel[panel["competitor"].astype(str).eq(method)]
        if row.empty:
            continue
        rec = row.iloc[0]
        mean = float(rec["mean_delta_auroc"])
        err = float(rec["sem_delta_auroc"])
        label = LABELS[method].replace("-NeuralFP", "")
        ax.hlines(y, 0, mean, color=COLORS["DIRECT"], linewidth=3.2, zorder=3)
        ax.errorbar(
            mean,
            y,
            xerr=err,
            marker="",
            color=COLORS["DIRECT"],
            elinewidth=1.05,
            capsize=5.5,
            capthick=1.05,
            zorder=4,
        )
        ax.text(
            mean + 0.0012,
            y,
            f"+{mean:.3f}",
            ha="left",
            va="center",
            fontsize=7.0,
            color="#202020",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        )
        ax.text(0.0318, y, "20/20", ha="left", va="center", fontsize=6.8, color="#202020", fontweight="bold")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"vs {LABELS[m].replace('-NeuralFP', '')}" for m in PAIRED_ORDER], fontsize=7.1)
    ax.set_xticks([0.00, 0.01, 0.02, 0.03])
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", labelsize=6.8)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("AUROC gain", fontsize=8.2, fontweight="bold", labelpad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.70)
    ax.spines["bottom"].set_color("#222222")
    ax.text(
        0.0,
        1.015,
        "Fold-matched AUROC gain",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        color="#555555",
        fontstyle="italic",
    )
    ax.text(
        1.0,
        1.015,
        "positive folds",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.4,
        color="#555555",
    )


def main() -> None:
    long, delta_summary = load_tables()

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 7.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.70,
        }
    )

    fig = plt.figure(figsize=(7.20, 5.25), constrained_layout=False)
    gs_top = fig.add_gridspec(
        1,
        1,
        left=0.170,
        right=0.982,
        top=0.815,
        bottom=0.585,
    )
    gs_bottom = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.52, 0.90],
        left=0.064,
        right=0.978,
        top=0.440,
        bottom=0.105,
        wspace=0.28,
    )

    plot_overall_multimetric(fig, gs_top[0, 0], long)
    plot_cell_line_landscapes(fig, gs_bottom[0, 0], long)
    ax_c = fig.add_subplot(gs_bottom[0, 1])
    plot_consistency_cards(ax_c, delta_summary)

    add_marker_legend(fig)
    add_panel_header(fig, 0.016, 0.875, "a", "Overall multi-metric benchmark")
    add_panel_header(fig, 0.016, 0.505, "b", "Cell-line performance landscape")
    add_panel_header(fig, ax_c.get_position().x0 - 0.035, 0.505, "c", "Paired consistency")

    out_png = DATA_DIR / "figure2_model_comparison.png"
    out_pdf = DATA_DIR / "figure2_model_comparison.pdf"
    out_svg = DATA_DIR / "figure2_model_comparison.svg"
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(out_png)
    print(out_pdf)
    print(out_svg)


if __name__ == "__main__":
    main()
