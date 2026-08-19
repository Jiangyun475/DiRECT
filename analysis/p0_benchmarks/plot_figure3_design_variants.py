#!/usr/bin/env python3
"""Render two Figure 3 Panel A design variants for comparison."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from plot_figure3_ablation import (
    CELL_ORDER,
    COLORS,
    CORE_ABLATION_ORDER,
    CORE_LABELS,
    FIG_DIR,
    GRID,
    INK,
    TEXT_GREY,
    draw_panel_b,
    draw_panel_c,
    load_data,
    panel_label,
    sem,
    style_axis,
)


OUT_ROUTE3 = FIG_DIR / "figure3_route3_overall_with_cell_strip.png"
OUT_ROUTE3_PDF = FIG_DIR / "figure3_route3_overall_with_cell_strip.pdf"
OUT_ROUTE4 = FIG_DIR / "figure3_route4_overall_clean.png"
OUT_ROUTE4_PDF = FIG_DIR / "figure3_route4_overall_clean.pdf"


def core_overall_stats(source: pd.DataFrame) -> pd.DataFrame:
    controls = source.loc[source["panel"].eq("A_matched_structural_controls")].copy()
    rows = controls[["label", "cell", "fold", "auroc", "full_auroc", "gain_full_minus_control"]].copy()
    rows["label"] = rows["label"].replace(CORE_LABELS)
    control_stats = (
        rows.groupby("label", observed=True)
        .agg(mean=("auroc", "mean"), loss=("gain_full_minus_control", "mean"))
        .reset_index()
    )
    control_stats["delta_x1000"] = -control_stats["loss"] * 1000

    full_rows = rows[["cell", "fold", "full_auroc"]].drop_duplicates()
    full_stats = pd.DataFrame(
        [
            {
                "label": "DIRECT",
                "mean": float(full_rows["full_auroc"].mean()),
                "loss": 0.0,
                "delta_x1000": 0.0,
            }
        ]
    )
    stats = pd.concat([full_stats, control_stats], ignore_index=True)
    return stats.sort_values(["mean", "label"], ascending=[False, True]).reset_index(drop=True)


def cellwise_delta_table(source: pd.DataFrame) -> pd.DataFrame:
    controls = source.loc[source["panel"].eq("A_matched_structural_controls")].copy()
    rows = controls[["label", "cell", "fold", "gain_full_minus_control"]].copy()
    rows["label"] = rows["label"].replace(CORE_LABELS)
    out = (
        rows.groupby(["label", "cell"], observed=True)
        .agg(delta=("gain_full_minus_control", "mean"))
        .reset_index()
    )
    out["delta_x1000"] = out["delta"] * 1000
    return out


def draw_overall_bar_panel(
    ax: plt.Axes,
    source: pd.DataFrame,
    *,
    title: str,
    show_note: bool,
    panel_x: float = -0.11,
) -> pd.DataFrame:
    stats = core_overall_stats(source)
    y = list(range(len(stats)))[::-1]
    bar_base = 0.860

    for yi, row in zip(y, stats.itertuples(index=False), strict=True):
        label = str(row.label)
        is_full = label == "DIRECT"
        ax.barh(
            yi,
            float(row.mean) - bar_base,
            left=bar_base,
            height=0.54,
            color=COLORS[label],
            edgecolor=INK,
            linewidth=0.36,
            alpha=0.92 if is_full else 0.82,
            zorder=3,
        )
        label_text = "reference" if is_full else f"Δ {float(row.delta_x1000):.1f}"
        ax.text(
            0.9005,
            yi,
            label_text,
            ha="left",
            va="center",
            fontsize=6.4,
            fontweight="bold" if is_full or label == "Gene-ID concat" else "normal",
            color=COLORS["DIRECT"] if is_full else INK,
            clip_on=False,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(stats["label"].astype(str), fontsize=7.2)
    for tick, label in zip(ax.get_yticklabels(), stats["label"].astype(str)):
        if label == "DIRECT":
            tick.set_fontweight("bold")
            tick.set_color(COLORS["DIRECT"])
    ax.set_ylim(-0.55, len(stats) - 0.45)
    ax.set_xlim(bar_base, 0.904)
    ax.set_xticks([0.86, 0.87, 0.88, 0.89, 0.90])
    ax.set_xlabel("Mean AUROC (higher is better)", fontsize=7.4)
    style_axis(ax, "x")
    panel_label(ax, "a", title, x=panel_x)
    if show_note:
        ax.text(
            0.9005,
            len(stats) - 0.62,
            r"Δ vs DIRECT ($\times 10^{-3}$)",
            ha="left",
            va="bottom",
            fontsize=5.7,
            color=TEXT_GREY,
        )
    return stats


def draw_cell_strip(ax: plt.Axes, source: pd.DataFrame, labels: list[str]) -> None:
    deltas = cellwise_delta_table(source)
    y_pos = {label: len(labels) - 1 - idx for idx, label in enumerate(labels)}
    x_pos = {cell: idx for idx, cell in enumerate(CELL_ORDER)}

    ax.set_xlim(-0.55, len(CELL_ORDER) - 0.45)
    ax.set_ylim(-0.55, len(labels) - 0.45)
    ax.set_xticks([x_pos[cell] for cell in CELL_ORDER])
    ax.set_xticklabels(CELL_ORDER, rotation=35, ha="right", fontsize=5.6)
    ax.set_yticks([y_pos[label] for label in labels])
    ax.set_yticklabels([])
    ax.tick_params(axis="x", length=0, pad=1)
    ax.tick_params(axis="y", length=0)

    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(False)
    ax.text(
        0.0,
        1.09,
        "cell-wise DIRECT advantage",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.7,
        color=TEXT_GREY,
    )

    for cell in CELL_ORDER:
        ax.scatter(
            x_pos[cell],
            y_pos["DIRECT"],
            s=16,
            color=COLORS["DIRECT"],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

    for rec in deltas.itertuples(index=False):
        label = str(rec.label)
        cell = str(rec.cell)
        ax.scatter(
            x_pos[cell],
            y_pos[label],
            s=18,
            color=COLORS["DIRECT"] if float(rec.delta_x1000) > 0 else "#CFCFCF",
            edgecolor="white",
            linewidth=0.35,
            alpha=0.86,
            zorder=3,
        )


def render_route3(source: pd.DataFrame, pair: pd.DataFrame, secondary: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(9.2, 6.1), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.0], width_ratios=[1.02, 0.98])
    top = gs[0, :].subgridspec(1, 2, width_ratios=[0.80, 0.20], wspace=0.10)
    ax_a = fig.add_subplot(top[0, 0])
    ax_strip = fig.add_subplot(top[0, 1])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.16, right=0.98, top=0.91, bottom=0.13, hspace=0.55, wspace=0.48)

    stats = draw_overall_bar_panel(ax_a, source, title="Core model and controls", show_note=True)
    draw_cell_strip(ax_strip, source, stats["label"].astype(str).tolist())
    draw_panel_b(ax_b, pair)
    draw_panel_c(ax_c, secondary)

    fig.savefig(OUT_ROUTE3, dpi=600, bbox_inches="tight")
    fig.savefig(OUT_ROUTE3_PDF, bbox_inches="tight")
    plt.close(fig)
    print(OUT_ROUTE3)
    print(OUT_ROUTE3_PDF)


def render_route4(source: pd.DataFrame, pair: pd.DataFrame, secondary: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(9.2, 6.1), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.0], width_ratios=[1.02, 0.98])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.16, right=0.98, top=0.91, bottom=0.13, hspace=0.55, wspace=0.48)

    draw_overall_bar_panel(ax_a, source, title="Core model and controls", show_note=True)
    draw_panel_b(ax_b, pair)
    draw_panel_c(ax_c, secondary)

    fig.savefig(OUT_ROUTE4, dpi=600, bbox_inches="tight")
    fig.savefig(OUT_ROUTE4_PDF, bbox_inches="tight")
    plt.close(fig)
    print(OUT_ROUTE4)
    print(OUT_ROUTE4_PDF)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.titlesize": 9,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
        }
    )
    source, pair, secondary = load_data()
    render_route3(source, pair, secondary)
    render_route4(source, pair, secondary)


if __name__ == "__main__":
    main()
