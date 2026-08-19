#!/usr/bin/env python3
"""Draw the interaction-only Figure 3 and supplementary representation controls."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_figure3_macro_interaction_geneid as source
import plot_figure3_macro_interaction_geneid_v2_refined as refined


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"

MAIN_STEM = FIG_DIR / "figure3_interaction_structure_v6"
MAIN_A = FIG_DIR / "figure3_interaction_structure_v6_panel_a_source.csv"
MAIN_B = FIG_DIR / "figure3_interaction_structure_v6_panel_b_source.csv"
MAIN_SUMMARY = FIG_DIR / "figure3_interaction_structure_v6_paired_summary.csv"

SUPP_STEM = FIG_DIR / "supplementary_figure_representation_controls_v2"
SUPP_SOURCE = FIG_DIR / "supplementary_figure_representation_controls_v2_source.csv"


def draw_main_panel_a(ax: plt.Axes, macro: pd.DataFrame) -> None:
    refined.panel_heading(ax, "a", "Interaction-structure controls", x=-0.91)
    macro_idx = macro.set_index("method")
    methods = ["DIRECT", "Bilinear interaction", "Matched concat", "No operator"]
    positions = {"DIRECT": 3.5, "Bilinear interaction": 2.5, "Matched concat": 1.5, "No operator": 0.5}

    for method in methods:
        rec = macro_idx.loc[method]
        mean = float(rec["mean_auroc"])
        delta = float(rec["delta_vs_direct"])
        y = positions[method]
        ax.scatter(
            mean,
            y,
            s=68 if method == "DIRECT" else 59,
            marker="o",
            facecolor=refined.METHOD_COLORS[method],
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
        ax.text(
            1.12,
            y,
            "reference" if method == "DIRECT" else refined.format_four_decimals(delta),
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6.25,
            color=refined.INK,
            clip_on=False,
        )

    ax.text(
        1.05,
        4.00,
        r"$\Delta$ vs DIRECT",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.45,
        fontweight="bold",
        color=refined.INK,
        clip_on=False,
    )
    ax.set_yticks([positions[m] for m in methods])
    ax.set_yticklabels(methods)
    ax.tick_params(axis="y", length=0, pad=6)
    for tick, method in zip(ax.get_yticklabels(), methods, strict=True):
        tick.set_color(refined.METHOD_COLORS[method])
        tick.set_fontweight("bold")

    refined.draw_group_bracket(ax, y_top=3.82, y_bottom=0.18, label="Interaction\nstructure")
    ax.set_xlim(0.84, 0.92)
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92])
    ax.set_ylim(-0.12, 4.25)
    ax.set_xlabel("Mean AUROC", fontweight="bold")
    refined.clean_axis(ax, grid_axis="x")


def raw_jitter(cell: str, fold: int) -> float:
    cell_offset = {"A375": 0.12, "A549": 0.04, "HT29": -0.04, "MCF7": -0.12}[cell]
    fold_offset = float(np.linspace(-0.018, 0.018, 5)[fold])
    return cell_offset + fold_offset


def build_supp_source(data: pd.DataFrame) -> pd.DataFrame:
    methods = ["DIRECT", "Morgan fingerprint encoder", "Gene-ID operator", "Gene-ID concat"]
    parts: list[pd.DataFrame] = []
    for method in methods:
        part = data[["cell", "fold"]].copy()
        part["method"] = method
        part["auroc"] = data[source.METHOD_COLUMNS[method]].astype(float)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def draw_supplementary(data: pd.DataFrame) -> tuple[plt.Figure, pd.DataFrame]:
    methods = ["DIRECT", "Morgan fingerprint encoder", "Gene-ID operator", "Gene-ID concat"]
    positions = {"DIRECT": 3.0, "Morgan fingerprint encoder": 2.0, "Gene-ID operator": 1.0, "Gene-ID concat": 0.0}
    labels = {"Morgan fingerprint encoder": "Morgan fingerprint"}
    long = build_supp_source(data)

    fig, ax = plt.subplots(figsize=(4.85, 2.65), facecolor="white")
    fig.subplots_adjust(left=0.37, right=0.94, top=0.83, bottom=0.20)
    ax.set_title("Input-representation controls", loc="left", fontsize=8.2, fontweight="bold", pad=9)

    for method in methods:
        y0 = positions[method]
        color = refined.METHOD_COLORS[method]
        values = data[source.METHOD_COLUMNS[method]].to_numpy(dtype=float)
        box = ax.boxplot(
            values,
            positions=[y0],
            vert=False,
            widths=0.42,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
            zorder=1,
        )
        box["boxes"][0].set(facecolor=mpl.colors.to_rgba(color, 0.13), edgecolor=color, linewidth=0.75)
        box["medians"][0].set(color=color, linewidth=1.0)
        for whisker in box["whiskers"]:
            whisker.set(color="#8C8C8C", linewidth=0.65)
        for cap in box["caps"]:
            cap.set(color="#8C8C8C", linewidth=0.65)

        col = source.METHOD_COLUMNS[method]
        for rec in data[["cell", "fold", col]].itertuples(index=False):
            ax.scatter(
                float(rec[2]),
                y0 + raw_jitter(str(rec.cell), int(rec.fold)),
                s=14,
                marker="o",
                facecolor=color,
                edgecolor="white",
                linewidth=0.3,
                alpha=0.62,
                zorder=3,
            )
        mean = float(values.mean())
        ax.scatter(mean, y0, s=44, marker="D", facecolor=color, edgecolor="white", linewidth=0.65, zorder=5)
        ax.text(0.936, y0, f"{mean:.4f}", ha="right", va="center", fontsize=6.1, fontweight="bold", color=color)

    ax.set_yticks([positions[m] for m in methods])
    ax.set_yticklabels([labels.get(m, m) for m in methods])
    ax.tick_params(axis="y", length=0, pad=6)
    for tick, method in zip(ax.get_yticklabels(), methods, strict=True):
        tick.set_color(refined.METHOD_COLORS[method])
        tick.set_fontweight("bold")
    ax.set_xlim(0.80, 0.94)
    ax.set_xticks([0.80, 0.84, 0.88, 0.92])
    ax.set_ylim(-0.45, 3.45)
    ax.set_xlabel("AUROC", fontweight="bold")
    refined.clean_axis(ax, grid_axis="x")
    return fig, long


def save_figure(fig: plt.Figure, stem: Path) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.045)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.045,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    refined.apply_style()
    data, _gene_id, _auxiliary = source.load_locked_data()
    macro, _deltas, summary = source.build_output_tables(data)

    fig = plt.figure(figsize=(7.35, 3.45), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.47, 0.53])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.26, right=0.965, top=0.87, bottom=0.16, wspace=0.82)
    draw_main_panel_a(ax_a, macro)
    trajectories = refined.draw_panel_b(ax_b, data, summary)
    save_figure(fig, MAIN_STEM)
    plt.close(fig)

    interaction_methods = ["DIRECT", "Bilinear interaction", "Matched concat", "No operator"]
    macro.loc[macro["method"].isin(interaction_methods)].to_csv(MAIN_A, index=False)
    trajectories.to_csv(MAIN_B, index=False)
    summary.to_csv(MAIN_SUMMARY, index=False)

    supp_fig, supp_source = draw_supplementary(data)
    save_figure(supp_fig, SUPP_STEM)
    plt.close(supp_fig)
    supp_source.to_csv(SUPP_SOURCE, index=False)

    print(MAIN_STEM.with_suffix(".png"))
    print(MAIN_STEM.with_suffix(".pdf"))
    print(MAIN_STEM.with_suffix(".svg"))
    print(SUPP_STEM.with_suffix(".png"))
    print(SUPP_STEM.with_suffix(".pdf"))
    print(SUPP_SOURCE)


if __name__ == "__main__":
    main()
