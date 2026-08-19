#!/usr/bin/env python3
"""Draw Figure 3 with a complete ablation distribution panel and paired gains."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_figure3_interaction_ladder_v3 as ladder
import plot_figure3_macro_interaction_geneid as source


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"
OUT_STEM = FIG_DIR / "figure3_full_ablation_paired_v4"
OUT_A = FIG_DIR / "figure3_full_ablation_paired_v4_panel_a_source.csv"
OUT_B = FIG_DIR / "figure3_full_ablation_paired_v4_panel_b_source.csv"
OUT_SUMMARY = FIG_DIR / "figure3_full_ablation_paired_v4_paired_summary.csv"

INK = "#222222"
GRID = "#D9D9D9"

DIRECT = "#E31A1C"
BILINEAR = "#D95F02"
MATCHED = "#57449A"
NO_OPERATOR = "#173B78"
MORGAN = "#745F87"
GENE_ID_OPERATOR = "#4D6B8A"
GENE_ID_CONCAT = "#7892AD"

METHODS = [
    "DIRECT",
    "Bilinear interaction",
    "Matched concat",
    "No operator",
    "Morgan fingerprint encoder",
    "Gene-ID operator",
    "Gene-ID concat",
]
COLS = dict(source.METHOD_COLUMNS)
COLORS = {
    "DIRECT": DIRECT,
    "Bilinear interaction": BILINEAR,
    "Matched concat": MATCHED,
    "No operator": NO_OPERATOR,
    "Morgan fingerprint encoder": MORGAN,
    "Gene-ID operator": GENE_ID_OPERATOR,
    "Gene-ID concat": GENE_ID_CONCAT,
}
POSITIONS = {
    "DIRECT": 6.5,
    "Bilinear interaction": 5.5,
    "Matched concat": 4.5,
    "No operator": 3.5,
    "Morgan fingerprint encoder": 2.0,
    "Gene-ID operator": 1.0,
    "Gene-ID concat": 0.0,
}


def panel_heading(ax: plt.Axes, letter: str, title: str, *, x: float) -> None:
    ax.text(
        x,
        1.055,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        x + 0.11,
        1.055,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color=INK,
    )


def point_jitter(cell: str, fold: int) -> float:
    cell_offset = {"A375": 0.125, "A549": 0.042, "HT29": -0.042, "MCF7": -0.125}[cell]
    fold_offset = float(np.linspace(-0.020, 0.020, 5)[fold])
    return cell_offset + fold_offset


def draw_group_bracket(
    ax: plt.Axes,
    *,
    y_top: float,
    y_bottom: float,
    label: str,
    x: float = -0.72,
) -> None:
    trans = ax.get_yaxis_transform()
    ax.plot([x, x], [y_bottom, y_top], transform=trans, color="#777777", linewidth=0.75, clip_on=False)
    ax.plot([x, x + 0.04], [y_top, y_top], transform=trans, color="#777777", linewidth=0.75, clip_on=False)
    ax.plot([x, x + 0.04], [y_bottom, y_bottom], transform=trans, color="#777777", linewidth=0.75, clip_on=False)
    ax.text(
        x - 0.29,
        (y_top + y_bottom) / 2,
        label,
        transform=trans,
        ha="left",
        va="center",
        fontsize=6.0,
        fontweight="bold",
        color="#666666",
        linespacing=1.08,
        clip_on=False,
    )


def build_panel_a_source(data: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for method in METHODS:
        part = data[["cell", "fold"]].copy()
        part["group"] = "Interaction structure" if POSITIONS[method] >= 3.5 else "Input representation"
        part["method"] = method
        part["auroc"] = data[COLS[method]].astype(float)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def draw_panel_a(ax: plt.Axes, data: pd.DataFrame) -> pd.DataFrame:
    panel_heading(ax, "a", "Complete architecture and representation ablations", x=-1.04)
    long = build_panel_a_source(data)

    for method in METHODS:
        y0 = POSITIONS[method]
        color = COLORS[method]
        values = data[COLS[method]].to_numpy(dtype=float)
        box = ax.boxplot(
            values,
            positions=[y0],
            vert=False,
            widths=0.44,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
            zorder=1,
        )
        box["boxes"][0].set(facecolor=mpl.colors.to_rgba(color, 0.13), edgecolor=color, linewidth=0.75)
        box["medians"][0].set(color=color, linewidth=1.05)
        for whisker in box["whiskers"]:
            whisker.set(color="#8C8C8C", linewidth=0.65)
        for cap in box["caps"]:
            cap.set(color="#8C8C8C", linewidth=0.65)

        for rec in data[["cell", "fold", COLS[method]]].itertuples(index=False):
            ax.scatter(
                float(rec[2]),
                y0 + point_jitter(str(rec.cell), int(rec.fold)),
                s=13,
                marker="o",
                facecolor=color,
                edgecolor="white",
                linewidth=0.3,
                alpha=0.62,
                zorder=3,
            )

        mean = float(values.mean())
        ax.scatter(
            mean,
            y0,
            s=42,
            marker="D",
            facecolor=color,
            edgecolor="white",
            linewidth=0.65,
            zorder=5,
        )
        ax.text(
            0.936,
            y0,
            f"{mean:.4f}",
            ha="right",
            va="center",
            fontsize=5.9,
            fontweight="bold",
            color=color,
        )

    labels = {"Morgan fingerprint encoder": "Morgan fingerprint"}
    ax.set_yticks([POSITIONS[m] for m in METHODS])
    ax.set_yticklabels([labels.get(m, m) for m in METHODS])
    ax.tick_params(axis="y", length=0, pad=6)
    for tick, method in zip(ax.get_yticklabels(), METHODS, strict=True):
        tick.set_color(COLORS[method])
        tick.set_fontweight("bold")

    ax.text(0.936, 7.16, "Mean", ha="right", va="center", fontsize=6.1, fontweight="bold", color=INK)
    draw_group_bracket(ax, y_top=6.75, y_bottom=3.25, label="Interaction\nstructure")
    draw_group_bracket(ax, y_top=2.25, y_bottom=-0.25, label="Input\nrepresentation")
    ax.axhline(2.75, color="#A6A6A6", linewidth=0.55, linestyle=(0, (2.5, 2.5)), xmin=-1.12, xmax=1.02, clip_on=False)

    ax.set_xlim(0.80, 0.94)
    ax.set_xticks([0.80, 0.84, 0.88, 0.92])
    ax.set_ylim(-0.55, 7.45)
    ax.set_xlabel("AUROC", fontweight="bold")
    ladder.style_axis(ax, grid_axis="x")
    return long


def save_all(fig: plt.Figure) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.045)
    fig.savefig(
        OUT_STEM.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.045,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    ladder.apply_style()
    data, _gene_id, _auxiliary = source.load_locked_data()
    _macro, deltas, summary = source.build_output_tables(data)

    fig = plt.figure(figsize=(7.45, 4.20), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.56, 0.44])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.300, right=0.965, top=0.88, bottom=0.14, wspace=0.68)

    panel_a_source = draw_panel_a(ax_a, data)
    ladder.draw_panel_b(ax_b, deltas, summary)
    save_all(fig)
    plt.close(fig)

    panel_a_source.to_csv(OUT_A, index=False)
    deltas.to_csv(OUT_B, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print(OUT_STEM.with_suffix(".png"))
    print(OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".svg"))
    print(OUT_A)
    print(OUT_B)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
