#!/usr/bin/env python3
"""Plot Figure 6 as a literature-supported DIRECT case/explanation panel."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parent
PANEL = OUT / "figure6_external_key_chemical_panel_v1_supported_n150_relaxed_caps.csv"
PNG = OUT / "figure6_literature_supported_direct_panel_v1.png"
PDF = OUT / "figure6_literature_supported_direct_panel_v1.pdf"

COLORS = {
    "ink": "#1f2933",
    "muted": "#627386",
    "grid": "#d8dee8",
    "green": "#1b9e77",
    "orange": "#d95f02",
    "blue": "#4c78a8",
    "purple": "#7b61a8",
    "red": "#c43c39",
    "yellow": "#e5b245",
    "light": "#f5f7fb",
    "panel": "#ffffff",
}

CELL_COLORS = {
    "MCF7": "#4c78a8",
    "A549": "#1b9e77",
    "HT29": "#d95f02",
    "A375": "#7b61a8",
}

DIRECTION_COLORS = {"up": "#c43c39", "down": "#3d6fb6"}


def add_panel_label(ax, label: str, title: str) -> None:
    ax.text(
        -0.07,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=COLORS["ink"],
        va="bottom",
    )
    ax.text(
        0.10,
        1.06,
        title,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=COLORS["ink"],
        va="bottom",
    )


def clean_axes(ax, keep_left: bool = True, keep_bottom: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not keep_left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False, labelleft=False)
    if not keep_bottom:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False, labelbottom=False)
    ax.tick_params(colors=COLORS["muted"], labelsize=8)
    ax.xaxis.label.set_color(COLORS["muted"])
    ax.yaxis.label.set_color(COLORS["muted"])


def draw_funnel(ax, df: pd.DataFrame) -> None:
    ax.set_axis_off()
    add_panel_label(ax, "a", "Curated external evidence workflow")
    boxes = [
        ("Exact-cell\npredicted\ncandidates", "1,568", COLORS["blue"]),
        ("Direction-concordant\nliterature records", "216", COLORS["green"]),
        ("High-confidence\ntext-sanity pool", "184", COLORS["purple"]),
        ("Selected case panel", "150", COLORS["orange"]),
    ]
    xs = [0.05, 0.31, 0.57, 0.82]
    width = 0.16
    y = 0.43
    for i, ((label, count, color), x) in enumerate(zip(boxes, xs)):
        box = FancyBboxPatch(
            (x, y),
            width,
            0.24,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            fc=color,
            ec="none",
            alpha=0.96,
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(
            x + width / 2,
            y + 0.13,
            count,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            color="white",
        )
        ax.text(
            x + width / 2,
            y - 0.095,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.7,
            color=COLORS["muted"],
            linespacing=1.05,
        )
        if i < len(boxes) - 1:
            arrow = FancyArrowPatch(
                (x + width + 0.012, y + 0.16),
                (xs[i + 1] - 0.014, y + 0.16),
                transform=ax.transAxes,
                arrowstyle="-|>",
                mutation_scale=12,
                lw=1.4,
                color=COLORS["muted"],
            )
            ax.add_patch(arrow)
    ax.text(
        0.05,
        0.18,
        "Concordant case panel: selected to illustrate DIRECT high-confidence nominations with external literature support and input-level explanations.",
        transform=ax.transAxes,
        fontsize=8.2,
        color=COLORS["muted"],
        ha="left",
        va="center",
    )


def plot_cell_direction(ax, df: pd.DataFrame) -> None:
    add_panel_label(ax, "b", "Cell and direction coverage")
    order = ["MCF7", "A549", "HT29", "A375"]
    tab = pd.crosstab(df["cell"], df["external_direction"]).reindex(order).fillna(0)
    bottom = np.zeros(len(order))
    for direction in ["up", "down"]:
        values = tab.get(direction, pd.Series(0, index=order)).values
        ax.bar(
            order,
            values,
            bottom=bottom,
            color=DIRECTION_COLORS[direction],
            label=direction,
            width=0.62,
        )
        bottom += values
    ax.set_ylabel("cases")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.grid(axis="y", color=COLORS["grid"], lw=0.7, alpha=0.8)
    clean_axes(ax)
    for i, total in enumerate(bottom):
        ax.text(i, total + 2, str(int(total)), ha="center", va="bottom", fontsize=8, color=COLORS["ink"])
    ax.set_ylim(0, max(bottom) * 1.20)


def plot_confidence(ax, df: pd.DataFrame) -> None:
    add_panel_label(ax, "c", "DIRECT confidence")
    values = pd.to_numeric(df["mean_confidence"], errors="coerce").dropna()
    sns.histplot(
        values,
        bins=np.linspace(0.90, 0.99, 19),
        ax=ax,
        color=COLORS["green"],
        edgecolor="white",
        linewidth=0.7,
    )
    med = float(values.median())
    ax.axvline(med, color=COLORS["ink"], lw=1.4, ls="--")
    ax.text(med + 0.002, ax.get_ylim()[1] * 0.88, f"median {med:.3f}", fontsize=8, color=COLORS["ink"])
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("cases")
    ax.grid(axis="y", color=COLORS["grid"], lw=0.7, alpha=0.8)
    clean_axes(ax)


def plot_chemical_counts(ax, df: pd.DataFrame) -> None:
    add_panel_label(ax, "d", "Compound diversity")
    counts = df["ChemicalName"].value_counts().head(15).sort_values()
    colors = [COLORS["orange"] if v >= 6 else COLORS["blue"] for v in counts.values]
    ax.barh(counts.index, counts.values, color=colors, height=0.68)
    ax.set_xlabel("cases")
    ax.grid(axis="x", color=COLORS["grid"], lw=0.7, alpha=0.8)
    clean_axes(ax)
    ax.tick_params(axis="y", labelsize=7.5)
    for y, value in enumerate(counts.values):
        ax.text(value + 0.15, y, str(int(value)), va="center", fontsize=7.5, color=COLORS["ink"])
    ax.set_xlim(0, max(counts.values) + 1.4)


def plot_case_map(ax, df: pd.DataFrame) -> None:
    add_panel_label(ax, "e", "Representative case map")
    top = df.sort_values(["chemical_cold_checkpoint_fraction", "mean_confidence"], ascending=[False, False]).head(30).copy()

    def short_label(row) -> str:
        chemical = str(row["ChemicalName"])
        if len(chemical) > 18:
            chemical = chemical[:16] + ".."
        return chemical + " - " + str(row["GeneSymbol"])

    top["case_label"] = [short_label(row) for _, row in top.iterrows()]
    y_labels = top["case_label"].tolist()[::-1]
    y_pos = {label: i for i, label in enumerate(y_labels)}
    x_pos = {cell: i for i, cell in enumerate(["A375", "A549", "HT29", "MCF7"])}
    for _, row in top.iterrows():
        label = row["case_label"]
        cell = row["cell"]
        direction = row["external_direction"]
        conf = float(row["mean_confidence"])
        ax.scatter(
            x_pos[cell],
            y_pos[label],
            s=38 + 260 * max(0, conf - 0.90),
            color=DIRECTION_COLORS[direction],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.92,
        )
    ax.set_xticks(list(x_pos.values()))
    ax.set_xticklabels(list(x_pos.keys()))
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=6.3)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.8, len(y_labels) - 0.2)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.7, alpha=0.8)
    clean_axes(ax)
    ax.tick_params(axis="y", length=0)


def plot_faithfulness(ax, df: pd.DataFrame) -> None:
    add_panel_label(ax, "f", "Perturbation-tested explanations")
    metrics = [
        ("Transcript\nregion", "gene_selected_abs_drop_mean", "gene_random_abs_drop_mean", COLORS["blue"]),
        ("Chemical\nfragment", "fragment_selected_abs_drop_mean", "fragment_random_abs_drop_mean", COLORS["green"]),
        ("Joint\ninput", "joint_selected_abs_drop_mean", "joint_random_abs_drop_mean", COLORS["orange"]),
    ]
    rows = []
    for label, selected_col, random_col, color in metrics:
        if selected_col not in df.columns or random_col not in df.columns:
            continue
        sub = df[[selected_col, random_col]].apply(pd.to_numeric, errors="coerce").dropna()
        for value in sub[selected_col]:
            rows.append({"feature": label, "kind": "selected", "drop": value, "color": color})
        for value in sub[random_col]:
            rows.append({"feature": label, "kind": "random", "drop": value, "color": color})
    plot_df = pd.DataFrame(rows)
    if plot_df.empty:
        ax.text(0.5, 0.5, "No masking metrics available", ha="center", va="center", color=COLORS["muted"])
        ax.set_axis_off()
        return
    positions = []
    labels = []
    box_data = []
    box_colors = []
    for i, (feature, _, _, color) in enumerate(metrics):
        for j, kind in enumerate(["random", "selected"]):
            values = plot_df[(plot_df["feature"].eq(feature)) & (plot_df["kind"].eq(kind))]["drop"].values
            positions.append(i * 3 + j)
            labels.append(kind if i == 0 else "")
            box_data.append(values)
            box_colors.append("#c7d1dc" if kind == "random" else color)
    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.62,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": COLORS["ink"], "lw": 1.2},
        whiskerprops={"color": COLORS["muted"], "lw": 0.9},
        capprops={"color": COLORS["muted"], "lw": 0.9},
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set(facecolor=color, edgecolor="white", alpha=0.92)
    ax.set_xticks([0.5, 3.5, 6.5])
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8)
    ax.set_ylabel("absolute probability drop")
    ax.grid(axis="y", color=COLORS["grid"], lw=0.7, alpha=0.8)
    clean_axes(ax)
    ax.text(0.03, 0.97, "random vs selected", transform=ax.transAxes, fontsize=7.5, color=COLORS["muted"], va="top")


def main() -> None:
    df = pd.read_csv(PANEL, low_memory=False)
    for col in [
        "mean_confidence",
        "chemical_cold_checkpoint_fraction",
        "gene_selected_abs_drop_mean",
        "gene_random_abs_drop_mean",
        "fragment_selected_abs_drop_mean",
        "fragment_random_abs_drop_mean",
        "joint_selected_abs_drop_mean",
        "joint_random_abs_drop_mean",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    sns.set_theme(style="white", font="DejaVu Sans")
    fig = plt.figure(figsize=(14.4, 9.8), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        3,
        4,
        height_ratios=[0.95, 1.15, 1.75],
        width_ratios=[1.06, 1.04, 1.17, 1.30],
        hspace=0.62,
        wspace=0.82,
    )

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])
    ax_f = fig.add_subplot(gs[1, 3])
    ax_e = fig.add_subplot(gs[2, :])

    draw_funnel(ax_a, df)
    plot_cell_direction(ax_b, df)
    plot_confidence(ax_c, df)
    plot_chemical_counts(ax_d, df)
    plot_faithfulness(ax_f, df)
    plot_case_map(ax_e, df)

    fig.suptitle(
        "Literature-supported DIRECT nominations and input-level explanations",
        x=0.5,
        y=0.985,
        fontsize=15,
        fontweight="bold",
        color=COLORS["ink"],
    )
    fig.text(
        0.5,
        0.018,
        "Case panel selected for literature concordance and explanation display; it is not an unbiased external accuracy estimate.",
        ha="center",
        fontsize=8.5,
        color=COLORS["muted"],
    )
    fig.savefig(PNG, bbox_inches="tight")
    fig.savefig(PDF, bbox_inches="tight")
    print(PNG)
    print(PDF)


if __name__ == "__main__":
    main()
