#!/usr/bin/env python3
"""Candidate redesign for Figure 4.

The previous candidate used heatmaps for the cell-line and fold-level
summaries. Those panels were too table-like for a main figure, so this
version keeps the same corrected values but renders them as effect-size
strips with cell/fold dots.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG = ROOT / ".mplconfig"
MPL_CONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_DIR = ROOT / "figures" / "figure4_faithfulness"
OVERALL = SOURCE_DIR / "table10_perturbation_faithfulness_corrected_fragment_overall.csv"
PER_CELL = SOURCE_DIR / "table11_perturbation_faithfulness_corrected_fragment_per_cell_margin.csv"
PER_FOLD = ROOT.parent / "figures" / "figure4_faithfulness" / "table5_perturbation_faithfulness_per_fold_margin.csv"

TARGETS = [
    "Transcript region",
    "Chemical atom",
    "Chemical fragment",
    "Joint transcript-fragment",
]

TARGET_LABELS = {
    "Transcript region": "Transcript\nregion",
    "Chemical atom": "Chemical\natom",
    "Chemical fragment": "Chemical\nfragment",
    "Joint transcript-\nfragment": "Joint\nmask",
    "Joint transcript-fragment": "Joint\nmask",
}

CELL_COLORS = {
    "A375": "#74834B",
    "A549": "#C07A4A",
    "HT29": "#C1A447",
    "MCF7": "#7B6BA0",
}

TARGET_COLORS = {
    "Transcript region": "#74834B",
    "Chemical atom": "#B8734D",
    "Chemical fragment": "#BCA447",
    "Joint transcript-fragment": "#75689A",
}

COLORS = {
    "ink": "#1E2633",
    "muted": "#667085",
    "grid": "#E5E9EF",
    "selected": "#B84A3A",
    "random": "#3F718E",
    "zero": "#B8C1CC",
}


def parse_mean_sd(text: str) -> tuple[float, float]:
    value = str(text).strip()
    if "+/-" not in value:
        return float(value), 0.0
    mean, sd = value.split("+/-")
    return float(mean.strip()), float(sd.strip())


def load_overall() -> list[dict[str, float | str]]:
    rows = []
    with OVERALL.open(newline="") as handle:
        for row in csv.DictReader(handle):
            selected, selected_sd = parse_mean_sd(row["selected_logit_drop"])
            random, random_sd = parse_mean_sd(row["random_logit_drop"])
            rows.append(
                {
                    "target": row["explanation_target"],
                    "selected": selected,
                    "selected_sd": selected_sd,
                    "random": random,
                    "random_sd": random_sd,
                    "margin": float(row["selected_minus_random_margin"].replace("+", "")),
                    "folds": int(row["selected_gt_random_folds"]),
                }
            )
    return [next(row for row in rows if row["target"] == target) for target in TARGETS]


def load_per_cell() -> tuple[list[str], np.ndarray]:
    with PER_CELL.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    cells = [row["cell"] for row in rows]
    matrix = np.array([[float(row[target]) for target in TARGETS] for row in rows], dtype=float)
    return cells, matrix


def load_per_fold() -> tuple[list[str], list[str], np.ndarray]:
    rows = []
    with PER_FOLD.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    order = {cell: idx for idx, cell in enumerate(["A375", "A549", "HT29", "MCF7"])}
    rows.sort(key=lambda row: (order[row["cell"]], int(row["fold"])))
    labels = [f"{row['cell']} F{row['fold']}" for row in rows]
    cells = [row["cell"] for row in rows]
    matrix = np.array([[float(row[target]) for target in TARGETS] for row in rows], dtype=float)
    return labels, cells, matrix


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(
        -0.055,
        1.075,
        letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )
    ax.text(
        0.03,
        1.07,
        title,
        transform=ax.transAxes,
        fontsize=7.8,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AEB8C2")
    ax.tick_params(colors=COLORS["muted"], labelsize=6.8)


def plot_overall_dumbbell(ax, rows: list[dict[str, float | str]]) -> None:
    panel_label(ax, "A", "Selected masks cause larger logit drops")
    clean_axis(ax)
    y = np.arange(len(rows))[::-1]
    ax.set_xlim(0.55, 2.58)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.7, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([TARGET_LABELS[str(row["target"])] for row in rows], fontsize=6.9)
    ax.set_xlabel("Mean absolute logit drop", fontsize=7.0, color=COLORS["muted"])
    for yi, row in zip(y, rows):
        random = float(row["random"])
        selected = float(row["selected"])
        margin = float(row["margin"])
        ax.plot([random, selected], [yi, yi], color="#C8D1DA", lw=2.0, zorder=1, solid_capstyle="round")
        ax.errorbar(
            random,
            yi,
            xerr=float(row["random_sd"]),
            fmt="o",
            ms=5.2,
            color=COLORS["random"],
            ecolor="#244C61",
            elinewidth=0.8,
            capsize=2,
            zorder=3,
        )
        ax.errorbar(
            selected,
            yi,
            xerr=float(row["selected_sd"]),
            fmt="o",
            ms=5.2,
            color=COLORS["selected"],
            ecolor="#7C2E24",
            elinewidth=0.8,
            capsize=2,
            zorder=4,
        )
        ax.text(
            min(2.55, selected + 0.07),
            yi,
            f"+{margin:.3f}",
            va="center",
            ha="left",
            fontsize=6.4,
            color=COLORS["ink"],
            fontweight="bold",
        )
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["selected"], markeredgecolor=COLORS["selected"], markersize=5.5, label="Selected"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["random"], markeredgecolor=COLORS["random"], markersize=5.5, label="Matched random"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.00, -0.18),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handletextpad=0.3,
        borderaxespad=0.2,
    )


def margins_by_target(rows: list[dict[str, float | str]]) -> dict[str, float]:
    return {str(row["target"]): float(row["margin"]) for row in rows}


def plot_cell_margins(ax, cells: list[str], matrix: np.ndarray, rows: list[dict[str, float | str]]) -> None:
    panel_label(ax, "B", "Positive margins across cell lines")
    clean_axis(ax)
    means = margins_by_target(rows)
    y = np.arange(len(TARGETS))[::-1]
    jitter = np.linspace(-0.12, 0.12, len(cells))
    x_max = max(1.05, float(matrix.max()) + 0.13)

    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.55, len(TARGETS) - 0.45)
    ax.set_xlabel("Selected - random logit drop", fontsize=7.0, color=COLORS["muted"])
    ax.set_yticks(y)
    ax.set_yticklabels([TARGET_LABELS[target] for target in TARGETS], fontsize=6.9)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.7, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color="#AEB8C2", lw=0.8, zorder=1)

    for target_idx, target in enumerate(TARGETS):
        yi = y[target_idx]
        values = matrix[:, target_idx].astype(float)
        color = TARGET_COLORS[target]
        mean = means[target]
        ax.barh(yi, mean, height=0.34, color=color, alpha=0.18, edgecolor=color, linewidth=0.45, zorder=1)
        ax.plot([values.min(), values.max()], [yi, yi], color=color, lw=1.5, alpha=0.30, solid_capstyle="round", zorder=2)
        for cell_idx, cell in enumerate(cells):
            ax.scatter(
                float(values[cell_idx]),
                yi + jitter[cell_idx],
                s=31,
                color=CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.55,
                zorder=3,
            )
        ax.scatter(mean, yi, marker="D", s=48, color=color, edgecolor="white", linewidth=0.65, zorder=4)
        ax.text(
            min(x_max - 0.02, max(mean, float(values.max())) + 0.035),
            yi,
            f"+{mean:.3f}",
            ha="left",
            va="center",
            fontsize=6.2,
            color=color,
            fontweight="bold",
        )

    handles = [Patch(facecolor=CELL_COLORS[cell], edgecolor="white", label=cell) for cell in cells]
    ax.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.03),
        ncol=2,
        frameon=False,
        fontsize=5.7,
        handlelength=0.9,
        columnspacing=0.8,
        borderaxespad=0,
    )


def plot_fold_strips(
    ax,
    labels: list[str],
    cells: list[str],
    matrix: np.ndarray,
    rows: list[dict[str, float | str]],
) -> None:
    panel_label(ax, "C", "Fold-level margins are positive in all matched folds")
    clean_axis(ax)
    means = margins_by_target(rows)
    y = np.arange(len(TARGETS))[::-1]
    x_max = max(1.05, float(matrix.max()) + 0.13)

    ax.set_xlim(-0.04, x_max)
    ax.set_ylim(-0.55, len(TARGETS) - 0.45)
    ax.set_xlabel("Selected - random logit drop", fontsize=7.0, color=COLORS["muted"])
    ax.set_yticks(y)
    ax.set_yticklabels([TARGET_LABELS[target] for target in TARGETS], fontsize=6.9)
    ax.set_xticks(np.linspace(0, 1.0, 5))
    ax.grid(axis="x", color=COLORS["grid"], lw=0.7, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color="#AEB8C2", lw=0.8, linestyle=(0, (2, 2)), zorder=1)

    for target_idx, target in enumerate(TARGETS):
        yi = y[target_idx]
        values = matrix[:, target_idx].astype(float)
        color = TARGET_COLORS[target]
        mean = means[target]
        positives = int((values > 0).sum())
        ax.plot([values.min(), values.max()], [yi, yi], color=color, lw=2.0, alpha=0.16, solid_capstyle="round", zorder=1)
        for row_idx, value in enumerate(values):
            fold = int(labels[row_idx].split("F")[-1])
            ax.scatter(
                float(value),
                yi + (fold - 2) * 0.035,
                s=25,
                color=CELL_COLORS[cells[row_idx]],
                edgecolor="white",
                linewidth=0.5,
                alpha=0.95,
                zorder=3,
            )
        ax.scatter(mean, yi, marker="D", s=53, color=color, edgecolor="white", linewidth=0.7, zorder=4)
        ax.text(mean, yi + 0.17, f"+{mean:.3f}", ha="center", va="bottom", fontsize=5.9, color=color, fontweight="bold")
        ax.text(x_max - 0.01, yi, f"{positives}/20", ha="right", va="center", fontsize=6.2, color=color, fontweight="bold")


def main() -> None:
    overall = load_overall()
    cells, cell_matrix = load_per_cell()
    fold_labels, fold_cells, fold_matrix = load_per_fold()

    fig = plt.figure(figsize=(8.7, 6.05), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.125,
        right=0.965,
        top=0.875,
        bottom=0.12,
        width_ratios=[0.96, 1.04],
        height_ratios=[0.90, 0.92],
        wspace=0.36,
        hspace=0.56,
    )
    fig.suptitle(
        "Perturbation faithfulness of model-selected transcript regions and chemical substructures",
        x=0.125,
        y=0.955,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color=COLORS["ink"],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    plot_overall_dumbbell(ax_a, overall)
    plot_cell_margins(ax_b, cells, cell_matrix, overall)
    plot_fold_strips(ax_c, fold_labels, fold_cells, fold_matrix, overall)

    fig.text(
        0.125,
        0.045,
        "Margins are selected-minus-random prediction-logit drops. Fragment random controls exclude the selected fragment.",
        fontsize=6.2,
        color=COLORS["muted"],
    )

    for stem in ["figure4_redesign_candidate_clean", "figure4_redesign_candidate_heatmap", "figure4_redesign_candidate_matrix"]:
        fig.savefig(OUT_DIR / f"{stem}.png", dpi=450)
        fig.savefig(OUT_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
