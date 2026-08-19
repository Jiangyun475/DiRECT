#!/usr/bin/env python3
"""Draw a four-panel Figure 4 candidate with transcript sufficiency as panel d.

Panels a--c reuse the corrected fragment-control Figure 4 analyses. Panel d
promotes the former Supplementary Fig. S3e keep-only transcript-window
sufficiency analysis into the main figure without changing its fold-level data.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from plot_figure4_faithfulness_redesign import (
    COLORS,
    OUT_DIR,
    ROOT,
    apply_fragment_exclude_control,
    cell_margin_sds,
    load_fragment_exclude_control,
    load_overall,
    load_per_cell,
    load_per_fold,
    load_transcript_strict_control,
    panel_label,
    plot_cell_margins,
    plot_overall,
    plot_transcript_strict_control,
)


SUFFICIENCY_SOURCE = (
    ROOT
    / "figures"
    / "figure4_faithfulness"
    / "table13_transcript_strict_sufficiency_per_fold.csv"
)
SOURCE_EXPORT = (
    ROOT
    / "figures"
    / "figure4_faithfulness"
    / "figure4_panel_d_keep_only_sufficiency_source.csv"
)
STAGE_DIR = (
    ROOT.parents[2]
    / "05_BASELINES_ABLATIONS"
    / "p0_sota"
    / "figure4_perturbation_faithfulness"
)
OUT_STEM = "figure4_perturbation_faithfulness_with_sufficiency"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_sufficiency() -> tuple[list[dict[str, str]], list[np.ndarray]]:
    """Load the same fold-level AUROC values used in Supplementary Fig. S3e."""
    with SUFFICIENCY_SOURCE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    export_fields = [
        "cell",
        "fold",
        "base_auc",
        "keep_selected_only_auc",
        "keep_strict_random_only_auc",
    ]
    SOURCE_EXPORT.parent.mkdir(parents=True, exist_ok=True)
    with SOURCE_EXPORT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=export_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in export_fields})

    groups = [
        np.array([float(row["base_auc"]) for row in rows]),
        np.array([float(row["keep_selected_only_auc"]) for row in rows]),
        np.array([float(row["keep_strict_random_only_auc"]) for row in rows]),
    ]
    return rows, groups


def plot_keep_only_sufficiency(ax, groups: list[np.ndarray]) -> None:
    panel_label(ax, "d", "Keep-only transcript-window sufficiency")
    labels = ["Full input", "Keep selected", "Keep overlap-\nexcluded random"]
    colors = [COLORS["margin"], COLORS["selected"], COLORS["strict"]]
    edge_colors = ["#31577F", "#7C2E24", COLORS["strict_edge"]]
    positions = np.arange(len(groups))

    bp = ax.boxplot(
        groups,
        positions=positions,
        orientation="horizontal",
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": COLORS["ink"], "lw": 0.9},
        whiskerprops={"color": "#8A949E", "lw": 0.75},
        capprops={"color": "#8A949E", "lw": 0.75},
    )
    for box, color, edge in zip(bp["boxes"], colors, edge_colors):
        box.set(facecolor=color, edgecolor=edge, alpha=0.22, linewidth=0.8)

    jitter = np.linspace(-0.105, 0.105, len(groups[0]))
    for pos, values, color, edge in zip(positions, groups, colors, edge_colors):
        ax.scatter(
            values,
            pos + jitter,
            s=12,
            color=color,
            alpha=0.62,
            edgecolor="white",
            linewidth=0.25,
            zorder=3,
        )
        mean = float(np.mean(values))
        ax.scatter(
            mean,
            pos,
            s=39,
            marker="D",
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
        ax.text(
            mean + 0.010,
            pos - 0.19,
            f"{mean:.3f}",
            ha="left",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color=edge,
        )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.50, 0.93)
    ax.set_xlabel("AUROC", fontsize=7.0, color=COLORS["muted"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AEB8C2")
    ax.tick_params(colors=COLORS["muted"], labelsize=6.6)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def save_candidate(fig) -> None:
    for directory in (OUT_DIR, STAGE_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        base = directory / OUT_STEM
        fig.savefig(base.with_suffix(".png"), dpi=450, facecolor="white")
        fig.savefig(base.with_suffix(".pdf"), facecolor="white")
        fig.savefig(base.with_suffix(".svg"), facecolor="white")
        fig.savefig(base.with_suffix(".tiff"), dpi=600, facecolor="white")


def main() -> None:
    rows = load_overall()
    cells, matrix = load_per_cell()
    fold_rows = load_per_fold()
    fragment_control = load_fragment_exclude_control()
    strict_control = load_transcript_strict_control()
    _, sufficiency_groups = load_sufficiency()

    corrected_rows, corrected_matrix, corrected_fold_rows = apply_fragment_exclude_control(
        rows,
        cells,
        matrix,
        fold_rows,
        fragment_control,
    )
    corrected_errors = cell_margin_sds(cells, corrected_fold_rows)

    fig = plt.figure(figsize=(7.2, 5.55), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.985,
        top=0.84,
        bottom=0.115,
        hspace=0.65,
        wspace=0.38,
        width_ratios=[1.08, 1.0],
    )
    fig.suptitle(
        "Perturbation faithfulness and sufficiency of model-selected input regions",
        x=0.095,
        y=0.955,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color=COLORS["ink"],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    plot_overall(ax_a, corrected_rows)
    plot_cell_margins(ax_b, cells, corrected_matrix, corrected_errors)
    plot_transcript_strict_control(ax_c, strict_control)
    plot_keep_only_sufficiency(ax_d, sufficiency_groups)

    save_candidate(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
