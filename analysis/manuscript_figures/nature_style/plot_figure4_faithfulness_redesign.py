#!/usr/bin/env python3
"""Redraw Figure 4 from traceable faithfulness summary tables.

Panel A compares selected versus matched-random masking. Panel B shows
cell-line means. Panel C adds the strict transcript random-control sensitivity.
Fragment random controls exclude the selected fragment itself.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG = ROOT / ".mplconfig"
MPL_CONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


OVERALL = ROOT / ".." / "figures" / "figure4_faithfulness" / "table3_perturbation_faithfulness_overall.csv"
PER_CELL = ROOT / ".." / "figures" / "figure4_faithfulness" / "table4_perturbation_faithfulness_per_cell_margin.csv"
PER_FOLD = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/cv5_explain_v2_causal/cv5_explain_summary.csv")
SOURCE_TABLE_DIR = ROOT / ".." / "figures" / "figure4_faithfulness"
FRAGMENT_EXCLUDE_OVERALL = ROOT / "figures" / "figure4_faithfulness" / "table9_fragment_exclude_selected_overall.json"
FRAGMENT_EXCLUDE_PER_FOLD = ROOT / "figures" / "figure4_faithfulness" / "table8_fragment_exclude_selected_per_fold.csv"
TRANSCRIPT_STRICT_SUMMARY = ROOT / "figures" / "figure4_faithfulness" / "table13_transcript_strict_sufficiency_summary.csv"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "Transcript region",
    "Chemical atom",
    "Chemical fragment",
    "Joint transcript-fragment",
]

SHORT = {
    "Transcript region": "Transcript\nregion",
    "Chemical atom": "Chemical\natom",
    "Chemical fragment": "Chemical\nfragment",
    "Joint transcript-fragment": "Joint\ntranscript-\nfragment",
}

COLORS = {
    "ink": "#1E2633",
    "muted": "#667085",
    "grid": "#E5E9EF",
    "selected": "#B84A3A",
    "random": "#3F718E",
    "margin": "#4B7DB8",
    "paper": "#FFFFFF",
    "badge": "#EEF4FB",
    "selected_light": "#D98173",
    "random_light": "#7CA3B8",
    "strict": "#73824B",
    "strict_edge": "#4E5D34",
}

TARGET_COLORS = {
    "Transcript region": "#73824B",
    "Chemical atom": "#B8734D",
    "Chemical fragment": "#BCA34B",
    "Joint transcript-fragment": "#72658D",
}

CELL_COLORS = {
    "A375": "#74834B",
    "A549": "#C07A4A",
    "HT29": "#C1A447",
    "MCF7": "#7B6BA0",
}

MARGIN_COLUMNS = {
    "Transcript region": ("gene_selected_logit_drop", "gene_random_logit_drop"),
    "Chemical atom": ("chem_selected_logit_drop", "chem_random_logit_drop"),
    "Chemical fragment": ("fragment_selected_logit_drop", "fragment_random_logit_drop"),
    "Joint transcript-fragment": ("joint_selected_logit_drop", "joint_random_logit_drop"),
}


def parse_mean_sd(value: str) -> tuple[float, float | None]:
    if "+/-" not in value:
        return float(value), None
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
                    "selected_sd": selected_sd or 0.0,
                    "random": random,
                    "random_sd": random_sd or 0.0,
                    "margin": float(row["selected_minus_random_margin"].replace("+", "")),
                    "folds": int(row["selected_gt_random_folds"]),
                }
            )
    return [next(row for row in rows if row["target"] == target) for target in TARGETS]


def load_per_cell() -> tuple[list[str], np.ndarray]:
    with PER_CELL.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    cells = [row["cell"] for row in rows]
    matrix = np.array([[float(row[target]) for target in TARGETS] for row in rows])
    return cells, matrix


def load_per_fold() -> list[dict[str, object]]:
    fold_rows = []
    with PER_FOLD.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row.get("base_auc"):
                continue
            margins = {}
            for target, (selected_col, random_col) in MARGIN_COLUMNS.items():
                margins[target] = float(row[selected_col]) - float(row[random_col])
            fold_rows.append(
                {
                    "cell": row["cell"],
                    "fold": int(float(row["fold"])),
                    "fold_label": f"{row['cell']}_F{int(float(row['fold']))}",
                    "margins": margins,
                }
            )
    order = {cell: idx for idx, cell in enumerate(["A375", "A549", "HT29", "MCF7"])}
    return sorted(fold_rows, key=lambda item: (order[str(item["cell"])], int(item["fold"])))


def load_fragment_exclude_control() -> dict[str, object]:
    payload = json.loads(FRAGMENT_EXCLUDE_OVERALL.read_text(encoding="utf-8"))
    rows = []
    with FRAGMENT_EXCLUDE_PER_FOLD.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "cell": row["cell"],
                    "fold": int(row["fold"]),
                    "selected": float(row["fragment_selected_logit_drop"]),
                    "random": float(row["fragment_random_logit_drop"]),
                    "margin": float(row["fragment_selected_minus_random_logit_drop"]),
                }
            )
    selected = np.array([row["selected"] for row in rows], dtype=float)
    random = np.array([row["random"] for row in rows], dtype=float)
    margin = np.array([row["margin"] for row in rows], dtype=float)
    cell_margins = {}
    for cell in ["A375", "A549", "HT29", "MCF7"]:
        vals = np.array([row["margin"] for row in rows if row["cell"] == cell], dtype=float)
        cell_margins[cell] = float(vals.mean())
    fold_margins = {(row["cell"], int(row["fold"])): float(row["margin"]) for row in rows}
    same_size_frac = float(payload["size_match_frac"])
    return {
        "selected": float(selected.mean()),
        "selected_sd": float(selected.std(ddof=1)),
        "random": float(random.mean()),
        "random_sd": float(random.std(ddof=1)),
        "margin": float(margin.mean()),
        "folds": int((margin > 0).sum()),
        "cell_margins": cell_margins,
        "fold_margins": fold_margins,
        "self_match_frac": float(payload["identical_selected_random_frac"]),
        "same_size_frac": same_size_frac,
        "closest_size_frac": 1.0 - same_size_frac,
        "n_events": int(payload["n_events"]),
    }


def apply_fragment_exclude_control(rows, cells, matrix, fold_rows, fragment_control):
    corrected_rows = []
    for row in rows:
        updated = dict(row)
        if row["target"] == "Chemical fragment":
            updated.update(
                {
                    "selected": fragment_control["selected"],
                    "selected_sd": fragment_control["selected_sd"],
                    "random": fragment_control["random"],
                    "random_sd": fragment_control["random_sd"],
                    "margin": fragment_control["margin"],
                    "folds": fragment_control["folds"],
                }
            )
        corrected_rows.append(updated)

    corrected_matrix = matrix.copy()
    fragment_idx = TARGETS.index("Chemical fragment")
    for row_idx, cell in enumerate(cells):
        corrected_matrix[row_idx, fragment_idx] = fragment_control["cell_margins"][cell]

    corrected_fold_rows = []
    for fold in fold_rows:
        updated = dict(fold)
        margins = dict(fold["margins"])
        margins["Chemical fragment"] = fragment_control["fold_margins"][(str(fold["cell"]), int(fold["fold"]))]
        updated["margins"] = margins
        corrected_fold_rows.append(updated)

    return corrected_rows, corrected_matrix, corrected_fold_rows


def cell_margin_sds(cells, fold_rows) -> np.ndarray:
    errors = np.zeros((len(cells), len(TARGETS)), dtype=float)
    for row_idx, cell in enumerate(cells):
        cell_rows = [row for row in fold_rows if row["cell"] == cell]
        for target_idx, target in enumerate(TARGETS):
            vals = np.array([row["margins"][target] for row in cell_rows], dtype=float)
            errors[row_idx, target_idx] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return errors


def load_transcript_strict_control() -> list[dict[str, float | str]]:
    with TRANSCRIPT_STRICT_SUMMARY.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    overall = next(row for row in rows if row["scope"] == "all_cell_folds")
    return [
        {
            "label": "Selected",
            "mean": float(overall["selected_drop_mean"]),
            "sd": float(overall["selected_drop_sd"]),
            "color": COLORS["selected"],
            "edge": "#7C2E24",
        },
        {
            "label": "Original\nrandom",
            "mean": float(overall["original_random_drop_mean"]),
            "sd": float(overall["original_random_drop_sd"]),
            "color": COLORS["random"],
            "edge": "#25485A",
        },
        {
            "label": "Overlap-\nexcluded\nrandom",
            "mean": float(overall["strict_random_drop_mean"]),
            "sd": float(overall["strict_random_drop_sd"]),
            "color": COLORS["strict"],
            "edge": COLORS["strict_edge"],
        },
    ]


def write_per_fold_margin_table(fold_rows: list[dict[str, object]]) -> None:
    SOURCE_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = SOURCE_TABLE_DIR / "table5_perturbation_faithfulness_per_fold_margin.csv"
    md_path = SOURCE_TABLE_DIR / "table5_perturbation_faithfulness_per_fold_margin.md"
    columns = ["cell", "fold", *TARGETS]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in fold_rows:
            margins = row["margins"]
            out = {"cell": row["cell"], "fold": row["fold"]}
            out.update({target: f"{margins[target]:.6f}" for target in TARGETS})
            writer.writerow(out)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in fold_rows:
        margins = row["margins"]
        values = [str(row["cell"]), str(row["fold"]), *[f"{margins[target]:+.3f}" for target in TARGETS]]
        lines.append("| " + " | ".join(values) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_corrected_fragment_summary_tables(rows, cells, matrix) -> None:
    out_dir = ROOT / "figures" / "figure4_faithfulness"
    out_dir.mkdir(parents=True, exist_ok=True)
    overall_csv = out_dir / "table10_perturbation_faithfulness_corrected_fragment_overall.csv"
    overall_md = out_dir / "table10_perturbation_faithfulness_corrected_fragment_overall.md"
    overall_columns = [
        "explanation_target",
        "n_folds",
        "selected_logit_drop",
        "random_logit_drop",
        "selected_minus_random_margin",
        "selected_gt_random_folds",
    ]
    with overall_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=overall_columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "explanation_target": row["target"],
                    "n_folds": 20,
                    "selected_logit_drop": f"{row['selected']:.3f} +/- {row['selected_sd']:.3f}",
                    "random_logit_drop": f"{row['random']:.3f} +/- {row['random_sd']:.3f}",
                    "selected_minus_random_margin": f"+{row['margin']:.3f}",
                    "selected_gt_random_folds": row["folds"],
                }
            )
    lines = [
        "| " + " | ".join(overall_columns) + " |",
        "| " + " | ".join(["---"] * len(overall_columns)) + " |",
    ]
    for row in rows:
        values = [
            row["target"],
            "20",
            f"{row['selected']:.3f} +/- {row['selected_sd']:.3f}",
            f"{row['random']:.3f} +/- {row['random_sd']:.3f}",
            f"+{row['margin']:.3f}",
            str(row["folds"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    overall_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    per_cell_csv = out_dir / "table11_perturbation_faithfulness_corrected_fragment_per_cell_margin.csv"
    per_cell_md = out_dir / "table11_perturbation_faithfulness_corrected_fragment_per_cell_margin.md"
    per_cell_columns = ["cell", *TARGETS]
    with per_cell_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_cell_columns)
        writer.writeheader()
        for row_idx, cell in enumerate(cells):
            writer.writerow(
                {
                    "cell": cell,
                    **{target: f"{float(matrix[row_idx, target_idx]):.6f}" for target_idx, target in enumerate(TARGETS)},
                }
            )
    lines = [
        "| " + " | ".join(per_cell_columns) + " |",
        "| " + " | ".join(["---"] * len(per_cell_columns)) + " |",
    ]
    for row_idx, cell in enumerate(cells):
        values = [cell, *[f"{float(matrix[row_idx, target_idx]):+.3f}" for target_idx in range(len(TARGETS))]]
        lines.append("| " + " | ".join(values) + " |")
    per_cell_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def panel_label(ax, letter: str, title: str):
    ax.text(-0.04, 1.17, letter.lower(), transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(0.04, 1.165, title, transform=ax.transAxes, fontsize=7.3, fontweight="bold", color=COLORS["ink"], va="top")


def clean_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AEB8C2")
    ax.tick_params(colors=COLORS["muted"], labelsize=6.6)
    ax.grid(axis="y", color=COLORS["grid"], lw=0.7, zorder=0)


def plot_overall(ax, rows):
    panel_label(ax, "a", "Selected masks cause larger logit drops")
    clean_axis(ax)
    x = np.arange(len(rows))
    width = 0.34
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 3.0)
    ax.set_ylabel("Mean absolute logit drop", fontsize=7.0, color=COLORS["muted"])
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[row["target"]] for row in rows], fontsize=6.7)

    for idx, row in enumerate(rows):
        ax.bar(idx - width / 2, row["selected"], width=width, color=COLORS["selected"], edgecolor="#7C2E24", linewidth=0.45, zorder=2)
        ax.bar(idx + width / 2, row["random"], width=width, color=COLORS["random"], edgecolor="#25485A", linewidth=0.45, zorder=2)
        ax.errorbar(idx - width / 2, row["selected"], yerr=row["selected_sd"], color="#7C2E24", capsize=2.0, lw=0.75, zorder=3)
        ax.errorbar(idx + width / 2, row["random"], yerr=row["random_sd"], color="#25485A", capsize=2.0, lw=0.75, zorder=3)

    handles = [
        Patch(facecolor=COLORS["selected"], edgecolor="#7C2E24", label="Selected"),
        Patch(facecolor=COLORS["random"], edgecolor="#25485A", label="Matched random"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.98), frameon=False, fontsize=6.7, borderaxespad=0)


def plot_cell_margins(ax, cells, matrix, errors):
    panel_label(ax, "b", "Positive margins across cell lines")
    clean_axis(ax)
    x = np.arange(len(cells))
    width = 0.18
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(TARGETS))
    for j, target in enumerate(TARGETS):
        xpos = x + offsets[j]
        ax.bar(
            xpos,
            matrix[:, j],
            width=width,
            color=TARGET_COLORS[target],
            edgecolor="#394150",
            linewidth=0.35,
            label=target,
            zorder=2,
        )
        ax.errorbar(
            xpos,
            matrix[:, j],
            yerr=errors[:, j],
            fmt="none",
            ecolor="#394150",
            elinewidth=0.65,
            capsize=1.8,
            capthick=0.65,
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cells, fontsize=6.8)
    ax.set_ylim(0, max(1.28, float((matrix + errors).max()) * 1.12))
    ax.set_ylabel("Selected - random logit drop", fontsize=7.0, color=COLORS["muted"])
    ax.set_xlabel("Cell line", fontsize=7.0, color=COLORS["muted"])
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=2,
        frameon=False,
        fontsize=5.4,
        borderaxespad=0,
        handlelength=1.0,
        columnspacing=0.8,
        handletextpad=0.35,
    )


def plot_transcript_strict_control(ax, strict_rows):
    panel_label(ax, "c", "Overlap-excluded transcript control")
    clean_axis(ax)
    x = np.arange(len(strict_rows))
    ax.set_xlim(-0.55, len(strict_rows) - 0.45)
    ax.set_ylim(0, 2.55)
    ax.set_ylabel("Mean absolute logit drop", fontsize=7.0, color=COLORS["muted"])
    ax.set_xticks(x)
    ax.set_xticklabels([row["label"] for row in strict_rows], fontsize=6.8)
    ax.grid(axis="y", color=COLORS["grid"], lw=0.7, zorder=0)

    for idx, row in enumerate(strict_rows):
        ax.bar(
            idx,
            row["mean"],
            width=0.52,
            color=row["color"],
            edgecolor=row["edge"],
            linewidth=0.5,
            zorder=2,
        )
        ax.errorbar(
            idx,
            row["mean"],
            yerr=row["sd"],
            color=row["edge"],
            capsize=2.2,
            lw=0.8,
            zorder=3,
        )
        ax.text(
            idx,
            row["mean"] + row["sd"] + 0.09,
            f"{row['mean']:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color=COLORS["ink"],
        )


def main():
    rows = load_overall()
    cells, matrix = load_per_cell()
    fold_rows = load_per_fold()
    fragment_control = load_fragment_exclude_control()
    strict_control = load_transcript_strict_control()
    corrected_rows, corrected_matrix, corrected_fold_rows = apply_fragment_exclude_control(
        rows,
        cells,
        matrix,
        fold_rows,
        fragment_control,
    )
    corrected_errors = cell_margin_sds(cells, corrected_fold_rows)
    write_per_fold_margin_table(corrected_fold_rows)
    write_corrected_fragment_summary_tables(corrected_rows, cells, corrected_matrix)
    fig = plt.figure(figsize=(10.4, 3.70), facecolor="white")
    gs = fig.add_gridspec(
        1,
        3,
        left=0.075,
        right=0.985,
        top=0.72,
        bottom=0.25,
        width_ratios=[1.16, 1.05, 1.03],
        wspace=0.50,
    )
    fig.suptitle(
        "Perturbation faithfulness of model-selected transcript regions and chemical substructures",
        x=0.075,
        y=0.93,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    plot_overall(ax_a, corrected_rows)
    plot_cell_margins(ax_b, cells, corrected_matrix, corrected_errors)
    plot_transcript_strict_control(ax_c, strict_control)
    fig.text(
        0.075,
        0.078,
        "Drops are absolute prediction-logit changes after masking. Error bars show SD across CV folds.\n"
        "Fragment random controls use the corrected matched-random definition; panel c tests an overlap-excluded transcript random control.",
        fontsize=5.9,
        color=COLORS["muted"],
    )
    for stem in [
        "figure4_perturbation_faithfulness_logit_drop",
        "figure4_perturbation_faithfulness_redesign",
        "figure4_perturbation_faithfulness_with_fragment_control",
    ]:
        fig.savefig(OUT_DIR / f"{stem}.png", dpi=450)
        fig.savefig(OUT_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
