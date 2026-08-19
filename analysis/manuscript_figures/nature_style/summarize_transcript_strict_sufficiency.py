#!/usr/bin/env python3
"""Summarize strict transcript random-control and keep-only reruns."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG = ROOT / ".mplconfig"
MPL_CONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SENS_ROOT = ROOT / "transcript_control_sensitivity"
OUT_DIR = ROOT / "figures" / "figure4_faithfulness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PER_FOLD_CSV = OUT_DIR / "table13_transcript_strict_sufficiency_per_fold.csv"
SUMMARY_CSV = OUT_DIR / "table13_transcript_strict_sufficiency_summary.csv"
SUMMARY_MD = OUT_DIR / "table13_transcript_strict_sufficiency_summary.md"
SUMMARY_JSON = OUT_DIR / "table13_transcript_strict_sufficiency_summary.json"
FIG_PNG = OUT_DIR / "figS_transcript_strict_sufficiency.png"
FIG_PDF = OUT_DIR / "figS_transcript_strict_sufficiency.pdf"

CELLS = ["A375", "A549", "HT29", "MCF7"]

COLORS = {
    "ink": "#1E2633",
    "muted": "#667085",
    "grid": "#E5E9EF",
    "selected": "#B84A3A",
    "random": "#3F718E",
    "strict": "#74834B",
    "keep": "#7B6BA0",
    "base": "#2F3A4A",
    "random_keep": "#AEB8C2",
}

CELL_COLORS = {
    "A375": "#74834B",
    "A549": "#C07A4A",
    "HT29": "#C1A447",
    "MCF7": "#7B6BA0",
}


def read_summaries() -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    paths = sorted(SENS_ROOT.glob("*/fold*/val_transcript_strict_sufficiency_summary.json"))
    if len(paths) != 20:
        raise RuntimeError(f"Expected 20 summary files, found {len(paths)} under {SENS_ROOT}")
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics = data["metrics"]
        drops = data["mean_abs_logit_drop"]
        agree = data["direction_agreement_with_base"]
        row = {
            "cell": data["cell"],
            "fold": int(data["fold"]),
            "n_events": int(data["n_events"]),
            "base_auc": float(metrics["base"]["auc"]),
            "selected_masked_auc": float(metrics["gene_selected_masked"]["auc"]),
            "original_random_masked_auc": float(metrics["gene_original_random_masked"]["auc"]),
            "strict_random_masked_auc": float(metrics["gene_overlap_excluded_random_masked"]["auc"]),
            "keep_selected_only_auc": float(metrics["keep_selected_only"]["auc"]),
            "keep_strict_random_only_auc": float(metrics["keep_overlap_excluded_random_only"]["auc"]),
            "selected_drop": float(drops["gene_selected_masked"]),
            "original_random_drop": float(drops["gene_original_random_masked"]),
            "strict_random_drop": float(drops["gene_overlap_excluded_random_masked"]),
            "keep_selected_abs_shift": float(drops["keep_selected_only"]),
            "keep_strict_random_abs_shift": float(drops["keep_overlap_excluded_random_only"]),
            "selected_direction_agreement": float(agree["gene_selected_masked"]),
            "original_random_direction_agreement": float(agree["gene_original_random_masked"]),
            "strict_random_direction_agreement": float(agree["gene_overlap_excluded_random_masked"]),
            "keep_selected_direction_agreement": float(agree["keep_selected_only"]),
            "keep_strict_random_direction_agreement": float(agree["keep_overlap_excluded_random_only"]),
            "original_random_overlap_gt50_frac": float(data["original_random_overlap_gt50_frac"]),
            "strict_random_overlap_gt50_frac": float(data["strict_random_overlap_gt50_frac"]),
            "strict_nonoverlap_paths": int(data["strict_random_path_counts"]["nonoverlap"]),
            "strict_minoverlap_fallback_paths": int(data["strict_random_path_counts"]["minoverlap_fallback"]),
            "summary_json": str(path),
        }
        row["selected_minus_original_random_drop"] = row["selected_drop"] - row["original_random_drop"]
        row["selected_minus_strict_random_drop"] = row["selected_drop"] - row["strict_random_drop"]
        row["selected_auc_loss"] = row["base_auc"] - row["selected_masked_auc"]
        row["original_random_auc_loss"] = row["base_auc"] - row["original_random_masked_auc"]
        row["strict_random_auc_loss"] = row["base_auc"] - row["strict_random_masked_auc"]
        row["keep_selected_auc_minus_keep_random_auc"] = (
            row["keep_selected_only_auc"] - row["keep_strict_random_only_auc"]
        )
        row["keep_selected_auc_loss_from_base"] = row["base_auc"] - row["keep_selected_only_auc"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df["cell"] = pd.Categorical(df["cell"], categories=CELLS, ordered=True)
    return df.sort_values(["cell", "fold"]).reset_index(drop=True)


def summarize_scope(df: pd.DataFrame, scope: str) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {
        "scope": scope,
        "n_folds": int(len(df)),
        "n_events": int(df["n_events"].sum()),
    }
    metrics = [
        "base_auc",
        "selected_masked_auc",
        "original_random_masked_auc",
        "strict_random_masked_auc",
        "keep_selected_only_auc",
        "keep_strict_random_only_auc",
        "selected_drop",
        "original_random_drop",
        "strict_random_drop",
        "selected_minus_original_random_drop",
        "selected_minus_strict_random_drop",
        "keep_selected_auc_minus_keep_random_auc",
        "keep_selected_direction_agreement",
        "keep_strict_random_direction_agreement",
        "original_random_overlap_gt50_frac",
        "strict_random_overlap_gt50_frac",
    ]
    for metric in metrics:
        row[f"{metric}_mean"] = float(df[metric].mean())
        row[f"{metric}_sd"] = float(df[metric].std(ddof=1)) if len(df) > 1 else 0.0
    row["strict_nonoverlap_frac"] = float(
        df["strict_nonoverlap_paths"].sum()
        / (df["strict_nonoverlap_paths"].sum() + df["strict_minoverlap_fallback_paths"].sum())
    )
    return row


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = [summarize_scope(df, "all_cell_folds")]
    for cell in CELLS:
        rows.append(summarize_scope(df[df["cell"].astype(str).eq(cell)], cell))
    return pd.DataFrame(rows)


def fmt_mean_sd(row: pd.Series, metric: str, digits: int = 3) -> str:
    return f"{row[f'{metric}_mean']:.{digits}f} +/- {row[f'{metric}_sd']:.{digits}f}"


def write_markdown(summary: pd.DataFrame) -> None:
    cols = [
        "scope",
        "n_folds",
        "n_events",
        "selected_drop",
        "original_random_drop",
        "strict_random_drop",
        "selected_minus_original_random_drop",
        "selected_minus_strict_random_drop",
        "keep_selected_only_auc",
        "keep_strict_random_only_auc",
        "keep_selected_auc_minus_keep_random_auc",
        "original_random_overlap_gt50_frac",
        "strict_random_overlap_gt50_frac",
    ]
    header = [
        "scope",
        "n_folds",
        "n_events",
        "selected_drop",
        "original_random_drop",
        "strict_random_drop",
        "sel_minus_orig",
        "sel_minus_strict",
        "keep_selected_auc",
        "keep_random_auc",
        "keep_auc_delta",
        "orig_overlap_gt50",
        "strict_overlap_gt50",
    ]
    lines = [
        "# Table 13. Transcript strict random-control and keep-only sensitivity",
        "",
        "All values are mean +/- SD across cell-folds within each scope.",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
    ]
    for _, row in summary.iterrows():
        values = [str(row["scope"]), str(int(row["n_folds"])), str(int(row["n_events"]))]
        for col in cols[3:]:
            values.append(fmt_mean_sd(row, col))
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Interpretation:",
            "- The overlap-excluded transcript random control sharply reduces high-overlap random windows.",
            "- Selected transcript masking remains larger than both the original and overlap-excluded random transcript masking controls.",
            "- Keep-selected-only retains more predictive signal than keeping overlap-excluded random windows only, supporting a sufficiency sensitivity while still showing that full-context input performs best.",
            "",
            f"Source summaries: `{SENS_ROOT}`",
        ]
    )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AEB8C2")
    ax.tick_params(colors=COLORS["muted"], labelsize=6.7, width=0.6, length=2.5)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.65, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(
        -0.08,
        1.09,
        letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )
    ax.text(
        0.02,
        1.085,
        title,
        transform=ax.transAxes,
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )


def add_mean_marker(ax, values: pd.Series, y: float, color: str, marker: str = "D") -> None:
    mean = values.mean()
    sd = values.std(ddof=1)
    ax.errorbar(
        mean,
        y,
        xerr=sd,
        fmt=marker,
        ms=4.8,
        color=color,
        ecolor=color,
        elinewidth=0.9,
        capsize=2.4,
        zorder=5,
    )


def plot(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(7.3, 4.25), facecolor="white")
    gs = fig.add_gridspec(1, 3, left=0.09, right=0.985, top=0.80, bottom=0.20, wspace=0.48)
    fig.suptitle(
        "Transcript control sensitivity",
        x=0.09,
        y=0.93,
        ha="left",
        fontsize=10.2,
        fontweight="bold",
        color=COLORS["ink"],
    )

    ax0 = fig.add_subplot(gs[0, 0])
    panel_label(ax0, "A", "Selected vs random masking")
    clean_axis(ax0)
    drop_specs = [
        ("Selected", "selected_drop", COLORS["selected"]),
        ("Original\nrandom", "original_random_drop", COLORS["random"]),
        ("Strict\nrandom", "strict_random_drop", COLORS["strict"]),
    ]
    y_positions = np.arange(len(drop_specs))[::-1]
    jitter = {"A375": -0.18, "A549": -0.06, "HT29": 0.06, "MCF7": 0.18}
    for y, (_, metric, _) in zip(y_positions, drop_specs):
        for cell in CELLS:
            sub = df[df["cell"].astype(str).eq(cell)]
            ax0.scatter(
                sub[metric],
                np.full(len(sub), y + jitter[cell]),
                s=10,
                color=CELL_COLORS[cell],
                alpha=0.52,
                linewidths=0,
                zorder=3,
            )
    for y, (_, metric, color) in zip(y_positions, drop_specs):
        add_mean_marker(ax0, df[metric], y, color)
    ax0.set_yticks(y_positions)
    ax0.set_yticklabels([spec[0] for spec in drop_specs])
    ax0.set_xlabel("Mean absolute logit drop")
    ax0.set_xlim(0.45, 2.65)

    ax1 = fig.add_subplot(gs[0, 1])
    panel_label(ax1, "B", "Random-window overlap")
    clean_axis(ax1)
    cell_summary = summary[summary["scope"].isin(CELLS)].set_index("scope").loc[CELLS]
    y = np.arange(len(CELLS))[::-1]
    orig = cell_summary["original_random_overlap_gt50_frac_mean"].to_numpy()
    strict = cell_summary["strict_random_overlap_gt50_frac_mean"].to_numpy()
    for yi, o, s in zip(y, orig, strict):
        ax1.plot([s, o], [yi, yi], color="#C8D1DA", lw=1.6, zorder=1)
    ax1.scatter(orig, y, s=28, color=COLORS["random"], zorder=3, label="Original random")
    ax1.scatter(strict, y, s=28, color=COLORS["strict"], zorder=4, label="Overlap-excluded")
    ax1.set_yticks(y)
    ax1.set_yticklabels(CELLS)
    ax1.set_xlim(0.00, 0.50)
    ax1.set_xlabel("Fraction with overlap > 0.5")

    ax2 = fig.add_subplot(gs[0, 2])
    panel_label(ax2, "C", "Keep-only sufficiency")
    clean_axis(ax2)
    auc_specs = [
        ("Full input", "base_auc", COLORS["base"]),
        ("Keep\nselected", "keep_selected_only_auc", COLORS["keep"]),
        ("Keep\nrandom", "keep_strict_random_only_auc", COLORS["random_keep"]),
    ]
    y_positions = np.arange(len(auc_specs))[::-1]
    for y, (_, metric, _) in zip(y_positions, auc_specs):
        for cell in CELLS:
            sub = df[df["cell"].astype(str).eq(cell)]
            ax2.scatter(
                sub[metric],
                np.full(len(sub), y + jitter[cell]),
                s=10,
                color=CELL_COLORS[cell],
                alpha=0.52,
                linewidths=0,
                zorder=3,
            )
    for y, (_, metric, color) in zip(y_positions, auc_specs):
        add_mean_marker(ax2, df[metric], y, color)
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([spec[0] for spec in auc_specs])
    ax2.set_xlabel("AUC")
    ax2.set_xlim(0.48, 0.95)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CELL_COLORS[cell], markeredgewidth=0, markersize=4.0, label=cell)
        for cell in CELLS
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.09, 0.055),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        handletextpad=0.3,
        columnspacing=0.9,
    )
    fig.text(
        0.985,
        0.064,
        "Dots are cell-folds; diamonds show mean +/- SD.",
        ha="right",
        fontsize=6.2,
        color=COLORS["muted"],
    )
    fig.savefig(FIG_PNG, dpi=450)
    fig.savefig(FIG_PDF)
    plt.close(fig)


def main() -> None:
    df = read_summaries()
    summary = build_summary(df)
    df.to_csv(PER_FOLD_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    SUMMARY_JSON.write_text(
        json.dumps(
            {
                "per_fold_csv": str(PER_FOLD_CSV),
                "summary_csv": str(SUMMARY_CSV),
                "figure_png": str(FIG_PNG),
                "figure_pdf": str(FIG_PDF),
                "summary": summary.to_dict(orient="records"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_markdown(summary)
    plot(df, summary)
    print(PER_FOLD_CSV)
    print(SUMMARY_CSV)
    print(SUMMARY_MD)
    print(FIG_PNG)
    print(FIG_PDF)


if __name__ == "__main__":
    main()
