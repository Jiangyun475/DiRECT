#!/usr/bin/env python3
"""Plot the Figure 6 explanation-first v2 panel."""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt  # noqa: E402


HERE = Path(__file__).resolve().parent
PREFIX = "figure6_external_explainability_first_v2"

MAIN = HERE / f"{PREFIX}_main_cases.csv"
REVIEW = HERE / f"{PREFIX}_diverse_candidates_after_review.csv"
SUMMARY = HERE / f"{PREFIX}_summary.json"
OUT_PNG = HERE / f"{PREFIX}_panel.png"
OUT_PDF = HERE / f"{PREFIX}_panel.pdf"

COLORS = {
    "gene_selectivity_ratio": "#2B6CB0",
    "fragment_selectivity_ratio": "#DD6B20",
    "joint_selectivity_ratio": "#2F855A",
}

LABELS = {
    "gene_selectivity_ratio": "Transcript window",
    "fragment_selectivity_ratio": "Chemical fragment",
    "joint_selectivity_ratio": "Joint mask",
}


def clean_float(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.2f}"


def case_labels(df: pd.DataFrame, compact: bool) -> list[str]:
    labels = []
    for _, row in df.iterrows():
        if compact:
            label = f"{row['GeneSymbol']} ({row['external_direction']})"
        else:
            label = f"{row['ChemicalName']} / {row['GeneSymbol']} ({row['external_direction']})"
            label = "\n".join(textwrap.wrap(label, width=34))
        labels.append(label)
    return labels


def plot_ratio_panel(ax: plt.Axes, df: pd.DataFrame, title: str, compact: bool) -> None:
    y = np.arange(len(df))
    offsets = [-0.22, 0.0, 0.22]
    for offset, key in zip(offsets, COLORS):
        values = pd.to_numeric(df[key], errors="coerce").to_numpy()
        ax.scatter(values, y + offset, s=72, color=COLORS[key], label=LABELS[key], zorder=3)
        for x, yy in zip(values, y + offset):
            if np.isfinite(x):
                ax.text(x + 0.06, yy, clean_float(x), va="center", ha="left", fontsize=8)
    ax.axvline(1.0, color="#4A5568", lw=1.0, ls="--", alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(case_labels(df, compact), fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Selected-mask drop / matched-random drop")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax.set_axisbelow(True)
    xmax = max(3.8, float(np.nanmax(df[list(COLORS)].to_numpy())) + 0.8)
    ax.set_xlim(0.7, xmax)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)


def main() -> None:
    main_df = pd.read_csv(MAIN)
    review_df = pd.read_csv(REVIEW)
    summary = json.loads(SUMMARY.read_text())

    fig = plt.figure(figsize=(13.5, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[0.9, 1.5], height_ratios=[1, 1])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    funnel_labels = [
        "Masking audits",
        "Direction matched",
        "Strong dual",
        "Core exact-DE",
        "Diverse review",
    ]
    funnel_values = [
        summary["masking_audited_rows_loaded"],
        summary["direction_matched_rows"],
        summary["main_ready_cases"],
        summary["main_core_exact_de_cases"],
        summary["diverse_candidates_after_review"],
    ]
    y = np.arange(len(funnel_labels))
    colors = ["#718096", "#4A5568", "#2B6CB0", "#2F855A", "#DD6B20"]
    ax_a.barh(y, funnel_values, color=colors, height=0.58)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(funnel_labels, fontsize=10)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Events")
    ax_a.set_title("A. Explanation-first filter", loc="left", fontsize=12, fontweight="bold")
    for yy, value in zip(y, funnel_values):
        ax_a.text(value + max(funnel_values) * 0.02, yy, str(value), va="center", ha="left", fontsize=10)
    ax_a.set_xlim(0, max(funnel_values) * 1.18)
    ax_a.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax_a.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax_a.spines[spine].set_visible(False)

    plot_ratio_panel(
        ax_b,
        main_df,
        "B. Main-text core: exact A549 external DE",
        compact=True,
    )
    plot_ratio_panel(
        ax_c,
        review_df,
        "C. Diverse strong candidates pending manual literature review",
        compact=False,
    )

    ax_b.legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(
        "DIRECT external evidence, selected by perturbation-tested explanation strength",
        x=0.02,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.025,
        "Ratios compare selected transcript windows/fragments against matched random masks. "
        "CTD-derived diverse candidates require manual full-text and structure review before main-text use.",
        fontsize=9,
        color="#4A5568",
    )
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print({"png": str(OUT_PNG), "pdf": str(OUT_PDF)})


if __name__ == "__main__":
    main()
