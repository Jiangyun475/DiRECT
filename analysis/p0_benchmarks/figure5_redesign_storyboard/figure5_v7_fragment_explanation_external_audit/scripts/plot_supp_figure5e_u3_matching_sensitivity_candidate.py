#!/usr/bin/env python3
"""Supplementary U3 matching-sensitivity panel for corrected Figure 5E."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "figure5_v7_fragment_explanation_external_audit"
)
DATA = HERE / "data"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#222222",
    "muted": "#666666",
    "axis": "#555555",
    "grid": "#E8E8E8",
    "up": "#C45A3B",
    "down": "#3F6FA6",
    "opposite": "#8E8E8E",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def compact_n(value: float | int) -> str:
    value = int(value)
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def main() -> None:
    setup_style()
    rows = pd.read_csv(DATA / "figure5e_atom_smarts_corrected_external_expression_audit_candidate.csv")
    rows = rows[
        rows["dataset"].eq("CMap2020_24h_exclude_explanation_overlap")
        & rows["group"].eq("U3")
    ].copy()
    order = {
        "representative_atom_smarts": 0,
        "quality_filtered_union_atom_smarts": 1,
        "any_self_hit_union_atom_smarts": 2,
    }
    labels = {
        "representative_atom_smarts": "representative",
        "quality_filtered_union_atom_smarts": "corrected union",
        "any_self_hit_union_atom_smarts": "over-broad union",
    }
    rows["order"] = rows["strategy"].map(order)
    rows = rows.sort_values("order")
    rows.to_csv(DATA / "supp_figure5e_u3_matching_sensitivity_candidate.csv", index=False)

    mm = 1 / 25.4
    fig, ax = plt.subplots(figsize=(92 * mm, 54 * mm), constrained_layout=False)
    fig.subplots_adjust(left=0.30, right=0.70, top=0.78, bottom=0.31)
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    ax.axvspan(-0.055, 0, color=COLORS["down"], alpha=0.055, zorder=0)
    ax.axvspan(0, 0.075, color=COLORS["up"], alpha=0.055, zorder=0)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    ax.set_axisbelow(True)

    for yy, row in zip(y, rows.itertuples(index=False)):
        corrected = row.strategy != "any_self_hit_union_atom_smarts"
        color = COLORS["up"] if corrected and row.log_or_up > 0 else COLORS["opposite"]
        marker = "o" if corrected else "X"
        ax.errorbar(
            row.log_or_up,
            yy,
            xerr=[[row.log_or_up - row.log_or_low], [row.log_or_high - row.log_or_up]],
            fmt=marker,
            markersize=5.0,
            markerfacecolor=color if corrected else "white",
            markeredgecolor=color,
            markeredgewidth=0.95,
            ecolor=color,
            elinewidth=1.05,
            capsize=2.2,
            zorder=3,
        )
        ax.text(
            0.082,
            yy,
            f"{int(row.n_queries)} queries; {compact_n(row.hit_compounds)} compounds",
            va="center",
            ha="left",
            fontsize=6.2,
            color=COLORS["muted"],
            clip_on=False,
        )

    ax.set_yticks(y, [labels[s] for s in rows["strategy"]])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-0.055, 0.078)
    ax.set_xticks([-0.05, 0, 0.05])
    ax.set_xlabel("U3 CMap2020 log odds toward up response")
    ax.set_title("Supplementary U3 matching-sensitivity audit", loc="left", fontweight="bold", pad=6)
    fig.text(
        0.30,
        0.07,
        "Over-broad union mixes same-cluster fragments with different element signatures and reverses the U3 trend.",
        ha="left",
        va="bottom",
        fontsize=5.8,
        color=COLORS["muted"],
    )

    out = FIG / "supp_figure5e_u3_matching_sensitivity_candidate"
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
        if ext == "png":
            kwargs["dpi"] = 450
        fig.savefig(out.with_suffix(f".{ext}"), **kwargs)
    plt.close(fig)
    print(out.with_suffix(".png"))
    print(DATA / "supp_figure5e_u3_matching_sensitivity_candidate.csv")


if __name__ == "__main__":
    main()
