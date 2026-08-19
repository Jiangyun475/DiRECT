#!/usr/bin/env python3
"""Plot corrected Figure 5E atom-SMARTS external expression audit.

The panel uses source-preserving atom SMARTS queries and excludes over-broad
fragment-union matching from the main audit view.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/figure5_v7_fragment_explanation_external_audit"
)
DATA = HERE / "data"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]
DOWN = "#5B8CC0"
UP = "#D37A68"
DISCORDANT = "#7A7A7A"
NEUTRAL = "#C7CCD1"
TEXT = "#202124"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.frameon": False,
    }
)


def fmt_q(q: float) -> str:
    if not math.isfinite(q):
        return "NA"
    if q < 0.001:
        return f"{q:.1e}"
    return f"{q:.3f}"


def compact_n(value: float) -> str:
    value = int(value)
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def load_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = DATA / "figure5e_atom_smarts_corrected_external_expression_audit_candidate.csv"
    df = pd.read_csv(path)
    cmap = df[
        df["dataset"].eq("CMap2020_24h_exclude_explanation_overlap")
        & df["group"].isin(GROUP_ORDER)
    ].copy()
    main = cmap[cmap["strategy"].eq("quality_filtered_union_atom_smarts")].copy()
    main["group"] = pd.Categorical(main["group"], GROUP_ORDER, ordered=True)
    main = main.sort_values("group")

    u3 = cmap[cmap["group"].eq("U3")].copy()
    order = {
        "representative_atom_smarts": 0,
        "quality_filtered_union_atom_smarts": 1,
        "any_self_hit_union_atom_smarts": 2,
    }
    u3["order"] = u3["strategy"].map(order)
    u3 = u3.sort_values("order")
    return main, u3


def draw_main(ax: plt.Axes, rows: pd.DataFrame) -> None:
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color="#222222", lw=0.8, alpha=0.7, zorder=0)
    ax.axvspan(-0.28, 0, color=DOWN, alpha=0.055, zorder=0)
    ax.axvspan(0, 0.12, color=UP, alpha=0.055, zorder=0)

    for yi, row in zip(y, rows.itertuples(index=False)):
        direction_color = UP if row.internal_direction == "up" else DOWN
        matched = bool(row.direction_match)
        significant = bool(float(row.bh_q) < 0.10)
        color = direction_color if matched else DISCORDANT
        alpha = 0.95 if significant else 0.62
        marker = "o" if matched else "X"
        xerr = [[row.log_or_up - row.log_or_low], [row.log_or_high - row.log_or_up]]
        ax.errorbar(
            row.log_or_up,
            yi,
            xerr=xerr,
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=2.4,
            markersize=5.2,
            markeredgewidth=0.7,
            markeredgecolor="#2E2E2E" if matched else color,
            markerfacecolor=color if significant else "white",
            alpha=alpha,
            zorder=3,
        )
        ax.text(
            0.145,
            yi,
            f"{compact_n(row.hit_compounds)} cmpd   {compact_n(row.exposed_events)} rows   q={fmt_q(float(row.bh_q))}",
            va="center",
            ha="left",
            color="#4B4F54",
            fontsize=6.6,
        )

    labels = [f"{r.group} ({r.internal_direction})" for r in rows.itertuples(index=False)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.28, 0.23)
    ax.set_ylim(-0.75, len(rows) - 0.25)
    ax.set_xlabel("CMap2020 log odds toward up response")
    ax.set_title("Corrected atom-SMARTS external audit", loc="left", fontweight="bold", pad=5)
    ax.text(-0.27, len(rows) - 0.55, "down-biased", color=DOWN, ha="left", va="bottom", fontsize=6.6)
    ax.text(0.02, len(rows) - 0.55, "up-biased", color=UP, ha="left", va="bottom", fontsize=6.6)
    ax.grid(axis="x", color="#E7E9EC", lw=0.6)


def draw_u3(ax: plt.Axes, u3: pd.DataFrame) -> None:
    labels = {
        "representative_atom_smarts": "representative",
        "quality_filtered_union_atom_smarts": "corrected union",
        "any_self_hit_union_atom_smarts": "over-broad union",
    }
    y = np.arange(len(u3))[::-1]
    ax.axvline(0, color="#222222", lw=0.8, alpha=0.7, zorder=0)
    ax.axvspan(-0.055, 0, color=DOWN, alpha=0.06, zorder=0)
    ax.axvspan(0, 0.075, color=UP, alpha=0.06, zorder=0)
    for yi, row in zip(y, u3.itertuples(index=False)):
        corrected = row.strategy != "any_self_hit_union_atom_smarts"
        color = UP if corrected and row.log_or_up > 0 else DISCORDANT
        ax.errorbar(
            row.log_or_up,
            yi,
            xerr=[[row.log_or_up - row.log_or_low], [row.log_or_high - row.log_or_up]],
            fmt="o" if corrected else "X",
            color=color,
            ecolor=color,
            capsize=2.2,
            elinewidth=1.0,
            markersize=5,
            markeredgewidth=0.7,
            markeredgecolor=color,
            markerfacecolor=color if corrected else "white",
            zorder=3,
        )
        ax.text(
            0.082,
            yi,
            f"{int(row.n_queries)} queries; {compact_n(row.hit_compounds)} cmpd",
            va="center",
            ha="left",
            fontsize=6.5,
            color="#4B4F54",
        )
    ax.set_yticks(y)
    ax.set_yticklabels([labels[s] for s in u3["strategy"]])
    ax.set_xlim(-0.055, 0.145)
    ax.set_ylim(-0.65, len(u3) - 0.25)
    ax.set_xlabel("U3 external log odds")
    ax.set_title("U3 matching sensitivity", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="x", color="#E7E9EC", lw=0.6)


def main() -> None:
    main_rows, u3_rows = load_rows()
    plot_rows = main_rows.copy()
    plot_rows.to_csv(DATA / "panel_e_corrected_atom_smarts_audit_plot_rows_candidate.csv", index=False)

    fig = plt.figure(figsize=(7.1, 4.25), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[2.35, 1.0],
        hspace=0.48,
        left=0.13,
        right=0.83,
        top=0.91,
        bottom=0.20,
    )
    ax_main = fig.add_subplot(gs[0, 0])
    ax_u3 = fig.add_subplot(gs[1, 0])
    draw_main(ax_main, main_rows)
    draw_u3(ax_u3, u3_rows)

    fig.text(
        0.13,
        0.06,
        "Queries are atom-SMARTS reconstructed from selected atoms in source compounds.\n"
        "Main audit uses same-element-signature union; over-broad union is shown only as a failed sensitivity check.",
        ha="left",
        va="bottom",
        fontsize=6.3,
        color="#565A60",
    )

    out = FIG / "panel_e_corrected_atom_smarts_external_audit_candidate"
    fig.savefig(out.with_suffix(".png"), dpi=450)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    print(out.with_suffix(".png"))
    print(DATA / "panel_e_corrected_atom_smarts_audit_plot_rows_candidate.csv")


if __name__ == "__main__":
    main()
