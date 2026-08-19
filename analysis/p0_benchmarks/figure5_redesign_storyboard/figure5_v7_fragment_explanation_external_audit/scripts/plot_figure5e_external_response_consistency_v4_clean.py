#!/usr/bin/env python3
"""Clean Figure 5E panel without in-plot no-hit/not-tested rows."""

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
SRC = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "outputs_v1/figure5e_external_substructure_consistency_fast_v3"
)
DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


COLORS = {
    "ink": "#222222",
    "muted": "#6F6F6F",
    "axis": "#555555",
    "grid": "#E9E9E9",
    "up": "#C45A3B",
    "down": "#3F6FA6",
    "consistent": "#2F7D62",
    "opposite": "#9A9A9A",
}


GLOBAL_ORDER = ["D1", "D2", "U2", "U3"]
GENE_ORDER = ["D1", "U2", "U3"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(colors=COLORS["ink"], width=0.5)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(COLORS["axis"])
        ax.spines[side].set_linewidth(0.55)


def compact_n(value: float | int) -> str:
    value = int(value)
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
        if ext == "png":
            kwargs["dpi"] = 450
        fig.savefig(FIG / f"{stem}.{ext}", **kwargs)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    global_summary = pd.read_csv(SRC / "figure5e_cmap24_global_group_consistency_summary.csv")
    counts = pd.read_csv(SRC / "figure5e_cmap24_gene_conditioned_consistency_counts.csv")
    global_summary.to_csv(DATA / "panel_e_cmap24_global_group_consistency_v4_clean.csv", index=False)
    counts.to_csv(DATA / "panel_e_cmap24_gene_conditioned_consistency_counts_v4_clean.csv", index=False)
    return global_summary, counts


def draw_panel_e_clean(ax: plt.Axes, global_summary: pd.DataFrame, counts: pd.DataFrame) -> None:
    ax.axis("off")
    ax.text(
        -0.015,
        1.08,
        "e",
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
        color=COLORS["ink"],
    )
    ax.text(
        0.04,
        1.08,
        "External CMap24 response consistency for covered structure groups",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        color=COLORS["ink"],
    )

    primary = global_summary[global_summary["analysis_subset"].eq("exclude_explanation_overlap")].copy()
    primary = primary[primary["external_hit_compounds"] > 0].copy()
    primary["group"] = pd.Categorical(primary["group"], GLOBAL_ORDER, ordered=True)
    primary = primary.sort_values("group")

    count_primary = counts[
        counts["analysis_subset"].eq("exclude_explanation_overlap")
        & counts["threshold"].eq("q<=0.10 & |logOR|>=0.50")
        & counts["group"].isin(GENE_ORDER)
    ].copy()
    count_primary = count_primary[count_primary["n_tested_genes"] > 0].copy()
    count_primary["group"] = pd.Categorical(count_primary["group"], GENE_ORDER, ordered=True)
    count_primary = count_primary.sort_values("group")

    left = ax.inset_axes([0.09, 0.24, 0.43, 0.58])
    right = ax.inset_axes([0.64, 0.24, 0.28, 0.58])
    style_axis(left)
    style_axis(right)

    y = np.arange(len(primary))
    ylabels = [
        f"{row.group} ({row.internal_direction})  {compact_n(row.external_hit_compounds)} cmpd"
        for row in primary.itertuples(index=False)
    ]
    left.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    left.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    left.set_axisbelow(True)
    left.set_yticks(y, ylabels)
    left.tick_params(axis="y", length=0, pad=3)
    left.set_ylim(-0.55, len(primary) - 0.45)
    left.invert_yaxis()
    left.set_xlim(-0.30, 0.10)
    left.set_xticks([-0.3, -0.2, -0.1, 0, 0.1])
    left.set_xlabel("external log odds toward up response", labelpad=4)
    left.set_title("global bias", loc="left", fontsize=7.0, fontweight="bold")

    for yy, row in zip(y, primary.itertuples(index=False)):
        expected_sign = 1 if str(row.internal_direction) == "up" else -1
        color = COLORS["up"] if expected_sign > 0 else COLORS["down"]
        match = bool(row.external_direction_matches_internal)
        weak = float(row.external_bh_q) > 0.10
        marker = "D" if not match else "o"
        face = "white" if (not match or weak) else color
        edge = COLORS["opposite"] if not match else color
        left.plot(
            [float(row.external_log_or_low), float(row.external_log_or_high)],
            [yy, yy],
            color=edge,
            linewidth=1.1,
            alpha=0.82,
            zorder=2,
        )
        left.scatter(
            [float(row.external_log_or_up)],
            [yy],
            marker=marker,
            s=42,
            facecolor=face,
            edgecolor=edge,
            linewidth=1.0,
            zorder=3,
        )
        q_text = "q<0.001" if float(row.external_bh_q) < 0.001 else f"q={float(row.external_bh_q):.2g}"
        left.text(0.098, yy, q_text, va="center", ha="right", fontsize=5.4, color=COLORS["muted"])

    gy = np.arange(len(count_primary))
    right.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    right.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    right.set_axisbelow(True)
    right.set_yticks(
        gy,
        [
            f"{row.group}  {int(row.n_tested_genes)} genes"
            for row in count_primary.itertuples(index=False)
        ],
    )
    right.tick_params(axis="y", length=0, pad=3)
    right.set_ylim(-0.55, len(count_primary) - 0.45)
    right.invert_yaxis()
    right.set_xlim(-58, 42)
    right.set_xticks([-50, -25, 0, 25])
    right.set_xlabel("significant gene-level tests", labelpad=4)
    right.set_title("gene-conditioned", loc="left", fontsize=7.0, fontweight="bold")

    for yy, row in zip(gy, count_primary.itertuples(index=False)):
        consistent = int(row.n_direction_consistent_genes)
        opposite = int(row.n_direction_opposite_genes)
        right.barh(yy, consistent, color=COLORS["consistent"], height=0.42, edgecolor="white", linewidth=0.45)
        right.barh(yy, -opposite, color=COLORS["opposite"], height=0.42, edgecolor="white", linewidth=0.45)
        if consistent:
            right.text(
                consistent / 2 if consistent >= 6 else consistent + 1,
                yy,
                str(consistent),
                va="center",
                ha="center" if consistent >= 6 else "left",
                fontsize=5.8,
                color="white" if consistent >= 6 else COLORS["ink"],
            )
        if opposite:
            right.text(
                -opposite / 2 if opposite >= 6 else -opposite - 1,
                yy,
                str(opposite),
                va="center",
                ha="center" if opposite >= 6 else "right",
                fontsize=5.8,
                color="white" if opposite >= 6 else COLORS["ink"],
            )

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["down"], markeredgecolor=COLORS["down"], markersize=4.8, label="direction-consistent"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["down"], markersize=4.8, label="weak global trend"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=COLORS["opposite"], markersize=4.6, label="opposite global trend"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["consistent"], label="consistent genes"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["opposite"], label="opposite genes"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.09, 0.865),
        frameon=False,
        ncol=3,
        columnspacing=1.1,
        handletextpad=0.45,
        borderaxespad=0,
    )
    ax.text(
        0.09,
        0.055,
        "Primary view excludes direct explanation-overlap rows. D3/U1 lacked CMap24 compound coverage; D2 had no gene-level tests under count filters.",
        transform=ax.transAxes,
        fontsize=5.7,
        color=COLORS["muted"],
        ha="left",
    )
    ax.text(
        0.09,
        0.020,
        "This is an external response consistency audit, not causal validation of selected fragments.",
        transform=ax.transAxes,
        fontsize=5.7,
        color=COLORS["muted"],
        ha="left",
    )


def main() -> None:
    setup_style()
    global_summary, counts = load_data()
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 74 * mm), constrained_layout=False)
    ax = fig.add_axes([0.03, 0.06, 0.94, 0.86])
    draw_panel_e_clean(ax, global_summary, counts)
    save_figure(fig, "panel_e_cmap24_external_response_consistency_v4_clean")
    plt.close(fig)
    print(FIG / "panel_e_cmap24_external_response_consistency_v4_clean.png")


if __name__ == "__main__":
    main()
