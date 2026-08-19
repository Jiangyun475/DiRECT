#!/usr/bin/env python3
"""Assemble full Figure 5 ABCDE candidate with updated C/D/E panels.

A/B are kept from the Figure 5 v7 transcript-window audit.
C/D use the expanded-grid unsupervised selected-fragment structure groups.
E uses the CMap2020 24 h external response consistency audit.
"""

from __future__ import annotations

import os
import sys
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
SCRIPT_DIR = HERE / "scripts"
FIG = HERE / "figures"
DATA = HERE / "data"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCRIPT_DIR))

import plot_figure5_cd_expanded_v2 as cd_plot  # noqa: E402
import plot_figure5_v7 as old_plot  # noqa: E402
from figure5_style import FONT  # noqa: E402


GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]
EVIDENCE_CAP = 5.0


def fmt_q(q_value: float) -> str:
    if q_value < 0.001:
        return f"{q_value:.1e}"
    return f"{q_value:.3f}"


def compact_n(value: float | int) -> str:
    value = int(value)
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def signed_external_evidence(row: pd.Series | object) -> float:
    expected_sign = 1 if str(row.internal_direction) == "up" else -1
    aligned = expected_sign * float(row.log_or_up)
    q_value = max(float(row.bh_q), 1e-300)
    return float(np.sign(aligned) * -np.log10(q_value))


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.055}
        if ext == "png":
            kwargs["dpi"] = 420
        fig.savefig(FIG / f"{stem}.{ext}", **kwargs)


def load_corrected_e_rows() -> pd.DataFrame:
    rows = pd.read_csv(DATA / "figure5e_atom_smarts_corrected_external_expression_audit_candidate.csv")
    rows = rows[
        rows["dataset"].eq("CMap2020_24h_exclude_explanation_overlap")
        & rows["strategy"].eq("quality_filtered_union_atom_smarts")
        & rows["group"].isin(GROUP_ORDER)
    ].copy()
    rows["group"] = pd.Categorical(rows["group"], GROUP_ORDER, ordered=True)
    rows = rows.sort_values("group")
    rows["delta_up_pp"] = (rows["up_fraction"] - rows["background_up_fraction"]) * 100
    rows["aligned_evidence_score"] = rows.apply(signed_external_evidence, axis=1)
    rows["display_evidence_score"] = rows["aligned_evidence_score"].clip(
        lower=-EVIDENCE_CAP,
        upper=EVIDENCE_CAP,
    )
    rows["evidence_score_capped"] = rows["aligned_evidence_score"].abs().gt(EVIDENCE_CAP)
    rows.to_csv(DATA / "panel_e_corrected_atom_smarts_main_plot_rows_optimized_candidate.csv", index=False)
    return rows


def draw_panel_e_corrected(parent: plt.Axes, rows: pd.DataFrame) -> None:
    parent.axis("off")
    cd_plot.panel_title(parent, "E", "Within-source consistency of selected-fragment direction")

    ax = parent.inset_axes([0.10, 0.33, 0.61, 0.44])
    cd_plot.style_axis(ax)
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=cd_plot.COLORS["axis"], linewidth=0.75, zorder=1)
    ax.axvspan(-1.2, 0, color="#8E8E8E", alpha=0.055, zorder=0)
    ax.axvspan(0, EVIDENCE_CAP, color=cd_plot.COLORS["up"], alpha=0.035, zorder=0)
    ax.axvline(-np.log10(0.05), color="#BBBBBB", linewidth=0.65, linestyle="--", zorder=1)
    ax.grid(axis="x", color=cd_plot.COLORS["grid"], linewidth=0.55)
    ax.set_axisbelow(True)

    for yy, row in zip(y, rows.itertuples(index=False)):
        expected = cd_plot.COLORS["up"] if row.internal_direction == "up" else cd_plot.COLORS["down"]
        matched = float(row.aligned_evidence_score) > 0
        significant = float(row.bh_q) < 0.10
        color = expected if matched else "#8E8E8E"
        marker = "o" if matched else "X"
        face = color if significant and matched else "white"
        x = float(row.display_evidence_score)
        ax.plot([0, x], [yy, yy], color=color, linewidth=1.8, solid_capstyle="round", alpha=0.88, zorder=2)
        marker = ">" if bool(row.evidence_score_capped) and x > 0 else marker
        marker = "<" if bool(row.evidence_score_capped) and x < 0 else marker
        ax.scatter(
            [x],
            [yy],
            marker=marker,
            s=40 if bool(row.evidence_score_capped) else 32,
            facecolor=face,
            edgecolor=color,
            linewidth=0.95,
            zorder=3,
        )
        if bool(row.evidence_score_capped):
            ax.text(
                x - 0.18 if x > 0 else x + 0.18,
                yy + 0.30,
                f"actual {float(row.aligned_evidence_score):.1f}",
                va="center",
                ha="right" if x > 0 else "left",
                fontsize=FONT["micro"],
                color=cd_plot.COLORS["muted"],
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92),
                clip_on=False,
            )

    labels = [f"{row.group} ({row.internal_direction})" for row in rows.itertuples(index=False)]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-1.05, 5.35)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xticks([-1, 0, -np.log10(0.05), 2, 5])
    ax.set_xticklabels(["-1", "0", "1.3\nFDR=0.05", "2", "5"])
    ax.set_xlabel("Direction-aligned evidence (signed -log10 FDR, cap 5)", labelpad=5)
    ax.xaxis.label.set_size(FONT["axis_label"])

    table_ax = parent.inset_axes([0.75, 0.33, 0.23, 0.44], sharey=ax)
    table_ax.axis("off")
    table_ax.set_ylim(ax.get_ylim())
    table_ax.text(0.00, len(rows) - 0.20, "coverage", fontsize=FONT["annotation"], color=cd_plot.COLORS["muted"], ha="left", clip_on=False)
    table_ax.text(0.93, len(rows) - 0.20, "Delta up", fontsize=FONT["annotation"], color=cd_plot.COLORS["muted"], ha="right", clip_on=False)
    for yy, row in zip(y, rows.itertuples(index=False)):
        table_ax.text(
            0.00,
            yy,
            f"{compact_n(row.hit_compounds)} cmpd; {compact_n(row.exposed_events)} rows",
            va="center",
            ha="left",
            fontsize=FONT["annotation"],
            color=cd_plot.COLORS["ink"],
        )
        sign = "+" if float(row.delta_up_pp) >= 0 else ""
        table_ax.text(
            0.93,
            yy,
            f"{sign}{float(row.delta_up_pp):.1f} pp",
            va="center",
            ha="right",
            fontsize=FONT["annotation"],
            color=cd_plot.COLORS["muted"],
        )

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=cd_plot.COLORS["down"], markeredgecolor=cd_plot.COLORS["down"], markersize=4.6, label="aligned, FDR<0.10"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=cd_plot.COLORS["down"], markersize=4.6, label="aligned, weak"),
        plt.Line2D([0], [0], marker="X", color="none", markerfacecolor="white", markeredgecolor="#8E8E8E", markersize=4.6, label="opposite trend"),
    ]
    parent.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.10, 0.815),
        frameon=False,
        ncol=3,
        columnspacing=1.25,
        handletextpad=0.45,
        borderaxespad=0,
        fontsize=FONT["legend"],
    )
    parent.text(
        0.10,
        0.074,
        "Positive scores support the C-panel direction; capped markers report actual scores.",
        transform=parent.transAxes,
        fontsize=FONT["annotation"],
        color=cd_plot.COLORS["muted"],
        ha="left",
    )
    parent.text(
        0.10,
        0.035,
        "Delta up reports the external up-response fraction change; corrected atom-SMARTS matching excludes overlap rows.",
        transform=parent.transAxes,
        fontsize=FONT["annotation"],
        color=cd_plot.COLORS["muted"],
        ha="left",
    )


def main() -> None:
    cd_plot.setup_style()
    panel_c, panel_d, _scores = cd_plot.load_and_stage_tables()
    e_rows = load_corrected_e_rows()

    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 328 * mm), constrained_layout=False)
    gs = fig.add_gridspec(
        5,
        1,
        left=0.045,
        right=0.965,
        top=0.986,
        bottom=0.032,
        hspace=0.20,
        height_ratios=[0.92, 0.82, 1.18, 1.00, 1.13],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[2, 0])
    ax_d = fig.add_subplot(gs[3, 0])
    ax_e = fig.add_subplot(gs[4, 0])

    old_plot.draw_panel_a(ax_a)
    old_plot.draw_panel_b(ax_b)
    cd_plot.draw_panel_c(ax_c, panel_c)
    cd_plot.draw_panel_d(ax_d, panel_d)
    draw_panel_e_corrected(ax_e, e_rows)

    stem = "figure5_full_abcde_capped_external_evidence_optimized_candidate"
    save_figure(fig, stem)
    plt.close(fig)
    print(FIG / f"{stem}.png")
    print(FIG / f"{stem}.pdf")
    print(FIG / f"{stem}.svg")


if __name__ == "__main__":
    main()
