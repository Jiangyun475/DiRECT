#!/usr/bin/env python3
"""Plot Figure 5E external response consistency audit."""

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
    "muted": "#666666",
    "axis": "#555555",
    "grid": "#E8E8E8",
    "paper": "#FBFBFA",
    "header": "#F0F2F3",
    "up": "#C45A3B",
    "down": "#3F6FA6",
    "consistent": "#2F7D62",
    "weak": "#B88A2D",
    "discordant": "#B56A62",
    "opposite": "#9A9A9A",
    "none": "#C9C9C9",
    "not_covered": "#ECECEC",
    "cell_edge": "#D9D9D9",
}


GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8.2,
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


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    global_summary = pd.read_csv(SRC / "figure5e_cmap24_global_group_consistency_summary.csv")
    counts = pd.read_csv(SRC / "figure5e_cmap24_gene_conditioned_consistency_counts.csv")
    top = pd.read_csv(SRC / "figure5e_cmap24_gene_conditioned_top_examples.csv")
    global_summary.to_csv(DATA / "panel_e_cmap24_global_group_consistency_v3.csv", index=False)
    counts.to_csv(DATA / "panel_e_cmap24_gene_conditioned_consistency_counts_v3.csv", index=False)
    top.to_csv(DATA / "panel_e_cmap24_gene_conditioned_top_examples_v3.csv", index=False)
    return global_summary, counts, top


def status_fill(status: str) -> str:
    return {
        "supported": "#E6F0EA",
        "weak": "#F4EBD7",
        "not_covered": "#EFEFEF",
        "insufficient": "#F2F2F2",
        "discordant": "#F1E3E1",
        "covered": "#EAF0F5",
    }.get(status, COLORS["paper"])


def status_text_color(status: str) -> str:
    return {
        "supported": COLORS["consistent"],
        "weak": COLORS["weak"],
        "not_covered": COLORS["muted"],
        "insufficient": COLORS["muted"],
        "discordant": COLORS["discordant"],
        "covered": COLORS["axis"],
    }.get(status, COLORS["ink"])


def infer_rows(global_summary: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    primary = global_summary[global_summary["analysis_subset"].eq("exclude_explanation_overlap")].copy()
    count_primary = counts[
        counts["analysis_subset"].eq("exclude_explanation_overlap")
        & counts["threshold"].eq("q<=0.10 & |logOR|>=0.50")
    ].copy()
    primary = primary.set_index("group")
    count_primary = count_primary.set_index("group")

    rows: list[dict[str, object]] = []
    for group in GROUP_ORDER:
        g = primary.loc[group]
        c = count_primary.loc[group]
        direction = str(g["internal_direction"])
        hit_compounds = int(g["external_hit_compounds"])
        exposed_events = int(g["external_exposed_events"])
        tested_genes = int(c["n_tested_genes"])
        consistent_genes = int(c["n_direction_consistent_genes"])
        opposite_genes = int(c["n_direction_opposite_genes"])
        log_or = float(g["external_log_or_up"])
        q_value = float(g["external_bh_q"])
        matches = bool(g["external_direction_matches_internal"])

        if hit_compounds == 0:
            coverage_status = "not_covered"
            coverage_label = "not covered"
            global_status = "not_covered"
            global_label = "not assessed"
        else:
            coverage_status = "covered" if hit_compounds >= 1000 else "weak"
            coverage_label = f"{compact_n(hit_compounds)} compounds\n{compact_n(exposed_events)} rows"
            if matches and q_value <= 0.10 and abs(log_or) >= 0.05:
                global_status = "supported"
                global_label = f"consistent\nlogOR {log_or:+.2f}"
            elif matches:
                global_status = "weak"
                global_label = f"weak\nlogOR {log_or:+.2f}"
            else:
                global_status = "discordant"
                global_label = f"opposite\nlogOR {log_or:+.2f}"

        if tested_genes == 0:
            gene_status = "insufficient"
            gene_label = "insufficient"
        elif consistent_genes > opposite_genes and consistent_genes >= 5:
            gene_status = "supported"
            gene_label = f"{consistent_genes}/{opposite_genes}\nconsistent/opposite"
        elif consistent_genes > opposite_genes:
            gene_status = "weak"
            gene_label = f"{consistent_genes}/{opposite_genes}\nsparse support"
        else:
            gene_status = "discordant"
            gene_label = f"{consistent_genes}/{opposite_genes}\nconsistent/opposite"

        if hit_compounds == 0:
            conclusion_status = "not_covered"
            conclusion_label = "not covered"
        elif global_status == "supported" and gene_status in {"supported", "weak"}:
            conclusion_status = "supported"
            conclusion_label = "supported"
        elif global_status == "supported":
            conclusion_status = "supported"
            conclusion_label = "global support"
        elif global_status == "discordant" or gene_status == "discordant":
            conclusion_status = "discordant"
            conclusion_label = "discordant"
        else:
            conclusion_status = "weak"
            conclusion_label = "weak"

        rows.append(
            {
                "group": group,
                "cluster_rank": int(g["cluster_rank"]),
                "internal_direction": direction,
                "internal_log_or_up": float(g["internal_log_or_up"]),
                "external_hit_compounds": hit_compounds,
                "external_exposed_events": exposed_events,
                "external_log_or_up": log_or,
                "external_log_or_low": float(g["external_log_or_low"]),
                "external_log_or_high": float(g["external_log_or_high"]),
                "external_bh_q": q_value,
                "external_direction_matches_internal": matches,
                "n_tested_genes": tested_genes,
                "n_direction_consistent_genes": consistent_genes,
                "n_direction_opposite_genes": opposite_genes,
                "coverage_status": coverage_status,
                "coverage_label": coverage_label,
                "global_status": global_status,
                "global_label": global_label,
                "gene_status": gene_status,
                "gene_label": gene_label,
                "conclusion_status": conclusion_status,
                "conclusion_label": conclusion_label,
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(DATA / "panel_e_cmap24_audit_matrix_v3.csv", index=False)
    return audit


def draw_status_cell(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    status: str,
    *,
    fontsize: float = 6.2,
    weight: str = "normal",
) -> None:
    ax.add_patch(
        plt.Rectangle(
            (x, y),
            w,
            h,
            transform=ax.transAxes,
            facecolor=status_fill(status),
            edgecolor=COLORS["cell_edge"],
            linewidth=0.55,
            zorder=1,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=status_text_color(status),
        fontweight=weight,
        linespacing=1.2,
        zorder=2,
    )


def draw_panel_e(ax: plt.Axes, global_summary: pd.DataFrame, counts: pd.DataFrame) -> None:
    ax.axis("off")
    audit = infer_rows(global_summary, counts)
    covered = audit[audit["external_hit_compounds"].gt(0)].copy()
    covered["display_label"] = covered.apply(
        lambda r: f"{r['group']}  {str(r['internal_direction']).lower()}", axis=1
    )

    ax.text(-0.02, 1.04, "e", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top", color=COLORS["ink"])
    ax.text(
        0.04,
        1.04,
        "External audit: partial transfer of selected-substructure direction patterns",
        transform=ax.transAxes,
        fontsize=8.6,
        fontweight="bold",
        va="top",
        color=COLORS["ink"],
    )

    left = ax.inset_axes([0.075, 0.300, 0.500, 0.545])
    right = ax.inset_axes([0.660, 0.300, 0.270, 0.545])
    y = np.arange(len(covered))[::-1]

    left.axvspan(-0.30, 0.0, color=COLORS["down"], alpha=0.045, lw=0)
    left.axvspan(0.0, 0.18, color=COLORS["up"], alpha=0.045, lw=0)
    left.axvline(0, color="#999999", lw=0.7, zorder=1)
    left.grid(axis="x", color=COLORS["grid"], lw=0.55, zorder=0)

    status_colors = {
        "supported": COLORS["consistent"],
        "weak": COLORS["weak"],
        "discordant": COLORS["discordant"],
    }
    status_markers = {"supported": "o", "weak": "o", "discordant": "D"}

    for yi, row in zip(y, covered.itertuples(index=False), strict=True):
        status = row.conclusion_status
        color = status_colors.get(status, COLORS["muted"])
        marker = status_markers.get(status, "o")
        x_mid = row.external_log_or_up
        x_low = row.external_log_or_low
        x_high = row.external_log_or_high
        left.hlines(yi, x_low, x_high, color=color, lw=1.25, alpha=0.82, zorder=2)
        left.plot([x_low, x_low], [yi - 0.075, yi + 0.075], color=color, lw=0.9, alpha=0.82, zorder=2)
        left.plot([x_high, x_high], [yi - 0.075, yi + 0.075], color=color, lw=0.9, alpha=0.82, zorder=2)
        face = color if status == "supported" else "white"
        left.scatter(
            x_mid,
            yi,
            s=30 if marker == "o" else 34,
            marker=marker,
            facecolor=face,
            edgecolor=color,
            linewidth=1.0,
            zorder=3,
        )
        left.text(
            0.145,
            yi,
            f"{compact_n(row.external_hit_compounds)} cmpd",
            ha="left",
            va="center",
            fontsize=5.8,
            color=COLORS["muted"],
        )

    left.set_xlim(-0.30, 0.18)
    left.set_ylim(-0.60, len(covered) - 0.40)
    left.set_yticks(y)
    left.set_yticklabels(covered["display_label"].tolist(), fontweight="bold")
    for tick, direction in zip(left.get_yticklabels(), covered["internal_direction"].tolist(), strict=True):
        tick.set_color(COLORS["up"] if direction == "up" else COLORS["down"])
    left.set_xticks([-0.20, -0.10, 0.00, 0.10])
    left.set_xlabel("CMap2020 logOR toward up response", labelpad=2)
    left.set_title("Global external direction", loc="left", pad=5, fontweight="bold")
    style_axis(left)

    right.axvline(0, color="#999999", lw=0.7, zorder=1)
    right.grid(axis="x", color=COLORS["grid"], lw=0.55, zorder=0)
    for yi, row in zip(y, covered.itertuples(index=False), strict=True):
        consistent = int(row.n_direction_consistent_genes)
        opposite = int(row.n_direction_opposite_genes)
        if consistent + opposite == 0:
            right.scatter(0, yi, s=18, facecolor="#F3F3F3", edgecolor=COLORS["none"], linewidth=0.8, zorder=3)
            continue
        if opposite:
            right.barh(yi, -opposite, height=0.42, color=COLORS["discordant"], alpha=0.58, edgecolor="none", zorder=2)
            right.text(-opposite - 2.2, yi, str(opposite), ha="right", va="center", fontsize=5.8, color=COLORS["muted"])
        if consistent:
            right.barh(yi, consistent, height=0.42, color=COLORS["consistent"], alpha=0.86, edgecolor="none", zorder=2)
            right.text(consistent + 2.2, yi, str(consistent), ha="left", va="center", fontsize=5.8, color=COLORS["muted"])

    right.set_xlim(-60, 60)
    right.set_ylim(-0.60, len(covered) - 0.40)
    right.set_yticks(y)
    right.set_yticklabels([])
    right.tick_params(axis="y", length=0)
    right.set_xticks([-50, -25, 0, 25, 50])
    right.set_xlabel("Significant genes", labelpad=2)
    right.set_title("Gene-conditioned support", loc="left", pad=5, fontweight="bold")
    right.text(-36, len(covered) - 0.58, "opposite", fontsize=5.6, color=COLORS["discordant"], ha="center")
    right.text(35, len(covered) - 0.58, "consistent", fontsize=5.6, color=COLORS["consistent"], ha="center")
    style_axis(right)

    ax.text(
        0.075,
        0.075,
        "CMap2020 24 h audit; overlap rows excluded. D3/U1 lacked matched compounds; D2 had sparse gene-conditioned support. Partial transfer, not causal validation.",
        transform=ax.transAxes,
        fontsize=5.45,
        color=COLORS["muted"],
        ha="left",
    )


def main() -> None:
    setup_style()
    global_summary, counts, _top = load_data()
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 80 * mm), constrained_layout=False)
    ax = fig.add_axes([0.03, 0.06, 0.94, 0.86])
    draw_panel_e(ax, global_summary, counts)
    save_figure(fig, "panel_e_cmap24_external_response_consistency_v3")
    plt.close(fig)

    sys.path.insert(0, str(HERE / "scripts"))
    import plot_figure5_cd_expanded_v2 as cd_plot

    cd_plot.setup_style()
    panel_c, panel_d, _scores = cd_plot.load_and_stage_tables()
    fig_all = plt.figure(figsize=(180 * mm, 246 * mm), constrained_layout=False)
    gs = fig_all.add_gridspec(3, 1, left=0.04, right=0.965, top=0.975, bottom=0.045, hspace=0.24)
    ax_c = fig_all.add_subplot(gs[0, 0])
    ax_d = fig_all.add_subplot(gs[1, 0])
    ax_e = fig_all.add_subplot(gs[2, 0])
    cd_plot.draw_panel_c(ax_c, panel_c)
    cd_plot.draw_panel_d(ax_d, panel_d)
    draw_panel_e(ax_e, global_summary, counts)
    save_figure(fig_all, "figure5_cde_external_response_consistency_v3_candidate")
    plt.close(fig_all)

    print(FIG / "panel_e_cmap24_external_response_consistency_v3.png")
    print(FIG / "figure5_cde_external_response_consistency_v3_candidate.png")
    print(DATA / "panel_e_cmap24_global_group_consistency_v3.csv")
    print(DATA / "panel_e_cmap24_gene_conditioned_consistency_counts_v3.csv")


if __name__ == "__main__":
    main()
