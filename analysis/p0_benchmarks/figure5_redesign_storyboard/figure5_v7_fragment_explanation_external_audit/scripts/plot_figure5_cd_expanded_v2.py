#!/usr/bin/env python3
"""Plot expanded-grid Figure 5C/D candidate panels.

Panel C: global selected-fragment structure groups from an expanded clustering grid.
Panel D: gene-conditioned direction amplification examples in the same clustering space.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

from figure5_style import (
    DOWN_BLUE,
    DOWN_BLUE_LIGHT,
    FONT,
    apply_typography,
    draw_panel_title,
)


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "figure5_v7_fragment_explanation_external_audit"
)
DATA = HERE / "data"
FIG = HERE / "figures"
EXPANDED = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "outputs_v1/cluster_strategy_search_expanded_v2"
)
DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


COLORS = {
    "ink": "#222222",
    "muted": "#666666",
    "axis": "#555555",
    "grid": "#E8E8E8",
    "up": "#C45A3B",
    "up_light": "#E9B29D",
    "down": DOWN_BLUE,
    "down_light": DOWN_BLUE_LIGHT,
    "track": "#F2F2F2",
}


FAMILY_LABELS = {
    "amino_alcohol": "amino alc.",
    "cyclic_amine": "cyclic amine",
    "unassigned": "unassigned",
    "unassigned_heteroatom": "unassigned het.",
    "aliphatic_heterocycle": "aliph. het.",
    "tertiary_amine": "tert. amine",
}


def setup_style() -> None:
    apply_typography()


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(colors=COLORS["ink"], width=0.5)
    ax.xaxis.label.set_color(COLORS["ink"])
    ax.yaxis.label.set_color(COLORS["ink"])
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(COLORS["axis"])
        ax.spines[side].set_linewidth(0.55)


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    draw_panel_title(ax, letter, title, COLORS["ink"])


def compact_n(value: float | int) -> str:
    value = int(value)
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def mol_image(smiles: str, size: tuple[int, int] = (250, 155)) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
    if mol is None:
        return np.ones((size[1], size[0], 3), dtype=float)
    return np.asarray(Draw.MolToImage(mol, size=size, kekulize=True))


def load_and_stage_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel_c = pd.read_csv(EXPANDED / "recommended_panel_c_selected_fragment_groups_expanded_v2.csv")
    panel_d = pd.read_csv(EXPANDED / "recommended_panel_d_gene_conditioned_examples_all_clusters_expanded_v2.csv")
    scores = pd.read_csv(EXPANDED / "expanded_v2_strategy_panel_scores.csv")

    panel_c.to_csv(DATA / "panel_c_selected_fragment_structure_groups_expanded_v2.csv", index=False)
    panel_d.to_csv(DATA / "panel_d_gene_conditioned_fragment_examples_expanded_v2.csv", index=False)
    scores.to_csv(DATA / "si_cluster_strategy_expanded_v2_panel_scores.csv", index=False)
    return panel_c, panel_d, scores


def draw_panel_c(ax: plt.Axes, data: pd.DataFrame) -> None:
    ax.axis("off")
    panel_title(ax, "C", "Selected-fragment structure groups from expanded clustering")

    data = data.sort_values("log_odds_ratio_up").reset_index(drop=True)
    plot_ax = ax.inset_axes([0.08, 0.16, 0.43, 0.67])
    style_axis(plot_ax)

    y = np.arange(len(data))
    plot_ax.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    plot_ax.set_axisbelow(True)
    plot_ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)

    for yy, row in zip(y, data.itertuples(index=False)):
        val = float(row.log_odds_ratio_up)
        color = COLORS["up"] if val > 0 else COLORS["down"]
        plot_ax.plot([0, val], [yy, yy], color=color, linewidth=3.2, solid_capstyle="round", zorder=2)
        plot_ax.scatter([val], [yy], s=34, color=color, edgecolor="white", linewidth=0.65, zorder=3)
        ha = "left" if val > 0 else "right"
        offset = 0.05 if val > 0 else -0.05
        plot_ax.text(
            val + offset,
            yy,
            f"OR {float(row.direction_or_vs_background):.2f}",
            va="center",
            ha=ha,
            fontsize=FONT["annotation"],
            color=COLORS["ink"],
        )

    labels = [str(row.proposed_group_label) for row in data.itertuples(index=False)]
    plot_ax.set_yticks(y, labels)
    plot_ax.tick_params(axis="y", length=0, pad=3)
    plot_ax.set_xlim(-1.30, 1.28)
    plot_ax.set_xlabel("log odds toward up response", labelpad=4)
    plot_ax.set_xticks([-1.0, -0.5, 0, 0.5, 1.0])

    mol_area = ax.inset_axes([0.57, 0.06, 0.39, 0.82])
    mol_area.axis("off")
    mol_area.text(
        0,
        1.02,
        "representative selected fragments",
        transform=mol_area.transAxes,
        fontsize=FONT["annotation"],
        color=COLORS["muted"],
        ha="left",
    )

    gallery = data.sort_values("recommended_panel_order").reset_index(drop=True)
    for idx, row in enumerate(gallery.itertuples(index=False)):
        r, c = divmod(idx, 2)
        x0 = 0.02 + c * 0.50
        y0 = 0.705 - r * 0.325
        cell = mol_area.inset_axes([x0, y0, 0.44, 0.185])
        cell.axis("off")
        cell.imshow(mol_image(row.representative_item, (245, 145)))

        color = COLORS["up"] if float(row.log_odds_ratio_up) > 0 else COLORS["down"]
        family = FAMILY_LABELS.get(str(row.dominant_family), str(row.dominant_family))
        mol_area.text(
            x0,
            y0 + 0.200,
            f"{row.proposed_group_label}  {family}",
            transform=mol_area.transAxes,
            fontsize=FONT["annotation"],
            fontweight="bold",
            color=color,
            ha="left",
            va="bottom",
        )
        mol_area.text(
            x0,
            y0 - 0.016,
            f"C{int(row.cluster_rank)}; {compact_n(row.n_events)} events",
            transform=mol_area.transAxes,
            fontsize=FONT["micro"],
            color=COLORS["muted"],
            ha="left",
            va="top",
        )


def draw_panel_d(ax: plt.Axes, data: pd.DataFrame) -> None:
    ax.axis("off")
    panel_title(ax, "D", "Gene-conditioned amplification of selected-fragment direction")

    data = data.copy()
    data["plot_label"] = [
        f"{r.gene_symbol} x C{int(r.cluster_rank)}"
        for r in data.itertuples(index=False)
    ]
    data = data.sort_values("log_or_cluster_vs_same_gene_bg").reset_index(drop=True)

    plot_ax = ax.inset_axes([0.10, 0.19, 0.52, 0.63])
    style_axis(plot_ax)
    y = np.arange(len(data))
    plot_ax.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    plot_ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)

    for yy, row in zip(y, data.itertuples(index=False)):
        val = float(row.log_or_cluster_vs_same_gene_bg)
        color = COLORS["up"] if val > 0 else COLORS["down"]
        plot_ax.plot([0, val], [yy, yy], color=color, linewidth=3.2, solid_capstyle="round", zorder=2)
        plot_ax.scatter([val], [yy], s=34, color=color, edgecolor="white", linewidth=0.65, zorder=3)

    plot_ax.set_yticks(y, data["plot_label"])
    plot_ax.tick_params(axis="y", length=0, pad=3)
    plot_ax.set_xlim(-3.75, 2.75)
    plot_ax.set_xticks([-3, -2, -1, 0, 1, 2])
    plot_ax.set_xlabel("log odds vs same-gene background", labelpad=4)

    text_ax = ax.inset_axes([0.66, 0.19, 0.31, 0.63], sharey=plot_ax)
    text_ax.axis("off")
    text_ax.set_ylim(plot_ax.get_ylim())
    text_ax.text(0.00, len(data) - 0.22, "selected / background", fontsize=5.8, color=COLORS["muted"])
    text_ax.text(0.78, len(data) - 0.22, "OR", fontsize=5.8, color=COLORS["muted"], ha="right")

    for yy, row in zip(y, data.itertuples(index=False)):
        color = COLORS["up"] if float(row.log_or_cluster_vs_same_gene_bg) > 0 else COLORS["down"]
        selected = f"{int(row.up_in)}/{int(row.n_in)} up"
        bg = f"bg {float(row.up_fraction_gene_bg):.2f}"
        text_ax.text(0.00, yy, f"{selected}; {bg}", va="center", fontsize=5.8, color=COLORS["ink"])
        text_ax.text(
            0.78,
            yy,
            f"{float(row.or_cluster_vs_same_gene_bg):.1f}",
            va="center",
            ha="right",
            fontsize=5.8,
            color=color,
        )

def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.035}
        if ext == "png":
            kwargs["dpi"] = 420
        fig.savefig(FIG / f"{stem}.{ext}", **kwargs)


def draw_supplementary_summary(scores: pd.DataFrame) -> None:
    gene_pairs = pd.read_csv(EXPANDED / "canonical_strategy_gene_conditioned_all_pairs_expanded_v2.csv")
    setup_style()
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 84 * mm), constrained_layout=False)
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.965, top=0.78, bottom=0.19, wspace=0.38)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    selected = scores[
        (scores["support_tier"] == "n500")
        & (scores["unit"] == "selected_fragment")
        & (scores["panel_has_3_up_3_down"])
    ].copy()
    family = scores[
        (scores["support_tier"] == "n500")
        & (scores["strategy"] == "selected_family_baseline_expanded_ref")
    ]
    family_y = float(family["panel_mean_abs_log_or"].iloc[0]) if len(family) else np.nan

    ax = axes[0]
    style_axis(ax)
    mins = sorted(selected["min_events_per_item"].dropna().astype(int).unique())
    values = [
        selected[selected["min_events_per_item"].astype(int).eq(m)]["panel_mean_abs_log_or"].dropna().to_numpy()
        for m in mins
    ]
    bp = ax.boxplot(values, positions=np.arange(len(mins)), widths=0.55, patch_artist=True, showfliers=False)
    for box in bp["boxes"]:
        box.set(facecolor="#D8E4F1", edgecolor=COLORS["down"], linewidth=0.8)
    for part in ["whiskers", "caps", "medians"]:
        for item in bp[part]:
            item.set(color=COLORS["axis"], linewidth=0.75)
    if np.isfinite(family_y):
        ax.axhline(family_y, color=COLORS["up"], linewidth=1.0, linestyle="--")
        ax.text(0.98, family_y + 0.015, "SMARTS family", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=5.4, color=COLORS["up"])
    ax.set_xticks(np.arange(len(mins)), [str(m) for m in mins])
    ax.set_xlabel("min events per fragment")
    ax.set_ylabel("balanced-panel mean |logOR|")
    ax.set_title("selected-fragment grid", loc="left", fontweight="bold", fontsize=7.0)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55)

    ax = axes[1]
    style_axis(ax)
    unit_summary = (
        scores[scores["support_tier"].eq("n500")]
        .groupby("unit", dropna=False)["panel_mean_abs_log_or"]
        .max()
        .reindex(["selected_family", "selected_fragment", "murcko_scaffold", "full_compound"])
        .dropna()
    )
    labels = {
        "selected_family": "SMARTS\nfamily",
        "selected_fragment": "selected\nfragment",
        "murcko_scaffold": "scaffold",
        "full_compound": "full\ncompound",
    }
    x = np.arange(len(unit_summary))
    bar_colors = [COLORS["muted"], COLORS["down"], "#6A8F70", "#9C7B55"][: len(unit_summary)]
    ax.bar(x, unit_summary.values, color=bar_colors, width=0.62)
    ax.set_xticks(x, [labels.get(k, k) for k in unit_summary.index])
    ax.set_ylim(0, max(unit_summary.max() * 1.18, 1.0))
    ax.set_ylabel("best panel mean |logOR|")
    ax.set_title("resolution control", loc="left", fontweight="bold", fontsize=7.0)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55)
    for xi, val in zip(x, unit_summary.values):
        ax.text(xi, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=5.5)

    ax = axes[2]
    style_axis(ax)
    support = gene_pairs[
        (gene_pairs["n_in"] >= 10)
        & (gene_pairs["compounds_in"] >= 10)
        & (gene_pairs["n_out"] >= 35)
        & (gene_pairs["gene_total_events"] >= 45)
    ].copy()
    vals = support["log_or_cluster_vs_same_gene_bg"].dropna().to_numpy()
    ax.hist(vals, bins=np.linspace(-3.6, 2.8, 33), color="#D8D8D8", edgecolor="white", linewidth=0.25)
    ax.axvline(0, color=COLORS["axis"], linewidth=0.8)
    ax.set_xlabel("gene-conditioned logOR")
    ax.set_ylabel("gene-cluster pairs")
    ax.set_title("canonical gene-context pairs", loc="left", fontweight="bold", fontsize=7.0)
    ax.text(
        0.98,
        0.92,
        f"{len(support)} pairs\n{int((support['log_or_cluster_vs_same_gene_bg'] > 0).sum())} up-shifted\n{int((support['log_or_cluster_vs_same_gene_bg'] < 0).sum())} down-shifted",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.6,
        color=COLORS["ink"],
    )
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55)

    fig.text(
        0.065,
        0.965,
        "Supplementary audit: clustering sensitivity and gene-conditioned pair distribution",
        ha="left",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color=COLORS["ink"],
    )
    save_figure(fig, "supp_figure5_cd_expanded_v2_cluster_gene_audit")
    plt.close(fig)


def main() -> None:
    setup_style()
    panel_c, panel_d, _scores = load_and_stage_tables()

    mm = 1 / 25.4

    fig_c = plt.figure(figsize=(180 * mm, 92 * mm), constrained_layout=False)
    ax_c = fig_c.add_axes([0.04, 0.06, 0.93, 0.86])
    draw_panel_c(ax_c, panel_c)
    save_figure(fig_c, "panel_c_selected_fragment_structure_groups_expanded_v2")
    plt.close(fig_c)

    fig_d = plt.figure(figsize=(180 * mm, 88 * mm), constrained_layout=False)
    ax_d = fig_d.add_axes([0.04, 0.06, 0.93, 0.86])
    draw_panel_d(ax_d, panel_d)
    save_figure(fig_d, "panel_d_gene_conditioned_fragment_amplification_expanded_v2")
    plt.close(fig_d)

    fig = plt.figure(figsize=(180 * mm, 168 * mm), constrained_layout=False)
    gs = fig.add_gridspec(2, 1, left=0.04, right=0.97, top=0.965, bottom=0.055, hspace=0.22)
    ax_c2 = fig.add_subplot(gs[0, 0])
    ax_d2 = fig.add_subplot(gs[1, 0])
    draw_panel_c(ax_c2, panel_c)
    draw_panel_d(ax_d2, panel_d)
    save_figure(fig, "figure5_cd_expanded_v2_candidate")
    plt.close(fig)

    draw_supplementary_summary(_scores)

    print(FIG / "panel_c_selected_fragment_structure_groups_expanded_v2.png")
    print(FIG / "panel_d_gene_conditioned_fragment_amplification_expanded_v2.png")
    print(FIG / "figure5_cd_expanded_v2_candidate.png")
    print(FIG / "supp_figure5_cd_expanded_v2_cluster_gene_audit.png")
    print(DATA / "panel_c_selected_fragment_structure_groups_expanded_v2.csv")
    print(DATA / "panel_d_gene_conditioned_fragment_examples_expanded_v2.csv")


if __name__ == "__main__":
    main()
