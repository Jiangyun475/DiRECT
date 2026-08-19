#!/usr/bin/env python3
"""Redraw Figure 5 with the revised DiRECT terminology without touching source assets."""

from __future__ import annotations

import json
import os
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs"
OUTPUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(HERE / ".cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OLD_ROOT = Path("/mnt/old_disk/jiangyun/cgi_data_pipeline7")
SOURCE = (
    OLD_ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "figure5_v7_fragment_explanation_external_audit"
)
SOURCE_DATA = SOURCE / "data"
SOURCE_SCRIPTS = SOURCE / "scripts"
EXPANDED = (
    OLD_ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "outputs_v1/cluster_strategy_search_expanded_v2"
)


def load_helper(name: str, path: Path):
    """Load a read-only legacy helper after remapping its old absolute mount."""
    source = path.read_text(encoding="utf-8").replace(
        "/home/data/jiangyun/cgi_data_pipeline7",
        "/mnt/old_disk/jiangyun/cgi_data_pipeline7",
    )
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


old_plot = load_helper("figure5_old_ab", SOURCE_SCRIPTS / "plot_figure5_v7.py")
cd_plot = load_helper("figure5_old_cd", SOURCE_SCRIPTS / "plot_figure5_cd_expanded_v2.py")
old_plot.DATA = SOURCE_DATA

COLORS = cd_plot.COLORS
CLUSTER_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]
EVIDENCE_CAP = 5.0


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compact_n(value: float | int) -> str:
    value = int(value)
    return f"{value / 1000:.1f}k" if value >= 1000 else str(value)


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.055}
        if ext == "png":
            kwargs["dpi"] = 420
        fig.savefig(OUTPUT / f"{stem}.{ext}", **kwargs)


def draw_panel_a(parent: plt.Axes) -> None:
    parent.axis("off")
    cd_plot.panel_title(parent, "A", "DiRECT-selected transcript windows organize by shared MOA")
    summary = read_json(SOURCE_DATA / "panel_a_moa_window_summary.json")
    null = pd.read_csv(SOURCE_DATA / "panel_a_moa_window_permutation_null.csv")

    values = [
        summary["same_selected_jaccard_mean"],
        summary["different_selected_jaccard_mean"],
        summary["same_random_jaccard_mean"],
    ]
    labels = [
        "shared MOA\nselected",
        "non-overlapping MOA\nselected",
        "shared MOA\nmatched random",
    ]
    colors = [old_plot.COLORS["same"], old_plot.COLORS["different"], old_plot.COLORS["random"]]

    bar_ax = parent.inset_axes([0.055, 0.15, 0.42, 0.62])
    old_plot.style_axis(bar_ax)
    x = np.arange(3)
    bar_ax.bar(x, values, width=0.58, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    bar_ax.set_ylim(0, 0.90)
    bar_ax.set_yticks([0, 0.3, 0.6, 0.9])
    bar_ax.set_xticks(x, labels)
    bar_ax.set_ylabel("Transcript-window overlap (Jaccard)")
    bar_ax.grid(axis="y", color=old_plot.COLORS["grid"], linewidth=0.55, zorder=0)
    for xx, value in zip(x, values):
        bar_ax.text(xx, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=6.1)
    bar_ax.set_xlim(-0.55, 2.55)

    specs = [
        (
            "same_selected_minus_random_jaccard",
            summary["same_selected_minus_random_jaccard"],
            "null: selected − matched random",
        ),
        (
            "same_minus_different_selected_jaccard",
            summary["same_minus_different_selected_jaccard"],
            "null: shared-MOA − non-overlapping-MOA",
        ),
    ]
    for i, (column, observed, title) in enumerate(specs):
        ax = parent.inset_axes([0.59, 0.58 - i * 0.35, 0.34, 0.17])
        null_values = null[column].dropna()
        ax.hist(null_values, bins=38, color=old_plot.COLORS["null"],
                edgecolor="white", linewidth=0.22)
        ax.axvline(observed, color=old_plot.COLORS["same"], linewidth=1.4)
        lo, hi = min(float(null_values.min()), observed), max(float(null_values.max()), observed)
        span = max(hi - lo, 1e-6)
        ax.set_xlim(lo - 0.08 * span, hi + 0.22 * span)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=4.6, length=1.8, width=0.45, pad=1)
        ax.set_title(title, loc="left", fontsize=5.8, pad=1)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.text(1.012, 0.82, f"obs={observed:.3f}", transform=ax.transAxes,
                ha="left", va="center", fontsize=5.3,
                color=old_plot.COLORS["same"], clip_on=False)

    parent.text(
        0.93, 0.035,
        f"{summary['pair_rows']:,} pairs; {summary['usable_moa_classes']} MOA classes; "
        f"permutation P={summary['permutation_p_same_minus_different_selected']:.1e}",
        transform=parent.transAxes, ha="right", fontsize=5.9, color=old_plot.COLORS["ink"],
    )


def draw_panel_b(parent: plt.Axes) -> None:
    """Reuse the verified KLHL9 tracks and replace only the panel heading."""
    old_plot.draw_panel_b(parent)
    # The first two parent-level text artists are the panel letter and heading.
    for artist in parent.texts:
        if artist.get_text() == "A transcript-window example: KLHL9 routing":
            artist.set_text("A DiRECT transcript-window example: KLHL9 routing")


def draw_panel_c(parent: plt.Axes, data: pd.DataFrame) -> None:
    parent.axis("off")
    cd_plot.panel_title(parent, "C", "DiRECT-selected-fragment structural clusters")
    data = data.sort_values("log_odds_ratio_up").reset_index(drop=True)

    ax = parent.inset_axes([0.08, 0.27, 0.43, 0.56])
    cd_plot.style_axis(ax)
    y = np.arange(len(data))
    ax.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    for yy, row in zip(y, data.itertuples(index=False)):
        value = float(row.log_odds_ratio_up)
        color = COLORS["up"] if value > 0 else COLORS["down"]
        ax.plot([0, value], [yy, yy], color=color, linewidth=3.2,
                solid_capstyle="round", zorder=2)
        ax.scatter([value], [yy], s=34, color=color, edgecolor="white", linewidth=0.65, zorder=3)
        ha, offset = "left", 0.05
        ax.text(value + offset, yy,
                f"direction OR={float(row.direction_or_vs_background):.2f}",
                va="center", ha=ha, fontsize=5.45, color=COLORS["ink"],
                bbox={"boxstyle": "square,pad=0.06", "facecolor": "white",
                      "edgecolor": "none", "alpha": 0.88})
    ax.set_yticks(y, [str(row.proposed_group_label) for row in data.itertuples(index=False)])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-1.42, 1.43)
    ax.set_xticks([-1.0, -0.5, 0, 0.5, 1.0])
    ax.set_xlabel(
        "Log odds ratio for up response\n(cluster vs all other selected fragments)",
        labelpad=4,
    )

    parent.text(
        0.08, 0.018,
        "Canonical clustering: Morgan radius 2, Butina cutoff 0.50, ≥20 events per selected fragment.",
        transform=parent.transAxes, fontsize=5.8, color=COLORS["muted"], ha="left",
    )

    gallery_ax = parent.inset_axes([0.57, 0.10, 0.39, 0.78])
    gallery_ax.axis("off")
    gallery_ax.text(0, 1.02, "Representative selected fragments from each cluster",
                    transform=gallery_ax.transAxes, fontsize=6.2,
                    color=COLORS["muted"], ha="left")
    gallery = data.sort_values("recommended_panel_order").reset_index(drop=True)
    for idx, row in enumerate(gallery.itertuples(index=False)):
        rr, cc = divmod(idx, 2)
        x0, y0 = 0.02 + cc * 0.50, 0.705 - rr * 0.325
        cell = gallery_ax.inset_axes([x0, y0, 0.44, 0.185])
        cell.axis("off")
        cell.imshow(cd_plot.mol_image(row.representative_item, (245, 145)))
        color = COLORS["up"] if float(row.log_odds_ratio_up) > 0 else COLORS["down"]
        family = cd_plot.FAMILY_LABELS.get(str(row.dominant_family), str(row.dominant_family))
        gallery_ax.text(x0, y0 + 0.200, f"{row.proposed_group_label}  {family}",
                        transform=gallery_ax.transAxes, fontsize=5.35,
                        fontweight="bold", color=color, ha="left", va="bottom")
        gallery_ax.text(x0, y0 - 0.016,
                        f"C{int(row.cluster_rank)}; {compact_n(row.n_events)} events",
                        transform=gallery_ax.transAxes, fontsize=5.05,
                        color=COLORS["muted"], ha="left", va="top")


def draw_panel_d(parent: plt.Axes, data: pd.DataFrame) -> None:
    parent.axis("off")
    cd_plot.panel_title(parent, "D", "Gene-conditioned amplification in selected-fragment clusters")
    data = data.copy()
    data["plot_label"] = [f"{r.gene_symbol} × C{int(r.cluster_rank)}" for r in data.itertuples(index=False)]
    data = data.sort_values("log_or_cluster_vs_same_gene_bg").reset_index(drop=True)

    ax = parent.inset_axes([0.10, 0.29, 0.52, 0.53])
    cd_plot.style_axis(ax)
    y = np.arange(len(data))
    ax.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    for yy, row in zip(y, data.itertuples(index=False)):
        value = float(row.log_or_cluster_vs_same_gene_bg)
        color = COLORS["up"] if value > 0 else COLORS["down"]
        ax.plot([0, value], [yy, yy], color=color, linewidth=3.2,
                solid_capstyle="round", zorder=2)
        ax.scatter([value], [yy], s=34, color=color, edgecolor="white", linewidth=0.65, zorder=3)
    ax.set_yticks(y, data["plot_label"])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-3.75, 2.75)
    ax.set_xticks([-3, -2, -1, 0, 1, 2])
    ax.set_xlabel("Log odds ratio for up response\n(cluster vs same-gene background)", labelpad=4)

    table = parent.inset_axes([0.66, 0.29, 0.31, 0.53], sharey=ax)
    table.axis("off")
    table.set_ylim(ax.get_ylim())
    table.text(0.00, len(data) - 0.22, "selected / background",
               fontsize=5.6, color=COLORS["muted"])
    table.text(0.96, len(data) - 0.22, "direction OR", fontsize=5.6,
               color=COLORS["muted"], ha="right")
    for yy, row in zip(y, data.itertuples(index=False)):
        color = COLORS["up"] if float(row.log_or_cluster_vs_same_gene_bg) > 0 else COLORS["down"]
        table.text(0.00, yy,
                   f"{int(row.up_in)}/{int(row.n_in)} up; bg {float(row.up_fraction_gene_bg):.2f}",
                   va="center", fontsize=5.8, color=COLORS["ink"])
        table.text(0.96, yy, f"{float(row.or_cluster_vs_same_gene_bg):.1f}",
                   va="center", ha="right", fontsize=5.8, color=color)

    parent.text(
        0.10, 0.058,
        "Coverage criterion: ≥10 selected events and ≥10 unique compounds per gene–cluster pair.",
        transform=parent.transAxes, fontsize=5.8, color=COLORS["muted"], ha="left",
    )
    parent.text(
        0.10, 0.018,
        "Displayed cases are an illustrative subset spanning both directions; they are not a complete screen or causal evidence.",
        transform=parent.transAxes, fontsize=5.8, color=COLORS["muted"], ha="left",
    )


def signed_evidence(row: pd.Series) -> float:
    expected_sign = 1 if str(row["internal_direction"]) == "up" else -1
    aligned = expected_sign * float(row["log_or_up"])
    q_value = max(float(row["bh_q"]), 1e-300)
    return float(np.sign(aligned) * -np.log10(q_value))


def load_panel_e() -> pd.DataFrame:
    rows = pd.read_csv(SOURCE_DATA / "figure5e_atom_smarts_corrected_external_expression_audit_candidate.csv")
    rows = rows[
        rows["dataset"].eq("CMap2020_24h_exclude_explanation_overlap")
        & rows["strategy"].eq("quality_filtered_union_atom_smarts")
        & rows["group"].isin(CLUSTER_ORDER)
    ].copy()
    rows["group"] = pd.Categorical(rows["group"], CLUSTER_ORDER, ordered=True)
    rows = rows.sort_values("group")
    rows["delta_up_pp"] = (rows["up_fraction"] - rows["background_up_fraction"]) * 100
    rows["aligned_score"] = rows.apply(signed_evidence, axis=1)
    rows["display_score"] = rows["aligned_score"].clip(-EVIDENCE_CAP, EVIDENCE_CAP)
    rows["capped"] = rows["aligned_score"].abs().gt(EVIDENCE_CAP)
    return rows


def draw_panel_e(parent: plt.Axes, rows: pd.DataFrame) -> None:
    parent.axis("off")
    cd_plot.panel_title(parent, "E", "Within-source consistency of DiRECT-selected cluster direction")
    ax = parent.inset_axes([0.10, 0.33, 0.61, 0.44])
    cd_plot.style_axis(ax)
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    ax.axvspan(-1.2, 0, color="#8E8E8E", alpha=0.055, zorder=0)
    ax.axvspan(0, EVIDENCE_CAP, color=COLORS["up"], alpha=0.035, zorder=0)
    ax.axvline(-np.log10(0.05), color="#BBBBBB", linewidth=0.65, linestyle="--", zorder=1)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    for yy, row in zip(y, rows.itertuples(index=False)):
        expected = COLORS["up"] if row.internal_direction == "up" else COLORS["down"]
        aligned, significant = float(row.aligned_score) > 0, float(row.bh_q) < 0.10
        color = expected if aligned else "#8E8E8E"
        marker = "o" if aligned else "X"
        face = color if significant and aligned else "white"
        x = float(row.display_score)
        ax.plot([0, x], [yy, yy], color=color, linewidth=1.8,
                solid_capstyle="round", alpha=0.88, zorder=2)
        if bool(row.capped):
            marker = ">" if x > 0 else "<"
        ax.scatter([x], [yy], marker=marker, s=40 if row.capped else 32,
                   facecolor=face, edgecolor=color, linewidth=0.95, zorder=3)
        if bool(row.capped):
            ax.text(x - 0.18 if x > 0 else x + 0.18, yy + 0.30,
                    f"actual {float(row.aligned_score):.1f}", va="center",
                    ha="right" if x > 0 else "left", fontsize=5.1,
                    color=COLORS["muted"], clip_on=False,
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "white",
                          "edgecolor": "none", "alpha": 0.92})
    ax.set_yticks(y, [f"{r.group} ({r.internal_direction})" for r in rows.itertuples(index=False)])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-1.05, 5.35)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xticks([-1, 0, -np.log10(0.05), 2, 5])
    ax.set_xticklabels(["-1", "0", "1.3\nFDR=0.05", "2", "5"])
    ax.set_xlabel("Direction-aligned evidence (signed −log10 FDR, capped at 5)", labelpad=5)
    ax.xaxis.label.set_size(6.6)

    table = parent.inset_axes([0.75, 0.33, 0.23, 0.44], sharey=ax)
    table.axis("off")
    table.set_ylim(ax.get_ylim())
    table.text(0.00, len(rows) - 0.20, "coverage", fontsize=5.8, color=COLORS["muted"])
    table.text(0.93, len(rows) - 0.20, "Delta up", fontsize=5.8,
               color=COLORS["muted"], ha="right")
    for yy, row in zip(y, rows.itertuples(index=False)):
        table.text(0.00, yy,
                   f"{compact_n(row.hit_compounds)} cmpd; {compact_n(row.exposed_events)} rows",
                   va="center", fontsize=5.75, color=COLORS["ink"])
        sign = "+" if float(row.delta_up_pp) >= 0 else ""
        table.text(0.93, yy, f"{sign}{float(row.delta_up_pp):.1f} pp",
                   va="center", ha="right", fontsize=5.75, color=COLORS["muted"])

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["down"],
                   markeredgecolor=COLORS["down"], markersize=4.6, label="aligned, FDR<0.10"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                   markeredgecolor=COLORS["down"], markersize=4.6, label="aligned, weak"),
        plt.Line2D([0], [0], marker="X", color="none", markerfacecolor="white",
                   markeredgecolor="#8E8E8E", markersize=4.6, label="opposite trend"),
    ]
    parent.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.10, 0.815),
                  frameon=False, ncol=3, columnspacing=1.25,
                  handletextpad=0.45, borderaxespad=0, fontsize=5.8)
    parent.text(0.10, 0.074,
                "Positive scores support the C-panel cluster direction; capped markers report actual scores.",
                transform=parent.transAxes, fontsize=5.7, color=COLORS["muted"], ha="left")
    parent.text(0.10, 0.035,
                "Delta up reports the audited up-response fraction change; corrected atom-SMARTS matching excludes overlap rows.",
                transform=parent.transAxes, fontsize=5.7, color=COLORS["muted"], ha="left")


def main() -> None:
    cd_plot.setup_style()
    panel_c = pd.read_csv(EXPANDED / "recommended_panel_c_selected_fragment_groups_expanded_v2.csv")
    panel_d = pd.read_csv(EXPANDED / "recommended_panel_d_gene_conditioned_examples_all_clusters_expanded_v2.csv")
    panel_e = load_panel_e()

    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 328 * mm), constrained_layout=False)
    gs = fig.add_gridspec(5, 1, left=0.045, right=0.965, top=0.986, bottom=0.032,
                          hspace=0.20, height_ratios=[0.92, 0.82, 1.18, 1.00, 1.13])
    axes = [fig.add_subplot(gs[i, 0]) for i in range(5)]
    draw_panel_a(axes[0])
    draw_panel_b(axes[1])
    draw_panel_c(axes[2], panel_c)
    draw_panel_d(axes[3], panel_d)
    draw_panel_e(axes[4], panel_e)

    stem = "Figure5_DiRECT_revised_terminology_v1"
    save_figure(fig, stem)
    plt.close(fig)
    for ext in ("png", "pdf", "svg"):
        print(OUTPUT / f"{stem}.{ext}")


if __name__ == "__main__":
    main()
