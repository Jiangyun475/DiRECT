#!/usr/bin/env python3
"""Plot Figure 5 v7: selected transcript-window and chemical-fragment audit."""

from __future__ import annotations

import json
import math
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


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/figure5_v7_fragment_explanation_external_audit"
DATA = HERE / "data"
FIG = HERE / "figures"
AUDIT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation/fragment_unsupervised_audit"
CHEMBL_SQLITE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/outputs_v1/full_chembl_sqlite_audit_v1"
FIG.mkdir(parents=True, exist_ok=True)


COLORS = {
    "ink": "#222222",
    "muted": "#666666",
    "axis": "#555555",
    "grid": "#ECECEC",
    "up": "#C45A3B",
    "up_light": "#E7A88F",
    "down": "#3F6FA6",
    "same": "#C45A3B",
    "different": "#B9AA8F",
    "random": "#BDBDBD",
    "chembl": "#2E6F64",
    "chembl_light": "#A5CFC3",
    "track": "#E8E8E8",
    "null": "#D8D8D8",
    "ci": "#D7D7D7",
}

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "aliphatic_heterocycle": "Aliph. heterocycle",
    "heteroaromatic_ring": "Heteroarom. ring",
    "ester_or_lactone": "Ester/lactone",
    "amide": "Amide",
    "halogenated_aromatic": "Halogenated",
    "aromatic_ring": "Aromatic ring",
    "aromatic_amine": "Aromatic amine",
    "cyclic_amine": "Cyclic amine",
    "tertiary_amine": "Tertiary amine",
    "unassigned": "Unassigned",
    "unassigned_heteroatom": "Unassigned heteroatom",
    "unassigned_aliphatic": "Unassigned aliphatic",
    "urea_or_carbamate": "Urea/carbamate",
}

SHORT_FAMILY_LABELS = {
    "Amino alcohol": "amino alc.",
    "Aliph. heterocycle": "aliph. het.",
    "Aliphatic heterocycle": "aliph. het.",
    "Cyclic amine": "cyclic amine",
    "Unassigned": "unassigned",
    "Unassigned heteroatom": "unassigned het.",
    "Unassigned aliphatic": "unassigned aliph.",
    "Tertiary amine": "tert. amine",
    "Aromatic ring": "arom. ring",
    "Heteroarom. ring": "heteroarom.",
    "Heteroaromatic ring": "heteroarom.",
}

COMPOUND_LABELS = {
    "beclomethasone-dipropionate": "beclomethasone-dip.",
    "clobetasol": "clobetasol",
    "dexamethasone": "dexamethasone",
    "methylprednisolone": "methylprednisolone",
    "triamcinolone": "triamcinolone",
}

REPRESENTATIVE_FRAGMENTS = {
    "amino_alcohol": "C[C@H](N)[C@@H](CO)OC",
    "aliphatic_heterocycle": "C[C@H](O)[C@@H]1Occ[C@@H]1C",
    "heteroaromatic_ring": "Cc1cc[nH]c1[C@H](C)N",
    "ester_or_lactone": "CCOC(C)=O",
    "amide": "C=CC(=O)NO",
    "halogenated_aromatic": "Fc1cccc(I)c1",
    "aromatic_ring": "c1ccccc1",
    "aromatic_amine": "Nc1ccccc1",
    "cyclic_amine": "C1CCNCC1",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.2,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.7,
            "ytick.labelsize": 5.7,
            "legend.fontsize": 5.6,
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


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(colors=COLORS["ink"], width=0.5)
    ax.xaxis.label.set_color(COLORS["ink"])
    ax.yaxis.label.set_color(COLORS["ink"])
    ax.spines["left"].set_color(COLORS["axis"])
    ax.spines["bottom"].set_color(COLORS["axis"])
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)


def panel_title(ax: plt.Axes, letter: str, text: str) -> None:
    ax.text(
        -0.02,
        1.1,
        letter.lower(),
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        color=COLORS["ink"],
    )
    ax.text(
        0.045,
        1.1,
        text,
        transform=ax.transAxes,
        fontsize=7.5,
        fontweight="bold",
        va="top",
        color=COLORS["ink"],
    )


def compact_n(value: float | int) -> str:
    value = int(value)
    if value >= 10_000:
        return f"{value / 1000:.1f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value}"


def mol_image(smiles: str, size: tuple[int, int] = (165, 95)):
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


def finite_log_or(up: float, down: float, total_up: float, total_down: float) -> float:
    other_up = total_up - up
    other_down = total_down - down
    return math.log(((up + 0.5) / (down + 0.5)) / ((other_up + 0.5) / (other_down + 0.5)))


def load_panel_c_unsupervised_groups() -> pd.DataFrame:
    clusters = pd.read_csv(AUDIT / "unsupervised_cluster_summary.csv").copy()
    trace = pd.read_csv(
        ROOT
        / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/outputs_v1/full_chembl_sqlite_audit_v1/sqlite_selected_cluster_exact_match_summary.csv"
    )
    total_events = float(clusters["n_events"].sum())
    total_up = float((clusters["n_events"] * clusters["up_fraction"]).sum())
    total_down = total_events - total_up
    clusters["up_n"] = clusters["n_events"] * clusters["up_fraction"]
    clusters["down_n"] = clusters["n_events"] - clusters["up_n"]
    clusters["log_odds_ratio_up"] = [
        finite_log_or(r.up_n, r.down_n, total_up, total_down)
        for r in clusters.itertuples(index=False)
    ]
    clusters["posthoc_label"] = clusters["dominant_manual_family"].map(FAMILY_LABELS).fillna(
        clusters["dominant_manual_family"]
    )
    clusters = clusters.merge(
        trace[
            [
                "cluster_rank",
                "valid_inchikey_rows",
                "exact_mapped_rows",
                "mapping_rate_valid_inchikey",
            ]
        ],
        on="cluster_rank",
        how="left",
    )

    eligible = clusters[
        (clusters["n_events"] >= 500)
        & (clusters["valid_inchikey_rows"] >= 100)
        & (clusters["exact_mapped_rows"] >= 30)
        & (clusters["mapping_rate_valid_inchikey"] >= 0.05)
    ].copy()
    down = eligible[eligible["log_odds_ratio_up"] <= -0.4].sort_values(
        ["n_events", "mapping_rate_valid_inchikey"], ascending=[False, False]
    ).head(3)
    up = eligible[eligible["log_odds_ratio_up"] >= 0.4].sort_values(
        ["n_events", "mapping_rate_valid_inchikey"], ascending=[False, False]
    ).head(3)
    groups = pd.concat([down, up], ignore_index=True).copy()
    groups = groups.sort_values("log_odds_ratio_up").reset_index(drop=True)
    groups["structure_group"] = [f"S{i}" for i in range(1, len(groups) + 1)]
    groups["direction"] = np.where(groups["log_odds_ratio_up"] >= 0, "up", "down")
    keep = [
        "structure_group",
        "cluster_rank",
        "cluster_id",
        "n_events",
        "n_unique_fragments",
        "up_n",
        "down_n",
        "up_fraction",
        "log_odds_ratio_up",
        "direction",
        "representative_fragment_smiles",
        "representative_fragment_events",
        "dominant_manual_family",
        "posthoc_label",
        "dominant_manual_family_fraction",
        "valid_inchikey_rows",
        "exact_mapped_rows",
        "mapping_rate_valid_inchikey",
    ]
    groups[keep].to_csv(DATA / "panel_c_unsupervised_structure_groups_candidate.csv", index=False)
    return groups[keep]


def load_panel_d_cluster_traceability() -> pd.DataFrame:
    out = pd.read_csv(
        DATA
        / "chembl_substructure_containment_candidate/panel_d_chembl_substructure_containment_summary.csv"
    ).copy()
    out["posthoc_label"] = out["posthoc_label"].replace(
        {
            "Fallback": "Unassigned",
            "Fallback heteroatom": "Unassigned heteroatom",
            "Fallback aliphatic": "Unassigned aliphatic",
        }
    )
    out = out.sort_values("chembl_molecules_containing_query", ascending=False).reset_index(drop=True)
    out.to_csv(DATA / "panel_d_unsupervised_structure_group_chembl_substructure_containment_candidate.csv", index=False)
    return out


def draw_panel_a(parent: plt.Axes) -> None:
    parent.axis("off")
    panel_title(parent, "A", "Selected transcript windows organize by shared MOA")
    summary = read_json(DATA / "panel_a_moa_window_summary.json")
    null = pd.read_csv(DATA / "panel_a_moa_window_permutation_null.csv")

    vals = [
        summary["same_selected_jaccard_mean"],
        summary["different_selected_jaccard_mean"],
        summary["same_random_jaccard_mean"],
    ]
    labels = ["same MOA\nselected", "different MOA\nselected", "same MOA\nrandom"]
    colors = [COLORS["same"], COLORS["different"], COLORS["random"]]

    bar_ax = parent.inset_axes([0.055, 0.15, 0.42, 0.62])
    style_axis(bar_ax)
    x = np.arange(3)
    bar_ax.bar(x, vals, width=0.58, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    bar_ax.set_ylim(0, 0.90)
    bar_ax.set_yticks([0, 0.3, 0.6, 0.9])
    bar_ax.set_xticks(x, labels)
    bar_ax.set_ylabel("window overlap (Jaccard)")
    bar_ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    for xi, val in zip(x, vals):
        bar_ax.text(xi, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=6.1, color=COLORS["ink"])
    bar_ax.set_xlim(-0.55, 2.55)

    specs = [
        (
            "same_selected_minus_random_jaccard",
            summary["same_selected_minus_random_jaccard"],
            "null: selected - random",
        ),
        (
            "same_minus_different_selected_jaccard",
            summary["same_minus_different_selected_jaccard"],
            "null: same-MOA - different-MOA",
        ),
    ]
    for i, (col, obs, label) in enumerate(specs):
        ax = parent.inset_axes([0.59, 0.58 - i * 0.35, 0.34, 0.17])
        vals_null = null[col].dropna()
        ax.hist(
            vals_null,
            bins=38,
            color=COLORS["null"],
            edgecolor="white",
            linewidth=0.22,
        )
        ax.axvline(obs, color=COLORS["same"], linewidth=1.4)
        lo = min(float(vals_null.min()), float(obs))
        hi = max(float(vals_null.max()), float(obs))
        span = max(hi - lo, 1e-6)
        ax.set_xlim(lo - 0.08 * span, hi + 0.22 * span)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=4.6, length=1.8, width=0.45, pad=1)
        ax.set_title(label, loc="left", fontsize=5.8, color=COLORS["ink"], pad=1)
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["axis"])
        ax.text(
            1.012,
            0.82,
            f"obs={obs:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=5.3,
            color=COLORS["same"],
            clip_on=False,
        )

    parent.text(
        0.93,
        0.035,
        f"{summary['pair_rows']:,} pairs; {summary['usable_moa_classes']} MOA classes; "
        f"permutation P={summary['permutation_p_same_minus_different_selected']:.1e}",
        transform=parent.transAxes,
        ha="right",
        fontsize=5.9,
        color=COLORS["ink"],
    )


def draw_panel_b(parent: plt.Axes) -> None:
    parent.axis("off")
    panel_title(parent, "B", "A transcript-window example: KLHL9 routing")
    cases = pd.read_csv(DATA / "panel_b_klhl9_transcript_windows.csv")
    cases = cases.sort_values(["selected_gene_start", "selected_gene_end"]).reset_index(drop=True)
    overlap_start = float(cases["selected_gene_start"].max())
    overlap_end = float(cases["selected_gene_end"].min())
    x_max = 1500

    ax = parent.inset_axes([0.075, 0.14, 0.875, 0.56])
    style_axis(ax)
    y = np.arange(len(cases))[::-1]
    labels = [COMPOUND_LABELS.get(str(name), str(name)) for name in cases["cmap_name"]]
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.75, len(cases) + 0.15)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_xlabel("KLHL9 transcript coordinate (nt)")
    cds_start = 545
    ax.axvline(cds_start, color=COLORS["muted"], linewidth=0.75, linestyle="--", zorder=2)
    ax.text(
        cds_start,
        len(cases) - 0.03,
        "CDS start",
        fontsize=6.3,
        color=COLORS["muted"],
        ha="center",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.4),
        zorder=8,
    )
    ax.axvspan(overlap_start, overlap_end, color=COLORS["same"], alpha=0.07, zorder=0)
    for yy, (_, row) in zip(y, cases.iterrows()):
        start = float(row["selected_gene_start"])
        end = float(row["selected_gene_end"])
        ax.plot([0, x_max], [yy, yy], color=COLORS["track"], linewidth=4.6, solid_capstyle="butt", zorder=1)
        ax.plot([start, end], [yy, yy], color=COLORS["up_light"], linewidth=5.2, solid_capstyle="butt", alpha=0.85, zorder=3)
        ax.plot([overlap_start, overlap_end], [yy, yy], color=COLORS["same"], linewidth=5.2, solid_capstyle="butt", zorder=4)
    ax.plot([], [], color=COLORS["up_light"], linewidth=4, label="selected")
    ax.plot([], [], color=COLORS["same"], linewidth=4, label="shared")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.08),
        frameon=False,
        ncol=2,
        handlelength=1.5,
        columnspacing=1.6,
        borderaxespad=0,
    )
    ax.text(0.995, 1.07, "mean Jaccard=0.951", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color=COLORS["muted"])


def draw_panel_c(parent: plt.Axes) -> None:
    parent.axis("off")
    panel_title(parent, "C", "Selected-fragment structure groups")

    data = load_panel_c_unsupervised_groups()
    data = data.sort_values("log_odds_ratio_up").reset_index(drop=True)

    plot_ax = parent.inset_axes([0.17, 0.13, 0.43, 0.68])
    style_axis(plot_ax)

    y = np.arange(len(data))
    plot_ax.axvline(0, color=COLORS["axis"], linewidth=0.6, linestyle="-", zorder=0)

    for yy, row in zip(y, data.itertuples(index=False)):
        val = float(row.log_odds_ratio_up)
        color = COLORS["up"] if val >= 0 else COLORS["down"]

        plot_ax.plot([0, val], [yy, yy], color=color, linewidth=2.1, solid_capstyle="round", zorder=2)
        plot_ax.scatter([val], [yy], s=17, color=color, edgecolor="white", linewidth=0.45, zorder=3)

    ylabels = [
        f"{row.structure_group}  n={compact_n(row.n_events)}  "
        f"{SHORT_FAMILY_LABELS.get(row.posthoc_label, row.posthoc_label)}"
        for row in data.itertuples(index=False)
    ]
    plot_ax.set_yticks(y, ylabels)
    plot_ax.tick_params(axis="y", labelsize=4.85, length=0, pad=2)

    plot_ax.set_xlim(-0.86, 1.16)
    plot_ax.set_xlabel("log odds toward up response")
    plot_ax.grid(axis="x", color=COLORS["grid"], linewidth=0.45)
    plot_ax.set_axisbelow(True)

    parent.text(
        0.64,
        0.905,
        "representative fragments",
        transform=parent.transAxes,
        fontsize=5.0,
        color=COLORS["muted"],
        ha="left",
    )

    gallery = data.copy()
    gallery["group_num"] = gallery["structure_group"].str.replace("S", "", regex=False).astype(int)
    gallery = gallery.sort_values("group_num").reset_index(drop=True)
    for idx, row_data in enumerate(gallery.itertuples(index=False)):
        row, col = divmod(idx, 3)

        x0 = 0.620 + col * 0.113
        y0 = 0.665 - row * 0.31

        mol_ax = parent.inset_axes([x0, y0, 0.100, 0.120])
        mol_ax.axis("off")
        mol_ax.imshow(mol_image(row_data.representative_fragment_smiles, (135, 120)))

        color = COLORS["up"] if row_data.log_odds_ratio_up >= 0 else COLORS["down"]
        parent.text(
            x0 + 0.046,
            y0 - 0.006,
            f"{row_data.structure_group}\n{compact_n(row_data.n_events)}",
            transform=parent.transAxes,
            ha="center",
            va="top",
            fontsize=4.35,
            linespacing=0.82,
            color=color,
        )


def draw_panel_d(parent: plt.Axes) -> None:
    panel_title(parent, "D", "ChEMBL containment of selected substructures")

    data = load_panel_d_cluster_traceability()
    data = data.sort_values("chembl_molecules_containing_query", ascending=True).reset_index(drop=True)
    data["display_label"] = [
        f"{r.structure_group}  {SHORT_FAMILY_LABELS.get(r.posthoc_label, r.posthoc_label)}"
        for r in data.itertuples(index=False)
    ]

    y = np.arange(len(data))
    counts = data["chembl_molecules_containing_query"].to_numpy(dtype=float)
    bias_colors = [
        COLORS["up"] if v >= 0 else COLORS["down"]
        for v in data["log_odds_ratio_up"]
    ]

    parent.barh(
        y,
        counts,
        color=COLORS["chembl"],
        alpha=0.92,
        height=0.52,
        zorder=2,
    )

    parent.scatter(
        [12] * len(data),
        y,
        s=18,
        color=bias_colors,
        edgecolor="white",
        linewidth=0.45,
        zorder=4,
        clip_on=False,
    )

    parent.set_yticks(y, data["display_label"])
    parent.set_xscale("log")
    parent.set_xlim(10, 1_400_000)
    parent.set_xlabel("ChEMBL molecules containing query")
    parent.set_xticks([10, 100, 1000, 10000, 100000, 1000000])
    parent.set_xticklabels(["10", "100", "1k", "10k", "100k", "1M"])
    parent.grid(axis="x", color=COLORS["grid"], linewidth=0.45)
    parent.set_axisbelow(True)

    style_axis(parent)
    parent.tick_params(axis="y", length=0, labelsize=5.6, pad=3)

    # Counts outside plotting area; x is axes fraction, y is data coordinate.
    trans = parent.get_yaxis_transform()

    for yy, row in zip(y, data.itertuples(index=False)):
        count = int(row.chembl_molecules_containing_query)
        parent.text(
            1.06,
            yy,
            compact_n(count),
            transform=trans,
            va="center",
            ha="left",
            fontsize=5.3,
            color=COLORS["ink"],
            clip_on=False,
        )

    parent.text(
        1.06,
        len(data) - 0.72,
        "count",
        transform=trans,
        va="bottom",
        ha="left",
        fontsize=5.3,
        color=COLORS["muted"],
        clip_on=False,
    )


def draw_si_context() -> None:
    ctx = pd.read_csv(DATA / "si_fragment_vs_context_direction_diagnostics.csv")
    ctx = ctx[ctx["cluster_label"].isin(["C13", "C20", "C80", "C1"])].copy()
    ctx = ctx.sort_values("context_auc_gain_vs_fragment")
    setup_style()
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    style_axis(ax)
    y = np.arange(len(ctx))
    ax.barh(y, ctx["context_auc_gain_vs_fragment"], color=COLORS["down"], height=0.58)
    ax.set_yticks(y, ctx["cluster_label"])
    ax.set_xlabel("down-AUC gain from scaffold context")
    ax.set_title("Down-biased handles require broader compound context", loc="left", fontweight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    for yy, row in zip(y, ctx.itertuples(index=False)):
        ax.text(
            row.context_auc_gain_vs_fragment + 0.012,
            yy,
            f"{row.down_auc_fragment_only:.2f}->{row.down_auc_fragment_plus_scaffold:.2f}",
            va="center",
            fontsize=6.6,
        )
    fig.savefig(FIG / "supp_figure5_v7_down_context_qc.png", dpi=400, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "supp_figure5_v7_down_context_qc.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    setup_style()
    MM = 1 / 25.4
    fig = plt.figure(figsize=(180 * MM, 142 * MM), constrained_layout=False)
    gs = fig.add_gridspec(
        3,
        2,
        left=0.075,
        right=0.955,
        top=0.955,
        bottom=0.075,
        hspace=0.48,
        wspace=0.36,
        height_ratios=[1.00, 0.72, 1.28],
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :])
    ax_c = fig.add_subplot(gs[2, 0])
    ax_d = fig.add_subplot(gs[2, 1])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)
    draw_panel_d(ax_d)

    fig.savefig(
        FIG / "figure5_v8_unsupervised_c_candidate.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        FIG / "figure5_v8_unsupervised_c_candidate.pdf",
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        FIG / "figure5_v8_unsupervised_c_candidate.svg",
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(fig)

    panels = [
        ("panel_a_transcript_window_moa_bar_plus_null", (7.0, 2.4), draw_panel_a),
        ("panel_b_klhl9_transcript_window_example", (7.0, 2.0), draw_panel_b),
        ("panel_c_unsupervised_structure_group_direction_candidate", (3.45, 3.25), draw_panel_c),
        ("panel_d_unsupervised_structure_group_chembl_traceability_candidate", (3.45, 3.25), draw_panel_d),
    ]
    for name, size, func in panels:
        pf, pax = plt.subplots(figsize=size, constrained_layout=True)
        func(pax)
        pf.savefig(FIG / f"{name}.png", dpi=400)
        pf.savefig(FIG / f"{name}.pdf")
        plt.close(pf)

    draw_si_context()
    print(f"Wrote Figure 5 v8 unsupervised-C/D candidate outputs to {FIG}")


if __name__ == "__main__":
    main()
