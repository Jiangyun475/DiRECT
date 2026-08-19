#!/usr/bin/env python3
"""Plot redesigned Figure 5 v4 panels and final composite."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
LEGACY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
FIG = HERE / "figures_v4"
FIG.mkdir(parents=True, exist_ok=True)

KLHL9 = LEGACY / "figure5_klhl9_glucocorticoid_cases.csv"
KLHL9_SUMMARY = LEGACY / "figure5_klhl9_glucocorticoid_summary.json"
MOA_PAIRWISE = LEGACY / "figure5b_moa_set_v2_pairwise_region_similarity.csv"
MOA_SUMMARY = LEGACY / "figure5b_moa_set_v2_summary.json"
CHEMBL_SQLITE = OUT / "full_chembl_sqlite_audit_v1"

OUT_PNG = FIG / "figure5_redesign_v4.png"
OUT_PDF = FIG / "figure5_redesign_v4.pdf"

COLORS = {
    "ink": "#252525",
    "muted": "#666666",
    "grid": "#E7E7E7",
    "same": "#B84D32",
    "different": "#BFAE91",
    "random": "#AFAFAF",
    "transcript": "#4E79A7",
    "fragment": "#4D7F6F",
    "up": "#B84D32",
    "down": "#4F79A8",
    "track": "#E7E7E7",
    "shared": "#B84D32",
    "selected": "#D7A088",
    "chembl": "#3F7D70",
    "bridge": "#7A6A56",
}

FAMILY_LABELS = {
    "amino_alcohol": "amino alcohol",
    "amide": "amide",
    "aromatic_amine": "aromatic amine",
    "aromatic_ring": "aromatic ring",
    "cyclic_amine": "cyclic amine",
    "ester_or_lactone": "ester/lactone",
    "halogenated_aromatic": "halogenated aromatic",
    "heteroaromatic_ring": "heteroaromatic ring",
    "tertiary_amine": "tertiary amine",
    "aliphatic_heterocycle": "aliphatic heterocycle",
    "unassigned": "unassigned",
    "unassigned_heteroatom": "unassigned heteroatom",
    "unassigned_aliphatic": "unassigned aliphatic",
}

COMPOUND_LABELS = {
    "beclomethasone-dipropionate": "beclomethasone-dip.",
    "methylprednisolone": "methylprednisolone",
    "triamcinolone": "triamcinolone",
    "dexamethasone": "dexamethasone",
    "clobetasol": "clobetasol",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.titlesize": 9.0,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def title(ax: plt.Axes, letter: str, text: str) -> None:
    ax.set_title(f"{letter.lower()}  {text}", loc="left", fontweight="bold", color=COLORS["ink"], pad=6)


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(colors=COLORS["ink"], width=0.65)
    ax.xaxis.label.set_color(COLORS["ink"])
    ax.yaxis.label.set_color(COLORS["ink"])
    ax.spines["left"].set_color("#454545")
    ax.spines["bottom"].set_color("#454545")


def draw_panel_a(ax: plt.Axes) -> None:
    ax.axis("off")
    title(ax, "A", "Population-scale explanation framework")
    summary = read_json(OUT / "panel_a_analysis_set_summary.json")
    ax.text(
        0.03,
        0.77,
        f"{summary['high_confidence_explanation_events']:,} high-confidence DIRECT explanation events",
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.03,
        0.61,
        "Two complementary population analyses ask whether selected inputs organize by compound annotation and response direction.",
        transform=ax.transAxes,
        fontsize=7.0,
        color=COLORS["muted"],
    )

    lanes = [
        {
            "y": 0.39,
            "color": COLORS["transcript"],
            "label": "Transcript-window lane",
            "boxes": [
                (f"{summary['strict_moa_annotated_transcript_faithful_events']:,}", "strict transcript-faithful events"),
                (f"{summary['usable_moa_classes']}", "usable LINCS/CMap MOA classes"),
                ("overlap", "shared-MOA transcript-window routing"),
            ],
        },
        {
            "y": 0.11,
            "color": COLORS["fragment"],
            "label": "Chemical-fragment lane",
            "boxes": [
                (f"{summary['unique_selected_fragments']:,}", "unique selected fragments"),
                (f"{summary['main_fragment_clusters']}", "structure-derived fragment clusters"),
                (f"{summary['main_fragment_cluster_events']:,}", "events assigned cluster labels"),
            ],
        },
    ]
    for lane in lanes:
        y = lane["y"]
        color = lane["color"]
        ax.text(0.03, y + 0.14, lane["label"], transform=ax.transAxes, fontsize=7.2, fontweight="bold", color=color)
        for i, (value, label) in enumerate(lane["boxes"]):
            x = 0.24 + i * 0.23
            ax.add_patch(
                plt.Rectangle(
                    (x, y),
                    0.17,
                    0.13,
                    transform=ax.transAxes,
                    facecolor="#F8F8F8",
                    edgecolor=color,
                    linewidth=0.8,
                    alpha=0.92,
                )
            )
            ax.text(x + 0.085, y + 0.072, value, transform=ax.transAxes, ha="center", va="center", fontsize=9.4, fontweight="bold", color=color)
            ax.text(x + 0.085, y - 0.025, label, transform=ax.transAxes, ha="center", va="top", fontsize=5.8, color=COLORS["muted"], linespacing=0.95)
            if i < 2:
                ax.annotate("", xy=(x + 0.195, y + 0.065), xytext=(x + 0.17, y + 0.065), xycoords=ax.transAxes, arrowprops=dict(arrowstyle="-|>", color="#9A9A9A", lw=0.65))


def draw_panel_b(ax: plt.Axes) -> None:
    title(ax, "B", "Shared-MOA compounds select overlapping windows")
    style_axis(ax)
    pairwise = pd.read_csv(MOA_PAIRWISE)
    same = pairwise[pairwise["pair_type"].eq("same_mechanism")]
    diff = pairwise[pairwise["pair_type"].eq("different_mechanism")]
    data = [
        same["selected_jaccard"].to_numpy(),
        diff["selected_jaccard"].to_numpy(),
        same["random_jaccard"].to_numpy(),
    ]
    labels = ["Same MOA\nselected windows", "Different MOA\nselected windows", "Same MOA\nrandom windows"]
    colors = [COLORS["same"], COLORS["different"], COLORS["random"]]
    parts = ax.violinplot(data, positions=np.arange(3), widths=0.72, showmeans=False, showextrema=False, showmedians=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("white")
        body.set_alpha(0.70)
        body.set_linewidth(0.6)
    for i, arr in enumerate(data):
        q1, med, q3 = np.quantile(arr, [0.25, 0.5, 0.75])
        mean = float(np.mean(arr))
        ax.plot([i - 0.20, i + 0.20], [med, med], color="#252525", lw=1.0, zorder=4)
        ax.plot([i, i], [q1, q3], color="#252525", lw=2.0, zorder=4)
        ax.scatter([i], [mean], s=22, color="white", edgecolor="#252525", linewidth=0.7, zorder=5)
        if i in [0, 2]:
            ax.text(
                i,
                0.965,
                f"{mean:.3f}",
                ha="center",
                va="top",
                fontsize=6.4,
                color=COLORS["ink"],
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.74, pad=0.6),
            )
    s = read_json(MOA_SUMMARY)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("window overlap (Jaccard)")
    ax.set_xticks(np.arange(3), labels)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5)
    ax.text(
        0.02,
        0.06,
        f"Permutation P={s['permutation_p_same_minus_different_selected']:.1e}\n"
        f"n={s['pair_rows']:,} pairs, {s['usable_moa_classes']} MOA classes",
        transform=ax.transAxes,
        fontsize=6.3,
        color=COLORS["muted"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, boxstyle="round,pad=0.2"),
    )


def mol_image(smiles: str, size: tuple[int, int] = (200, 110)):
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
    img = Draw.MolToImage(mol, size=size, kekulize=True)
    return np.asarray(img)


def draw_panel_c(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "C", "Fragment clusters stratify response")
    clusters = pd.read_csv(OUT / "main_unsupervised_cluster_summary.csv").head(10).copy()
    clusters = clusters.sort_values("log_odds_ratio_up")
    forest = parent.inset_axes([0.00, 0.08, 0.66, 0.80])
    style_axis(forest)
    y = np.arange(len(clusters))
    forest.axvline(0, color="#4A4A4A", lw=0.75)
    for yy, row in zip(y, clusters.itertuples(index=False)):
        val = row.log_odds_ratio_up
        color = COLORS["up"] if val >= 0 else COLORS["down"]
        forest.plot([row.log_or_low, row.log_or_high], [yy, yy], color="#B5B5B5", lw=1.1, zorder=1)
        forest.plot([0, val], [yy, yy], color=color, lw=3.2, solid_capstyle="round", alpha=0.85, zorder=2)
        forest.scatter([val], [yy], s=26, color=color, edgecolor="white", linewidth=0.55, zorder=3)
    labels = [f"{r.cluster_label}  {FAMILY_LABELS.get(str(r.dominant_manual_family), str(r.dominant_manual_family))}" for r in clusters.itertuples(index=False)]
    forest.set_yticks(y, labels)
    forest.tick_params(axis="y", labelsize=6.1)
    max_abs = max(abs(clusters["log_or_low"].min()), abs(clusters["log_or_high"].max()))
    forest.set_xlim(-max_abs * 1.12, max_abs * 1.12)
    forest.set_xlabel("down-biased response  \u2190  log odds ratio  \u2192  up-biased response")
    forest.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    forest.text(
        0.02,
        0.98,
        "point=cluster effect; line=95% CI",
        transform=forest.transAxes,
        va="top",
        fontsize=6.2,
        color=COLORS["muted"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, boxstyle="round,pad=0.2"),
    )

    parent.text(0.72, 0.91, "representative selected fragments", transform=parent.transAxes, fontsize=6.5, color=COLORS["muted"])
    highlight_labels = ["C1", "C2", "C5", "C8"]
    display = clusters[clusters["cluster_label"].isin(highlight_labels)].sort_values("cluster_label").reset_index(drop=True)
    for idx, row in display.iterrows():
        x = 0.73
        y0 = 0.72 - idx * 0.19
        ax = parent.inset_axes([x, y0, 0.16, 0.12])
        ax.axis("off")
        ax.imshow(mol_image(row["representative_fragment_smiles"], (180, 105)))
        parent.text(x - 0.025, y0 + 0.055, f"{row['cluster_label']}", transform=parent.transAxes, ha="right", va="center", fontsize=6.4, fontweight="bold", color=COLORS["ink"])


def draw_panel_d_chembl(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "D", "Fragment clusters bridge to ChEMBL-traceable handles")
    clusters = pd.read_csv(OUT / "main_unsupervised_cluster_summary.csv")
    cluster_map = pd.read_csv(CHEMBL_SQLITE / "sqlite_selected_cluster_exact_match_summary.csv")
    family_map = pd.read_csv(CHEMBL_SQLITE / "sqlite_selected_family_exact_match_summary.csv")
    summary = read_json(CHEMBL_SQLITE / "sqlite_full_chembl_exact_audit_summary.json")

    bridge_labels = ["C1", "C2", "C5", "C8"]
    rows = []
    for label in bridge_labels:
        cluster = clusters[clusters["cluster_label"].eq(label)].iloc[0]
        cluster_audit = cluster_map[cluster_map["cluster_label"].eq(label)].iloc[0]
        family = str(cluster["dominant_manual_family"])
        family_audit = family_map[family_map["family"].eq(family)].iloc[0]
        rows.append(
            {
                "cluster_label": label,
                "family": family,
                "family_label": FAMILY_LABELS.get(family, family),
                "n_events": int(cluster["n_events"]),
                "log_or": float(cluster["log_odds_ratio_up"]),
                "cluster_rate": float(cluster_audit["mapping_rate_valid_inchikey"]),
                "cluster_num": int(cluster_audit["exact_mapped_rows"]),
                "cluster_den": int(cluster_audit["valid_inchikey_rows"]),
                "family_rate": float(family_audit["mapping_rate_valid_inchikey"]),
                "family_num": int(family_audit["exact_mapped_rows"]),
                "family_den": int(family_audit["valid_inchikey_rows"]),
                "smiles": str(cluster["representative_fragment_smiles"]),
            }
        )
    bridge = pd.DataFrame(rows)

    parent.text(0.03, 0.88, "cluster", transform=parent.transAxes, fontsize=6.2, color=COLORS["muted"], fontweight="bold")
    parent.text(0.28, 0.88, "dominant handle", transform=parent.transAxes, fontsize=6.2, color=COLORS["muted"], fontweight="bold")
    parent.text(0.64, 0.88, "ChEMBL exact match", transform=parent.transAxes, fontsize=6.2, color=COLORS["muted"], fontweight="bold")

    for idx, row in enumerate(bridge.itertuples(index=False)):
        y0 = 0.75 - idx * 0.17
        color = COLORS["up"] if row.log_or >= 0 else COLORS["down"]
        parent.text(0.03, y0 + 0.048, row.cluster_label, transform=parent.transAxes, fontsize=8.4, fontweight="bold", color=color)
        parent.text(0.03, y0 - 0.005, "up" if row.log_or >= 0 else "down", transform=parent.transAxes, fontsize=5.8, color=COLORS["muted"])
        parent.annotate(
            "",
            xy=(0.255, y0 + 0.038),
            xytext=(0.165, y0 + 0.038),
            xycoords=parent.transAxes,
            arrowprops=dict(arrowstyle="-|>", color="#A0A0A0", lw=0.7),
        )
        parent.text(0.28, y0 + 0.045, row.family_label, transform=parent.transAxes, fontsize=7.1, color=COLORS["ink"], fontweight="bold")
        parent.text(0.28, y0 - 0.005, "selected family", transform=parent.transAxes, fontsize=5.8, color=COLORS["muted"])
        parent.annotate(
            "",
            xy=(0.615, y0 + 0.038),
            xytext=(0.525, y0 + 0.038),
            xycoords=parent.transAxes,
            arrowprops=dict(arrowstyle="-|>", color="#A0A0A0", lw=0.7),
        )
        bar_ax = parent.inset_axes([0.64, y0 + 0.014, 0.22, 0.047])
        bar_ax.set_xlim(0, 100)
        bar_ax.set_ylim(0, 1)
        bar_ax.axis("off")
        bar_ax.barh([0.5], [row.family_rate * 100], height=0.55, color=COLORS["chembl"], alpha=0.82)
        bar_ax.add_patch(plt.Rectangle((0, 0.225), 100, 0.55, facecolor="none", edgecolor="#D4D4D4", linewidth=0.5))
        parent.text(
            0.885,
            y0 + 0.035,
            f"{row.family_rate * 100:.1f}%",
            transform=parent.transAxes,
            fontsize=6.5,
            color=COLORS["chembl"],
            fontweight="bold",
            va="center",
        )

    parent.text(
        0.03,
        0.07,
        f"Full ChEMBL 36 SQLite audit: {summary['n_exact_mapped_inchikeys_in_audit_rows']:,}/"
        f"{summary['n_unique_inchikeys_in_audit_rows']:,} unique structures exact-matched.\n"
        f"Overall compound-structure row coverage={summary['mapping_rate_compound_structure_rows'] * 100:.1f}%.",
        transform=parent.transAxes,
        fontsize=5.6,
        color=COLORS["muted"],
        linespacing=1.1,
    )
    parent.text(
        0.03,
        0.005,
        "Traceability only; not target, MOA, or response-direction validation.",
        transform=parent.transAxes,
        fontsize=5.6,
        color=COLORS["muted"],
    )


def draw_panel_e_klhl9(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "E", "Glucocorticoids converge on a shared KLHL9 transcript window")
    cases = pd.read_csv(KLHL9).sort_values(["selected_gene_start", "selected_gene_end"]).reset_index(drop=True)
    cases = cases.head(5).copy()
    overlap_start = float(cases["selected_gene_start"].max())
    overlap_end = float(cases["selected_gene_end"].min())
    x_max = 1500
    ax = parent.inset_axes([0.06, 0.18, 0.88, 0.66])
    style_axis(ax)
    y = np.arange(len(cases))[::-1]
    labels = [COMPOUND_LABELS.get(str(name), str(name)) for name in cases["cmap_name"]]
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.8, len(cases) - 0.2)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=6.5)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_xlabel("KLHL9 transcript coordinate (nt)")
    ax.plot([545], [len(cases) - 0.03], marker="v", color=COLORS["muted"], markersize=4.0, clip_on=False)
    ax.text(545, len(cases) + 0.18, "CDS start", ha="center", va="bottom", fontsize=5.9, color=COLORS["muted"], clip_on=False)
    ax.axvspan(overlap_start, overlap_end, color=COLORS["shared"], alpha=0.07, zorder=0)
    ax.axvspan(0, 545, color="#F3F3F3", alpha=0.55, zorder=0)
    ax.text(270, -0.56, "5' UTR", ha="center", va="center", fontsize=5.8, color=COLORS["muted"])
    ax.text(1000, -0.56, "CDS", ha="center", va="center", fontsize=5.8, color=COLORS["muted"])
    for yy, (_, row) in zip(y, cases.iterrows()):
        start = float(row["selected_gene_start"])
        end = float(row["selected_gene_end"])
        ax.plot([0, x_max], [yy, yy], color=COLORS["track"], linewidth=5.5, solid_capstyle="butt", zorder=1)
        ax.plot([start, end], [yy, yy], color=COLORS["selected"], linewidth=6.4, solid_capstyle="butt", alpha=0.82, zorder=2)
        ax.plot([overlap_start, overlap_end], [yy, yy], color=COLORS["shared"], linewidth=6.4, solid_capstyle="butt", zorder=3)
    ax.plot([], [], color=COLORS["selected"], linewidth=5, label="selected")
    ax.plot([], [], color=COLORS["shared"], linewidth=5, label="shared")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.05), frameon=False, ncol=2, handlelength=1.4, borderaxespad=0)
    kl_summary = read_json(KLHL9_SUMMARY)
    mean_j = float(kl_summary.get("mean_pairwise_jaccard", 0.951))
    if "prediction_probability" in cases.columns:
        conf = cases["prediction_probability"].mean()
    else:
        conf = np.nan
    ax.text(
        0.98,
        0.07,
        f"mean Jaccard={mean_j:.3f}; mean probability={conf:.3f}",
        transform=ax.transAxes,
        fontsize=6.2,
        color=COLORS["muted"],
        ha="right",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.8),
    )


def draw_supplementary_cluster_grid() -> None:
    grid = pd.read_csv(OUT / "fragment_clustering_grid_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), constrained_layout=True)
    for ax, ycol, ylabel in [
        (axes[0], "event_coverage", "event coverage"),
        (axes[1], "n_clusters", "number of clusters"),
        (axes[2], "response_biased_clusters_n100_ci_excludes_zero", "response-biased clusters"),
    ]:
        style_axis(ax)
        for method, grp in grid.groupby("method"):
            ax.scatter(grp["cutoff"], grp[ycol], s=22, alpha=0.72, label=method)
        ax.set_xlabel("Tanimoto cutoff")
        ax.set_ylabel(ylabel)
        ax.grid(color=COLORS["grid"], linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=6.2)
    fig.savefig(FIG / "supp_figure5_fragment_clustering_grid_qc.png", dpi=350)
    fig.savefig(FIG / "supp_figure5_fragment_clustering_grid_qc.pdf")
    plt.close(fig)


def draw_supplementary_chembl_traceability() -> None:
    trace = pd.read_csv(CHEMBL_SQLITE / "sqlite_selected_cluster_exact_match_summary.csv").head(30).copy()
    trace = trace.sort_values("mapping_rate_valid_inchikey")
    fig, ax = plt.subplots(figsize=(6.0, 5.2), constrained_layout=True)
    style_axis(ax)
    y = np.arange(len(trace))
    ax.barh(y, trace["mapping_rate_valid_inchikey"] * 100, color=COLORS["chembl"], height=0.58)
    ax.set_yticks(
        y,
        [
            f"{r.cluster_label}  rows={int(r.valid_inchikey_rows):,}"
            for r in trace.itertuples(index=False)
        ],
    )
    ax.tick_params(axis="y", labelsize=5.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("exact ChEMBL 36 match (%)")
    ax.set_title("Full cluster-level ChEMBL traceability audit", loc="left", fontweight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    for yy, row in zip(y, trace.itertuples(index=False)):
        ax.text(
            min(row.mapping_rate_valid_inchikey * 100 + 2, 98),
            yy,
            f"{int(row.exact_mapped_rows)}/{int(row.valid_inchikey_rows)}",
            va="center",
            fontsize=5.6,
        )
    fig.savefig(FIG / "supp_figure5_full_cluster_chembl_traceability.png", dpi=350)
    fig.savefig(FIG / "supp_figure5_full_cluster_chembl_traceability.pdf")
    plt.close(fig)

    family = pd.read_csv(CHEMBL_SQLITE / "sqlite_selected_family_exact_match_summary.csv").copy()
    family["label"] = family["family"].map(lambda x: FAMILY_LABELS.get(x, x))
    family = family.sort_values("mapping_rate_valid_inchikey")
    fig, ax = plt.subplots(figsize=(5.8, 4.5), constrained_layout=True)
    style_axis(ax)
    y = np.arange(len(family))
    ax.barh(y, family["mapping_rate_valid_inchikey"] * 100, color=COLORS["chembl"], height=0.58)
    ax.set_yticks(y, family["label"])
    ax.tick_params(axis="y", labelsize=6.0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("exact ChEMBL 36 match (%)")
    ax.set_title("Full selected-family ChEMBL traceability audit", loc="left", fontweight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    for yy, row in zip(y, family.itertuples(index=False)):
        ax.text(
            min(row.mapping_rate_valid_inchikey * 100 + 2, 98),
            yy,
            f"{int(row.exact_mapped_rows)}/{int(row.valid_inchikey_rows)}",
            va="center",
            fontsize=5.7,
        )
    fig.savefig(FIG / "supp_figure5_full_family_chembl_traceability.png", dpi=350)
    fig.savefig(FIG / "supp_figure5_full_family_chembl_traceability.pdf")
    plt.close(fig)


def draw_supplementary_highconf_moa_sensitivity() -> None:
    pairwise = pd.read_csv(OUT / "panel_b_highconf_moa_pairwise_region_similarity.csv")
    s = read_json(OUT / "panel_b_highconf_moa_summary.json")
    same = pairwise[pairwise["pair_type"].eq("same_mechanism")]
    diff = pairwise[pairwise["pair_type"].eq("different_mechanism")]
    data = [same["selected_jaccard"].to_numpy(), diff["selected_jaccard"].to_numpy(), same["random_jaccard"].to_numpy()]
    labels = ["same MOA\nselected", "different MOA\nselected", "same MOA\nrandom"]
    fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
    style_axis(ax)
    parts = ax.violinplot(data, positions=np.arange(3), widths=0.72, showmeans=False, showextrema=False, showmedians=False)
    for body, color in zip(parts["bodies"], [COLORS["same"], COLORS["different"], COLORS["random"]]):
        body.set_facecolor(color)
        body.set_edgecolor("white")
        body.set_alpha(0.70)
    for i, arr in enumerate(data):
        ax.scatter([i], [np.mean(arr)], s=24, color="white", edgecolor="#252525", zorder=4)
        ax.text(i, 0.965, f"mean {np.mean(arr):.3f}", ha="center", va="top", fontsize=6.4)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylabel("window overlap (Jaccard)")
    ax.set_title("High-confidence MOA sensitivity check", loc="left", fontweight="bold")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5)
    ax.text(
        0.02,
        0.06,
        f"same-different Δ={s['same_minus_different_selected_jaccard']:.3f}; P={s['permutation_p_same_minus_different_selected']:.3f}\n"
        f"{s['same_mechanism_pairs']} same-MOA pairs; not used as main evidence",
        transform=ax.transAxes,
        fontsize=6.3,
        color=COLORS["muted"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, boxstyle="round,pad=0.2"),
    )
    fig.savefig(FIG / "supp_figure5_highconf_moa_sensitivity.png", dpi=350)
    fig.savefig(FIG / "supp_figure5_highconf_moa_sensitivity.pdf")
    plt.close(fig)


def main() -> None:
    setup_style()

    fig = plt.figure(figsize=(12.2, 9.1), constrained_layout=False)
    gs = fig.add_gridspec(
        3,
        3,
        left=0.07,
        right=0.98,
        top=0.95,
        bottom=0.075,
        hspace=0.52,
        wspace=0.42,
        height_ratios=[0.62, 1.50, 1.18],
        width_ratios=[1.05, 1.05, 1.0],
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])
    ax_e = fig.add_subplot(gs[2, :])
    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)
    draw_panel_d_chembl(ax_d)
    draw_panel_e_klhl9(ax_e)
    fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    # Individual panel prototypes for review.
    panel_specs = [
        ("panel_a_analysis_set", (9.6, 1.6), draw_panel_a),
        ("panel_b_moa_window_organization", (4.7, 3.5), draw_panel_b),
        ("panel_c_unsupervised_cluster_direction", (5.4, 5.6), draw_panel_c),
        ("panel_d_chembl_traceability", (4.7, 3.8), draw_panel_d_chembl),
        ("panel_e_klhl9_case", (8.4, 2.7), draw_panel_e_klhl9),
    ]
    for name, size, func in panel_specs:
        pf, pax = plt.subplots(figsize=size, constrained_layout=True)
        func(pax)
        pf.savefig(FIG / f"{name}.png", dpi=400)
        pf.savefig(FIG / f"{name}.pdf")
        plt.close(pf)

    draw_supplementary_cluster_grid()
    draw_supplementary_chembl_traceability()
    draw_supplementary_highconf_moa_sensitivity()
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
