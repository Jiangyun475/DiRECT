#!/usr/bin/env python3
"""Plot Figure 5 v6 and companion SI proof panels."""

from __future__ import annotations

import json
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
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/figure5_v6_population_explanation_audit"
DATA = HERE / "data"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)


COLORS = {
    "ink": "#252525",
    "muted": "#6A6A6A",
    "grid": "#E7E7E7",
    "blue": "#4F79A8",
    "red": "#B84D32",
    "green": "#3F7D70",
    "tan": "#BFAE91",
    "gray": "#BDBDBD",
    "light": "#F6F6F4",
    "line": "#A8A8A8",
}

FAMILY_LABELS = {
    "aliphatic_heterocycle": "aliphatic heterocycle",
    "heteroaromatic_ring": "heteroaromatic ring",
    "cyclic_amine": "cyclic amine",
    "amino_alcohol": "amino alcohol",
    "amide": "amide",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 8.4,
            "axes.titlesize": 9.4,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def title(ax: plt.Axes, letter: str, text: str) -> None:
    ax.text(-0.02, 1.06, letter.lower(), transform=ax.transAxes, fontsize=12.5, fontweight="bold", va="top")
    ax.text(0.05, 1.055, text, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")


def style_axis(ax: plt.Axes) -> None:
    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")
    ax.tick_params(color="#777777", labelcolor=COLORS["ink"], width=0.7)


def mol_image(smiles: str, size: tuple[int, int] = (190, 115)):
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


def draw_panel_a(ax: plt.Axes) -> None:
    ax.axis("off")
    title(ax, "A", "Population-scale explanation audit")
    s = read_json(DATA / "panel_a_framework_summary.json")
    ax.text(
        0.03,
        0.86,
        f"{s['high_confidence_explanation_events']:,} high-confidence DIRECT explanation events",
        transform=ax.transAxes,
        fontsize=12.2,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.03,
        0.78,
        "Two complementary audits test whether selected inputs organize by compound annotation and response direction.",
        transform=ax.transAxes,
        fontsize=7.3,
        color=COLORS["muted"],
    )

    lanes = [
        (
            0.63,
            COLORS["blue"],
            "Transcript-window audit",
            [
                (f"{s['transcript_lane']['strict_moa_annotated_events']:,}", "strict MOA events"),
                (f"{s['transcript_lane']['usable_moa_classes']}", "MOA classes"),
                ("overlap", "shared window routing"),
            ],
        ),
        (
            0.35,
            COLORS["green"],
            "Chemical-fragment audit",
            [
                (f"{s['chemical_lane']['high_frequency_selected_fragments']:,}", "high-frequency fragments"),
                (f"{s['chemical_lane']['fragment_clusters']}", "fragment clusters"),
                ("ChEMBL", "traceability audit"),
            ],
        ),
    ]
    for y, color, label, boxes in lanes:
        ax.text(0.04, y + 0.022, label, transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=color, va="center")
        ax.plot([0.32, 0.92], [y + 0.022, y + 0.022], transform=ax.transAxes, color="#EFEFEF", lw=0.8, zorder=0)
        x_positions = [0.44, 0.66, 0.86]
        for idx, ((value, desc), x) in enumerate(zip(boxes, x_positions)):
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.095, y - 0.02),
                    0.17,
                    0.085,
                    transform=ax.transAxes,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=0.9,
                )
            )
            ax.text(x - 0.01, y + 0.032, value, transform=ax.transAxes, ha="center", va="center", fontsize=10.6, fontweight="bold", color=color)
            ax.text(x - 0.01, y - 0.047, desc, transform=ax.transAxes, ha="center", va="center", fontsize=6.7, color=COLORS["muted"])
            if idx < 2:
                ax.annotate(
                    "",
                    xy=(x + 0.13, y + 0.022),
                    xytext=(x + 0.095, y + 0.022),
                    xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="-|>", color=COLORS["line"], lw=0.8),
                )


def draw_panel_b(ax: plt.Axes) -> None:
    title(ax, "B", "Shared-MOA compounds select overlapping windows")
    pairwise = pd.read_csv(DATA / "panel_b_moa_pairwise_region_similarity.csv")
    summary = read_json(DATA / "panel_b_moa_summary.json")
    same = pairwise[pairwise["pair_type"].eq("same_mechanism")]
    diff = pairwise[pairwise["pair_type"].eq("different_mechanism")]
    data = [
        same["selected_jaccard"].to_numpy(),
        diff["selected_jaccard"].to_numpy(),
        same["random_jaccard"].to_numpy(),
    ]
    labels = ["same MOA\nselected", "different MOA\nselected", "same MOA\nrandom"]
    colors = [COLORS["red"], COLORS["tan"], COLORS["gray"]]
    parts = ax.violinplot(data, positions=np.arange(3), widths=0.72, showextrema=False, showmedians=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("white")
        body.set_alpha(0.72)
    for i, arr in enumerate(data):
        mean = float(np.mean(arr))
        ax.scatter([i], [mean], s=28, color="white", edgecolor=COLORS["ink"], zorder=5, linewidth=0.7)
        ax.text(i, min(mean + 0.06, 0.97), f"{mean:.3f}", ha="center", va="bottom", fontsize=7.0, color=COLORS["ink"])
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylabel("window overlap (Jaccard)")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55)
    style_axis(ax)
    ax.text(
        0.03,
        0.08,
        f"Permutation P={summary['permutation_p_same_minus_different_selected']:.1e}\n"
        f"n={summary['pair_rows']:,} pairs; {summary['usable_moa_classes']} MOA classes",
        transform=ax.transAxes,
        fontsize=6.8,
        color=COLORS["muted"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
    )


def draw_panel_c(ax: plt.Axes) -> None:
    ax.axis("off")
    title(ax, "C", "Selected-fragment clusters stratify response")
    clusters = pd.read_csv(DATA / "panel_c_response_clusters.csv")
    clusters["cluster_label"] = pd.Categorical(clusters["cluster_label"], categories=["C37", "C48", "C13", "C80"], ordered=True)
    clusters = clusters.sort_values("log_odds_ratio_up")

    forest = ax.inset_axes([0.02, 0.22, 0.62, 0.63])
    style_axis(forest)
    y = np.arange(len(clusters))
    forest.axvline(0, color="#4A4A4A", lw=0.8)
    for yy, row in zip(y, clusters.itertuples(index=False)):
        color = COLORS["red"] if row.log_odds_ratio_up >= 0 else COLORS["blue"]
        forest.plot([row.log_or_low, row.log_or_high], [yy, yy], color="#B5B5B5", lw=1.2, zorder=1)
        forest.plot([0, row.log_odds_ratio_up], [yy, yy], color=color, lw=3.4, alpha=0.88, solid_capstyle="round", zorder=2)
        forest.scatter([row.log_odds_ratio_up], [yy], s=30, color=color, edgecolor="white", linewidth=0.6, zorder=3)
    labels = [f"{r.cluster_label}  {FAMILY_LABELS.get(str(r.dominant_family), str(r.dominant_family))}" for r in clusters.itertuples(index=False)]
    forest.set_yticks(y, labels)
    forest.tick_params(axis="y", length=0, labelsize=7.0)
    lim = max(abs(clusters["log_or_low"].min()), abs(clusters["log_or_high"].max())) * 1.14
    forest.set_xlim(-lim, lim)
    forest.set_xlabel("log odds ratio toward up response", labelpad=2)
    forest.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    forest.text(0.02, 1.02, "down-biased", transform=forest.transAxes, fontsize=6.6, color=COLORS["blue"], va="bottom")
    forest.text(0.98, 1.02, "up-biased", transform=forest.transAxes, fontsize=6.6, color=COLORS["red"], ha="right", va="bottom")

    ax.text(0.70, 0.88, "representative selected fragments", transform=ax.transAxes, fontsize=7.0, color=COLORS["muted"])
    display = pd.read_csv(DATA / "panel_c_response_clusters.csv")
    display["cluster_label"] = pd.Categorical(display["cluster_label"], categories=["C37", "C48", "C13", "C80"], ordered=True)
    display = display.sort_values("cluster_label")
    for idx, row in display.iterrows():
        y0 = 0.72 - list(display.index).index(idx) * 0.18
        mol_ax = ax.inset_axes([0.72, y0, 0.16, 0.115])
        mol_ax.axis("off")
        mol_ax.imshow(mol_image(row["representative_item"], (180, 105)))
        ax.text(0.90, y0 + 0.052, row["cluster_label"], transform=ax.transAxes, ha="left", va="center", fontsize=7.4, fontweight="bold", color=COLORS["ink"])
    ax.text(0.02, 0.035, "Butina clustering of selected fragments; Tanimoto cutoff=0.50.", transform=ax.transAxes, fontsize=6.5, color=COLORS["muted"])


def draw_panel_d(ax: plt.Axes) -> None:
    ax.axis("off")
    title(ax, "D", "Two-denominator ChEMBL traceability audit")
    trace = pd.read_csv(DATA / "panel_d_two_denominator_traceability.csv")
    trace["cluster_label"] = pd.Categorical(trace["cluster_label"], categories=["C37", "C48", "C13", "C80"], ordered=True)
    trace = trace.sort_values("cluster_label")

    ax.text(0.03, 0.86, "cluster", transform=ax.transAxes, fontsize=6.8, color=COLORS["muted"], fontweight="bold")
    ax.text(0.19, 0.86, "handle", transform=ax.transAxes, fontsize=6.8, color=COLORS["muted"], fontweight="bold")
    ax.text(0.52, 0.86, "DIRECT -> ChEMBL", transform=ax.transAxes, fontsize=6.8, color=COLORS["muted"], fontweight="bold")
    ax.text(0.74, 0.86, "ChEMBL-conditioned", transform=ax.transAxes, fontsize=6.8, color=COLORS["muted"], fontweight="bold")

    for idx, row in enumerate(trace.itertuples(index=False)):
        y0 = 0.72 - idx * 0.165
        direction = str(row.dominant_direction)
        color = COLORS["red"] if direction == "up" else COLORS["blue"]
        fam = FAMILY_LABELS.get(str(row.dominant_family), str(row.dominant_family))
        fam = fam.replace("aliphatic heterocycle", "aliphatic\nheterocycle").replace("heteroaromatic ring", "heteroarom.\nring")
        ax.text(0.03, y0 + 0.045, row.cluster_label, transform=ax.transAxes, fontsize=9.2, fontweight="bold", color=color)
        ax.text(0.03, y0 - 0.002, f"{direction}; n={int(row.n_events):,}", transform=ax.transAxes, fontsize=6.0, color=COLORS["muted"])
        ax.text(0.19, y0 + 0.052, fam, transform=ax.transAxes, fontsize=6.6, color=COLORS["ink"], fontweight="bold", va="top", linespacing=0.9)

        rate1 = float(row.direct_to_chembl_structure_rate)
        num1 = int(row.chembl_exact_structures)
        den1 = int(row.direct_unique_structures)
        bar1 = ax.inset_axes([0.52, y0 + 0.014, 0.14, 0.042])
        bar1.set_xlim(0, 100)
        bar1.set_ylim(0, 1)
        bar1.axis("off")
        bar1.barh([0.5], [rate1 * 100], height=0.55, color=COLORS["green"], alpha=0.85)
        bar1.add_patch(plt.Rectangle((0, 0.225), 100, 0.55, facecolor="none", edgecolor="#D5D5D5", linewidth=0.55))
        ax.text(0.665, y0 + 0.035, f"{rate1 * 100:.1f}%\n{num1}/{den1}", transform=ax.transAxes, fontsize=5.8, color=COLORS["green"], va="center")

        rate2 = float(row.chembl_family_direction_structure_capture_rate)
        num2 = int(row.chembl_exact_structures_in_cluster_same_family_same_direction)
        den2 = int(row.chembl_exact_structures_in_family_same_direction)
        bar2 = ax.inset_axes([0.74, y0 + 0.014, 0.14, 0.042])
        bar2.set_xlim(0, 100)
        bar2.set_ylim(0, 1)
        bar2.axis("off")
        bar2.barh([0.5], [rate2 * 100], height=0.55, color=color, alpha=0.78)
        bar2.add_patch(plt.Rectangle((0, 0.225), 100, 0.55, facecolor="none", edgecolor="#D5D5D5", linewidth=0.55))
        ax.text(0.885, y0 + 0.035, f"{rate2 * 100:.1f}%\n{num2}/{den2}", transform=ax.transAxes, fontsize=5.8, color=color, va="center")

    ax.text(
        0.03,
        0.08,
        "DIRECT denominator: exact-matched selected full structures / all selected full structures.\n"
        "ChEMBL-conditioned denominator: same-family same-direction exact-matched structures captured by cluster.",
        transform=ax.transAxes,
        fontsize=5.85,
        color=COLORS["muted"],
        linespacing=1.15,
    )
    ax.text(
        0.03,
        0.01,
        "Lower down capture reflects broader, scaffold-diverse handle space; context audit in SI.",
        transform=ax.transAxes,
        fontsize=6.0,
        color=COLORS["muted"],
        fontstyle="italic",
    )


def plot_main() -> None:
    setup_style()
    fig = plt.figure(figsize=(12.2, 8.3), constrained_layout=False)
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.985, top=0.94, bottom=0.075, hspace=0.42, wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c)
    draw_panel_d(ax_d)
    fig.savefig(FIG / "figure5_v6_population_explanation_audit.png", dpi=450, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "figure5_v6_population_explanation_audit.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    panel_specs = [
        ("panel_a_framework", (5.7, 3.4), draw_panel_a),
        ("panel_b_moa_window_overlap", (5.2, 3.8), draw_panel_b),
        ("panel_c_fragment_response_bias", (5.7, 3.9), draw_panel_c),
        ("panel_d_chembl_traceability", (5.7, 3.9), draw_panel_d),
    ]
    for name, size, func in panel_specs:
        pf, pax = plt.subplots(figsize=size, constrained_layout=True)
        func(pax)
        pf.savefig(FIG / f"{name}.png", dpi=400)
        pf.savefig(FIG / f"{name}.pdf")
        plt.close(pf)


def plot_si_proof() -> None:
    setup_style()
    fam = pd.read_csv(DATA / "si_family_direction_breadth_metrics.csv")
    disp = pd.read_csv(DATA / "si_fragment_to_full_compound_dispersion_metrics.csv")
    ctx = pd.read_csv(DATA / "si_fragment_vs_context_direction_diagnostics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), constrained_layout=True)
    for ax in axes:
        style_axis(ax)

    subset = fam[
        ((fam["family"].eq("cyclic_amine")) & (fam["direction"].eq("down")))
        | ((fam["family"].eq("aliphatic_heterocycle")) & (fam["direction"].eq("up")))
        | ((fam["family"].eq("heteroaromatic_ring")) & (fam["direction"].eq("up")))
    ].copy()
    subset["label"] = subset["family"].map(FAMILY_LABELS).fillna(subset["family"]) + "\n" + subset["direction"]
    y = np.arange(len(subset))
    axes[0].barh(y, subset["n_scaffolds"], color=[COLORS["blue"] if d == "down" else COLORS["red"] for d in subset["direction"]], height=0.58)
    axes[0].set_yticks(y, subset["label"])
    axes[0].set_xlabel("ChEMBL-exact scaffolds")
    axes[0].set_title("Family-direction breadth", loc="left", fontweight="bold")
    axes[0].grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    for yy, row in zip(y, subset.itertuples(index=False)):
        axes[0].text(row.n_scaffolds + 3, yy, f"n={int(row.n_exact_structures)}", va="center", fontsize=6.6)

    disp["label"] = disp["cluster_label"] + "\n" + disp["direction"]
    colors = [COLORS["blue"] if d == "down" else COLORS["red"] for d in disp["direction"]]
    axes[1].scatter(disp["n_unique_structures"], disp["direct_to_chembl_rate"] * 100, s=46, color=colors, edgecolor="white", linewidth=0.6)
    for row in disp.itertuples(index=False):
        axes[1].text(row.n_unique_structures * 1.05, row.direct_to_chembl_rate * 100, row.cluster_label, fontsize=6.6, va="center")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("unique full compound structures")
    axes[1].set_ylabel("DIRECT -> ChEMBL (%)")
    axes[1].set_title("Fragment-to-full-compound dispersion", loc="left", fontweight="bold")
    axes[1].grid(color=COLORS["grid"], linewidth=0.55)

    ctx_focus = ctx[ctx["cluster_label"].isin(["C13", "C20", "C80", "C1"])].copy()
    ctx_focus = ctx_focus.sort_values("context_auc_gain_vs_fragment")
    y = np.arange(len(ctx_focus))
    axes[2].barh(y, ctx_focus["context_auc_gain_vs_fragment"], color=COLORS["blue"], height=0.58)
    axes[2].set_yticks(y, ctx_focus["cluster_label"])
    axes[2].set_xlabel("down-AUC gain from scaffold context")
    axes[2].set_title("Down direction needs context", loc="left", fontweight="bold")
    axes[2].grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    for yy, row in zip(y, ctx_focus.itertuples(index=False)):
        axes[2].text(row.context_auc_gain_vs_fragment + 0.012, yy, f"{row.down_auc_fragment_only:.2f}->{row.down_auc_fragment_plus_scaffold:.2f}", va="center", fontsize=6.4)

    fig.savefig(FIG / "supp_figure5_v6_down_traceability_proof.png", dpi=400, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "supp_figure5_v6_down_traceability_proof.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    plot_main()
    plot_si_proof()
    print(f"Wrote Figure 5 v6 figures to {FIG}")


if __name__ == "__main__":
    main()
