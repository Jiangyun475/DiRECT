#!/usr/bin/env python3
"""Draw a revised Figure 6 candidate for population-level attribution patterns."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MANUSCRIPT = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nature_style_rewrite_cn"
TABLES = MANUSCRIPT / "tables"
FIGURES = MANUSCRIPT / "figures"
MPL_CONFIG = MANUSCRIPT / ".mplconfig"
MPL_CONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw


COLORS = {
    "ink": "#20252E",
    "muted": "#626D7D",
    "grid": "#E3E8EE",
    "soft": "#F4F7FA",
    "up": "#A63A50",
    "down": "#1F4E79",
    "selected": "#1F4E79",
    "random": "#A7AFB8",
    "between": "#7D8996",
    "partial": "#C89B3C",
    "fail": "#FFFFFF",
    "border": "#9AA6B2",
}

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "halogenated_aromatic": "Halogenated aromatic",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "ester_or_lactone": "Ester / lactone",
}
SHORT_FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Arom. amine",
    "aromatic_ring": "Arom. ring",
    "halogenated_aromatic": "Halog. arom.",
    "heteroaromatic_ring": "Heteroarom.",
    "aliphatic_heterocycle": "Aliph. heterocycle",
    "ester_or_lactone": "Ester/lactone",
}
REPRESENTATIVE_FRAGMENT_SMILES = {
    "amino_alcohol": "C[C@H](N)[C@@H](CO)OC",
    "amide": "CC(=O)N1[C@H](C)C[C@@H]1C",
    "aromatic_amine": "Nc1ccccc1",
    "aromatic_ring": "c1ccccc1",
    "halogenated_aromatic": "Fc1cccc(I)c1",
}
ROBUST_FAMILIES = ["amino_alcohol", "amide", "aromatic_amine", "aromatic_ring", "halogenated_aromatic"]
WEAK_FAMILIES = ["heteroaromatic_ring", "aliphatic_heterocycle", "ester_or_lactone"]


def label_family(family: str) -> str:
    return FAMILY_LABELS.get(family, family.replace("_", " ").title())


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(-0.052, 1.10, letter, transform=ax.transAxes, fontsize=9.0, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(0.0, 1.085, title, transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=COLORS["ink"], va="top")


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A5AFBA")
    ax.spines[["left", "bottom"]].set_linewidth(0.5)
    ax.tick_params(colors=COLORS["muted"], labelsize=6.4, length=2.5, width=0.5)
    ax.grid(color=COLORS["grid"], lw=0.45, alpha=0.72, zorder=0)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    direction = pd.read_csv(TABLES / "table6_fragment_direction_enrichment.csv")
    selected = direction[direction["fragment_source"] == "selected"].copy()
    random = direction[direction["fragment_source"] == "random"].copy()
    robust = pd.read_csv(TABLES / "table8_figure6_robustness_checks.csv")
    tier_summary = pd.read_csv(
        ROOT
        / "04_EXPLAINABILITY/full_cv5_explain_outputs/cds_domain_drug_class_analysis/drug_class_consistency_tiers/tier_summary.csv"
    )
    return selected, random, robust, tier_summary


def plot_representative_structures(ax, selected: pd.DataFrame) -> None:
    panel_label(ax, "a", "Robust selected fragment families")
    ax.axis("off")
    lookup = selected.set_index("fragment_family")
    for i, family in enumerate(ROBUST_FAMILIES):
        x0 = 0.025 + i * 0.192
        inset = ax.inset_axes([x0, 0.34, 0.145, 0.50])
        mol = Chem.MolFromSmiles(REPRESENTATIVE_FRAGMENT_SMILES[family])
        img = Draw.MolToImage(mol, size=(240, 150), kekulize=True)
        inset.imshow(img)
        inset.set_xticks([])
        inset.set_yticks([])
        row = lookup.loc[family]
        direction = "up" if row["log_odds_ratio_up"] > 0 else "down"
        for spine in inset.spines.values():
            spine.set_visible(False)
        inset.set_facecolor("white")
        direction_color = COLORS["up"] if direction == "up" else COLORS["down"]
        ax.plot([x0 + 0.017, x0 + 0.127], [0.285, 0.285], transform=ax.transAxes, color=direction_color, lw=0.9, solid_capstyle="round")
        ax.text(
            x0 + 0.072,
            0.20,
            f"{label_family(family)}\n{direction}; n={int(row['n_events']):,}",
            transform=ax.transAxes,
            fontsize=6.2,
            color=COLORS["ink"],
            ha="center",
            va="top",
        )


def plot_direction_enrichment(ax, selected: pd.DataFrame) -> None:
    panel_label(ax, "b", "Direction enrichment")
    clean_axis(ax)
    data = selected[selected["fragment_family"].isin(ROBUST_FAMILIES)].copy()
    data["label"] = data["fragment_family"].map(label_family)
    data = data.sort_values("log_odds_ratio_up")
    y = np.arange(len(data))
    colors = np.where(data["log_odds_ratio_up"] > 0, COLORS["up"], COLORS["down"])
    sizes = np.clip(np.sqrt(data["n_events"]) * 6.6, 34, 118)
    ax.axvline(0, color="#8B95A1", lw=0.8)
    for yi, row in zip(y, data.itertuples(index=False)):
        ax.plot([row.bootstrap_log_or_low, row.bootstrap_log_or_high], [yi, yi], color="#333333", lw=0.8, alpha=0.7, zorder=2)
    ax.scatter(data["log_odds_ratio_up"], y, s=sizes, c=colors, alpha=0.90, zorder=3)
    ax.set_yticks(y, data["label"])
    ax.set_xlabel("log odds ratio for up-response", fontsize=7.0, color=COLORS["muted"])
    ax.set_xlim(-0.62, 1.45)
    ax.text(0.03, 0.96, "down", transform=ax.transAxes, fontsize=5.8, color=COLORS["down"], ha="left", va="top")
    ax.text(0.97, 0.96, "up", transform=ax.transAxes, fontsize=5.8, color=COLORS["up"], ha="right", va="top")


def plot_selected_vs_random(ax, selected: pd.DataFrame, random: pd.DataFrame) -> None:
    panel_label(ax, "c", "Selected versus random")
    clean_axis(ax)
    data = selected[selected["fragment_family"].isin(ROBUST_FAMILIES)].merge(
        random[["fragment_family", "log_odds_ratio_up"]],
        on="fragment_family",
        how="left",
        suffixes=("_selected", "_random"),
    )
    data["label"] = data["fragment_family"].map(label_family)
    data = data.sort_values("log_odds_ratio_up_selected")
    y = np.arange(len(data))
    ax.axvline(0, color="#8B95A1", lw=0.8)
    for yi, row in zip(y, data.itertuples(index=False)):
        ax.plot([row.log_odds_ratio_up_random, row.log_odds_ratio_up_selected], [yi, yi], color="#AEB7C2", lw=1.0, zorder=1)
    ax.scatter(data["log_odds_ratio_up_random"], y, s=31, facecolor="white", edgecolor="#4A5568", linewidth=1.1, label="random", zorder=3)
    ax.scatter(data["log_odds_ratio_up_selected"], y, s=35, color=COLORS["selected"], label="selected", zorder=4)
    ax.set_yticks(y, data["label"])
    ax.tick_params(axis="y", labelleft=False)
    ax.set_xlabel("log odds ratio for up-response", fontsize=7.0, color=COLORS["muted"])
    ax.set_xlim(-0.52, 1.05)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.08), ncol=2, fontsize=6.0, handletextpad=0.35, columnspacing=0.9)


def plot_transcript_consistency(ax, tier: pd.DataFrame) -> None:
    panel_label(ax, "d", "Strict-tier transcript consistency")
    clean_axis(ax)
    row = tier[tier["tier"] == "strict_margin_ge1_drop_ge2"].iloc[0]
    labels = ["within class\nselected", "between class\nselected", "within class\nrandom"]
    values = [
        row["within_selected_jaccard_mean"],
        row["between_selected_jaccard_mean"],
        row["within_random_jaccard_mean"],
    ]
    colors = [COLORS["selected"], COLORS["between"], COLORS["up"]]
    x = np.arange(3)
    ax.bar(x, values, color=colors, width=0.58, edgecolor="none", zorder=2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.00)
    ax.set_ylabel("transcript-window Jaccard", fontsize=7.0, color=COLORS["muted"])
    for xi, val in zip(x, values):
        ax.text(xi, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=COLORS["ink"])
    ax.text(
        0.98,
        0.94,
        "selected-vs-random: +0.300\nwithin-vs-between selected: +0.077",
        transform=ax.transAxes,
        fontsize=5.8,
        color=COLORS["ink"],
        ha="right",
        va="top",
    )


def gate_status(value: object) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "pass" if value else "fail"
    if pd.isna(value):
        return "fail"
    val = float(value)
    if val >= 0.80:
        return "pass"
    if val >= 0.50:
        return "borderline"
    return "fail"


def draw_gate(ax, x: int, y: int, status: str) -> None:
    if status == "pass":
        ax.scatter(x, y, s=56, marker="s", color=COLORS["selected"], zorder=3)
    elif status == "borderline":
        ax.scatter(x, y, s=56, marker="s", facecolor=COLORS["partial"], edgecolor=COLORS["partial"], linewidth=0.9, zorder=3)
    else:
        ax.scatter(x, y, s=56, marker="s", facecolor="white", edgecolor="#B8C1CB", linewidth=0.9, zorder=3)


def plot_robustness(ax, robust: pd.DataFrame) -> None:
    panel_label(ax, "e", "Robustness gates")
    checks = [
        ("FDR", "fdr_pass_q10"),
        ("boot", "bootstrap_pass"),
        ("rand", "selected_stronger_than_random"),
        ("fold", "fold_direction_consistency"),
        ("cell", "leave_one_cell_direction_consistency"),
    ]
    families = ROBUST_FAMILIES + WEAK_FAMILIES
    data = robust[robust["fragment_family"].isin(families)].copy()
    data["order"] = data["fragment_family"].map({fam: i for i, fam in enumerate(families)})
    data = data.sort_values("order")
    y_labels = [SHORT_FAMILY_LABELS.get(fam, label_family(fam)) for fam in data["fragment_family"]]
    ax.set_xlim(-0.5, len(checks) - 0.5)
    ax.set_ylim(-0.5, len(data) - 0.5)
    ax.set_xticks(range(len(checks)), [x[0] for x in checks], fontsize=6.2)
    ax.xaxis.tick_bottom()
    ax.set_yticks(range(len(data)), y_labels, fontsize=6.2)
    ax.invert_yaxis()
    for yi, row in enumerate(data.itertuples(index=False)):
        for xi, (_, col) in enumerate(checks):
            draw_gate(ax, xi, yi, gate_status(getattr(row, col)))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=COLORS["muted"])
    ax.axhline(len(ROBUST_FAMILIES) - 0.5, color=COLORS["grid"], lw=0.7)
    legend = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["selected"], markeredgecolor=COLORS["selected"], markersize=5.0, label="pass"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS["partial"], markeredgecolor=COLORS["partial"], markersize=5.0, label="partial"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor="#B8C1CB", markersize=5.0, label="fail"),
    ]
    ax.legend(handles=legend, frameon=False, fontsize=5.8, loc="lower left", bbox_to_anchor=(0.0, -0.27), ncol=3, handletextpad=0.35, columnspacing=0.9)


def main() -> None:
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5})
    selected, random, robust, tier_summary = load_data()

    fig = plt.figure(figsize=(7.20, 5.65), facecolor="white")
    gs = fig.add_gridspec(
        3,
        2,
        left=0.135,
        right=0.985,
        top=0.94,
        bottom=0.095,
        height_ratios=[0.72, 1.04, 1.05],
        hspace=0.54,
        wspace=0.36,
    )
    plot_representative_structures(fig.add_subplot(gs[0, :]), selected)
    plot_direction_enrichment(fig.add_subplot(gs[1, 0]), selected)
    plot_selected_vs_random(fig.add_subplot(gs[1, 1]), selected, random)
    plot_transcript_consistency(fig.add_subplot(gs[2, 0]), tier_summary)
    plot_robustness(fig.add_subplot(gs[2, 1]), robust)

    out_png = FIGURES / "figure6_nmi_revised_candidate.png"
    out_pdf = FIGURES / "figure6_nmi_revised_candidate.pdf"
    fig.savefig(out_png, dpi=540, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print(out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()
