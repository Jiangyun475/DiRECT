#!/usr/bin/env python3
"""Plot Figure 6 v1: external expression audit for environmental chemicals."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
AGG = OUT / "figure6_environmental_direct_prediction_aggregates.csv"
PRED = OUT / "figure6_environmental_direct_predictions.csv"

DISPLAY_CHEMICALS = [
    "Formaldehyde",
    "mercuric bromide",
    "Aflatoxin B1",
    "bisphenol S",
    "Paraquat",
    "Hydrogen Peroxide",
    "3,4,5,3',4'-pentachlorobiphenyl",
    "Dibutyl Phthalate",
    "Diethylhexyl Phthalate",
    "Atrazine",
]

HIGHLIGHT_EVENTS = [
    ("deoxynivalenol", "CXCR4"),
    ("mercuric bromide", "CDKN2A"),
    ("3,4,5,3',4'-pentachlorobiphenyl", "NFE2L2"),
    ("bisphenol S", "CDKN2A"),
    ("Aflatoxin B1", "EDN1"),
    ("Formaldehyde", "ANXA1"),
    ("Aflatoxin B1", "HMGCS1"),
    ("Acrylamide", "NFE2L2"),
]

COL_MATCH = "#2f9c67"
COL_OPPOSITE = "#c94d45"
COL_GREY = "#c9ced6"
COL_DARK = "#273043"


def short_name(name: str) -> str:
    mapping = {
        "Tetrachlorodibenzodioxin": "TCDD",
        "Diethylhexyl Phthalate": "DEHP",
        "Dibutyl Phthalate": "DBP",
        "Hydrogen Peroxide": "H2O2",
        "Benzo(a)pyrene": "BaP",
        "3,4,5,3',4'-pentachlorobiphenyl": "PCB126",
        "mercuric bromide": "HgBr2",
        "deoxynivalenol": "DON",
    }
    return mapping.get(name, name)


def direction_arrow(direction: str) -> str:
    return "up" if direction == "up" else "down"


def molecule_image(smiles: str, size=(260, 180)):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=size, kekulize=True)


def build_display_tables(agg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg = agg.copy()
    agg["is_matched"] = agg["aggregate_match_status"].eq("direction_matched")
    rows = []
    for chem in DISPLAY_CHEMICALS:
        sub = agg[agg["ChemicalName"].eq(chem)].copy()
        if sub.empty:
            continue
        sub["display_rank"] = (
            sub["mean_confidence"]
            + sub["prediction_consistency"]
            + np.log1p(pd.to_numeric(sub["n_papers"], errors="coerce").fillna(0)) / 8.0
        )
        rows.append(sub.sort_values("display_rank", ascending=False).head(6))
    matrix = pd.concat(rows, ignore_index=True)

    highlight_rows = []
    for label_idx, (chem, gene) in enumerate(HIGHLIGHT_EVENTS, start=1):
        sub = agg[agg["ChemicalName"].eq(chem) & agg["GeneSymbol"].eq(gene)]
        if not sub.empty:
            row = sub.iloc[0].copy()
            row["case_no"] = label_idx
            highlight_rows.append(row)
    highlights = pd.DataFrame(highlight_rows)
    return matrix, highlights


def add_panel_label(ax, label: str, title: str) -> None:
    ax.text(0.0, 1.05, label, transform=ax.transAxes, fontsize=16, fontweight="bold", color=COL_DARK)
    ax.text(0.08, 1.05, title, transform=ax.transAxes, fontsize=12, fontweight="bold", color=COL_DARK)


def plot_landscape(ax, agg: pd.DataFrame, highlights: pd.DataFrame) -> None:
    matched = agg["aggregate_match_status"].eq("direction_matched")
    colors = np.where(matched, COL_MATCH, COL_OPPOSITE)
    ax.scatter(
        agg["prediction_consistency"],
        agg["mean_confidence"],
        s=18 + 10 * np.log1p(pd.to_numeric(agg["n_papers"], errors="coerce").fillna(0)),
        c=colors,
        alpha=0.36,
        linewidths=0,
    )
    ax.axvline(0.90, color="#7b8494", lw=1, ls="--")
    ax.axhline(0.75, color="#7b8494", lw=1, ls="--")
    for _, row in highlights.iterrows():
        ax.scatter(row["prediction_consistency"], row["mean_confidence"], s=92, c="#b51f2a", edgecolors="white", lw=1.0, zorder=5)
        ax.text(
            row["prediction_consistency"] + 0.006,
            row["mean_confidence"] + 0.005,
            str(int(row["case_no"])),
            fontsize=8,
            fontweight="bold",
            color="#b51f2a",
        )
    ax.set_xlim(0.48, 1.02)
    ax.set_ylim(0.50, 1.00)
    ax.set_xlabel("cross-model direction consistency")
    ax.set_ylabel("mean DIRECT confidence")
    ax.grid(True, color="#eef1f4", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if "is_direct_single_chemical_expression" in agg.columns and bool(agg["is_direct_single_chemical_expression"].fillna(False).all()):
        event_label = f"{len(agg)} direct CTD expression events"
    else:
        event_label = f"all {len(agg)} CTD expression events"
    ax.text(0.505, 0.965, event_label, fontsize=8, color="#6f7785")
    ax.text(0.912, 0.515, "consistency 0.90", fontsize=7, color="#6f7785", rotation=90, va="bottom")
    ax.text(0.505, 0.758, "confidence 0.75", fontsize=7, color="#6f7785", va="bottom")
    add_panel_label(ax, "I", "External-event landscape")


def plot_matrix(ax, matrix: pd.DataFrame) -> None:
    chemicals = [c for c in DISPLAY_CHEMICALS if c in set(matrix["ChemicalName"])]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, len(chemicals))
    for y, chem in enumerate(chemicals[::-1]):
        sub = matrix[matrix["ChemicalName"].eq(chem)].head(6).reset_index(drop=True)
        ax.text(-0.15, y + 0.5, short_name(chem), ha="right", va="center", fontsize=8, color=COL_DARK)
        for x in range(6):
            if x >= len(sub):
                ax.add_patch(plt.Rectangle((x + 0.08, y + 0.14), 0.84, 0.72, fc="#f4f6f8", ec="white"))
                continue
            row = sub.iloc[x]
            is_match = row["aggregate_match_status"] == "direction_matched"
            color = COL_MATCH if is_match else COL_OPPOSITE
            alpha = 0.35 + 0.55 * max(0.0, min(1.0, (float(row["mean_confidence"]) - 0.5) / 0.5))
            ax.add_patch(plt.Rectangle((x + 0.08, y + 0.14), 0.84, 0.72, fc=color, ec="white", alpha=alpha))
            gene = str(row["GeneSymbol"])[:8]
            direction = direction_arrow(str(row["predicted_direction"]))
            ax.text(x + 0.5, y + 0.58, gene, ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
            ax.text(x + 0.5, y + 0.34, direction, ha="center", va="center", fontsize=5.8, color="white")
    ax.set_xticks(np.arange(6) + 0.5, [f"event {i}" for i in range(1, 7)], fontsize=7)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.text(4.05, len(chemicals) + 0.16, "green: matched   red: opposite", fontsize=7, color="#6f7785")
    add_panel_label(ax, "II", "Chemical-level evidence matrix")


def plot_case_cards(ax, highlights: pd.DataFrame) -> None:
    ax.axis("off")
    cols = 4
    for idx, (_, row) in enumerate(highlights.head(8).iterrows()):
        x0 = (idx % cols) / cols
        y0 = 1.0 - (idx // cols + 1) / 2
        ax.text(x0 + 0.02, y0 + 0.43, f"{int(row['case_no'])}. {short_name(row['ChemicalName'])}", transform=ax.transAxes, fontsize=8, fontweight="bold", color=COL_DARK)
        ax.text(
            x0 + 0.02,
            y0 + 0.35,
            f"{row['GeneSymbol']} {direction_arrow(row['predicted_direction'])}",
            transform=ax.transAxes,
            fontsize=8,
            color=COL_MATCH if row["aggregate_match_status"] == "direction_matched" else COL_OPPOSITE,
            fontweight="bold",
        )
        ax.text(
            x0 + 0.02,
            y0 + 0.28,
            f"conf. {row['mean_confidence']:.2f}; PMIDs {int(pd.to_numeric(row['n_papers'], errors='coerce'))}",
            transform=ax.transAxes,
            fontsize=6.7,
            color="#6f7785",
        )
        img = molecule_image(row["smiles"], size=(240, 150))
        if img is not None:
            arr = np.asarray(img)
            oi = OffsetImage(arr, zoom=0.28)
            ab = AnnotationBbox(oi, (x0 + 0.13, y0 + 0.13), xycoords=ax.transAxes, frameon=False)
            ax.add_artist(ab)
    add_panel_label(ax, "III", "Representative audited events")


def plot_summary(ax, agg: pd.DataFrame, pred: pd.DataFrame) -> None:
    counts = agg["aggregate_match_status"].value_counts()
    matched = int(counts.get("direction_matched", 0))
    opposite = int(counts.get("opposite_direction", 0))
    high = agg[agg["mean_confidence"] >= 0.75]
    high_matched = int((high["aggregate_match_status"] == "direction_matched").sum())
    high_opp = int((high["aggregate_match_status"] == "opposite_direction").sum())
    labels = ["all events", "confidence >=0.75"]
    vals = np.array([[matched, opposite], [high_matched, high_opp]], dtype=float)
    totals = vals.sum(axis=1)
    left = np.zeros(2)
    for j, (name, color) in enumerate([("matched", COL_MATCH), ("opposite", COL_OPPOSITE)]):
        ax.barh(np.arange(2), vals[:, j] / totals, left=left, color=color, height=0.48, label=name)
        for i in range(2):
            ax.text(left[i] + vals[i, j] / totals[i] / 2, i, f"{int(vals[i, j])}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += vals[:, j] / totals
    ax.set_yticks(np.arange(2), labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of CTD direction events")
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#eef1f4")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.text(0.02, 1.23, f"{agg['ChemicalName'].nunique()} chemicals, {agg['GeneSymbol'].nunique()} genes, {pred['cell'].nunique()} cell lines x {pred['fold'].nunique()} folds", transform=ax.transAxes, fontsize=8, color="#6f7785")
    up_prior = float((agg["external_direction"] == "up").mean()) if len(agg) else float("nan")
    by_dir = agg.groupby("external_direction").apply(
        lambda g: (g["aggregate_match_status"] == "direction_matched").mean(),
        include_groups=False,
    )
    bal = float(by_dir.reindex(["up", "down"]).mean()) if len(by_dir) else float("nan")
    ax.text(
        0.02,
        -0.34,
        f"class-prior up baseline {up_prior:.2f}; balanced support {bal:.2f}",
        transform=ax.transAxes,
        fontsize=8,
        color="#6f7785",
    )
    add_panel_label(ax, "IV", "External support summary")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", type=Path, default=AGG)
    parser.add_argument("--predictions", type=Path, default=PRED)
    parser.add_argument("--tag", type=str, default="v1")
    parser.add_argument(
        "--subtitle",
        type=str,
        default="DIRECT predictions were generated from external SMILES and transcript sequences; CTD/PubMed expression directions were used only for post hoc audit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    agg = pd.read_csv(args.aggregate)
    pred = pd.read_csv(args.predictions)
    matrix, highlights = build_display_tables(agg)
    matrix.to_csv(OUT / f"figure6_environmental_main_matrix_candidates_{args.tag}.csv", index=False)
    highlights.to_csv(OUT / f"figure6_environmental_highlight_events_{args.tag}.csv", index=False)
    if args.tag == "v1":
        matrix.to_csv(OUT / "figure6_environmental_main_matrix_candidates.csv", index=False)
        highlights.to_csv(OUT / "figure6_environmental_highlight_events.csv", index=False)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelcolor": COL_DARK,
            "xtick.color": "#515967",
            "ytick.color": "#515967",
        }
    )
    fig = plt.figure(figsize=(13.2, 9.2), dpi=240)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.28, 0.72], width_ratios=[1.05, 1.22], hspace=0.48, wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0:2, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[2, :])
    plot_landscape(ax1, agg, highlights)
    plot_matrix(ax2, matrix)
    plot_case_cards(ax3, highlights)
    plot_summary(ax4, agg, pred)
    fig.suptitle("External expression audit of environmental compound-gene predictions", x=0.52, y=0.985, fontsize=15, fontweight="bold", color=COL_DARK)
    fig.text(
        0.52,
        0.955,
        args.subtitle,
        ha="center",
        fontsize=8.5,
        color="#6f7785",
    )
    fig.savefig(OUT / f"figure6_environmental_validation_{args.tag}.png", bbox_inches="tight")
    fig.savefig(OUT / f"figure6_environmental_validation_{args.tag}.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
