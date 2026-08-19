#!/usr/bin/env python3
"""Joint case study figure: chemical fragment + gene transcript region.

For each selected corrected candidate event:
  Left panel : drug molecule drawn by RDKit with selected fragment atoms highlighted
  Right panel: model-visible transcript position bar with selected window marked
  Stats box  : bilateral faithfulness drops, operator slot, label

Usage:
  python plot_joint_case_study.py --top_n 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from io import BytesIO
from PIL import Image

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

DEFAULT_EXPLAIN_DIR = Path("main_model_exp15_01/cv5_explain")
DEFAULT_OUT_DIR = Path("main_model_exp15_01/cv5_explain/joint_case_studies/figures")
DEFAULT_GENE_INFO = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_info.csv")
DEFAULT_CANDIDATES = Path(
    "main_model_exp15_01/cv5_explain/joint_case_studies/joint_case_study_candidates.csv"
)
MODEL_VISIBLE_NT = 2000


def draw_molecule_with_highlights(smiles: str, highlight_atoms: list[int],
                                   size: tuple = (400, 300)) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles[:60]}")
    Chem.Kekulize(mol, clearAromaticFlags=True)
    d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    d.drawOptions().addStereoAnnotation = False
    d.drawOptions().addAtomIndices = False

    # Color: highlight atoms in orange, rest default
    atom_cols = {i: (0.98, 0.50, 0.10) for i in highlight_atoms}  # orange
    bond_cols = {}
    highlight_bonds = []
    for bond in mol.GetBonds():
        bi, bj = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bi in highlight_atoms and bj in highlight_atoms:
            highlight_bonds.append(bond.GetIdx())
            bond_cols[bond.GetIdx()] = (0.98, 0.50, 0.10)

    d.DrawMolecule(mol,
                   highlightAtoms=list(highlight_atoms),
                   highlightAtomColors=atom_cols,
                   highlightBonds=highlight_bonds,
                   highlightBondColors=bond_cols)
    d.FinishDrawing()
    bio = BytesIO(d.GetDrawingText())
    return Image.open(bio).convert("RGB")


def make_transcript_panel(ax, seq_len: int, sel_start: int, sel_end: int,
                           cds_start: int | None = None, cds_end: int | None = None,
                           gene_symbol: str = "", slot: int = 0) -> None:
    ax.set_xlim(0, seq_len)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Model-visible transcript position (nt)", fontsize=9)

    # Full transcript bar (grey)
    ax.barh(0.5, seq_len, left=0, height=0.22, color="#CCCCCC", zorder=2, label="Transcript")

    # CDS region (light blue) if available
    if cds_start is not None and cds_end is not None:
        ax.barh(0.5, cds_end - cds_start, left=cds_start, height=0.22,
                color="#AEC6E8", zorder=3, label="CDS")

    # Selected window (orange)
    ax.barh(0.5, sel_end - sel_start, left=sel_start, height=0.30,
            color="#E8762C", zorder=4, alpha=0.9, label="Selected window")

    # Bracket annotations
    ax.annotate("", xy=(sel_start, 0.72), xytext=(sel_end, 0.72),
                arrowprops=dict(arrowstyle="<->", color="#E8762C", lw=1.5))
    ax.text((sel_start + sel_end) / 2, 0.77,
            f"nt {sel_start}–{sel_end}\n(slot {slot})",
            ha="center", va="bottom", fontsize=8, color="#C05000", fontweight="bold")

    if cds_start is not None:
        ax.text(seq_len * 0.01, 0.28, "CDS", fontsize=7.5, color="#2E6FA3", va="center")

    ax.set_title(f"{gene_symbol} transcript input  (visible length {seq_len} nt)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)
    ax.spines[["top", "right", "left"]].set_visible(False)


def plot_candidate(best: pd.Series, gene_info: pd.DataFrame, out_dir: Path) -> None:
    name = str(best.get("cmap_name", best["compound_id"]))
    cell, fold = str(best["cell"]), int(best["fold"])
    smiles = str(best["smiles"])
    frag_atoms = [int(x) for x in str(best["selected_fragment_atoms"]).split(",")]
    sel_start = int(best["selected_gene_start"])
    sel_end = int(best["selected_gene_end"])
    slot = int(best["selected_gene_slot"])
    gene_symbol = str(best["gene_symbol"])
    gene_id = str(best["gene_id"])
    matched_gene = gene_info[gene_info["gene_id"].astype(str) == gene_id]
    full_seq_len = int(matched_gene["sequence_length"].iloc[0]) if not matched_gene.empty else MODEL_VISIBLE_NT
    seq_len = min(full_seq_len, MODEL_VISIBLE_NT)
    gene_drop = float(best["gene_selected_abs_drop"])
    frag_drop = float(best["fragment_selected_abs_drop"])
    joint_drop = float(best["joint_selected_abs_drop"])
    label = int(best["label"])
    direction = "↑ up" if label == 1 else "↓ down"

    # Draw molecule
    mol_img = draw_molecule_with_highlights(smiles, frag_atoms, size=(500, 360))

    # Build figure
    fig = plt.figure(figsize=(14, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.4, 1.4, 1.0], wspace=0.35)

    # Panel 1: molecule
    ax_mol = fig.add_subplot(gs[0])
    ax_mol.imshow(mol_img)
    ax_mol.axis("off")
    n_atoms = Chem.MolFromSmiles(smiles).GetNumAtoms()
    moa = str(best.get("moa", "MOA not annotated"))
    ax_mol.set_title(
        f"{name}\n{moa}\nHighlighted: {len(frag_atoms)}/{n_atoms} atoms",
        fontsize=9, pad=4)

    # Panel 2: transcript
    ax_trans = fig.add_subplot(gs[1])
    make_transcript_panel(ax_trans, seq_len, sel_start, sel_end,
                          gene_symbol=gene_symbol, slot=slot)

    # Panel 3: stats + literature note
    ax_info = fig.add_subplot(gs[2])
    ax_info.axis("off")

    stats_text = (
        f"Cell line: {cell}   Fold: {fold}\n"
        f"Direction: {direction}\n"
        f"Operator slot j = {slot}\n\n"
        f"Gene faithfulness Δ  = {gene_drop:.2f}\n"
        f"Frag faithfulness Δ  = {frag_drop:.2f}\n"
        f"Joint faithfulness Δ = {joint_drop:.2f}\n\n"
        f"Selected fragment atoms:\n  {best['selected_fragment_atoms']}\n\n"
        f"Selected transcript window:\n  nt {sel_start}–{sel_end}\n  ({sel_end - sel_start} nt)"
    )
    ax_info.text(0.05, 0.98, stats_text,
                 transform=ax_info.transAxes, fontsize=8.5,
                 va="top", ha="left", family="monospace",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#F5F5F5", edgecolor="#AAAAAA"))

    context = (
        "Corrected metadata candidate.\n"
        "This is an input-level explanation: the highlighted chemical atoms and\n"
        "transcript window are perturbation-tested contributors to this prediction.\n"
        "It is not a promoter, TF-binding, or causal regulatory motif claim."
    )
    ax_info.text(0.05, 0.35, "Interpretation boundary:\n" + context,
                 transform=ax_info.transAxes, fontsize=7.8,
                 va="top", ha="left", wrap=True,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF5FB", edgecolor="#A8C8E8"))

    fig.suptitle(
        f"Corrected joint case: {name} x {gene_symbol}  -  "
        f"chemical fragment + transcript region co-selection via operator slot {slot}",
        fontsize=10, fontweight="bold", y=1.01)

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace("/", "_").replace(" ", "_")
    for ext in ("png", "pdf"):
        path = out_dir / f"joint_case_{safe_name}_{gene_symbol}.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  saved {path}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    ap.add_argument("--gene_info", type=Path, default=DEFAULT_GENE_INFO)
    ap.add_argument("--top_n", type=int, default=3)
    args = ap.parse_args()

    gene_info = pd.read_csv(args.gene_info)[["gene_id", "gene_symbol", "sequence_length"]]
    gene_info["gene_id"] = gene_info["gene_id"].astype(str)

    candidates = pd.read_csv(args.candidates).head(args.top_n)
    for _, row in candidates.iterrows():
        print(f"\n=== {row.get('cmap_name', row['compound_id'])} x {row['gene_symbol']} ({row['cell']}/fold{row['fold']}) ===")
        try:
            plot_candidate(row, gene_info, args.out_dir)
        except Exception as e:
            print(f"  ERROR: {e}")


if __name__ == "__main__":
    main()
