#!/usr/bin/env python3
"""Find the best joint case study candidates across all cells and folds.

Criteria:
  - gene_selected_abs_drop >= gene_min (gene region causally important)
  - fragment_selected_abs_drop >= frag_min (chemical fragment causally important)
  - Both selected (not random-dominated)
  - Drug has a known mechanism (moa not null in compound info)
  - Rank by: min(gene_selected_abs_drop, fragment_selected_abs_drop) so BOTH sides are strong

Output:
  joint_case_study_candidates.csv  -- top candidates with drug name, gene symbol, slot
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

DEFAULT_EXPLAIN_DIR = Path("main_model_exp15_01/cv5_explain")
DEFAULT_OUT_DIR = Path("main_model_exp15_01/cv5_explain/joint_case_studies")
DEFAULT_COMPOUND_INFO = Path("/home/data/jiangyun/data/lincs2020/all_data/compoundinfo_beta.txt")
DEFAULT_GENE_INFO = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_info.csv")

CELLS = ["A375", "A549", "HT29", "MCF7"]
N_FOLDS = 5


def load_joint(explain_dir: Path) -> pd.DataFrame:
    dfs = []
    for cell in CELLS:
        for fold in range(N_FOLDS):
            jp = (explain_dir / cell / f"fold{fold}" / "outputs" /
                  "val_joint_pair_mask_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched.csv")
            pp = explain_dir / cell / f"fold{fold}" / "outputs" / "val_predictions.csv"
            if not jp.exists() or not pp.exists():
                continue
            jdf = pd.read_csv(jp)
            pdf = pd.read_csv(pp)[["dataset_index", "compound_id", "gene_id"]]
            merged = jdf.merge(pdf, on="dataset_index", how="inner")
            merged["cell"] = cell
            merged["fold"] = fold
            dfs.append(merged)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--explain_dir", type=Path, default=DEFAULT_EXPLAIN_DIR)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--compound_info", type=Path, default=DEFAULT_COMPOUND_INFO)
    ap.add_argument("--gene_info", type=Path, default=DEFAULT_GENE_INFO)
    ap.add_argument("--gene_min", type=float, default=1.0,
                    help="Minimum gene_selected_abs_drop")
    ap.add_argument("--frag_min", type=float, default=0.5,
                    help="Minimum fragment_selected_abs_drop")
    ap.add_argument("--top_n", type=int, default=50)
    args = ap.parse_args()

    print("Loading joint pair data from all cells/folds...")
    jdf = load_joint(args.explain_dir)
    print(f"  Total joint pair events: {len(jdf)}")

    # Filter: both gene and fragment must be causally important
    jdf = jdf[jdf["gene_selected_abs_drop"] >= args.gene_min]
    jdf = jdf[jdf["fragment_selected_abs_drop"] >= args.frag_min]
    print(f"  After filtering (gene>={args.gene_min}, frag>={args.frag_min}): {len(jdf)}")

    # Rank: use minimum of the two drops (both sides must be strong)
    jdf["min_bilateral_drop"] = jdf[["gene_selected_abs_drop", "fragment_selected_abs_drop"]].min(axis=1)

    # Load compound and gene info
    cpd = pd.read_csv(args.compound_info, sep="\t")[["pert_id", "cmap_name", "moa", "target"]]
    cpd = cpd.rename(columns={"pert_id": "compound_id"})
    gene = pd.read_csv(args.gene_info)[["gene_id", "gene_symbol", "gene_title"]]
    gene["gene_id"] = gene["gene_id"].astype(str)
    jdf["gene_id"] = jdf["gene_id"].astype(str)

    jdf = jdf.merge(cpd, on="compound_id", how="left")
    jdf = jdf.merge(gene, on="gene_id", how="left")

    # Prefer drugs with known MOA
    jdf_moa = jdf[jdf["moa"].notna()].copy()
    jdf_nomoa = jdf[jdf["moa"].isna()].copy()
    jdf_ranked = pd.concat([jdf_moa.sort_values("min_bilateral_drop", ascending=False),
                             jdf_nomoa.sort_values("min_bilateral_drop", ascending=False)],
                            ignore_index=True)

    out_cols = [
        "compound_id", "cmap_name", "moa", "target",
        "gene_id", "gene_symbol", "gene_title",
        "cell", "fold", "label",
        "gene_selected_abs_drop", "fragment_selected_abs_drop",
        "joint_selected_abs_drop", "joint_vs_additive_abs_drop",
        "min_bilateral_drop",
        "selected_gene_start", "selected_gene_end", "selected_gene_slot",
        "selected_fragment_atoms", "selected_fragment_size",
        "smiles",
    ]
    out_cols = [c for c in out_cols if c in jdf_ranked.columns]
    top = jdf_ranked[out_cols].head(args.top_n)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "joint_case_study_candidates.csv"
    top.to_csv(out_path, index=False)
    print(f"\nSaved top {len(top)} candidates to {out_path}")

    # Print summary
    display_cols = ["cmap_name", "moa", "gene_symbol", "cell", "label",
                    "gene_selected_abs_drop", "fragment_selected_abs_drop",
                    "selected_gene_slot", "selected_fragment_size"]
    display_cols = [c for c in display_cols if c in top.columns]
    print("\nTop 20 joint case study candidates:")
    print(top[display_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
