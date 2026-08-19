#!/usr/bin/env python3
"""Audit P0 SOTA task/data/result readiness without launching training."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import pandas as pd

from protocol import (
    CELLS,
    DEFAULT_DATA_ROOT,
    P0_ROOT,
    load_splits,
    read_gene_order_from_csv,
    reconstruct_filtered_table,
)
from train_ciger_direction import CIGER_GENE_ALIASES, DEFAULT_GENE_FEATURE


PIPELINE6_FAIR_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/fair_baselines")
DEEPCE_GENE_FILE = Path("/home/data/jiangyun/cgi_data_pipeline5/sota_comparison/DeepCE/DeepCE/data/gene_vector.csv")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_deepce_gene_order(path: Path) -> list[str]:
    df = pd.read_csv(path, header=None)
    return df.iloc[:, 0].astype(str).tolist()


def row_protocol_rows(data_root: Path, ciger_genes: set[str], deepce_genes: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in CELLS:
        table = reconstruct_filtered_table(cell, data_root=data_root, validate=True)
        expected = table["zscore"].map(lambda z: 1 if z > 2 else (0 if z < -2 else -1))
        gene_symbols = set(table["gene_symbol"].astype(str))
        aliased_genes = {CIGER_GENE_ALIASES.get(g, g) for g in gene_symbols}
        rows.append(
            {
                "cell": cell,
                "n_rows": int(len(table)),
                "n_smiles": int(table["smiles"].nunique()),
                "n_genes": int(table["gene_symbol"].nunique()),
                "positive_rate": float(table["label"].mean()),
                "weak_abs_z_le_2_rows": int((expected < 0).sum()),
                "label_zscore_mismatch_rows": int((expected != table["label"]).sum()),
                "missing_ciger_genes_raw": int(len(gene_symbols - ciger_genes)),
                "missing_ciger_genes_after_alias": int(len(aliased_genes - ciger_genes)),
                "missing_deepce_genes": int(len(gene_symbols - deepce_genes)),
            }
        )
    return rows


def split_density_rows(data_root: Path, n_genes: int = 978) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in CELLS:
        table = reconstruct_filtered_table(cell, data_root=data_root, validate=True)
        splits = load_splits(cell, data_root=data_root)
        for fold, (train_idx, val_idx) in enumerate(splits):
            for split_name, indices in (("train", train_idx), ("val", val_idx)):
                sub = table.iloc[indices]
                n_smiles = int(sub["smiles"].nunique())
                dense_slots = n_smiles * n_genes
                unique_pairs = int(sub[["smiles", "gene_symbol"]].drop_duplicates().shape[0])
                n_rows = int(len(sub))
                rows.append(
                    {
                        "cell": cell,
                        "fold": fold,
                        "split": split_name,
                        "n_rows": n_rows,
                        "n_smiles": n_smiles,
                        "n_genes": n_genes,
                        "unique_smiles_gene_pairs": unique_pairs,
                        "duplicate_pair_extra_rows": n_rows - unique_pairs,
                        "row_density_vs_978_profile": n_rows / dense_slots if dense_slots else float("nan"),
                        "unique_density_vs_978_profile": unique_pairs / dense_slots if dense_slots else float("nan"),
                        "rows_per_smiles": n_rows / n_smiles if n_smiles else float("nan"),
                        "unique_pairs_per_smiles": unique_pairs / n_smiles if n_smiles else float("nan"),
                        "positive_rate": float(sub["label"].mean()),
                    }
                )
    return rows


def method_rows(p0_root: Path, fair_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    existing_methods: set[str] = set()
    p0_summary = p0_root / "P0_SOTA_RESULTS_SUMMARY.csv"
    if p0_summary.exists():
        df = pd.read_csv(p0_summary)
        for _, r in df.iterrows():
            existing_methods.add(str(r["method"]))
            rows.append(
                {
                    "family": "published_or_sota_adapter",
                    "method": r["method"],
                    "count": int(r["count"]),
                    "auroc_mean": float(r["auroc_mean"]),
                    "auroc_std": float(r["auroc_std"]) if pd.notna(r["auroc_std"]) else "",
                    "n_cells": int(r["n_cells"]),
                    "n_complete_cv5_cells": int(r["n_complete_cv5_cells"]),
                    "complete_4cell_cv5": bool(r["complete_4cell_cv5"]),
                    "notes": "Collected by p0_sota/collect_p0_results.py.",
                }
            )
    fair_ml = fair_root / "FAIR_ML_BASELINE_RESULTS.csv"
    if fair_ml.exists():
        method_names = {
            "rf": "RF_ECFP_GeneKmer",
            "logreg": "LogReg_ECFP_GeneKmer",
            "xgb": "XGBoost_ECFP_GeneKmer",
        }
        df = pd.read_csv(fair_ml)
        df = df[df["method"].astype(str) != "sgd_logreg"]
        for method, sub in df.groupby("method"):
            method_name = method_names.get(str(method), str(method))
            if method_name in existing_methods:
                continue
            coverage = sub.groupby("cell")["fold"].nunique()
            rows.append(
                {
                    "family": "classical_ml_reference",
                    "method": method_name,
                    "count": int(sub["auroc"].count()),
                    "auroc_mean": float(sub["auroc"].mean()),
                    "auroc_std": float(sub["auroc"].std()),
                    "n_cells": int(sub["cell"].nunique()),
                    "n_complete_cv5_cells": int((coverage == 5).sum()),
                    "complete_4cell_cv5": bool(sub["cell"].nunique() == 4 and (coverage == 5).sum() == 4),
                    "notes": "Existing fair ML reference from pipeline6; not a published SOTA model.",
                }
            )
    return rows


def write_notes(path: Path, protocol_rows: list[dict[str, Any]], density_rows: list[dict[str, Any]], methods: list[dict[str, Any]]) -> None:
    density_df = pd.DataFrame(density_rows)
    density_mean = density_df.groupby("split")["row_density_vs_978_profile"].mean().to_dict()
    pair_mean = density_df.groupby("split")["rows_per_smiles"].mean().to_dict()
    methods_df = pd.DataFrame(methods)
    complete = methods_df[methods_df["complete_4cell_cv5"] == True] if not methods_df.empty else pd.DataFrame()
    incomplete = methods_df[methods_df["complete_4cell_cv5"] == False] if not methods_df.empty else pd.DataFrame()

    lines = [
        "# P0 SOTA Protocol Audit",
        "",
        "## Data protocol",
        "",
        "- All four cells are reconstructed from the filtered `preprocessed_graphs_<CELL>.pt` row table.",
        "- `label_zscore_mismatch_rows` should be 0 and `weak_abs_z_le_2_rows` should be 0 for this significant-pair task.",
        "- Profile-style models see very sparse 978-gene targets after masking.",
        f"- Mean train density versus a dense 978-gene profile: {density_mean.get('train', float('nan')):.4f}.",
        f"- Mean val density versus a dense 978-gene profile: {density_mean.get('val', float('nan')):.4f}.",
        f"- Mean train significant rows per compound: {pair_mean.get('train', float('nan')):.2f}.",
        f"- Mean val significant rows per compound: {pair_mean.get('val', float('nan')):.2f}.",
        "",
        "## Method readiness",
        "",
    ]
    if not complete.empty:
        lines.append("Complete 4-cell x 5-fold methods:")
        for _, r in complete.sort_values("auroc_mean", ascending=False).iterrows():
            lines.append(f"- {r['method']}: mean AUROC {float(r['auroc_mean']):.4f}, count={int(r['count'])}.")
        lines.append("")
    if not incomplete.empty:
        lines.append("Incomplete or diagnostic methods:")
        for _, r in incomplete.sort_values("method").iterrows():
            lines.append(f"- {r['method']}: count={int(r['count'])}, cells={int(r['n_cells'])}, mean AUROC {float(r['auroc_mean']):.4f}.")
        lines.append("")
    complete_names = set(complete["method"].astype(str)) if not complete.empty else set()
    lines.extend(
        [
            "## Interpretation",
            "",
            f"- Complete 4-cell x 5-fold methods currently include: {', '.join(sorted(complete_names)) if complete_names else 'none'}.",
            "- CIGER ECFP results are diagnostics and should not be described as final CIGER NeuralFP.",
            "- CIGER_NeuralFP_direction is the formal CIGER P0 direction adapter; native-rank is a separate diagnostic branch and should not be merged with it.",
            "- DeepCE strictP0 rows are checkpoint re-evaluations; they should be used to verify strict AUROC/AUPRC/F1 without overwriting the original DeepCE log result.",
            "- Fair reporting requires 4-cell x 5-fold coverage, with incomplete methods kept out of complete-only summaries.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--p0_root", type=Path, default=P0_ROOT)
    parser.add_argument("--fair_root", type=Path, default=PIPELINE6_FAIR_ROOT)
    parser.add_argument("--ciger_gene_file", type=Path, default=DEFAULT_GENE_FEATURE)
    parser.add_argument("--deepce_gene_file", type=Path, default=DEEPCE_GENE_FILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ciger_genes = set(read_gene_order_from_csv(args.ciger_gene_file))
    deepce_genes = set(load_deepce_gene_order(args.deepce_gene_file))

    protocol_rows = row_protocol_rows(args.data_root, ciger_genes, deepce_genes)
    density_rows = split_density_rows(args.data_root)
    methods = method_rows(args.p0_root, args.fair_root)

    write_csv(args.p0_root / "P0_SOTA_PROTOCOL_AUDIT.csv", protocol_rows)
    write_csv(args.p0_root / "P0_SOTA_PROFILE_DENSITY_AUDIT.csv", density_rows)
    write_csv(args.p0_root / "P0_SOTA_METHOD_AUDIT.csv", methods)
    write_notes(args.p0_root / "P0_SOTA_AUDIT_NOTES.md", protocol_rows, density_rows, methods)
    print(f"wrote audit files under {args.p0_root}")


if __name__ == "__main__":
    main()
