#!/usr/bin/env python3
"""Fix explainability CSV metadata after filtered-index alignment.

The model was trained on filtered model rows derived from ``dataset.csv`` after
dropping samples without valid SMILES or gene sequence. Some explanation export
code used the filtered ``dataset_index`` against the unfiltered ``dataset.csv``;
this script reconstructs the filtered model-index table and rewrites metadata
columns in existing explanation CSVs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch


DEFAULT_DATA_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/datasets_classification_test_recommended")
DEFAULT_EXPLAIN_ROOT = Path("main_model_exp15_01/cv5_explain")
DEFAULT_COMPOUND_INFO = Path("/home/data/jiangyun/data/lincs2020/all_data/compoundinfo_beta.txt")
DEFAULT_GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")
DEFAULT_CELLS = ["A375", "A549", "HT29", "MCF7"]


def sha1_text(x: str) -> str:
    return hashlib.sha1(str(x).encode("utf-8")).hexdigest()


def load_compound_smiles(path: Path) -> dict[str, str]:
    df = pd.read_csv(path, sep="\t", low_memory=False)
    if "pert_id" not in df.columns:
        raise ValueError(f"{path} does not contain pert_id")
    smiles_col = None
    for col in ["canonical_smiles", "smiles", "SMILES"]:
        if col in df.columns:
            smiles_col = col
            break
    if smiles_col is None:
        raise ValueError(f"{path} does not contain a SMILES column")

    out: dict[str, str] = {}
    for row in df[["pert_id", smiles_col]].itertuples(index=False):
        cid = str(row[0])
        smi = row[1]
        if pd.notna(smi) and str(smi).strip() and str(smi).strip() != "restricted":
            out[cid] = str(smi)
    return out


def load_gene_sequences(path: Path) -> dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): str(v) for k, v in data.items() if v is not None}


def reconstruct_model_table(
    data_dir: Path,
    compound_smiles: dict[str, str],
    gene_sequences: dict[str, str],
) -> pd.DataFrame:
    raw = pd.read_csv(data_dir / "dataset.csv")
    raw.insert(0, "original_dataset_index", np.arange(len(raw), dtype=np.int64))
    raw["compound_id"] = raw["compound_id"].astype(str)
    raw["gene_id"] = raw["gene_id"].astype(str)
    raw["smiles"] = raw["compound_id"].map(compound_smiles)
    raw["gene_sequence"] = raw["gene_id"].map(gene_sequences)

    valid = raw[raw["smiles"].notna() & raw["gene_sequence"].notna()].copy()
    valid = valid.reset_index(drop=True)
    valid.insert(0, "dataset_index", np.arange(len(valid), dtype=np.int64))
    valid["gene_sequence_sha1"] = valid["gene_sequence"].map(sha1_text)

    keep = [
        "dataset_index",
        "original_dataset_index",
        "compound_id",
        "gene_id",
        "smiles",
        "label",
        "zscore",
        "gene_sequence_sha1",
        "gene_sequence",
    ]
    keep = [c for c in keep if c in valid.columns]
    return valid[keep]


def audit_against_preprocessed(model_table: pd.DataFrame, data_dir: Path, cell: str) -> dict:
    pt_path = data_dir / f"preprocessed_graphs_{cell}.pt"
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    n_model = len(model_table)
    n_pt = len(raw["graph_indices"])
    report = {
        "cell": cell,
        "dataset_rows_filtered": int(n_model),
        "preprocessed_rows": int(n_pt),
        "length_match": bool(n_model == n_pt),
    }
    if n_model != n_pt:
        report["status"] = "failed"
        report["reason"] = "row-count mismatch"
        return report

    smiles_match = np.array(model_table["smiles"].astype(str).values) == np.array([str(x) for x in raw["graph_indices"]])
    labels_match = np.asarray(model_table["label"].values, dtype=float) == np.asarray(raw["labels"], dtype=float)
    report["smiles_exact_match_rate"] = float(smiles_match.mean())
    report["label_match_rate"] = float(labels_match.mean())

    if "zscores" in raw and "zscore" in model_table.columns:
        z1 = np.asarray(model_table["zscore"].values, dtype=float)
        z2 = np.asarray(raw["zscores"], dtype=float)
        z_match = np.isclose(z1, z2, equal_nan=True)
        report["zscore_match_rate"] = float(z_match.mean())
    else:
        report["zscore_match_rate"] = None

    if "gene_sequences" in raw:
        gene_hash = np.array([sha1_text(x) for x in raw["gene_sequences"]])
        seq_match = np.array(model_table["gene_sequence_sha1"].values) == gene_hash
        report["gene_sequence_match_rate"] = float(seq_match.mean())
    else:
        report["gene_sequence_match_rate"] = None

    ok = (
        report["smiles_exact_match_rate"] == 1.0
        and report["label_match_rate"] == 1.0
        and (report["zscore_match_rate"] in (None, 1.0))
        and (report["gene_sequence_match_rate"] in (None, 1.0))
    )
    report["status"] = "passed" if ok else "failed"
    return report


def insert_or_update(df: pd.DataFrame, col: str, values, after: str = "dataset_index") -> None:
    if col in df.columns:
        df[col] = values
        return
    loc = df.columns.get_loc(after) + 1 if after in df.columns else 0
    df.insert(loc, col, values)


def should_patch(path: Path) -> bool:
    name = path.name
    if name == "val_predictions.csv":
        return True
    return (
        name == "val_mask_faithfulness.csv"
        or name.startswith("val_chem_mask_")
        or name.startswith("val_fragment_occlusion_")
        or name.startswith("val_joint_pair_mask_")
    )


def patch_csv(path: Path, table_by_index: pd.DataFrame, backup_dir: Path | None) -> dict:
    df = pd.read_csv(path)
    if "dataset_index" not in df.columns:
        return {"path": str(path), "status": "skipped", "reason": "no dataset_index"}

    idx = df["dataset_index"].astype(int).values
    max_idx = int(idx.max()) if len(idx) else -1
    if max_idx >= len(table_by_index):
        return {
            "path": str(path),
            "status": "failed",
            "reason": f"dataset_index max {max_idx} >= model table length {len(table_by_index)}",
        }

    meta = table_by_index.iloc[idx]
    before = {}
    for col in ["compound_id", "gene_id", "smiles", "graph_key", "label", "zscore"]:
        if col in df.columns:
            before[col] = df[col].head(200).astype(str).tolist()

    insert_or_update(df, "compound_id", meta["compound_id"].values)
    insert_or_update(df, "gene_id", meta["gene_id"].values)
    if "zscore" in meta.columns:
        insert_or_update(df, "zscore", meta["zscore"].values)
    insert_or_update(df, "label", meta["label"].values)

    if "smiles" in df.columns or path.name == "val_predictions.csv" or path.name.startswith("val_fragment_occlusion_") or path.name.startswith("val_joint_pair_mask_"):
        insert_or_update(df, "smiles", meta["smiles"].values)
    if "graph_key" in df.columns or path.name == "val_predictions.csv":
        insert_or_update(df, "graph_key", meta["smiles"].values)

    if backup_dir is not None:
        rel = path.relative_to(DEFAULT_EXPLAIN_ROOT) if path.is_relative_to(DEFAULT_EXPLAIN_ROOT) else path.name
        bpath = backup_dir / rel
        bpath.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, bpath)

    df.to_csv(path, index=False)
    after = {}
    for col in before:
        after[col] = df[col].head(200).astype(str).tolist()
    changed = {col: before[col] != after[col] for col in before}
    return {
        "path": str(path),
        "status": "patched",
        "rows": int(len(df)),
        "changed_existing_columns": changed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--explain_root", type=Path, default=DEFAULT_EXPLAIN_ROOT)
    ap.add_argument("--compound_info", type=Path, default=DEFAULT_COMPOUND_INFO)
    ap.add_argument("--gene_sequences", type=Path, default=DEFAULT_GENE_SEQUENCES)
    ap.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_EXPLAIN_ROOT / "metadata_alignment_fix")
    ap.add_argument("--no_backup", action="store_true", help="Do not copy original CSVs before patching.")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_table_dir = args.out_dir / "model_index_tables"
    model_table_dir.mkdir(parents=True, exist_ok=True)

    compound_smiles = load_compound_smiles(args.compound_info)
    gene_sequences = load_gene_sequences(args.gene_sequences)

    audit = {"cells": {}, "patched_files": []}
    model_tables = {}
    for cell in args.cells:
        data_dir = args.data_root / cell
        table = reconstruct_model_table(data_dir, compound_smiles, gene_sequences)
        rep = audit_against_preprocessed(table, data_dir, cell)
        audit["cells"][cell] = rep
        if rep["status"] != "passed":
            raise SystemExit(f"Audit failed for {cell}: {rep}")
        table.to_csv(model_table_dir / f"{cell}_model_index_table.csv", index=False)
        model_tables[cell] = table.drop(columns=["gene_sequence"], errors="ignore")

    if args.dry_run:
        audit["status"] = "dry_run_passed"
    else:
        backup_dir = None
        if not args.no_backup:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_dir = args.out_dir / f"csv_backups_{stamp}"
            backup_dir.mkdir(parents=True, exist_ok=True)
            audit["backup_dir"] = str(backup_dir)

        for cell, table in model_tables.items():
            cell_root = args.explain_root / cell
            for path in sorted(cell_root.glob("fold*/outputs/*.csv")):
                if not should_patch(path):
                    continue
                audit["patched_files"].append(patch_csv(path, table, backup_dir))
        audit["status"] = "patched"

    report_path = args.out_dir / "metadata_alignment_fix_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
