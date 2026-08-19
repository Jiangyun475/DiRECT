#!/usr/bin/env python3
"""Build fold-aware same-source CMap2020 24h operating-domain inputs.

The generated tables are runner-compatible inputs for
run_external_direct_inference_v2.py. They are not independent external
validation data. Each file contains validation rows from exactly one
chemical-cold fold and must be evaluated only with the matching fold
checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger


RDLogger.DisableLog("rdApp.*")

P0_ROOT = Path(__file__).resolve().parents[3]
if str(P0_ROOT) not in sys.path:
    sys.path.insert(0, str(P0_ROOT))

from protocol import CELLS, DEFAULT_COMPOUND_INFO, load_splits, reconstruct_filtered_table  # noqa: E402


OUT_DIR = Path(__file__).resolve().parent / "distribution_matched_24h_inputs_v1"


def load_compound_names(path: Path) -> pd.DataFrame:
    info = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    keep = ["pert_id", "cmap_name", "inchi_key", "canonical_smiles"]
    missing = [c for c in keep if c not in info.columns]
    if missing:
        raise RuntimeError(f"{path} missing columns: {missing}")
    return info[keep].drop_duplicates("pert_id")


def inchikey_from_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    return Chem.MolToInchiKey(mol)


def balanced_sample(df: pd.DataFrame, sample_n: int, seed: int) -> pd.DataFrame:
    if sample_n <= 0 or len(df) <= sample_n:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    per_class = sample_n // 2
    up = df[df["label"].eq(1)]
    down = df[df["label"].eq(0)]
    n_up = min(len(up), per_class)
    n_down = min(len(down), per_class)
    remainder = sample_n - n_up - n_down
    if remainder > 0:
        extra_up = max(0, min(len(up) - n_up, remainder))
        n_up += extra_up
        remainder -= extra_up
        n_down += max(0, min(len(down) - n_down, remainder))

    parts = [
        up.sample(n=n_up, random_state=seed) if n_up else up.head(0),
        down.sample(n=n_down, random_state=seed + 1) if n_down else down.head(0),
    ]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)


def make_runner_input(cell: str, fold: int, sample_n: int, seed: int, names: pd.DataFrame) -> pd.DataFrame:
    table = reconstruct_filtered_table(cell, validate=True)
    _, val_idx = load_splits(cell)[fold]
    sub = table.iloc[np.asarray(val_idx, dtype=np.int64)].copy()
    sub = balanced_sample(sub, sample_n=sample_n, seed=seed + fold * 100 + sum(ord(c) for c in cell))
    sub = sub.merge(names, left_on="compound_id", right_on="pert_id", how="left")
    sub["cmap_name"] = sub["cmap_name"].where(sub["cmap_name"].astype(str).str.len() > 0, sub["compound_id"])
    sub["inchi_key"] = sub["inchi_key"].where(sub["inchi_key"].astype(str).str.len() > 0, "")
    missing_key = sub["inchi_key"].astype(str).eq("")
    if missing_key.any():
        sub.loc[missing_key, "inchi_key"] = sub.loc[missing_key, "smiles"].map(inchikey_from_smiles)

    dataset_id = f"CMAP2020_24H_CHEMICAL_COLD_{cell}_FOLD{fold}"
    out = pd.DataFrame(
        {
            "event_id": sub["model_index"].astype(int),
            "dataset_id": dataset_id,
            "cell_line": cell,
            "ChemicalName": sub["cmap_name"].astype(str),
            "GeneSymbol": sub["gene_symbol"].astype(str),
            "GeneID_std": sub["gene_id"].astype(str),
            "gene_sequence": sub["gene_sequence"].astype(str),
            "feature_space": "landmark",
            "in_l1000_978": True,
            "gene_mapping_status": "mapped_sequence",
            "logFC": pd.to_numeric(sub["zscore"], errors="coerce"),
            "pvalue": "",
            "FDR": "",
            "external_direction": np.where(sub["label"].astype(int).eq(1), "up", "down"),
            "de_significant_fdr_0_05": "",
            "de_strong_fdr_0_05_abs_logfc_0_5": True,
            "assay_type": "CMap2020 L1000 24h",
            "contrast": "same-source chemical-cold validation fold; label from zscore sign",
            "source_accession": "CMap2020_level5_beta_trt_cp_24h_reference",
            "source_pmid": "",
            "de_method": "internal_zscore_threshold_abs_ge_2",
            "de_method_note": "Operating-domain input; not an independent external dataset.",
            "smiles": sub["smiles"].astype(str),
            "standard_inchikey": sub["inchi_key"].astype(str),
            "ChemicalID_std": sub["compound_id"].astype(str),
            "smiles_source": "compoundinfo_beta",
            "compound_mapping_source": "internal_pert_id",
            "compound_interpretation_note": "",
            "split_cell": cell,
            "split_fold": fold,
            "model_index": sub["model_index"].astype(int),
            "zscore": pd.to_numeric(sub["zscore"], errors="coerce"),
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-n", type=int, default=5000, help="Rows per cell/fold; 0 means full validation fold.")
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = load_compound_names(DEFAULT_COMPOUND_INFO)
    manifest_rows = []
    for cell in CELLS:
        for fold in range(5):
            df = make_runner_input(cell, fold, args.sample_n, args.seed, names)
            suffix = "full" if args.sample_n <= 0 else f"n{args.sample_n}"
            path = args.out_dir / f"cmap2020_24h_chemical_cold_{cell}_fold{fold}_{suffix}_runner_input.csv"
            df.to_csv(path, index=False)
            manifest_rows.append(
                {
                    "cell": cell,
                    "fold": fold,
                    "input_csv": str(path),
                    "n_rows": len(df),
                    "n_up": int(df["external_direction"].eq("up").sum()),
                    "n_down": int(df["external_direction"].eq("down").sum()),
                    "sample_n_requested": args.sample_n,
                    "must_run_only_with_fold": fold,
                    "recommended_source_label": f"CMAP2020_24H_CHEMICAL_COLD_{cell}_FOLD{fold}",
                    "recommended_output_prefix": f"queueA_cmap2020_24h_chemical_cold_{cell}_fold{fold}_{suffix}_direct_v2",
                    "role": "same-source operating-domain test; not independent external validation",
                }
            )
    manifest = pd.DataFrame(manifest_rows)
    manifest_path = args.out_dir / "cmap2020_24h_chemical_cold_runner_input_manifest_v1.csv"
    manifest.to_csv(manifest_path, index=False)
    print(manifest_path)
    print(manifest[["cell", "fold", "n_rows", "n_up", "n_down"]].to_string(index=False))


if __name__ == "__main__":
    main()
