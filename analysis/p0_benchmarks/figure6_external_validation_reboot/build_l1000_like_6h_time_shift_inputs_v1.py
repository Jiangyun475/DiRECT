#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build CMap2020 6h L1000-like time-shift inputs for DIRECT inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
LINCS_ALL = Path("/home/data/jiangyun/data/lincs2020/all_data")
CGI_OUTPUTS = Path("/home/data/jiangyun/cgi_data_pipeline/outputs")

SIGINFO = LINCS_ALL / "siginfo_beta.txt"
CELLINFO = LINCS_ALL / "cellinfo_beta.txt"
COMPOUNDINFO = LINCS_ALL / "compoundinfo_beta.txt"
GENEINFO = LINCS_ALL / "geneinfo_beta.txt"
GCTX = LINCS_ALL / "level5_beta_trt_cp_n720216x12328.gctx"
GENE_SEQUENCE_JSON = CGI_OUTPUTS / "gene_data/gene_sequences.json"

TARGET_CELLS = ["A375", "A549", "HT29", "MCF7"]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def load_gene_sequence_map() -> dict[str, str]:
    with GENE_SEQUENCE_JSON.open() as f:
        return json.load(f)


def load_landmark_gene_table() -> pd.DataFrame:
    geneinfo = pd.read_csv(GENEINFO, sep="\t", low_memory=False)
    landmark = geneinfo[geneinfo["feature_space"].astype(str).eq("landmark")].copy()
    landmark["gene_id_str"] = landmark["gene_id"].astype(str)
    seq_map = load_gene_sequence_map()
    landmark["gene_sequence"] = landmark["gene_id_str"].map(seq_map)
    landmark = landmark[landmark["gene_sequence"].notna()].copy()
    return landmark[["gene_id", "gene_id_str", "gene_symbol", "gene_sequence"]]


def load_compound_table() -> pd.DataFrame:
    cols = ["pert_id", "cmap_name", "canonical_smiles", "InChIKey", "inchi_key", "compound_aliases"]
    raw = pd.read_csv(COMPOUNDINFO, sep="\t", low_memory=False)
    keep = [c for c in cols if c in raw.columns]
    df = raw[keep].copy()
    if "canonical_smiles" not in df.columns:
        raise ValueError("compoundinfo_beta.txt lacks canonical_smiles")
    inchikey_col = "InChIKey" if "InChIKey" in df.columns else "inchi_key" if "inchi_key" in df.columns else None
    if inchikey_col is None:
        df["standard_inchikey"] = ""
    else:
        df["standard_inchikey"] = df[inchikey_col].fillna("").astype(str)
    df["canonical_smiles"] = df["canonical_smiles"].replace("restricted", np.nan)
    df = df[df["canonical_smiles"].notna()].copy()
    df = df.drop_duplicates("pert_id", keep="first")
    return df


def load_siginfo_for_cell(cell: str, time_h: float = 6.0, qc_pass_only: bool = True) -> pd.DataFrame:
    usecols = [
        "sig_id",
        "pert_id",
        "pert_type",
        "cell_iname",
        "pert_time",
        "pert_itime",
        "pert_idose",
        "qc_pass",
        "is_hiq",
        "cmap_name",
    ]
    sig = pd.read_csv(SIGINFO, sep="\t", usecols=usecols, low_memory=False)
    cellinfo = pd.read_csv(CELLINFO, sep="\t", usecols=["cell_iname", "cell_type"])
    cell_type = cellinfo.set_index("cell_iname")["cell_type"].to_dict()
    sig["cell_type"] = sig["cell_iname"].map(cell_type)
    sig["time_h"] = pd.to_numeric(sig["pert_time"], errors="coerce")
    mask = (
        sig["cell_iname"].eq(cell)
        & sig["pert_type"].eq("trt_cp")
        & sig["time_h"].eq(float(time_h))
        & sig["cell_type"].ne("pool")
        & sig["pert_id"].notna()
        & sig["pert_id"].astype(str).ne("-666")
    )
    if qc_pass_only:
        mask &= sig["qc_pass"].eq(1)
    return sig[mask].copy().reset_index(drop=True)


def read_gctx_matrix(sig_ids: list[str], gene_ids: list[str]) -> pd.DataFrame:
    with h5py.File(GCTX, "r") as f:
        sig_meta = f["0"]["META"]["COL"]
        gene_meta = f["0"]["META"]["ROW"]
        all_sigs = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in sig_meta["id"][:]]
        all_genes = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in gene_meta["id"][:]]
        sig_to_idx = {sid: i for i, sid in enumerate(all_sigs)}
        gene_to_idx = {gid: i for i, gid in enumerate(all_genes)}

        wanted_sigs = [sid for sid in sig_ids if sid in sig_to_idx]
        wanted_genes = [gid for gid in gene_ids if gid in gene_to_idx]
        if not wanted_sigs:
            raise ValueError("No requested signatures found in GCTX.")
        if not wanted_genes:
            raise ValueError("No requested genes found in GCTX.")

        row_pairs = sorted(enumerate([sig_to_idx[s] for s in wanted_sigs]), key=lambda x: x[1])
        col_pairs = sorted(enumerate([gene_to_idx[g] for g in wanted_genes]), key=lambda x: x[1])
        row_indices = [x[1] for x in row_pairs]
        col_indices = [x[1] for x in col_pairs]

        matrix = f["0"]["DATA"]["0"]["matrix"]
        raw = matrix[row_indices, :][:, col_indices]

        restored = np.empty_like(raw)
        inv_col = np.argsort([x[0] for x in col_pairs])
        raw = raw[:, inv_col]
        inv_row_order = np.argsort([x[0] for x in row_pairs])
        restored = raw[inv_row_order, :]

    return pd.DataFrame(restored, index=wanted_sigs, columns=wanted_genes)


def make_event_key(row: pd.Series) -> str:
    parts = [
        str(row["dataset_id"]),
        str(row["cell_line"]),
        str(row["contrast"]),
        str(row["source_accession"]),
        str(row["source_pmid"]),
        str(row["ChemicalID_std"]),
        str(row["standard_inchikey"]),
        str(row["GeneID_std"]),
        str(row["GeneSymbol"]),
        str(row["event_id"]),
    ]
    return "||".join(parts)


def build_cell(cell: str, args: argparse.Namespace, compound: pd.DataFrame, landmark: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sig = load_siginfo_for_cell(cell, time_h=args.time_h, qc_pass_only=not args.include_qc_fail)
    expr = read_gctx_matrix(sig["sig_id"].astype(str).tolist(), landmark["gene_id_str"].tolist())
    sig = sig[sig["sig_id"].isin(expr.index)].copy()
    sig = sig.set_index("sig_id")
    sig.index.name = "sig_id"
    sig = sig.loc[expr.index].reset_index()
    if "sig_id" not in sig.columns and "index" in sig.columns:
        sig = sig.rename(columns={"index": "sig_id"})
    if "sig_id" not in sig.columns:
        sig.insert(0, "sig_id", expr.index.astype(str))
    expr["pert_id"] = sig["pert_id"].astype(str).values
    expr["cmap_name"] = sig["cmap_name"].astype(str).values

    gene_cols = landmark["gene_id_str"].tolist()
    agg = expr.groupby("pert_id", sort=False)[gene_cols].mean()
    long = agg.reset_index().melt(id_vars=["pert_id"], value_vars=gene_cols, var_name="GeneID_std", value_name="zscore_6h")
    long = long[long["zscore_6h"].abs() >= args.z_threshold].copy()
    long["external_direction"] = np.where(long["zscore_6h"] > 0, "up", "down")

    cpd_meta = sig.groupby("pert_id", as_index=False).agg(
        n_signatures=("sig_id", "count"),
        n_hiq=("is_hiq", "sum"),
        pert_idose_examples=("pert_idose", lambda s: "|".join(sorted(pd.Series(s).dropna().astype(str).unique())[:5])),
        ChemicalName=("cmap_name", "first"),
    )
    long = long.merge(cpd_meta, on="pert_id", how="left")
    long = long.merge(compound, left_on="pert_id", right_on="pert_id", how="left")
    long = long.merge(landmark, left_on="GeneID_std", right_on="gene_id_str", how="left")
    long = long[long["canonical_smiles"].notna() & long["gene_sequence"].notna()].copy()

    long = long.reset_index(drop=True)
    long.insert(0, "event_id", np.arange(len(long), dtype=int))
    long["dataset_id"] = f"CMap2020_{cell}_{args.time_h:g}h_L1000_time_shift"
    long["cell_line"] = cell
    long["ChemicalID_std"] = long["pert_id"]
    long["ctd_chemical_id"] = long["pert_id"]
    long["legacy_numeric_chemical_id"] = ""
    long["CasRN"] = ""
    long["smiles"] = long["canonical_smiles"]
    long["GeneSymbol"] = long["gene_symbol"]
    long["logFC"] = long["zscore_6h"]
    long["pvalue"] = np.nan
    long["FDR"] = np.nan
    long["de_significant_fdr_0_05"] = ""
    long["de_strong_fdr_0_05_abs_logfc_0_5"] = True
    long["feature_space"] = "landmark"
    long["in_l1000_978"] = True
    long["gene_mapping_status"] = "mapped_sequence"
    long["assay_type"] = "LINCS/CMap2020 L1000 Level5 z-score"
    long["contrast"] = f"{cell} compound {args.time_h:g}h L1000 Level5 z-score; compound-level mean over signatures"
    long["source_accession"] = "CMap2020_level5_beta_trt_cp"
    long["source_pmid"] = ""
    long["source_title"] = "CMap2020 6h L1000 time-shift audit"
    long["de_method"] = "CMap_Level5_zscore_compound_mean"
    long["de_method_note"] = f"Filtered trt_cp, {cell}, {args.time_h:g}h, qc_pass={not args.include_qc_fail}; label uses zscore threshold {args.z_threshold}."
    long["smiles_source"] = "compoundinfo_beta.canonical_smiles"
    long["compound_mapping_source"] = "pert_id exact match to compoundinfo_beta"
    long["compound_interpretation_note"] = "same-assay L1000-like time-shift source; not cross-platform independent validation"
    long["event_key_v2"] = long.apply(make_event_key, axis=1)
    long["event_key_v2_sha256"] = long["event_key_v2"].apply(sha256_text)

    keep = [
        "event_id",
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "ChemicalID_std",
        "ctd_chemical_id",
        "legacy_numeric_chemical_id",
        "CasRN",
        "smiles",
        "standard_inchikey",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "gene_sequence",
        "logFC",
        "zscore_6h",
        "n_signatures",
        "n_hiq",
        "pert_idose_examples",
        "pvalue",
        "FDR",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "source_title",
        "de_method",
        "de_method_note",
        "feature_space",
        "in_l1000_978",
        "gene_mapping_status",
        "smiles_source",
        "compound_mapping_source",
        "compound_interpretation_note",
        "event_key_v2",
        "event_key_v2_sha256",
    ]
    long = long[keep].copy()

    if args.max_events_per_cell and len(long) > args.max_events_per_cell:
        # deterministic balanced sample for smoke or fast first-pass inference
        up = long[long["external_direction"].eq("up")]
        down = long[long["external_direction"].eq("down")]
        n_each = args.max_events_per_cell // 2
        if args.sample_strategy == "strongest":
            up = up.reindex(up["zscore_6h"].abs().sort_values(ascending=False).index).head(n_each)
            down = down.reindex(down["zscore_6h"].abs().sort_values(ascending=False).index).head(args.max_events_per_cell - len(up))
        elif args.sample_strategy == "random":
            up = up.sample(n=min(n_each, len(up)), random_state=args.seed)
            down = down.sample(n=min(args.max_events_per_cell - len(up), len(down)), random_state=args.seed + 1)
        else:
            raise ValueError(f"Unknown sample strategy: {args.sample_strategy}")
        long = pd.concat([up, down], ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
        long["event_id"] = np.arange(len(long), dtype=int)

    summary = {
        "cell": cell,
        "time_h": args.time_h,
        "qc_pass_only": not args.include_qc_fail,
        "n_signatures": int(len(sig)),
        "n_compounds_raw": int(sig["pert_id"].nunique()),
        "n_events_output": int(len(long)),
        "n_compounds_output": int(long["ChemicalID_std"].nunique()),
        "n_genes_output": int(long["GeneID_std"].nunique()),
        "n_up": int((long["external_direction"] == "up").sum()),
        "n_down": int((long["external_direction"] == "down").sum()),
        "median_abs_zscore_6h": float(long["zscore_6h"].abs().median()) if len(long) else None,
        "max_events_per_cell": args.max_events_per_cell,
        "sample_strategy": args.sample_strategy,
    }
    return long, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", default=TARGET_CELLS)
    parser.add_argument("--time-h", type=float, default=6.0)
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--max-events-per-cell", type=int, default=0)
    parser.add_argument("--sample-strategy", choices=["strongest", "random"], default="strongest")
    parser.add_argument("--include-qc-fail", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-prefix", default="figure6_l1000_like_cmap2020_6h_time_shift_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    landmark = load_landmark_gene_table()
    compound = load_compound_table()

    all_rows = []
    summaries = []
    for cell in args.cells:
        table, summary = build_cell(cell, args, compound, landmark)
        cell_path = OUT_DIR / f"{args.output_prefix}_{cell}.csv"
        table.to_csv(cell_path, index=False)
        summary["output_csv"] = str(cell_path)
        summaries.append(summary)
        all_rows.append(table)

    combined = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    combined_path = OUT_DIR / f"{args.output_prefix}_combined.csv"
    combined.to_csv(combined_path, index=False)

    summary_payload = {
        "script": str(Path(__file__).resolve()),
        "cells": args.cells,
        "time_h": args.time_h,
        "z_threshold": args.z_threshold,
        "max_events_per_cell": args.max_events_per_cell,
        "sample_strategy": args.sample_strategy,
        "combined_csv": str(combined_path),
        "per_cell": summaries,
    }
    summary_path = OUT_DIR / f"{args.output_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    print(json.dumps(summary_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
