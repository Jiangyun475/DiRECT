#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build decontaminated Phase I MCF7 24h L1000-like inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
PHASE1 = Path("/home/data/jiangyun/data/lincs2020/1Phase")
LINCS_ALL = Path("/home/data/jiangyun/data/lincs2020/all_data")
CGI_OUTPUTS = Path("/home/data/jiangyun/cgi_data_pipeline/outputs")

PHASE1_SIGINFO = PHASE1 / "GSE92742_Broad_LINCS_sig_info.txt"
PHASE1_PERTINFO = PHASE1 / "GSE92742_Broad_LINCS_pert_info.txt"
PHASE1_GCTX = PHASE1 / "GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx"
CURRENT_FILTERED_SIGINFO = CGI_OUTPUTS / "filtered/filtered_siginfo.csv"
CURRENT_MCF7_SELECTED = CGI_OUTPUTS / "datasets_classification_test_recommended/MCF7/dataset.csv"
GENEINFO = LINCS_ALL / "geneinfo_beta.txt"
GENE_SEQUENCE_JSON = CGI_OUTPUTS / "gene_data/gene_sequences.json"

BRD_CORE_RE = re.compile(r"^(BRD-[A-Z]\d{8})")


def pert_core(x: object) -> str:
    s = str(x)
    m = BRD_CORE_RE.match(s)
    return m.group(1) if m else s


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def load_landmark_gene_table() -> pd.DataFrame:
    with GENE_SEQUENCE_JSON.open() as f:
        seq_map = json.load(f)
    geneinfo = pd.read_csv(GENEINFO, sep="\t", low_memory=False)
    landmark = geneinfo[geneinfo["feature_space"].astype(str).eq("landmark")].copy()
    landmark["gene_id_str"] = landmark["gene_id"].astype(str)
    landmark["gene_sequence"] = landmark["gene_id_str"].map(seq_map)
    landmark = landmark[landmark["gene_sequence"].notna()].copy()
    return landmark[["gene_id", "gene_id_str", "gene_symbol", "gene_sequence"]]


def load_phase1_compound_table() -> pd.DataFrame:
    pert = pd.read_csv(PHASE1_PERTINFO, sep="\t", low_memory=False)
    pert = pert[pert["pert_type"].eq("trt_cp")].copy()
    pert["canonical_smiles"] = pert["canonical_smiles"].replace("-666", np.nan)
    pert["standard_inchikey"] = pert["inchi_key"].replace("-666", "")
    pert = pert[pert["canonical_smiles"].notna()].copy()
    return pert[["pert_id", "pert_iname", "canonical_smiles", "standard_inchikey"]].drop_duplicates("pert_id")


def read_gctx_matrix(sig_ids: list[str], gene_ids: list[str]) -> pd.DataFrame:
    with h5py.File(PHASE1_GCTX, "r") as f:
        sig_meta = f["0"]["META"]["COL"]
        gene_meta = f["0"]["META"]["ROW"]
        all_sigs = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in sig_meta["id"][:]]
        all_genes = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in gene_meta["id"][:]]
        sig_to_idx = {sid: i for i, sid in enumerate(all_sigs)}
        gene_to_idx = {gid: i for i, gid in enumerate(all_genes)}
        wanted_sigs = [sid for sid in sig_ids if sid in sig_to_idx]
        wanted_genes = [gid for gid in gene_ids if gid in gene_to_idx]
        row_pairs = sorted(enumerate([sig_to_idx[s] for s in wanted_sigs]), key=lambda x: x[1])
        col_pairs = sorted(enumerate([gene_to_idx[g] for g in wanted_genes]), key=lambda x: x[1])
        raw = f["0"]["DATA"]["0"]["matrix"][[x[1] for x in row_pairs], :][:, [x[1] for x in col_pairs]]
        raw = raw[:, np.argsort([x[0] for x in col_pairs])]
        raw = raw[np.argsort([x[0] for x in row_pairs]), :]
    return pd.DataFrame(raw, index=wanted_sigs, columns=wanted_genes)


def make_event_key(row: pd.Series) -> str:
    return "||".join(
        [
            str(row["dataset_id"]),
            str(row["cell_line"]),
            str(row["contrast"]),
            str(row["source_accession"]),
            str(row["ChemicalID_std"]),
            str(row["standard_inchikey"]),
            str(row["GeneID_std"]),
            str(row["GeneSymbol"]),
            str(row["event_id"]),
        ]
    )


def build(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    landmark = load_landmark_gene_table()
    compound = load_phase1_compound_table()

    current_sig_ids = set(pd.read_csv(CURRENT_FILTERED_SIGINFO, usecols=["sig_id"])["sig_id"].astype(str))
    selected = pd.read_csv(CURRENT_MCF7_SELECTED, usecols=["compound_id"])
    selected_cores = set(selected["compound_id"].map(pert_core))

    sig = pd.read_csv(PHASE1_SIGINFO, sep="\t", low_memory=False)
    sig["pert_core"] = sig["pert_id"].map(pert_core)
    sig = sig[
        sig["cell_id"].eq("MCF7")
        & sig["pert_type"].eq("trt_cp")
        & pd.to_numeric(sig["pert_time"], errors="coerce").eq(24)
        & ~sig["sig_id"].astype(str).isin(current_sig_ids)
        & ~sig["pert_core"].isin(selected_cores)
    ].copy()
    sig = sig.merge(compound, on="pert_id", how="inner", suffixes=("_sig", "_pert"))
    sig = sig.drop_duplicates("sig_id").reset_index(drop=True)

    expr = read_gctx_matrix(sig["sig_id"].astype(str).tolist(), landmark["gene_id_str"].tolist())
    sig = sig[sig["sig_id"].isin(expr.index)].set_index("sig_id")
    sig.index.name = "sig_id"
    sig = sig.loc[expr.index].reset_index()
    if "sig_id" not in sig.columns and "index" in sig.columns:
        sig = sig.rename(columns={"index": "sig_id"})
    if "sig_id" not in sig.columns:
        sig.insert(0, "sig_id", expr.index.astype(str))
    expr["pert_id"] = sig["pert_id"].astype(str).values

    gene_cols = landmark["gene_id_str"].tolist()
    agg = expr.groupby("pert_id", sort=False)[gene_cols].mean()
    long = agg.reset_index().melt(id_vars=["pert_id"], value_vars=gene_cols, var_name="GeneID_std", value_name="zscore_phase1_24h")
    long = long[long["zscore_phase1_24h"].abs() >= args.z_threshold].copy()
    long["external_direction"] = np.where(long["zscore_phase1_24h"] > 0, "up", "down")

    cpd_meta = sig.groupby("pert_id", as_index=False).agg(
        n_signatures=("sig_id", "count"),
        pert_idose_examples=("pert_idose", lambda s: "|".join(sorted(pd.Series(s).dropna().astype(str).unique())[:5])),
        ChemicalName=("pert_iname_pert", "first"),
        smiles=("canonical_smiles", "first"),
        standard_inchikey=("standard_inchikey", "first"),
    )
    long = long.merge(cpd_meta, on="pert_id", how="left")
    long = long.merge(landmark, left_on="GeneID_std", right_on="gene_id_str", how="left")
    long = long[long["smiles"].notna() & long["gene_sequence"].notna()].copy()
    long = long.reset_index(drop=True)
    long.insert(0, "event_id", np.arange(len(long), dtype=int))

    long["dataset_id"] = "Phase1_MCF7_24h_decontam_L1000"
    long["cell_line"] = "MCF7"
    long["ChemicalID_std"] = long["pert_id"]
    long["ctd_chemical_id"] = long["pert_id"]
    long["legacy_numeric_chemical_id"] = ""
    long["CasRN"] = ""
    long["GeneSymbol"] = long["gene_symbol"]
    long["logFC"] = long["zscore_phase1_24h"]
    long["pvalue"] = np.nan
    long["FDR"] = np.nan
    long["de_significant_fdr_0_05"] = ""
    long["de_strong_fdr_0_05_abs_logfc_0_5"] = True
    long["feature_space"] = "landmark"
    long["in_l1000_978"] = True
    long["gene_mapping_status"] = "mapped_sequence"
    long["assay_type"] = "LINCS Phase I L1000 Level5 z-score"
    long["contrast"] = "MCF7 compound 24h Phase I Level5 z-score; decontaminated by sig_id and same-cell selected compound BRD core"
    long["source_accession"] = "GSE92742"
    long["source_pmid"] = ""
    long["source_title"] = "LINCS Phase I MCF7 24h decontaminated L1000-like audit"
    long["de_method"] = "Phase1_Level5_zscore_compound_mean"
    long["de_method_note"] = f"Excluded sig_id in current filtered_siginfo and compound BRD cores in current MCF7 recommended dataset; label uses |z|>={args.z_threshold}."
    long["smiles_source"] = "GSE92742_Broad_LINCS_pert_info.canonical_smiles"
    long["compound_mapping_source"] = "Phase I pert_id exact match"
    long["compound_interpretation_note"] = "same-assay legacy LINCS source audit; not cross-platform independent validation"

    if args.max_events and len(long) > args.max_events:
        up = long[long["external_direction"].eq("up")]
        down = long[long["external_direction"].eq("down")]
        n_each = args.max_events // 2
        up = up.sample(n=min(n_each, len(up)), random_state=args.seed)
        down = down.sample(n=min(args.max_events - len(up), len(down)), random_state=args.seed + 1)
        long = pd.concat([up, down], ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
        long["event_id"] = np.arange(len(long), dtype=int)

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
        "zscore_phase1_24h",
        "n_signatures",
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

    summary = {
        "n_decontaminated_signatures_with_smiles": int(len(sig)),
        "n_decontaminated_compounds_with_smiles": int(sig["pert_id"].nunique()),
        "n_events_output": int(len(long)),
        "n_compounds_output": int(long["ChemicalID_std"].nunique()),
        "n_genes_output": int(long["GeneID_std"].nunique()),
        "n_up": int((long["external_direction"] == "up").sum()),
        "n_down": int((long["external_direction"] == "down").sum()),
        "median_abs_zscore": float(long["zscore_phase1_24h"].abs().median()) if len(long) else None,
        "max_events": args.max_events,
    }
    return long, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--max-events", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-prefix", default="figure6_l1000_like_phase1_mcf7_24h_decontam_random1k_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table, summary = build(args)
    out_csv = OUT_DIR / f"{args.output_prefix}.csv"
    table.to_csv(out_csv, index=False)
    summary["output_csv"] = str(out_csv)
    summary_path = OUT_DIR / f"{args.output_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
