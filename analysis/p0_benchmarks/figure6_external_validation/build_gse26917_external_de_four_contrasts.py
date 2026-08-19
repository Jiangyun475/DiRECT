#!/usr/bin/env python3
"""Build exact-cell external-DE tables for GSE26917 MCF7/BaP.

GSE26917 provides LOWESS-normalized natural log-ratios for 24 MCF-7 samples:
G1, S, G2/M, and unsynchronised cells, each with three DMSO controls and three
BaP-treated replicates. This script uses the processed matrix to create
gene-median expression contrasts. It is intended as a reproducible external
DE/rank audit when raw two-color limma processing is not available locally.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
RAW_MATRIX = OUT / "external_de_raw/GSE26917_series_matrix.txt.gz"
GPL_ANNOT = OUT / "external_de_raw/GPL6480.annot.gz"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")

SAMPLE_MANIFEST_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_sample_manifest.csv"
EVENTS_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_events.csv"
RANK_BACKGROUND_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_rank_background.csv"
DIRECT_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_predictable.csv"
NON_L1000_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_non_l1000_de_candidates.csv"
QC_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_qc.json"

CONTRASTS = [
    {
        "contrast_id": "G1",
        "dataset_id": "GSE26917_MCF7_BaP_G1",
        "phase": "G1",
        "control": ["GSM662816", "GSM662817", "GSM662818"],
        "treated": ["GSM662819", "GSM662820", "GSM662821"],
        "contrast": "G1-synchronised MCF7 BaP 2.5uM 12h vs DMSO 12h",
    },
    {
        "contrast_id": "S",
        "dataset_id": "GSE26917_MCF7_BaP_S",
        "phase": "S",
        "control": ["GSM662822", "GSM662823", "GSM662824"],
        "treated": ["GSM662825", "GSM662826", "GSM662827"],
        "contrast": "S-phase MCF7 BaP 2.5uM 12h vs DMSO 12h",
    },
    {
        "contrast_id": "G2M",
        "dataset_id": "GSE26917_MCF7_BaP_G2M",
        "phase": "G2/M",
        "control": ["GSM662828", "GSM662829", "GSM662830"],
        "treated": ["GSM662831", "GSM662832", "GSM662833"],
        "contrast": "G2/M-synchronised MCF7 BaP 2.5uM 12h vs DMSO 12h",
    },
    {
        "contrast_id": "unsynchronised",
        "dataset_id": "GSE26917_MCF7_BaP_unsynchronised",
        "phase": "Unsynchronised",
        "control": ["GSM662834", "GSM662835", "GSM662836"],
        "treated": ["GSM662837", "GSM662838", "GSM662839"],
        "contrast": "unsynchronised MCF7 BaP 2.5uM 12h vs DMSO 12h",
    },
]


def read_series_matrix(path: Path) -> pd.DataFrame:
    rows: list[str] = []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line == "!series_matrix_table_begin":
                in_table = True
                continue
            if line == "!series_matrix_table_end":
                break
            if in_table:
                rows.append(line)
    return pd.read_csv(io.StringIO("\n".join(rows)), sep="\t")


def read_gpl_annotation(path: Path) -> pd.DataFrame:
    rows: list[str] = []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line == "!platform_table_begin":
                in_table = True
                continue
            if line == "!platform_table_end":
                break
            if in_table:
                rows.append(line)
    annot = pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", dtype=str).fillna("")
    keep = ["ID", "Gene symbol", "Gene ID", "Gene title", "GenBank Accession", "Platform_SEQUENCE"]
    return annot[keep].copy()


def build_sample_manifest() -> pd.DataFrame:
    rows = []
    for spec in CONTRASTS:
        for treatment, samples in (("DMSO", spec["control"]), ("BaP", spec["treated"])):
            for replicate, sample in enumerate(samples, start=1):
                rows.append(
                    {
                        "dataset_id": spec["dataset_id"],
                        "contrast_id": spec["contrast_id"],
                        "geo_accession": sample,
                        "cell_line": "MCF7",
                        "geo_cell_line_label": "MCF-7",
                        "phase": spec["phase"],
                        "treatment": treatment,
                        "time": "12 h",
                        "dose": "2.5 uM BaP" if treatment == "BaP" else "DMSO vehicle",
                        "biological_replicate": replicate,
                    }
                )
    return pd.DataFrame(rows)


def get_compound_mapping() -> dict[str, str]:
    compounds = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    fields = compounds["cmap_name"].str.lower() + " " + compounds["compound_aliases"].str.lower()
    mask = fields.str.contains("benzo\\(a\\)pyrene|benzo a pyrene|benzopyrene", regex=True)
    hit = compounds[mask & compounds["canonical_smiles"].ne("")].head(1)
    if hit.empty:
        raise ValueError("Could not resolve benzo(a)pyrene in compoundinfo_beta.txt")
    row = hit.iloc[0]
    return {
        "ChemicalName": "Benzo(a)pyrene",
        "ChemicalID_std": row.get("pert_id", ""),
        "smiles": row["canonical_smiles"],
        "standard_inchikey": row.get("inchi_key", ""),
    }


def first_nonempty(values: pd.Series) -> str:
    for value in values.astype(str):
        value = value.strip()
        if value and value.lower() != "nan":
            return value
    return ""


def build_gene_level_matrix(matrix: pd.DataFrame, annot: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_cols = [c for c in matrix.columns if c.startswith("GSM")]
    df = matrix.merge(annot, left_on="ID_REF", right_on="ID", how="left")
    for col in sample_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["Gene symbol"].astype(str).ne("")].copy()
    df["GeneSymbol"] = df["Gene symbol"].astype(str).str.split(" /// ").str[0].str.strip()
    df = df[df["GeneSymbol"].ne("") & df["GeneSymbol"].str.lower().ne("nan")].copy()

    expr = df.groupby("GeneSymbol", sort=True)[sample_cols].median(numeric_only=True)
    meta = (
        df.groupby("GeneSymbol", sort=True)
        .agg(
            n_probes=("ID_REF", "nunique"),
            example_probe_id=("ID_REF", first_nonempty),
            platform_gene_id=("Gene ID", first_nonempty),
            gene_title=("Gene title", first_nonempty),
            genbank_accession=("GenBank Accession", first_nonempty),
        )
        .reset_index()
    )
    return expr, meta


def compute_contrast(expr: pd.DataFrame, meta: pd.DataFrame, spec: dict[str, object]) -> pd.DataFrame:
    control = list(spec["control"])
    treated = list(spec["treated"])
    control_values = expr[control].to_numpy(dtype=float)
    treated_values = expr[treated].to_numpy(dtype=float)
    finite = np.isfinite(control_values).all(axis=1) & np.isfinite(treated_values).all(axis=1)

    genes = expr.index.to_numpy()[finite]
    control_values = control_values[finite]
    treated_values = treated_values[finite]

    mean_control = control_values.mean(axis=1)
    mean_treated = treated_values.mean(axis=1)
    logfc = (mean_treated - mean_control) / np.log(2.0)
    control_var = control_values.var(axis=1, ddof=1)
    treated_var = treated_values.var(axis=1, ddof=1)
    pooled_var = ((control_values.shape[1] - 1) * control_var + (treated_values.shape[1] - 1) * treated_var) / (
        control_values.shape[1] + treated_values.shape[1] - 2
    )
    se = np.sqrt(pooled_var * (1 / control_values.shape[1] + 1 / treated_values.shape[1])) / np.log(2.0)
    t_stat = np.divide(logfc, se, out=np.zeros_like(logfc), where=se > 0)
    df_residual = control_values.shape[1] + treated_values.shape[1] - 2
    pvalue = 2.0 * stats.t.sf(np.abs(t_stat), df=df_residual)
    pvalue = np.where(np.isfinite(pvalue), pvalue, 1.0)
    fdr = multipletests(pvalue, method="fdr_bh")[1]

    out = pd.DataFrame(
        {
            "GeneSymbol": genes,
            "dataset_id": spec["dataset_id"],
            "contrast_id": spec["contrast_id"],
            "cell_line": "MCF7",
            "geo_cell_line_label": "MCF-7",
            "ChemicalName": "Benzo(a)pyrene",
            "phase": spec["phase"],
            "logFC": logfc,
            "t_stat": t_stat,
            "pvalue": pvalue,
            "FDR": fdr,
            "external_direction": np.where(logfc >= 0, "up", "down"),
            "mean_control_logratio": mean_control,
            "mean_treated_logratio": mean_treated,
            "n_control": control_values.shape[1],
            "n_treated": treated_values.shape[1],
            "control_samples": "|".join(control),
            "treated_samples": "|".join(treated),
            "assay_type": "Agilent two-color microarray LOWESS-normalized natural log-ratio",
            "contrast": spec["contrast"],
            "source_accession": "GSE26917",
            "source_pmid": "21714911",
            "de_method": "processed_matrix_gene_median_pooled_ttest_bh",
            "de_significant_fdr_0_05": fdr < 0.05,
            "de_strong_fdr_0_05_abs_logfc_0_5": (fdr < 0.05) & (np.abs(logfc) >= 0.5),
            "rank_score_abs_t": np.abs(t_stat),
        }
    )
    out["rank_abs_t_within_contrast"] = out["rank_score_abs_t"].rank(method="first", ascending=False).astype(int)
    out["rank_pvalue_within_contrast"] = out["pvalue"].rank(method="first", ascending=True).astype(int)
    out = out.merge(meta, on="GeneSymbol", how="left")
    return out


def add_direct_mapping(events: pd.DataFrame) -> pd.DataFrame:
    gene_info = pd.read_csv(GENE_INFO, dtype=str).rename(
        columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol_l1000"}
    )
    gene_info["GeneSymbol_norm"] = gene_info["GeneSymbol_l1000"].astype(str).str.upper()
    with GENE_SEQUENCES.open("r", encoding="utf-8") as handle:
        seqs = {str(k): str(v) for k, v in json.load(handle).items()}

    mapped = events.copy()
    mapped["GeneSymbol_norm"] = mapped["GeneSymbol"].astype(str).str.upper()
    mapped = mapped.merge(
        gene_info[
            [
                "GeneID_std",
                "GeneSymbol_norm",
                "gene_title",
                "gene_type",
                "feature_space",
                "has_sequence",
                "sequence_length",
            ]
        ].rename(columns={"gene_title": "l1000_gene_title"}),
        on="GeneSymbol_norm",
        how="left",
    )
    mapped["gene_sequence"] = mapped["GeneID_std"].map(seqs)
    mapped["feature_space"] = mapped["feature_space"].fillna("not_in_l1000_978")
    mapped["in_l1000_978"] = mapped["feature_space"].eq("landmark")
    mapped["has_gene_sequence"] = mapped["gene_sequence"].notna()
    mapped["gene_mapping_status"] = np.where(mapped["has_gene_sequence"], "mapped_sequence", "unmapped")
    return mapped


def main() -> None:
    matrix = read_series_matrix(RAW_MATRIX)
    annot = read_gpl_annotation(GPL_ANNOT)
    manifest = build_sample_manifest()
    manifest.to_csv(SAMPLE_MANIFEST_OUT, index=False)

    expected_samples = sorted({sample for spec in CONTRASTS for sample in list(spec["control"]) + list(spec["treated"])})
    missing = [sample for sample in expected_samples if sample not in matrix.columns]
    if missing:
        raise ValueError(f"Missing GSE26917 samples in series matrix: {missing}")

    expr, meta = build_gene_level_matrix(matrix, annot)
    frames = [compute_contrast(expr, meta, spec) for spec in CONTRASTS]
    events = pd.concat(frames, ignore_index=True)
    compound = get_compound_mapping()
    for key, value in compound.items():
        events[key] = value
    events["event_id"] = np.arange(len(events), dtype=int)

    events = add_direct_mapping(events)
    events.to_csv(EVENTS_OUT, index=False)

    rank_cols = [
        "event_id",
        "dataset_id",
        "contrast_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "logFC",
        "t_stat",
        "pvalue",
        "FDR",
        "external_direction",
        "rank_abs_t_within_contrast",
        "rank_pvalue_within_contrast",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "in_l1000_978",
        "has_gene_sequence",
        "n_probes",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
    ]
    events[rank_cols].to_csv(RANK_BACKGROUND_OUT, index=False)

    direct = events[events["has_gene_sequence"]].copy().reset_index(drop=True)
    direct["event_id"] = np.arange(len(direct), dtype=int)
    direct_cols = [
        "event_id",
        "dataset_id",
        "contrast_id",
        "cell_line",
        "ChemicalName",
        "ChemicalID_std",
        "smiles",
        "standard_inchikey",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "gene_sequence",
        "logFC",
        "t_stat",
        "pvalue",
        "FDR",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "rank_abs_t_within_contrast",
        "rank_pvalue_within_contrast",
        "mean_control_logratio",
        "mean_treated_logratio",
        "n_control",
        "n_treated",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "feature_space",
        "in_l1000_978",
        "gene_mapping_status",
    ]
    direct[direct_cols].to_csv(DIRECT_OUT, index=False)

    non_l1000 = events[
        events["de_strong_fdr_0_05_abs_logfc_0_5"] & ~events["has_gene_sequence"]
    ].copy()
    non_l1000 = non_l1000.sort_values(["contrast_id", "FDR", "rank_abs_t_within_contrast"])
    non_l1000[
        [
            "dataset_id",
            "contrast_id",
            "cell_line",
            "ChemicalName",
            "GeneSymbol",
            "platform_gene_id",
            "logFC",
            "t_stat",
            "pvalue",
            "FDR",
            "external_direction",
            "rank_abs_t_within_contrast",
            "n_probes",
            "gene_title",
            "contrast",
            "source_accession",
            "source_pmid",
            "feature_space",
            "gene_mapping_status",
        ]
    ].to_csv(NON_L1000_OUT, index=False)

    by_contrast = []
    for contrast_id, frame in events.groupby("contrast_id", sort=False):
        direct_frame = direct[direct["contrast_id"].eq(contrast_id)]
        by_contrast.append(
            {
                "contrast_id": contrast_id,
                "n_measured_genes": int(frame.shape[0]),
                "n_fdr_lt_0_05": int(frame["de_significant_fdr_0_05"].sum()),
                "n_fdr_lt_0_05_abs_logfc_ge_0_5": int(frame["de_strong_fdr_0_05_abs_logfc_0_5"].sum()),
                "n_direct_predictable": int(direct_frame.shape[0]),
                "n_direct_fdr_lt_0_05": int(direct_frame["de_significant_fdr_0_05"].sum()),
                "n_direct_fdr_lt_0_05_abs_logfc_ge_0_5": int(
                    direct_frame["de_strong_fdr_0_05_abs_logfc_0_5"].sum()
                ),
                "direction_counts_all": frame["external_direction"].value_counts().to_dict(),
                "direction_counts_direct": direct_frame["external_direction"].value_counts().to_dict(),
            }
        )

    qc = {
        "inputs": {
            "series_matrix": str(RAW_MATRIX),
            "platform_annotation": str(GPL_ANNOT),
            "gene_info": str(GENE_INFO),
            "gene_sequences": str(GENE_SEQUENCES),
        },
        "method_note": (
            "Processed-matrix gene-median pooled t-test with BH FDR. "
            "This is an exact-cell external DE/rank audit from the GEO series matrix; "
            "raw two-color limma/eBayes remains the preferred manuscript-final replication if R/raw data are available."
        ),
        "n_probe_rows": int(matrix.shape[0]),
        "n_platform_annotation_rows": int(annot.shape[0]),
        "n_gene_median_rows": int(expr.shape[0]),
        "n_events_all_contrasts": int(events.shape[0]),
        "n_direct_predictable_events": int(direct.shape[0]),
        "n_non_l1000_strong_de_unmapped": int(non_l1000.shape[0]),
        "by_contrast": by_contrast,
        "outputs": {
            "sample_manifest": str(SAMPLE_MANIFEST_OUT),
            "events": str(EVENTS_OUT),
            "rank_background": str(RANK_BACKGROUND_OUT),
            "direct_predictable": str(DIRECT_OUT),
            "non_l1000_de_candidates": str(NON_L1000_OUT),
        },
    }
    QC_OUT.write_text(json.dumps(qc, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(qc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
