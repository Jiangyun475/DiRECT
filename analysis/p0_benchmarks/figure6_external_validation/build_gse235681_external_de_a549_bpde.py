#!/usr/bin/env python3
"""Build exact-cell external-DE tables for GSE235681 A549/BPDE.

GSE235681 is an independent RNA-seq experiment comparing A549 cells treated
with 5 uM BPDE for 6 h against untreated A549 controls, with three replicates
per arm. The GEO supplementary files provide Salmon transcript quantification
against GENCODE v36. This script collapses transcript-level NumReads/TPM to
gene symbols, computes dependency-light pilot DE statistics, and exports the
DIRECT-compatible external validation table.

Important interpretation boundary: BPDE is a reactive benzo(a)pyrene-derived
metabolite, not the parent benzo(a)pyrene compound. Manuscript text should keep
that distinction explicit.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
RAW = OUT / "external_de_raw"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")
CHEM_PRIORITY = OUT / "figure6_environmental_ctd_priority_chemicals.csv"

SAMPLE_MANIFEST_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_sample_manifest.csv"
GENE_COUNTS_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_gene_counts.csv"
GENE_TPM_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_gene_tpm.csv"
EVENTS_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_events.csv"
RANK_BACKGROUND_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_rank_background.csv"
DIRECT_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_predictable.csv"
NON_L1000_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_non_l1000_de_candidates.csv"
QC_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_qc.json"

DATASET_ID = "GSE235681_A549_BPDE"
CONTRAST = "A549 BPDE 5uM 6h vs untreated 6h"
SOURCE_PMID = "38167611"
SOURCE_TITLE = "Comparative analysis of the transcriptional response to bulky DNA damages"

SAMPLES = [
    {
        "geo_accession": "GSM7507613",
        "sample_label": "A549_BPDE_rep1",
        "filename": "GSM7507613_A549BPD1_S19_R1_001.fastq_quant.sf.gz",
        "treatment": "BPDE",
        "condition": "treated",
        "replicate": 1,
    },
    {
        "geo_accession": "GSM7507614",
        "sample_label": "A549_BPDE_rep2",
        "filename": "GSM7507614_A549BPD2_S20_R1_001.fastq_quant.sf.gz",
        "treatment": "BPDE",
        "condition": "treated",
        "replicate": 2,
    },
    {
        "geo_accession": "GSM7507615",
        "sample_label": "A549_BPDE_rep3",
        "filename": "GSM7507615_A549BPD3_S21_R1_001.fastq_quant.sf.gz",
        "treatment": "BPDE",
        "condition": "treated",
        "replicate": 3,
    },
    {
        "geo_accession": "GSM7507619",
        "sample_label": "A549_control_rep1",
        "filename": "GSM7507619_A549cont1_S22_R1_001.fastq_quant.sf.gz",
        "treatment": "untreated",
        "condition": "control",
        "replicate": 1,
    },
    {
        "geo_accession": "GSM7507620",
        "sample_label": "A549_control_rep2",
        "filename": "GSM7507620_A549cont2_S23_R1_001.fastq_quant.sf.gz",
        "treatment": "untreated",
        "condition": "control",
        "replicate": 2,
    },
    {
        "geo_accession": "GSM7507621",
        "sample_label": "A549_control_rep3",
        "filename": "GSM7507621_A549cont3_S24_R1_001.fastq_quant.sf.gz",
        "treatment": "untreated",
        "condition": "control",
        "replicate": 3,
    },
]


def build_sample_manifest() -> pd.DataFrame:
    rows = []
    for sample in SAMPLES:
        rows.append(
            {
                "dataset_id": DATASET_ID,
                "geo_accession": sample["geo_accession"],
                "sample_label": sample["sample_label"],
                "cell_line": "A549",
                "geo_cell_line_label": "A549",
                "condition": sample["condition"],
                "treatment": sample["treatment"],
                "dose": "5 uM BPDE" if sample["condition"] == "treated" else "untreated",
                "time": "6 h",
                "biological_replicate": sample["replicate"],
                "local_quant_file": str(RAW / sample["filename"]),
            }
        )
    return pd.DataFrame(rows)


def read_quant(sample: dict[str, object]) -> pd.DataFrame:
    path = RAW / str(sample["filename"])
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t", compression="gzip")
    missing = [c for c in ["Name", "Length", "EffectiveLength", "TPM", "NumReads"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing Salmon columns in {path}: {missing}")

    parts = df["Name"].astype(str).str.split("|", expand=True)
    df["transcript_id"] = parts[0].fillna("")
    df["ensembl_gene_id"] = parts[1].fillna("").str.replace(r"\.\d+$", "", regex=True)
    df["GeneSymbol"] = parts[5].fillna("").str.strip()
    df["gene_biotype"] = parts[7].fillna("").str.strip()
    df["sample_label"] = str(sample["sample_label"])
    df["NumReads"] = pd.to_numeric(df["NumReads"], errors="coerce").fillna(0.0)
    df["TPM"] = pd.to_numeric(df["TPM"], errors="coerce").fillna(0.0)
    df["Length"] = pd.to_numeric(df["Length"], errors="coerce")
    df = df[df["GeneSymbol"].ne("") & df["GeneSymbol"].str.lower().ne("nan")].copy()
    return df


def build_gene_matrices() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = [read_quant(sample) for sample in SAMPLES]
    tx = pd.concat(frames, ignore_index=True)

    grouped = (
        tx.groupby(["GeneSymbol", "ensembl_gene_id", "gene_biotype", "sample_label"], dropna=False)
        .agg(NumReads=("NumReads", "sum"), TPM=("TPM", "sum"), n_transcripts=("transcript_id", "nunique"))
        .reset_index()
    )
    # Collapse rare duplicated symbols across Ensembl IDs by keeping summed expression
    # and preserving a representative Ensembl ID/biotype for provenance.
    meta = (
        grouped.groupby("GeneSymbol", sort=True)
        .agg(
            ensembl_gene_id=("ensembl_gene_id", lambda s: "|".join(sorted({x for x in s.astype(str) if x})[:5])),
            gene_biotype=("gene_biotype", lambda s: "|".join(sorted({x for x in s.astype(str) if x})[:5])),
            n_transcripts=("n_transcripts", "max"),
        )
        .reset_index()
    )

    counts = grouped.pivot_table(index="GeneSymbol", columns="sample_label", values="NumReads", aggfunc="sum").fillna(0.0)
    tpm = grouped.pivot_table(index="GeneSymbol", columns="sample_label", values="TPM", aggfunc="sum").fillna(0.0)
    sample_order = [str(s["sample_label"]) for s in SAMPLES]
    counts = counts.reindex(columns=sample_order).fillna(0.0).sort_index()
    tpm = tpm.reindex(columns=sample_order).fillna(0.0).sort_index()
    return counts, tpm, meta


def median_ratio_size_factors(counts: pd.DataFrame) -> pd.Series:
    arr = counts.astype(float).to_numpy()
    positive = np.all(arr > 0, axis=1)
    if positive.sum() < 100:
        arr_for_geo = arr + 1.0
        positive = np.all(arr_for_geo > 0, axis=1)
    else:
        arr_for_geo = arr
    geo = np.exp(np.mean(np.log(arr_for_geo[positive]), axis=1))
    ratios = arr[positive] / geo[:, None]
    factors = np.median(ratios, axis=0)
    factors = np.where((factors <= 0) | ~np.isfinite(factors), 1.0, factors)
    return pd.Series(factors, index=counts.columns)


def get_compound_mapping() -> dict[str, str]:
    priority = pd.read_csv(CHEM_PRIORITY, dtype=str).fillna("")
    hit = priority[priority["ChemicalName"].str.lower().eq("benzo(a)pyrene diolepoxide i")].head(1)
    if hit.empty:
        raise ValueError("Could not resolve BPDE in figure6_environmental_ctd_priority_chemicals.csv")
    row = hit.iloc[0]
    legacy_id = row.get("ChemicalID_std", "")
    return {
        "ChemicalName": "Benzo(a)pyrene diolepoxide I (BPDE)",
        "ChemicalID_std": "C072019",
        "ctd_chemical_id": "C072019",
        "legacy_numeric_chemical_id": legacy_id,
        "CasRN": row.get("CasRN", ""),
        "smiles": row.get("smiles", ""),
        "standard_inchikey": row.get("standard_inchikey", ""),
        "smiles_source": "figure6_environmental_ctd_priority_chemicals.csv legacy/local split structure field",
        "compound_mapping_source": (
            "CTD ChemicalID corrected to C072019 from full CTD structure QC; "
            "SMILES/InChIKey retained from figure6_environmental_ctd_priority_chemicals.csv"
        ),
        "compound_interpretation_note": "BPDE is a benzo(a)pyrene-derived reactive metabolite; do not label it as parent benzo(a)pyrene.",
    }


def compute_de(counts: pd.DataFrame, tpm: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    control_cols = [str(s["sample_label"]) for s in SAMPLES if s["condition"] == "control"]
    treated_cols = [str(s["sample_label"]) for s in SAMPLES if s["condition"] == "treated"]

    total_counts = counts.sum(axis=1)
    expressed_samples = (counts > 0).sum(axis=1)
    measured = (total_counts >= 10) & (expressed_samples >= 2)
    counts_f = counts.loc[measured].copy()
    tpm_f = tpm.loc[measured].copy()

    size_factors = median_ratio_size_factors(counts_f)
    norm = counts_f.div(size_factors, axis=1)
    log_norm = np.log2(norm + 1.0)

    control_values = log_norm[control_cols].to_numpy(dtype=float)
    treated_values = log_norm[treated_cols].to_numpy(dtype=float)
    t_stats = []
    pvalues = []
    for i in range(log_norm.shape[0]):
        res = stats.ttest_ind(treated_values[i], control_values[i], equal_var=False)
        t = float(res.statistic) if math.isfinite(float(res.statistic)) else 0.0
        p = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
        t_stats.append(t)
        pvalues.append(p)
    fdr = multipletests(np.array(pvalues), method="fdr_bh")[1]

    out = pd.DataFrame(
        {
            "GeneSymbol": counts_f.index,
            "dataset_id": DATASET_ID,
            "cell_line": "A549",
            "geo_cell_line_label": "A549",
            "logFC": np.log2((norm[treated_cols].mean(axis=1) + 1.0) / (norm[control_cols].mean(axis=1) + 1.0)).to_numpy(),
            "t_stat": np.array(t_stats),
            "pvalue": np.array(pvalues),
            "FDR": fdr,
            "external_direction": np.where(
                np.log2((norm[treated_cols].mean(axis=1) + 1.0) / (norm[control_cols].mean(axis=1) + 1.0)).to_numpy()
                >= 0,
                "up",
                "down",
            ),
            "mean_control_norm_count": norm[control_cols].mean(axis=1).to_numpy(),
            "mean_treated_norm_count": norm[treated_cols].mean(axis=1).to_numpy(),
            "mean_control_tpm": tpm_f[control_cols].mean(axis=1).to_numpy(),
            "mean_treated_tpm": tpm_f[treated_cols].mean(axis=1).to_numpy(),
            "total_counts": counts_f.sum(axis=1).to_numpy(),
            "n_expressed_samples": (counts_f > 0).sum(axis=1).to_numpy(),
            "n_control": len(control_cols),
            "n_treated": len(treated_cols),
            "control_samples": "|".join(control_cols),
            "treated_samples": "|".join(treated_cols),
            "assay_type": "RNA-seq Salmon transcript quantification collapsed to gene-level NumReads",
            "contrast": CONTRAST,
            "source_accession": "GSE235681",
            "source_pmid": SOURCE_PMID,
            "source_title": SOURCE_TITLE,
            "de_method": "pilot_salmon_gene_numreads_median_ratio_log2_welch_ttest_bh",
            "de_method_note": "Pilot audit from Salmon NumReads; manuscript-final labels should be regenerated with tximport plus DESeq2/edgeR if available.",
            "rank_score_abs_t": np.abs(np.array(t_stats)),
        }
    )
    out["de_significant_fdr_0_05"] = out["FDR"] < 0.05
    out["de_strong_fdr_0_05_abs_logfc_0_5"] = (out["FDR"] < 0.05) & (out["logFC"].abs() >= 0.5)
    out["rank_abs_t_within_contrast"] = out["rank_score_abs_t"].rank(method="first", ascending=False).astype(int)
    out["rank_pvalue_within_contrast"] = out["pvalue"].rank(method="first", ascending=True).astype(int)
    out = out.merge(meta, on="GeneSymbol", how="left")
    compound = get_compound_mapping()
    for key, value in compound.items():
        out[key] = value
    out["event_id"] = np.arange(len(out), dtype=int)
    return out.sort_values("rank_abs_t_within_contrast").reset_index(drop=True)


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
    manifest = build_sample_manifest()
    manifest.to_csv(SAMPLE_MANIFEST_OUT, index=False)

    counts, tpm, meta = build_gene_matrices()
    counts.to_csv(GENE_COUNTS_OUT)
    tpm.to_csv(GENE_TPM_OUT)

    events = compute_de(counts, tpm, meta)
    events = add_direct_mapping(events)
    events.to_csv(EVENTS_OUT, index=False)

    rank_cols = [
        "event_id",
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "ensembl_gene_id",
        "gene_biotype",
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
        "mean_control_norm_count",
        "mean_treated_norm_count",
        "mean_control_tpm",
        "mean_treated_tpm",
        "total_counts",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
    ]
    events[rank_cols].to_csv(RANK_BACKGROUND_OUT, index=False)

    direct = events[events["has_gene_sequence"]].copy().sort_values("rank_abs_t_within_contrast").reset_index(drop=True)
    direct["event_id"] = np.arange(len(direct), dtype=int)
    direct_cols = [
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
        "t_stat",
        "pvalue",
        "FDR",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "rank_abs_t_within_contrast",
        "rank_pvalue_within_contrast",
        "mean_control_norm_count",
        "mean_treated_norm_count",
        "mean_control_tpm",
        "mean_treated_tpm",
        "n_control",
        "n_treated",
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
    ]
    direct[direct_cols].to_csv(DIRECT_OUT, index=False)

    non_l1000 = events[events["de_strong_fdr_0_05_abs_logfc_0_5"] & ~events["has_gene_sequence"]].copy()
    non_l1000 = non_l1000.sort_values(["FDR", "rank_abs_t_within_contrast"])
    non_l1000[
        [
            "dataset_id",
            "cell_line",
            "ChemicalName",
            "GeneSymbol",
            "ensembl_gene_id",
            "gene_biotype",
            "logFC",
            "t_stat",
            "pvalue",
            "FDR",
            "external_direction",
            "rank_abs_t_within_contrast",
            "mean_control_tpm",
            "mean_treated_tpm",
            "contrast",
            "source_accession",
            "source_pmid",
            "feature_space",
            "gene_mapping_status",
        ]
    ].to_csv(NON_L1000_OUT, index=False)

    qc = {
        "inputs": {
            "quant_files": [str(RAW / str(s["filename"])) for s in SAMPLES],
            "gene_info": str(GENE_INFO),
            "gene_sequences": str(GENE_SEQUENCES),
            "compound_priority_table": str(CHEM_PRIORITY),
        },
        "geo_design": {
            "dataset_id": DATASET_ID,
            "source_accession": "GSE235681",
            "source_pmid": SOURCE_PMID,
            "cell_line": "A549",
            "treated": "5 uM BPDE for 6 h",
            "control": "untreated for 6 h",
            "n_treated": 3,
            "n_control": 3,
            "series_title": SOURCE_TITLE,
        },
        "method_note": (
            "Salmon transcript-level NumReads were collapsed by gene symbol. "
            "DE statistics use median-ratio normalized gene counts and Welch t-test on log2(count+1), with BH FDR. "
            "This is a pilot exact-cell external audit, not a DESeq2 replacement."
        ),
        "compound_guardrail": (
            "BPDE is a reactive benzo(a)pyrene-derived metabolite. Do not present this contrast as parent benzo(a)pyrene."
        ),
        "n_gene_rows_after_count_filter": int(events.shape[0]),
        "n_direct_predictable_events": int(direct.shape[0]),
        "n_fdr_lt_0_05": int(events["de_significant_fdr_0_05"].sum()),
        "n_fdr_lt_0_05_abs_logfc_ge_0_5": int(events["de_strong_fdr_0_05_abs_logfc_0_5"].sum()),
        "n_direct_fdr_lt_0_05": int(direct["de_significant_fdr_0_05"].sum()),
        "n_direct_fdr_lt_0_05_abs_logfc_ge_0_5": int(direct["de_strong_fdr_0_05_abs_logfc_0_5"].sum()),
        "n_non_l1000_strong_de_unmapped": int(non_l1000.shape[0]),
        "direction_counts_all": events["external_direction"].value_counts().to_dict(),
        "direction_counts_direct": direct["external_direction"].value_counts().to_dict(),
        "outputs": {
            "sample_manifest": str(SAMPLE_MANIFEST_OUT),
            "gene_counts": str(GENE_COUNTS_OUT),
            "gene_tpm": str(GENE_TPM_OUT),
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
