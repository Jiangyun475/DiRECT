#!/usr/bin/env python3
"""Build a pilot external-DE table for GSE26917 unsynchronised MCF7/BaP.

The GEO series matrix contains LOWESS-normalized natural log-ratios for a
two-color Agilent reference design. This pilot uses the unsynchronised samples
only: BaP 2.5 uM 12 h versus DMSO 12 h, 3 biological replicates per condition.
Final manuscript labels should be regenerated with a limma design from raw or
processed probe-level data.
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

EVENTS_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_events_pilot.csv"
DIRECT_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_direct_predictable_pilot.csv"
QC_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_qc_pilot.json"

DMSO = ["GSM662834", "GSM662835", "GSM662836"]
BAP = ["GSM662837", "GSM662838", "GSM662839"]


def read_series_matrix(path: Path) -> pd.DataFrame:
    rows = []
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
    rows = []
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
    return annot[["ID", "Gene symbol", "Gene ID", "Gene title", "GenBank Accession"]].copy()


def get_compound_mapping() -> dict[str, str]:
    compounds = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    fields = (
        compounds["cmap_name"].str.lower()
        + " "
        + compounds["compound_aliases"].str.lower()
    )
    mask = fields.str.contains("benzo\\(a\\)pyrene", regex=True)
    hit = compounds[mask & compounds["canonical_smiles"].ne("")].head(1)
    if hit.empty:
        raise ValueError("Could not resolve benzo(a)pyrene in compoundinfo_beta.txt")
    row = hit.iloc[0]
    return {
        "ChemicalName": "Benzo(a)pyrene",
        "smiles": row["canonical_smiles"],
        "standard_inchikey": row.get("inchi_key", ""),
        "ChemicalID_std": row.get("pert_id", ""),
    }


def main() -> None:
    matrix = read_series_matrix(RAW_MATRIX)
    annot = read_gpl_annotation(GPL_ANNOT)
    needed = ["ID_REF", *DMSO, *BAP]
    missing = [c for c in needed if c not in matrix.columns]
    if missing:
        raise ValueError(f"Missing columns in GSE26917 series matrix: {missing}")
    df = matrix[needed].merge(annot, left_on="ID_REF", right_on="ID", how="left")
    for col in DMSO + BAP:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["Gene symbol"].notna() & df["Gene symbol"].ne("")].copy()
    df["GeneSymbol"] = df["Gene symbol"].astype(str).str.split(" /// ").str[0].str.strip()
    df = df[df["GeneSymbol"].ne("")].copy()

    # GEO states these are natural log-ratios. Difference of means gives a
    # treatment-vs-control natural-log effect, converted to log2 fold change.
    df["logFC"] = (df[BAP].mean(axis=1) - df[DMSO].mean(axis=1)) / np.log(2.0)
    pvals = []
    for _, row in df.iterrows():
        res = stats.ttest_ind(row[BAP].to_numpy(float), row[DMSO].to_numpy(float), equal_var=False)
        pvals.append(float(res.pvalue) if np.isfinite(res.pvalue) else 1.0)
    df["pvalue"] = pvals
    df = df[np.isfinite(df["logFC"].to_numpy(float))].copy()
    df["pvalue"] = np.where(np.isfinite(df["pvalue"].to_numpy(float)), df["pvalue"], 1.0)
    df["FDR"] = multipletests(df["pvalue"].to_numpy(float), method="fdr_bh")[1]
    df["external_direction"] = np.where(df["logFC"] >= 0, "up", "down")
    df["dataset_id"] = "GSE26917_MCF7_BaP_unsync"
    df["cell_line"] = "MCF7"
    df["contrast"] = "unsynchronised MCF7 BaP 2.5uM 12h vs DMSO 12h"
    df["source_accession"] = "GSE26917"
    df["source_pmid"] = "21714911"
    df["assay_type"] = "Agilent two-color microarray normalized log-ratio"
    df["de_method"] = "pilot_series_matrix_logratio_welch_ttest_bh_not_final"
    df["mean_control_logratio"] = df[DMSO].mean(axis=1)
    df["mean_treated_logratio"] = df[BAP].mean(axis=1)
    compound = get_compound_mapping()
    for key, value in compound.items():
        df[key] = value

    idx = df.groupby("GeneSymbol")["logFC"].apply(lambda s: s.abs().idxmax())
    collapsed = df.loc[idx].copy().sort_values("FDR")
    out_cols = [
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "ID_REF",
        "Gene ID",
        "Gene title",
        "GenBank Accession",
        "logFC",
        "pvalue",
        "FDR",
        "external_direction",
        "mean_control_logratio",
        "mean_treated_logratio",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "smiles",
        "standard_inchikey",
        "ChemicalID_std",
    ]
    collapsed[out_cols].to_csv(EVENTS_OUT, index=False)

    gene_info = pd.read_csv(GENE_INFO, dtype=str).rename(
        columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol"}
    )
    gene_info["GeneSymbol_norm"] = gene_info["GeneSymbol"].str.upper()
    seq = json.loads(GENE_SEQUENCES.read_text())
    seq_df = pd.DataFrame([{"GeneID_std": str(k), "gene_sequence": v} for k, v in seq.items()])

    mapped = collapsed.copy()
    mapped["GeneSymbol_norm"] = mapped["GeneSymbol"].astype(str).str.upper()
    mapped = mapped.merge(
        gene_info[["GeneID_std", "GeneSymbol_norm", "feature_space", "has_sequence"]],
        on="GeneSymbol_norm",
        how="left",
    )
    mapped = mapped.merge(seq_df, on="GeneID_std", how="left")
    mapped["gene_mapping_status"] = np.where(mapped["gene_sequence"].notna(), "mapped_sequence", "unmapped")
    mapped["event_id"] = np.arange(len(mapped), dtype=int)
    direct = mapped[mapped["gene_sequence"].notna()].copy()
    direct_cols = [
        "event_id",
        "dataset_id",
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
        "pvalue",
        "FDR",
        "mean_control_logratio",
        "mean_treated_logratio",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "gene_mapping_status",
    ]
    direct[direct_cols].to_csv(DIRECT_OUT, index=False)

    qc = {
        "raw_matrix": str(RAW_MATRIX),
        "platform_annotation": str(GPL_ANNOT),
        "n_probe_rows": int(matrix.shape[0]),
        "n_annotated_probe_rows": int(df.shape[0]),
        "n_collapsed_genes": int(collapsed.shape[0]),
        "n_direct_predictable_genes": int(direct.shape[0]),
        "n_pilot_fdr_lt_0_05": int((collapsed["FDR"] < 0.05).sum()),
        "n_pilot_fdr_lt_0_05_abs_logfc_ge_0_5": int(
            ((collapsed["FDR"] < 0.05) & (collapsed["logFC"].abs() >= 0.5)).sum()
        ),
        "direction_counts_all": collapsed["external_direction"].value_counts().to_dict(),
        "direction_counts_direct_predictable": direct["external_direction"].value_counts().to_dict(),
        "outputs": [str(EVENTS_OUT), str(DIRECT_OUT)],
        "warning": "Pilot-only DE statistics. Regenerate manuscript-final labels with limma.",
    }
    QC_OUT.write_text(json.dumps(qc, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(qc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
