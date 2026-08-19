#!/usr/bin/env python3
"""Build GSE146982 A549 metformin external DE table.

Only the A549 vector-control background is used for the primary audit:
3 A549-VectorControl_Metformin replicates vs 3 A549-VectorControl replicates.
The GPD1-overexpression background is deliberately excluded to avoid mixing a
genetic perturbation with the compound response label.
"""

from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
RAW = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation/external_de_raw"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")

EVENTS_OUT = REBOOT / "figure6_external_de_gse146982_a549_metformin_events_v1.csv"
DIRECT_OUT = REBOOT / "figure6_external_de_gse146982_a549_metformin_direct_predictable_v1.csv"
QC_OUT = REBOOT / "figure6_external_de_gse146982_a549_metformin_v1_qc.json"
DOC_OUT = REBOOT / "FIGURE6_GSE146982_A549_METFORMIN_EXTERNAL_DE_V1_CN.md"


def metformin_mapping() -> dict[str, str]:
    comp = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    hit = comp[comp["cmap_name"].str.lower().eq("metformin") & comp["canonical_smiles"].ne("")].iloc[0]
    return {
        "ChemicalName": "Metformin",
        "ChemicalID_std": hit["pert_id"],
        "smiles": hit["canonical_smiles"],
        "standard_inchikey": hit["inchi_key"],
        "smiles_source": "compoundinfo_beta",
        "compound_mapping_source": "exact_cmap_name_match",
        "compound_interpretation_note": "",
    }


def gene_map() -> pd.DataFrame:
    gene = pd.read_csv(GENE_INFO, dtype=str).fillna("")
    gene["ensembl_base"] = gene["ensembl_id"].str.replace(r"\.\d+$", "", regex=True)
    with open(GENE_SEQUENCES, encoding="utf-8") as handle:
        seqs = json.load(handle)
    seq_df = pd.DataFrame([{"GeneID_std": str(k), "gene_sequence": v} for k, v in seqs.items()])
    out = gene.rename(columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol"})[
        ["GeneID_std", "GeneSymbol", "ensembl_base", "feature_space", "has_sequence"]
    ].drop_duplicates("ensembl_base")
    return out.merge(seq_df, on="GeneID_std", how="left")


def main() -> None:
    path = RAW / "GSE146982_A549_samples_gene_expression_information.txt.gz"
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        df = pd.read_csv(handle, sep="\t", dtype=str).fillna("")
    control_cols = ["A549-VectorControl_rep1", "A549-VectorControl_rep2", "A549-VectorControl_rep3"]
    treated_cols = [
        "A549-VectorControl_Metformin-rep1",
        "A549-VectorControl_Metformin-rep2",
        "A549-VectorControl_Metformin-rep3",
    ]
    for col in control_cols + treated_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    expr_control = np.log2(df[control_cols].to_numpy(float) + 1.0)
    expr_treated = np.log2(df[treated_cols].to_numpy(float) + 1.0)
    logfc = np.nanmean(expr_treated, axis=1) - np.nanmean(expr_control, axis=1)
    test = stats.ttest_ind(expr_treated, expr_control, axis=1, equal_var=False, nan_policy="omit")
    pvals = np.nan_to_num(test.pvalue, nan=1.0, posinf=1.0, neginf=1.0)
    fdr = multipletests(pvals, method="fdr_bh")[1]

    out = pd.DataFrame(
        {
            "ensembl_id": df["gene_id"].astype(str),
            "source_gene_name": df["gene_name"].astype(str),
            "source_gene_type": df["gene_type"].astype(str),
            "logFC": logfc,
            "pvalue": pvals,
            "FDR": fdr,
        }
    )
    out["external_direction"] = np.where(out["logFC"] >= 0, "up", "down")
    for key, value in metformin_mapping().items():
        out[key] = value
    out["dataset_id"] = "GSE146982_A549_VectorControl_Metformin"
    out["cell_line"] = "A549"
    out["source_accession"] = "GSE146982"
    out["source_pmid"] = "32179514"
    out["assay_type"] = "RNA-seq gene-level FPKM table"
    out["contrast"] = "A549 VectorControl metformin 10mM vs VectorControl untreated"
    out["de_method"] = "log2_FPKM_plus1_welch_ttest_3_control_vs_3_treated"
    out["de_method_note"] = "GPD1-overexpression samples excluded; uses provided FPKM table rather than raw-count edgeR."
    out["de_significant_fdr_0_05"] = out["FDR"] <= 0.05
    out["de_strong_fdr_0_05_abs_logfc_0_5"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 0.5)
    out["de_very_strong_fdr_0_05_abs_logfc_1_0"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 1.0)
    out["ensembl_base"] = out["ensembl_id"].str.replace(r"\.\d+$", "", regex=True)
    out = out.merge(gene_map(), on="ensembl_base", how="left")
    out["gene_mapping_status"] = np.where(out["gene_sequence"].notna(), "mapped_sequence", "unmapped")
    out["in_l1000_978"] = out["feature_space"].eq("landmark")
    out["event_id"] = np.arange(len(out), dtype=int)

    event_cols = [
        "event_id",
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std",
        "gene_sequence",
        "feature_space",
        "in_l1000_978",
        "gene_mapping_status",
        "source_gene_name",
        "source_gene_type",
        "logFC",
        "pvalue",
        "FDR",
        "external_direction",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "de_very_strong_fdr_0_05_abs_logfc_1_0",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "de_method_note",
        "smiles",
        "standard_inchikey",
        "ChemicalID_std",
        "smiles_source",
        "compound_mapping_source",
        "compound_interpretation_note",
    ]
    out[event_cols].to_csv(EVENTS_OUT, index=False)
    direct = out[out["gene_sequence"].notna() & out["smiles"].notna()].copy()
    direct[event_cols].to_csv(DIRECT_OUT, index=False)

    def summarize(x: pd.DataFrame) -> dict[str, object]:
        strong = x[x["de_strong_fdr_0_05_abs_logfc_0_5"]]
        very = x[x["de_very_strong_fdr_0_05_abs_logfc_1_0"]]
        return {
            "events": int(len(x)),
            "direction_all": x["external_direction"].value_counts().to_dict(),
            "strong_fdr05_abs05": int(len(strong)),
            "strong_direction": strong["external_direction"].value_counts().to_dict(),
            "very_strong_fdr05_abs10": int(len(very)),
            "very_strong_direction": very["external_direction"].value_counts().to_dict(),
        }

    qc = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "GSE146982",
        "used_samples": {"control": control_cols, "treated": treated_cols},
        "excluded_samples_note": "A549-GPD1 and 786-O samples excluded from primary DIRECT audit.",
        "all_events": summarize(out),
        "direct_predictable": summarize(direct),
        "outputs": {"events": str(EVENTS_OUT), "direct": str(DIRECT_OUT), "qc": str(QC_OUT), "doc": str(DOC_OUT)},
    }
    QC_OUT.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# GSE146982 A549 metformin external DE v1",
        "",
        "## 构建规则",
        "",
        "- 只使用 A549 VectorControl 背景：3 个 untreated control vs 3 个 metformin。",
        "- 排除 A549-GPD1 过表达和全部 786-O 样本，避免遗传扰动/非目标细胞系混杂。",
        "- 用提供的 FPKM 表做 log2(FPKM+1) 差异方向和 Welch t-test。",
        "",
        "## 统计",
        "",
        "| table | n | up/down | strong FDR<=0.05 abs>=0.5 | very strong abs>=1.0 |",
        "| --- | ---: | --- | ---: | ---: |",
        f"| all | {qc['all_events']['events']} | {qc['all_events']['direction_all']} | {qc['all_events']['strong_fdr05_abs05']} | {qc['all_events']['very_strong_fdr05_abs10']} |",
        f"| DIRECT-predictable | {qc['direct_predictable']['events']} | {qc['direct_predictable']['direction_all']} | {qc['direct_predictable']['strong_fdr05_abs05']} | {qc['direct_predictable']['very_strong_fdr05_abs10']} |",
    ]
    DOC_OUT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
