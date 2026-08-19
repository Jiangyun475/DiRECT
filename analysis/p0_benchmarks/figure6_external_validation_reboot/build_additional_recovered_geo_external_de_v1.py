#!/usr/bin/env python3
"""Build additional exact-cell GEO external DE candidates for Figure 6.

This script adds two higher-priority recovered sources that were not included
in the first recovered-GEO pass:

- GSE152703: MCF7-WT, TempO-Seq counts, six single-compound treatments,
  3 control and 3 treated replicates per compound.
- GSE87701: MCF7 RNA-seq normalized log abundance, negative control and
  four single-compound treatments, 3 replicates per group.

The output is still an external-label candidate table, not a claimed benchmark.
It records structure/gene mapping and label-strength fields so later inference
and filtering can be audited.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OLD = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
RAW = OLD / "external_de_raw"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")

GSE152703_EVENTS = REBOOT / "figure6_external_de_gse152703_mcf7_mtf1_chemicals_events_v1.csv"
GSE152703_DIRECT = REBOOT / "figure6_external_de_gse152703_mcf7_mtf1_chemicals_direct_predictable_v1.csv"
GSE87701_EVENTS = REBOOT / "figure6_external_de_gse87701_mcf7_endocrine_chemicals_events_v1.csv"
GSE87701_DIRECT = REBOOT / "figure6_external_de_gse87701_mcf7_endocrine_chemicals_direct_predictable_v1.csv"
COMBINED_DIRECT = REBOOT / "figure6_external_de_additional_recovered_geo_direct_predictable_v1.csv"
QC_OUT = REBOOT / "figure6_external_de_additional_recovered_geo_v1_qc.json"
DOC_OUT = REBOOT / "FIGURE6_ADDITIONAL_RECOVERED_GEO_EXTERNAL_DE_V1_CN.md"


def norm_token(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())


def read_tsv_gz(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        return pd.read_csv(handle, sep="\t", dtype=str)


def compound_table() -> pd.DataFrame:
    df = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    df["name_norm"] = df["cmap_name"].map(norm_token)
    df["alias_norm"] = df["compound_aliases"].map(norm_token)
    return df


def compound_mapping(display: str, search_terms: list[str]) -> dict[str, str] | None:
    compounds = compound_table()
    hits = []
    for term in search_terms:
        term_norm = norm_token(term)
        if not term_norm:
            continue
        exact = compounds[
            compounds["canonical_smiles"].ne("")
            & ((compounds["name_norm"].eq(term_norm)) | (compounds["alias_norm"].str.contains(term_norm, regex=False)))
        ].copy()
        if not exact.empty:
            hits.append(exact)
    if not hits:
        return None
    hit = pd.concat(hits, ignore_index=True).drop_duplicates("inchi_key").iloc[0]
    return {
        "ChemicalName": display,
        "ChemicalID_std": hit.get("pert_id", ""),
        "smiles": hit.get("canonical_smiles", ""),
        "standard_inchikey": hit.get("inchi_key", ""),
        "smiles_source": "compoundinfo_beta",
        "compound_mapping_source": "exact_or_alias_name_match",
        "compound_interpretation_note": "",
    }


def gene_mapping_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    gene = pd.read_csv(GENE_INFO, dtype=str).fillna("")
    gene["GeneSymbol_norm"] = gene["gene_symbol"].str.upper()
    gene["ensembl_base"] = gene["ensembl_id"].str.replace(r"\.\d+$", "", regex=True)
    with open(GENE_SEQUENCES, encoding="utf-8") as handle:
        seqs = json.load(handle)
    seq_df = pd.DataFrame([{"GeneID_std": str(k), "gene_sequence": v} for k, v in seqs.items()])
    by_symbol = gene.rename(columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol"})[
        ["GeneID_std", "GeneSymbol", "GeneSymbol_norm", "ensembl_base", "feature_space", "has_sequence"]
    ]
    by_ensembl = by_symbol.drop_duplicates("ensembl_base")
    by_symbol = by_symbol.drop_duplicates("GeneSymbol_norm")
    return by_symbol.merge(seq_df, on="GeneID_std", how="left"), by_ensembl.merge(seq_df, on="GeneID_std", how="left")


def add_gene_mapping_by_symbol(df: pd.DataFrame) -> pd.DataFrame:
    by_symbol, _ = gene_mapping_frames()
    out = df.copy()
    out["GeneSymbol_norm"] = out["GeneSymbol"].astype(str).str.upper()
    out = out.merge(
        by_symbol[["GeneID_std", "GeneSymbol_norm", "feature_space", "has_sequence", "gene_sequence"]],
        on="GeneSymbol_norm",
        how="left",
    )
    out["gene_mapping_status"] = np.where(out["gene_sequence"].notna(), "mapped_sequence", "unmapped")
    out["in_l1000_978"] = out["feature_space"].eq("landmark")
    return out


def add_gene_mapping_by_ensembl(df: pd.DataFrame) -> pd.DataFrame:
    _, by_ensembl = gene_mapping_frames()
    out = df.copy()
    out["ensembl_base"] = out["ensembl_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    out = out.merge(
        by_ensembl[["GeneID_std", "GeneSymbol", "ensembl_base", "feature_space", "has_sequence", "gene_sequence"]],
        on="ensembl_base",
        how="left",
    )
    out["gene_mapping_status"] = np.where(out["gene_sequence"].notna(), "mapped_sequence", "unmapped")
    out["in_l1000_978"] = out["feature_space"].eq("landmark")
    return out


def finish_events(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["external_direction"] = np.where(out["logFC"] >= 0, "up", "down")
    out["de_significant_fdr_0_05"] = out["FDR"] <= 0.05
    out["de_strong_fdr_0_05_abs_logfc_0_5"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 0.5)
    out["de_very_strong_fdr_0_05_abs_logfc_1_0"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 1.0)
    out["event_id"] = np.arange(len(out), dtype=int)
    return out


def welch_by_gene(expr: pd.DataFrame, control_cols: list[str], treated_cols: list[str]) -> tuple[pd.Series, pd.Series]:
    control = expr[control_cols].astype(float)
    treated = expr[treated_cols].astype(float)
    logfc = treated.mean(axis=1) - control.mean(axis=1)
    pvals = []
    for (_, c_row), (_, t_row) in zip(control.iterrows(), treated.iterrows(), strict=False):
        c = c_row.to_numpy(dtype=float)
        t = t_row.to_numpy(dtype=float)
        c = c[np.isfinite(c)]
        t = t[np.isfinite(t)]
        if len(c) >= 2 and len(t) >= 2 and (np.nanstd(c) > 0 or np.nanstd(t) > 0):
            p = stats.ttest_ind(t, c, equal_var=False).pvalue
            pvals.append(float(p) if np.isfinite(p) else 1.0)
        else:
            pvals.append(1.0)
    fdr = multipletests(np.nan_to_num(np.asarray(pvals), nan=1.0), method="fdr_bh")[1]
    return logfc, pd.Series(fdr, index=expr.index)


def build_gse152703() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    raw = read_tsv_gz(RAW / "GSE152703_MTF1_Data_Matrix.txt.gz")
    first = raw.columns[0]
    raw = raw.rename(columns={first: "gene_token"})
    raw["GeneSymbol"] = raw["gene_token"].astype(str).str.replace(r"_\d+$", "", regex=True).str.upper()
    raw = raw[raw["GeneSymbol"].ne("")].copy()
    control_cols = ["MCF7-WT_Control_1", "MCF7-WT_Control_2", "MCF7-WT_Control_3"]
    specs = [
        ("Alexidine", ["alexidine"], ["MCF7-WT_Alexidine_1", "MCF7-WT_Alexidine_2", "MCF7-WT_Alexidine_3"]),
        ("Astemizole", ["astemizole"], ["MCF7-WT_Astemizole_1", "MCF7-WT_Astemizole_2", "MCF7-WT_Astemizole_3"]),
        (
            "Phenoxybenzamine",
            ["phenoxybenzamine"],
            ["MCF7-WT_Phenoxybenzamine_1", "MCF7-WT_Phenoxybenzamine_2", "MCF7-WT_Phenoxybenzamine_3"],
        ),
        ("Disulfiram", ["disulfiram"], ["MCF7-WT_Disulfiram_1", "MCF7-WT_Disulfiram_2", "MCF7-WT_Disulfiram_3"]),
        (
            "Deoxycholic acid",
            ["deoxycholic acid", "deoxycholic-acid"],
            ["MCF7-WT_Deoxycholic acid_1", "MCF7-WT_Deoxycholic acid_2", "MCF7-WT_Deoxycholic acid_3"],
        ),
        ("Suloctidil", ["suloctidil"], ["MCF7-WT_Suloctidil_1", "MCF7-WT_Suloctidil_2", "MCF7-WT_Suloctidil_3"]),
    ]
    rows = []
    qc = []
    for display, terms, treated_cols in specs:
        mapping = compound_mapping(display, terms)
        if mapping is None:
            qc.append({"source": "GSE152703", "compound": display, "status": "skipped_no_compoundinfo_smiles"})
            continue
        sub = raw[["gene_token", "GeneSymbol", *control_cols, *treated_cols]].copy()
        for col in control_cols + treated_cols:
            sub[col] = np.log2(pd.to_numeric(sub[col], errors="coerce") + 1.0)
        sub["logFC"], sub["FDR"] = welch_by_gene(sub, control_cols, treated_cols)
        sub["pvalue"] = np.nan
        for key, value in mapping.items():
            sub[key] = value
        sub["dataset_id"] = f"GSE152703_MCF7_{norm_token(display)}_6h"
        sub["cell_line"] = "MCF7"
        sub["source_accession"] = "GSE152703"
        sub["source_pmid"] = "32661532"
        sub["assay_type"] = "TempO-Seq targeted transcriptomic counts"
        sub["de_method"] = "log2_count_plus1_welch_ttest_3_control_vs_3_treated"
        sub["de_method_note"] = "WT MCF7 only; MTF1-null samples excluded from DIRECT external audit."
        sub["contrast"] = f"MCF7-WT {display} 6h vs DMSO control"
        rows.append(sub)
        qc.append(
            {
                "source": "GSE152703",
                "compound": display,
                "status": "built",
                "control_samples": control_cols,
                "treated_samples": treated_cols,
                "n_gene_rows": int(len(sub)),
            }
        )
    out = finish_events(pd.concat(rows, ignore_index=True))
    out = add_gene_mapping_by_symbol(out)
    return out, qc


def build_gse87701() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    raw = read_tsv_gz(RAW / "GSE87701_QLUCORE_DATA.txt.gz").rename(columns={"Gene ID": "ensembl_id"})
    rm_to_group = {
        "Sample_RM1": "Negative",
        "Sample_RM4": "Negative",
        "Sample_RM12": "Negative",
        "Sample_RM2": "Estradiol",
        "Sample_RM5": "Estradiol",
        "Sample_RM13": "Estradiol",
        "Sample_RM7": "Bisphenol A",
        "Sample_RM10": "Bisphenol A",
        "Sample_RM15": "Bisphenol A",
        "Sample_RM3": "Bisphenol AF",
        "Sample_RM8": "Bisphenol AF",
        "Sample_RM11": "Bisphenol AF",
        "Sample_RM6": "Glyphosate",
        "Sample_RM9": "Glyphosate",
        "Sample_RM14": "Glyphosate",
    }
    control_cols = [c for c, group in rm_to_group.items() if group == "Negative"]
    specs = [
        ("Estradiol", ["estradiol"], [c for c, group in rm_to_group.items() if group == "Estradiol"]),
        ("Bisphenol A", ["bisphenol-a", "bisphenol a"], [c for c, group in rm_to_group.items() if group == "Bisphenol A"]),
        # Bisphenol AF and glyphosate were not in compoundinfo_beta in this run.
        ("Bisphenol AF", ["bisphenol-af", "bisphenol af"], [c for c, group in rm_to_group.items() if group == "Bisphenol AF"]),
        ("Glyphosate", ["glyphosate"], [c for c, group in rm_to_group.items() if group == "Glyphosate"]),
    ]
    rows = []
    qc = []
    for display, terms, treated_cols in specs:
        mapping = compound_mapping(display, terms)
        if mapping is None:
            qc.append({"source": "GSE87701", "compound": display, "status": "skipped_no_compoundinfo_smiles"})
            continue
        sub = raw[["ensembl_id", *control_cols, *treated_cols]].copy()
        for col in control_cols + treated_cols:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
        sub["logFC"], sub["FDR"] = welch_by_gene(sub, control_cols, treated_cols)
        sub["pvalue"] = np.nan
        for key, value in mapping.items():
            sub[key] = value
        sub["dataset_id"] = f"GSE87701_MCF7_{norm_token(display)}_48h"
        sub["cell_line"] = "MCF7"
        sub["source_accession"] = "GSE87701"
        sub["source_pmid"] = "28591870"
        sub["assay_type"] = "RNA-seq Qlucore normalized log abundance"
        sub["de_method"] = "normalized_log_abundance_welch_ttest_3_control_vs_3_treated"
        sub["de_method_note"] = "Uses provided Qlucore matrix; no raw-count DESeq2 model applied."
        sub["contrast"] = f"MCF7 {display} 48h vs Negative control"
        rows.append(sub)
        qc.append(
            {
                "source": "GSE87701",
                "compound": display,
                "status": "built",
                "control_samples": control_cols,
                "treated_samples": treated_cols,
                "n_gene_rows": int(len(sub)),
            }
        )
    out = finish_events(pd.concat(rows, ignore_index=True))
    out = add_gene_mapping_by_ensembl(out)
    return out, qc


def write_outputs() -> None:
    gse152703, qc152703 = build_gse152703()
    gse87701, qc87701 = build_gse87701()
    direct152703 = gse152703[gse152703["gene_sequence"].notna() & gse152703["smiles"].notna()].copy()
    direct87701 = gse87701[gse87701["gene_sequence"].notna() & gse87701["smiles"].notna()].copy()
    combined = pd.concat([direct152703, direct87701], ignore_index=True)
    combined["event_id"] = np.arange(len(combined), dtype=int)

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
    gse152703[event_cols].to_csv(GSE152703_EVENTS, index=False)
    gse87701[event_cols].to_csv(GSE87701_EVENTS, index=False)
    direct152703[event_cols].to_csv(GSE152703_DIRECT, index=False)
    direct87701[event_cols].to_csv(GSE87701_DIRECT, index=False)
    combined[event_cols].to_csv(COMBINED_DIRECT, index=False)

    def summarize(df: pd.DataFrame, name: str) -> dict[str, object]:
        direct = df[df["gene_sequence"].notna()]
        strong = direct[direct["de_strong_fdr_0_05_abs_logfc_0_5"]]
        very = direct[direct["de_very_strong_fdr_0_05_abs_logfc_1_0"]]
        return {
            "name": name,
            "events": int(len(df)),
            "direct_predictable": int(len(direct)),
            "compounds": int(direct["ChemicalName"].nunique()),
            "genes": int(direct["GeneID_std"].nunique()),
            "direction_all": direct["external_direction"].value_counts().to_dict(),
            "strong_fdr05_abs05": int(len(strong)),
            "strong_direction": strong["external_direction"].value_counts().to_dict(),
            "very_strong_fdr05_abs10": int(len(very)),
            "very_strong_direction": very["external_direction"].value_counts().to_dict(),
        }

    qc = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_qc": [*qc152703, *qc87701],
        "summary": [
            summarize(gse152703, "GSE152703_MCF7_MTF1_chemicals"),
            summarize(gse87701, "GSE87701_MCF7_endocrine_chemicals"),
            summarize(combined, "combined_additional_recovered_geo"),
        ],
        "notes": [
            "GSE152703 uses only WT MCF7 samples; MTF1-null samples are excluded.",
            "GSE87701 uses provided Qlucore normalized log abundance matrix.",
            "Compounds without a compoundinfo_beta SMILES/InChIKey are skipped and listed in source_qc.",
        ],
    }
    QC_OUT.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Additional recovered GEO external DE v1",
        "",
        "## 做了什么",
        "",
        "从 top-80 NCBI/GEO 恢复结果里新增两个 exact-cell 外部表达源：",
        "",
        "- `GSE152703`: MCF7-WT，6h，DMSO 对照，多个单化合物，3 vs 3。",
        "- `GSE87701`: MCF7，48h，Negative 对照，内分泌干扰物/雌激素相关处理，3 vs 3。",
        "",
        "## 输出",
        "",
        f"- `{GSE152703_DIRECT.name}`",
        f"- `{GSE87701_DIRECT.name}`",
        f"- `{COMBINED_DIRECT.name}`",
        f"- `{QC_OUT.name}`",
        "",
        "## 当前统计",
        "",
        "| source | events | DIRECT-predictable | compounds | genes | direction | strong FDR<=0.05 abs>=0.5 | very strong abs>=1.0 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for item in qc["summary"]:
        md.append(
            f"| {item['name']} | {item['events']} | {item['direct_predictable']} | "
            f"{item['compounds']} | {item['genes']} | {item['direction_all']} | "
            f"{item['strong_fdr05_abs05']} | {item['very_strong_fdr05_abs10']} |"
        )
    DOC_OUT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    write_outputs()
