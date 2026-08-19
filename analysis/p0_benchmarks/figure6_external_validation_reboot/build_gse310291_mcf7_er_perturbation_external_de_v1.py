#!/usr/bin/env python3
"""Build GSE310291 MCF7 estradiol/fulvestrant external DE tables.

GSE310291 is a cleaner exact-cell RNA-seq candidate for Figure 6 reboot:
MCF7 cells, DMSO control, estradiol or fulvestrant treatment, two time points
(45 min and 4 h), four replicates per condition. The GEO supplementary files
already provide differential-expression tables against matched DMSO controls.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
RAW = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation/external_de_raw"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")

EVENTS_OUT = REBOOT / "figure6_external_de_gse310291_mcf7_er_perturbation_events_v1.csv"
DIRECT_OUT = REBOOT / "figure6_external_de_gse310291_mcf7_er_perturbation_direct_predictable_v1.csv"
QC_OUT = REBOOT / "figure6_external_de_gse310291_mcf7_er_perturbation_v1_qc.json"
DOC_OUT = REBOOT / "FIGURE6_GSE310291_MCF7_ER_PERTURBATION_EXTERNAL_DE_V1_CN.md"

XML_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

CONTRASTS = [
    {
        "file": "GSE310291_DEA_noFilter_MCF7_45min_E2.xlsx",
        "dataset_id": "GSE310291_MCF7_Estradiol_45min",
        "chemical": "Estradiol",
        "search_name": "estradiol",
        "pubchem_inchikey": "VOXZDWNPVJITMN-ZBRFXRBCSA-N",
        "time": "45min",
        "treatment": "estradiol",
    },
    {
        "file": "GSE310291_DEA_noFilter_MCF7_4h_E2.xlsx",
        "dataset_id": "GSE310291_MCF7_Estradiol_4h",
        "chemical": "Estradiol",
        "search_name": "estradiol",
        "pubchem_inchikey": "VOXZDWNPVJITMN-ZBRFXRBCSA-N",
        "time": "4h",
        "treatment": "estradiol",
    },
    {
        "file": "GSE310291_DEA_noFilter_MCF7_45min_FULV.xlsx",
        "dataset_id": "GSE310291_MCF7_Fulvestrant_45min",
        "chemical": "Fulvestrant",
        "search_name": "fulvestrant",
        "pubchem_inchikey": "VWUXBMIQPBEWFH-WCCTWKNTSA-N",
        "time": "45min",
        "treatment": "fulvestrant",
    },
    {
        "file": "GSE310291_DEA_noFilter_MCF7_4h_FULV.xlsx",
        "dataset_id": "GSE310291_MCF7_Fulvestrant_4h",
        "chemical": "Fulvestrant",
        "search_name": "fulvestrant",
        "pubchem_inchikey": "VWUXBMIQPBEWFH-WCCTWKNTSA-N",
        "time": "4h",
        "treatment": "fulvestrant",
    },
]


def excel_col_index(cell_ref: str) -> int:
    value = 0
    for char in "".join(c for c in cell_ref if c.isalpha()):
        value = value * 26 + ord(char.upper()) - 64
    return max(value - 1, 0)


def read_xlsx_sheet1(path: Path) -> pd.DataFrame:
    with ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", XML_NS):
                shared.append("".join((t.text or "") for t in si.findall(".//a:t", XML_NS)))
        root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows: list[dict[int, str]] = []
        max_width = 0
        for row in root.findall(".//a:sheetData/a:row", XML_NS):
            values: dict[int, str] = {}
            for cell in row.findall("a:c", XML_NS):
                idx = excel_col_index(cell.attrib.get("r", "A1"))
                node = cell.find("a:v", XML_NS)
                if node is None:
                    value = ""
                elif cell.attrib.get("t") == "s":
                    value = shared[int(node.text or 0)]
                else:
                    value = node.text or ""
                values[idx] = value
            if values:
                rows.append(values)
                max_width = max(max_width, max(values) + 1)
    dense = [[row.get(i, "") for i in range(max_width)] for row in rows]
    return pd.DataFrame(dense[1:], columns=dense[0]).replace("", np.nan)


def log10_to_probability(value: object) -> float:
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return 1.0
    if text == "#NUM!":
        return 0.0
    try:
        return float(10 ** float(text))
    except Exception:
        return 1.0


def compound_mapping(search_name: str, display: str, pubchem_inchikey: str) -> dict[str, str]:
    comp = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    name_hit = comp["cmap_name"].str.lower().eq(search_name.lower())
    key_hit = comp["inchi_key"].eq(pubchem_inchikey)
    hits = comp[name_hit & key_hit & comp["canonical_smiles"].ne("")]
    if hits.empty:
        hits = comp[key_hit & comp["canonical_smiles"].ne("")]
    if hits.empty:
        raise ValueError(f"No compoundinfo_beta match for {display} / {pubchem_inchikey}")
    row = hits.iloc[0]
    return {
        "ChemicalName": display,
        "ChemicalID_std": row["pert_id"],
        "smiles": row["canonical_smiles"],
        "standard_inchikey": row["inchi_key"],
        "smiles_source": "compoundinfo_beta",
        "compound_mapping_source": "PubChem_InChIKey_verified_compoundinfo_beta",
        "compound_interpretation_note": f"PubChem InChIKey checked: {pubchem_inchikey}",
    }


def gene_reference() -> pd.DataFrame:
    gene = pd.read_csv(GENE_INFO, dtype=str).fillna("")
    gene = gene.rename(columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol"})
    gene["ensembl_base"] = gene["ensembl_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    with open(GENE_SEQUENCES, encoding="utf-8") as handle:
        seqs = json.load(handle)
    seq_df = pd.DataFrame([{"GeneID_std": str(k), "gene_sequence": v} for k, v in seqs.items()])
    keep = ["GeneID_std", "GeneSymbol", "ensembl_base", "feature_space", "has_sequence"]
    return gene[keep].drop_duplicates("ensembl_base").merge(seq_df, on="GeneID_std", how="left")


def build_contrast(cfg: dict[str, str], genes: pd.DataFrame) -> pd.DataFrame:
    raw = read_xlsx_sheet1(RAW / cfg["file"]).copy()
    raw["logFC"] = pd.to_numeric(raw["logFC"], errors="coerce")
    raw["pvalue"] = raw["log10Pvalue"].map(log10_to_probability)
    raw["FDR"] = raw["log10FDR"].map(log10_to_probability)
    out = raw.rename(
        columns={
            "Symbol": "source_gene_symbol",
            "Name": "source_gene_name",
            "Abundance": "source_abundance",
            "Ensembl": "ensembl_id",
        }
    )
    out["ensembl_base"] = out["ensembl_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    out = out.merge(genes, on="ensembl_base", how="left")
    out["GeneSymbol"] = out["GeneSymbol"].where(out["GeneSymbol"].notna(), out["source_gene_symbol"])
    out["external_direction"] = np.where(out["logFC"] >= 0, "up", "down")
    out["de_significant_fdr_0_05"] = out["FDR"] <= 0.05
    out["de_strong_fdr_0_05_abs_logfc_0_5"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 0.5)
    out["de_very_strong_fdr_0_05_abs_logfc_1_0"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 1.0)
    out["gene_mapping_status"] = np.where(out["gene_sequence"].notna(), "mapped_sequence", "unmapped")
    out["in_l1000_978"] = out["feature_space"].eq("landmark")
    out["dataset_id"] = cfg["dataset_id"]
    out["cell_line"] = "MCF7"
    out["source_accession"] = "GSE310291"
    out["source_pmid"] = ""
    out["assay_type"] = "RNA-seq author-provided differential-expression table"
    out["contrast"] = f"MCF7 {cfg['treatment']} {cfg['time']} vs matched DMSO, 4 replicates per group"
    out["de_method"] = "author_provided_PanHunter_DEA_logFC_log10FDR_log10Pvalue"
    out["de_method_note"] = "GEO supplementary DEA table; #NUM! log10FDR/log10Pvalue values treated as numerical underflow to zero."
    out["mean_control_expression"] = np.nan
    out["mean_treated_expression"] = np.nan
    for key, value in compound_mapping(cfg["search_name"], cfg["chemical"], cfg["pubchem_inchikey"]).items():
        out[key] = value
    return out


def summarize(df: pd.DataFrame) -> dict[str, object]:
    strong = df[df["de_strong_fdr_0_05_abs_logfc_0_5"]]
    very = df[df["de_very_strong_fdr_0_05_abs_logfc_1_0"]]
    return {
        "n": int(len(df)),
        "direction": df["external_direction"].value_counts().to_dict(),
        "strong_n": int(len(strong)),
        "strong_direction": strong["external_direction"].value_counts().to_dict(),
        "very_strong_n": int(len(very)),
        "very_strong_direction": very["external_direction"].value_counts().to_dict(),
        "mapped_sequence_n": int(df["gene_sequence"].notna().sum()),
        "l1000_landmark_n": int(df["in_l1000_978"].sum()),
    }


def main() -> None:
    genes = gene_reference()
    tables = [build_contrast(cfg, genes) for cfg in CONTRASTS]
    out = pd.concat(tables, ignore_index=True)
    out = out[out["logFC"].notna()].copy()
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
        "source_gene_symbol",
        "source_gene_name",
        "ensembl_id",
        "source_abundance",
        "logFC",
        "pvalue",
        "FDR",
        "external_direction",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "de_very_strong_fdr_0_05_abs_logfc_1_0",
        "mean_control_expression",
        "mean_treated_expression",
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

    by_dataset = {name: summarize(group) for name, group in out.groupby("dataset_id")}
    by_dataset_direct = {name: summarize(group) for name, group in direct.groupby("dataset_id")}
    qc = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "GSE310291",
        "design": "MCF7 DMSO/Estradiol/Fulvestrant, 45min/4h, 4 replicates per group",
        "pubchem_inchikey_checked": {
            "Estradiol": "VOXZDWNPVJITMN-ZBRFXRBCSA-N",
            "Fulvestrant": "VWUXBMIQPBEWFH-WCCTWKNTSA-N",
        },
        "all_events": summarize(out),
        "direct_predictable": summarize(direct),
        "by_dataset_all": by_dataset,
        "by_dataset_direct": by_dataset_direct,
        "outputs": {"events": str(EVENTS_OUT), "direct": str(DIRECT_OUT), "qc": str(QC_OUT), "doc": str(DOC_OUT)},
    }
    QC_OUT.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# GSE310291 MCF7 ER perturbation external DE v1",
        "",
        "## 数据设计",
        "",
        "- 细胞系：MCF7。",
        "- 处理：Estradiol 或 Fulvestrant。",
        "- 时间：45min 和 4h。",
        "- 对照：matched DMSO。",
        "- 每个条件 4 个 replicate；使用 GEO 作者提供的 PanHunter DEA 表。",
        "- 结构：Estradiol/Fulvestrant 均用 PubChem InChIKey 核对后映射到 `compoundinfo_beta.txt`。",
        "",
        "## 总体统计",
        "",
        "| table | n | up/down | strong FDR<=0.05 abs(logFC)>=0.5 | very strong abs(logFC)>=1.0 | mapped sequence | L1000 landmark |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
        f"| all | {qc['all_events']['n']} | {qc['all_events']['direction']} | {qc['all_events']['strong_n']} | {qc['all_events']['very_strong_n']} | {qc['all_events']['mapped_sequence_n']} | {qc['all_events']['l1000_landmark_n']} |",
        f"| DIRECT-predictable | {qc['direct_predictable']['n']} | {qc['direct_predictable']['direction']} | {qc['direct_predictable']['strong_n']} | {qc['direct_predictable']['very_strong_n']} | {qc['direct_predictable']['mapped_sequence_n']} | {qc['direct_predictable']['l1000_landmark_n']} |",
        "",
        "## 分 contrast 统计",
        "",
        "| dataset | n | up/down | strong n | strong up/down | very strong n |",
        "| --- | ---: | --- | ---: | --- | ---: |",
    ]
    for name, stats in by_dataset_direct.items():
        lines.append(
            f"| {name} | {stats['n']} | {stats['direction']} | {stats['strong_n']} | {stats['strong_direction']} | {stats['very_strong_n']} |"
        )
    lines += [
        "",
        "## 使用边界",
        "",
        "- 这个数据源比 CTD/GEO 混合事件更干净，适合进入 Figure 6 候选池。",
        "- 仍需用 MCF7 DIRECT checkpoint 跑预测后再判断能否作为正文外部 audit。",
        "- 不能按模型预测结果反向筛标签；正文只允许用预定义 FDR/logFC/confidence/reject-option 规则。",
    ]
    DOC_OUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
