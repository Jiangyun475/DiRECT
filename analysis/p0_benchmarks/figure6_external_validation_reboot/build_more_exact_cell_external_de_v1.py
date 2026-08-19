#!/usr/bin/env python3
"""Build additional exact-cell external DE tables for Figure 6 reboot.

Sources:
- GSE91395: MCF7 trichostatin A, TempO-Seq read-count table, 3 DMSO vs 3 TSA.
- GSE26917: MCF7 benzo(a)pyrene, Agilent two-color log-ratio matrix,
  3 DMSO vs 3 BaP within each cell-cycle phase. The unsynchronised contrast is
  the primary source; synchronized phases are retained as context strata.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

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

GSE91395_EVENTS = REBOOT / "figure6_external_de_gse91395_mcf7_tsa_events_v1.csv"
GSE91395_DIRECT = REBOOT / "figure6_external_de_gse91395_mcf7_tsa_direct_predictable_v1.csv"
GSE26917_EVENTS = REBOOT / "figure6_external_de_gse26917_mcf7_bap_events_v1.csv"
GSE26917_DIRECT = REBOOT / "figure6_external_de_gse26917_mcf7_bap_direct_predictable_v1.csv"
COMBINED_DIRECT = REBOOT / "figure6_external_de_more_exact_cell_direct_predictable_v1.csv"
QC_OUT = REBOOT / "figure6_external_de_more_exact_cell_v1_qc.json"
DOC_OUT = REBOOT / "FIGURE6_MORE_EXACT_CELL_EXTERNAL_DE_V1_CN.md"

XML_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def excel_col_index(cell_ref: str) -> int:
    match = re.match(r"([A-Z]+)", cell_ref)
    if not match:
        return 0
    value = 0
    for char in match.group(1):
        value = value * 26 + ord(char) - 64
    return value - 1


def read_xlsx_sheet1(path: Path) -> pd.DataFrame:
    with ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", XML_NS):
                shared.append("".join((t.text or "") for t in si.findall(".//a:t", XML_NS)))
        root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = []
        max_width = 0
        for row in root.findall(".//a:sheetData/a:row", XML_NS):
            values: dict[int, str] = {}
            for cell in row.findall("a:c", XML_NS):
                idx = excel_col_index(cell.attrib.get("r", "A1"))
                value_node = cell.find("a:v", XML_NS)
                if value_node is None:
                    value = ""
                elif cell.attrib.get("t") == "s":
                    value = shared[int(value_node.text or 0)]
                else:
                    value = value_node.text or ""
                values[idx] = value
            if values:
                max_width = max(max_width, max(values) + 1)
                rows.append(values)
        dense = [[row.get(i, "") for i in range(max_width)] for row in rows]
    header = dense[0]
    body = dense[1:]
    return pd.DataFrame(body, columns=header).replace("", np.nan)


def read_series_matrix(path: Path) -> tuple[dict[str, list[str]], pd.DataFrame]:
    meta: dict[str, list[str]] = {}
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
            elif line.startswith("!"):
                parts = line.split("\t")
                meta[parts[0]] = [p.strip('"') for p in parts[1:]]
    return meta, pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", dtype=str).replace("null", np.nan)


def read_platform_table(path: Path) -> pd.DataFrame:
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
    return pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", dtype=str).fillna("")


def load_gene_reference() -> pd.DataFrame:
    gene = pd.read_csv(GENE_INFO, dtype=str).fillna("")
    gene = gene.rename(columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol"})
    gene["GeneID_std"] = gene["GeneID_std"].astype(str)
    gene["GeneSymbol_norm"] = gene["GeneSymbol"].astype(str).str.upper()
    with open(GENE_SEQUENCES, encoding="utf-8") as handle:
        seqs = json.load(handle)
    seq_df = pd.DataFrame([{"GeneID_std": str(k), "gene_sequence": v} for k, v in seqs.items()])
    return gene.merge(seq_df, on="GeneID_std", how="left")


def compound_mapping(search_terms: list[str], display: str, prefer_inchikey: str = "") -> dict[str, str]:
    comp = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    search = (comp["cmap_name"] + " " + comp["compound_aliases"]).str.lower()
    mask = pd.Series(False, index=comp.index)
    for term in search_terms:
        mask = mask | search.str.contains(term.lower(), regex=False)
    hits = comp[mask & comp["canonical_smiles"].ne("")].copy()
    if prefer_inchikey:
        preferred = hits[hits["inchi_key"].eq(prefer_inchikey)]
        if not preferred.empty:
            hits = preferred
    if hits.empty:
        raise ValueError(f"Could not resolve compound mapping for {display}")
    row = hits.iloc[0]
    return {
        "ChemicalName": display,
        "ChemicalID_std": row.get("pert_id", ""),
        "smiles": row.get("canonical_smiles", ""),
        "standard_inchikey": row.get("inchi_key", ""),
        "smiles_source": "compoundinfo_beta",
        "compound_mapping_source": "compoundinfo_beta_alias_or_name_match",
        "compound_interpretation_note": "",
    }


def add_gene_mapping_by_symbol(df: pd.DataFrame, symbol_col: str = "GeneSymbol") -> pd.DataFrame:
    gene = load_gene_reference()
    out = df.copy()
    out["GeneSymbol_norm"] = out[symbol_col].astype(str).str.upper()
    mapped = out.merge(
        gene[["GeneID_std", "GeneSymbol", "GeneSymbol_norm", "feature_space", "has_sequence", "gene_sequence"]],
        on="GeneSymbol_norm",
        how="left",
        suffixes=("_source", ""),
    )
    mapped["gene_mapping_status"] = np.where(mapped["gene_sequence"].notna(), "mapped_sequence", "unmapped")
    mapped["in_l1000_978"] = mapped["feature_space"].eq("landmark")
    return mapped


def first_symbol(value: str) -> str:
    value = str(value or "").strip()
    if not value or value.lower() == "nan":
        return ""
    return re.split(r"\s*///\s*|[;,|]", value)[0].strip().upper()


def finalize_events(df: pd.DataFrame, event_out: Path, direct_out: Path) -> pd.DataFrame:
    df = df.copy()
    df["event_id"] = np.arange(len(df), dtype=int)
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
    df[event_cols].to_csv(event_out, index=False)
    direct = df[df["gene_sequence"].notna() & df["smiles"].notna()].copy()
    direct[event_cols].to_csv(direct_out, index=False)
    return direct[event_cols]


def collapse_by_gene(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["GeneID_std"].astype(str).ne("")].copy()
    df["abs_logFC"] = df["logFC"].abs()
    return (
        df.sort_values(["dataset_id", "GeneID_std", "FDR", "abs_logFC"], ascending=[True, True, True, False])
        .groupby(["dataset_id", "GeneID_std"], sort=False)
        .head(1)
        .drop(columns=["abs_logFC"], errors="ignore")
    )


def build_gse91395() -> tuple[pd.DataFrame, dict[str, object]]:
    df = read_xlsx_sheet1(RAW / "GSE91395_Pan-Cell_TSA_Response_Read_Counts.xlsx")
    control_cols = ["MCF7 DMSO 1", "MCF7 DMSO 2", "MCF7 DMSO 3"]
    treated_cols = ["MCF7 TSA 1", "MCF7 TSA 2", "MCF7 TSA 3"]
    for col in control_cols + treated_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["GeneSymbol_source"] = df["Probe_ID"].astype(str).str.replace(r"_\d+$", "", regex=True)
    mapped = add_gene_mapping_by_symbol(df.rename(columns={"GeneSymbol_source": "GeneSymbol"}), "GeneSymbol")
    control = np.log2(mapped[control_cols].to_numpy(float) + 1.0)
    treated = np.log2(mapped[treated_cols].to_numpy(float) + 1.0)
    mapped["logFC"] = np.nanmean(treated, axis=1) - np.nanmean(control, axis=1)
    pvals = stats.ttest_ind(treated, control, axis=1, equal_var=False, nan_policy="omit").pvalue
    pvals = np.nan_to_num(pvals, nan=1.0, posinf=1.0, neginf=1.0)
    mapped["pvalue"] = pvals
    mapped["FDR"] = multipletests(pvals, method="fdr_bh")[1]
    mapped["external_direction"] = np.where(mapped["logFC"] >= 0, "up", "down")
    mapped["mean_control_expression"] = np.nanmean(control, axis=1)
    mapped["mean_treated_expression"] = np.nanmean(treated, axis=1)
    for key, value in compound_mapping(
        ["trichostatin-a", "trichostatin"], "Trichostatin A", prefer_inchikey="RTKIYFITIVXBLE-QEQCGCAPSA-N"
    ).items():
        mapped[key] = value
    mapped["dataset_id"] = "GSE91395_MCF7_TrichostatinA_pan_cell"
    mapped["cell_line"] = "MCF7"
    mapped["source_accession"] = "GSE91395"
    mapped["source_pmid"] = "28542535"
    mapped["assay_type"] = "TempO-Seq targeted whole-transcriptome read-count table"
    mapped["contrast"] = "MCF7 TSA vs DMSO, 3 vs 3"
    mapped["de_method"] = "log2_count_plus1_welch_ttest_3_control_vs_3_treated"
    mapped["de_method_note"] = "Uses provided read-count table; no DESeq2 size-factor model in this lightweight audit."
    mapped["de_significant_fdr_0_05"] = mapped["FDR"] <= 0.05
    mapped["de_strong_fdr_0_05_abs_logfc_0_5"] = (mapped["FDR"] <= 0.05) & (mapped["logFC"].abs() >= 0.5)
    mapped["de_very_strong_fdr_0_05_abs_logfc_1_0"] = (mapped["FDR"] <= 0.05) & (mapped["logFC"].abs() >= 1.0)
    collapsed = collapse_by_gene(mapped)
    direct = finalize_events(collapsed, GSE91395_EVENTS, GSE91395_DIRECT)
    qc = {
        "source": "GSE91395",
        "raw_probe_rows": int(len(df)),
        "collapsed_gene_rows": int(len(collapsed)),
        "direct_predictable_rows": int(len(direct)),
        "control_cols": control_cols,
        "treated_cols": treated_cols,
    }
    return direct, qc


def build_gse26917() -> tuple[pd.DataFrame, dict[str, object]]:
    _, matrix = read_series_matrix(RAW / "GSE26917_series_matrix.txt.gz")
    annot = read_platform_table(RAW / "GPL6480.annot.gz")
    annot = annot[["ID", "Gene symbol", "Gene ID"]].copy()
    annot["GeneSymbol"] = annot["Gene symbol"].map(first_symbol)
    df = matrix.merge(annot, left_on="ID_REF", right_on="ID", how="left")
    sample_groups = {
        "G1": (["GSM662816", "GSM662817", "GSM662818"], ["GSM662819", "GSM662820", "GSM662821"]),
        "S": (["GSM662822", "GSM662823", "GSM662824"], ["GSM662825", "GSM662826", "GSM662827"]),
        "G2M": (["GSM662828", "GSM662829", "GSM662830"], ["GSM662831", "GSM662832", "GSM662833"]),
        "Unsynchronised": (["GSM662834", "GSM662835", "GSM662836"], ["GSM662837", "GSM662838", "GSM662839"]),
    }
    for cols in sample_groups.values():
        for col in cols[0] + cols[1]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    compound = compound_mapping(
        ["benzo(a)pyrene"], "Benzo(a)pyrene", prefer_inchikey="FMMWHPNWAFZXNH-UHFFFAOYSA-N"
    )
    frames = []
    for phase, (control_cols, treated_cols) in sample_groups.items():
        sub = df.copy()
        mapped = add_gene_mapping_by_symbol(sub, "GeneSymbol")
        control = mapped[control_cols].to_numpy(float)
        treated = mapped[treated_cols].to_numpy(float)
        # GSE26917 matrix values are natural log-ratios to universal reference.
        # Difference of log-ratios gives treated-control on natural-log scale.
        mapped["logFC"] = (np.nanmean(treated, axis=1) - np.nanmean(control, axis=1)) / math.log(2)
        pvals = stats.ttest_ind(treated, control, axis=1, equal_var=False, nan_policy="omit").pvalue
        pvals = np.nan_to_num(pvals, nan=1.0, posinf=1.0, neginf=1.0)
        mapped["pvalue"] = pvals
        mapped["FDR"] = multipletests(pvals, method="fdr_bh")[1]
        mapped["external_direction"] = np.where(mapped["logFC"] >= 0, "up", "down")
        mapped["mean_control_expression"] = np.nanmean(control, axis=1)
        mapped["mean_treated_expression"] = np.nanmean(treated, axis=1)
        for key, value in compound.items():
            mapped[key] = value
        mapped["dataset_id"] = f"GSE26917_MCF7_BaP_{phase}_12h"
        mapped["cell_line"] = "MCF7"
        mapped["source_accession"] = "GSE26917"
        mapped["source_pmid"] = "21714911"
        mapped["assay_type"] = "Agilent GPL6480 two-color LOWESS natural log-ratio matrix"
        mapped["contrast"] = f"MCF7 {phase} BaP 2.5uM 12h vs DMSO"
        mapped["de_method"] = "treated_vs_control_logratio_welch_ttest_3_control_vs_3_treated"
        mapped["de_method_note"] = (
            "Series matrix contains natural log-ratios to universal human reference RNA; "
            "reported logFC is treated-control delta converted to log2 scale. "
            "Unsynchronised contrast is primary; synchronized phases are context strata."
        )
        mapped["compound_interpretation_note"] = "BaP exact-cell MCF7 source; cell-cycle synchronization is a major context variable."
        mapped["de_significant_fdr_0_05"] = mapped["FDR"] <= 0.05
        mapped["de_strong_fdr_0_05_abs_logfc_0_5"] = (mapped["FDR"] <= 0.05) & (mapped["logFC"].abs() >= 0.5)
        mapped["de_very_strong_fdr_0_05_abs_logfc_1_0"] = (mapped["FDR"] <= 0.05) & (mapped["logFC"].abs() >= 1.0)
        frames.append(collapse_by_gene(mapped))
    out = pd.concat(frames, ignore_index=True)
    direct = finalize_events(out, GSE26917_EVENTS, GSE26917_DIRECT)
    qc = {
        "source": "GSE26917",
        "raw_probe_rows": int(len(matrix)),
        "collapsed_phase_gene_rows": int(len(out)),
        "direct_predictable_rows": int(len(direct)),
        "primary_phase": "Unsynchronised",
        "phases": list(sample_groups),
    }
    return direct, qc


def summarize(df: pd.DataFrame) -> dict[str, object]:
    strong = df[df["de_strong_fdr_0_05_abs_logfc_0_5"]]
    very = df[df["de_very_strong_fdr_0_05_abs_logfc_1_0"]]
    return {
        "events": int(len(df)),
        "direction_all": df["external_direction"].value_counts().to_dict(),
        "strong_fdr05_abs05": int(len(strong)),
        "strong_direction": strong["external_direction"].value_counts().to_dict(),
        "very_strong_fdr05_abs10": int(len(very)),
        "very_strong_direction": very["external_direction"].value_counts().to_dict(),
    }


def main() -> None:
    gse91395, qc91395 = build_gse91395()
    gse26917, qc26917 = build_gse26917()
    combined = pd.concat([gse91395, gse26917], ignore_index=True)
    combined.to_csv(COMBINED_DIRECT, index=False)
    qc = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gse91395": {**qc91395, "summary": summarize(gse91395)},
        "gse26917": {**qc26917, "summary": summarize(gse26917)},
        "combined": summarize(combined),
        "by_dataset": {k: summarize(v) for k, v in combined.groupby("dataset_id")},
        "outputs": {
            "gse91395_events": str(GSE91395_EVENTS),
            "gse91395_direct": str(GSE91395_DIRECT),
            "gse26917_events": str(GSE26917_EVENTS),
            "gse26917_direct": str(GSE26917_DIRECT),
            "combined_direct": str(COMBINED_DIRECT),
            "qc": str(QC_OUT),
            "doc": str(DOC_OUT),
        },
    }
    QC_OUT.write_text(json.dumps(qc, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# More exact-cell external DE v1",
        "",
        "## 新增数据源",
        "",
        "- `GSE91395`: MCF7 TSA vs DMSO, TempO-Seq read-count table, 3 vs 3。",
        "- `GSE26917`: MCF7 BaP vs DMSO, Agilent two-color log-ratio matrix, 3 vs 3 within each cell-cycle phase。",
        "- `GSE26917` 的 unsynchronised 作为 primary；G1/S/G2M 只作为 context strata，因为同步细胞周期本身是强上下文变量。",
        "",
        "## 统计",
        "",
        "| source | n | up/down | strong FDR<=0.05 abs>=0.5 | very strong abs>=1.0 |",
        "| --- | ---: | --- | ---: | ---: |",
        f"| GSE91395 | {qc['gse91395']['summary']['events']} | {qc['gse91395']['summary']['direction_all']} | {qc['gse91395']['summary']['strong_fdr05_abs05']} | {qc['gse91395']['summary']['very_strong_fdr05_abs10']} |",
        f"| GSE26917 | {qc['gse26917']['summary']['events']} | {qc['gse26917']['summary']['direction_all']} | {qc['gse26917']['summary']['strong_fdr05_abs05']} | {qc['gse26917']['summary']['very_strong_fdr05_abs10']} |",
        "",
        "## 边界",
        "",
        "- GSE91395 使用轻量 log2(count+1) Welch t-test，尚未做 DESeq2/edgeR；适合第一轮 audit，不宜夸大。",
        "- GSE26917 是 two-color log-ratio；可以比较同 phase 的 BaP vs DMSO，但 cell-cycle synchronization 是强 domain/context variable。",
    ]
    DOC_OUT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
