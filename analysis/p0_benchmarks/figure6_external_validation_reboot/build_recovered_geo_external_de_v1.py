#!/usr/bin/env python3
"""Build external DE/event tables for newly recovered GEO sources.

Sources:
- GSE9008: A549 resveratrol, GPL570 MAS5 expression, 1 control + 3 treated.
- GSE2584: MCF7 5-fluorouracil, two-channel cDNA log-ratios, IC50/IC80 time-course.

These are external-label candidates. GSE9008 is explicitly low-power because it
has one control sample; GSE2584 provides replicated two-channel log-ratio
contrasts and is more useful for Figure 6.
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
OLD = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
RAW = OLD / "external_de_raw"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")

GSE9008_EVENTS = REBOOT / "figure6_external_de_gse9008_a549_resveratrol_events_v1.csv"
GSE9008_DIRECT = REBOOT / "figure6_external_de_gse9008_a549_resveratrol_direct_predictable_v1.csv"
GSE2584_EVENTS = REBOOT / "figure6_external_de_gse2584_mcf7_5fu_events_v1.csv"
GSE2584_DIRECT = REBOOT / "figure6_external_de_gse2584_mcf7_5fu_direct_predictable_v1.csv"
COMBINED_DIRECT = REBOOT / "figure6_external_de_recovered_geo_direct_predictable_combined_v1.csv"
QC_OUT = REBOOT / "figure6_external_de_recovered_geo_v1_qc.json"
DOC_OUT = REBOOT / "FIGURE6_RECOVERED_GEO_EXTERNAL_DE_V1_CN.md"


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
    df = pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", dtype=str).replace("null", np.nan)
    return meta, df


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


def first_symbol(x: str) -> str:
    x = str(x or "").strip()
    if not x or x.lower() == "nan":
        return ""
    x = x.split("///")[0].strip()
    x = x.split(";")[0].strip()
    return x.upper()


def compound_mapping(search_terms: list[str], display: str) -> dict[str, str]:
    compounds = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    search = (compounds["cmap_name"] + " " + compounds["compound_aliases"]).str.lower()
    mask = pd.Series(False, index=compounds.index)
    for term in search_terms:
        mask = mask | search.str.contains(term.lower(), regex=False)
    hit = compounds[mask & compounds["canonical_smiles"].ne("")].head(1)
    if hit.empty:
        raise ValueError(f"Could not resolve compound mapping for {display}")
    row = hit.iloc[0]
    return {
        "ChemicalName": display,
        "ChemicalID_std": row.get("pert_id", ""),
        "smiles": row.get("canonical_smiles", ""),
        "standard_inchikey": row.get("inchi_key", ""),
    }


def add_direct_mapping(df: pd.DataFrame) -> pd.DataFrame:
    gene_info = pd.read_csv(GENE_INFO, dtype=str).rename(
        columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol"}
    )
    gene_info["GeneSymbol_norm"] = gene_info["GeneSymbol"].astype(str).str.upper()
    with open(GENE_SEQUENCES, encoding="utf-8") as handle:
        sequences = json.load(handle)
    seq_df = pd.DataFrame([{"GeneID_std": str(k), "gene_sequence": v} for k, v in sequences.items()])
    out = df.copy()
    out["GeneSymbol_norm"] = out["GeneSymbol"].astype(str).str.upper()
    out = out.merge(
        gene_info[["GeneID_std", "GeneSymbol_norm", "feature_space", "has_sequence"]],
        on="GeneSymbol_norm",
        how="left",
    )
    out = out.merge(seq_df, on="GeneID_std", how="left")
    out["gene_mapping_status"] = np.where(out["gene_sequence"].notna(), "mapped_sequence", "unmapped")
    out["event_id"] = np.arange(len(out), dtype=int)
    return out


def collapse_by_gene(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["GeneSymbol"].astype(str).ne("")].copy()
    df["abs_logFC"] = df["logFC"].abs()
    df = df.sort_values(["dataset_id", "GeneSymbol", "FDR", "abs_logFC"], ascending=[True, True, True, False])
    rows = []
    for _, group in df.groupby(["dataset_id", "GeneSymbol"], sort=False):
        rows.append(group.iloc[0])
    return pd.DataFrame(rows).drop(columns=["abs_logFC"], errors="ignore")


def build_gse9008() -> tuple[pd.DataFrame, dict[str, object]]:
    _, matrix = read_series_matrix(RAW / "GSE9008_series_matrix.txt.gz")
    annot = read_platform_table(RAW / "GPL570.annot.gz")
    annot = annot[["ID", "Gene symbol", "Gene ID", "Gene title"]].copy()
    annot["GeneSymbol"] = annot["Gene symbol"].map(first_symbol)
    sample_cols = ["GSM228717", "GSM228718", "GSM228719", "GSM228720"]
    df = matrix.merge(annot, left_on="ID_REF", right_on="ID", how="left")
    for col in sample_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["GeneSymbol"].ne("")].copy()
    control = "GSM228717"
    treated = ["GSM228718", "GSM228719", "GSM228720"]
    treated_values = np.log2(df[treated].astype(float) + 1.0)
    control_values = np.log2(df[control].astype(float) + 1.0)
    deltas = treated_values.sub(control_values, axis=0)
    df["logFC"] = deltas.mean(axis=1)
    pvals = []
    for _, row in deltas.iterrows():
        vals = row.to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) >= 2 and np.nanstd(vals, ddof=1) > 0:
            pvals.append(float(stats.ttest_1samp(vals, 0.0).pvalue))
        else:
            pvals.append(1.0)
    df["pvalue"] = pvals
    df["FDR"] = multipletests(np.nan_to_num(df["pvalue"].to_numpy(float), nan=1.0), method="fdr_bh")[1]
    df["external_direction"] = np.where(df["logFC"] >= 0, "up", "down")
    df["mean_control"] = control_values
    df["mean_treated"] = treated_values.mean(axis=1)
    compound = compound_mapping(["resveratrol"], "Resveratrol")
    for key, value in compound.items():
        df[key] = value
    df["dataset_id"] = "GSE9008_A549_Resveratrol_48h"
    df["cell_line"] = "A549"
    df["source_accession"] = "GSE9008"
    df["source_pmid"] = "18089832"
    df["assay_type"] = "Affymetrix GPL570 MAS5 series matrix"
    df["de_method"] = "treated_replicate_vs_single_control_log2_delta_one_sample_ttest_low_power"
    df["contrast"] = "A549 resveratrol 25uM 48h vs ethanol control"
    out = collapse_by_gene(df)
    return out, {
        "source": "GSE9008_A549_Resveratrol_48h",
        "platform": "GPL570",
        "control_samples": [control],
        "treated_samples": treated,
        "label_power": "low_power_single_control",
        "n_probe_rows": int(len(matrix)),
        "n_gene_rows": int(out["GeneSymbol"].nunique()),
    }


def build_gse2584_platform(
    matrix_path: Path,
    annot_path: Path,
    platform: str,
    dose: str,
    controls: list[str],
    time_to_treated: dict[str, list[str]],
    symbol_col: str,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    _, matrix = read_series_matrix(matrix_path)
    annot = read_platform_table(annot_path)
    annot = annot[["ID", symbol_col]].copy()
    annot["GeneSymbol"] = annot[symbol_col].map(first_symbol)
    df = matrix.merge(annot, left_on="ID_REF", right_on="ID", how="left")
    sample_cols = controls + [s for vals in time_to_treated.values() for s in vals]
    for col in sample_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    rows = []
    qcs = []
    compound = compound_mapping(["fluorouracil", "5-fluorouracil", "5-fu"], "Fluorouracil")
    for time_label, treated in time_to_treated.items():
        sub = df.copy()
        control_values = sub[controls].astype(float)
        treated_values = sub[treated].astype(float)
        sub["logFC"] = treated_values.mean(axis=1) - control_values.mean(axis=1)
        pvals = []
        for (_, c_row), (_, t_row) in zip(control_values.iterrows(), treated_values.iterrows(), strict=False):
            c = c_row.to_numpy(dtype=float)
            t = t_row.to_numpy(dtype=float)
            c = c[np.isfinite(c)]
            t = t[np.isfinite(t)]
            if len(c) >= 2 and len(t) >= 2:
                p = stats.ttest_ind(t, c, equal_var=False).pvalue
                pvals.append(float(p) if np.isfinite(p) else 1.0)
            else:
                pvals.append(1.0)
        sub["pvalue"] = pvals
        sub["FDR"] = multipletests(np.nan_to_num(sub["pvalue"].to_numpy(float), nan=1.0), method="fdr_bh")[1]
        sub["external_direction"] = np.where(sub["logFC"] >= 0, "up", "down")
        sub["mean_control_logratio"] = control_values.mean(axis=1)
        sub["mean_treated_logratio"] = treated_values.mean(axis=1)
        for key, value in compound.items():
            sub[key] = value
        sub["dataset_id"] = f"GSE2584_MCF7_5FU_{dose}_{time_label}"
        sub["cell_line"] = "MCF7"
        sub["source_accession"] = "GSE2584"
        sub["source_pmid"] = "16557594"
        sub["assay_type"] = f"two-channel cDNA microarray log-ratio {platform}"
        sub["de_method"] = "treated_vs_control_logratio_welch_ttest_two_controls_two_treated"
        sub["contrast"] = f"MCF7 5-FU {dose} {time_label} vs untreated control"
        collapsed = collapse_by_gene(sub)
        rows.append(collapsed)
        qcs.append(
            {
                "source": f"GSE2584_MCF7_5FU_{dose}_{time_label}",
                "platform": platform,
                "control_samples": controls,
                "treated_samples": treated,
                "label_power": "replicated_two_channel_logratio",
                "n_probe_rows": int(len(matrix)),
                "n_gene_rows": int(collapsed["GeneSymbol"].nunique()),
            }
        )
    return pd.concat(rows, ignore_index=True), qcs


def build_gse2584() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    ic80, qc80 = build_gse2584_platform(
        RAW / "GSE2584-GPL1998_series_matrix.txt.gz",
        RAW / "GPL1998.annot.gz",
        "GPL1998",
        "IC80",
        ["GSM49727", "GSM101975"],
        {
            "8h": ["GSM49728", "GSM101976"],
            "24h": ["GSM49729", "GSM101977"],
            "48h": ["GSM49730", "GSM101978"],
        },
        "Gene symbol",
    )
    ic50, qc50 = build_gse2584_platform(
        RAW / "GSE2584-GPL1999_series_matrix.txt.gz",
        RAW / "GPL1999_family.soft.gz",
        "GPL1999",
        "IC50",
        ["GSM49719", "GSM49723"],
        {
            "8h": ["GSM49720", "GSM49724"],
            "24h": ["GSM49721", "GSM49725"],
            "48h": ["GSM49722", "GSM49726"],
        },
        "GENE NAME",
    )
    return pd.concat([ic50, ic80], ignore_index=True), qc50 + qc80


def write_outputs() -> None:
    gse9008, qc9008 = build_gse9008()
    gse2584, qc2584 = build_gse2584()

    gse9008_mapped = add_direct_mapping(gse9008)
    gse2584_mapped = add_direct_mapping(gse2584)
    direct9008 = gse9008_mapped[gse9008_mapped["gene_sequence"].notna()].copy()
    direct2584 = gse2584_mapped[gse2584_mapped["gene_sequence"].notna()].copy()
    combined = pd.concat([direct9008, direct2584], ignore_index=True)
    combined["event_id"] = np.arange(len(combined), dtype=int)

    event_cols = [
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "ID_REF",
        "logFC",
        "pvalue",
        "FDR",
        "external_direction",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "smiles",
        "standard_inchikey",
        "ChemicalID_std",
    ]
    gse9008[event_cols].to_csv(GSE9008_EVENTS, index=False)
    gse2584[event_cols].to_csv(GSE2584_EVENTS, index=False)

    direct_cols = [
        "event_id",
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std",
        "gene_sequence",
        "smiles",
        "standard_inchikey",
        "ChemicalID_std",
        "logFC",
        "pvalue",
        "FDR",
        "external_direction",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
    ]
    direct9008[direct_cols].to_csv(GSE9008_DIRECT, index=False)
    direct2584[direct_cols].to_csv(GSE2584_DIRECT, index=False)
    combined[direct_cols].to_csv(COMBINED_DIRECT, index=False)

    def summarize(df: pd.DataFrame, name: str) -> dict[str, object]:
        direct = df[df["gene_sequence"].notna()]
        strong = direct[(direct["FDR"] <= 0.05) & (direct["logFC"].abs() >= 0.5)]
        very = direct[(direct["FDR"] <= 0.05) & (direct["logFC"].abs() >= 1.0)]
        return {
            "name": name,
            "events": int(len(df)),
            "direct_predictable": int(len(direct)),
            "direction_all": direct["external_direction"].value_counts().to_dict(),
            "strong_fdr05_abs05": int(len(strong)),
            "strong_direction": strong["external_direction"].value_counts().to_dict(),
            "very_strong_fdr05_abs10": int(len(very)),
            "very_strong_direction": very["external_direction"].value_counts().to_dict(),
        }

    qc = {
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "source_qc": [qc9008, *qc2584],
        "summary": [
            summarize(gse9008_mapped, "GSE9008_A549_Resveratrol"),
            summarize(gse2584_mapped, "GSE2584_MCF7_5FU"),
            summarize(combined, "combined_recovered_geo"),
        ],
        "notes": [
            "GSE9008 has one control and three treated samples; use as low-power direction audit only.",
            "GSE2584 has replicated control/treatment log-ratio contrasts across IC50/IC80 and 8h/24h/48h.",
            "All outputs are external-label candidates; final Figure 6 still requires DIRECT inference and label-quality sensitivity.",
        ],
    }
    QC_OUT.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Recovered GEO external DE v1",
        "",
        "## 做了什么",
        "",
        "把 NCBI/GEO 恢复出的两个 primary source 转为 DIRECT 可预测的外部标签候选表：",
        "",
        "- `GSE2584`: MCF7 / 5-Fluorouracil，IC50 和 IC80，8h/24h/48h。",
        "- `GSE9008`: A549 / Resveratrol，48h。",
        "",
        "## 关键边界",
        "",
        "- `GSE2584` 是更稳的数据源：每个 dose-time contrast 有 2 control + 2 treated log-ratio samples。",
        "- `GSE9008` 只有 1 control + 3 treated，不能作为强统计 benchmark，只能作为低功效方向审计。",
        "",
        "## 输出",
        "",
        f"- `{GSE2584_EVENTS.name}`",
        f"- `{GSE2584_DIRECT.name}`",
        f"- `{GSE9008_EVENTS.name}`",
        f"- `{GSE9008_DIRECT.name}`",
        f"- `{COMBINED_DIRECT.name}`",
        f"- `{QC_OUT.name}`",
        "",
        "## 当前统计",
        "",
        "| source | events | DIRECT-predictable | direction | strong FDR<=0.05 abs>=0.5 | very strong abs>=1.0 |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for item in qc["summary"]:
        md.append(
            f"| {item['name']} | {item['events']} | {item['direct_predictable']} | "
            f"{item['direction_all']} | {item['strong_fdr05_abs05']} | {item['very_strong_fdr05_abs10']} |"
        )
    DOC_OUT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    write_outputs()
