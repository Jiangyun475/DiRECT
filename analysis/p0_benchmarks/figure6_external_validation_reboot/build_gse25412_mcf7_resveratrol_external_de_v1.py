#!/usr/bin/env python3
"""Build GSE25412 MCF7 resveratrol external DE tables.

Primary design:
- exact cell line: MCF7
- single compound: resveratrol
- true expression profiling: Affymetrix Human Gene 1.0 ST array
- two independent contrasts: 150 uM vs vehicle and 250 uM vs vehicle
- 3 biological replicate arrays per condition

The GEO sample titles say "mM", but the treatment protocol says 150/250 uM.
The protocol is used as the authoritative dose annotation and the conflict is
recorded in the provenance note.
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
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
RAW = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation/external_de_raw"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")

EVENTS_OUT = REBOOT / "figure6_external_de_gse25412_mcf7_resveratrol_events_v1.csv"
DIRECT_OUT = REBOOT / "figure6_external_de_gse25412_mcf7_resveratrol_direct_predictable_v1.csv"
SAMPLE_OUT = REBOOT / "figure6_external_de_gse25412_mcf7_resveratrol_sample_manifest_v1.csv"
PROBE_MAP_OUT = REBOOT / "figure6_external_de_gse25412_gpl6244_probe_gene_map_v1.csv"
QC_OUT = REBOOT / "figure6_external_de_gse25412_mcf7_resveratrol_v1_qc.json"
DOC_OUT = REBOOT / "FIGURE6_GSE25412_MCF7_RESVERATROL_EXTERNAL_DE_V1_CN.md"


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
    matrix = pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", dtype=str).replace("null", np.nan)
    return meta, matrix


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
    if not rows:
        raise ValueError(f"No platform table found in {path}")
    return pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", dtype=str).fillna("")


def normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def split_tokens(value: str) -> list[str]:
    value = str(value or "")
    if not value or value.lower() == "nan":
        return []
    parts = re.split(r"\s*///\s*|\s*//\s*|[;,|]", value)
    return [p.strip() for p in parts if p.strip()]


def load_gene_reference() -> tuple[pd.DataFrame, dict[str, dict[str, str]], dict[str, str], set[str]]:
    gene = pd.read_csv(GENE_INFO, dtype=str).fillna("")
    gene = gene.rename(columns={"gene_id": "GeneID_std", "gene_symbol": "GeneSymbol"})
    gene["GeneID_std"] = gene["GeneID_std"].astype(str)
    gene["GeneSymbol_norm"] = gene["GeneSymbol"].astype(str).str.upper()
    with open(GENE_SEQUENCES, encoding="utf-8") as handle:
        seqs = json.load(handle)
    seq_df = pd.DataFrame([{"GeneID_std": str(k), "gene_sequence": v} for k, v in seqs.items()])
    gene = gene.merge(seq_df, on="GeneID_std", how="left")
    by_id = gene.set_index("GeneID_std", drop=False)[
        ["GeneID_std", "GeneSymbol", "GeneSymbol_norm", "feature_space", "has_sequence", "gene_sequence"]
    ].to_dict(orient="index")
    symbol_to_id = (
        gene.drop_duplicates("GeneSymbol_norm")
        .set_index("GeneSymbol_norm")["GeneID_std"]
        .astype(str)
        .to_dict()
    )
    return gene, by_id, symbol_to_id, set(symbol_to_id)


def first_matching_gene(
    values: list[str],
    by_id: dict[str, dict[str, str]],
    symbol_to_id: dict[str, str],
    known_symbols: set[str],
) -> tuple[str, str, str]:
    for value in values:
        ids = re.findall(r"\b\d{1,9}\b", str(value))
        for gid in ids:
            if gid in by_id:
                rec = by_id[gid]
                return gid, str(rec["GeneSymbol"]), "entrez_gene_id"
    for value in values:
        for token in split_tokens(value):
            norm = token.upper()
            if norm in known_symbols:
                gid = symbol_to_id[norm]
                rec = by_id[gid]
                return gid, str(rec["GeneSymbol"]), "gene_symbol"
    return "", "", "unmapped"


def build_probe_map(platform_path: Path) -> pd.DataFrame:
    annot = read_platform_table(platform_path)
    gene_ref, by_id, symbol_to_id, known_symbols = load_gene_reference()
    norm_to_col = {normalize_col(c): c for c in annot.columns}
    symbol_col = next(
        (norm_to_col[k] for k in ("genesymbol", "genesymbols", "symbol") if k in norm_to_col),
        "",
    )
    geneid_col = next(
        (norm_to_col[k] for k in ("geneid", "entrezgene", "entrezgeneid") if k in norm_to_col),
        "",
    )
    assignment_col = next(
        (c for c in annot.columns if normalize_col(c) in {"geneassignment", "geneassignments"}),
        "",
    )
    if "ID" not in annot.columns:
        raise ValueError(f"GPL6244 annotation lacks ID column. Columns={annot.columns.tolist()[:20]}")
    rows = []
    for _, row in annot.iterrows():
        values: list[str] = []
        source_cols = []
        for col in (geneid_col, symbol_col, assignment_col):
            if col and col in annot.columns:
                values.append(str(row[col]))
                source_cols.append(col)
        gid, symbol, status = first_matching_gene(values, by_id, symbol_to_id, known_symbols)
        rec = by_id.get(gid, {})
        rows.append(
            {
                "ID": str(row["ID"]),
                "GeneID_std": gid,
                "GeneSymbol": symbol,
                "feature_space": rec.get("feature_space", ""),
                "has_sequence": rec.get("has_sequence", ""),
                "gene_sequence": rec.get("gene_sequence", np.nan),
                "probe_gene_mapping_status": status,
                "mapping_source_columns": "|".join(source_cols),
                "raw_symbol_field": str(row[symbol_col]) if symbol_col else "",
                "raw_gene_id_field": str(row[geneid_col]) if geneid_col else "",
                "raw_assignment_field": str(row[assignment_col]) if assignment_col else "",
            }
        )
    probe_map = pd.DataFrame(rows)
    # Keep one probe per exact platform ID. Downstream gene-level collapse handles
    # many probes mapping to the same gene.
    probe_map = probe_map.drop_duplicates("ID")
    return probe_map


def resveratrol_mapping() -> dict[str, str]:
    comp = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    hits = comp[comp["cmap_name"].str.lower().eq("resveratrol") & comp["canonical_smiles"].ne("")].copy()
    if hits.empty:
        raise ValueError("No resveratrol structure found in compoundinfo_beta.")
    # Prefer the stereochemistry-specific LINCS record when available. The SMILES
    # itself has no explicit E/Z bond marks, so this is a provenance preference.
    trans = hits[hits["inchi_key"].eq("LUKBXSAWLPMMSZ-OWOJBTEDSA-N")]
    row = (trans if not trans.empty else hits).iloc[0]
    return {
        "ChemicalName": "Resveratrol",
        "ChemicalID_std": row.get("pert_id", ""),
        "smiles": row.get("canonical_smiles", ""),
        "standard_inchikey": row.get("inchi_key", ""),
        "smiles_source": "compoundinfo_beta",
        "compound_mapping_source": "exact_cmap_name_match_prefer_trans_resveratrol_if_available",
        "compound_interpretation_note": (
            "LINCS contains both non-stereospecific and trans-resveratrol InChIKey rows; "
            "GEO reports resveratrol from Sigma. Primary mapping prefers the trans-resveratrol row, "
            "while noting that the model SMILES does not encode E/Z stereochemistry explicitly."
        ),
    }


def sample_manifest(meta: dict[str, list[str]]) -> pd.DataFrame:
    accessions = meta["!Sample_geo_accession"]
    titles = meta.get("!Sample_title", [""] * len(accessions))
    chars_rows = meta.get("!Sample_characteristics_ch1", [])
    treatment = meta.get("!Sample_treatment_protocol_ch1", [""] * len(accessions))
    rows = []
    for i, gsm in enumerate(accessions):
        char_values = [row[i] for row in chars_rows if i < len(row)]
        title = titles[i]
        if gsm in {"GSM624008", "GSM624009", "GSM624010"}:
            group = "vehicle_control"
            dose = "0"
        elif gsm in {"GSM624011", "GSM624012", "GSM624013"}:
            group = "resveratrol_150uM"
            dose = "150uM"
        elif gsm in {"GSM624014", "GSM624015", "GSM624016"}:
            group = "resveratrol_250uM"
            dose = "250uM"
        else:
            group = "unknown"
            dose = ""
        rows.append(
            {
                "gsm": gsm,
                "title": title,
                "assigned_group": group,
                "dose_used_for_analysis": dose,
                "characteristics": " | ".join(char_values),
                "treatment_protocol": treatment[i] if i < len(treatment) else "",
                "dose_note": "sample title/source says mM; GEO treatment protocol says uM and is used here",
            }
        )
    return pd.DataFrame(rows)


def collapse_by_gene(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["GeneID_std"].astype(str).ne("")].copy()
    df["abs_logFC"] = df["logFC"].abs()
    df = df.sort_values(
        ["dataset_id", "GeneID_std", "FDR", "abs_logFC"],
        ascending=[True, True, True, False],
    )
    collapsed = df.groupby(["dataset_id", "GeneID_std"], sort=False).head(1).copy()
    return collapsed.drop(columns=["abs_logFC"], errors="ignore")


def build_contrast(
    matrix: pd.DataFrame,
    probe_map: pd.DataFrame,
    contrast_name: str,
    treated_cols: list[str],
    control_cols: list[str],
    dose: str,
) -> pd.DataFrame:
    df = matrix.merge(probe_map, left_on="ID_REF", right_on="ID", how="left")
    for col in control_cols + treated_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    control = df[control_cols].to_numpy(dtype=float)
    treated = df[treated_cols].to_numpy(dtype=float)
    logfc = np.nanmean(treated, axis=1) - np.nanmean(control, axis=1)
    test = stats.ttest_ind(treated, control, axis=1, equal_var=False, nan_policy="omit")
    pvals = np.nan_to_num(test.pvalue, nan=1.0, posinf=1.0, neginf=1.0)
    fdr = multipletests(pvals, method="fdr_bh")[1]
    out = df.copy()
    out["logFC"] = logfc
    out["pvalue"] = pvals
    out["FDR"] = fdr
    out["external_direction"] = np.where(out["logFC"] >= 0, "up", "down")
    out["mean_control_expression"] = np.nanmean(control, axis=1)
    out["mean_treated_expression"] = np.nanmean(treated, axis=1)
    for key, value in resveratrol_mapping().items():
        out[key] = value
    out["dataset_id"] = f"GSE25412_MCF7_Resveratrol_{dose}_48h"
    out["cell_line"] = "MCF7"
    out["source_accession"] = "GSE25412"
    out["source_pmid"] = "21850494"
    out["assay_type"] = "Affymetrix Human Gene 1.0 ST array GPL6244 series matrix"
    out["contrast"] = contrast_name
    out["de_method"] = "series_matrix_rma_log2_welch_ttest_3_control_vs_3_treated"
    out["de_method_note"] = (
        "GEO series matrix values treated as normalized log2/RMA expression. "
        "Control is 0.03% ethanol; sample title/source mM dose conflict resolved by protocol uM annotation."
    )
    out["de_significant_fdr_0_05"] = out["FDR"] <= 0.05
    out["de_strong_fdr_0_05_abs_logfc_0_5"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 0.5)
    out["de_very_strong_fdr_0_05_abs_logfc_1_0"] = (out["FDR"] <= 0.05) & (out["logFC"].abs() >= 1.0)
    return collapse_by_gene(out)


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


def main() -> None:
    series_path = RAW / "GSE25412_series_matrix.txt.gz"
    platform_path = RAW / "GPL6244.annot.gz"
    if not series_path.exists():
        raise FileNotFoundError(series_path)
    if not platform_path.exists():
        raise FileNotFoundError(platform_path)

    meta, matrix = read_series_matrix(series_path)
    samples = sample_manifest(meta)
    samples.to_csv(SAMPLE_OUT, index=False)

    probe_map = build_probe_map(platform_path)
    probe_map.to_csv(PROBE_MAP_OUT, index=False)

    control = ["GSM624008", "GSM624009", "GSM624010"]
    res150 = ["GSM624011", "GSM624012", "GSM624013"]
    res250 = ["GSM624014", "GSM624015", "GSM624016"]
    contrasts = [
        build_contrast(
            matrix,
            probe_map,
            "MCF7 resveratrol 150uM 48h vs 0.03% ethanol vehicle",
            res150,
            control,
            "150uM",
        ),
        build_contrast(
            matrix,
            probe_map,
            "MCF7 resveratrol 250uM 48h vs 0.03% ethanol vehicle",
            res250,
            control,
            "250uM",
        ),
    ]
    out = pd.concat(contrasts, ignore_index=True)
    out["in_l1000_978"] = out["feature_space"].eq("landmark")
    out["gene_mapping_status"] = np.where(out["gene_sequence"].notna(), "mapped_sequence", "unmapped")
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
        "probe_gene_mapping_status",
        "ID_REF",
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

    qc = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": "GSE25412",
        "platform": "GPL6244",
        "source_title": "Resveratrol induces downregulation of DNA repair genes in MCF7 human breast cancer cells.",
        "sample_design": {
            "control": control,
            "resveratrol_150uM": res150,
            "resveratrol_250uM": res250,
        },
        "dose_annotation_note": "GEO sample title/source fields say mM; treatment protocol says 150/250 uM and is used.",
        "probe_map": {
            "platform_rows": int(len(probe_map)),
            "mapped_probe_rows": int(probe_map["GeneID_std"].astype(str).ne("").sum()),
            "mapped_l1000_probe_rows": int(probe_map["feature_space"].eq("landmark").sum()),
        },
        "all_events": summarize(out),
        "direct_predictable": summarize(direct),
        "by_dataset": {k: summarize(v) for k, v in out.groupby("dataset_id")},
        "by_dataset_direct_predictable": {k: summarize(v) for k, v in direct.groupby("dataset_id")},
        "outputs": {
            "events": str(EVENTS_OUT),
            "direct": str(DIRECT_OUT),
            "sample_manifest": str(SAMPLE_OUT),
            "probe_map": str(PROBE_MAP_OUT),
            "qc": str(QC_OUT),
            "doc": str(DOC_OUT),
        },
    }
    QC_OUT.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# GSE25412 MCF7 resveratrol external DE v1",
        "",
        "## 构建规则",
        "",
        "- 细胞系：MCF7，exact-cell。",
        "- 化合物：resveratrol，结构来自 `compoundinfo_beta.txt`；优先使用 trans-resveratrol InChIKey 行，但保留 alias/立体化学风险备注。",
        "- 表达平台：GPL6244 Affymetrix Human Gene 1.0 ST array series matrix。",
        "- 样本：vehicle 3 个、150 uM 3 个、250 uM 3 个。",
        "- 标签：直接用 series matrix 归一化表达值做 treated-control logFC；Welch t-test + BH FDR。",
        "- 注意：样本 title/source 写 mM，但 treatment protocol 写 150/250 uM；本文档按 protocol 记录为 uM。",
        "",
        "## 统计",
        "",
        "| table | n | up/down | strong FDR<=0.05 abs>=0.5 | very strong abs>=1.0 |",
        "| --- | ---: | --- | ---: | ---: |",
        f"| all | {qc['all_events']['events']} | {qc['all_events']['direction_all']} | {qc['all_events']['strong_fdr05_abs05']} | {qc['all_events']['very_strong_fdr05_abs10']} |",
        f"| DIRECT-predictable | {qc['direct_predictable']['events']} | {qc['direct_predictable']['direction_all']} | {qc['direct_predictable']['strong_fdr05_abs05']} | {qc['direct_predictable']['very_strong_fdr05_abs10']} |",
        "",
        "## 输出",
        "",
        f"- events: `{EVENTS_OUT.name}`",
        f"- DIRECT input: `{DIRECT_OUT.name}`",
        f"- sample manifest: `{SAMPLE_OUT.name}`",
        f"- probe map: `{PROBE_MAP_OUT.name}`",
        f"- QC: `{QC_OUT.name}`",
    ]
    DOC_OUT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
