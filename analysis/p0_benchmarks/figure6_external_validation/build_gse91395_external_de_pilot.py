#!/usr/bin/env python3
"""Build a pilot external-DE table for GSE91395 MCF7/TSA.

This is a dependency-light pilot parser. It reads the GEO processed XLSX with
the Python standard library because the current environment does not have
openpyxl. The DE statistics are intended for feasibility and DIRECT-interface
testing only; manuscript-final statistics should be regenerated with DESeq2 or
edgeR from the same count table.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
RAW = OUT / "external_de_raw/GSE91395_Pan-Cell_TSA_Response_Read_Counts.xlsx"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")

EVENTS_OUT = OUT / "figure6_external_de_gse91395_mcf7_tsa_events_pilot.csv"
DIRECT_OUT = OUT / "figure6_external_de_gse91395_mcf7_tsa_direct_predictable_pilot.csv"
QC_OUT = OUT / "figure6_external_de_gse91395_mcf7_tsa_qc_pilot.json"

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def cell_ref_to_col(cell_ref: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    col = 0
    for ch in letters:
        col = col * 26 + ord(ch) - ord("A") + 1
    return col - 1


def load_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root.findall(NS + "si"):
        strings.append("".join(t.text or "" for t in si.iter(NS + "t")))
    return strings


def read_xlsx_first_sheet(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        shared = load_shared_strings(zf)
        rows: list[list[Any]] = []
        with zf.open("xl/worksheets/sheet1.xml") as handle:
            for _, elem in ET.iterparse(handle, events=("end",)):
                if elem.tag != NS + "row":
                    continue
                values: dict[int, Any] = {}
                for c in elem.findall(NS + "c"):
                    ref = c.attrib.get("r", "")
                    if not ref:
                        continue
                    col = cell_ref_to_col(ref)
                    value_node = c.find(NS + "v")
                    if value_node is None:
                        value: Any = ""
                    else:
                        value = value_node.text
                        if c.attrib.get("t") == "s" and value not in ("", None):
                            value = shared[int(value)]
                    values[col] = value
                if values:
                    max_col = max(values)
                    rows.append([values.get(i, "") for i in range(max_col + 1)])
                elem.clear()
    header = [str(x) for x in rows[0]]
    width = len(header)
    body = [row + [""] * (width - len(row)) for row in rows[1:]]
    return pd.DataFrame(body, columns=header)


def get_compound_mapping() -> dict[str, str]:
    compounds = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    search_cols = ["cmap_name", "compound_aliases"]
    mask = pd.Series(False, index=compounds.index)
    for col in search_cols:
        mask = mask | compounds[col].str.lower().str.replace("-", " ", regex=False).str.contains(
            "trichostatin a", regex=False
        )
    hit = compounds[mask & compounds["canonical_smiles"].ne("")].head(1)
    if hit.empty:
        raise ValueError("Could not resolve trichostatin A in compoundinfo_beta.txt")
    row = hit.iloc[0]
    return {
        "ChemicalName": "Trichostatin A",
        "smiles": row["canonical_smiles"],
        "standard_inchikey": row.get("inchi_key", ""),
        "ChemicalID_std": row.get("pert_id", ""),
    }


def median_ratio_size_factors(counts: pd.DataFrame) -> pd.Series:
    arr = counts.astype(float).to_numpy()
    positive = np.all(arr > 0, axis=1)
    if positive.sum() < 100:
        positive = np.all((arr + 1.0) > 0, axis=1)
        arr_for_geo = arr + 1.0
    else:
        arr_for_geo = arr
    geo = np.exp(np.mean(np.log(arr_for_geo[positive]), axis=1))
    ratios = arr[positive] / geo[:, None]
    factors = np.median(ratios, axis=0)
    factors = np.where((factors <= 0) | ~np.isfinite(factors), 1.0, factors)
    return pd.Series(factors, index=counts.columns)


def main() -> None:
    table = read_xlsx_first_sheet(RAW)
    dmso_cols = ["MCF7 DMSO 1", "MCF7 DMSO 2", "MCF7 DMSO 3"]
    tsa_cols = ["MCF7 TSA 1", "MCF7 TSA 2", "MCF7 TSA 3"]
    required = ["Probe_ID", "Accession", *dmso_cols, *tsa_cols]
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"Missing expected columns in {RAW}: {missing}")

    df = table[required].copy()
    df["GeneSymbol"] = df["Probe_ID"].astype(str).str.replace(r"_\d+$", "", regex=True)
    for col in dmso_cols + tsa_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    count_cols = dmso_cols + tsa_cols
    size_factors = median_ratio_size_factors(df[count_cols])
    norm = df[count_cols].div(size_factors, axis=1)
    log_norm = np.log2(norm + 1.0)
    df["mean_control_norm"] = norm[dmso_cols].mean(axis=1)
    df["mean_treated_norm"] = norm[tsa_cols].mean(axis=1)
    df["logFC"] = np.log2((df["mean_treated_norm"] + 1.0) / (df["mean_control_norm"] + 1.0))

    pvals = []
    for _, row in log_norm.iterrows():
        res = stats.ttest_ind(row[tsa_cols].to_numpy(float), row[dmso_cols].to_numpy(float), equal_var=False)
        p = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
        pvals.append(p)
    df["pvalue"] = pvals
    df["FDR"] = multipletests(df["pvalue"].to_numpy(float), method="fdr_bh")[1]
    df["external_direction"] = np.where(df["logFC"] >= 0, "up", "down")
    df["dataset_id"] = "GSE91395_MCF7_TSA"
    df["cell_line"] = "MCF7"
    df["contrast"] = "MCF7 TSA 1uM 6h vs 0.1% DMSO"
    df["source_accession"] = "GSE91395"
    df["source_pmid"] = "28542535"
    df["assay_type"] = "TempO-Seq processed counts"
    df["de_method"] = "pilot_median_ratio_log2_welch_ttest_bh_not_final"
    compound = get_compound_mapping()
    for key, value in compound.items():
        df[key] = value

    # Collapse multiple detector oligos per gene by strongest absolute pilot logFC.
    df = df.sort_values(["GeneSymbol", "FDR", "logFC"], ascending=[True, True, False])
    idx = df.groupby("GeneSymbol")["logFC"].apply(lambda s: s.abs().idxmax())
    collapsed = df.loc[idx].copy().sort_values("FDR")

    out_cols = [
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "Probe_ID",
        "Accession",
        "logFC",
        "pvalue",
        "FDR",
        "external_direction",
        "mean_control_norm",
        "mean_treated_norm",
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
    gene_info["GeneSymbol"] = gene_info["GeneSymbol"].str.upper()
    with open(GENE_SEQUENCES) as handle:
        sequences = json.load(handle)
    seq_df = pd.DataFrame(
        [{"GeneID_std": str(k), "gene_sequence": v} for k, v in sequences.items()]
    )
    mapped = collapsed.copy()
    mapped["GeneSymbol_norm"] = mapped["GeneSymbol"].astype(str).str.upper()
    mapped = mapped.merge(
        gene_info[["GeneID_std", "GeneSymbol", "feature_space", "has_sequence"]].rename(
            columns={"GeneSymbol": "GeneSymbol_norm"}
        ),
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
        "mean_control_norm",
        "mean_treated_norm",
        "assay_type",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "gene_mapping_status",
    ]
    direct[direct_cols].to_csv(DIRECT_OUT, index=False)

    qc = {
        "raw_xlsx": str(RAW),
        "n_detector_rows": int(table.shape[0]),
        "n_collapsed_genes": int(collapsed.shape[0]),
        "n_direct_predictable_genes": int(direct.shape[0]),
        "n_pilot_fdr_lt_0_05": int((collapsed["FDR"] < 0.05).sum()),
        "n_pilot_fdr_lt_0_05_abs_logfc_ge_0_5": int(
            ((collapsed["FDR"] < 0.05) & (collapsed["logFC"].abs() >= 0.5)).sum()
        ),
        "direction_counts_all": collapsed["external_direction"].value_counts().to_dict(),
        "direction_counts_direct_predictable": direct["external_direction"].value_counts().to_dict(),
        "size_factors": {k: float(v) for k, v in size_factors.items()},
        "outputs": [str(EVENTS_OUT), str(DIRECT_OUT)],
        "warning": "Pilot-only DE statistics. Regenerate manuscript-final labels with DESeq2/edgeR.",
    }
    QC_OUT.write_text(json.dumps(qc, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(qc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
