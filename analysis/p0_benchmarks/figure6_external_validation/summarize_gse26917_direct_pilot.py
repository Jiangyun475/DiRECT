#!/usr/bin/env python3
"""Summarize the GSE26917 MCF7/BaP unsynchronised DIRECT pilot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DE_IN = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_direct_predictable_pilot.csv"
AGG_IN = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_direct_pilot_prediction_aggregates.csv"
MERGED_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_direct_pilot_merged.csv"
SUMMARY_CSV = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_direct_pilot_support_summary.csv"
SUMMARY_JSON = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_direct_pilot_support_summary.json"
TOP_CASES = OUT / "figure6_external_de_gse26917_mcf7_bap_unsync_direct_pilot_top_matched_cases.csv"


def safe_auc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true, score))


def safe_auprc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(average_precision_score(y_true, score))


def summarize_subset(name: str, df: pd.DataFrame) -> dict:
    if df.empty:
        return {"subset": name, "n": 0}
    support = df["aggregate_match_status"].eq("direction_matched")
    by_dir = df.groupby("external_direction")["aggregate_match_status"].apply(
        lambda s: s.eq("direction_matched").mean()
    )
    y = df["external_direction"].eq("up").astype(int)
    return {
        "subset": name,
        "n": int(df.shape[0]),
        "n_up": int(df["external_direction"].eq("up").sum()),
        "n_down": int(df["external_direction"].eq("down").sum()),
        "support_rate": float(support.mean()),
        "balanced_support_rate": float(by_dir.mean()) if len(by_dir) else None,
        "support_up": float(by_dir.get("up", np.nan)) if "up" in by_dir else None,
        "support_down": float(by_dir.get("down", np.nan)) if "down" in by_dir else None,
        "mean_confidence": float(df["mean_confidence"].mean()),
        "median_confidence": float(df["mean_confidence"].median()),
        "auroc_up": safe_auc(y, df["mean_prob_up"]),
        "auprc_up": safe_auprc(y, df["mean_prob_up"]),
    }


def main() -> None:
    de = pd.read_csv(DE_IN)
    agg = pd.read_csv(AGG_IN)
    merge_cols = ["ChemicalName", "GeneSymbol", "GeneID_std", "external_direction", "smiles", "standard_inchikey"]
    keep_de = [
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "smiles",
        "standard_inchikey",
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
    ]
    merged = agg.merge(de[keep_de], on=merge_cols, how="left", validate="one_to_one")
    merged["de_significant"] = merged["FDR"].lt(0.05)
    merged["abs_logfc_ge_0_25"] = merged["logFC"].abs().ge(0.25)
    merged["abs_logfc_ge_0_5"] = merged["logFC"].abs().ge(0.5)
    merged["direction_correct"] = merged["aggregate_match_status"].eq("direction_matched")
    merged.to_csv(MERGED_OUT, index=False)

    subsets = [
        ("all_direct_predictable", merged),
        ("abs_logfc_ge_0_25", merged[merged["abs_logfc_ge_0_25"]]),
        ("abs_logfc_ge_0_5", merged[merged["abs_logfc_ge_0_5"]]),
        ("high_conf_ge_0_75", merged[merged["mean_confidence"].ge(0.75)]),
        ("high_conf_ge_0_90", merged[merged["mean_confidence"].ge(0.90)]),
        ("high_conf_ge_0_95", merged[merged["mean_confidence"].ge(0.95)]),
        (
            "abs_logfc_ge_0_5_high_conf_ge_0_90",
            merged[merged["abs_logfc_ge_0_5"] & merged["mean_confidence"].ge(0.90)],
        ),
    ]
    summary = pd.DataFrame([summarize_subset(name, frame) for name, frame in subsets])
    summary.to_csv(SUMMARY_CSV, index=False)

    top = merged[
        merged["direction_correct"]
        & merged["mean_confidence"].ge(0.90)
        & merged["prediction_consistency"].ge(0.8)
        & merged["logFC"].abs().ge(0.25)
    ].copy()
    top = top.sort_values(["mean_confidence", "logFC"], ascending=[False, False])
    top[
        [
            "dataset_id",
            "cell_line",
            "ChemicalName",
            "GeneSymbol",
            "GeneID_std",
            "external_direction",
            "predicted_direction",
            "mean_confidence",
            "prediction_consistency",
            "logFC",
            "FDR",
            "mean_selected_gene_start",
            "mean_selected_gene_end",
            "smiles",
            "source_accession",
            "source_pmid",
        ]
    ].head(80).to_csv(TOP_CASES, index=False)

    payload = {
        "inputs": {"de": str(DE_IN), "aggregates": str(AGG_IN)},
        "outputs": {
            "merged": str(MERGED_OUT),
            "summary_csv": str(SUMMARY_CSV),
            "top_cases": str(TOP_CASES),
        },
        "summary": summary.to_dict(orient="records"),
        "top_case_count_before_head80": int(top.shape[0]),
        "interpretation": (
            "Pilot series-matrix statistics do not yield FDR-significant DE in "
            "the unsynchronised contrast; use limma/raw data or cell-cycle "
            "contrasts before making a main-text claim."
        ),
    }
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
