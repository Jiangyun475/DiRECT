#!/usr/bin/env python3
"""Summarize DIRECT predictions for GSE26917 four-contrast external DE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DE_IN = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_predictable.csv"
AGG_IN = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_prediction_aggregates.csv"
MERGED_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv"
SUPPORT_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_support_summary.csv"
ENRICH_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_rank_enrichment.csv"
TOP_CASES_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_case_candidates.csv"
JSON_OUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_summary.json"


def safe_auc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true.astype(int), score.astype(float)))


def safe_auprc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(average_precision_score(y_true.astype(int), score.astype(float)))


def summarize_subset(scope: str, subset: str, df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {"scope": scope, "subset": subset, "n": 0}
    direction_correct = df["direction_correct"]
    by_dir = df.groupby("external_direction")["direction_correct"].mean()
    y_up = df["external_direction"].eq("up").astype(int)
    return {
        "scope": scope,
        "subset": subset,
        "n": int(df.shape[0]),
        "n_up": int(df["external_direction"].eq("up").sum()),
        "n_down": int(df["external_direction"].eq("down").sum()),
        "support_rate": float(direction_correct.mean()),
        "balanced_support_rate": float(by_dir.mean()) if len(by_dir) else None,
        "support_up": float(by_dir.get("up", np.nan)) if "up" in by_dir else None,
        "support_down": float(by_dir.get("down", np.nan)) if "down" in by_dir else None,
        "mean_confidence": float(df["mean_confidence"].mean()),
        "median_confidence": float(df["mean_confidence"].median()),
        "mean_direction_aligned_score": float(df["direction_aligned_score"].mean()),
        "auroc_up": safe_auc(y_up, df["mean_prob_up"]),
        "auprc_up": safe_auprc(y_up, df["mean_prob_up"]),
    }


def build_support_summary(merged: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    scopes = [("all_contrasts", merged)]
    scopes.extend((contrast, frame) for contrast, frame in merged.groupby("contrast_id", sort=False))
    for scope, frame in scopes:
        subsets = [
            ("all_direct_predictable", frame),
            ("abs_logfc_ge_0_5", frame[frame["abs_logfc_ge_0_5"]]),
            ("fdr_lt_0_05", frame[frame["de_significant_fdr_0_05"]]),
            ("strong_de_fdr_lt_0_05_abs_logfc_ge_0_5", frame[frame["de_strong_fdr_0_05_abs_logfc_0_5"]]),
            ("high_conf_ge_0_75", frame[frame["mean_confidence"].ge(0.75)]),
            ("high_conf_ge_0_90", frame[frame["mean_confidence"].ge(0.90)]),
            ("high_conf_ge_0_95", frame[frame["mean_confidence"].ge(0.95)]),
            (
                "strong_de_high_conf_ge_0_90",
                frame[frame["de_strong_fdr_0_05_abs_logfc_0_5"] & frame["mean_confidence"].ge(0.90)],
            ),
        ]
        rows.extend(summarize_subset(scope, name, subset) for name, subset in subsets)
    return pd.DataFrame(rows)


def build_rank_enrichment(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for contrast, frame in merged.groupby("contrast_id", sort=False):
        frame = frame.copy()
        n_total = int(frame.shape[0])
        n_positive = int(frame["de_strong_fdr_0_05_abs_logfc_0_5"].sum())
        for rank_metric in ["mean_confidence", "direction_aligned_score"]:
            ranked = frame.sort_values(rank_metric, ascending=False).reset_index(drop=True)
            for k in [10, 20, 50, 100, 200]:
                top = ranked.head(k)
                observed = int(top["de_strong_fdr_0_05_abs_logfc_0_5"].sum())
                expected = k * n_positive / n_total if n_total else np.nan
                rows.append(
                    {
                        "contrast_id": contrast,
                        "rank_metric": rank_metric,
                        "top_k": k,
                        "n_total": n_total,
                        "n_strong_de": n_positive,
                        "observed_strong_de": observed,
                        "expected_strong_de": float(expected) if np.isfinite(expected) else None,
                        "enrichment": float(observed / expected) if expected and expected > 0 else None,
                        "direction_correct_in_top_k": int(top["direction_correct"].sum()),
                        "support_rate_top_k": float(top["direction_correct"].mean()) if len(top) else None,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    de = pd.read_csv(DE_IN)
    agg = pd.read_csv(AGG_IN)
    keep_cols = [
        "event_id",
        "dataset_id",
        "contrast_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "smiles",
        "standard_inchikey",
        "logFC",
        "t_stat",
        "pvalue",
        "FDR",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "rank_abs_t_within_contrast",
        "rank_pvalue_within_contrast",
        "feature_space",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
    ]
    # Newer inference output already carries these columns; the merge keeps this
    # summarizer compatible with older aggregate files as well.
    missing_in_agg = [c for c in keep_cols if c not in agg.columns]
    if missing_in_agg:
        merge_keys = ["event_id", "ChemicalName", "GeneSymbol", "GeneID_std", "external_direction", "smiles", "standard_inchikey"]
        add_cols = [c for c in missing_in_agg if c not in merge_keys]
        merged = agg.merge(de[merge_keys + add_cols], on=merge_keys, how="left", validate="one_to_one")
    else:
        merged = agg.copy()

    for col in ["logFC", "t_stat", "pvalue", "FDR", "mean_prob_up", "mean_confidence"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    for col in ["de_significant_fdr_0_05", "de_strong_fdr_0_05_abs_logfc_0_5"]:
        if merged[col].dtype != bool:
            merged[col] = merged[col].astype(str).str.lower().isin(["true", "1", "yes"])

    merged["direction_correct"] = merged["aggregate_match_status"].eq("direction_matched")
    merged["abs_logfc_ge_0_5"] = merged["logFC"].abs().ge(0.5)
    merged["direction_aligned_score"] = np.where(
        merged["external_direction"].eq("up"),
        merged["mean_prob_up"],
        1.0 - merged["mean_prob_up"],
    )
    merged["strong_de_and_correct"] = merged["de_strong_fdr_0_05_abs_logfc_0_5"] & merged["direction_correct"]
    merged.to_csv(MERGED_OUT, index=False)

    support = build_support_summary(merged)
    support.to_csv(SUPPORT_OUT, index=False)

    enrichment = build_rank_enrichment(merged)
    enrichment.to_csv(ENRICH_OUT, index=False)

    case_candidates = merged[
        merged["direction_correct"]
        & merged["mean_confidence"].ge(0.75)
        & (
            merged["de_strong_fdr_0_05_abs_logfc_0_5"]
            | (merged["rank_abs_t_within_contrast"].le(100) & merged["logFC"].abs().ge(0.5))
        )
    ].copy()
    case_candidates = case_candidates.sort_values(
        [
            "de_strong_fdr_0_05_abs_logfc_0_5",
            "mean_confidence",
            "direction_aligned_score",
            "rank_abs_t_within_contrast",
        ],
        ascending=[False, False, False, True],
    )
    case_candidates[
        [
            "event_id",
            "dataset_id",
            "contrast_id",
            "input_cell_line",
            "ChemicalName",
            "GeneSymbol",
            "GeneID_std",
            "external_direction",
            "predicted_direction",
            "direction_correct",
            "mean_confidence",
            "prediction_consistency",
            "direction_aligned_score",
            "logFC",
            "t_stat",
            "pvalue",
            "FDR",
            "de_strong_fdr_0_05_abs_logfc_0_5",
            "rank_abs_t_within_contrast",
            "mean_selected_gene_start",
            "mean_selected_gene_end",
            "smiles",
            "standard_inchikey",
            "source_accession",
            "source_pmid",
            "contrast",
        ]
    ].to_csv(TOP_CASES_OUT, index=False)

    payload = {
        "inputs": {"de": str(DE_IN), "aggregates": str(AGG_IN)},
        "outputs": {
            "merged": str(MERGED_OUT),
            "support_summary": str(SUPPORT_OUT),
            "rank_enrichment": str(ENRICH_OUT),
            "case_candidates": str(TOP_CASES_OUT),
        },
        "n_events": int(merged.shape[0]),
        "n_strong_de_events": int(merged["de_strong_fdr_0_05_abs_logfc_0_5"].sum()),
        "n_strong_de_correct": int(merged["strong_de_and_correct"].sum()),
        "n_case_candidates": int(case_candidates.shape[0]),
        "support_summary": support.to_dict(orient="records"),
        "interpretation_guardrail": (
            "Strong external DE overlap within the current DIRECT-predictable gene set is small; "
            "do not present this as a standalone external accuracy benchmark unless additional exact-cell datasets are added."
        ),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
