#!/usr/bin/env python3
"""Summarize DIRECT predictions for GSE235681 A549/BPDE external DE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DE_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_predictable.csv"
EVENTS_IN = OUT / "figure6_external_de_gse235681_a549_bpde_events.csv"
AGG_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_prediction_aggregates.csv"
MERGED_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_merged.csv"
SUPPORT_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_support_summary.csv"
THRESHOLD_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_threshold_sensitivity.csv"
ENRICH_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_rank_enrichment.csv"
L1000_ALIGNED_SUPPORT_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_l1000_aligned_support_summary.csv"
RESPONSE_BIN_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_response_strength_bins.csv"
TOP_CASES_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_case_candidates.csv"
JSON_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_summary.json"


def safe_auc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true.astype(int), score.astype(float)))


def safe_auprc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(average_precision_score(y_true.astype(int), score.astype(float)))


def safe_mcc(y_true: pd.Series, y_pred: pd.Series) -> float | None:
    if y_true.nunique() < 2 or y_pred.nunique() < 2:
        return None
    return float(matthews_corrcoef(y_true.astype(int), y_pred.astype(int)))


def summarize_subset(scope: str, subset: str, df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {"scope": scope, "subset": subset, "n": 0}
    direction_correct = df["direction_correct"]
    by_dir = df.groupby("external_direction")["direction_correct"].mean()
    y_up = df["external_direction"].eq("up").astype(int)
    pred_up = df["predicted_direction"].eq("up").astype(int)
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
        "mcc": safe_mcc(y_up, pred_up),
        "mean_confidence": float(df["mean_confidence"].mean()),
        "median_confidence": float(df["mean_confidence"].median()),
        "mean_direction_aligned_score": float(df["direction_aligned_score"].mean()),
        "auroc_up": safe_auc(y_up, df["mean_prob_up"]),
        "auprc_up": safe_auprc(y_up, df["mean_prob_up"]),
    }


def suppress_binary_metrics(row: dict[str, object]) -> dict[str, object]:
    for key in [
        "support_rate",
        "balanced_support_rate",
        "support_up",
        "support_down",
        "mcc",
        "mean_direction_aligned_score",
        "auroc_up",
        "auprc_up",
    ]:
        row[key] = None
    return row


def add_l1000_alignment_columns(merged: pd.DataFrame, total_external_events: int) -> pd.DataFrame:
    out = merged.copy()
    out["abs_logfc"] = out["logFC"].abs()
    out["external_strong_label_primary"] = out["de_strong_fdr_0_05_abs_logfc_0_5"]
    out["external_strong_label_stringent_abs_logfc_1_0"] = out["de_significant_fdr_0_05"] & out["abs_logfc"].ge(1.0)
    top5_cutoff = int(np.ceil(total_external_events * 0.05))
    top10_cutoff = int(np.ceil(total_external_events * 0.10))
    top25_cutoff = int(np.ceil(total_external_events * 0.25))
    out["external_top5_abs_t_all_measured"] = out["rank_abs_t_within_contrast"].le(top5_cutoff)
    out["external_top10_abs_t_all_measured"] = out["rank_abs_t_within_contrast"].le(top10_cutoff)
    out["external_top25_abs_t_all_measured"] = out["rank_abs_t_within_contrast"].le(top25_cutoff)
    out["external_top5_abs_t_abs_logfc_0_5"] = out["external_top5_abs_t_all_measured"] & out["abs_logfc"].ge(0.5)
    out["external_top10_abs_t_abs_logfc_0_5"] = out["external_top10_abs_t_all_measured"] & out["abs_logfc"].ge(0.5)
    out["external_rank_abs_t_percentile_all_measured"] = out["rank_abs_t_within_contrast"] / float(total_external_events)
    out["l1000_aligned_evaluable"] = out["external_strong_label_primary"]
    out["l1000_alignment_policy"] = np.where(
        out["l1000_aligned_evaluable"],
        "score_as_external_strong_response",
        "background_or_ambiguous_do_not_score_as_binary",
    )
    out["l1000_label_status"] = np.select(
        [
            out["external_strong_label_primary"],
            out["de_significant_fdr_0_05"] & out["abs_logfc"].lt(0.5),
            ~out["de_significant_fdr_0_05"] & out["abs_logfc"].ge(0.5),
        ],
        [
            "strong_response_fdr_lt_0_05_abs_logfc_ge_0_5",
            "significant_but_small_effect_background",
            "large_effect_but_fdr_uncertain_background",
        ],
        default="weak_or_ambiguous_background",
    )
    return out


def annotated_summary(
    scope: str,
    subset: str,
    df: pd.DataFrame,
    label_policy: str,
    binary_metric_allowed: bool,
    manuscript_role: str,
) -> dict[str, object]:
    row = summarize_subset(scope, subset, df)
    if not binary_metric_allowed:
        row = suppress_binary_metrics(row)
    row["label_policy"] = label_policy
    row["binary_metric_allowed"] = binary_metric_allowed
    row["manuscript_role"] = manuscript_role
    return row


def build_support_summary(merged: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    subsets = [
        ("all_direct_predictable", merged),
        ("abs_logfc_ge_0_5", merged[merged["abs_logfc_ge_0_5"]]),
        ("fdr_lt_0_05", merged[merged["de_significant_fdr_0_05"]]),
        ("strong_de_fdr_lt_0_05_abs_logfc_ge_0_5", merged[merged["de_strong_fdr_0_05_abs_logfc_0_5"]]),
        ("high_conf_ge_0_75", merged[merged["mean_confidence"].ge(0.75)]),
        ("high_conf_ge_0_90", merged[merged["mean_confidence"].ge(0.90)]),
        ("high_conf_ge_0_95", merged[merged["mean_confidence"].ge(0.95)]),
        (
            "strong_de_high_conf_ge_0_75",
            merged[merged["de_strong_fdr_0_05_abs_logfc_0_5"] & merged["mean_confidence"].ge(0.75)],
        ),
        (
            "strong_de_high_conf_ge_0_90",
            merged[merged["de_strong_fdr_0_05_abs_logfc_0_5"] & merged["mean_confidence"].ge(0.90)],
        ),
    ]
    rows.extend(summarize_subset("GSE235681_A549_BPDE", name, subset) for name, subset in subsets)
    return pd.DataFrame(rows)


def build_l1000_aligned_support_summary(merged: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    primary = merged[merged["external_strong_label_primary"]]
    stringent = merged[merged["external_strong_label_stringent_abs_logfc_1_0"]]
    fdr_only = merged[merged["de_significant_fdr_0_05"]]
    top5 = merged[merged["external_top5_abs_t_all_measured"]]
    top10 = merged[merged["external_top10_abs_t_all_measured"]]
    top5_effect = merged[merged["external_top5_abs_t_abs_logfc_0_5"]]
    top10_effect = merged[merged["external_top10_abs_t_abs_logfc_0_5"]]
    background = merged[~merged["external_strong_label_primary"]]

    rows.extend(
        [
            annotated_summary(
                "GSE235681_A549_BPDE",
                "primary_strong_fdr_lt_0_05_abs_logfc_ge_0_5",
                primary,
                "L1000-aligned external strong-response labels only",
                True,
                "main_external_support",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "primary_strong_conf_ge_0_75",
                primary[primary["mean_confidence"].ge(0.75)],
                "L1000-aligned external strong-response labels plus DIRECT confidence filter",
                True,
                "main_sensitivity",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "primary_strong_conf_ge_0_90",
                primary[primary["mean_confidence"].ge(0.90)],
                "L1000-aligned external strong-response labels plus DIRECT confidence filter",
                True,
                "main_sensitivity",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "stringent_fdr_lt_0_05_abs_logfc_ge_1_0",
                stringent,
                "Stringent external strong-response sensitivity labels",
                True,
                "sensitivity",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "fdr_lt_0_05_all_effect_sizes",
                fdr_only,
                "External significant genes regardless of effect size; weaker than L1000 |z|>2 alignment",
                True,
                "sensitivity_not_primary",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "top5_abs_t_all_measured",
                top5,
                "Top 5 percent by absolute external test statistic among all measured genes",
                True,
                "rank_sensitivity",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "top10_abs_t_all_measured",
                top10,
                "Top 10 percent by absolute external test statistic among all measured genes",
                True,
                "rank_sensitivity",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "top5_abs_t_abs_logfc_ge_0_5",
                top5_effect,
                "Top 5 percent by absolute external test statistic with abs(logFC) >= 0.5",
                True,
                "rank_sensitivity",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "top10_abs_t_abs_logfc_ge_0_5",
                top10_effect,
                "Top 10 percent by absolute external test statistic with abs(logFC) >= 0.5",
                True,
                "rank_sensitivity",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "all_direct_predictable_diagnostic_not_scored",
                merged,
                "Contains weak/background RNA-seq genes; do not use as a binary support metric",
                False,
                "diagnostic_only",
            ),
            annotated_summary(
                "GSE235681_A549_BPDE",
                "weak_or_ambiguous_background_not_scored",
                background,
                "Weak or ambiguous external RNA-seq responses excluded from binary scoring",
                False,
                "diagnostic_only",
            ),
        ]
    )
    return pd.DataFrame(rows)


def build_threshold_sensitivity(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        frame = merged[merged["mean_confidence"].ge(threshold)]
        strong = frame[frame["de_strong_fdr_0_05_abs_logfc_0_5"]]
        for subset_name, subset in [("all", frame), ("strong_de", strong)]:
            row = summarize_subset("confidence_threshold", f"{subset_name}_ge_{threshold:.2f}", subset)
            row["confidence_threshold"] = threshold
            rows.append(row)
    return pd.DataFrame(rows)


def build_response_strength_bins(merged: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    work = merged.copy()
    work["abs_logfc_bin"] = pd.cut(
        work["abs_logfc"],
        bins=[-np.inf, 0.25, 0.5, 1.0, np.inf],
        labels=["abs_logfc_lt_0_25", "abs_logfc_0_25_to_0_5", "abs_logfc_0_5_to_1_0", "abs_logfc_ge_1_0"],
    )
    work["abs_t_rank_bin_all_measured"] = np.select(
        [
            work["external_top5_abs_t_all_measured"],
            work["external_top10_abs_t_all_measured"],
            work["external_top25_abs_t_all_measured"],
        ],
        ["top_5pct_abs_t", "top_5_to_10pct_abs_t", "top_10_to_25pct_abs_t"],
        default="below_top_25pct_abs_t",
    )
    for bin_name, frame in work.groupby("abs_logfc_bin", observed=False):
        row = summarize_subset("abs_logfc_bin", str(bin_name), frame)
        row["external_strength_axis"] = "abs_logfc"
        row["binary_metric_policy"] = (
            "exploratory_strong_effect_bin" if str(bin_name) in {"abs_logfc_0_5_to_1_0", "abs_logfc_ge_1_0"} else "exploratory_weak_bin"
        )
        rows.append(row)
    abs_t_order = ["top_5pct_abs_t", "top_5_to_10pct_abs_t", "top_10_to_25pct_abs_t", "below_top_25pct_abs_t"]
    for bin_name in abs_t_order:
        frame = work[work["abs_t_rank_bin_all_measured"].eq(bin_name)]
        row = summarize_subset("abs_t_rank_bin_all_measured", str(bin_name), frame)
        row["external_strength_axis"] = "abs_t_rank_percentile"
        row["binary_metric_policy"] = "exploratory_response_strength_trend"
        rows.append(row)
    for bin_name, frame in work[work["de_significant_fdr_0_05"]].groupby("abs_logfc_bin", observed=False):
        row = summarize_subset("fdr_lt_0_05_abs_logfc_bin", str(bin_name), frame)
        row["external_strength_axis"] = "fdr_lt_0_05_abs_logfc"
        row["binary_metric_policy"] = (
            "L1000_aligned_or_stringent" if str(bin_name) in {"abs_logfc_0_5_to_1_0", "abs_logfc_ge_1_0"} else "significant_but_small_effect_not_primary"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_rank_enrichment(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_total = int(merged.shape[0])
    n_positive = int(merged["de_strong_fdr_0_05_abs_logfc_0_5"].sum())
    for rank_metric in ["mean_confidence", "direction_aligned_score", "rank_score"]:
        ranked = merged.sort_values(rank_metric, ascending=False).reset_index(drop=True)
        for k in [10, 20, 50, 100, 200, 500]:
            top = ranked.head(k)
            observed = int(top["de_strong_fdr_0_05_abs_logfc_0_5"].sum())
            expected = k * n_positive / n_total if n_total else np.nan
            rows.append(
                {
                    "dataset_id": "GSE235681_A549_BPDE",
                    "rank_metric": rank_metric,
                    "top_k": k,
                    "n_total": n_total,
                    "n_strong_de": n_positive,
                    "observed_strong_de": observed,
                    "expected_strong_de": float(expected) if np.isfinite(expected) else None,
                    "enrichment": float(observed / expected) if expected and expected > 0 else None,
                    "direction_correct_in_top_k": int(top["direction_correct"].sum()),
                    "support_rate_top_k": float(top["direction_correct"].mean()) if len(top) else None,
                    "strong_de_correct_in_top_k": int(
                        (top["de_strong_fdr_0_05_abs_logfc_0_5"] & top["direction_correct"]).sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def load_merged() -> pd.DataFrame:
    de = pd.read_csv(DE_IN)
    agg = pd.read_csv(AGG_IN)
    keep_cols = [
        "event_id",
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "ChemicalID_std",
        "ctd_chemical_id",
        "legacy_numeric_chemical_id",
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
        "mean_control_tpm",
        "mean_treated_tpm",
        "feature_space",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "de_method_note",
        "smiles_source",
        "compound_mapping_source",
        "compound_interpretation_note",
    ]
    missing_in_agg = [c for c in keep_cols if c not in agg.columns and c in de.columns]
    if missing_in_agg:
        merge_keys = ["event_id", "ChemicalName", "GeneSymbol", "GeneID_std", "external_direction", "smiles", "standard_inchikey"]
        add_cols = [c for c in missing_in_agg if c not in merge_keys]
        merged = agg.merge(de[merge_keys + add_cols], on=merge_keys, how="left", validate="one_to_one")
    else:
        merged = agg.copy()
    for col in keep_cols:
        if col not in merged.columns:
            merged[col] = ""

    for col in [
        "logFC",
        "t_stat",
        "pvalue",
        "FDR",
        "mean_prob_up",
        "mean_confidence",
        "mean_control_tpm",
        "mean_treated_tpm",
    ]:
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
    if EVENTS_IN.exists():
        total_external_events = int(pd.read_csv(EVENTS_IN, usecols=["event_id"]).shape[0])
    else:
        total_external_events = int(merged["rank_abs_t_within_contrast"].max())
    return add_l1000_alignment_columns(merged, total_external_events)


def main() -> None:
    merged = load_merged()
    merged.to_csv(MERGED_OUT, index=False)

    support = build_support_summary(merged)
    support.to_csv(SUPPORT_OUT, index=False)

    l1000_aligned_support = build_l1000_aligned_support_summary(merged)
    l1000_aligned_support.to_csv(L1000_ALIGNED_SUPPORT_OUT, index=False)

    response_bins = build_response_strength_bins(merged)
    response_bins.to_csv(RESPONSE_BIN_OUT, index=False)

    thresholds = build_threshold_sensitivity(merged)
    thresholds.to_csv(THRESHOLD_OUT, index=False)

    enrichment = build_rank_enrichment(merged)
    enrichment.to_csv(ENRICH_OUT, index=False)

    case_candidates = merged[
        merged["direction_correct"]
        & merged["mean_confidence"].ge(0.75)
        & merged["external_strong_label_primary"]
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
            "l1000_label_status",
            "l1000_alignment_policy",
            "de_strong_fdr_0_05_abs_logfc_0_5",
            "external_strong_label_primary",
            "external_strong_label_stringent_abs_logfc_1_0",
            "rank_abs_t_within_contrast",
            "mean_control_tpm",
            "mean_treated_tpm",
            "mean_selected_gene_start",
            "mean_selected_gene_end",
            "smiles",
            "standard_inchikey",
            "ChemicalID_std",
            "ctd_chemical_id",
            "legacy_numeric_chemical_id",
            "smiles_source",
            "compound_mapping_source",
            "source_accession",
            "source_pmid",
            "contrast",
            "compound_interpretation_note",
        ]
    ].to_csv(TOP_CASES_OUT, index=False)

    strong = merged[merged["de_strong_fdr_0_05_abs_logfc_0_5"]]
    weak_background = merged[~merged["external_strong_label_primary"]]
    payload = {
        "inputs": {"de": str(DE_IN), "aggregates": str(AGG_IN)},
        "outputs": {
            "merged": str(MERGED_OUT),
            "support_summary": str(SUPPORT_OUT),
            "l1000_aligned_support_summary": str(L1000_ALIGNED_SUPPORT_OUT),
            "response_strength_bins": str(RESPONSE_BIN_OUT),
            "threshold_sensitivity": str(THRESHOLD_OUT),
            "rank_enrichment": str(ENRICH_OUT),
            "case_candidates": str(TOP_CASES_OUT),
        },
        "n_events": int(merged.shape[0]),
        "n_strong_de_events": int(strong.shape[0]),
        "n_strong_de_correct": int(strong["direction_correct"].sum()),
        "n_weak_or_ambiguous_background": int(weak_background.shape[0]),
        "n_case_candidates": int(case_candidates.shape[0]),
        "strong_de_support_rate": float(strong["direction_correct"].mean()) if len(strong) else None,
        "all_support_rate": float(merged["direction_correct"].mean()) if len(merged) else None,
        "support_summary": support.to_dict(orient="records"),
        "l1000_aligned_support_summary": l1000_aligned_support.to_dict(orient="records"),
        "l1000_alignment_guardrail": (
            "Original DIRECT train/eval labels used only strong LINCS L1000 responses (z > 2 or z < -2). "
            "For external RNA-seq, weak or non-significant genes are background/ambiguous and are not valid binary support labels."
        ),
        "compound_guardrail": (
            "BPDE is a reactive benzo(a)pyrene-derived metabolite. "
            "Use BPDE wording in Figure 6 and do not call this parent benzo(a)pyrene."
        ),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
