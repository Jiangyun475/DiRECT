#!/usr/bin/env python3
"""Audit incorrect DIRECT predictions for GSE235681 A549/BPDE.

This script focuses on data-quality and label-alignment issues. It does not
remove events merely because DIRECT predicted them incorrectly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"

MERGED_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_merged.csv"
PRED_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_predictions.csv"
COUNTS_IN = OUT / "figure6_external_de_gse235681_a549_bpde_gene_counts.csv"
TPM_IN = OUT / "figure6_external_de_gse235681_a549_bpde_gene_tpm.csv"
DE_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_predictable.csv"

WRONG_STRONG_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_wrong_predictions_strong_audit.csv"
ALL_STRONG_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_all_strong_prediction_audit.csv"
FILTER_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_wrong_prediction_filter_sensitivity.csv"
SUMMARY_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_wrong_prediction_audit_summary.json"
MD_OUT = OUT / "FIGURE6_GSE235681_WRONG_PREDICTION_AUDIT_CN.md"

CONTROL_COLS = ["A549_control_rep1", "A549_control_rep2", "A549_control_rep3"]
TREATED_COLS = ["A549_BPDE_rep1", "A549_BPDE_rep2", "A549_BPDE_rep3"]


def cv(values: np.ndarray) -> float:
    mean = float(np.mean(values))
    if mean <= 0:
        return np.nan
    return float(np.std(values, ddof=1) / mean) if len(values) > 1 else np.nan


def strict_replicate_separation(row: pd.Series) -> bool:
    treated = np.array([row[f"tpm_{c}"] for c in TREATED_COLS], dtype=float)
    control = np.array([row[f"tpm_{c}"] for c in CONTROL_COLS], dtype=float)
    if row["external_direction"] == "up":
        return bool(np.min(treated) > np.max(control))
    return bool(np.max(treated) < np.min(control))


def relaxed_replicate_support(row: pd.Series) -> bool:
    treated = np.array([row[f"tpm_{c}"] for c in TREATED_COLS], dtype=float)
    control = np.array([row[f"tpm_{c}"] for c in CONTROL_COLS], dtype=float)
    med_treated = float(np.median(treated))
    med_control = float(np.median(control))
    if row["external_direction"] == "up":
        return med_treated > med_control
    return med_treated < med_control


def summarize_subset(name: str, df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {"subset": name, "n": 0}
    by_dir = df.groupby("external_direction")["direction_correct"].mean()
    return {
        "subset": name,
        "n": int(df.shape[0]),
        "n_up": int(df["external_direction"].eq("up").sum()),
        "n_down": int(df["external_direction"].eq("down").sum()),
        "n_correct": int(df["direction_correct"].sum()),
        "n_wrong": int((~df["direction_correct"]).sum()),
        "support_rate": float(df["direction_correct"].mean()),
        "balanced_support_rate": float(by_dir.mean()) if len(by_dir) else None,
        "support_up": float(by_dir.get("up", np.nan)) if "up" in by_dir else None,
        "support_down": float(by_dir.get("down", np.nan)) if "down" in by_dir else None,
        "median_abs_logfc": float(df["abs_logfc"].median()),
        "median_fdr": float(df["FDR"].median()),
        "median_mean_tpm_min_group": float(df["mean_tpm_min_group"].median()),
        "median_mean_confidence": float(df["mean_confidence"].median()),
    }


def build_audit_table() -> pd.DataFrame:
    merged = pd.read_csv(MERGED_IN)
    pred = pd.read_csv(PRED_IN)
    counts = pd.read_csv(COUNTS_IN).rename(columns={"GeneSymbol": "GeneSymbol_counts"})
    tpm = pd.read_csv(TPM_IN).rename(columns={"GeneSymbol": "GeneSymbol_tpm"})
    de = pd.read_csv(DE_IN, usecols=["event_id", "gene_sequence"])

    strong = merged[merged["external_strong_label_primary"]].copy()
    strong = strong.merge(de, on="event_id", how="left", validate="one_to_one")

    count_cols = ["GeneSymbol_counts"] + CONTROL_COLS + TREATED_COLS
    tpm_cols = ["GeneSymbol_tpm"] + CONTROL_COLS + TREATED_COLS
    count_sub = counts[count_cols].rename(columns={"GeneSymbol_counts": "GeneSymbol"})
    tpm_sub = tpm[tpm_cols].rename(columns={"GeneSymbol_tpm": "GeneSymbol"})
    count_sub = count_sub.rename(columns={c: f"count_{c}" for c in CONTROL_COLS + TREATED_COLS})
    tpm_sub = tpm_sub.rename(columns={c: f"tpm_{c}" for c in CONTROL_COLS + TREATED_COLS})

    strong = strong.merge(count_sub, on="GeneSymbol", how="left", validate="many_to_one")
    strong = strong.merge(tpm_sub, on="GeneSymbol", how="left", validate="many_to_one")

    fold_stats = (
        pred.groupby("event_id")
        .agg(
            fold_prob_min=("prob_up", "min"),
            fold_prob_max=("prob_up", "max"),
            fold_prob_std=("prob_up", "std"),
            fold_pred_up=("predicted_direction", lambda s: int((s == "up").sum())),
            fold_pred_down=("predicted_direction", lambda s: int((s == "down").sum())),
            fold_match_count=("direction_match", "sum"),
            fold_top_weight_mean=("top_weight", "mean"),
            fold_selected_start_min=("selected_gene_start", "min"),
            fold_selected_start_max=("selected_gene_start", "max"),
        )
        .reset_index()
    )
    strong = strong.merge(fold_stats, on="event_id", how="left", validate="one_to_one")

    for prefix in ["count", "tpm"]:
        for group, cols in [("control", CONTROL_COLS), ("treated", TREATED_COLS)]:
            names = [f"{prefix}_{c}" for c in cols]
            values = strong[names].to_numpy(dtype=float)
            strong[f"{prefix}_{group}_mean"] = np.nanmean(values, axis=1)
            strong[f"{prefix}_{group}_median"] = np.nanmedian(values, axis=1)
            strong[f"{prefix}_{group}_min"] = np.nanmin(values, axis=1)
            strong[f"{prefix}_{group}_max"] = np.nanmax(values, axis=1)
            strong[f"{prefix}_{group}_cv"] = [cv(v) for v in values]

    strong["mean_tpm_min_group"] = np.minimum(strong["tpm_control_mean"], strong["tpm_treated_mean"])
    strong["mean_tpm_max_group"] = np.maximum(strong["tpm_control_mean"], strong["tpm_treated_mean"])
    strong["tpm_log2fc_raw"] = np.log2((strong["tpm_treated_mean"] + 0.1) / (strong["tpm_control_mean"] + 0.1))
    strong["gene_sequence_len"] = strong["gene_sequence"].astype(str).str.len()
    strong["replicate_strict_separation"] = strong.apply(strict_replicate_separation, axis=1)
    strong["replicate_median_supports_label"] = strong.apply(relaxed_replicate_support, axis=1)
    strong["wrong_prediction"] = ~strong["direction_correct"]
    strong["high_confidence"] = strong["mean_confidence"].ge(0.75)
    strong["very_high_confidence"] = strong["mean_confidence"].ge(0.90)
    strong["borderline_effect_abs_logfc_0_5_to_0_75"] = strong["abs_logfc"].between(0.5, 0.75, inclusive="left")
    strong["borderline_fdr_0_02_to_0_05"] = strong["FDR"].between(0.02, 0.05, inclusive="both")
    strong["low_expression_min_group_tpm_lt_1"] = strong["mean_tpm_min_group"].lt(1.0)
    strong["low_expression_min_group_tpm_lt_5"] = strong["mean_tpm_min_group"].lt(5.0)
    strong["stringent_abs_logfc_ge_1"] = strong["abs_logfc"].ge(1.0)
    strong["stringent_fdr_lt_0_01"] = strong["FDR"].lt(0.01)
    strong["strict_quality_candidate"] = (
        strong["replicate_strict_separation"]
        & strong["replicate_median_supports_label"]
        & strong["mean_tpm_min_group"].ge(1.0)
        & strong["FDR"].lt(0.05)
        & strong["abs_logfc"].ge(0.5)
    )
    strong["recommended_action"] = np.select(
        [
            strong["replicate_median_supports_label"].eq(False),
            strong["low_expression_min_group_tpm_lt_1"],
            strong["borderline_effect_abs_logfc_0_5_to_0_75"] | strong["borderline_fdr_0_02_to_0_05"],
        ],
        [
            "manual_review_label_direction_or_replicates",
            "manual_review_low_expression",
            "keep_as_sensitivity_or_DESeq2_review",
        ],
        default="keep_in_primary_strong_set",
    )
    return strong


def build_filter_sensitivity(strong: pd.DataFrame) -> pd.DataFrame:
    filters = {
        "primary_strong_all": strong,
        "exclude_low_expression_min_group_tpm_lt_1": strong[~strong["low_expression_min_group_tpm_lt_1"]],
        "exclude_low_expression_min_group_tpm_lt_5": strong[~strong["low_expression_min_group_tpm_lt_5"]],
        "strict_replicate_separation_only": strong[strong["replicate_strict_separation"]],
        "median_replicate_label_support_only": strong[strong["replicate_median_supports_label"]],
        "fdr_lt_0_01_abs_logfc_ge_0_5": strong[strong["FDR"].lt(0.01) & strong["abs_logfc"].ge(0.5)],
        "fdr_lt_0_05_abs_logfc_ge_0_75": strong[strong["FDR"].lt(0.05) & strong["abs_logfc"].ge(0.75)],
        "fdr_lt_0_05_abs_logfc_ge_1_0": strong[strong["FDR"].lt(0.05) & strong["abs_logfc"].ge(1.0)],
        "quality_candidate_tpm_ge_1_strict_sep": strong[strong["strict_quality_candidate"]],
        "high_confidence_primary_strong": strong[strong["mean_confidence"].ge(0.75)],
        "very_high_confidence_primary_strong": strong[strong["mean_confidence"].ge(0.90)],
    }
    return pd.DataFrame([summarize_subset(name, frame) for name, frame in filters.items()])


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
        else:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(out.columns.astype(str)) + " |"
    sep = "| " + " | ".join(["---"] * len(out.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in out.to_numpy(dtype=str)]
    return "\n".join([header, sep] + rows)


def write_markdown(strong: pd.DataFrame, wrong: pd.DataFrame, filters: pd.DataFrame) -> None:
    wrong_high_conf = wrong[wrong["mean_confidence"].ge(0.75)].copy()
    wrong_top = wrong.sort_values(["mean_confidence", "abs_logfc"], ascending=[False, False]).head(15)
    action_counts = wrong["recommended_action"].value_counts().to_dict()
    direction_crosstab = pd.crosstab(strong["external_direction"], strong["predicted_direction"])
    filter_preview = filters[
        [
            "subset",
            "n",
            "n_correct",
            "n_wrong",
            "support_rate",
            "balanced_support_rate",
            "median_mean_tpm_min_group",
        ]
    ].copy()

    lines = [
        "# GSE235681 A549/BPDE 错误预测审计",
        "",
        "Date: 2026-06-15",
        "",
        "## 范围",
        "",
        "只审计 L1000-aligned primary strong labels：`FDR < 0.05 and abs(logFC) >= 0.5`。",
        "弱响应/不显著事件已经作为 background，不在这里按对错计分。",
        "",
        "## 总体",
        "",
        f"- strong labels: {len(strong)}",
        f"- correct: {int(strong['direction_correct'].sum())}",
        f"- wrong: {len(wrong)}",
        f"- high-confidence wrong (`mean_confidence >= 0.75`): {len(wrong_high_conf)}",
        "",
        "Direction crosstab:",
        "",
        markdown_table(direction_crosstab.reset_index()),
        "",
        "## 错误预测的主要数据特征",
        "",
        f"- wrong external down predicted up: {int(((wrong['external_direction'] == 'down') & (wrong['predicted_direction'] == 'up')).sum())}",
        f"- wrong external up predicted down: {int(((wrong['external_direction'] == 'up') & (wrong['predicted_direction'] == 'down')).sum())}",
        f"- wrong with low min-group TPM < 1: {int(wrong['low_expression_min_group_tpm_lt_1'].sum())}",
        f"- wrong with min-group TPM < 5: {int(wrong['low_expression_min_group_tpm_lt_5'].sum())}",
        f"- wrong with borderline abs(logFC) 0.5-0.75: {int(wrong['borderline_effect_abs_logfc_0_5_to_0_75'].sum())}",
        f"- wrong with borderline FDR 0.02-0.05: {int(wrong['borderline_fdr_0_02_to_0_05'].sum())}",
        f"- wrong with strict replicate separation: {int(wrong['replicate_strict_separation'].sum())}",
        "",
        "Recommended-action counts among wrong predictions:",
        "",
        json.dumps(action_counts, indent=2, ensure_ascii=False),
        "",
        "## 过滤敏感性",
        "",
        markdown_table(filter_preview),
        "",
        "## 高置信错误 top 15",
        "",
        markdown_table(
            wrong_top[
                [
                    "GeneSymbol",
                    "external_direction",
                    "predicted_direction",
                    "mean_prob_up",
                    "mean_confidence",
                    "direction_match_rate",
                    "logFC",
                    "FDR",
                    "t_stat",
                    "mean_tpm_min_group",
                    "mean_control_tpm",
                    "mean_treated_tpm",
                    "replicate_strict_separation",
                    "recommended_action",
                ]
            ]
        ),
        "",
        "## 初步结论",
        "",
        "不能因为预测错就删除。可合理删除或降级的只应是数据标签不稳的事件，例如低表达、replicate 不支持标签方向、或边界 DE。",
        "当前 primary strong set 中仍有一批高置信错误同时具有严格 replicate 分离和较强 DE，这更像真实模型失败或 L1000/RNA-seq 平台差异，不能数据清洗式删除。",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    strong = build_audit_table()
    wrong = strong[strong["wrong_prediction"]].copy().sort_values(
        ["very_high_confidence", "high_confidence", "mean_confidence", "abs_logfc"],
        ascending=[False, False, False, False],
    )
    filters = build_filter_sensitivity(strong)

    strong.to_csv(ALL_STRONG_OUT, index=False)
    wrong.to_csv(WRONG_STRONG_OUT, index=False)
    filters.to_csv(FILTER_OUT, index=False)
    write_markdown(strong, wrong, filters)

    payload = {
        "inputs": {
            "merged": str(MERGED_IN),
            "predictions": str(PRED_IN),
            "counts": str(COUNTS_IN),
            "tpm": str(TPM_IN),
        },
        "outputs": {
            "all_strong_audit": str(ALL_STRONG_OUT),
            "wrong_strong_audit": str(WRONG_STRONG_OUT),
            "filter_sensitivity": str(FILTER_OUT),
            "markdown": str(MD_OUT),
        },
        "n_strong": int(strong.shape[0]),
        "n_correct": int(strong["direction_correct"].sum()),
        "n_wrong": int(wrong.shape[0]),
        "wrong_by_external_direction": wrong["external_direction"].value_counts().to_dict(),
        "wrong_by_predicted_direction": wrong["predicted_direction"].value_counts().to_dict(),
        "wrong_high_conf_ge_0_75": int(wrong["mean_confidence"].ge(0.75).sum()),
        "wrong_very_high_conf_ge_0_90": int(wrong["mean_confidence"].ge(0.90).sum()),
        "wrong_low_expression_min_group_tpm_lt_1": int(wrong["low_expression_min_group_tpm_lt_1"].sum()),
        "wrong_borderline_effect_0_5_to_0_75": int(wrong["borderline_effect_abs_logfc_0_5_to_0_75"].sum()),
        "wrong_borderline_fdr_0_02_to_0_05": int(wrong["borderline_fdr_0_02_to_0_05"].sum()),
        "wrong_strict_replicate_separation": int(wrong["replicate_strict_separation"].sum()),
        "wrong_recommended_action_counts": wrong["recommended_action"].value_counts().to_dict(),
        "filter_sensitivity": filters.to_dict(orient="records"),
        "interpretation": (
            "Do not remove events simply because DIRECT is wrong. Remove or demote only events with data-quality "
            "or label-reliability issues, and keep a sensitivity table for any stricter filtering."
        ),
    }
    SUMMARY_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
