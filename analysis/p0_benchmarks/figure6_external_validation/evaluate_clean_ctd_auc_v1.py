#!/usr/bin/env python3
"""Evaluate DIRECT predictions against clean CTD direct-expression labels.

This is a deliberately objective audit. It excludes the PubMed exact-cell /
manual-review layer and treats clean nonconflicting CTD human mRNA expression
directions as binary labels.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DEFAULT_LABELS = OUT / "figure6_clean_ctd_direct_predictable_labels_v3.csv"
DEFAULT_PREDICTIONS = OUT / "figure6_full_ctd_predictions_combined.csv"
DEFAULT_OUT_PREFIX = OUT / "figure6_clean_ctd_auc"

KEY_COLS = [
    "ChemicalName",
    "ChemicalID_std",
    "CasRN",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
]

LABEL_COLS = [
    "clean_label_id",
    "ChemicalName",
    "ChemicalID_std",
    "CasRN",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
    "clean_direct_ctd_rows",
    "direct_PubMedIDs",
    "direct_example_interactions",
    "direct_example_actions",
    "n_direct_pmids",
    "has_direct_conflict",
    "recommended_clean_label",
    "structure_review_status",
    "standard_inchikey",
    "smiles",
    "smiles_source",
    "lincs_alias_match_count",
    "lincs_pert_id",
    "lincs_cmap_name",
    "in_l1000_978",
    "feature_space",
    "sequence_length",
]

PRED_COLS = [
    "event_id",
    "cell",
    "fold",
    "ChemicalName",
    "ChemicalID_std",
    "CasRN",
    "standard_inchikey",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
    "logit",
    "prob_up",
    "predicted_direction",
    "confidence",
    "direction_match",
    "selected_gene_start",
    "selected_gene_end",
    "top_slot",
    "top_rank",
    "top_weight",
    "spectrum_l2",
    "compound_seen_in_train_fold",
    "compound_in_val_fold",
    "compound_in_cell_universe",
    "in_lincs_training_universe",
    "chemical_cold_checkpoint",
    "external_new_chemical",
]


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def stringify_keys(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = out[col].fillna("").astype(str)
    return out


def read_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path, usecols=lambda c: c in LABEL_COLS, dtype=str)
    labels = stringify_keys(labels, KEY_COLS)
    labels["clean_label_id"] = pd.to_numeric(labels["clean_label_id"], errors="raise").astype(int)
    labels["recommended_clean_label"] = labels["recommended_clean_label"].map(parse_bool)
    labels["has_direct_conflict"] = labels["has_direct_conflict"].map(parse_bool)
    labels["in_l1000_978"] = labels["in_l1000_978"].map(parse_bool)
    labels["n_direct_pmids"] = pd.to_numeric(labels["n_direct_pmids"], errors="coerce")
    labels["lincs_alias_match_count"] = pd.to_numeric(labels["lincs_alias_match_count"], errors="coerce")
    labels["sequence_length"] = pd.to_numeric(labels["sequence_length"], errors="coerce")
    labels = labels[
        labels["recommended_clean_label"]
        & ~labels["has_direct_conflict"]
        & labels["external_direction"].isin(["up", "down"])
    ].copy()
    dup = labels.duplicated(KEY_COLS).sum()
    if dup:
        raise ValueError(f"Clean labels are not unique on KEY_COLS; duplicated keys={dup}")
    return labels


def read_predictions(path: Path) -> pd.DataFrame:
    pred = pd.read_csv(path, usecols=lambda c: c in PRED_COLS, dtype=str)
    pred = stringify_keys(pred, KEY_COLS)
    pred["event_id"] = pd.to_numeric(pred["event_id"], errors="coerce").astype("Int64")
    pred["fold"] = pd.to_numeric(pred["fold"], errors="coerce").astype("Int64")
    for col in ["logit", "prob_up", "confidence", "selected_gene_start", "selected_gene_end", "top_weight", "spectrum_l2"]:
        if col in pred.columns:
            pred[col] = pd.to_numeric(pred[col], errors="coerce")
    for col in [
        "direction_match",
        "compound_seen_in_train_fold",
        "compound_in_val_fold",
        "compound_in_cell_universe",
        "in_lincs_training_universe",
        "chemical_cold_checkpoint",
        "external_new_chemical",
    ]:
        if col in pred.columns:
            pred[col] = pred[col].map(parse_bool)
    return pred


def build_eval_rows(labels: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    pred_small = pred.drop_duplicates(["event_id", "cell", "fold", *KEY_COLS])
    merged = labels.merge(
        pred_small,
        on=KEY_COLS,
        how="left",
        suffixes=("_label", "_pred"),
        indicator=True,
    )
    missing = merged["_merge"].ne("both").sum()
    if missing:
        missing_rows = merged.loc[merged["_merge"].ne("both"), KEY_COLS].head(10).to_dict("records")
        raise ValueError(f"Missing predictions for {missing} clean labels, examples={missing_rows}")
    merged = merged.drop(columns=["_merge"])

    merged["y_true"] = np.where(merged["external_direction"].eq("up"), 1, 0)
    merged["y_score"] = merged["prob_up"].astype(float)
    merged["y_pred"] = (merged["y_score"] >= 0.5).astype(int)
    merged["predicted_direction_from_score"] = np.where(merged["y_pred"].eq(1), "up", "down")
    merged["direction_match_eval"] = merged["y_pred"].eq(merged["y_true"])
    merged["score_confidence"] = np.maximum(merged["y_score"], 1.0 - merged["y_score"])

    summary = {
        "clean_labels": int(labels.shape[0]),
        "prediction_rows_loaded": int(pred.shape[0]),
        "prediction_keys_loaded": int(pred[KEY_COLS].drop_duplicates().shape[0]),
        "prediction_keys_after_clean_label_merge": int(merged[KEY_COLS].drop_duplicates().shape[0]),
        "eval_rows": int(merged.shape[0]),
        "cells": sorted(merged["cell"].dropna().astype(str).unique().tolist()),
        "folds": sorted(int(x) for x in merged["fold"].dropna().unique().tolist()),
        "manual_review_layer_used": False,
    }
    return merged, summary


def safe_metric(fn, default=math.nan):
    try:
        return fn()
    except Exception:
        return default


def compute_binary_metrics(df: pd.DataFrame, score_col: str = "y_score") -> dict:
    n = int(len(df))
    if n == 0:
        return {
            "n": 0,
            "positive_n": 0,
            "negative_n": 0,
            "positive_rate": math.nan,
            "auroc": math.nan,
            "auprc": math.nan,
            "ap_baseline": math.nan,
            "accuracy": math.nan,
            "balanced_accuracy": math.nan,
            "f1_up": math.nan,
            "f1_macro": math.nan,
            "precision_up": math.nan,
            "recall_up": math.nan,
            "mcc": math.nan,
            "brier": math.nan,
            "mean_score_up_labels": math.nan,
            "mean_score_down_labels": math.nan,
            "mean_score_delta_up_minus_down": math.nan,
            "mean_confidence": math.nan,
        }

    y_true = df["y_true"].astype(int).to_numpy()
    y_score = df[score_col].astype(float).to_numpy()
    y_pred = (y_score >= 0.5).astype(int)
    pos = int(y_true.sum())
    neg = int(n - pos)
    pos_rate = float(pos / n)
    mean_up = float(np.mean(y_score[y_true == 1])) if pos else math.nan
    mean_down = float(np.mean(y_score[y_true == 0])) if neg else math.nan
    conf_col = "score_confidence" if "score_confidence" in df.columns else score_col
    return {
        "n": n,
        "positive_n": pos,
        "negative_n": neg,
        "positive_rate": pos_rate,
        "auroc": safe_metric(lambda: float(roc_auc_score(y_true, y_score))),
        "auprc": safe_metric(lambda: float(average_precision_score(y_true, y_score))),
        "ap_baseline": pos_rate,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_up": safe_metric(lambda: float(f1_score(y_true, y_pred, zero_division=0))),
        "f1_macro": safe_metric(lambda: float(f1_score(y_true, y_pred, average="macro", zero_division=0))),
        "precision_up": safe_metric(lambda: float(precision_score(y_true, y_pred, zero_division=0))),
        "recall_up": safe_metric(lambda: float(recall_score(y_true, y_pred, zero_division=0))),
        "mcc": safe_metric(lambda: float(matthews_corrcoef(y_true, y_pred))),
        "brier": safe_metric(lambda: float(brier_score_loss(y_true, y_score))),
        "mean_score_up_labels": mean_up,
        "mean_score_down_labels": mean_down,
        "mean_score_delta_up_minus_down": float(mean_up - mean_down) if not math.isnan(mean_up) and not math.isnan(mean_down) else math.nan,
        "mean_confidence": float(pd.to_numeric(df[conf_col], errors="coerce").mean()),
    }


def aggregate_predictions(eval_rows: pd.DataFrame, group_cols: list[str], level: str) -> pd.DataFrame:
    label_cols = [
        "clean_label_id",
        "ChemicalName",
        "ChemicalID_std",
        "CasRN",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "y_true",
        "structure_review_status",
        "n_direct_pmids",
        "standard_inchikey_label",
        "smiles",
        "smiles_source",
        "lincs_alias_match_count",
        "in_l1000_978",
    ]
    first_cols = [c for c in label_cols if c in eval_rows.columns and c not in group_cols]
    agg_spec = {c: (c, "first") for c in first_cols}
    agg_spec.update(
        y_score=("y_score", "mean"),
        median_y_score=("y_score", "median"),
        score_std=("y_score", "std"),
        mean_fold_confidence=("confidence", "mean"),
        mean_selected_gene_start=("selected_gene_start", "mean"),
        mean_selected_gene_end=("selected_gene_end", "mean"),
        mean_top_weight=("top_weight", "mean"),
        n_prediction_rows=("y_score", "size"),
        n_cells=("cell", "nunique"),
        n_folds=("fold", "nunique"),
        chemical_cold_checkpoint_fraction=("chemical_cold_checkpoint", "mean"),
        external_new_chemical_fraction=("external_new_chemical", "mean"),
        original_direction_match_rate=("direction_match_eval", "mean"),
    )
    out = eval_rows.groupby(group_cols, dropna=False).agg(**agg_spec).reset_index()
    out["level"] = level
    out["y_pred"] = (out["y_score"] >= 0.5).astype(int)
    out["predicted_direction_from_score"] = np.where(out["y_pred"].eq(1), "up", "down")
    out["direction_match_eval"] = out["y_pred"].eq(out["y_true"].astype(int))
    out["score_confidence"] = np.maximum(out["y_score"], 1.0 - out["y_score"])
    return out


def metrics_by_level(level_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for level, df in level_frames.items():
        metrics = compute_binary_metrics(df)
        rows.append({"level": level, "stratum": "all_clean_ctd", **metrics})

        for status, sub in df.groupby("structure_review_status", dropna=False):
            rows.append(
                {
                    "level": level,
                    "stratum": f"structure_review_status={status}",
                    **compute_binary_metrics(sub),
                }
            )

        if "chemical_cold_checkpoint_fraction" in df.columns:
            cold = df[df["chemical_cold_checkpoint_fraction"].fillna(0) >= 0.999]
            seen = df[df["chemical_cold_checkpoint_fraction"].fillna(0) < 0.999]
            rows.append({"level": level, "stratum": "chemical_cold_all_models", **compute_binary_metrics(cold)})
            rows.append({"level": level, "stratum": "not_chemical_cold_all_models", **compute_binary_metrics(seen)})

        if "external_new_chemical_fraction" in df.columns:
            new = df[df["external_new_chemical_fraction"].fillna(0) >= 0.999]
            known = df[df["external_new_chemical_fraction"].fillna(0) < 0.999]
            rows.append({"level": level, "stratum": "external_new_chemical", **compute_binary_metrics(new)})
            rows.append({"level": level, "stratum": "in_lincs_training_universe", **compute_binary_metrics(known)})
    return pd.DataFrame(rows)


def metrics_by_cell(eval_rows: pd.DataFrame, cell_event: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cell, sub in eval_rows.groupby("cell", dropna=False):
        rows.append({"level": "fold_row", "cell": cell, **compute_binary_metrics(sub)})
    for cell, sub in cell_event.groupby("cell", dropna=False):
        rows.append({"level": "cell_event_mean", "cell": cell, **compute_binary_metrics(sub)})
    return pd.DataFrame(rows)


def threshold_sensitivity(level_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    rows = []
    for level, df in level_frames.items():
        for threshold in thresholds:
            sub = df[df["score_confidence"] >= threshold].copy()
            rows.append(
                {
                    "level": level,
                    "confidence_threshold": threshold,
                    "retained_fraction": float(len(sub) / len(df)) if len(df) else math.nan,
                    **compute_binary_metrics(sub),
                }
            )
    return pd.DataFrame(rows)


def compact_float(value: object) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.3f}"


def write_markdown_report(
    path: Path,
    inputs: dict,
    merge_summary: dict,
    metrics: pd.DataFrame,
    by_cell: pd.DataFrame,
    thresholds: pd.DataFrame,
) -> None:
    main = metrics[(metrics["stratum"].eq("all_clean_ctd"))].copy()
    main = main.set_index("level")
    event = main.loc["event_mean_all_cells"]
    cell_event = main.loc["cell_event_mean"]
    fold = main.loc["fold_row"]

    event_auc = float(event["auroc"])
    if event_auc < 0.55:
        verdict = (
            "按 event-level 全细胞均值看，AUROC 接近 0.5，不能作为成功的二分类外部验证；"
            "这更像是 CTD clean-label 与 DIRECT 细胞系任务之间存在明显标签/条件错配。"
        )
    elif event_auc < 0.60:
        verdict = (
            "按 event-level 全细胞均值看，AUROC 只有弱信号，不能强支撑正文主结论，"
            "最多作为补充审计或失败分析。"
        )
    else:
        verdict = (
            "按 event-level 全细胞均值看存在可见排序信号，但仍需结合细胞系条件、结构映射和解释性案例审计。"
        )

    lines = [
        "# Figure 6 clean CTD AUC audit v1",
        "",
        "## 目的",
        "",
        "本审计去掉 PubMed exact-cell / manual-review 层，只使用 clean CTD direct human mRNA expression label 作为二分类真值，评估 DIRECT 的 prob_up 是否能区分 CTD 的 up/down 方向。",
        "",
        "## 输入",
        "",
        f"- clean label: `{inputs['labels']}`",
        f"- prediction: `{inputs['predictions']}`",
        "- manual review layer used: `False`",
        "",
        "## 数据覆盖",
        "",
        f"- clean labels: {merge_summary['clean_labels']}",
        f"- eval rows: {merge_summary['eval_rows']} = clean labels x cells x folds",
        f"- cells: {', '.join(merge_summary['cells'])}",
        f"- folds: {', '.join(map(str, merge_summary['folds']))}",
        f"- prediction keys loaded: {merge_summary['prediction_keys_loaded']}",
        f"- prediction keys retained after clean-label merge: {merge_summary['prediction_keys_after_clean_label_merge']}",
        "",
        "## 主要结果",
        "",
        "| level | n | AUROC | AUPRC | AP baseline | accuracy | balanced accuracy | F1 macro | mean prob_up delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level_name in ["event_mean_all_cells", "cell_event_mean", "fold_row"]:
        row = main.loc[level_name]
        lines.append(
            "| "
            + " | ".join(
                [
                    level_name,
                    str(int(row["n"])),
                    compact_float(row["auroc"]),
                    compact_float(row["auprc"]),
                    compact_float(row["ap_baseline"]),
                    compact_float(row["accuracy"]),
                    compact_float(row["balanced_accuracy"]),
                    compact_float(row["f1_macro"]),
                    compact_float(row["mean_score_delta_up_minus_down"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 分细胞系结果",
            "",
            "| level | cell | n | AUROC | AUPRC | accuracy | balanced accuracy |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in by_cell.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["level"]),
                    str(row["cell"]),
                    str(int(row["n"])),
                    compact_float(row["auroc"]),
                    compact_float(row["auprc"]),
                    compact_float(row["accuracy"]),
                    compact_float(row["balanced_accuracy"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 高置信度阈值敏感性",
            "",
            "这里的 confidence 是 `max(mean_prob_up, 1 - mean_prob_up)`；阈值筛选不是独立测试集重采样，只回答“模型特别自信时是否更可靠”。",
            "",
            "| level | threshold | retained | n | AUROC | accuracy | balanced accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    keep_threshold_rows = thresholds[
        thresholds["level"].isin(["event_mean_all_cells", "cell_event_mean"])
        & thresholds["confidence_threshold"].isin([0.50, 0.75, 0.85, 0.90, 0.95])
    ]
    for _, row in keep_threshold_rows.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["level"]),
                    compact_float(row["confidence_threshold"]),
                    compact_float(row["retained_fraction"]),
                    str(int(row["n"])),
                    compact_float(row["auroc"]),
                    compact_float(row["accuracy"]),
                    compact_float(row["balanced_accuracy"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 客观判断",
            "",
            verdict,
            "",
            "解释边界：该结果不证明模型在具体细胞系中的外部表达方向预测成功，因为 CTD 标签通常不带 A375/A549/HT29/MCF7 的一致实验条件。它只能作为 clean CTD direct-label 的全局方向审计。",
            "",
            "## 输出文件",
            "",
            "- `figure6_clean_ctd_auc_eval_rows_v1.csv`",
            "- `figure6_clean_ctd_auc_event_mean_v1.csv`",
            "- `figure6_clean_ctd_auc_cell_event_mean_v1.csv`",
            "- `figure6_clean_ctd_auc_metrics_v1.csv`",
            "- `figure6_clean_ctd_auc_metrics_by_cell_v1.csv`",
            "- `figure6_clean_ctd_auc_threshold_sensitivity_v1.csv`",
            "- `figure6_clean_ctd_auc_summary_v1.json`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    args = parser.parse_args()

    labels = read_labels(args.labels)
    pred = read_predictions(args.predictions)
    eval_rows, merge_summary = build_eval_rows(labels, pred)

    cell_event = aggregate_predictions(eval_rows, ["clean_label_id", "cell"], "cell_event_mean")
    event_mean = aggregate_predictions(eval_rows, ["clean_label_id"], "event_mean_all_cells")
    fold_row = eval_rows.copy()
    fold_row["level"] = "fold_row"

    level_frames = {
        "event_mean_all_cells": event_mean,
        "cell_event_mean": cell_event,
        "fold_row": fold_row,
    }
    metrics = metrics_by_level(level_frames)
    by_cell = metrics_by_cell(eval_rows, cell_event)
    thresholds = threshold_sensitivity(level_frames)

    out_prefix = args.out_prefix
    eval_rows.to_csv(out_prefix.with_name(out_prefix.name + "_eval_rows_v1.csv"), index=False)
    event_mean.to_csv(out_prefix.with_name(out_prefix.name + "_event_mean_v1.csv"), index=False)
    cell_event.to_csv(out_prefix.with_name(out_prefix.name + "_cell_event_mean_v1.csv"), index=False)
    metrics.to_csv(out_prefix.with_name(out_prefix.name + "_metrics_v1.csv"), index=False)
    by_cell.to_csv(out_prefix.with_name(out_prefix.name + "_metrics_by_cell_v1.csv"), index=False)
    thresholds.to_csv(out_prefix.with_name(out_prefix.name + "_threshold_sensitivity_v1.csv"), index=False)

    summary = {
        "inputs": {
            "labels": str(args.labels),
            "predictions": str(args.predictions),
        },
        "merge_summary": merge_summary,
        "main_metrics": metrics[metrics["stratum"].eq("all_clean_ctd")].to_dict("records"),
        "important_boundary": (
            "Manual PubMed exact-cell review is excluded. Metrics are clean CTD direct-label "
            "binary audits, not verified cell-line-specific external validation."
        ),
    }
    summary_path = out_prefix.with_name(out_prefix.name + "_summary_v1.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = OUT / "FIGURE6_CLEAN_CTD_AUC_AUDIT_CN.md"
    write_markdown_report(
        report_path,
        summary["inputs"],
        merge_summary,
        metrics,
        by_cell,
        thresholds,
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
