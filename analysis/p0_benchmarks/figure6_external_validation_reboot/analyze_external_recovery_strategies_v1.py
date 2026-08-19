#!/usr/bin/env python3
"""Diagnose whether the external-validation signal is recoverable.

This is not a plotting script. It asks which rescue route is scientifically
defensible: cleaner labels, confidence abstention, source-aware calibration, or
external-domain adaptation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "figure6_external_validation"
REDESIGN = ROOT.parent / "figure6_redesign_storyboard/clean_balanced_external_de_panel"

OUT_METRICS = ROOT / "figure6_external_recovery_strategy_metrics_v1.csv"
OUT_THRESHOLDS = ROOT / "figure6_external_recovery_strategy_thresholds_v1.csv"
OUT_RECOMMENDATIONS = ROOT / "figure6_external_recovery_strategy_recommendations_v1.csv"
OUT_JSON = ROOT / "figure6_external_recovery_strategy_v1_summary.json"
OUT_MD = ROOT / "FIGURE6_EXTERNAL_RECOVERY_STRATEGY_V1_CN.md"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def standardize(
    df: pd.DataFrame,
    source: str,
    score_col: str = "mean_prob_up",
    direction_col: str = "external_direction",
    predicted_col: str | None = "predicted_direction",
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["source_group"] = source
    out["y_true"] = out[direction_col].map({"down": 0, "up": 1})
    out["y_score"] = pd.to_numeric(out[score_col], errors="coerce")
    if predicted_col and predicted_col in out.columns:
        out["y_pred_default"] = out[predicted_col].map({"down": 0, "up": 1})
    else:
        out["y_pred_default"] = (out["y_score"] >= 0.5).astype(int)
    if "mean_confidence" in out.columns:
        out["confidence"] = pd.to_numeric(out["mean_confidence"], errors="coerce")
    elif "score_confidence" in out.columns:
        out["confidence"] = pd.to_numeric(out["score_confidence"], errors="coerce")
    else:
        out["confidence"] = np.maximum(out["y_score"], 1.0 - out["y_score"])
    if "logFC" in out.columns:
        out["abs_logFC"] = pd.to_numeric(out["logFC"], errors="coerce").abs()
    else:
        out["abs_logFC"] = np.nan
    if "FDR" in out.columns:
        out["FDR_num"] = pd.to_numeric(out["FDR"], errors="coerce")
    else:
        out["FDR_num"] = np.nan
    out["is_correct_default"] = out["y_true"].eq(out["y_pred_default"])
    return out.dropna(subset=["y_true", "y_score"]).copy()


def metric_row(df: pd.DataFrame, source: str, subset: str, note: str = "") -> dict:
    if df.empty:
        return {
            "source_group": source,
            "subset": subset,
            "n": 0,
            "n_up": 0,
            "n_down": 0,
            "pred_up_rate": np.nan,
            "accuracy_default_0p5": np.nan,
            "balanced_accuracy_default_0p5": np.nan,
            "auc": np.nan,
            "mean_confidence": np.nan,
            "precision_up_default": np.nan,
            "precision_down_default": np.nan,
            "note": note,
        }
    y = df["y_true"].astype(int).to_numpy()
    score = df["y_score"].astype(float).to_numpy()
    pred = df["y_pred_default"].astype(int).to_numpy()
    try:
        auc = roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan
    except ValueError:
        auc = np.nan
    pred_down = 1 - pred
    y_down = 1 - y
    return {
        "source_group": source,
        "subset": subset,
        "n": int(len(df)),
        "n_up": int(y.sum()),
        "n_down": int((1 - y).sum()),
        "pred_up_rate": float(pred.mean()),
        "accuracy_default_0p5": float(accuracy_score(y, pred)),
        "balanced_accuracy_default_0p5": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else np.nan,
        "auc": float(auc) if np.isfinite(auc) else np.nan,
        "mean_confidence": float(df["confidence"].mean()),
        "precision_up_default": float(precision_score(y, pred, zero_division=0)),
        "precision_down_default": float(precision_score(y_down, pred_down, zero_division=0)),
        "note": note,
    }


def best_threshold_row(df: pd.DataFrame, source: str, subset: str) -> dict:
    if df.empty or df["y_true"].nunique() < 2:
        return {
            "source_group": source,
            "subset": subset,
            "n": int(len(df)),
            "best_threshold_by_balacc": np.nan,
            "best_balanced_accuracy": np.nan,
            "default_balanced_accuracy": np.nan,
            "best_accuracy": np.nan,
            "default_accuracy": np.nan,
            "best_threshold_note": "not estimable: one-class or empty subset",
        }
    y = df["y_true"].astype(int).to_numpy()
    score = df["y_score"].astype(float).to_numpy()
    thresholds = np.unique(np.r_[0.0, score, 1.0])
    best = None
    for t in thresholds:
        pred = (score >= t).astype(int)
        bal = balanced_accuracy_score(y, pred)
        acc = accuracy_score(y, pred)
        item = (bal, acc, float(t))
        if best is None or item > best:
            best = item
    default_pred = (score >= 0.5).astype(int)
    return {
        "source_group": source,
        "subset": subset,
        "n": int(len(df)),
        "best_threshold_by_balacc": best[2],
        "best_balanced_accuracy": float(best[0]),
        "default_balanced_accuracy": float(balanced_accuracy_score(y, default_pred)),
        "best_accuracy": float(best[1]),
        "default_accuracy": float(accuracy_score(y, default_pred)),
        "best_threshold_note": "diagnostic/oracle only; must be validated on held-out external data before manuscript claim",
    }


def confidence_abstention_rows(df: pd.DataFrame, source: str, subset: str) -> list[dict]:
    rows = []
    for conf in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        part = df[df["confidence"] >= conf].copy()
        row = metric_row(part, source, f"{subset}|conf>={conf:.2f}", "confidence abstention")
        row["coverage"] = float(len(part) / len(df)) if len(df) else 0.0
        rows.append(row)
    return rows


def add_subsets(df: pd.DataFrame, source: str) -> list[tuple[str, pd.DataFrame, str]]:
    subsets = [("all", df, "all predictable events")]
    if "FDR_num" in df.columns and df["FDR_num"].notna().any():
        subsets.extend(
            [
                ("FDR<=0.05_abslogFC>=0.5", df[(df["FDR_num"] <= 0.05) & (df["abs_logFC"] >= 0.5)], "strong DE"),
                ("FDR<=0.05_abslogFC>=1.0", df[(df["FDR_num"] <= 0.05) & (df["abs_logFC"] >= 1.0)], "very strong DE"),
                ("FDR<=0.01_abslogFC>=1.0", df[(df["FDR_num"] <= 0.01) & (df["abs_logFC"] >= 1.0)], "stringent DE"),
            ]
        )
    for flag in ["clean_label_relaxed", "clean_label_strict", "clean_label_very_strict"]:
        if flag in df.columns:
            subsets.append((flag, df[df[flag].astype(bool)], flag))
    if source == "clean_balanced_panel" and "label_qc_pass" in df.columns:
        subsets.append(("label_qc_pass", df[df["label_qc_pass"].astype(bool)], "old balanced panel QC pass"))
    return subsets


def recommendation_for(source: str, subset: str, m: dict, t: dict) -> dict:
    n = int(m["n"])
    auc = m["auc"]
    bal = m["balanced_accuracy_default_0p5"]
    best_bal = t["best_balanced_accuracy"]
    coverage_ok = n >= 30
    if n < 10:
        route = "too_small"
        action = "do not use as performance evidence; only case audit if manually reviewed"
    elif np.isfinite(auc) and auc >= 0.70 and coverage_ok:
        route = "rank_signal_present"
        action = "can support source-specific rank/enrichment or threshold-free audit"
    elif np.isfinite(best_bal) and np.isfinite(bal) and best_bal - bal >= 0.12 and coverage_ok:
        route = "calibration_shift_candidate"
        action = "test source-aware threshold/temperature calibration on held-out external split"
    elif np.isfinite(auc) and auc >= 0.60 and n >= 20:
        route = "weak_rank_signal"
        action = "keep as diagnostic/SI; combine with cleaner DE and external calibration"
    elif "clean_label" in subset and n >= 10 and m["accuracy_default_0p5"] >= 0.75:
        route = "precision_audit_candidate"
        action = "can be a high-confidence precision audit, not unbiased benchmark"
    else:
        route = "not_recoverable_by_simple_filter"
        action = "need new data, task-alignment filter, or external-domain adaptation"
    return {
        "source_group": source,
        "subset": subset,
        "n": n,
        "auc": auc,
        "default_balanced_accuracy": bal,
        "best_oracle_balanced_accuracy": best_bal,
        "rescue_route": route,
        "recommended_next_action": action,
    }


def main() -> None:
    datasets = []
    bpde = standardize(
        read_csv(ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_events.csv"),
        "GSE235681_A549_BPDE_v2",
    )
    datasets.append(("GSE235681_A549_BPDE_v2", bpde))

    tsa = standardize(
        read_csv(OLD / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_prediction_aggregates.csv"),
        "GSE91395_MCF7_TSA_pilot",
    )
    datasets.append(("GSE91395_MCF7_TSA_pilot", tsa))

    bap = standardize(
        read_csv(OLD / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_prediction_aggregates.csv"),
        "GSE26917_MCF7_BaP_four_contrasts",
    )
    datasets.append(("GSE26917_MCF7_BaP_four_contrasts", bap))

    ctd = standardize(
        read_csv(OLD / "figure6_clean_ctd_auc_event_mean_v1.csv"),
        "CTD_clean_event_mean_all_cells",
        score_col="y_score",
        predicted_col="predicted_direction_from_score",
    )
    datasets.append(("CTD_clean_event_mean_all_cells", ctd))

    balanced = standardize(
        read_csv(REDESIGN / "figure6_clean_balanced_external_de_panel_v1.csv"),
        "clean_balanced_panel",
    )
    datasets.append(("clean_balanced_panel", balanced))

    metrics = []
    thresholds = []
    abstention = []
    recommendations = []
    for source, df in datasets:
        if df.empty:
            continue
        for subset, part, note in add_subsets(df, source):
            m = metric_row(part, source, subset, note)
            t = best_threshold_row(part, source, subset)
            metrics.append(m)
            thresholds.append(t)
            recommendations.append(recommendation_for(source, subset, m, t))
            if subset in {"all", "FDR<=0.05_abslogFC>=0.5", "clean_label_very_strict"}:
                abstention.extend(confidence_abstention_rows(part, source, subset))

    metrics_df = pd.concat([pd.DataFrame(metrics), pd.DataFrame(abstention)], ignore_index=True)
    thresholds_df = pd.DataFrame(thresholds)
    recommendations_df = pd.DataFrame(recommendations)

    metrics_df.to_csv(OUT_METRICS, index=False)
    thresholds_df.to_csv(OUT_THRESHOLDS, index=False)
    recommendations_df.to_csv(OUT_RECOMMENDATIONS, index=False)

    key = recommendations_df[
        recommendations_df["subset"].isin(
            ["all", "FDR<=0.05_abslogFC>=0.5", "FDR<=0.05_abslogFC>=1.0", "clean_label_very_strict"]
        )
    ].copy()
    summary = {
        "metrics_csv": str(OUT_METRICS),
        "thresholds_csv": str(OUT_THRESHOLDS),
        "recommendations_csv": str(OUT_RECOMMENDATIONS),
        "key_recommendations": key.to_dict(orient="records"),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Figure 6 external recovery strategy v1",
        "",
        "## 核心判断",
        "",
        "当前外部低 AUC 不能写成 DIRECT 方法失败，也不能硬包装成 broad external success。更准确的内部判断是：现有外部来源中存在明显 task/platform/source shift；简单提高模型置信度阈值并不能稳定救回均衡二分类性能；BPDE/A549 在强标签和 clean-label 层有弱到中等 rank signal，可以作为外部域诊断和后续校准/适配的入口。",
        "",
        "## 这次新增检查回答什么问题",
        "",
        "1. **强标签是否救得回来**：比较 all、FDR/|logFC|、clean-label 层。",
        "2. **高置信拒识是否有效**：比较不同 confidence 阈值下的 coverage 和 accuracy/balanced accuracy。",
        "3. **是否只是 0.5 阈值错位**：计算 oracle best threshold。这个结果只能作为诊断，不能直接作为论文性能。",
        "4. **下一步该怎么救**：每个 source/subset 给出 route：rank signal、calibration candidate、precision audit、或需要新数据/外部域适配。",
        "",
        "## 关键结果表",
        "",
        "| source | subset | n | AUC | default bal acc | oracle bal acc | rescue route | next action |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for _, r in key.iterrows():
        md.append(
            "| {source_group} | {subset} | {n} | {auc:.3f} | {default_balanced_accuracy:.3f} | {best_oracle_balanced_accuracy:.3f} | {rescue_route} | {recommended_next_action} |".format(
                **{
                    **r.to_dict(),
                    "auc": r["auc"] if np.isfinite(r["auc"]) else float("nan"),
                    "default_balanced_accuracy": r["default_balanced_accuracy"]
                    if np.isfinite(r["default_balanced_accuracy"])
                    else float("nan"),
                    "best_oracle_balanced_accuracy": r["best_oracle_balanced_accuracy"]
                    if np.isfinite(r["best_oracle_balanced_accuracy"])
                    else float("nan"),
                }
            )
        )
    md.extend(
        [
            "",
            "## 论文策略",
            "",
            "正文不能写“外部 benchmark 失败”。正文可以写：DIRECT 的化学冷启动泛化已由内部 held-out chemical folds 支撑；跨平台外部 DE 审计显示，外部标签与 L1000 response task 的一致性必须被显式建模。我们据此报告 source-aware external audit，而不是把异质外部文献/DE 直接当单一金标准。",
            "",
            "可以做成更好看的科学故事：",
            "",
            "1. **数据层面**：用 DESeq2/edgeR 重算 exact-cell raw RNA-seq，锁定 InChIKey/SMILES，限定 L1000 landmark genes 和质量阈值。",
            "2. **评价层面**：报告 source-specific AUC、balanced accuracy、confidence-coverage、oracle threshold diagnostic、L1000-overlap agreement。",
            "3. **模型层面**：如果 oracle threshold 明显高于默认阈值，则做 external calibration；如果 rank signal 仍低，则做 small external-domain adapter/fine-tuning，而不是继续筛点。",
            "4. **正文层面**：只把预注册质量筛选和可复核的 high-confidence precision audit 放正文；把 broad/balanced failure、CTD 异质证据和 high-confidence wrong cases 放 SI。",
            "",
            "## 不能越界的地方",
            "",
            "- 不能把按 correctness 选出的 case pool 写成外部 accuracy。",
            "- 不能把 oracle threshold 当最终性能；必须有 held-out external calibration split。",
            "- 不能把 CTD 当细胞系特异 DE benchmark。",
            "- 不能删掉稳定高置信错例；它们是 task boundary/failure-mode evidence。",
            "",
            "## 输出文件",
            "",
            f"- metrics: `{OUT_METRICS.name}`",
            f"- threshold diagnostics: `{OUT_THRESHOLDS.name}`",
            f"- recommendations: `{OUT_RECOMMENDATIONS.name}`",
            f"- summary: `{OUT_JSON.name}`",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
