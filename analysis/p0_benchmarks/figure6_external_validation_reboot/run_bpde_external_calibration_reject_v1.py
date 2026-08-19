#!/usr/bin/env python3
"""Held-out calibration and reject-option diagnostics for BPDE/A549 external audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
BASE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
PRED = BASE / "figure6_reboot_v2_bpde_clean_label_sensitivity_events.csv"
ROBUST = BASE / "final_de_inputs_gse235681_v1/gse235681_direct_events_with_python_robust_label_qc_v1.csv"

OUT_CAL = BASE / "figure6_bpde_external_calibration_repeated_splits_v1.csv"
OUT_CAL_SUMMARY = BASE / "figure6_bpde_external_calibration_summary_v1.csv"
OUT_REJECT = BASE / "figure6_bpde_external_reject_option_v1.csv"
OUT_JSON = BASE / "figure6_bpde_external_calibration_reject_v1_summary.json"
OUT_MD = BASE / "FIGURE6_BPDE_EXTERNAL_CALIBRATION_REJECT_V1_CN.md"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(float), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    out = {
        "n": int(len(y)),
        "n_up": int(y.sum()),
        "n_down": int((1 - y).sum()),
        "pred_up": int(pred.sum()),
        "accuracy": float(accuracy_score(y, pred)) if len(y) else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else np.nan,
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(y)) == 2 and len(np.unique(pred)) == 2 else np.nan,
        "brier": float(brier_score_loss(y, score)) if len(np.unique(y)) == 2 else np.nan,
    }
    try:
        out["auc"] = float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else np.nan
    except ValueError:
        out["auc"] = np.nan
    return out


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    best = (float("-inf"), 0.5)
    for t in np.unique(np.r_[0.0, score, 1.0]):
        pred = (score >= t).astype(int)
        bal = balanced_accuracy_score(y, pred)
        acc = accuracy_score(y, pred)
        item = (bal + acc * 1e-6, float(t))
        if item > best:
            best = item
    return best[1]


def load_table(use_robust: bool = False) -> pd.DataFrame:
    if use_robust and ROBUST.exists():
        df = pd.read_csv(ROBUST)
    else:
        df = pd.read_csv(PRED)
    df = df.copy()
    df["y"] = df["external_direction"].map({"down": 0, "up": 1}).astype(int)
    df["score"] = pd.to_numeric(df["mean_prob_up"], errors="coerce")
    df["default_pred"] = (df["score"] >= 0.5).astype(int)
    df["confidence"] = pd.to_numeric(df["mean_confidence"], errors="coerce")
    df["prediction_consistency"] = pd.to_numeric(df["prediction_consistency"], errors="coerce")
    df["FDR_num"] = pd.to_numeric(df["FDR"], errors="coerce")
    df["abs_logFC"] = pd.to_numeric(df["logFC"], errors="coerce").abs()
    return df.dropna(subset=["score", "y"]).copy()


def subset_table(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    subsets = {
        "all": df,
        "strong_fdr05_abs05": df[(df["FDR_num"] <= 0.05) & (df["abs_logFC"] >= 0.5)],
        "very_strong_fdr05_abs10": df[(df["FDR_num"] <= 0.05) & (df["abs_logFC"] >= 1.0)],
        "clean_label_relaxed": df[df.get("clean_label_relaxed", False).astype(bool)] if "clean_label_relaxed" in df else df.iloc[0:0],
        "clean_label_strict": df[df.get("clean_label_strict", False).astype(bool)] if "clean_label_strict" in df else df.iloc[0:0],
        "clean_label_very_strict": df[df.get("clean_label_very_strict", False).astype(bool)] if "clean_label_very_strict" in df else df.iloc[0:0],
    }
    if "robust_label_relaxed" in df.columns:
        subsets["python_robust_relaxed"] = df[df["robust_label_relaxed"].astype(bool)]
        subsets["python_robust_strict"] = df[df["robust_label_strict"].astype(bool)]
    return subsets


def repeated_calibration(name: str, part: pd.DataFrame, n_splits: int = 50) -> pd.DataFrame:
    if len(part) < 20 or part["y"].nunique() < 2 or part["y"].value_counts().min() < 2:
        return pd.DataFrame()
    X = logit(part["score"].to_numpy()).reshape(-1, 1)
    y = part["y"].to_numpy().astype(int)
    rows = []
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.4, random_state=617)
    for split_id, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        raw_test_score = part["score"].to_numpy()[test_idx]
        raw_test_pred = (raw_test_score >= 0.5).astype(int)

        train_raw_score = part["score"].to_numpy()[train_idx]
        train_threshold = best_threshold(y_train, train_raw_score)
        tuned_test_pred = (raw_test_score >= train_threshold).astype(int)

        for mode, score, pred in [
            ("raw_default_0p5", raw_test_score, raw_test_pred),
            ("heldout_train_threshold", raw_test_score, tuned_test_pred),
        ]:
            row = {
                "subset": name,
                "split_id": split_id,
                "mode": mode,
                "train_n": int(len(train_idx)),
                "test_n": int(len(test_idx)),
                "train_n_up": int(y_train.sum()),
                "test_n_up": int(y_test.sum()),
                "train_threshold": float(train_threshold),
                "calibration_intercept": np.nan,
                "calibration_coef": np.nan,
            }
            row.update(metrics(y_test, score, pred))
            rows.append(row)
    return pd.DataFrame(rows)


def reject_rows(name: str, part: pd.DataFrame) -> list[dict]:
    rows = []
    rules = []
    for conf in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
        rules.append((f"confidence>={conf:.2f}", part["confidence"] >= conf))
    for cons in [0.6, 0.8, 1.0]:
        rules.append((f"fold_consistency>={cons:.1f}", part["prediction_consistency"] >= cons))
    rules.append(("confidence>=0.85_and_fold_consistency>=0.8", (part["confidence"] >= 0.85) & (part["prediction_consistency"] >= 0.8)))
    if "raw_pairwise_80" in part.columns:
        rules.append(("label_raw_pairwise_80", part["raw_pairwise_80"].astype(bool)))
    if "robust_pairwise_80" in part.columns:
        rules.append(("python_robust_pairwise_80", part["robust_pairwise_80"].astype(bool)))

    base_y = part["y"].to_numpy().astype(int)
    base_score = part["score"].to_numpy()
    base_pred = part["default_pred"].to_numpy().astype(int)
    base = metrics(base_y, base_score, base_pred)
    for rule, mask in rules:
        kept = part[mask.fillna(False).to_numpy()].copy()
        y = kept["y"].to_numpy().astype(int)
        score = kept["score"].to_numpy()
        pred = kept["default_pred"].to_numpy().astype(int)
        row = {"subset": name, "rule": rule, "coverage": float(len(kept) / len(part)) if len(part) else 0.0}
        row.update(metrics(y, score, pred))
        row["base_n"] = base["n"]
        row["base_balanced_accuracy"] = base["balanced_accuracy"]
        row["delta_balanced_accuracy"] = (
            row["balanced_accuracy"] - base["balanced_accuracy"]
            if np.isfinite(row["balanced_accuracy"]) and np.isfinite(base["balanced_accuracy"])
            else np.nan
        )
        rows.append(row)
    return rows


def summarize_calibration(cal: pd.DataFrame) -> pd.DataFrame:
    if cal.empty:
        return pd.DataFrame()
    agg_cols = ["accuracy", "balanced_accuracy", "mcc", "auc", "brier", "train_threshold", "calibration_intercept", "calibration_coef"]
    rows = []
    for (subset, mode), g in cal.groupby(["subset", "mode"], sort=True):
        row = {"subset": subset, "mode": mode, "n_splits": int(g["split_id"].nunique())}
        for col in agg_cols:
            vals = pd.to_numeric(g[col], errors="coerce")
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_sd"] = float(vals.std(ddof=1))
            row[f"{col}_p025"] = float(vals.quantile(0.025))
            row[f"{col}_p975"] = float(vals.quantile(0.975))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    df = load_table(use_robust=ROBUST.exists())
    subsets = subset_table(df)

    cal_frames = []
    reject = []
    for name, part in subsets.items():
        part = part.copy()
        cal = repeated_calibration(name, part)
        if not cal.empty:
            cal_frames.append(cal)
        reject.extend(reject_rows(name, part))

    cal_df = pd.concat(cal_frames, ignore_index=True) if cal_frames else pd.DataFrame()
    cal_summary = summarize_calibration(cal_df)
    reject_df = pd.DataFrame(reject)

    cal_df.to_csv(OUT_CAL, index=False)
    cal_summary.to_csv(OUT_CAL_SUMMARY, index=False)
    reject_df.to_csv(OUT_REJECT, index=False)

    summary = {
        "input": str(ROBUST if ROBUST.exists() else PRED),
        "calibration_splits": str(OUT_CAL),
        "calibration_summary": str(OUT_CAL_SUMMARY),
        "reject_option": str(OUT_REJECT),
        "subsets": {k: {"n": int(len(v)), "n_up": int(v["y"].sum()), "n_down": int((1 - v["y"]).sum())} for k, v in subsets.items()},
        "interpretation_boundary": "Repeated splits are diagnostic because BPDE is one chemical; results need more external chemicals for manuscript-level calibration claims.",
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# BPDE/A549 external calibration and reject-option diagnostic v1",
        "",
        "## 核心结论边界",
        "",
        "这是外部域校准诊断，不是最终 external benchmark。BPDE 只有一个 chemical，因此 held-out split 只能按 gene 做重复分割；如果要写成强正文结论，还需要更多 external chemicals 做 leave-one-chemical/source 验证。",
        "",
        "## 输出",
        "",
        f"- repeated calibration splits: `{OUT_CAL.name}`",
        f"- calibration summary: `{OUT_CAL_SUMMARY.name}`",
        f"- reject-option table: `{OUT_REJECT.name}`",
        "",
        "## 子集规模",
        "",
        "| subset | n | up | down |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, info in summary["subsets"].items():
        md.append(f"| {name} | {info['n']} | {info['n_up']} | {info['n_down']} |")
    md.extend(
        [
            "",
            "## 解释方式",
            "",
            "如果 Platt/default 或 train-threshold 在重复 held-out split 中稳定提高 Brier/ECE 或 balanced accuracy，可以把它作为 source-aware calibration 的初步证据；如果只在 oracle 全数据阈值中好看，不能进正文主结论。",
            "",
            "reject-option 只看预定义规则，例如 confidence、fold consistency、label QC，不允许按 direction correctness 选择。",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
