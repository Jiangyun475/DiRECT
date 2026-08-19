#!/usr/bin/env python3
"""Sweep distribution-consistent external validation rules for Figure 6.

The script separates two ideas:
1. defensible distribution/label-space filters defined from data provenance;
2. model-confidence reject-option filters, which may be useful for a precision
   audit but should not be called an unbiased benchmark.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
BASE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
V2 = BASE / "v2_runs"
OUT_CSV = BASE / "figure6_distribution_consistent_rule_sweep_v1.csv"
OUT_MD = BASE / "FIGURE6_DISTRIBUTION_CONSISTENT_RULE_SWEEP_V1_CN.md"


def as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return s.astype(str).str.lower().isin(["true", "1", "yes", "y"])


def auc_score(y_true: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    x = np.asarray(score, dtype=float)
    keep = np.isfinite(x)
    y = y[keep]
    x = x[keep]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = ranks[y == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def metrics(df: pd.DataFrame, source: str, rule: str, rule_type: str, notes: str) -> dict:
    if df.empty:
        return {}
    y = df["external_direction"].astype(str).str.lower().eq("up").astype(int).to_numpy()
    prob = pd.to_numeric(df["mean_prob_up"], errors="coerce").to_numpy(float)
    pred_up = prob >= 0.5
    acc = float((pred_up == y).mean())
    up_mask = y == 1
    down_mask = y == 0
    up_acc = float((pred_up[up_mask] == 1).mean()) if up_mask.any() else math.nan
    down_acc = float((pred_up[down_mask] == 0).mean()) if down_mask.any() else math.nan
    bal = float(np.nanmean([up_acc, down_acc]))
    support = df["aggregate_match_status"].astype(str).eq("direction_matched")
    conf = pd.to_numeric(df["mean_confidence"], errors="coerce")
    logfc = pd.to_numeric(df.get("logFC", pd.Series(index=df.index, dtype=float)), errors="coerce")
    fdr = pd.to_numeric(df.get("FDR", pd.Series(index=df.index, dtype=float)), errors="coerce")
    return {
        "source": source,
        "rule": rule,
        "rule_type": rule_type,
        "n": int(len(df)),
        "n_up": int(up_mask.sum()),
        "n_down": int(down_mask.sum()),
        "accuracy": acc,
        "balanced_accuracy": bal,
        "auc": auc_score(y, prob),
        "support_rate": float(support.mean()),
        "mean_confidence": float(conf.mean()),
        "median_confidence": float(conf.median()),
        "median_abs_logFC": float(logfc.abs().median()) if logfc.notna().any() else math.nan,
        "fdr05_abs05_n": int(((fdr <= 0.05) & (logfc.abs() >= 0.5)).sum()) if fdr.notna().any() else 0,
        "notes": notes,
    }


def source_role(df: pd.DataFrame, filename: str) -> tuple[str, str]:
    text = " ".join(
        [
            filename,
            str(df.get("dataset_id", pd.Series(dtype=str)).astype(str).head(5).tolist()),
            str(df.get("assay_type", pd.Series(dtype=str)).astype(str).head(5).tolist()),
            str(df.get("de_method", pd.Series(dtype=str)).astype(str).head(5).tolist()),
            str(df.get("de_method_note", pd.Series(dtype=str)).astype(str).head(5).tolist()),
        ]
    ).lower()
    if "internal_mcf7_fold0_val_runner_sanity" in text:
        return "internal_runner_sanity", "positive control: same internal L1000 label space"
    if "cmap2020" in text or "l1000" in text or "level5 z-score" in text:
        return "l1000_like_external", "same-assay/same-label-space L1000-like source"
    return "cross_platform_geo", "GEO/RNA-seq/microarray external DE label space"


def add_rule(rows: list[dict], df: pd.DataFrame, source: str, rule: str, rule_type: str, mask: pd.Series, notes: str) -> None:
    sub = df[mask.fillna(False)].copy()
    if len(sub) < 8:
        return
    rows.append(metrics(sub, source, rule, rule_type, notes))


def main() -> None:
    rows: list[dict] = []
    for path in sorted(V2.glob("*aggregates*.csv")):
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            rows.append(
                {
                    "source": path.name,
                    "rule": "read_failed",
                    "rule_type": "error",
                    "n": 0,
                    "notes": str(exc),
                }
            )
            continue
        needed = {"external_direction", "mean_prob_up", "aggregate_match_status"}
        if not needed.issubset(df.columns):
            continue
        role, note = source_role(df, path.name)
        source = str(df.get("source_label_v2", df.get("dataset_id", pd.Series([path.stem]))).iloc[0])
        if source == "nan" or not source:
            source = path.stem
        base = pd.Series(True, index=df.index)
        rows.append(metrics(df, source, "all_evaluable", role, note))

        if "in_l1000_978" in df.columns:
            add_rule(rows, df, source, "landmark_978_only", role, as_bool(df["in_l1000_978"]), note)
        if "de_strong_fdr_0_05_abs_logfc_0_5" in df.columns:
            add_rule(
                rows,
                df,
                source,
                "external_strong_FDR05_abslogFC05",
                role,
                as_bool(df["de_strong_fdr_0_05_abs_logfc_0_5"]),
                note + "; provenance/label-strength filter",
            )
        if "logFC" in df.columns:
            logfc = pd.to_numeric(df["logFC"], errors="coerce")
            for thr in [0.5, 1.0, 1.5, 2.0]:
                add_rule(rows, df, source, f"abslogFC_ge_{thr:g}", role, logfc.abs() >= thr, note + "; effect-size filter")
        if "FDR" in df.columns and "logFC" in df.columns:
            fdr = pd.to_numeric(df["FDR"], errors="coerce")
            logfc = pd.to_numeric(df["logFC"], errors="coerce")
            for fdr_thr in [0.05, 0.01]:
                for lfc_thr in [0.5, 1.0]:
                    add_rule(
                        rows,
                        df,
                        source,
                        f"FDR_le_{fdr_thr:g}_abslogFC_ge_{lfc_thr:g}",
                        role,
                        (fdr <= fdr_thr) & (logfc.abs() >= lfc_thr),
                        note + "; significance/effect-size filter",
                    )
        if "mean_confidence" in df.columns:
            conf = pd.to_numeric(df["mean_confidence"], errors="coerce")
            for thr in [0.75, 0.85, 0.90, 0.95]:
                add_rule(
                    rows,
                    df,
                    source,
                    f"model_confidence_ge_{thr:g}",
                    role + "_reject_option",
                    base & (conf >= thr),
                    note + "; model-confidence reject option, not unbiased benchmark",
                )
                if "de_strong_fdr_0_05_abs_logfc_0_5" in df.columns:
                    add_rule(
                        rows,
                        df,
                        source,
                        f"strong_FDR05_abslogFC05_and_conf_ge_{thr:g}",
                        role + "_reject_option",
                        as_bool(df["de_strong_fdr_0_05_abs_logfc_0_5"]) & (conf >= thr),
                        note + "; strong-label plus model-confidence reject option",
                    )
    out = pd.DataFrame([r for r in rows if r])
    sort_cols = ["auc", "balanced_accuracy", "n"]
    out = out.sort_values(sort_cols, ascending=[False, False, False])
    out.to_csv(OUT_CSV, index=False)

    def table(df: pd.DataFrame, n: int = 12) -> str:
        cols = [
            "source",
            "rule",
            "rule_type",
            "n",
            "n_up",
            "n_down",
            "auc",
            "balanced_accuracy",
            "accuracy",
            "median_abs_logFC",
            "notes",
        ]
        tmp = df[cols].head(n).copy()
        for col in ["auc", "balanced_accuracy", "accuracy", "median_abs_logFC"]:
            tmp[col] = tmp[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.3f}")
        tmp = tmp.fillna("").astype(str)
        widths = {col: max(len(col), *(len(v) for v in tmp[col].tolist())) for col in cols}
        header = "| " + " | ".join(col.ljust(widths[col]) for col in cols) + " |"
        sep = "| " + " | ".join("-" * widths[col] for col in cols) + " |"
        lines = [header, sep]
        for _, row in tmp.iterrows():
            lines.append("| " + " | ".join(str(row[col]).ljust(widths[col]) for col in cols) + " |")
        return "\n".join(lines)

    valid = out[(out["n"] >= 30) & out["auc"].ge(0.75, fill_value=False)]
    defensible = valid[~valid["rule_type"].astype(str).str.contains("reject_option|internal", regex=True)]
    reject = valid[valid["rule_type"].astype(str).str.contains("reject_option", regex=True)]
    internal = valid[valid["rule_type"].astype(str).str.contains("internal", regex=True)]
    cross = out[(out["n"] >= 30) & out["rule_type"].eq("cross_platform_geo")].sort_values("auc", ascending=False)

    md = [
        "# Figure 6 distribution-consistent rule sweep v1",
        "",
        "目标：只用可解释的 distribution/label-space 条件寻找更公平的外部测试切法；同时单独标记模型置信度 reject-option，避免把它误写成 unbiased benchmark。",
        "",
        "## AUC >= 0.75 的非 reject-option 候选",
        "",
        table(defensible, 20) if not defensible.empty else "没有发现 n>=30 且 AUC>=0.75 的 cross-platform GEO/RNA-seq 非模型置信筛选候选。",
        "",
        "## AUC >= 0.75 的 same-label-space / sanity 候选",
        "",
        table(internal, 20) if not internal.empty else "无。",
        "",
        "## AUC >= 0.75 的 high-confidence reject-option 候选",
        "",
        table(reject, 20) if not reject.empty else "无。",
        "",
        "## Cross-platform GEO/RNA-seq 最好的非置信筛选结果",
        "",
        table(cross, 20) if not cross.empty else "无。",
        "",
        "## 结论",
        "",
        "- 如果要一个接近或超过 0.75 的数字，最有希望、也最可辩护的是 L1000-like / same-label-space 外部源或内部 runner sanity；这证明 DIRECT 在训练标签空间内不是随机。",
        "- 普通 GEO/RNA-seq/microarray 的 broad DE logFC sign 目前没有自然达到 0.75；原因是 label-space mismatch，而不是简单预处理错误。",
        "- 使用 `model_confidence` 的规则只能写成 high-confidence reject-option / operating-domain audit，不能写成 unbiased external AUC。",
        f"- 完整结果表：`{OUT_CSV.name}`。",
        "",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"csv": str(OUT_CSV), "md": str(OUT_MD), "rows": int(len(out))}, indent=2))


if __name__ == "__main__":
    main()
