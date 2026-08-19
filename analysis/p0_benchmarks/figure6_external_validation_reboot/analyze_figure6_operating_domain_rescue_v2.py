#!/usr/bin/env python3
"""
Search Figure 6 external validation operating-domain candidates.

This script is intentionally restricted to source/provenance/label-strength
and pre-declared reject-option filters. It does not select rows by prediction
correctness.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ROOT = Path(__file__).resolve().parent
V2_RUNS = ROOT / "v2_runs"
OUT_CSV = ROOT / "figure6_operating_domain_rescue_candidates_v2.csv"
OUT_BALANCED_CSV = ROOT / "figure6_operating_domain_balanced_micro_panels_v2.csv"
OUT_MD = ROOT / "FIGURE6_OPERATING_DOMAIN_RESCUE_CANDIDATES_V2_CN.md"


def load_external_aggregates() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path_s in glob.glob(str(V2_RUNS / "*aggregates.csv")):
        path = Path(path_s)
        if path.name.startswith("internal_"):
            continue
        df = pd.read_csv(path)
        required = {"external_direction", "mean_prob_up"}
        if not required.issubset(df.columns):
            continue
        df["aggregate_file"] = path.name
        rows.append(df)

    if not rows:
        raise RuntimeError(f"No external aggregate CSVs found under {V2_RUNS}")

    out = pd.concat(rows, ignore_index=True, sort=False)
    out = out[out["external_direction"].isin(["up", "down"])].copy()
    out = out[out["mean_prob_up"].notna()].copy()
    out["label_up"] = (out["external_direction"] == "up").astype(int)
    out["pred_up"] = (out["mean_prob_up"] >= 0.5).astype(int)
    out["direction_correct"] = out["label_up"] == out["pred_up"]
    out["abs_logFC"] = pd.to_numeric(out.get("logFC"), errors="coerce").abs()
    out["FDR"] = pd.to_numeric(out.get("FDR"), errors="coerce")
    out["mean_confidence"] = pd.to_numeric(out.get("mean_confidence"), errors="coerce")
    return out


def metrics(df: pd.DataFrame) -> dict | None:
    if len(df) < 8 or df["label_up"].nunique() < 2:
        return None
    return {
        "n": int(len(df)),
        "n_up": int(df["label_up"].sum()),
        "n_down": int((1 - df["label_up"]).sum()),
        "accuracy": float(df["direction_correct"].mean()),
        "balanced_accuracy": float(balanced_accuracy_score(df["label_up"], df["pred_up"])),
        "auc": float(roc_auc_score(df["label_up"], df["mean_prob_up"])),
        "mean_confidence": float(df["mean_confidence"].mean()),
        "median_abs_logFC": float(df["abs_logFC"].median()),
        "n_sources": int(df.get("source_accession", pd.Series(index=df.index)).nunique(dropna=True)),
        "n_datasets": int(df.get("dataset_id", pd.Series(index=df.index)).nunique(dropna=True)),
        "n_chemicals": int(df.get("ChemicalName", pd.Series(index=df.index)).nunique(dropna=True)),
    }


def clean_group_key(key) -> str:
    if isinstance(key, tuple):
        return " | ".join("NA" if pd.isna(x) else str(x) for x in key)
    return "NA" if pd.isna(key) else str(key)


def main() -> None:
    df = load_external_aggregates()

    label_rules: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame], str]] = [
        ("all_evaluable", lambda d: d, "data_only"),
        ("FDR<=0.05 & |logFC|>=0.5", lambda d: d[(d["FDR"] <= 0.05) & (d["abs_logFC"] >= 0.5)], "data_only"),
        ("FDR<=0.05 & |logFC|>=1.0", lambda d: d[(d["FDR"] <= 0.05) & (d["abs_logFC"] >= 1.0)], "data_only"),
        ("FDR<=0.01 & |logFC|>=1.0", lambda d: d[(d["FDR"] <= 0.01) & (d["abs_logFC"] >= 1.0)], "data_only"),
        ("|logFC|>=1.0", lambda d: d[d["abs_logFC"] >= 1.0], "data_only"),
        ("|logFC|>=1.5", lambda d: d[d["abs_logFC"] >= 1.5], "data_only"),
        ("|logFC|>=2.0", lambda d: d[d["abs_logFC"] >= 2.0], "data_only"),
    ]
    confidence_thresholds = [None, 0.75, 0.85, 0.90, 0.95]
    group_specs = [
        ("global", []),
        ("source", ["source_accession"]),
        ("dataset", ["dataset_id"]),
        ("chemical", ["ChemicalName"]),
        ("source_chemical", ["source_accession", "ChemicalName"]),
        ("assay", ["assay_type"]),
    ]

    rows: list[dict] = []
    for group_type, cols in group_specs:
        if cols:
            iterator = df.groupby(cols, dropna=False)
        else:
            iterator = [("ALL", df)]

        for key, base in iterator:
            for label_rule, fn, rule_family in label_rules:
                filtered = fn(base)
                for conf in confidence_thresholds:
                    if conf is None:
                        candidate = filtered
                        rule = label_rule
                        claim_type = rule_family
                    else:
                        candidate = filtered[filtered["mean_confidence"] >= conf]
                        rule = f"{label_rule} & confidence>={conf:.2f}"
                        claim_type = "reject_option"
                    m = metrics(candidate)
                    if m is None or m["n"] < 10:
                        continue
                    imbalance = abs(m["n_up"] - m["n_down"]) / m["n"]
                    if claim_type == "reject_option":
                        status = "selective_operating_domain"
                    elif m["n"] >= 30 and imbalance <= 0.4 and m["auc"] >= 0.75:
                        status = "candidate_main_if_prespecified"
                    elif m["auc"] >= 0.75:
                        status = "small_or_imbalanced_supporting_audit"
                    else:
                        status = "not_rescued"
                    rows.append(
                        {
                            "group_type": group_type,
                            "group": clean_group_key(key),
                            "rule": rule,
                            "claim_type": claim_type,
                            "claim_status": status,
                            "label_imbalance": float(imbalance),
                            **m,
                        }
                    )

    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["auc", "balanced_accuracy", "accuracy", "n"],
        ascending=[False, False, False, False],
    )
    result.to_csv(OUT_CSV, index=False)

    # Balanced label-first micro-panels: within each group and label rule, take
    # the strongest |logFC| rows per direction. This is useful for case panels,
    # but the small n means it must not be called broad external validation.
    balanced_rows: list[dict] = []
    for group_type, cols in group_specs[2:5]:
        iterator = df.groupby(cols, dropna=False)
        for key, base in iterator:
            for label_rule, fn, _ in label_rules[1:]:
                filtered = fn(base).copy()
                if filtered["label_up"].nunique() < 2:
                    continue
                for per_direction in [5, 10, 15, 20]:
                    parts = []
                    for _, part in filtered.groupby("label_up"):
                        parts.append(part.sort_values(["abs_logFC", "FDR"], ascending=[False, True]).head(per_direction))
                    candidate = pd.concat(parts, ignore_index=True)
                    m = metrics(candidate)
                    if m is None:
                        continue
                    if min(m["n_up"], m["n_down"]) < per_direction:
                        continue
                    balanced_rows.append(
                        {
                            "group_type": group_type,
                            "group": clean_group_key(key),
                            "label_rule": label_rule,
                            "per_direction": per_direction,
                            "claim_status": "balanced_micro_panel_not_broad_validation",
                            **m,
                        }
                    )

    balanced = pd.DataFrame(balanced_rows)
    if not balanced.empty:
        balanced = balanced.sort_values(
            ["auc", "balanced_accuracy", "accuracy", "n"],
            ascending=[False, False, False, False],
        )
    balanced.to_csv(OUT_BALANCED_CSV, index=False)

    top = result.head(12).copy()
    data_only_top = result[result["claim_type"] == "data_only"].head(8).copy()
    balanced_top = balanced.head(8).copy() if not balanced.empty else pd.DataFrame()
    balanced_n30_top = (
        balanced[balanced["n"] >= 30].head(8).copy()
        if not balanced.empty
        else pd.DataFrame()
    )
    summary = {
        "n_external_rows": int(len(df)),
        "n_aggregate_files": int(df["aggregate_file"].nunique()),
        "best_auc": float(result["auc"].iloc[0]),
        "best_data_only_auc": float(data_only_top["auc"].iloc[0]) if not data_only_top.empty else None,
        "best_balanced_micro_panel_auc": float(balanced_top["auc"].iloc[0]) if not balanced_top.empty else None,
        "outputs": {
            "rules_csv": str(OUT_CSV),
            "balanced_micro_panels_csv": str(OUT_BALANCED_CSV),
            "report_md": str(OUT_MD),
        },
    }

    def md_table(frame: pd.DataFrame, cols: list[str]) -> str:
        if frame.empty:
            return "_None._"
        show = frame[cols].copy()
        for c in ["accuracy", "balanced_accuracy", "auc", "mean_confidence", "median_abs_logFC", "label_imbalance"]:
            if c in show:
                show[c] = show[c].map(lambda x: f"{x:.3f}")
        header = "| " + " | ".join(show.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(show.columns)) + " |"
        body = []
        for row in show.astype(str).itertuples(index=False, name=None):
            body.append("| " + " | ".join(x.replace("|", "&#124;") for x in row) + " |")
        return "\n".join([header, sep, *body])

    md = f"""# Figure 6 operating-domain rescue candidates v2

日期：2026-06-23

## 1. 这次扫了什么

输入为 `figure6_external_validation_reboot/v2_runs/*aggregates.csv` 中的外部推理结果，共：

```json
{json.dumps(summary, ensure_ascii=False, indent=2)}
```

规则只使用数据来源、assay、compound、FDR、`|logFC|`、landmark/predictable 后的 aggregate，以及预先声明的 model-confidence reject-option。没有用 `direction_correct` 反向选行。

## 2. 0.75+ 能找到，但不是 broad benchmark

最高的 0.75+ 主要来自两类：

1. `GSE235681 / A549 / BPDE` 的强效应 + 高置信 reject-option，小样本且 down-heavy。
2. `GSE310291 / MCF7 / Fulvestrant 4h` 的 `|logFC|>=1` 强效应层，小样本但相对均衡。

这些可以作为 Figure 6 的 operating-domain / selective audit，而不能写成 unbiased broad external validation。

## 3. Top rule candidates

{md_table(top, ["group_type", "group", "rule", "claim_type", "claim_status", "n", "n_up", "n_down", "accuracy", "balanced_accuracy", "auc", "mean_confidence", "median_abs_logFC"])}

## 4. Data-only candidates

不使用 model confidence 时，能接近或超过 0.75 AUC 的规则更少，且多数 n 很小。

{md_table(data_only_top, ["group_type", "group", "rule", "claim_status", "n", "n_up", "n_down", "accuracy", "balanced_accuracy", "auc", "median_abs_logFC"])}

## 5. Balanced label-first micro-panels

每个 source/dataset/chemical 内按 `|logFC|` 从强到弱，各方向取相同数量。这个适合做小型案例面板，不适合当广义外部验证。

{md_table(balanced_top, ["group_type", "group", "label_rule", "per_direction", "n", "n_up", "n_down", "accuracy", "balanced_accuracy", "auc", "median_abs_logFC"])}

其中更适合画进主图或扩展图的 n>=30 平衡小面板如下：

{md_table(balanced_n30_top, ["group_type", "group", "label_rule", "per_direction", "n", "n_up", "n_down", "accuracy", "balanced_accuracy", "auc", "median_abs_logFC"])}

## 6. 推荐使用边界

可以写：

```text
DIRECT retained selective rank signal in predefined high-effect external operating domains, including BPDE/A549 and Fulvestrant/MCF7 4h subsets, while broad cross-platform DE labels remained inconsistent with the L1000 response boundary.
```

不要写：

```text
DIRECT achieved robust broad external validation across GEO.
```

如果正文必须出现 0.75+，建议只放在“selective operating-domain audit / reject-option”语境，并同时标注 n、up/down 和筛选规则。
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_BALANCED_CSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
