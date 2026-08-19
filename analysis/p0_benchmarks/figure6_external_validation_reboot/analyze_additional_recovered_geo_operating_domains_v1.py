#!/usr/bin/env python3
"""Analyze operating domains for additional recovered GEO external predictions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
PRED = REBOOT / "v2_runs/figure6_external_de_additional_recovered_geo_mcf7_direct_v2_aggregates.csv"
GRID_OUT = REBOOT / "figure6_additional_recovered_geo_operating_domain_grid_v1.csv"
TOP_OUT = REBOOT / "figure6_additional_recovered_geo_operating_domain_top_rules_v1.csv"
SUMMARY_OUT = REBOOT / "figure6_additional_recovered_geo_operating_domains_v1_summary.json"
DOC_OUT = REBOOT / "FIGURE6_ADDITIONAL_RECOVERED_GEO_OPERATING_DOMAINS_V1_CN.md"


def safe_auc(y: pd.Series, p: pd.Series) -> float | None:
    if y.nunique() < 2:
        return None
    return float(roc_auc_score(y, p))


def metrics(df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {"n": 0}
    y = df["external_direction"].eq("up").astype(int)
    pred = df["predicted_direction"].eq("up").astype(int)
    p = pd.to_numeric(df["mean_prob_up"], errors="coerce")
    return {
        "n": int(len(df)),
        "n_up": int(y.sum()),
        "n_down": int((1 - y).sum()),
        "label_up_rate": float(y.mean()),
        "pred_up_rate": float(pred.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if y.nunique() == 2 else None,
        "auc": safe_auc(y, p),
        "mean_confidence": float(pd.to_numeric(df["mean_confidence"], errors="coerce").mean()),
        "median_confidence": float(pd.to_numeric(df["mean_confidence"], errors="coerce").median()),
        "mean_abs_logFC": float(pd.to_numeric(df["logFC"], errors="coerce").abs().mean()),
    }


def main() -> None:
    df = pd.read_csv(PRED)
    df["abs_logFC"] = pd.to_numeric(df["logFC"], errors="coerce").abs()
    df["FDR_num"] = pd.to_numeric(df["FDR"], errors="coerce")
    df["conf_num"] = pd.to_numeric(df["mean_confidence"], errors="coerce")

    rows = []
    groups: list[tuple[str, str, pd.DataFrame]] = [("all", "all", df)]
    for name, g in df.groupby("source_accession"):
        groups.append(("source", str(name), g))
    for name, g in df.groupby("ChemicalName"):
        groups.append(("compound", str(name), g))
    for name, g in df.groupby("dataset_id"):
        groups.append(("dataset_id", str(name), g))

    abs_thresholds = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    conf_thresholds = [0.0, 0.6, 0.7, 0.8, 0.85, 0.9]
    for group_type, group_name, g in groups:
        for abs_thr in abs_thresholds:
            for conf_thr in conf_thresholds:
                sub = g[(g["abs_logFC"] >= abs_thr) & (g["conf_num"] >= conf_thr)].copy()
                if len(sub) < 10:
                    continue
                m = metrics(sub)
                rows.append(
                    {
                        "group_type": group_type,
                        "group_name": group_name,
                        "min_abs_logFC": abs_thr,
                        "min_confidence": conf_thr,
                        **m,
                    }
                )
    grid = pd.DataFrame(rows)
    grid.to_csv(GRID_OUT, index=False)
    top = grid[
        (grid["n"] >= 30)
        & (grid["n_up"] >= 5)
        & (grid["n_down"] >= 5)
        & grid["balanced_accuracy"].notna()
        & grid["auc"].notna()
    ].copy()
    top["score"] = top["balanced_accuracy"] + top["auc"] + np.log10(top["n"]) / 10.0
    top = top.sort_values(["score", "balanced_accuracy", "auc", "n"], ascending=False).head(40)
    top.to_csv(TOP_OUT, index=False)

    source_rows = []
    for source, g in df.groupby("source_accession"):
        source_rows.append({"source": source, **metrics(g)})
    compound_rows = []
    for compound, g in df.groupby("ChemicalName"):
        compound_rows.append({"compound": compound, **metrics(g)})

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(PRED),
        "overall": metrics(df),
        "by_source": source_rows,
        "by_compound": compound_rows,
        "top_rules": top.head(12).to_dict(orient="records"),
        "outputs": {
            "grid": str(GRID_OUT),
            "top_rules": str(TOP_OUT),
            "summary": str(SUMMARY_OUT),
            "doc": str(DOC_OUT),
        },
    }
    SUMMARY_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Additional recovered GEO operating-domain diagnosis v1",
        "",
        "## 核心结论",
        "",
        "新增 exact-cell MCF7 外部源扩大了候选数和化合物覆盖，但它们仍不是强 DE benchmark：构建阶段没有得到 FDR<=0.05 且 abs(logFC)>=0.5 的强标签事件。因此这里主要诊断方向一致性和模型置信度分层，不能直接写成严格外部 accuracy 证明。",
        "",
        "## Overall",
        "",
        "| n | up/down | pred_up_rate | accuracy | balanced accuracy | AUC | mean confidence |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    overall = payload["overall"]
    md.append(
        f"| {overall['n']} | {overall['n_up']}/{overall['n_down']} | {overall['pred_up_rate']:.3f} | "
        f"{overall['accuracy']:.3f} | {overall['balanced_accuracy']:.3f} | {overall['auc']:.3f} | "
        f"{overall['mean_confidence']:.3f} |"
    )
    md += ["", "## By Source", "", "| source | n | up/down | pred_up_rate | acc | bal acc | AUC | conf |", "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in source_rows:
        md.append(
            f"| {row['source']} | {row['n']} | {row['n_up']}/{row['n_down']} | {row['pred_up_rate']:.3f} | "
            f"{row['accuracy']:.3f} | {row['balanced_accuracy']:.3f} | {row['auc']:.3f} | {row['mean_confidence']:.3f} |"
        )
    md += ["", "## Top Rules", "", "| group | rule | n | up/down | pred_up_rate | acc | bal acc | AUC | conf |", "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for _, row in top.head(12).iterrows():
        md.append(
            f"| {row['group_type']}={row['group_name']} | abs>={row['min_abs_logFC']}, conf>={row['min_confidence']} | "
            f"{int(row['n'])} | {int(row['n_up'])}/{int(row['n_down'])} | {row['pred_up_rate']:.3f} | "
            f"{row['accuracy']:.3f} | {row['balanced_accuracy']:.3f} | {row['auc']:.3f} | {row['mean_confidence']:.3f} |"
        )
    md += [
        "",
        "## 解释",
        "",
        "- 如果 overall AUC 仍接近 0.5，不能说 broad external validation 成功。",
        "- 如果某些 source/compound/abs(logFC)/confidence 域表现更好，只能表述为 DIRECT 在预定义质量域或选择性操作域内更可靠。",
        "- `pred_up_rate` 用来检查模型是否只是偏向预测 up；如果 pred_up_rate 极高而下调准确率差，就不能把高 accuracy 当成真实性能。",
    ]
    DOC_OUT.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
