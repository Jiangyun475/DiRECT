#!/usr/bin/env python3
"""Analyze whether recovered GEO sources contain a usable selective domain."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
RUNS = REBOOT / "v2_runs"
INPUTS = [
    (
        "GSE9008_A549_Resveratrol",
        RUNS / "figure6_external_de_gse9008_a549_resveratrol_direct_v2_aggregates.csv",
    ),
    (
        "GSE2584_MCF7_5FU",
        RUNS / "figure6_external_de_gse2584_mcf7_5fu_direct_v2_aggregates.csv",
    ),
    (
        "GSE235681_A549_BPDE",
        RUNS / "figure6_external_de_gse235681_a549_bpde_direct_v2_aggregates.csv",
    ),
]

OUT_GRID = REBOOT / "figure6_recovered_geo_operating_domain_grid_v1.csv"
OUT_TOP = REBOOT / "figure6_recovered_geo_operating_domain_top_rules_v1.csv"
OUT_DOC = REBOOT / "FIGURE6_RECOVERED_GEO_OPERATING_DOMAINS_V1_CN.md"
OUT_JSON = REBOOT / "figure6_recovered_geo_operating_domains_v1_summary.json"


def safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def metric(df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {
            "n": 0,
            "n_up": 0,
            "n_down": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "auc": None,
            "mean_confidence": None,
        }
    y = df["external_direction"].eq("up").astype(int).to_numpy()
    p = pd.to_numeric(df["mean_prob_up"], errors="coerce").to_numpy(float)
    pred = p >= 0.5
    return {
        "n": int(len(df)),
        "n_up": int(y.sum()),
        "n_down": int((1 - y).sum()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else None,
        "auc": safe_auc(y, p),
        "mean_confidence": float(pd.to_numeric(df["mean_confidence"], errors="coerce").mean()),
        "mean_consistency": float(pd.to_numeric(df["prediction_consistency"], errors="coerce").mean()),
    }


def load_source(name: str, path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["source_name"] = name
    df["abs_logFC"] = pd.to_numeric(df.get("logFC", np.nan), errors="coerce").abs()
    df["FDR_num"] = pd.to_numeric(df.get("FDR", np.nan), errors="coerce")
    df["mean_confidence"] = pd.to_numeric(df["mean_confidence"], errors="coerce")
    df["prediction_consistency"] = pd.to_numeric(df["prediction_consistency"], errors="coerce")
    return df


def rule_grid_for(df: pd.DataFrame, source_name: str) -> list[dict[str, object]]:
    rows = []
    abs_thresholds = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    fdr_thresholds = [None, 0.5, 0.2, 0.1, 0.05]
    conf_thresholds = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
    consistency_thresholds = [0.0, 0.6, 0.8, 1.0]
    contrast_values = ["ALL"] + sorted(str(x) for x in df.get("dataset_id", pd.Series(["ALL"])).dropna().unique())
    for contrast in contrast_values:
        base = df if contrast == "ALL" else df[df["dataset_id"].astype(str).eq(contrast)]
        for abs_thr in abs_thresholds:
            for fdr_thr in fdr_thresholds:
                for conf_thr in conf_thresholds:
                    for cons_thr in consistency_thresholds:
                        mask = (
                            (base["abs_logFC"] >= abs_thr)
                            & (base["mean_confidence"] >= conf_thr)
                            & (base["prediction_consistency"] >= cons_thr)
                        )
                        if fdr_thr is not None:
                            mask = mask & (base["FDR_num"] <= fdr_thr)
                        sub = base[mask].copy()
                        m = metric(sub)
                        if m["n"] == 0:
                            continue
                        row = {
                            "source_name": source_name,
                            "contrast_scope": contrast,
                            "abs_logFC_min": abs_thr,
                            "FDR_max": "" if fdr_thr is None else fdr_thr,
                            "confidence_min": conf_thr,
                            "prediction_consistency_min": cons_thr,
                            **m,
                            "coverage_of_source": float(len(sub) / len(df)) if len(df) else 0.0,
                            "rule": (
                                f"{contrast}; abs_logFC>={abs_thr}; "
                                f"FDR<={fdr_thr if fdr_thr is not None else 'NA'}; "
                                f"conf>={conf_thr}; consistency>={cons_thr}"
                            ),
                        }
                        rows.append(row)
    return rows


def main() -> None:
    all_rows = []
    base_metrics = []
    for name, path in INPUTS:
        if not path.exists():
            continue
        df = load_source(name, path)
        base_metrics.append({"source_name": name, "rule": "all", **metric(df)})
        all_rows.extend(rule_grid_for(df, name))
    grid = pd.DataFrame(all_rows)
    grid.to_csv(OUT_GRID, index=False)

    if grid.empty:
        top = pd.DataFrame()
    else:
        top = grid[
            (grid["n"] >= 20)
            & (grid["n_up"] >= 3)
            & (grid["n_down"] >= 3)
            & grid["balanced_accuracy"].notna()
        ].copy()
        top["score"] = (
            top["balanced_accuracy"].astype(float) * 2.0
            + top["auc"].fillna(0).astype(float)
            + np.log10(top["n"].astype(float) + 1) / 2.0
        )
        top = top.sort_values(["score", "balanced_accuracy", "n"], ascending=False).head(50)
    top.to_csv(OUT_TOP, index=False)

    summary = {
        "base_metrics": base_metrics,
        "grid_rows": int(len(grid)),
        "top_rule_rows": int(len(top)),
        "best_rules": top.head(12).to_dict(orient="records") if not top.empty else [],
        "interpretation": [
            "Recovered GEO sources enlarge the external audit pool, but naive all-event metrics remain near random.",
            "Rules are only exploratory operating-domain diagnostics; they are not unbiased external benchmarks.",
            "A rule needs n>=20 and at least 3 up/3 down to be considered minimally interpretable.",
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Recovered GEO operating-domain analysis v1",
        "",
        "## Base Metrics",
        "",
        "| source | n | up/down | acc | bal acc | AUC | mean conf |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in base_metrics:
        md.append(
            f"| {item['source_name']} | {item['n']} | {item['n_up']}/{item['n_down']} | "
            f"{item['accuracy']:.3f} | "
            f"{'' if item['balanced_accuracy'] is None else f'{item['balanced_accuracy']:.3f}'} | "
            f"{'' if item['auc'] is None else f'{item['auc']:.3f}'} | "
            f"{item['mean_confidence']:.3f} |"
        )
    md.extend(
        [
            "",
            "## Best minimally interpretable exploratory rules",
            "",
            "筛选条件：`n>=20` 且 `up>=3/down>=3`。这只是 operating-domain 诊断，不是无偏外部 benchmark。",
            "",
            "| source | scope | n | up/down | bal acc | AUC | rule |",
            "| --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for _, row in top.head(20).iterrows():
        md.append(
            f"| {row['source_name']} | {row['contrast_scope']} | {int(row['n'])} | "
            f"{int(row['n_up'])}/{int(row['n_down'])} | {float(row['balanced_accuracy']):.3f} | "
            f"{'' if pd.isna(row['auc']) else f'{float(row['auc']):.3f}'} | {row['rule']} |"
        )
    md.extend(
        [
            "",
            "## Interpretation",
            "",
            "1. 如果 top rules 主要来自 BPDE/A549，说明新增 GEO 数据更适合做 SI recovery audit，而不是替换正文主结果。",
            "2. 如果新增源只能通过很小 n 或极端筛选得到高分，不能写成泛化性能成功。",
            "3. 可以把新增源作为 Figure 6 Panel A 的系统数据恢复证据，正文正结果仍以最稳定的 operating domain 为主。",
            "",
        ]
    )
    OUT_DOC.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
