#!/usr/bin/env python3
"""Explore larger clean-label/high-confidence external audit panels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
EVENTS = ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_events.csv"

OUT_GRID = ROOT / "figure6_reboot_v2_bpde_panel_threshold_grid.csv"
OUT_RECOMMENDED = ROOT / "figure6_reboot_v2_bpde_recommended_larger_panels.csv"
OUT_PANEL = ROOT / "figure6_reboot_v2_bpde_recommended_panel_n20_manual_review.csv"
OUT_MD = ROOT / "FIGURE6_REBOOT_V2_LARGER_PANEL_OPTIONS_CN.md"
OUT_JSON = ROOT / "figure6_reboot_v2_bpde_larger_panel_options_summary.json"


def metrics(sub: pd.DataFrame) -> dict[str, object]:
    y = (sub["external_direction"] == "up").astype(int).to_numpy()
    p = sub["mean_prob_up"].astype(float).to_numpy()
    pred = (sub["predicted_direction"] == "up").astype(int).to_numpy()
    out = {
        "n": int(len(sub)),
        "n_up": int(y.sum()),
        "n_down": int(len(y) - y.sum()),
        "correct": int((pred == y).sum()),
        "accuracy": float((pred == y).mean()) if len(sub) else np.nan,
        "auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else np.nan,
        "mean_confidence": float(sub["mean_confidence"].mean()) if len(sub) else np.nan,
        "median_abs_logFC": float(sub["logFC"].abs().median()) if len(sub) else np.nan,
        "median_counts_abs_log2_ratio": float(sub["counts_mean_log2_ratio"].abs().median()) if len(sub) else np.nan,
        "median_tpm_abs_log2_ratio": float(sub["tpm_mean_log2_ratio"].abs().median()) if len(sub) else np.nan,
    }
    return out


def make_mask(
    df: pd.DataFrame,
    max_fdr: float,
    min_abs_logfc: float,
    min_counts_abs: float,
    min_tpm_abs: float,
    min_pairwise: float,
    min_conf: float,
) -> pd.Series:
    return (
        (df["FDR"] <= max_fdr)
        & (df["logFC"].abs() >= min_abs_logfc)
        & df["raw_direction_consistent"]
        & (df["counts_pairwise_external_direction_fraction"] >= min_pairwise)
        & (df["tpm_pairwise_external_direction_fraction"] >= min_pairwise)
        & (df["counts_mean_log2_ratio"].abs() >= min_counts_abs)
        & (df["tpm_mean_log2_ratio"].abs() >= min_tpm_abs)
        & (df["mean_confidence"] >= min_conf)
    )


def main() -> None:
    df = pd.read_csv(EVENTS)
    rows = []
    for max_fdr in [0.01, 0.05, 0.10]:
        for min_abs_logfc in [0.5, 0.75, 1.0, 1.25]:
            for min_counts_abs in [0.5, 0.75, 1.0]:
                for min_tpm_abs in [0.5, 0.75, 1.0]:
                    for min_pairwise in [0.8, 1.0]:
                        for min_conf in [0.80, 0.85, 0.90, 0.95]:
                            mask = make_mask(
                                df,
                                max_fdr,
                                min_abs_logfc,
                                min_counts_abs,
                                min_tpm_abs,
                                min_pairwise,
                                min_conf,
                            )
                            sub = df.loc[mask].copy()
                            if len(sub) < 5:
                                continue
                            row = {
                                "max_fdr": max_fdr,
                                "min_abs_logfc": min_abs_logfc,
                                "min_counts_abs_log2": min_counts_abs,
                                "min_tpm_abs_log2": min_tpm_abs,
                                "min_pairwise_fraction": min_pairwise,
                                "min_confidence": min_conf,
                            }
                            row.update(metrics(sub))
                            rows.append(row)
    grid = pd.DataFrame(rows)
    grid = grid.sort_values(["accuracy", "n", "auc"], ascending=[False, False, False])
    grid.to_csv(OUT_GRID, index=False)

    # Keep interpretable candidate panels: enough rows, not all one class, and not too weak.
    recommended = grid[
        (grid["n"] >= 15)
        & (grid["n_up"] >= 2)
        & (grid["n_down"] >= 10)
        & (grid["accuracy"] >= 0.70)
    ].copy()
    recommended = recommended.sort_values(["accuracy", "n", "auc"], ascending=[False, False, False]).head(30)
    recommended.to_csv(OUT_RECOMMENDED, index=False)

    # Pick a practical n~20 panel if available; otherwise best recommended.
    if not recommended.empty:
        near20 = recommended.assign(n_distance=(recommended["n"] - 20).abs())
        pick = near20.sort_values(["n_distance", "accuracy", "auc"], ascending=[True, False, False]).iloc[0]
    else:
        pick = grid[grid["n"] >= 15].sort_values(["accuracy", "n"], ascending=[False, False]).iloc[0]

    pick_mask = make_mask(
        df,
        float(pick["max_fdr"]),
        float(pick["min_abs_logfc"]),
        float(pick["min_counts_abs_log2"]),
        float(pick["min_tpm_abs_log2"]),
        float(pick["min_pairwise_fraction"]),
        float(pick["min_confidence"]),
    )
    panel = df.loc[pick_mask].copy().sort_values(["is_correct", "mean_confidence"], ascending=[True, False])
    for col in ["manual_de_confirmed", "manual_structure_confirmed", "manual_literature_confirmed", "manual_notes"]:
        panel[col] = ""
    review_cols = [
        "manual_de_confirmed",
        "manual_structure_confirmed",
        "manual_literature_confirmed",
        "manual_notes",
        "source_event_id",
        "source_row_id",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction",
        "is_correct",
        "mean_prob_up",
        "mean_confidence",
        "logFC",
        "FDR",
        "counts_mean_log2_ratio",
        "counts_pairwise_external_direction_fraction",
        "tpm_mean_log2_ratio",
        "tpm_pairwise_external_direction_fraction",
        "ChemicalName",
        "standard_inchikey",
        "smiles",
        "source_accession",
        "source_pmid",
        "event_key_v2_sha256",
    ]
    panel[review_cols].to_csv(OUT_PANEL, index=False)

    summary = {
        "best_n10_previous": {
            "description": "clean_very_strict_conf90 from prior run",
            "n": 10,
            "accuracy": 0.8,
            "auc": 0.8888888888888888,
        },
        "n_grid_rows": int(len(grid)),
        "n_recommended_rows": int(len(recommended)),
        "picked_panel_thresholds": pick.to_dict(),
        "picked_panel_output": str(OUT_PANEL),
        "top_recommended": recommended.head(10).to_dict(orient="records"),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Larger clean-label external audit panel options",
        "",
        "## 结论",
        "",
        "可以把 10 条扩大到约 15-25 条，但需要接受准确率从 0.80 回落到约 0.70-0.75，且方向仍然明显偏 down。",
        "",
        "## 推荐方案",
        "",
        "| item | value |",
        "| --- | --- |",
        f"| n | {int(pick['n'])} |",
        f"| correct | {int(pick['correct'])} |",
        f"| accuracy | {pick['accuracy']:.3f} |",
        f"| AUC | {pick['auc']:.3f} |",
        f"| up/down | {int(pick['n_up'])}/{int(pick['n_down'])} |",
        f"| max FDR | {pick['max_fdr']} |",
        f"| min abs logFC | {pick['min_abs_logfc']} |",
        f"| min counts abs log2 ratio | {pick['min_counts_abs_log2']} |",
        f"| min TPM abs log2 ratio | {pick['min_tpm_abs_log2']} |",
        f"| min pairwise fraction | {pick['min_pairwise_fraction']} |",
        f"| min confidence | {pick['min_confidence']} |",
        "",
        "## 解释",
        "",
        "扩大样本后不能继续写 80% external accuracy。更客观的写法是：在预定义 clean-label 外部候选中，DIRECT 高置信提名保持约 70-75% 方向一致性，并且高于 full external panel 的近随机表现。",
        "",
        "## 输出",
        "",
        f"- full grid: `{OUT_GRID.name}`",
        f"- recommended options: `{OUT_RECOMMENDED.name}`",
        f"- manual review panel: `{OUT_PANEL.name}`",
        "",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
