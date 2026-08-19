#!/usr/bin/env python3
"""Create review queues and metric tables from Figure 6 reboot v2 outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
RUN_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot/v2_runs"
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
STRICT_AGG = RUN_DIR / "figure6_external_de_gse235681_a549_bpde_direct_v2_strict_aggregates_fdr0p05_abslogfc1p0.csv"
FULL_AGG = RUN_DIR / "figure6_external_de_gse235681_a549_bpde_direct_v2_aggregates.csv"


REVIEW_COLS = [
    "source_event_id",
    "source_row_id",
    "event_key_v2_sha256",
    "source_label_v2",
    "dataset_id",
    "input_cell_line",
    "contrast",
    "source_accession",
    "source_pmid",
    "ChemicalName",
    "ChemicalID_std",
    "standard_inchikey",
    "smiles",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
    "predicted_direction",
    "mean_prob_up",
    "mean_confidence",
    "prediction_consistency",
    "direction_match_rate",
    "logFC",
    "FDR",
    "pvalue",
    "assay_type",
    "de_method",
    "de_method_note",
    "compound_interpretation_note",
]


def safe_auc(y, p):
    if y.nunique() < 2:
        return None
    return float(roc_auc_score(y, p))


def summarize(df: pd.DataFrame, label: str, mask) -> dict:
    sub = df[mask].copy()
    if sub.empty:
        return {"tier": label, "n": 0}
    y = sub["external_direction"].eq("up").astype(int)
    p = pd.to_numeric(sub["mean_prob_up"], errors="coerce")
    keep = p.notna()
    return {
        "tier": label,
        "n": int(keep.sum()),
        "n_up": int(y[keep].sum()),
        "n_down": int((1 - y[keep]).sum()),
        "n_correct": int(sub.loc[keep, "external_direction"].eq(sub.loc[keep, "predicted_direction"]).sum()),
        "accuracy": float(accuracy_score(y[keep], p[keep] >= 0.5)) if keep.sum() else None,
        "auc": safe_auc(y[keep], p[keep]) if keep.sum() else None,
        "auprc": float(average_precision_score(y[keep], p[keep])) if keep.sum() and y[keep].nunique() > 1 else None,
        "mean_confidence": float(pd.to_numeric(sub.loc[keep, "mean_confidence"], errors="coerce").mean()),
        "median_confidence": float(pd.to_numeric(sub.loc[keep, "mean_confidence"], errors="coerce").median()),
    }


def add_review_columns(df: pd.DataFrame, status: str) -> pd.DataFrame:
    out = df[[c for c in REVIEW_COLS if c in df.columns]].copy()
    out.insert(0, "review_status", status)
    out.insert(1, "manual_de_direction_confirmed", "")
    out.insert(2, "manual_structure_confirmed", "")
    out.insert(3, "manual_notes", "")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    strict = pd.read_csv(STRICT_AGG)
    full = pd.read_csv(FULL_AGG)
    for df in (strict, full):
        df["abs_logFC"] = pd.to_numeric(df["logFC"], errors="coerce").abs()
        df["FDR_num"] = pd.to_numeric(df["FDR"], errors="coerce")
        df["is_correct"] = df["external_direction"].eq(df["predicted_direction"])

    metric_rows = [
        summarize(full, "full_all", full.index == full.index),
        summarize(full, "full_FDR05_abs05", (full["FDR_num"] <= 0.05) & (full["abs_logFC"] >= 0.5)),
        summarize(full, "full_FDR05_abs10", (full["FDR_num"] <= 0.05) & (full["abs_logFC"] >= 1.0)),
        summarize(strict, "strict_FDR05_abs10_all", strict.index == strict.index),
        summarize(strict, "strict_FDR05_abs10_conf90", strict["mean_confidence"] >= 0.90),
        summarize(strict, "strict_FDR05_abs10_conf95", strict["mean_confidence"] >= 0.95),
        summarize(strict, "strict_FDR05_abs10_consensus1", strict["prediction_consistency"] >= 1.0),
        summarize(
            strict,
            "strict_FDR05_abs10_conf90_consensus1",
            (strict["mean_confidence"] >= 0.90) & (strict["prediction_consistency"] >= 1.0),
        ),
    ]
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT_DIR / "figure6_reboot_v2_bpde_a549_metric_tiers.csv", index=False)

    correct = strict[strict["is_correct"]].sort_values(
        ["mean_confidence", "prediction_consistency", "abs_logFC"], ascending=[False, False, False]
    )
    wrong = strict[~strict["is_correct"]].sort_values(
        ["mean_confidence", "prediction_consistency", "abs_logFC"], ascending=[False, False, False]
    )
    highconf = strict[strict["mean_confidence"] >= 0.90].sort_values(
        ["is_correct", "mean_confidence"], ascending=[False, False]
    )
    add_review_columns(correct, "candidate_correct_high_confidence_first").to_csv(
        OUT_DIR / "figure6_reboot_v2_bpde_a549_correct_review_queue.csv", index=False
    )
    add_review_columns(wrong, "wrong_high_confidence_audit_first").to_csv(
        OUT_DIR / "figure6_reboot_v2_bpde_a549_wrong_review_queue.csv", index=False
    )
    add_review_columns(highconf, "high_confidence_mixed_manual_review").to_csv(
        OUT_DIR / "figure6_reboot_v2_bpde_a549_highconf_review_queue.csv", index=False
    )

    payload = {
        "strict_input": str(STRICT_AGG),
        "full_input": str(FULL_AGG),
        "strict_n": int(len(strict)),
        "strict_accuracy": float(strict["is_correct"].mean()),
        "strict_highconf90_n": int((strict["mean_confidence"] >= 0.90).sum()),
        "strict_highconf90_accuracy": float(strict[strict["mean_confidence"] >= 0.90]["is_correct"].mean()),
        "output_files": {
            "metrics": str(OUT_DIR / "figure6_reboot_v2_bpde_a549_metric_tiers.csv"),
            "correct_queue": str(OUT_DIR / "figure6_reboot_v2_bpde_a549_correct_review_queue.csv"),
            "wrong_queue": str(OUT_DIR / "figure6_reboot_v2_bpde_a549_wrong_review_queue.csv"),
            "highconf_queue": str(OUT_DIR / "figure6_reboot_v2_bpde_a549_highconf_review_queue.csv"),
        },
    }
    (OUT_DIR / "figure6_reboot_v2_bpde_a549_review_tables_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False)
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
