#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build a source-level label-space audit table from existing external artifacts.

The purpose is not to maximize DIRECT metrics. It asks whether a source is
eligible to be interpreted as a binary benchmark for the L1000 response
direction task.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"

V2_DIR = OUT_DIR / "v2_runs"
SOURCE_FILES = sorted(
    p
    for p in V2_DIR.glob("*_direct_v2_aggregates*.csv")
    if "smoke" not in p.name and "strict" not in p.name and "internal_" not in p.name
)

OVERLAP_FILES = [
    OUT_DIR / "figure6_gse310291_vs_internal_l1000_overlap_v1.csv",
    OUT_DIR / "figure6_gse25412_vs_internal_l1000_resveratrol_overlap_v1.csv",
    OUT_DIR / "figure6_more_exact_cell_vs_internal_l1000_overlap_v1.csv",
]


def get_series(df: pd.DataFrame, col: str, default=np.nan) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def safe_auc(y_true: pd.Series, score: pd.Series) -> float | None:
    y = pd.Series(y_true).dropna()
    if y.nunique() < 2:
        return None
    try:
        return float(roc_auc_score(y_true, score))
    except Exception:
        return None


def direction_to_binary(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().map({"up": 1, "down": 0})


def summarize_predictable_file(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        return []

    if "source_label_v2" not in df.columns:
        df["source_label_v2"] = path.stem
    if "dataset_id" not in df.columns:
        df["dataset_id"] = df["source_label_v2"]

    rows = []
    group_cols = ["source_label_v2"]
    for source_id, sub in df.groupby(group_cols[0], dropna=False):
        y = direction_to_binary(sub["external_direction"])
        score = pd.to_numeric(get_series(sub, "mean_prob_up"), errors="coerce")
        pred = direction_to_binary(get_series(sub, "predicted_direction"))
        valid = y.notna() & score.notna()
        if valid.sum() == 0:
            continue
        yy = y[valid].astype(int)
        ss = score[valid]
        pp = pred[valid].fillna((ss >= 0.5).astype(int)).astype(int)

        fdr = pd.to_numeric(get_series(sub, "FDR"), errors="coerce")
        logfc = pd.to_numeric(get_series(sub, "logFC"), errors="coerce")
        strong = (fdr <= 0.05) & (logfc.abs() >= 0.5)
        strict = (fdr <= 0.05) & (logfc.abs() >= 1.0)

        rows.append(
            {
                "source_id": source_id,
                "source_file": str(path),
                "audit_layer": "external_predictable_all",
                "cell": "|".join(sorted(sub.get("input_cell_line", pd.Series(dtype=str)).dropna().astype(str).unique())),
                "n_events": int(valid.sum()),
                "n_compounds": int(get_series(sub, "ChemicalID_std", None).fillna(get_series(sub, "ChemicalName", None)).nunique()),
                "n_genes": int(get_series(sub, "GeneID_std", None).fillna(get_series(sub, "GeneSymbol", None)).nunique()),
                "n_up": int((yy == 1).sum()),
                "n_down": int((yy == 0).sum()),
                "median_abs_logFC": float(logfc.abs().median()) if logfc.notna().any() else None,
                "n_fdr_0_05_abs_logfc_0_5": int(strong.sum()) if len(strong) else None,
                "n_fdr_0_05_abs_logfc_1_0": int(strict.sum()) if len(strict) else None,
                "direct_vs_external_auc": safe_auc(yy, ss),
                "direct_vs_external_accuracy_at_0_5": float(accuracy_score(yy, pp)),
                "direct_vs_external_balanced_accuracy_at_0_5": float(balanced_accuracy_score(yy, pp))
                if yy.nunique() == 2
                else None,
                "median_confidence": float(pd.to_numeric(get_series(sub, "mean_confidence"), errors="coerce").median())
                if "mean_confidence" in sub.columns
                else None,
                "recommended_role": None,
                "decision_reason": None,
            }
        )
    return rows


def summarize_overlap_file(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path, low_memory=False)
    if df.empty or "external_direction" not in df.columns:
        return []
    if "source_label_v2" not in df.columns:
        df["source_label_v2"] = path.stem

    rows = []
    for source_id, sub in df.groupby("source_label_v2", dropna=False):
        ext = direction_to_binary(sub["external_direction"])
        internal_col = None
        for col in ["internal_direction", "internal_direction_mean_z", "internal_direction_majority_label"]:
            if col in sub.columns:
                internal_col = col
                break
        direct_col = None
        for col in ["predicted_direction", "direct_direction"]:
            if col in sub.columns:
                direct_col = col
                break
        if internal_col is None:
            continue
        internal = direction_to_binary(sub[internal_col])
        direct = direction_to_binary(sub[direct_col]) if direct_col else pd.Series(index=sub.index, dtype=float)
        valid_ext_internal = ext.notna() & internal.notna()
        valid_direct_internal = direct.notna() & internal.notna()
        z_col = "zscore" if "zscore" in sub.columns else "mean_zscore" if "mean_zscore" in sub.columns else None
        logfc = pd.to_numeric(get_series(sub, "logFC"), errors="coerce")
        z = pd.to_numeric(sub[z_col], errors="coerce") if z_col else pd.Series(index=sub.index, dtype=float)

        ext_internal_agree = (
            float((ext[valid_ext_internal].astype(int) == internal[valid_ext_internal].astype(int)).mean())
            if valid_ext_internal.sum()
            else None
        )
        direct_internal_agree = (
            float((direct[valid_direct_internal].astype(int) == internal[valid_direct_internal].astype(int)).mean())
            if valid_direct_internal.sum()
            else None
        )
        pearson = None
        spearman = None
        corr_mask = logfc.notna() & z.notna()
        if corr_mask.sum() >= 3:
            pearson = float(np.corrcoef(logfc[corr_mask], z[corr_mask])[0, 1])
            spearman = float(pd.Series(logfc[corr_mask]).corr(pd.Series(z[corr_mask]), method="spearman"))

        eligible = (
            valid_ext_internal.sum() >= 50
            and ext_internal_agree is not None
            and ext_internal_agree >= 0.65
            and float(logfc.abs().median()) >= 0.25
        )
        rows.append(
            {
                "source_id": source_id,
                "source_file": str(path),
                "audit_layer": "external_vs_internal_l1000_overlap",
                "cell": "|".join(sorted(sub.get("input_cell_line", pd.Series(dtype=str)).dropna().astype(str).unique())),
                "n_events": int(len(sub)),
                "n_overlap_ext_internal": int(valid_ext_internal.sum()),
                "external_vs_internal_l1000_agreement": ext_internal_agree,
                "direct_vs_internal_l1000_agreement": direct_internal_agree,
                "external_logFC_vs_internal_z_pearson": pearson,
                "external_logFC_vs_internal_z_spearman": spearman,
                "median_abs_logFC": float(logfc.abs().median()) if logfc.notna().any() else None,
                "median_abs_internal_z": float(z.abs().median()) if z.notna().any() else None,
                "recommended_role": "eligible_binary_external_benchmark" if eligible else "label_space_mismatch_or_insufficient_overlap",
                "decision_reason": (
                    "pass: overlap>=50, ext-vs-L1000 agreement>=0.65, median abs logFC>=0.25"
                    if eligible
                    else "fail or pending: external label does not yet behave like L1000 strong z-score direction label"
                ),
            }
        )
    return rows


def main() -> None:
    rows = []
    for path in SOURCE_FILES:
        rows.extend(summarize_predictable_file(path))
    for path in OVERLAP_FILES:
        rows.extend(summarize_overlap_file(path))

    audit = pd.DataFrame(rows)
    if not audit.empty:
        audit = audit.sort_values(["audit_layer", "source_id"])
    out_csv = OUT_DIR / "figure6_source_level_label_space_audit_v1.csv"
    audit.to_csv(out_csv, index=False)

    summary = {
        "n_rows": int(len(audit)),
        "n_sources": int(audit["source_id"].nunique()) if not audit.empty else 0,
        "n_overlap_audit_rows": int((audit["audit_layer"] == "external_vs_internal_l1000_overlap").sum())
        if not audit.empty
        else 0,
        "n_eligible_binary_external_benchmark": int(
            (audit.get("recommended_role") == "eligible_binary_external_benchmark").sum()
        )
        if not audit.empty
        else 0,
        "output_csv": str(out_csv),
    }
    out_json = OUT_DIR / "figure6_source_level_label_space_audit_v1_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
