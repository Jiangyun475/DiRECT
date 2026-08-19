#!/usr/bin/env python3
"""Build unified Figure 2 model-comparison source tables."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover - optional dependency in plotting envs.
    wilcoxon = None


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
P0_ROOT = ROOT / "05_BASELINES_ABLATIONS" / "p0_sota"
OUT_DIR = P0_ROOT / "figure2_model_comparison"
OLD_LONG = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/fair_baselines/FAIR_ALL_RESULTS_LONG.csv")
P0_LONG = P0_ROOT / "P0_SOTA_RESULTS_LONG.csv"
RESULTS_ROOT = P0_ROOT / "results"

CELLS = ["A375", "A549", "HT29", "MCF7"]
FOLDS = [0, 1, 2, 3, 4]

METHOD_META = {
    "DrugOnly": {
        "label": "Chemical-only",
        "group": "signal_floor",
        "order": 10,
        "panel_a": True,
        "panel_b": False,
        "panel_c": False,
        "source_note": "Saved MinimalConcat chemical-only checkpoints re-evaluated with expanded validation metrics.",
    },
    "GeneOnly": {
        "label": "Gene-only",
        "group": "signal_floor",
        "order": 20,
        "panel_a": True,
        "panel_b": False,
        "panel_c": False,
        "source_note": "Saved MinimalConcat gene-only checkpoints re-evaluated with expanded validation metrics.",
    },
    "RF_ECFP_GeneKmer": {
        "label": "Random forest",
        "group": "ml_baseline",
        "order": 30,
        "panel_a": True,
        "panel_b": False,
        "panel_c": False,
        "source_note": "P0 expanded classical ML retrain; ECFP + gene k-mer features.",
    },
    "XGBoostLight_ECFP_GeneKmer": {
        "label": "XGBoostLight",
        "group": "ml_baseline",
        "order": 40,
        "panel_a": True,
        "panel_b": False,
        "panel_c": False,
        "source_note": "P0 light XGBoost retrain; ECFP + gene k-mer features.",
    },
    "DeepCE_direction_strictP0": {
        "label": "DeepCE-dir",
        "group": "sota",
        "order": 60,
        "panel_a": True,
        "panel_b": True,
        "panel_c": True,
        "source_note": "P0 strict direction-classification adapter.",
    },
    "CIGER_NeuralFP_direction": {
        "label": "CIGER-NeuralFP-dir",
        "group": "sota",
        "order": 50,
        "panel_a": True,
        "panel_b": True,
        "panel_c": True,
        "source_note": "P0 CIGER NeuralFP direction adapter.",
    },
    "GNN_CNN_Concat": {
        "label": "GNN-CNN concat (structural baseline; ours-ablated)",
        "group": "structural_baseline",
        "order": 70,
        "panel_a": True,
        "panel_b": True,
        "panel_c": False,
        "source_note": "Re-evaluated MinimalConcat all; structural baseline from our ablated model family, not an external SOTA competitor.",
    },
    "PRNet_direction": {
        "label": "PRNet-dir",
        "group": "sota",
        "order": 80,
        "panel_a": True,
        "panel_b": True,
        "panel_c": True,
        "source_note": "P0 PRNet direction adapter.",
    },
    "DIRECT": {
        "label": "DIRECT",
        "group": "ours",
        "order": 90,
        "panel_a": True,
        "panel_b": True,
        "panel_c": False,
        "source_note": "Locked CV5 full model metrics plus matched validation predictions.",
    },
}

JSON_SOURCES = {
    "RF_ECFP_GeneKmer": "fair_ml_expanded/rf/*/fold*/result.json",
    "XGBoostLight_ECFP_GeneKmer": "fair_ml_expanded/xgb_light/*/fold*/result.json",
    "DeepCE_direction_strictP0": "deepce_strict_direction/*/fold*/result.json",
    "CIGER_NeuralFP_direction": "ciger_neuralfp_direction/*/fold*/result.json",
    "GNN_CNN_Concat": "minimal_concat_direction/*/fold*/result.json",
    "PRNet_direction": "prnet_direction/*/fold*/result.json",
}

SOURCE_PATHS = {
    "DrugOnly": str(RESULTS_ROOT / "minimal_concat_drug_only_direction/<cell>/fold<fold>/result.json"),
    "GeneOnly": str(RESULTS_ROOT / "minimal_concat_gene_only_direction/<cell>/fold<fold>/result.json"),
    "DIRECT": str(P0_LONG),
    "RF_ECFP_GeneKmer": str(RESULTS_ROOT / "fair_ml_expanded/rf/<cell>/fold<fold>/result.json"),
    "XGBoostLight_ECFP_GeneKmer": str(RESULTS_ROOT / "fair_ml_expanded/xgb_light/<cell>/fold<fold>/result.json"),
    "DeepCE_direction_strictP0": str(RESULTS_ROOT / "deepce_strict_direction/<cell>/fold<fold>/result.json"),
    "CIGER_NeuralFP_direction": str(RESULTS_ROOT / "ciger_neuralfp_direction/<cell>/fold<fold>/result.json"),
    "GNN_CNN_Concat": str(RESULTS_ROOT / "minimal_concat_direction/<cell>/fold<fold>/result.json"),
    "PRNet_direction": str(RESULTS_ROOT / "prnet_direction/<cell>/fold<fold>/result.json"),
}

FLOOR_JSON_SOURCES = {
    "DrugOnly": "minimal_concat_drug_only_direction/*/fold*/result.json",
    "GeneOnly": "minimal_concat_gene_only_direction/*/fold*/result.json",
}

METRICS = [
    "auroc",
    "auprc",
    "f1",
    "macro_f1",
    "precision",
    "recall",
    "specificity",
    "balanced_accuracy",
    "f1_calibrated",
    "f1_oracle",
]


def as_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def add_meta(row: dict[str, Any], method: str) -> dict[str, Any]:
    meta = METHOD_META[method]
    row.update(
        {
            "method": method,
            "method_label": meta["label"],
            "method_group": meta["group"],
            "method_order": meta["order"],
            "panel_a": meta["panel_a"],
            "panel_b": meta["panel_b"],
            "panel_c": meta["panel_c"],
            "source_note": meta["source_note"],
        }
    )
    return row


def load_floor_controls_from_json() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, pattern in FLOOR_JSON_SOURCES.items():
        for path in sorted(RESULTS_ROOT.glob(pattern)):
            record = json.loads(path.read_text())
            row = {
                "cell": record["cell"],
                "fold": int(record["fold"]),
                "source_path": str(path),
                "source_method": record.get("method", method),
            }
            for metric in METRICS:
                row[metric] = as_float(record.get(metric))
            rows.append(add_meta(row, method))
    return rows


def load_floor_controls_from_old_long() -> list[dict[str, Any]]:
    df = pd.read_csv(OLD_LONG)
    mapping = {
        "MinimalConcat_drug_only": "DrugOnly",
        "MinimalConcat_gene_only": "GeneOnly",
    }
    rows: list[dict[str, Any]] = []
    for old_method, method in mapping.items():
        sub = df[df["method"].eq(old_method)].copy()
        for record in sub.to_dict("records"):
            row = {
                "cell": record["cell"],
                "fold": int(record["fold"]),
                "auroc": as_float(record.get("auroc")),
                "auprc": as_float(record.get("auprc")),
                "f1": as_float(record.get("f1")),
                "source_path": str(OLD_LONG),
                "source_method": old_method,
            }
            rows.append(add_meta(row, method))
    return rows


def load_floor_controls() -> list[dict[str, Any]]:
    rows = load_floor_controls_from_json()
    observed = {(r["method"], r["cell"], int(r["fold"])) for r in rows}
    expected = {(m, c, f) for m in FLOOR_JSON_SOURCES for c in CELLS for f in FOLDS}
    if expected.issubset(observed):
        return rows
    return load_floor_controls_from_old_long()


def load_full_model() -> list[dict[str, Any]]:
    df = pd.read_csv(P0_LONG)
    sub = df[df["method"].eq("DIRECT")].copy()
    rows: list[dict[str, Any]] = []
    for record in sub.to_dict("records"):
        row = {
            "cell": record["cell"],
            "fold": int(record["fold"]),
            "source_path": record.get("result_path", str(P0_LONG)),
            "source_method": "DIRECT",
        }
        for metric in METRICS:
            row[metric] = as_float(record.get(metric))
        rows.append(add_meta(row, "DIRECT"))
    return rows


def load_json_method(method: str, pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(RESULTS_ROOT.glob(pattern)):
        record = json.loads(path.read_text())
        row = {
            "cell": record["cell"],
            "fold": int(record["fold"]),
            "source_path": str(path),
            "source_method": record.get("method", method),
        }
        for metric in METRICS:
            row[metric] = as_float(record.get(metric))
        rows.append(add_meta(row, method))
    return rows


def validate_complete(df: pd.DataFrame) -> pd.DataFrame:
    expected_methods = set(METHOD_META)
    observed_methods = set(df["method"])
    missing_methods = sorted(expected_methods - observed_methods)
    if missing_methods:
        raise RuntimeError(f"Missing methods: {missing_methods}")

    expected = {(m, c, f) for m in METHOD_META for c in CELLS for f in FOLDS}
    observed = {(r.method, r.cell, int(r.fold)) for r in df.itertuples()}
    missing_rows = sorted(expected - observed)
    if missing_rows:
        raise RuntimeError(f"Missing method/cell/fold rows: {missing_rows[:20]}")

    dup = df.duplicated(["method", "cell", "fold"], keep=False)
    if dup.any():
        raise RuntimeError(f"Duplicate method/cell/fold rows:\n{df.loc[dup, ['method', 'cell', 'fold']]}")
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for method, sub in df.groupby("method", sort=False):
        meta = METHOD_META[method]
        row: dict[str, Any] = {
            "method": method,
            "method_label": meta["label"],
            "method_group": meta["group"],
            "method_order": meta["order"],
            "n": len(sub),
            "n_cells": sub["cell"].nunique(),
            "panel_a": meta["panel_a"],
            "panel_b": meta["panel_b"],
            "panel_c": meta["panel_c"],
        }
        for metric in METRICS:
            vals = pd.to_numeric(sub[metric], errors="coerce")
            row[f"{metric}_mean"] = vals.mean()
            row[f"{metric}_std"] = vals.std(ddof=1)
            row[f"{metric}_sem"] = vals.std(ddof=1) / math.sqrt(vals.notna().sum()) if vals.notna().sum() > 1 else math.nan
        records.append(row)
    out = pd.DataFrame(records).sort_values("method_order").reset_index(drop=True)
    full_auroc = out.loc[out["method"].eq("DIRECT"), "auroc_mean"].iloc[0]
    out["delta_auroc_vs_full"] = out["auroc_mean"] - full_auroc
    return out


def build_paired_deltas(df: pd.DataFrame) -> pd.DataFrame:
    full = df[df["method"].eq("DIRECT")][["cell", "fold", "auroc"]].rename(
        columns={"auroc": "full_auroc"}
    )
    competitors = df[df["method"].ne("DIRECT")].copy()
    rows: list[dict[str, Any]] = []
    for method, sub in competitors.groupby("method", sort=False):
        merged = full.merge(sub[["method", "method_label", "method_group", "cell", "fold", "auroc"]], on=["cell", "fold"])
        for record in merged.to_dict("records"):
            rows.append(
                {
                    "competitor": method,
                    "competitor_label": record["method_label"],
                    "competitor_group": record["method_group"],
                    "cell": record["cell"],
                    "fold": int(record["fold"]),
                    "full_auroc": record["full_auroc"],
                    "competitor_auroc": record["auroc"],
                    "delta_auroc": record["full_auroc"] - record["auroc"],
                    "panel_c": bool(METHOD_META[method]["panel_c"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["competitor", "cell", "fold"]).reset_index(drop=True)


def build_paired_summary(deltas: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method, sub in deltas.groupby("competitor", sort=False):
        vals = pd.to_numeric(sub["delta_auroc"], errors="coerce")
        pvalue = math.nan
        if wilcoxon is not None and len(vals) == 20:
            pvalue = float(wilcoxon(vals, alternative="greater").pvalue)
        rows.append(
            {
                "competitor": method,
                "competitor_label": sub["competitor_label"].iloc[0],
                "competitor_group": sub["competitor_group"].iloc[0],
                "n": len(vals),
                "mean_delta_auroc": vals.mean(),
                "std_delta_auroc": vals.std(ddof=1),
                "sem_delta_auroc": vals.std(ddof=1) / math.sqrt(len(vals)) if len(vals) > 1 else math.nan,
                "wins_full_gt_competitor": int((vals > 0).sum()),
                "losses_full_lt_competitor": int((vals < 0).sum()),
                "wilcoxon_greater_p": pvalue,
                "panel_c": bool(sub["panel_c"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def build_source_manifest() -> pd.DataFrame:
    rows = []
    for method, meta in METHOD_META.items():
        rows.append(
            {
                "method": method,
                "method_label": meta["label"],
                "method_group": meta["group"],
                "method_order": meta["order"],
                "source_path_or_pattern": SOURCE_PATHS[method],
                "source_note": meta["source_note"],
                "panel_a": meta["panel_a"],
                "panel_b": meta["panel_b"],
                "panel_c": meta["panel_c"],
            }
        )
    return pd.DataFrame(rows).sort_values("method_order").reset_index(drop=True)


def write_readme() -> None:
    readme = """# Figure 2 Model Comparison Source Data

This directory contains the unified source tables for the revised Fig. 2
chemical cold-start direction-prediction comparison.

## Files

- `figure2_model_comparison_long.csv`: one row per method/cell/fold.
- `figure2_model_comparison_summary.csv`: method-level mean/std/SEM for all metrics.
- `figure2_model_comparison_paired_deltas.csv`: fold-matched AUROC deltas vs the full model.
- `figure2_model_comparison_paired_delta_summary.csv`: paired-delta summary and Wilcoxon p-values.
- `figure2_model_comparison_sources.csv`: machine-readable source manifest.
- `figure2_model_comparison.png`: rendered figure preview.
- `figure2_model_comparison.pdf`: vector figure output.
- `FIGURE2_DESIGN.md`: panel-level plotting design and interpretation notes.
- `../build_figure2_model_comparison_table.py`: reproducible table builder.
- `../plot_figure2_model_comparison.py`: plotting script.

## Task Protocol

- Task: direction prediction under chemical cold-start splits.
- Cells: A375, A549, HT29, MCF7.
- Folds: 5 chemical-cold folds per cell, 20 rows per complete method.
- Direction labels: positive and negative high-confidence response directions from the P0 protocol.
- Panel A metrics: AUROC, AUPRC, balanced accuracy, and Macro-F1.
- Panel B metrics: AUROC and AUPRC.
- Panel C metric: fold-matched AUROC gain.

## Method Groups

- `signal_floor`: Chemical-only and Gene-only controls. These establish task difficulty and should appear in Panel A.
- `ml_baseline`: Random forest and XGBoostLight on ECFP + gene k-mer features.
- `structural_baseline`: GNN-CNN concat/MinimalConcat all. This is an
  our-model structural reference, not an external SOTA competitor.
- `sota`: adapted external SOTA direction baselines, currently DeepCE, CIGER, and PRNet.
- `ours`: DIRECT full model.

## Data Sources

| Method | Source |
|---|---|
| Chemical-only | `../results/minimal_concat_drug_only_direction/<cell>/fold<fold>/result.json` |
| Gene-only | `../results/minimal_concat_gene_only_direction/<cell>/fold<fold>/result.json` |
| DIRECT | `../P0_SOTA_RESULTS_LONG.csv`, full rows sourced from locked CV5 training and matched validation predictions |
| Random forest | `../results/fair_ml_expanded/rf/<cell>/fold<fold>/result.json` |
| XGBoostLight | `../results/fair_ml_expanded/xgb_light/<cell>/fold<fold>/result.json` |
| DeepCE-dir | `../results/deepce_strict_direction/<cell>/fold<fold>/result.json` |
| CIGER-NeuralFP-dir | `../results/ciger_neuralfp_direction/<cell>/fold<fold>/result.json` |
| GNN-CNN concat structural baseline | `../results/minimal_concat_direction/<cell>/fold<fold>/result.json` |
| PRNet-dir | `../results/prnet_direction/<cell>/fold<fold>/result.json` |

## Recommended Fig. 2 Use

Panel A should read `figure2_model_comparison_long.csv` and include rows where
`panel_a == True`. Use method order from `method_order` and show AUROC, AUPRC,
balanced accuracy, and Macro-F1 as aligned dot plots.

Panel B should include rows where `panel_b == True`. It is a compact cell-line
AUROC-AUPRC landscape for top-tier multi-input methods.

Panel C should read `figure2_model_comparison_paired_deltas.csv` and include
`panel_c == True`. This keeps the inferential panel focused on true competitors:
DeepCE, CIGER, and PRNet. GNN-CNN concat/MinimalConcat is excluded from Panel c
because it is an internal structural baseline, not an external competitor.

## Excluded Models

- `LogReg_ECFP_GeneKmer`: not included; both SAGA and liblinear variants failed to
  produce even one fold within a reasonable time on the current high-dimensional
  pair-level sparse feature matrix.
- `SGDLogReg_ECFP_GeneKmer`: not included; previous diagnostic runs were near random.
- Heavy `XGBoost_ECFP_GeneKmer` depth-18 run: not included; it was a partial,
  resource-heavy diagnostic and is superseded by `XGBoostLight_ECFP_GeneKmer`.
- TranSiGen-dir and XPert-dir: not included because complete local 20-fold adapted
  P0 result sets are not available in this workspace.
- Global readout: not included in Fig. 2. It has only five available paired folds;
  its marginal mean AUROC is misleadingly high, while the paired delta favors the
  full model in all five available folds.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.extend(load_floor_controls())
    rows.extend(load_full_model())
    for method, pattern in JSON_SOURCES.items():
        rows.extend(load_json_method(method, pattern))

    df = pd.DataFrame(rows)
    for metric in METRICS:
        if metric not in df:
            df[metric] = math.nan
    df = validate_complete(df)
    df = df.sort_values(["method_order", "cell", "fold"]).reset_index(drop=True)

    summary = build_summary(df)
    deltas = build_paired_deltas(df)
    delta_summary = build_paired_summary(deltas)
    source_manifest = build_source_manifest()

    df.to_csv(OUT_DIR / "figure2_model_comparison_long.csv", index=False)
    summary.to_csv(OUT_DIR / "figure2_model_comparison_summary.csv", index=False)
    deltas.to_csv(OUT_DIR / "figure2_model_comparison_paired_deltas.csv", index=False)
    delta_summary.to_csv(OUT_DIR / "figure2_model_comparison_paired_delta_summary.csv", index=False)
    source_manifest.to_csv(OUT_DIR / "figure2_model_comparison_sources.csv", index=False)
    write_readme()

    print(f"wrote {OUT_DIR}")
    print(f"long rows={len(df)} methods={df['method'].nunique()}")


if __name__ == "__main__":
    main()
