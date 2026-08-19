#!/usr/bin/env python3
"""Collect P0 SOTA comparison results into long and summary CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from protocol import CELLS, P0_ROOT, best_f1_threshold, binary_classification_metrics

DEFAULT_ROOT = P0_ROOT
PIPELINE6_FAIR_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/fair_baselines")
PIPELINE6_FULL_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01")
FULL_MODEL_METHOD = "DIRECT"


def add(rows: list[dict[str, Any]], row: dict[str, Any]) -> None:
    metric_fields = [
        "f1_at_0_5",
        "macro_f1",
        "negative_f1",
        "precision",
        "recall",
        "specificity",
        "balanced_accuracy",
        "threshold",
        "f1_calibrated",
        "precision_calibrated",
        "recall_calibrated",
        "specificity_calibrated",
        "balanced_accuracy_calibrated",
        "macro_f1_calibrated",
        "threshold_calibrated",
        "train_f1_at_calibrated_threshold",
        "f1_oracle",
        "precision_oracle",
        "recall_oracle",
        "threshold_oracle",
    ]
    out = {
        "method": row.get("method", ""),
        "cell": row.get("cell", ""),
        "fold": row.get("fold", ""),
        "best_epoch": row.get("best_epoch", ""),
        "auroc": row.get("auroc", ""),
        "auprc": row.get("auprc", ""),
        "f1": row.get("f1", ""),
        "n_pairs": row.get("n_pairs", row.get("n_val_pairs", "")),
        "source": row.get("source", ""),
        "result_path": row.get("result_path", ""),
        "log_path": row.get("log_path", ""),
        "notes": row.get("notes", ""),
    }
    for field in metric_fields:
        out[field] = row.get(field, "")
    rows.append(
        out
    )


def collect_json_results(rows: list[dict[str, Any]], result_root: Path) -> None:
    ciger_dirs = {
        "ciger_neuralfp_direction": "CIGER_NeuralFP_direction",
        "ciger_ecfp_direction": "CIGER_ECFP_direction",
        "ciger_neuralfp_native_rank_direction": "CIGER_NeuralFP_native_rank_direction",
        "ciger_ecfp_native_rank_direction": "CIGER_ECFP_native_rank_direction",
        "ciger_direction": "CIGER_ECFP_direction",
    }
    for dirname, method in ciger_dirs.items():
        for path in sorted((result_root / dirname).glob("*/fold*/result.json")):
            with open(path, encoding="utf-8") as f:
                row = json.load(f)
            row["method"] = method
            row["result_path"] = str(path)
            if dirname == "ciger_direction":
                row["notes"] = f"Legacy ECFP CIGER path; {row.get('notes', '')}".strip()
            add(rows, row)
    for path in sorted((result_root / "mitcp_direction").glob("*/fold*/result.json")):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        row["result_path"] = str(path)
        add(rows, row)
    for path in sorted((result_root / "prnet_direction").glob("*/fold*/result.json")):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        row["method"] = row.get("method", "PRNet_direction")
        row["result_path"] = str(path)
        add(rows, row)
    for path in sorted((result_root / "deepce_strict_direction").glob("*/fold*/result.json")):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        row["method"] = row.get("method", "DeepCE-cls-direction-strictP0")
        row["result_path"] = str(path)
        add(rows, row)
    for path in sorted((result_root / "minimal_concat_direction").glob("*/fold*/result.json")):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        row["method"] = row.get("method", "GNN_CNN_Concat")
        row["result_path"] = str(path)
        add(rows, row)
    for path in sorted((result_root / "fair_ml_expanded").glob("*/*/fold*/result.json")):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        row["result_path"] = str(path)
        add(rows, row)


def collect_xgb(rows: list[dict[str, Any]], result_root: Path) -> None:
    csv_path = result_root / "xgb_fair_ml" / "FAIR_ML_BASELINE_RESULTS.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    for _, r in df.iterrows():
        if str(r.get("method", "")) != "xgb":
            continue
        add(
            rows,
            {
                "method": "XGBoost_ECFP_GeneKmer",
                "cell": r["cell"],
                "fold": int(r["fold"]),
                "auroc": float(r["auroc"]),
                "auprc": float(r["auprc"]),
                "f1": float(r["f1"]),
                "n_pairs": int(r["n_val"]),
                "source": "fair_ml_xgboost",
                "result_path": str(csv_path),
                "notes": "Morgan fingerprint + gene k-mer sparse concat; same chemical-cold fold.",
            },
        )


def collect_fair_ml_csv(rows: list[dict[str, Any]], csv_path: Path, source: str) -> None:
    if not csv_path.exists():
        return
    method_names = {
        "rf": "RF_ECFP_GeneKmer",
        "logreg": "LogReg_ECFP_GeneKmer",
        "xgb": "XGBoost_ECFP_GeneKmer",
    }
    df = pd.read_csv(csv_path)
    existing = {(str(r.get("method", "")), str(r.get("cell", "")), int(r.get("fold", -1))) for r in rows if str(r.get("fold", "")).strip() != ""}
    for _, r in df.iterrows():
        method = str(r.get("method", ""))
        if method == "sgd_logreg":
            # The existing SGD linear probe stays near random on every cell
            # (mean AUROC ~= 0.54).  Keep it out of formal comparison tables;
            # it is documented as a failed diagnostic in the audit notes.
            continue
        method_name = method_names.get(method, method)
        key = (method_name, str(r["cell"]), int(r["fold"]))
        if key in existing:
            continue
        add(
            rows,
            {
                "method": method_name,
                "cell": r["cell"],
                "fold": int(r["fold"]),
                "auroc": float(r["auroc"]),
                "auprc": float(r["auprc"]) if pd.notna(r.get("auprc", None)) else "",
                "f1": float(r["f1"]) if pd.notna(r.get("f1", None)) else "",
                "n_pairs": int(r["n_val"]),
                "source": source,
                "result_path": str(csv_path),
                "notes": "Classical ML pair-level reference: Morgan fingerprint + gene k-mer sparse concat on the same chemical-cold folds.",
            },
        )


def collect_p0_fair_ml(rows: list[dict[str, Any]], result_root: Path) -> None:
    collect_fair_ml_csv(rows, result_root / "fair_ml" / "FAIR_ML_BASELINE_RESULTS.csv", "p0_fair_ml_reference")


def collect_existing_fair_ml(rows: list[dict[str, Any]], fair_root: Path) -> None:
    collect_fair_ml_csv(rows, fair_root / "FAIR_ML_BASELINE_RESULTS.csv", "existing_fair_ml_reference")


def collect_existing_deepce(rows: list[dict[str, Any]], fair_root: Path) -> None:
    csv_path = fair_root / "DEEPCE_DIRECTION_RESULTS.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    for _, r in df.iterrows():
        add(
            rows,
            {
                "method": r["method"],
                "cell": r["cell"],
                "fold": int(r["fold"]),
                "best_epoch": int(r["best_epoch"]),
                "auroc": float(r["auroc"]),
                "source": "existing_deepce_direction",
                "result_path": str(csv_path),
                "log_path": r.get("log_path", ""),
                "notes": "Existing DeepCE direction-classification baseline from the fair-baseline workspace.",
            },
        )


def collect_existing_gnn_concat(rows: list[dict[str, Any]], fair_root: Path) -> None:
    """Expose the existing MinimalConcat_all as the clean GNN-CNN concat baseline."""
    existing = {(str(r.get("method", "")), str(r.get("cell", "")), int(r.get("fold", -1))) for r in rows if str(r.get("fold", "")).strip() != ""}
    pattern = re.compile(r"Ep\s+(\d+).*VAL_AUC:([0-9.]+)\s+PRC:([0-9.]+)\s+F1:([0-9.]+)")
    for log in sorted((fair_root / "logs" / "minimal").glob("*/*.log")):
        if "drug_only" in log.name or "gene_only" in log.name:
            continue
        best = None
        for line in log.read_text(errors="ignore").splitlines():
            match = pattern.search(line)
            if not match:
                continue
            epoch, auc, prc, f1 = int(match.group(1)), float(match.group(2)), float(match.group(3)), float(match.group(4))
            if best is None or auc > best["auroc"]:
                best = {"best_epoch": epoch, "auroc": auc, "auprc": prc, "f1": f1}
        if best is None:
            continue
        fold_m = re.search(r"_fold(\d+)_", log.name)
        fold = int(fold_m.group(1)) if fold_m else ""
        if ("GNN_CNN_Concat", log.parent.name, fold) in existing:
            continue
        add(
            rows,
            {
                "method": "GNN_CNN_Concat",
                "cell": log.parent.name,
                "fold": fold,
                **best,
                "source": "existing_minimal_concat_all",
                "log_path": str(log),
                "notes": "Existing standard GIN drug encoder + GeneCNN mean encoder + concat MLP baseline.",
            },
        )


def collect_full_adaptive_proposal(rows: list[dict[str, Any]], full_root: Path) -> None:
    """Add the final full model using the locked CV5 training CSV and val predictions."""
    train_csv = full_root / "cv5_training_results_20260429.csv"
    explain_root = full_root / "cv5_explain"
    if not train_csv.exists():
        return
    df = pd.read_csv(train_csv)
    for _, r in df.iterrows():
        cell = str(r["cell"])
        fold = int(r["fold"])
        pred_path = explain_root / cell / f"fold{fold}" / "outputs" / "val_predictions.csv"
        metrics: dict[str, Any] = {}
        if pred_path.exists():
            pred = pd.read_csv(pred_path)
            y = pred["label"].astype(int).to_numpy()
            prob = pred["prob"].astype(float).to_numpy()
            cls = binary_classification_metrics(y, (prob >= 0.5).astype(int))
            oracle = best_f1_threshold(y, prob)
            metrics.update(
                {
                    "f1_at_0_5": cls["f1"],
                    "macro_f1": cls["macro_f1"],
                    "negative_f1": cls["negative_f1"],
                    "precision": cls["precision"],
                    "recall": cls["recall"],
                    "specificity": cls["specificity"],
                    "balanced_accuracy": cls["balanced_accuracy"],
                    "threshold": 0.5,
                    "f1_oracle": oracle["f1"],
                    "precision_oracle": oracle["precision"],
                    "recall_oracle": oracle["recall"],
                    "threshold_oracle": oracle["threshold"],
                    "n_pairs": len(pred),
                }
            )
        add(
            rows,
            {
                "method": FULL_MODEL_METHOD,
                "cell": cell,
                "fold": fold,
                "best_epoch": int(r["best_epoch"]) if pd.notna(r.get("best_epoch", None)) else "",
                "auroc": float(r["best_auc"]),
                "auprc": float(r["best_prc"]),
                "f1": float(r["best_f1"]),
                "source": "full_model_cv5_training_results_and_val_predictions",
                "result_path": str(pred_path if pred_path.exists() else train_csv),
                "log_path": str(full_root / str(r["log"])),
                "notes": "Final DIRECT full model; main metrics from locked CV5 training CSV, threshold metrics from matching val_predictions.csv. Calibrated threshold metrics require train-split predictions and are intentionally blank.",
                **metrics,
            },
        )


def write_outputs(rows: list[dict[str, Any]], root: Path) -> None:
    out_long = root / "P0_SOTA_RESULTS_LONG.csv"
    out_summary = root / "P0_SOTA_RESULTS_SUMMARY.csv"
    out_summary_complete = root / "P0_SOTA_RESULTS_SUMMARY_COMPLETE.csv"
    out_by_cell = root / "P0_SOTA_RESULTS_BY_CELL.csv"
    out_coverage = root / "P0_SOTA_COVERAGE.csv"
    out_long_complete = root / "P0_SOTA_RESULTS_LONG_COMPLETE.csv"
    out_long.parent.mkdir(parents=True, exist_ok=True)
    with open(out_long, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "method",
            "cell",
            "fold",
            "best_epoch",
            "auroc",
            "auprc",
            "f1",
            "f1_at_0_5",
            "macro_f1",
            "negative_f1",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "threshold",
            "f1_calibrated",
            "precision_calibrated",
            "recall_calibrated",
            "specificity_calibrated",
            "balanced_accuracy_calibrated",
            "macro_f1_calibrated",
            "threshold_calibrated",
            "train_f1_at_calibrated_threshold",
            "f1_oracle",
            "precision_oracle",
            "recall_oracle",
            "threshold_oracle",
            "n_pairs",
            "source",
            "result_path",
            "log_path",
            "notes",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    if rows:
        df = pd.DataFrame(rows)
        metric_cols = [
            "auroc",
            "auprc",
            "f1",
            "f1_at_0_5",
            "macro_f1",
            "precision",
            "recall",
            "specificity",
            "balanced_accuracy",
            "f1_calibrated",
            "balanced_accuracy_calibrated",
            "macro_f1_calibrated",
            "f1_oracle",
        ]
        for col in metric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce")

        coverage_rows = []
        expected_cells = set(CELLS)
        expected_folds = set(range(5))
        for (method, cell), sub in df.groupby(["method", "cell"], dropna=False):
            folds = sorted(int(x) for x in sub["fold"].dropna().unique())
            coverage_rows.append(
                {
                    "method": method,
                    "cell": cell,
                    "n_folds": len(folds),
                    "folds": " ".join(map(str, folds)),
                    "complete_cv5": set(folds) == expected_folds,
                }
            )
        coverage = pd.DataFrame(coverage_rows)
        coverage.to_csv(out_coverage, index=False)

        by_cell = (
            df.groupby(["method", "cell"])
            .agg(
                count=("auroc", "count"),
                auroc_mean=("auroc", "mean"),
                auroc_std=("auroc", "std"),
                auprc_mean=("auprc", "mean"),
                f1_mean=("f1", "mean"),
                macro_f1_mean=("macro_f1", "mean"),
                balanced_accuracy_mean=("balanced_accuracy", "mean"),
                f1_calibrated_mean=("f1_calibrated", "mean"),
                macro_f1_calibrated_mean=("macro_f1_calibrated", "mean"),
                balanced_accuracy_calibrated_mean=("balanced_accuracy_calibrated", "mean"),
                f1_oracle_mean=("f1_oracle", "mean"),
            )
            .reset_index()
        )
        by_cell = by_cell.merge(coverage[["method", "cell", "n_folds", "complete_cv5"]], on=["method", "cell"], how="left")
        by_cell.to_csv(out_by_cell, index=False)

        method_coverage = (
            coverage.groupby("method")
            .agg(
                n_cells=("cell", "nunique"),
                n_complete_cv5_cells=("complete_cv5", "sum"),
            )
            .reset_index()
        )
        method_coverage["complete_4cell_cv5"] = method_coverage.apply(
            lambda r: int(r["n_cells"]) == len(expected_cells) and int(r["n_complete_cv5_cells"]) == len(expected_cells),
            axis=1,
        )
        summary = (
            df.groupby("method")
            .agg(
                count=("auroc", "count"),
                auroc_mean=("auroc", "mean"),
                auroc_std=("auroc", "std"),
                auprc_mean=("auprc", "mean"),
                f1_mean=("f1", "mean"),
                macro_f1_mean=("macro_f1", "mean"),
                balanced_accuracy_mean=("balanced_accuracy", "mean"),
                f1_calibrated_mean=("f1_calibrated", "mean"),
                macro_f1_calibrated_mean=("macro_f1_calibrated", "mean"),
                balanced_accuracy_calibrated_mean=("balanced_accuracy_calibrated", "mean"),
                f1_oracle_mean=("f1_oracle", "mean"),
            )
            .reset_index()
        )
        summary = summary.merge(method_coverage, on="method", how="left")
        summary.to_csv(out_summary, index=False)
        complete_methods = set(summary.loc[summary["complete_4cell_cv5"] == True, "method"])
        summary[summary["method"].isin(complete_methods)].to_csv(out_summary_complete, index=False)
        df[df["method"].isin(complete_methods)].to_csv(out_long_complete, index=False)
    print(f"wrote {out_long} rows={len(rows)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fair_root", type=Path, default=PIPELINE6_FAIR_ROOT)
    parser.add_argument("--full_root", type=Path, default=PIPELINE6_FULL_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    result_root = args.root / "results"
    collect_full_adaptive_proposal(rows, args.full_root)
    collect_json_results(rows, result_root)
    collect_xgb(rows, result_root)
    collect_p0_fair_ml(rows, result_root)
    collect_existing_fair_ml(rows, args.fair_root)
    collect_existing_deepce(rows, args.fair_root)
    collect_existing_gnn_concat(rows, args.fair_root)
    write_outputs(rows, args.root)


if __name__ == "__main__":
    main()
