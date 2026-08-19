#!/usr/bin/env python3
"""Collect the locked DIRECT CV results for the 46-cell Figure 2.

The old mounted disk is treated as a read-only data source.  All derived,
paper-facing tables are written beside this script.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_OLD_ROOT = Path("/mnt/old_disk/jiangyun")
CORE_CELLS = {"A375", "A549", "HT29", "MCF7"}
EPOCH_RE = re.compile(
    r"Ep\s+(?P<epoch>\d+).*?VAL_AUC:(?P<auroc>\d*\.\d+)"
    r"\s+PRC:(?P<auprc>\d*\.\d+)\s+F1:(?P<f1>\d*\.\d+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-root", type=Path, default=DEFAULT_OLD_ROOT)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    return parser.parse_args()


def parse_log(path: Path, cell: str, fold: int) -> dict[str, object]:
    text = path.read_text(errors="replace")
    records = []
    for match in EPOCH_RE.finditer(text):
        records.append(
            {
                "epoch": int(match.group("epoch")),
                "auroc": float(match.group("auroc")),
                "auprc": float(match.group("auprc")),
                "f1_at_0_5": float(match.group("f1")),
            }
        )
    if not records:
        raise ValueError(f"No epoch metrics found in {path}")
    # The saved checkpoint is selected by maximum validation AUROC.  Keeping
    # AUPRC from that same epoch avoids optimistic metric-wise re-selection.
    selected = max(records, key=lambda row: (row["auroc"], -row["epoch"]))
    return {
        "cell": cell,
        "fold": fold,
        "selected_epoch": selected["epoch"],
        "auroc": selected["auroc"],
        "auprc": selected["auprc"],
        "f1_at_0_5": selected["f1_at_0_5"],
        "epochs_observed": len(records),
        "source_log": str(path),
        "source_group": "remaining_42_logs",
    }


def load_remaining_42(old_root: Path) -> pd.DataFrame:
    log_root = (
        old_root
        / "cgi_data_pipeline6/logs_training/direct_remaining_42"
    )
    rows: list[dict[str, object]] = []
    for cell_dir in sorted(path for path in log_root.iterdir() if path.is_dir()):
        for fold in range(5):
            candidates = sorted(cell_dir.glob(f"fold{fold}_cuda*.log"))
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected one log for {cell_dir.name} fold {fold}; "
                    f"found {len(candidates)}"
                )
            rows.append(parse_log(candidates[0], cell_dir.name, fold))
    return pd.DataFrame(rows)


def load_core_four(old_root: Path) -> pd.DataFrame:
    path = (
        old_root
        / "cgi_data_pipeline6/main_model_exp15_01/"
        "cv5_training_results_20260429.csv"
    )
    source = pd.read_csv(path)
    source = source[source["cell"].isin(CORE_CELLS)].copy()
    out = pd.DataFrame(
        {
            "cell": source["cell"],
            "fold": source["fold"].astype(int),
            "selected_epoch": source["best_epoch"].astype(int),
            "auroc": source["best_auc"].astype(float),
            "auprc": source["best_prc"].astype(float),
            "f1_at_0_5": source["best_f1"].astype(float),
            "epochs_observed": source["epochs"].astype(int),
            "source_log": source["log"].astype(str),
            "source_group": "core_four_locked_summary",
        }
    )
    return out


def load_support(old_root: Path) -> pd.DataFrame:
    path = (
        old_root
        / "cgi_data_pipeline7/03_DATA/all_cells_pretraining_audit/"
        "all_cell_training_readiness.csv"
    )
    source = pd.read_csv(path)
    keep = [
        "cell",
        "paper_cell",
        "training_ready",
        "model_rows",
        "model_compounds",
        "model_transcript_sequences",
        "model_up",
        "model_down",
        "valid_input_fraction",
        "n_folds",
    ]
    support = source[keep].copy()
    support = support.rename(
        columns={
            "paper_cell": "core_cell",
            "model_rows": "observations",
            "model_compounds": "chemicals",
            "model_transcript_sequences": "genes",
            "n_folds": "audit_n_folds",
        }
    )
    support["up_fraction"] = support["model_up"] / (
        support["model_up"] + support["model_down"]
    )
    return support


def load_core_benchmark(old_root: Path) -> pd.DataFrame:
    path = (
        old_root
        / "cgi_data_pipeline7/05_BASELINES_ABLATIONS/p0_sota/"
        "figure2_model_comparison/figure2_model_comparison_long.csv"
    )
    source = pd.read_csv(path)
    keep = [
        "cell",
        "fold",
        "method",
        "method_label",
        "method_group",
        "method_order",
        "auroc",
        "auprc",
        "balanced_accuracy",
        "macro_f1",
    ]
    return source[keep].copy()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    folds = pd.concat(
        [load_core_four(args.old_root), load_remaining_42(args.old_root)],
        ignore_index=True,
    ).sort_values(["cell", "fold"])
    duplicates = folds.duplicated(["cell", "fold"])
    if duplicates.any():
        raise RuntimeError("Duplicate cell/fold rows detected")
    if folds["cell"].nunique() != 46 or len(folds) != 230:
        raise RuntimeError(
            f"Expected 46 cells and 230 folds; got "
            f"{folds['cell'].nunique()} cells and {len(folds)} rows"
        )

    support = load_support(args.old_root)
    summary = (
        folds.groupby("cell", as_index=False)
        .agg(
            n_folds=("fold", "count"),
            auroc_mean=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            auroc_min=("auroc", "min"),
            auroc_max=("auroc", "max"),
            auprc_mean=("auprc", "mean"),
            auprc_sd=("auprc", "std"),
        )
        .merge(support, on="cell", how="left", validate="one_to_one")
    )
    summary["auroc_sem"] = summary["auroc_sd"] / np.sqrt(summary["n_folds"])
    summary["auprc_sem"] = summary["auprc_sd"] / np.sqrt(summary["n_folds"])
    summary["rank_auroc"] = summary["auroc_mean"].rank(
        ascending=False, method="min"
    ).astype(int)
    summary = summary.sort_values(["auroc_mean", "cell"], ascending=[False, True])

    core_benchmark = load_core_benchmark(args.old_root)
    folds.to_csv(args.out_dir / "direct_46cell_fold_metrics.csv", index=False)
    summary.to_csv(args.out_dir / "direct_46cell_summary.csv", index=False)
    core_benchmark.to_csv(args.out_dir / "core4_method_benchmark.csv", index=False)

    print(
        f"Wrote {len(folds)} fold rows across {folds['cell'].nunique()} cells; "
        f"mean cell AUROC={summary['auroc_mean'].mean():.4f}."
    )


if __name__ == "__main__":
    main()
