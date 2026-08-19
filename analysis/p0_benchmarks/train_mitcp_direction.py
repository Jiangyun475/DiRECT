#!/usr/bin/env python3
"""Run MiTCP on the current sparse direction-classification protocol.

MiTCP depends on Chemprop 1.5.x.  The current Rdpy310 environment does not ship
that dependency, so this script first prepares all fold-aligned files and then
exits with a clear status if Chemprop is unavailable.  In a Chemprop-enabled
environment it uses MiTCP's model/run_training code with fixed train/val/test
CSV files, not MiTCP's original random split.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prepare_mitcp_direction_data import DEFAULT_MITCP_ROOT, prepare, read_mitcp_gene_order
from protocol import (
    CELLS,
    DEFAULT_DATA_ROOT,
    P0_MITCP_DATA_ROOT,
    P0_RESULTS_ROOT,
    build_profile_split,
    masked_direction_metrics,
    write_json,
)


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def append_result_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_chemprop_mitcp(args: argparse.Namespace, prepared_dir: Path) -> dict[str, Any]:
    if not has_module("chemprop"):
        status = {
            "method": "MiTCP_direction",
            "cell": args.cell,
            "fold": args.fold,
            "status": "blocked_missing_dependency",
            "missing_dependency": "chemprop==1.5.2",
            "prepared_dir": str(prepared_dir),
            "notes": "Install/run MiTCP in a Chemprop 1.5.x environment, then rerun this script.",
        }
        write_json(args.out_dir / "mitcp_direction" / args.cell / f"fold{args.fold}" / "dependency_blocked.json", status)
        raise RuntimeError(status["notes"])

    sys.path.insert(0, str(args.mitcp_root.resolve()))
    import chemprop  # type: ignore
    from cross_validate import cross_validate  # type: ignore
    from run_training import run_training  # type: ignore

    run_dir = args.out_dir / "mitcp_direction" / args.cell / f"fold{args.fold}"
    fold_dir = run_dir / "fold_0"
    fold_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(prepared_dir / "train_full.csv", fold_dir / "train_full.csv")

    arguments = [
        "--data_path",
        str(prepared_dir / "train.csv"),
        "--separate_val_path",
        str(prepared_dir / "val.csv"),
        "--separate_test_path",
        str(prepared_dir / "val.csv"),
        "--dataset_type",
        "classification",
        "--save_dir",
        str(run_dir),
        "--loss_function",
        "binary_cross_entropy",
        "--metric",
        "auc",
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--dropout",
        str(args.dropout),
        "--ffn_hidden_size",
        str(args.ffn_hidden_size),
        "--ffn_num_layers",
        str(args.ffn_num_layers),
        "--num_folds",
        "1",
        "--seed",
        str(args.seed),
        "--pytorch_seed",
        str(args.seed),
    ]
    if args.cuda:
        arguments.append("--cuda")
        arguments.extend(["--gpu", str(args.gpu)])
    if args.save_preds:
        arguments.append("--save_preds")

    cp_args = chemprop.args.TrainArgs().parse_args(arguments)
    cp_args.save_smiles_splits = True
    mean_score, std_score = cross_validate(args=cp_args, train_func=run_training)

    pred_path = fold_dir / "test_preds.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"MiTCP did not write predictions: {pred_path}")
    pred_df = pd.read_csv(pred_path)
    gene_order = read_mitcp_gene_order(args.mitcp_root / "train_full.csv")
    split = build_profile_split(args.cell, args.fold, gene_order, data_root=args.data_root)
    pred_cols = [g for g in gene_order if g in pred_df.columns]
    if pred_cols != gene_order:
        raise RuntimeError("prediction gene columns do not match MiTCP gene order")
    scores = pred_df[gene_order].to_numpy(dtype=np.float32)
    if scores.shape != split.val_y.shape:
        raise RuntimeError(f"prediction shape {scores.shape} != val shape {split.val_y.shape}")
    metrics = masked_direction_metrics(split.val_y, scores, split.val_mask, split.val_weight)
    row = {
        "method": "MiTCP_direction",
        "cell": args.cell,
        "fold": args.fold,
        "best_epoch": "",
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "f1": metrics["f1"],
        "n_val_pairs": metrics["n_pairs"],
        "chemprop_mean_auc": float(mean_score),
        "chemprop_std_auc": float(std_score),
        "source": "mitcp_architecture_chemprop_masked_bce",
        "log_path": str(run_dir / "train.log"),
        "prediction_path": str(pred_path),
        "notes": "MiTCP adapted to sparse direction labels with fixed chemical-cold train/val/test files.",
    }
    write_json(run_dir / "result.json", row)
    append_result_csv(args.out_dir / "MITCP_DIRECTION_RESULTS.csv", row)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--mitcp_root", type=Path, default=DEFAULT_MITCP_ROOT)
    parser.add_argument("--prepared_root", type=Path, default=P0_MITCP_DATA_ROOT)
    parser.add_argument("--out_dir", type=Path, default=P0_RESULTS_ROOT)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--ffn_hidden_size", type=int, default=512)
    parser.add_argument("--ffn_num_layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save_preds", action="store_true", default=True)
    parser.add_argument("--prepare_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prep_args = argparse.Namespace(
        cell=args.cell,
        fold=args.fold,
        data_root=args.data_root,
        mitcp_train_full=args.mitcp_root / "train_full.csv",
        output_dir=args.prepared_root,
    )
    prepare(prep_args)
    prepared_dir = args.prepared_root / args.cell / f"fold{args.fold}"
    if args.prepare_only:
        return
    row = run_chemprop_mitcp(args, prepared_dir)
    print(json.dumps(row, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
