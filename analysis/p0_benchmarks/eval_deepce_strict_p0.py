#!/usr/bin/env python3
"""Re-evaluate saved DeepCE direction checkpoints under the strict P0 metric.

The existing DeepCE logs report the model's own global-pair AUROC, which skips
drug rows with fewer than two significant genes.  This script loads the saved
DeepCE best checkpoint and recomputes P0 metrics on every masked significant
pair, including duplicate-pair weights from the shared protocol.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import RDLogger
from sklearn.metrics import roc_auc_score

from protocol import (
    CELLS,
    P0_RESULTS_ROOT,
    add_threshold_diagnostics,
    build_profile_split,
    masked_direction_metrics,
    read_gene_order_from_csv,
)


DEEPCE_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline5/sota_comparison/DeepCE/DeepCE")
FAIR_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/fair_baselines")
DEFAULT_GENE_FILE = DEEPCE_ROOT / "data" / "gene_vector.csv"

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", message="Implicit dimension choice for softmax")


def import_deepce(deepce_root: Path):
    sys.path.insert(0, str(deepce_root / "models"))
    sys.path.insert(0, str(deepce_root / "utils"))
    import data_utils  # type: ignore
    import datareader  # type: ignore
    import deepce  # type: ignore

    return deepce, datareader, data_utils


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = torch.device(device)
    if out.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device}, but CUDA is not available")
    return out


def filter_cfg(cell: str) -> dict[str, Any]:
    return {
        "time": "24H",
        "pert_id": [],
        "pert_type": ["trt_cp"],
        "cell_id": [cell],
        "pert_idose": ["0.04 um", "0.12 um", "0.37 um", "1.11 um", "3.33 um", "10.0 um"],
    }


def best_epoch_from_log(path: Path) -> tuple[int | None, float | None]:
    if not path.exists():
        return None, None
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        auc_cols = [c for c in reader.fieldnames or [] if "auc" in c.lower()]
        if not auc_cols:
            return None, None
        auc_col = auc_cols[0]
        best_epoch: int | None = None
        best_auc: float | None = None
        for row in reader:
            auc = float(row[auc_col])
            if best_auc is None or auc > best_auc:
                best_auc = auc
                best_epoch = int(float(row.get("epoch", row.get("Epoch", 0))))
    return best_epoch, best_auc


def deepce_style_auc(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, int]:
    ys: list[np.ndarray] = []
    ss: list[np.ndarray] = []
    skipped_pairs = 0
    probs = scores
    for true_row, score_row in zip(labels, probs):
        mask = np.abs(true_row) > threshold
        if mask.sum() < 2:
            skipped_pairs += int(mask.sum())
            continue
        ys.append((true_row[mask] > 0).astype(np.int64))
        ss.append(score_row[mask])
    if not ys:
        return float("nan"), skipped_pairs
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    return float(roc_auc_score(y, s)), skipped_pairs


def score_deepce_split(model, data, split_name: str, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for ft, lb in data.get_batch_data(split_name, batch_size, shuffle=False):
            logits = model(ft["drug"], data.gene, ft["mask"], None, None, None)
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
            labels.append(lb.detach().cpu().numpy())
    return np.concatenate(scores, axis=0), np.concatenate(labels, axis=0)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    deepce, datareader, data_utils = import_deepce(args.deepce_root)

    data_dir = args.fair_root / "deepce_data" / args.cell / f"fold{args.fold}"
    result_dir = args.fair_root / "deepce_results" / args.mode / args.cell / f"fold{args.fold}"
    tag = f"{args.cell}_fold{args.fold}_{args.mode}_direction"
    ckpt_path = result_dir / f"{tag}_best.pt"
    log_path = result_dir / f"{tag}.log"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    drug_file = data_dir / "drugs_smiles.csv"
    train_file = data_dir / "signature_train.csv"
    val_file = data_dir / "signature_val.csv"
    cfg = filter_cfg(args.cell)
    with contextlib.redirect_stdout(io.StringIO()):
        data = datareader.DataReader(
            str(drug_file),
            str(args.gene_file),
            str(train_file),
            str(val_file),
            str(val_file),
            cfg,
            device,
        )
    data.use_cell_id = False
    data.use_pert_idose = False
    data.use_pert_type = False

    model = deepce.DeepCE(
        drug_input_dim={"atom": 62, "bond": 6},
        drug_emb_dim=128,
        conv_size=[16, 16],
        degree=[0, 1, 2, 3, 4, 5],
        gene_input_dim=np.shape(data.gene)[1],
        gene_emb_dim=128,
        num_gene=np.shape(data.gene)[0],
        hid_dim=128,
        dropout=args.dropout,
        loss_type="point_wise_mse",
        device=device,
        initializer=torch.nn.init.xavier_uniform_,
        pert_type_input_dim=1,
        cell_id_input_dim=1,
        pert_idose_input_dim=1,
        pert_type_emb_dim=4,
        cell_id_emb_dim=4,
        pert_idose_emb_dim=4,
        use_pert_type=False,
        use_cell_id=False,
        use_pert_idose=False,
    ).to(device).double()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    feature_train, label_train = data_utils.read_data(str(train_file), cfg)
    feature_val, label_val = data_utils.read_data(str(val_file), cfg)
    train_smiles_order = feature_train[:, 0].astype(str).tolist()
    smiles_order = feature_val[:, 0].astype(str).tolist()
    train_score_np, train_label_np = score_deepce_split(model, data, "train", args.batch_size)
    score_np, label_np = score_deepce_split(model, data, "dev", args.batch_size)
    if not np.allclose(train_label_np, label_train, rtol=0.0, atol=1e-7):
        raise RuntimeError(f"{args.cell} fold{args.fold}: DeepCE DataReader train label order does not match signature_train")
    if not np.allclose(label_np, label_val, rtol=0.0, atol=1e-7):
        raise RuntimeError(f"{args.cell} fold{args.fold}: DeepCE DataReader label order does not match signature_val")

    gene_order = read_gene_order_from_csv(args.gene_file)
    split = build_profile_split(args.cell, args.fold, gene_order)
    row_of = {s: i for i, s in enumerate(split.val_smiles)}
    train_row_of = {s: i for i, s in enumerate(split.train_smiles)}
    train_missing = [s for s in train_smiles_order if s not in train_row_of]
    if train_missing:
        raise RuntimeError(f"{args.cell} fold{args.fold}: {len(train_missing)} DeepCE train SMILES absent from P0 split")
    missing = [s for s in smiles_order if s not in row_of]
    if missing:
        raise RuntimeError(f"{args.cell} fold{args.fold}: {len(missing)} DeepCE validation SMILES absent from P0 split")
    train_idx = [train_row_of[s] for s in train_smiles_order]
    idx = [row_of[s] for s in smiles_order]
    if np.count_nonzero((np.abs(train_label_np) > args.threshold) != split.train_mask[train_idx]):
        raise RuntimeError(f"{args.cell} fold{args.fold}: DeepCE train mask does not match P0 mask")
    if np.count_nonzero((np.abs(label_np) > args.threshold) != split.val_mask[idx]):
        raise RuntimeError(f"{args.cell} fold{args.fold}: DeepCE mask does not match P0 mask")

    strict = masked_direction_metrics(split.val_y[idx], score_np, split.val_mask[idx], split.val_weight[idx])
    strict = add_threshold_diagnostics(
        strict,
        split.train_y[train_idx],
        train_score_np,
        split.train_mask[train_idx],
        split.train_weight[train_idx],
        split.val_y[idx],
        score_np,
        split.val_mask[idx],
        split.val_weight[idx],
    )
    strict_unweighted = masked_direction_metrics(split.val_y[idx], score_np, split.val_mask[idx], None)
    deepce_auc, skipped_pairs = deepce_style_auc(label_np, score_np, args.threshold)
    best_epoch, logged_auc = best_epoch_from_log(log_path)

    run_dir = args.out_dir / "deepce_strict_direction" / args.cell / f"fold{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "method": "DeepCE-cls-direction-strictP0",
        "cell": args.cell,
        "fold": args.fold,
        "best_epoch": best_epoch,
        "auroc": strict["auroc"],
        "auprc": strict["auprc"],
        "f1": strict["f1"],
        "f1_at_0_5": strict["f1_at_0_5"],
        "macro_f1": strict["macro_f1"],
        "negative_f1": strict["negative_f1"],
        "precision": strict["precision"],
        "recall": strict["recall"],
        "specificity": strict["specificity"],
        "balanced_accuracy": strict["balanced_accuracy"],
        "threshold": strict["threshold"],
        "f1_calibrated": strict["f1_calibrated"],
        "precision_calibrated": strict["precision_calibrated"],
        "recall_calibrated": strict["recall_calibrated"],
        "specificity_calibrated": strict["specificity_calibrated"],
        "balanced_accuracy_calibrated": strict["balanced_accuracy_calibrated"],
        "macro_f1_calibrated": strict["macro_f1_calibrated"],
        "threshold_calibrated": strict["threshold_calibrated"],
        "train_f1_at_calibrated_threshold": strict["train_f1_at_calibrated_threshold"],
        "f1_oracle": strict["f1_oracle"],
        "precision_oracle": strict["precision_oracle"],
        "recall_oracle": strict["recall_oracle"],
        "threshold_oracle": strict["threshold_oracle"],
        "n_pairs": strict["n_pairs"],
        "positive_rate": strict["positive_rate"],
        "auroc_unweighted_unique_pairs": strict_unweighted["auroc"],
        "auprc_unweighted_unique_pairs": strict_unweighted["auprc"],
        "f1_unweighted_unique_pairs": strict_unweighted["f1"],
        "deepce_logged_auroc": logged_auc,
        "deepce_recomputed_skip_singleton_auroc": deepce_auc,
        "deepce_skipped_singleton_pairs": skipped_pairs,
        "checkpoint_path": str(ckpt_path),
        "log_path": str(log_path),
        "source": "deepce_checkpoint_strict_p0_re_eval",
        "notes": "Saved DeepCE checkpoint re-evaluated with P0 masked_direction_metrics over every significant pair.",
    }
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, sort_keys=True)
    print(json.dumps(row, indent=2, sort_keys=True))
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", default="cls")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--deepce_root", type=Path, default=DEEPCE_ROOT)
    parser.add_argument("--fair_root", type=Path, default=FAIR_ROOT)
    parser.add_argument("--gene_file", type=Path, default=DEFAULT_GENE_FILE)
    parser.add_argument("--out_dir", type=Path, default=P0_RESULTS_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
