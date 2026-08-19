#!/usr/bin/env python3
"""Re-evaluate saved MinimalConcat checkpoints with expanded metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE6_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6")
PIPELINE6_CODE = PIPELINE6_ROOT / "code"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(PIPELINE6_CODE))

from protocol import CELLS, DEFAULT_DATA_ROOT, P0_RESULTS_ROOT, add_threshold_diagnostics, masked_direction_metrics  # noqa: E402
from train_minimal_concat import MinimalConcatNet  # noqa: E402
from train_operator_moe import OptimizedGraphDataset, collate_fn, set_seed  # noqa: E402


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = torch.device(device)
    if out.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device}, but CUDA is not available")
    return out


def score_model(model, loader: DataLoader, device: torch.device, use_amp: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_attr = batch["edge_attr"].to(device)
            gene_ids = batch["gene_ids"].to(device)
            with autocast(enabled=use_amp):
                logits = model(gene_ids, x, edge_index, edge_attr, batch["num_nodes_list"])
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
            labels.append(batch["label"].numpy())
    return np.concatenate(labels).astype(np.float32), np.concatenate(scores).astype(np.float32)


METHOD_BY_MODALITY = {
    "all": "GNN_CNN_Concat",
    "drug_only": "DrugOnly",
    "gene_only": "GeneOnly",
}

RESULT_DIR_BY_MODALITY = {
    "all": "minimal_concat_direction",
    "drug_only": "minimal_concat_drug_only_direction",
    "gene_only": "minimal_concat_gene_only_direction",
}


def evaluate_one(args: argparse.Namespace, cell: str, fold: int, modality: str, device: torch.device) -> dict[str, Any]:
    set_seed(args.seed)
    data_dir = args.data_root / cell
    ckpt_path = args.checkpoint_root / cell / f"minimal_concat_Fold{fold}_fair_{modality}_{cell}_fold{fold}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    train_ds = OptimizedGraphDataset(str(data_dir), fold, "train", args.gene_max_len, args.gene_stride, args.kmer_k)
    val_ds = OptimizedGraphDataset(str(data_dir), fold, "val", args.gene_max_len, args.gene_stride, args.kmer_k)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers)

    model = MinimalConcatNet(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        modality=modality,
        kmer_k=args.kmer_k,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    train_y, train_scores = score_model(model, train_loader, device, args.use_amp)
    val_y, val_scores = score_model(model, val_loader, device, args.use_amp)
    train_mask = np.ones_like(train_y, dtype=bool)
    val_mask = np.ones_like(val_y, dtype=bool)
    metrics = masked_direction_metrics(val_y, val_scores, val_mask, None)
    metrics = add_threshold_diagnostics(
        metrics,
        train_y,
        train_scores,
        train_mask,
        None,
        val_y,
        val_scores,
        val_mask,
        None,
    )

    run_dir = args.out_dir / RESULT_DIR_BY_MODALITY[modality] / cell / f"fold{fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.npz"
    np.savez_compressed(
        pred_path,
        y_val=val_y,
        score_val=val_scores,
        y_train=train_y,
        score_train=train_scores,
    )
    row = {
        "method": METHOD_BY_MODALITY[modality],
        "cell": cell,
        "fold": fold,
        "modality": modality,
        "best_epoch": "",
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "f1": metrics["f1"],
        "f1_at_0_5": metrics["f1_at_0_5"],
        "macro_f1": metrics["macro_f1"],
        "negative_f1": metrics["negative_f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "threshold": metrics["threshold"],
        "f1_calibrated": metrics["f1_calibrated"],
        "precision_calibrated": metrics["precision_calibrated"],
        "recall_calibrated": metrics["recall_calibrated"],
        "specificity_calibrated": metrics["specificity_calibrated"],
        "balanced_accuracy_calibrated": metrics["balanced_accuracy_calibrated"],
        "macro_f1_calibrated": metrics["macro_f1_calibrated"],
        "threshold_calibrated": metrics["threshold_calibrated"],
        "train_f1_at_calibrated_threshold": metrics["train_f1_at_calibrated_threshold"],
        "f1_oracle": metrics["f1_oracle"],
        "precision_oracle": metrics["precision_oracle"],
        "recall_oracle": metrics["recall_oracle"],
        "threshold_oracle": metrics["threshold_oracle"],
        "n_pairs": int(len(val_y)),
        "checkpoint_path": str(ckpt_path),
        "predictions_path": str(pred_path),
        "source": "existing_minimal_concat_checkpoint_expanded_eval",
        "notes": f"Saved MinimalConcat {modality} checkpoint re-evaluated with expanded threshold and classification metrics.",
    }
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, sort_keys=True)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", choices=CELLS, default=list(CELLS))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--modalities", nargs="+", choices=sorted(METHOD_BY_MODALITY), default=["all"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out_dir", type=Path, default=P0_RESULTS_ROOT)
    parser.add_argument("--checkpoint_root", type=Path, default=PIPELINE6_ROOT / "results_minimal_concat")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--gene_max_len", type=int, default=1000)
    parser.add_argument("--gene_stride", type=int, default=1)
    parser.add_argument("--kmer_k", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    for cell in args.cells:
        for fold in args.folds:
            for modality in args.modalities:
                row = evaluate_one(args, cell, fold, modality, device)
                print(
                    f"{row['method']} {cell} fold{fold}: "
                    f"AUROC={float(row['auroc']):.4f} F1@0.5={float(row['f1']):.4f} "
                    f"BA={float(row['balanced_accuracy']):.4f} MacroF1={float(row['macro_f1']):.4f} "
                    f"F1cal={float(row['f1_calibrated']):.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
