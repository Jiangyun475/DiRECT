#!/usr/bin/env python3
"""Train CIGER under the manuscript direction-classification protocol.

The original CIGER code predicts/ranks full L1000 profiles.  This adapter keeps
the CIGER architecture but changes the objective to masked BCE-with-logits over
the significant drug-gene pairs used by the main task.  Missing drug-gene cells
in a molecule x 978 profile are excluded from loss and metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from torch.utils.data import DataLoader, Dataset

from protocol import CELLS, DEFAULT_DATA_ROOT, P0_RESULTS_ROOT, build_profile_split, masked_direction_metrics


DEFAULT_CIGER_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline5/sota_comparison/CIGER/CIGER")
DEFAULT_GENE_FEATURE = DEFAULT_CIGER_ROOT / "data" / "gene_feature.csv"

CIGER_GENE_ALIASES = {
    "ADCK3": "COQ8A",
    "FAM63A": "MINDY1",
    "KIAA0196": "WASHC5",
    "KIAA1033": "WASHC4",
    "LRRC16A": "CARMIL1",
    "PRUNE": "PRUNE1",
    "TOMM70A": "TOMM70",
}

RDLogger.DisableLog("rdApp.*")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = torch.device(device)
    if out.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device}, but CUDA is not available")
    return out


def import_ciger(ciger_root: Path):
    ciger_root = ciger_root.resolve()
    if not (ciger_root / "models" / "ciger.py").exists():
        raise FileNotFoundError(f"CIGER source not found under {ciger_root}")
    sys.path.insert(0, str(ciger_root))
    from models.ciger import CIGER  # type: ignore
    from utils.data_utils import convert_smile_to_feature  # type: ignore

    return CIGER, convert_smile_to_feature


def load_gene_features(path: Path) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(path, header=None)
    gene_order = df.iloc[:, 0].astype(str).tolist()
    features = df.iloc[:, 1:].to_numpy(dtype=np.float32)
    if len(gene_order) != 978:
        raise RuntimeError(f"CIGER expects 978 genes, found {len(gene_order)} in {path}")
    if features.shape[0] != 978:
        raise RuntimeError(f"gene feature row mismatch: {features.shape}")
    return gene_order, features


def smiles_to_morgan(smiles: str, radius: int, n_bits: int) -> np.ndarray:
    arr = np.zeros((n_bits,), dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return arr
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def fingerprint_matrix(smiles: list[str], radius: int, n_bits: int) -> np.ndarray:
    return np.vstack([smiles_to_morgan(s, radius, n_bits) for s in smiles]).astype(np.float32)


class ProfileDataset(Dataset):
    def __init__(
        self,
        smiles: list[str],
        y: np.ndarray,
        mask: np.ndarray,
        weight: np.ndarray,
        z: np.ndarray,
        fp_radius: int,
        fp_bits: int,
        fp_type: str,
    ) -> None:
        self.smiles = smiles
        self.y = y.astype(np.float32)
        self.mask = mask.astype(np.float32)
        self.weight = weight.astype(np.float32)
        self.z = z.astype(np.float32)
        self.fp_type = fp_type
        self.fp = fingerprint_matrix(smiles, fp_radius, fp_bits) if fp_type == "ecfp" else None

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(idx, dtype=torch.long),
            torch.from_numpy(self.fp[idx]) if self.fp is not None else self.smiles[idx],
            torch.from_numpy(self.y[idx]),
            torch.from_numpy(self.mask[idx]),
            torch.from_numpy(self.weight[idx]),
            torch.from_numpy(self.z[idx]),
        )


def profile_collate(batch):
    idx, drug, y, mask, weight, z = zip(*batch)
    idx_out = torch.stack(idx)
    if isinstance(drug[0], torch.Tensor):
        drug_out = torch.stack(drug)
    else:
        drug_out = list(drug)
    return idx_out, drug_out, torch.stack(y), torch.stack(mask), torch.stack(weight), torch.stack(z)


def masked_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    effective_weight = mask * weight
    return (loss * effective_weight).sum() / effective_weight.sum().clamp_min(1.0)


def forward_logits(model, fps, gene_template: torch.Tensor) -> torch.Tensor:
    batch_size = fps["molecules"].batch_size if isinstance(fps, dict) else fps.size(0)
    genes = gene_template.expand(batch_size, -1)
    return model(fps, genes, None, None, None)


def evaluate(
    model,
    loader: DataLoader,
    gene_template: torch.Tensor,
    device: torch.device,
    fp_type: str,
    objective: str,
    convert_smile_to_feature,
    limit_batches: int = 0,
) -> tuple[dict[str, float | int], float]:
    model.eval()
    ys: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for batch_no, (_, fp, y, mask, weight, z) in enumerate(loader, start=1):
            fp = fp.to(device) if fp_type == "ecfp" else convert_smile_to_feature(fp, device)
            y = y.to(device)
            mask = mask.to(device)
            weight = weight.to(device)
            z = z.to(device)
            logits = forward_logits(model, fp, gene_template)
            if objective == "masked_bce":
                loss = masked_bce_loss(logits, y, mask, weight)
            elif objective == "native_rankcosine":
                loss = model.loss(z, logits)
            else:
                raise ValueError(f"unknown objective: {objective}")
            total_loss += float(loss.detach().cpu())
            batches += 1
            ys.append(y.detach().cpu().numpy())
            masks.append(mask.detach().cpu().numpy().astype(bool))
            weights.append(weight.detach().cpu().numpy())
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
            if limit_batches and batch_no >= limit_batches:
                break
    metrics = masked_direction_metrics(np.vstack(ys), np.vstack(scores), np.vstack(masks), np.vstack(weights))
    return metrics, total_loss / max(batches, 1)


def append_epoch_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def jsonable_args(args: argparse.Namespace) -> dict[str, Any]:
    out = {}
    for key, value in vars(args).items():
        out[key] = str(value) if isinstance(value, Path) else value
    return out


def train(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = resolve_device(args.device)
    CIGER, convert_smile_to_feature = import_ciger(args.ciger_root)
    gene_order, gene_features = load_gene_features(args.gene_feature_csv)
    split = build_profile_split(
        args.cell,
        args.fold,
        gene_order,
        data_root=args.data_root,
        gene_aliases=CIGER_GENE_ALIASES,
    )

    if args.objective == "masked_bce":
        result_family = "ciger_neuralfp_direction" if args.fp_type == "neural" else "ciger_ecfp_direction"
        method_name = "CIGER_NeuralFP_direction" if args.fp_type == "neural" else "CIGER_ECFP_direction"
        model_loss_type = "point_wise_mse"
    elif args.objective == "native_rankcosine":
        result_family = (
            "ciger_neuralfp_native_rank_direction"
            if args.fp_type == "neural"
            else "ciger_ecfp_native_rank_direction"
        )
        method_name = (
            "CIGER_NeuralFP_native_rank_direction"
            if args.fp_type == "neural"
            else "CIGER_ECFP_native_rank_direction"
        )
        model_loss_type = args.native_loss_type
    else:
        raise ValueError(f"unknown objective: {args.objective}")
    run_dir = args.out_dir / result_family / args.cell / f"fold{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.csv"
    if log_path.exists() and not args.resume_log:
        log_path.unlink()

    train_ds = ProfileDataset(
        split.train_smiles,
        split.train_y,
        split.train_mask,
        split.train_weight,
        split.train_z,
        args.fp_radius,
        args.fp_bits,
        args.fp_type,
    )
    val_ds = ProfileDataset(
        split.val_smiles,
        split.val_y,
        split.val_mask,
        split.val_weight,
        split.val_z,
        args.fp_radius,
        args.fp_bits,
        args.fp_type,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=profile_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=profile_collate,
    )

    gene_tensor = torch.tensor(gene_features, dtype=torch.float32, device=device)
    model = CIGER(
        drug_input_dim={"atom": 62, "bond": 6} if args.fp_type == "neural" else args.fp_bits,
        gene_embed=gene_tensor,
        gene_input_dim=gene_features.shape[1],
        encode_dim=args.encode_dim,
        fp_type=args.fp_type,
        loss_type=model_loss_type,
        label_type="real",
        device=device,
        use_pert_type=False,
        use_cell_id=False,
        use_pert_idose=False,
    ).to(device)
    lr = args.lr
    if lr is None:
        lr = 3e-3 if args.objective == "native_rankcosine" else 3e-4
    weight_decay = args.weight_decay
    if weight_decay is None:
        weight_decay = 0.0 if args.objective == "native_rankcosine" else 1e-4
    optimizer_name = args.optimizer
    if optimizer_name == "auto":
        optimizer_name = "adam" if args.objective == "native_rankcosine" else "adamw"
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"unknown optimizer: {args.optimizer}")
    gene_template = torch.arange(len(gene_order), dtype=torch.long, device=device).unsqueeze(0)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[data] {args.cell} fold{args.fold}: train_smiles={len(split.train_smiles):,} "
        f"val_smiles={len(split.val_smiles):,} train_pairs={int(split.train_weight.sum()):,} "
        f"val_pairs={int(split.val_weight.sum()):,}",
        flush=True,
    )
    print(
        f"[model] {method_name} params={n_params:,} fp_bits={args.fp_bits} "
        f"objective={args.objective} loss={model_loss_type} optimizer={optimizer_name} lr={lr} "
        f"weight_decay={weight_decay} device={device}",
        flush=True,
    )

    best_metric = -float("inf")
    best_row: dict[str, Any] | None = None
    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        for batch_no, (_, fp, y, mask, weight, z) in enumerate(train_loader, start=1):
            fp = fp.to(device) if args.fp_type == "ecfp" else convert_smile_to_feature(fp, device)
            y = y.to(device)
            mask = mask.to(device)
            weight = weight.to(device)
            z = z.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward_logits(model, fp, gene_template)
            if args.objective == "masked_bce":
                loss = masked_bce_loss(logits, y, mask, weight)
            elif args.objective == "native_rankcosine":
                loss = model.loss(z, logits)
            else:
                raise ValueError(f"unknown objective: {args.objective}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss += float(loss.detach().cpu())
            batches += 1
            if args.limit_train_batches and batch_no >= args.limit_train_batches:
                break

        metrics, val_loss = evaluate(
            model,
            val_loader,
            gene_template,
            device,
            args.fp_type,
            args.objective,
            convert_smile_to_feature,
            args.limit_val_batches,
        )
        epoch_row = {
            "epoch": epoch,
            "train_loss": train_loss / max(batches, 1),
            "val_loss": val_loss,
            "auroc": metrics["auroc"],
            "auprc": metrics["auprc"],
            "f1": metrics["f1"],
            "n_pairs": metrics["n_pairs"],
            "positive_rate": metrics["positive_rate"],
        }
        append_epoch_log(log_path, epoch_row)
        print(
            f"Ep {epoch:03d} loss={epoch_row['train_loss']:.4f} val_loss={val_loss:.4f} "
            f"AUC={metrics['auroc']:.4f} AUPRC={metrics['auprc']:.4f} F1={metrics['f1']:.4f}",
            flush=True,
        )

        metric_value = float(metrics["auroc"])
        if np.isfinite(metric_value) and metric_value > best_metric + args.min_delta:
            best_metric = metric_value
            patience_left = args.patience
            best_row = {
                "method": method_name,
                "cell": args.cell,
                "fold": args.fold,
                "best_epoch": epoch,
                "auroc": metrics["auroc"],
                "auprc": metrics["auprc"],
                "f1": metrics["f1"],
                "n_train_pairs": int(split.train_weight.sum()),
                "n_val_pairs": int(split.val_weight.sum()),
                "n_train_smiles": len(split.train_smiles),
                "n_val_smiles": len(split.val_smiles),
                "objective": args.objective,
                "native_loss_type": model_loss_type,
                "optimizer": optimizer_name,
                "lr": lr,
                "weight_decay": weight_decay,
                "source": f"ciger_architecture_{args.objective}",
                "log_path": str(log_path),
                "checkpoint_path": str(run_dir / "best.pt"),
                "notes": (
                    f"CIGER architecture adapted to the manuscript direction task with "
                    f"objective={args.objective}, fp_type={args.fp_type}; seven HGNC aliases "
                    "are mapped to the CIGER gene_feature order."
                ),
            }
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "gene_order": gene_order,
                    "args": jsonable_args(args),
                    "metrics": best_row,
                },
                run_dir / "best.pt",
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[early-stop] epoch={epoch} best_auroc={best_metric:.4f}", flush=True)
                break

    if best_row is None:
        raise RuntimeError("training produced no finite validation AUROC")

    result_path = run_dir / "result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(best_row, f, indent=2, sort_keys=True)
    print(f"[result] wrote {result_path}", flush=True)
    return best_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out_dir", type=Path, default=P0_RESULTS_ROOT)
    parser.add_argument("--ciger_root", type=Path, default=DEFAULT_CIGER_ROOT)
    parser.add_argument("--gene_feature_csv", type=Path, default=DEFAULT_GENE_FEATURE)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--encode_dim", type=int, default=512)
    parser.add_argument("--fp_type", choices=["ecfp", "neural"], default="neural")
    parser.add_argument("--objective", choices=["masked_bce", "native_rankcosine"], default="masked_bce")
    parser.add_argument("--native_loss_type", default="list_wise_rankcosine")
    parser.add_argument("--optimizer", choices=["auto", "adam", "adamw"], default="auto")
    parser.add_argument("--fp_bits", type=int, default=1024)
    parser.add_argument("--fp_radius", type=int, default=2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--limit_train_batches", type=int, default=0)
    parser.add_argument("--limit_val_batches", type=int, default=0)
    parser.add_argument("--resume_log", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
