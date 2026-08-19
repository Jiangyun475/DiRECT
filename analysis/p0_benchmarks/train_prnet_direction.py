#!/usr/bin/env python3
"""Train PRNet under the manuscript direction-classification protocol.

The original PRNet predicts full perturbation expression profiles from a
control expression state and molecular perturbation encoding.  This adapter
keeps the perturbation adaptor + encoder/decoder structure, but replaces the
profile likelihood head with 978 direction logits and computes masked BCE only
on significant drug-gene pairs from the shared P0 protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from torch.utils.data import DataLoader, Dataset

from protocol import (
    CELLS,
    DEFAULT_DATA_ROOT,
    P0_RESULTS_ROOT,
    build_profile_split,
    masked_direction_metrics,
    read_lincs_gene_order,
)


DEFAULT_PRNET_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline5/sota_comparison/PRnet")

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


def import_prnet_components(prnet_root: Path):
    prnet_root = prnet_root.resolve()
    if not (prnet_root / "models" / "PRnet.py").exists():
        raise FileNotFoundError(f"PRNet source not found under {prnet_root}")
    sys.path.insert(0, str(prnet_root))
    from models.PRnet import PAdaptor, PEncoder  # type: ignore

    return PAdaptor, PEncoder


def smiles_to_prnet_fp(
    smiles: str,
    radius: int,
    n_bits: int,
    fingerprint_type: str,
    dose: float,
    scale_by_dose: bool,
) -> np.ndarray:
    arr = np.zeros((n_bits,), dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return arr
    use_features = fingerprint_type == "fcfp"
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, useFeatures=use_features, nBits=n_bits)
    DataStructs.ConvertToNumpyArray(fp, arr)
    if scale_by_dose:
        arr *= np.float32(np.log10(dose + 1.0))
    return arr


def fingerprint_matrix(
    smiles: list[str],
    radius: int,
    n_bits: int,
    fingerprint_type: str,
    dose: float,
    scale_by_dose: bool,
) -> np.ndarray:
    return np.vstack(
        [smiles_to_prnet_fp(s, radius, n_bits, fingerprint_type, dose, scale_by_dose) for s in smiles]
    ).astype(np.float32)


class ProfileDataset(Dataset):
    def __init__(
        self,
        smiles: list[str],
        y: np.ndarray,
        mask: np.ndarray,
        weight: np.ndarray,
        fp_radius: int,
        fp_bits: int,
        fingerprint_type: str,
        dose: float,
        scale_by_dose: bool,
    ) -> None:
        self.smiles = smiles
        self.y = y.astype(np.float32)
        self.mask = mask.astype(np.float32)
        self.weight = weight.astype(np.float32)
        self.fp = fingerprint_matrix(smiles, fp_radius, fp_bits, fingerprint_type, dose, scale_by_dose)

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.fp[idx]),
            torch.from_numpy(self.y[idx]),
            torch.from_numpy(self.mask[idx]),
            torch.from_numpy(self.weight[idx]),
        )


class DirectionDecoder(nn.Module):
    """PRNet-style decoder head that emits one unrestricted logit per gene."""

    def __init__(self, input_dim: int, hidden_layer_sizes: list[int], output_dim: int, dropout_rate: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for i, size in enumerate(hidden_layer_sizes):
            layers.append(nn.Linear(prev, size, bias=i != 0))
            layers.append(nn.BatchNorm1d(size))
            layers.append(nn.LeakyReLU(negative_slope=0.3))
            layers.append(nn.Dropout(p=dropout_rate))
            prev = size
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PRNetDirectionModel(nn.Module):
    """Perturb-conditioned PRNet adapter for sparse direction logits."""

    def __init__(
        self,
        PAdaptor,
        PEncoder,
        x_dimension: int,
        hidden_layer_sizes: list[int],
        z_dimension: int,
        adaptor_layer_sizes: list[int],
        comb_dimension: int,
        drug_dimension: int,
        noise_dimension: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        adaptor_sizes = [drug_dimension] + list(adaptor_layer_sizes)
        encoder_sizes = [x_dimension + comb_dimension] + list(hidden_layer_sizes)
        decoder_hidden = list(reversed(hidden_layer_sizes))
        self.x_dimension = x_dimension
        self.noise_dimension = noise_dimension
        self.adaptor = PAdaptor(adaptor_sizes, comb_dimension, dropout_rate)
        self.encoder = PEncoder(encoder_sizes, z_dimension, dropout_rate)
        self.decoder = DirectionDecoder(
            z_dimension + comb_dimension + noise_dimension,
            decoder_hidden,
            x_dimension,
            dropout_rate,
        )

    def forward(self, drug_fp: torch.Tensor, noise_mode: str = "zero") -> torch.Tensor:
        batch_size = drug_fp.size(0)
        control = drug_fp.new_zeros((batch_size, self.x_dimension))
        perturb = self.adaptor(drug_fp)
        latent = self.encoder(torch.cat((control, perturb), dim=1))
        if noise_mode == "zero":
            noise = drug_fp.new_zeros((batch_size, self.noise_dimension))
        elif noise_mode == "random":
            noise = torch.randn((batch_size, self.noise_dimension), device=drug_fp.device, dtype=drug_fp.dtype)
        else:
            raise ValueError(f"unknown noise_mode={noise_mode}")
        return self.decoder(torch.cat((latent, perturb, noise), dim=1))


def prnet_weight_init(module: nn.Module) -> None:
    """Match the original PRNet trainer initialization for shared modules."""
    if isinstance(module, nn.Conv1d):
        n = module.kernel_size[0] * module.in_channels * module.out_channels
        module.weight.data.normal_(0, math.sqrt(2.0 / n))
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.BatchNorm1d):
        module.weight.data.normal_(1, 0.02)
        if module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.Linear):
        module.weight.data.normal_(0, 0.02)
        if module.bias is not None:
            module.bias.data.zero_()


def masked_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    effective_weight = mask * weight
    return (loss * effective_weight).sum() / effective_weight.sum().clamp_min(1.0)


def evaluate(
    model: PRNetDirectionModel,
    loader: DataLoader,
    device: torch.device,
    noise_mode: str,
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
        for batch_no, (fp, y, mask, weight) in enumerate(loader, start=1):
            fp = fp.to(device)
            y = y.to(device)
            mask = mask.to(device)
            weight = weight.to(device)
            logits = model(fp, noise_mode=noise_mode)
            loss = masked_bce_loss(logits, y, mask, weight)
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
    PAdaptor, PEncoder = import_prnet_components(args.prnet_root)
    gene_order = read_lincs_gene_order(args.gene_id_to_symbol)
    if len(gene_order) != 978:
        raise RuntimeError(f"PRNet direction adapter expects 978 genes, found {len(gene_order)}")
    split = build_profile_split(args.cell, args.fold, gene_order, data_root=args.data_root)

    run_dir = args.out_dir / "prnet_direction" / args.cell / f"fold{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.csv"
    if log_path.exists() and not args.resume_log:
        log_path.unlink()

    train_ds = ProfileDataset(
        split.train_smiles,
        split.train_y,
        split.train_mask,
        split.train_weight,
        args.fp_radius,
        args.fp_bits,
        args.fingerprint_type,
        args.dose,
        not args.no_dose_scale,
    )
    val_ds = ProfileDataset(
        split.val_smiles,
        split.val_y,
        split.val_mask,
        split.val_weight,
        args.fp_radius,
        args.fp_bits,
        args.fingerprint_type,
        args.dose,
        not args.no_dose_scale,
    )
    if args.batch_size < 2:
        raise RuntimeError("PRNet_direction uses BatchNorm1d; --batch_size must be at least 2")
    drop_last_train = len(train_ds) % args.batch_size == 1
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=drop_last_train,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = PRNetDirectionModel(
        PAdaptor=PAdaptor,
        PEncoder=PEncoder,
        x_dimension=len(gene_order),
        hidden_layer_sizes=args.hidden_layer_sizes,
        z_dimension=args.z_dimension,
        adaptor_layer_sizes=args.adaptor_layer_sizes,
        comb_dimension=args.comb_dimension,
        drug_dimension=args.fp_bits,
        noise_dimension=args.noise_dimension,
        dropout_rate=args.dropout,
    ).to(device)
    model.apply(prnet_weight_init)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[data] {args.cell} fold{args.fold}: train_smiles={len(split.train_smiles):,} "
        f"val_smiles={len(split.val_smiles):,} train_pairs={int(split.train_weight.sum()):,} "
        f"val_pairs={int(split.val_weight.sum()):,}",
        flush=True,
    )
    print(
        f"[model] PRNet-direction params={n_params:,} fp={args.fingerprint_type}{args.fp_bits} "
        f"device={device}",
        flush=True,
    )

    best_metric = -float("inf")
    best_row: dict[str, Any] | None = None
    patience_left = args.patience
    result_path = run_dir / "result.json"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        batches = 0
        for batch_no, (fp, y, mask, weight) in enumerate(train_loader, start=1):
            fp = fp.to(device)
            y = y.to(device)
            mask = mask.to(device)
            weight = weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(fp, noise_mode=args.noise_mode)
            loss = masked_bce_loss(logits, y, mask, weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss += float(loss.detach().cpu())
            batches += 1
            if args.limit_train_batches and batch_no >= args.limit_train_batches:
                break

        metrics, val_loss = evaluate(model, val_loader, device, args.noise_mode, args.limit_val_batches)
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
                "method": "PRNet_direction",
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
                "source": "prnet_architecture_masked_bce",
                "log_path": str(log_path),
                "checkpoint_path": str(run_dir / "best.pt"),
                "notes": (
                    "Drug-only PRNet perturb adaptor + encoder/decoder adapted to significant-pair direction "
                    f"classification with masked weighted BCE; fingerprint_type={args.fingerprint_type}; "
                    f"dose={args.dose}; zero control profile; noise_mode={args.noise_mode}; "
                    "original PRNet module initialization."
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
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(best_row, f, indent=2, sort_keys=True)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[early-stop] epoch={epoch} best_auroc={best_metric:.4f}", flush=True)
                break

    if best_row is None:
        raise RuntimeError("training produced no finite validation AUROC")

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(best_row, f, indent=2, sort_keys=True)
    print(f"[result] wrote {result_path}", flush=True)
    return best_row


def int_list(text: str) -> list[int]:
    if not text:
        return []
    return [int(x) for x in text.split(",") if x]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out_dir", type=Path, default=P0_RESULTS_ROOT)
    parser.add_argument("--prnet_root", type=Path, default=DEFAULT_PRNET_ROOT)
    parser.add_argument(
        "--gene_id_to_symbol",
        type=Path,
        default=Path("/home/data/jiangyun/data/lincs2020/landmark_data/gene_id_to_symbol.json"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-8)
    parser.add_argument("--hidden_layer_sizes", type=int_list, default=[128])
    parser.add_argument("--z_dimension", type=int, default=64)
    parser.add_argument("--adaptor_layer_sizes", type=int_list, default=[128])
    parser.add_argument("--comb_dimension", type=int, default=64)
    parser.add_argument("--noise_dimension", type=int, default=10)
    parser.add_argument("--noise_mode", choices=["zero", "random"], default="zero")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--fingerprint_type", choices=["fcfp", "ecfp"], default="fcfp")
    parser.add_argument("--fp_bits", type=int, default=1024)
    parser.add_argument("--fp_radius", type=int, default=2)
    parser.add_argument("--dose", type=float, default=10.0)
    parser.add_argument("--no_dose_scale", action="store_true")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--limit_train_batches", type=int, default=0)
    parser.add_argument("--limit_val_batches", type=int, default=0)
    parser.add_argument("--resume_log", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
