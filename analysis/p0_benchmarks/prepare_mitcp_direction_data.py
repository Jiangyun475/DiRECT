#!/usr/bin/env python3
"""Prepare MiTCP-style multitask files under the current split protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from protocol import CELLS, DEFAULT_DATA_ROOT, P0_MITCP_DATA_ROOT, build_profile_split, write_json


DEFAULT_MITCP_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline5/sota_comparison/MiTCP")
DEFAULT_MITCP_TRAIN_FULL = DEFAULT_MITCP_ROOT / "train_full.csv"


def read_mitcp_gene_order(path: Path) -> list[str]:
    df = pd.read_csv(path, index_col=0, nrows=1)
    genes = [str(c) for c in df.columns]
    if len(genes) != 978:
        raise RuntimeError(f"MiTCP gene order must contain 978 genes, found {len(genes)} in {path}")
    return genes


def write_sparse_target_csv(path: Path, smiles: list[str], y: np.ndarray, mask: np.ndarray, genes: list[str]) -> None:
    values = y.astype(object)
    values[~mask] = ""
    df = pd.DataFrame(values, columns=genes)
    df.insert(0, "smiles", smiles)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_dense_train_full(path: Path, smiles: list[str], z: np.ndarray, mask: np.ndarray, genes: list[str]) -> None:
    dense = z.astype(np.float32).copy()
    dense[~mask] = 0.0
    df = pd.DataFrame(dense, index=smiles, columns=genes)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def prepare(args: argparse.Namespace) -> dict:
    gene_order = read_mitcp_gene_order(args.mitcp_train_full)
    split = build_profile_split(args.cell, args.fold, gene_order, data_root=args.data_root)
    out_dir = args.output_dir / args.cell / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    write_sparse_target_csv(out_dir / "train.csv", split.train_smiles, split.train_y, split.train_mask, gene_order)
    write_sparse_target_csv(out_dir / "val.csv", split.val_smiles, split.val_y, split.val_mask, gene_order)
    write_dense_train_full(out_dir / "train_full.csv", split.train_smiles, split.train_z, split.train_mask, gene_order)

    manifest = {
        "method": "MiTCP_direction_data",
        "cell": args.cell,
        "fold": args.fold,
        "gene_order_source": str(args.mitcp_train_full),
        "train_csv": str(out_dir / "train.csv"),
        "val_csv": str(out_dir / "val.csv"),
        "train_full_csv": str(out_dir / "train_full.csv"),
        "n_train_smiles": len(split.train_smiles),
        "n_val_smiles": len(split.val_smiles),
        "n_train_pairs": int(split.train_weight.sum()),
        "n_val_pairs": int(split.val_weight.sum()),
        "train_positive_rate": float(np.average(split.train_y[split.train_mask], weights=split.train_weight[split.train_mask])),
        "val_positive_rate": float(np.average(split.val_y[split.val_mask], weights=split.val_weight[split.val_mask])),
        "notes": (
            "Targets are sparse 0/1 direction labels; blank cells are masked by Chemprop. "
            "train_full.csv is dense z-score with zero-filled unobserved pairs for MiTCP's "
            "coexpression graph construction only."
        ),
    }
    write_json(out_dir / "manifest.json", manifest)
    print(f"[prepared] {args.cell} fold{args.fold} -> {out_dir}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", choices=CELLS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--mitcp_train_full", type=Path, default=DEFAULT_MITCP_TRAIN_FULL)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=P0_MITCP_DATA_ROOT,
    )
    return parser.parse_args()


if __name__ == "__main__":
    prepare(parse_args())
