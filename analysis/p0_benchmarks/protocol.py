#!/usr/bin/env python3
"""Shared data protocol for P0 SOTA baselines.

The manuscript task is pair-level direction prediction on significant
drug-gene events only:

    zscore >  2 -> label 1
    zscore < -2 -> label 0

Weak-response events are not part of the current model input.  All baselines
must therefore train and evaluate on the filtered model-index table and reuse
the exact chemical_cold_splits.pkl indices used by the main model.
"""

from __future__ import annotations

import csv
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_DATA_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/datasets_classification_test_recommended")
DEFAULT_COMPOUND_INFO = Path("/home/data/jiangyun/data/lincs2020/all_data/compoundinfo_beta.txt")
DEFAULT_GENE_SEQ = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")
DEFAULT_GENE_ID_TO_SYMBOL = Path("/home/data/jiangyun/data/lincs2020/landmark_data/gene_id_to_symbol.json")
P0_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7/05_BASELINES_ABLATIONS/p0_sota")
P0_RESULTS_ROOT = P0_ROOT / "results"
P0_LOG_ROOT = P0_ROOT / "logs"
P0_MITCP_DATA_ROOT = P0_ROOT / "mitcp_direction_data"

CELLS = ("A375", "A549", "HT29", "MCF7")


@dataclass(frozen=True)
class ProfileSplit:
    cell: str
    fold: int
    gene_order: list[str]
    train_smiles: list[str]
    val_smiles: list[str]
    train_y: np.ndarray
    train_mask: np.ndarray
    train_weight: np.ndarray
    val_y: np.ndarray
    val_mask: np.ndarray
    val_weight: np.ndarray
    train_z: np.ndarray
    val_z: np.ndarray


def load_compound_smiles(path: Path = DEFAULT_COMPOUND_INFO) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise RuntimeError(f"empty compound info: {path}")
        id_col = "pert_id" if "pert_id" in reader.fieldnames else "compound_id"
        smiles_col = "canonical_smiles" if "canonical_smiles" in reader.fieldnames else "smiles"
        out = {}
        for row in reader:
            cid = str(row.get(id_col, "")).strip()
            smiles = str(row.get(smiles_col, "")).strip()
            if cid and smiles and smiles.lower() != "nan" and smiles != "restricted":
                out[cid] = smiles
    return out


def load_json_dict(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return {str(k): str(v) for k, v in json.load(f).items()}


def load_cell_pt(cell: str, data_root: Path = DEFAULT_DATA_ROOT) -> dict:
    data_dir = data_root / cell
    path = data_dir / f"preprocessed_graphs_{cell}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(path, weights_only=False)


def reconstruct_filtered_table(
    cell: str,
    data_root: Path = DEFAULT_DATA_ROOT,
    compound_info: Path = DEFAULT_COMPOUND_INFO,
    gene_sequences: Path = DEFAULT_GENE_SEQ,
    gene_id_to_symbol: Path = DEFAULT_GENE_ID_TO_SYMBOL,
    validate: bool = True,
) -> pd.DataFrame:
    """Rebuild the row table used by preprocessed_graphs_<CELL>.pt.

    dataset.csv is written before invalid SMILES and missing gene sequences are
    removed.  The model and splits use the filtered table.  This helper repeats
    the original filtering and validates row-wise labels and SMILES against the
    tensor payload.
    """
    data_dir = data_root / cell
    csv_path = data_dir / "dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path)
    required = {"compound_id", "gene_id", "zscore", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise RuntimeError(f"{csv_path} missing columns: {sorted(missing)}")

    cid2smi = load_compound_smiles(compound_info)
    seqs = load_json_dict(gene_sequences)
    gid2symbol = load_json_dict(gene_id_to_symbol)

    out = df.copy()
    out["gene_id"] = out["gene_id"].astype(str)
    out["smiles"] = out["compound_id"].map(cid2smi)
    out["gene_sequence"] = out["gene_id"].map(seqs)
    out["gene_symbol"] = out["gene_id"].map(gid2symbol)
    out = out.dropna(subset=["smiles", "gene_sequence", "gene_symbol"]).reset_index(drop=True)
    out.insert(0, "model_index", np.arange(len(out), dtype=np.int64))

    if validate:
        pt = load_cell_pt(cell, data_root)
        labels = np.asarray(pt["labels"])
        graph_indices = list(pt["graph_indices"])
        if len(out) != len(labels):
            raise RuntimeError(f"{cell}: filtered rows {len(out)} != pt labels {len(labels)}")
        z = out["zscore"].to_numpy(dtype=np.float32)
        expected = np.full(len(out), -1, dtype=np.int64)
        expected[z > 2.0] = 1
        expected[z < -2.0] = 0
        weak = int(np.count_nonzero(expected < 0))
        if weak:
            raise RuntimeError(f"{cell}: {weak} weak |zscore|<=2 rows leaked into significant-pair table")
        label_values = out["label"].to_numpy(dtype=np.int64)
        if not np.array_equal(label_values, expected):
            bad = int(np.count_nonzero(label_values != expected))
            raise RuntimeError(f"{cell}: label/zscore threshold mismatch for {bad} rows")
        if not np.array_equal(out["label"].to_numpy(dtype=np.int64), labels.astype(np.int64)):
            bad = int(np.count_nonzero(out["label"].to_numpy(dtype=np.int64) != labels.astype(np.int64)))
            raise RuntimeError(f"{cell}: label alignment failed for {bad} rows")
        if "zscores" in pt:
            zscores = np.asarray(pt["zscores"], dtype=np.float32)
            if not np.allclose(z, zscores, rtol=0.0, atol=1e-6):
                bad = int(np.count_nonzero(~np.isclose(z, zscores, rtol=0.0, atol=1e-6)))
                raise RuntimeError(f"{cell}: zscore alignment failed for {bad} rows")
        smiles = out["smiles"].tolist()
        if smiles != graph_indices:
            bad = sum(a != b for a, b in zip(smiles, graph_indices))
            raise RuntimeError(f"{cell}: SMILES alignment failed for {bad} rows")
        if "gene_sequences" in pt:
            pt_gene_sequences = list(pt["gene_sequences"])
            gene_sequences_out = out["gene_sequence"].tolist()
            if gene_sequences_out != pt_gene_sequences:
                bad = sum(a != b for a, b in zip(gene_sequences_out, pt_gene_sequences))
                raise RuntimeError(f"{cell}: gene sequence alignment failed for {bad} rows")
    return out


def load_splits(cell: str, data_root: Path = DEFAULT_DATA_ROOT) -> list[tuple[list[int], list[int]]]:
    path = data_root / cell / "chemical_cold_splits.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def read_gene_order_from_csv(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        return [row[0] for row in reader if row]


def read_lincs_gene_order(path: Path = DEFAULT_GENE_ID_TO_SYMBOL) -> list[str]:
    gene_id_to_symbol = load_json_dict(path)
    return [gene_id_to_symbol[k] for k in sorted(gene_id_to_symbol, key=lambda x: int(x))]


def build_profile_split(
    cell: str,
    fold: int,
    gene_order: Iterable[str],
    data_root: Path = DEFAULT_DATA_ROOT,
    gene_aliases: dict[str, str] | None = None,
) -> ProfileSplit:
    table = reconstruct_filtered_table(cell, data_root=data_root, validate=True)
    splits = load_splits(cell, data_root)
    if fold < 0 or fold >= len(splits):
        raise RuntimeError(f"{cell}: fold {fold} out of range for {len(splits)} splits")
    train_idx, val_idx = splits[fold]
    n_rows = len(table)
    for split_name, idx in (("train", train_idx), ("val", val_idx)):
        arr = np.asarray(idx, dtype=np.int64)
        if len(arr) != len(set(arr.tolist())):
            raise RuntimeError(f"{cell} fold{fold}: duplicate row indices in {split_name} split")
        if arr.size and (arr.min() < 0 or arr.max() >= n_rows):
            raise RuntimeError(f"{cell} fold{fold}: {split_name} split has out-of-range row index")
    row_overlap = set(train_idx) & set(val_idx)
    if row_overlap:
        raise RuntimeError(f"{cell} fold{fold}: train/val row overlap {len(row_overlap)}")
    gene_order = list(gene_order)
    if len(gene_order) != len(set(gene_order)):
        dup = pd.Series(gene_order).value_counts()
        dup_names = dup[dup > 1].index.astype(str).tolist()
        raise RuntimeError(f"{cell}: duplicate genes in gene_order, e.g. {dup_names[:5]}")
    gene_to_col = {g: i for i, g in enumerate(gene_order)}
    if gene_aliases:
        table = table.copy()
        table["gene_symbol_for_order"] = table["gene_symbol"].map(lambda g: gene_aliases.get(g, g))
    else:
        table = table.copy()
        table["gene_symbol_for_order"] = table["gene_symbol"]
    missing = sorted(set(table["gene_symbol_for_order"]) - set(gene_to_col))
    if missing:
        raise RuntimeError(f"{cell}: {len(missing)} model genes absent from gene_order, e.g. {missing[:5]}")

    def make(indices: list[int]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sub = table.iloc[indices]
        label_nunique = sub.groupby(["smiles", "gene_symbol_for_order"], sort=False)["label"].nunique()
        conflicts = label_nunique[label_nunique > 1]
        if not conflicts.empty:
            examples = [f"{s}/{g}" for s, g in conflicts.index[:5]]
            raise RuntimeError(
                f"{cell} fold{fold}: conflicting labels for duplicate SMILES-gene pairs, e.g. {examples}"
            )
        smiles = sorted(sub["smiles"].unique())
        row_of = {s: i for i, s in enumerate(smiles)}
        pos_sum = np.zeros((len(smiles), len(gene_order)), dtype=np.float32)
        z_sum = np.zeros_like(pos_sum)
        weight = np.zeros_like(pos_sum)
        for row in sub.itertuples(index=False):
            r = row_of[row.smiles]
            c = gene_to_col[row.gene_symbol_for_order]
            pos_sum[r, c] += float(row.label)
            z_sum[r, c] += float(row.zscore)
            weight[r, c] += 1.0
        mask = weight > 0
        y = np.zeros_like(pos_sum)
        z = np.zeros_like(z_sum)
        y[mask] = pos_sum[mask] / weight[mask]
        z[mask] = z_sum[mask] / weight[mask]
        return smiles, y, mask, weight, z

    train_smiles, train_y, train_mask, train_weight, train_z = make(train_idx)
    val_smiles, val_y, val_mask, val_weight, val_z = make(val_idx)
    train_set = set(train_smiles)
    val_set = set(val_smiles)
    overlap = train_set & val_set
    if overlap:
        raise RuntimeError(f"{cell} fold{fold}: train/val SMILES overlap {len(overlap)}")
    return ProfileSplit(
        cell=cell,
        fold=fold,
        gene_order=gene_order,
        train_smiles=train_smiles,
        val_smiles=val_smiles,
        train_y=train_y,
        train_mask=train_mask,
        train_weight=train_weight,
        val_y=val_y,
        val_mask=val_mask,
        val_weight=val_weight,
        train_z=train_z,
        val_z=val_z,
    )


def masked_direction_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
    weight: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    y = (y_true[mask] >= 0.5).astype(np.int64)
    s = scores[mask].astype(np.float64)
    w = None if weight is None else weight[mask].astype(np.float64)
    if len(np.unique(y)) < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(y, s, sample_weight=w))
        auprc = float(average_precision_score(y, s, sample_weight=w))
    pred = (s >= threshold).astype(np.int64)
    n_pairs = int(mask.sum()) if w is None else int(round(float(w.sum())))
    cls = binary_classification_metrics(y, pred, w)
    return {
        "auroc": auroc,
        "auprc": auprc,
        "f1": cls["f1"],
        "f1_at_0_5": cls["f1"],
        "macro_f1": cls["macro_f1"],
        "negative_f1": cls["negative_f1"],
        "precision": cls["precision"],
        "recall": cls["recall"],
        "specificity": cls["specificity"],
        "balanced_accuracy": cls["balanced_accuracy"],
        "threshold": float(threshold),
        "n_pairs": n_pairs,
        "positive_rate": float(np.average(y, weights=w)) if len(y) else float("nan"),
    }


def binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weight: np.ndarray | None = None,
) -> dict[str, float]:
    y = y_true.astype(np.int64)
    pred = y_pred.astype(np.int64)
    if len(y) == 0:
        return {
            "f1": float("nan"),
            "macro_f1": float("nan"),
            "negative_f1": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "specificity": float("nan"),
            "balanced_accuracy": float("nan"),
        }
    return {
        "f1": float(f1_score(y, pred, sample_weight=weight, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", sample_weight=weight, zero_division=0)),
        "negative_f1": float(f1_score(1 - y, 1 - pred, sample_weight=weight, zero_division=0)),
        "precision": float(precision_score(y, pred, sample_weight=weight, zero_division=0)),
        "recall": float(recall_score(y, pred, sample_weight=weight, zero_division=0)),
        "specificity": float(recall_score(1 - y, 1 - pred, sample_weight=weight, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred, sample_weight=weight)),
    }


def best_f1_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    weight: np.ndarray | None = None,
) -> dict[str, float]:
    y = y_true.astype(np.int64)
    s = scores.astype(np.float64)
    w = None if weight is None else weight.astype(np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {
            "threshold": 0.5,
            "f1": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
        }
    precision, recall, thresholds = precision_recall_curve(y, s, sample_weight=w)
    if len(thresholds) == 0:
        threshold = 0.5
    else:
        denom = precision[:-1] + recall[:-1]
        f1 = np.divide(2.0 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
        best_idx = int(np.nanargmax(f1))
        threshold = float(thresholds[best_idx])
    pred = (s >= threshold).astype(np.int64)
    cls = binary_classification_metrics(y, pred, w)
    return {
        "threshold": threshold,
        "f1": cls["f1"],
        "precision": cls["precision"],
        "recall": cls["recall"],
    }


def flatten_masked_arrays(
    y_true: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
    weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    y = (y_true[mask] >= 0.5).astype(np.int64)
    s = scores[mask].astype(np.float64)
    w = None if weight is None else weight[mask].astype(np.float64)
    return y, s, w


def add_threshold_diagnostics(
    val_metrics: dict[str, float | int],
    train_y: np.ndarray,
    train_scores: np.ndarray,
    train_mask: np.ndarray,
    train_weight: np.ndarray | None,
    val_y: np.ndarray,
    val_scores: np.ndarray,
    val_mask: np.ndarray,
    val_weight: np.ndarray | None,
) -> dict[str, float | int]:
    train_flat_y, train_flat_s, train_flat_w = flatten_masked_arrays(train_y, train_scores, train_mask, train_weight)
    val_flat_y, val_flat_s, val_flat_w = flatten_masked_arrays(val_y, val_scores, val_mask, val_weight)
    calibrated = best_f1_threshold(train_flat_y, train_flat_s, train_flat_w)
    oracle = best_f1_threshold(val_flat_y, val_flat_s, val_flat_w)
    val_calibrated = masked_direction_metrics(
        val_y,
        val_scores,
        val_mask,
        val_weight,
        threshold=float(calibrated["threshold"]),
    )
    out = dict(val_metrics)
    out.update(
        {
            "f1_calibrated": val_calibrated["f1"],
            "precision_calibrated": val_calibrated["precision"],
            "recall_calibrated": val_calibrated["recall"],
            "specificity_calibrated": val_calibrated["specificity"],
            "balanced_accuracy_calibrated": val_calibrated["balanced_accuracy"],
            "macro_f1_calibrated": val_calibrated["macro_f1"],
            "threshold_calibrated": calibrated["threshold"],
            "train_f1_at_calibrated_threshold": calibrated["f1"],
            "f1_oracle": oracle["f1"],
            "precision_oracle": oracle["precision"],
            "recall_oracle": oracle["recall"],
            "threshold_oracle": oracle["threshold"],
        }
    )
    return out


def assert_protocol(cell: str, data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, object]:
    table = reconstruct_filtered_table(cell, data_root=data_root, validate=True)
    pt = load_cell_pt(cell, data_root)
    splits = load_splits(cell, data_root)
    rows = []
    graph_indices = list(pt["graph_indices"])
    for fold, (train_idx, val_idx) in enumerate(splits):
        train_smiles = {graph_indices[i] for i in train_idx}
        val_smiles = {graph_indices[i] for i in val_idx}
        rows.append(
            {
                "fold": fold,
                "train_rows": len(train_idx),
                "val_rows": len(val_idx),
                "train_smiles": len(train_smiles),
                "val_smiles": len(val_smiles),
                "smiles_overlap": len(train_smiles & val_smiles),
            }
        )
    return {
        "cell": cell,
        "n_rows": int(len(table)),
        "n_smiles": int(table["smiles"].nunique()),
        "n_genes": int(table["gene_symbol"].nunique()),
        "positive_rate": float(table["label"].mean()),
        "folds": rows,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
