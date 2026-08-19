#!/usr/bin/env python3
"""Classical ML baselines with expanded threshold metrics and saved scores."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from protocol import DEFAULT_DATA_ROOT, P0_RESULTS_ROOT, add_threshold_diagnostics, masked_direction_metrics

try:
    import xgboost as xgb

    HAS_XGB = True
except Exception:
    HAS_XGB = False

RDLogger.DisableLog("rdApp.*")


def kmer_index(k: int) -> dict[str, int]:
    return {"".join(p): i for i, p in enumerate(itertools.product("ACGT", repeat=k))}


def smiles_to_morgan(smiles: str, radius: int, n_bits: int) -> sparse.csr_matrix:
    mol = Chem.MolFromSmiles(smiles)
    arr = np.zeros((n_bits,), dtype=np.float32)
    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        DataStructs.ConvertToNumpyArray(fp, arr)
    return sparse.csr_matrix(arr.reshape(1, -1))


def seq_to_kmer_freq(sequence: str, vocab: dict[str, int], k: int) -> sparse.csr_matrix:
    counts: dict[int, float] = {}
    seq = (sequence or "").upper()
    for i in range(max(len(seq) - k + 1, 0)):
        idx = vocab.get(seq[i : i + k])
        if idx is not None:
            counts[idx] = counts.get(idx, 0.0) + 1.0
    if not counts:
        return sparse.csr_matrix((1, len(vocab)), dtype=np.float32)
    cols = np.fromiter(counts.keys(), dtype=np.int32)
    data = np.fromiter(counts.values(), dtype=np.float32)
    data /= data.sum()
    rows = np.zeros_like(cols)
    return sparse.csr_matrix((data, (rows, cols)), shape=(1, len(vocab)), dtype=np.float32)


def build_or_load_cache(data_dir: Path, cache_dir: Path, kmer_k: int, morgan_bits: int, morgan_radius: int):
    cell = data_dir.name
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cell}_k{kmer_k}_morgan{morgan_bits}_r{morgan_radius}.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    raw_path = data_dir / f"preprocessed_graphs_{cell}.pt"
    raw = torch.load(raw_path, weights_only=False)
    smiles_all = list(raw["graph_indices"])
    seq_all = list(raw["gene_sequences"])
    labels = np.asarray(raw["labels"], dtype=np.int8)

    smi_to_row = {s: smiles_to_morgan(s, morgan_radius, morgan_bits) for s in sorted(set(smiles_all))}
    chem = sparse.vstack([smi_to_row[s] for s in smiles_all], format="csr")
    vocab = kmer_index(kmer_k)
    seq_to_row = {s: seq_to_kmer_freq(s, vocab, kmer_k) for s in sorted(set(seq_all))}
    gene = sparse.vstack([seq_to_row[s] for s in seq_all], format="csr")
    payload = {"chem": chem, "gene": gene, "labels": labels}
    with open(cache_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return payload


def load_split(data_dir: Path, fold: int):
    with open(data_dir / "chemical_cold_splits.pkl", "rb") as f:
        splits = pickle.load(f)
    return splits[fold][0], splits[fold][1]


def maybe_subsample(X, y, max_samples: int, seed: int):
    if max_samples <= 0 or X.shape[0] <= max_samples:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=max_samples, replace=False)
    return X[idx], y[idx]


def fit_model(args: argparse.Namespace, X_train, y_train):
    if args.model == "logreg":
        return LogisticRegression(
            max_iter=args.max_iter,
            solver="liblinear",
            C=args.C,
            class_weight="balanced" if args.class_weight_balanced else None,
            random_state=args.seed,
            verbose=0,
        ).fit(X_train, y_train)
    if args.model == "rf":
        return RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced_subsample" if args.class_weight_balanced else None,
            n_jobs=args.n_jobs,
            random_state=args.seed,
            verbose=0,
        ).fit(X_train, y_train)
    if args.model in {"xgb", "xgb_light"}:
        if not HAS_XGB:
            raise RuntimeError("xgboost is not installed")
        return xgb.XGBClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.xgb_lr,
            subsample=args.xgb_subsample,
            colsample_bytree=args.xgb_colsample,
            tree_method="hist",
            device=args.xgb_device,
            eval_metric="logloss",
            random_state=args.seed,
            n_jobs=args.n_jobs,
        ).fit(X_train, y_train)
    raise ValueError(args.model)


def predict_proba(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = args.data_root / args.cell
    out_dir = args.out_dir / "fair_ml_expanded" / args.model / args.cell / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_or_load_cache(data_dir, args.cache_dir / args.cell, args.kmer_k, args.morgan_bits, args.morgan_radius)
    X_all = sparse.hstack([payload["chem"], payload["gene"]], format="csr")
    y_all = payload["labels"].astype(np.int8)
    train_idx, val_idx = load_split(data_dir, args.fold)
    X_train_full, y_train_full = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    X_train, y_train = maybe_subsample(X_train_full, y_train_full, args.max_train_samples, args.seed)

    model = fit_model(args, X_train, y_train)
    train_prob = predict_proba(model, X_train_full).astype(np.float32)
    val_prob = predict_proba(model, X_val).astype(np.float32)
    train_mask = np.ones_like(y_train_full, dtype=bool)
    val_mask = np.ones_like(y_val, dtype=bool)
    metrics = masked_direction_metrics(y_val, val_prob, val_mask, None)
    metrics = add_threshold_diagnostics(
        metrics,
        y_train_full,
        train_prob,
        train_mask,
        None,
        y_val,
        val_prob,
        val_mask,
        None,
    )
    pred_path = out_dir / "predictions.npz"
    np.savez_compressed(pred_path, y_train=y_train_full, score_train=train_prob, y_val=y_val, score_val=val_prob)
    method_names = {
        "rf": "RF_ECFP_GeneKmer",
        "xgb": "XGBoost_ECFP_GeneKmer",
        "xgb_light": "XGBoostLight_ECFP_GeneKmer",
        "logreg": "LogReg_ECFP_GeneKmer",
    }
    row = {
        "method": method_names[args.model],
        "cell": args.cell,
        "fold": args.fold,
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
        "n_train": int(X_train.shape[0]),
        "n_train_full": int(X_train_full.shape[0]),
        "n_val": int(X_val.shape[0]),
        "kmer_k": args.kmer_k,
        "morgan_bits": args.morgan_bits,
        "morgan_radius": args.morgan_radius,
        "max_train_samples": args.max_train_samples,
        "predictions_path": str(pred_path),
        "source": "p0_fair_ml_expanded_retrain",
        "notes": "Classical ML retrained to save scores and compute expanded threshold metrics on the same chemical-cold folds.",
    }
    with open(out_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, sort_keys=True)
    append_csv(args.out_dir / "FAIR_ML_EXPANDED_RESULTS.csv", row)
    print(json.dumps(row, indent=2, sort_keys=True))
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--model", choices=["rf", "xgb", "xgb_light", "logreg"], required=True)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out_dir", type=Path, default=P0_RESULTS_ROOT)
    parser.add_argument("--cache_dir", type=Path, default=P0_RESULTS_ROOT / "fair_ml_cache")
    parser.add_argument("--kmer_k", type=int, default=6)
    parser.add_argument("--morgan_bits", type=int, default=1024)
    parser.add_argument("--morgan_radius", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_jobs", type=int, default=16)
    parser.add_argument("--max_iter", type=int, default=300)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--class_weight_balanced", action="store_true")
    parser.add_argument("--n_estimators", type=int, default=300)
    parser.add_argument("--max_depth", type=int, default=18)
    parser.add_argument("--min_samples_leaf", type=int, default=2)
    parser.add_argument("--xgb_lr", type=float, default=0.05)
    parser.add_argument("--xgb_subsample", type=float, default=0.9)
    parser.add_argument("--xgb_colsample", type=float, default=0.8)
    parser.add_argument("--xgb_device", default="cpu")
    parser.add_argument("--max_train_samples", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
