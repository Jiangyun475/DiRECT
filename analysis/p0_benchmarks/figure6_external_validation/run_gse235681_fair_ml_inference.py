#!/usr/bin/env python3
"""Train fair classical ML baselines and infer GSE235681 A549/BPDE events."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
PIPELINE_DATA = Path("/home/data/jiangyun/cgi_data_pipeline")
CODE_DIR = PIPELINE6 / "code"
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DEFAULT_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_predictable.csv"
DEFAULT_DATA_DIR = PIPELINE_DATA / "outputs/datasets_classification_test_recommended/A549"
DEFAULT_CACHE_DIR = PIPELINE6 / "main_model_exp15_01/fair_baselines/cache"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from train_fair_ml_baselines import fit_model, kmer_index, load_split, predict_proba, seq_to_kmer_freq, smiles_to_morgan  # noqa: E402


def clean_candidates(path: Path, limit_events: int = 0) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = ["event_id", "ChemicalName", "smiles", "GeneSymbol", "GeneID_std", "external_direction", "gene_sequence"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[df["external_direction"].isin(["up", "down"])].copy()
    df = df[df["smiles"].notna() & df["gene_sequence"].notna()].copy()
    if limit_events:
        df = df.head(limit_events).copy()
    return df.reset_index(drop=True)


def build_external_features(table: pd.DataFrame, kmer_k: int, morgan_bits: int, morgan_radius: int):
    smiles_rows = [
        smiles_to_morgan(smiles, radius=morgan_radius, n_bits=morgan_bits)
        for smiles in table["smiles"].astype(str).tolist()
    ]
    chem = sparse.vstack(smiles_rows, format="csr")
    vocab = kmer_index(kmer_k)
    gene_rows = [
        seq_to_kmer_freq(seq, vocab=vocab, k=kmer_k)
        for seq in table["gene_sequence"].astype(str).tolist()
    ]
    gene = sparse.vstack(gene_rows, format="csr")
    return sparse.hstack([chem, gene], format="csr")


def build_training_features_from_raw(data_dir: Path, kmer_k: int, morgan_bits: int, morgan_radius: int):
    cell = data_dir.name
    raw_path = data_dir / f"preprocessed_graphs_{cell}.pt"
    raw = torch.load(raw_path, weights_only=False, map_location="cpu")
    smiles_all = list(raw["graph_indices"])
    seq_all = list(raw["gene_sequences"])
    labels = np.asarray(raw["labels"], dtype=np.int8)
    print(f"[raw-features] load {raw_path} n={len(labels):,}")

    unique_smiles = sorted(set(smiles_all))
    print(f"[raw-features] Morgan unique_smiles={len(unique_smiles):,}")
    smi_to_row = {s: smiles_to_morgan(s, morgan_radius, morgan_bits) for s in unique_smiles}
    chem = sparse.vstack([smi_to_row[s] for s in smiles_all], format="csr")

    vocab = kmer_index(kmer_k)
    unique_seq = sorted(set(seq_all))
    print(f"[raw-features] kmer unique_sequences={len(unique_seq):,}")
    seq_to_row = {s: seq_to_kmer_freq(s, vocab, kmer_k) for s in unique_seq}
    gene = sparse.vstack([seq_to_row[s] for s in seq_all], format="csr")
    X_all = sparse.hstack([chem, gene], format="csr")
    return X_all, labels


def majority_fraction(values: pd.Series) -> float:
    counts = values.value_counts()
    return float(counts.iloc[0] / counts.sum()) if len(counts) else np.nan


def aggregate_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    agg = (
        pred.groupby(["event_id", "method", "ChemicalName", "GeneSymbol", "GeneID_std", "external_direction"], dropna=False)
        .agg(
            ChemicalID_std=("ChemicalID_std", "first"),
            ctd_chemical_id=("ctd_chemical_id", "first"),
            legacy_numeric_chemical_id=("legacy_numeric_chemical_id", "first"),
            CasRN=("CasRN", "first"),
            standard_inchikey=("standard_inchikey", "first"),
            smiles=("smiles", "first"),
            logFC=("logFC", "first"),
            pvalue=("pvalue", "first"),
            FDR=("FDR", "first"),
            n_models=("prob_up", "size"),
            mean_prob_up=("prob_up", "mean"),
            median_prob_up=("prob_up", "median"),
            mean_confidence=("confidence", "mean"),
            direction_match_rate=("direction_match", "mean"),
            prediction_consistency=("predicted_direction", majority_fraction),
        )
        .reset_index()
    )
    agg["predicted_direction"] = np.where(agg["mean_prob_up"].ge(0.5), "up", "down")
    agg["aggregate_match_status"] = np.where(
        agg["predicted_direction"].eq(agg["external_direction"]), "direction_matched", "opposite_direction"
    )
    return agg.sort_values(["method", "event_id"]).reset_index(drop=True)


def make_fit_args(args: argparse.Namespace, model_name: str, fold: int) -> argparse.Namespace:
    return argparse.Namespace(
        model=model_name,
        max_iter=args.max_iter,
        C=args.C,
        alpha=args.alpha,
        class_weight_balanced=args.class_weight_balanced,
        n_jobs=args.n_jobs,
        seed=args.seed + fold,
        verbose=args.verbose,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        xgb_lr=args.xgb_lr,
        xgb_subsample=args.xgb_subsample,
        xgb_colsample=args.xgb_colsample,
        xgb_device=args.xgb_device,
    )


def run_one_model(
    args: argparse.Namespace,
    method: str,
    fold: int,
    X_all,
    y_all: np.ndarray,
    X_external,
    table: pd.DataFrame,
) -> pd.DataFrame:
    train_idx, _ = load_split(Path(args.data_dir), fold)
    X_train = X_all[train_idx]
    y_train = y_all[train_idx]
    if args.max_train_samples > 0 and X_train.shape[0] > args.max_train_samples:
        rng = np.random.default_rng(args.seed + fold)
        keep = rng.choice(X_train.shape[0], size=args.max_train_samples, replace=False)
        X_train = X_train[keep]
        y_train = y_train[keep]
    model = fit_model(make_fit_args(args, method, fold), X_train, y_train)
    prob = predict_proba(model, X_external)
    rows = []
    for i, (_, row) in enumerate(table.iterrows()):
        p = float(prob[i])
        pred = "up" if p >= 0.5 else "down"
        ext = str(row["external_direction"])
        rows.append(
            {
                "event_id": int(row["event_id"]),
                "method": method,
                "cell": "A549",
                "fold": fold,
                "ChemicalName": row["ChemicalName"],
                "ChemicalID_std": row.get("ChemicalID_std", ""),
                "ctd_chemical_id": row.get("ctd_chemical_id", row.get("ChemicalID_std", "")),
                "legacy_numeric_chemical_id": row.get("legacy_numeric_chemical_id", ""),
                "CasRN": row.get("CasRN", ""),
                "standard_inchikey": row.get("standard_inchikey", ""),
                "smiles": row["smiles"],
                "GeneSymbol": row["GeneSymbol"],
                "GeneID_std": row.get("GeneID_std", ""),
                "external_direction": ext,
                "logFC": row.get("logFC", np.nan),
                "pvalue": row.get("pvalue", np.nan),
                "FDR": row.get("FDR", np.nan),
                "prob_up": p,
                "predicted_direction": pred,
                "confidence": float(max(p, 1.0 - p)),
                "direction_match": int(pred == ext),
                "n_train": int(X_train.shape[0]),
                "train_up_rate": float(np.mean(y_train)),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--methods", type=str, default="sgd_logreg,rf")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--limit-events", type=int, default=0)
    parser.add_argument("--kmer-k", type=int, default=6)
    parser.add_argument("--morgan-bits", type=int, default=1024)
    parser.add_argument("--morgan-radius", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--class-weight-balanced", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=18)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--xgb-lr", type=float, default=0.05)
    parser.add_argument("--xgb-subsample", type=float, default=0.9)
    parser.add_argument("--xgb-colsample", type=float, default=0.8)
    parser.add_argument("--xgb-device", default="cpu")
    parser.add_argument("--max-train-samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    table = clean_candidates(args.input, limit_events=args.limit_events)
    X_external = build_external_features(table, args.kmer_k, args.morgan_bits, args.morgan_radius)
    X_all, y_all = build_training_features_from_raw(
        Path(args.data_dir),
        args.kmer_k,
        args.morgan_bits,
        args.morgan_radius,
    )

    pred_frames = []
    for method in methods:
        for fold in folds:
            print(f"[external-ml] method={method} fold={fold}")
            pred_frames.append(run_one_model(args, method, fold, X_all, y_all, X_external, table))
    pred = pd.concat(pred_frames, ignore_index=True)
    agg = aggregate_predictions(pred)
    suffix = ""
    if args.limit_events:
        suffix += f"_first{args.limit_events}"
    if args.max_train_samples:
        suffix += f"_trainmax{args.max_train_samples}"
    pred_path = args.out_dir / f"figure6_external_de_gse235681_a549_bpde_fair_ml_predictions{suffix}.csv"
    agg_path = args.out_dir / f"figure6_external_de_gse235681_a549_bpde_fair_ml_prediction_aggregates{suffix}.csv"
    summary_path = args.out_dir / f"figure6_external_de_gse235681_a549_bpde_fair_ml_prediction_summary{suffix}.json"
    pred.to_csv(pred_path, index=False)
    agg.to_csv(agg_path, index=False)
    summary = {
        "input": str(args.input),
        "n_events": int(table.shape[0]),
        "n_fold_predictions": int(pred.shape[0]),
        "methods": methods,
        "folds": folds,
        "kmer_k": int(args.kmer_k),
        "morgan_bits": int(args.morgan_bits),
        "morgan_radius": int(args.morgan_radius),
        "max_train_samples": int(args.max_train_samples),
        "outputs": {"predictions": str(pred_path), "aggregates": str(agg_path)},
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({**summary["outputs"], "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
