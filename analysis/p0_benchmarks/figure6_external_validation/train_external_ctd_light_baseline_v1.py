#!/usr/bin/env python3
"""External CTD exact-cell retraining diagnostic with lightweight features.

This is not a replacement for DIRECT training. It tests whether the exact-cell
CTD/PubMed direction labels are learnable at all under several split regimes.
If an external-trained light model is strong on random splits but weak under
chemical-cold splits, the external label set contains signal but cold-start
generalization remains hard. If both are weak, the label pool is noisy or
underspecified for this feature/task definition.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RDLogger.DisableLog("rdApp.*")

OUT = Path(__file__).resolve().parent
EXACT = OUT / "figure6_clean_model_supported_exact_cell_candidates_v3.csv"
LABELS = OUT / "figure6_clean_ctd_direct_predictable_labels_v3.csv"
PRED = OUT / "figure6_full_ctd_predictions_combined.csv"
PREFIX = "figure6_external_ctd_light_retrain_v1"

CELLS = ["A375", "A549", "HT29", "MCF7"]
BASES = "ACGT"
K = 3
KMERS = [a + b + c for a in BASES for b in BASES for c in BASES]
KMER_INDEX = {kmer: i for i, kmer in enumerate(KMERS)}


@dataclass
class SplitResult:
    split_name: str
    fold: int | str
    n_train: int
    n_test: int
    n_up_test: int
    n_down_test: int
    accuracy: float
    balanced_accuracy: float
    f1_macro: float
    mcc: float
    auroc: float | None
    auprc: float | None


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["1", "true", "t", "yes", "y"])


def load_dataset() -> pd.DataFrame:
    exact = pd.read_csv(EXACT, low_memory=False)
    labels = pd.read_csv(
        LABELS,
        usecols=["clean_label_id", "gene_sequence"],
        low_memory=False,
    )
    df = exact.merge(labels, on="clean_label_id", how="left")
    for col in [
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "chemical_cold_checkpoint_fraction",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[
        df["cell"].isin(CELLS)
        & df["external_direction"].isin(["up", "down"])
        & df["smiles"].notna()
        & df["standard_inchikey"].notna()
        & df["gene_sequence"].notna()
        & bool_series(df["direct_predictable_current"])
    ].copy()
    df["y"] = df["external_direction"].eq("up").astype(int)
    df["cell_group"] = df["cell"].astype(str)
    df["chemical_group"] = df["standard_inchikey"].astype(str)
    df["gene_group"] = df["GeneID_std"].astype(str)
    return df.reset_index(drop=True)


def smiles_to_ecfp(smiles: str, n_bits: int = 1024) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    arr = np.zeros(n_bits, dtype=np.float32)
    if mol is None:
        return arr
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    on_bits = list(fp.GetOnBits())
    arr[on_bits] = 1.0
    return arr


def seq_to_kmer(seq: str, max_len: int = 2000) -> np.ndarray:
    arr = np.zeros(len(KMERS), dtype=np.float32)
    text = "".join(ch for ch in str(seq).upper()[:max_len] if ch in BASES)
    total = 0
    for i in range(0, max(0, len(text) - K + 1)):
        kmer = text[i : i + K]
        idx = KMER_INDEX.get(kmer)
        if idx is not None:
            arr[idx] += 1.0
            total += 1
    if total:
        arr /= float(total)
    return arr


def build_features(df: pd.DataFrame) -> np.ndarray:
    chem = np.vstack([smiles_to_ecfp(x) for x in df["smiles"]])
    seq = np.vstack([seq_to_kmer(x) for x in df["gene_sequence"]])
    cell = np.zeros((len(df), len(CELLS)), dtype=np.float32)
    cell_index = {cell_name: i for i, cell_name in enumerate(CELLS)}
    for row_i, value in enumerate(df["cell"]):
        cell[row_i, cell_index[str(value)]] = 1.0
    return np.hstack([chem, seq, cell]).astype(np.float32)


def safe_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float | None]:
    pred = (prob >= 0.5).astype(int)
    out: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, pred)) if len(np.unique(pred)) > 1 else 0.0,
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, prob))
        out["auprc"] = float(average_precision_score(y_true, prob))
    else:
        out["auroc"] = None
        out["auprc"] = None
    return out


def fit_eval_split(
    x: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    split_name: str,
    fold: int | str,
) -> SplitResult:
    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=13,
        ),
    )
    model.fit(x[train_idx], y[train_idx])
    prob = model.predict_proba(x[test_idx])[:, 1]
    m = safe_metrics(y[test_idx], prob)
    return SplitResult(
        split_name=split_name,
        fold=fold,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
        n_up_test=int(y[test_idx].sum()),
        n_down_test=int(len(test_idx) - y[test_idx].sum()),
        accuracy=float(m["accuracy"]),
        balanced_accuracy=float(m["balanced_accuracy"]),
        f1_macro=float(m["f1_macro"]),
        mcc=float(m["mcc"]),
        auroc=m["auroc"],
        auprc=m["auprc"],
    )


def run_cv(df: pd.DataFrame, x: np.ndarray) -> pd.DataFrame:
    y = df["y"].to_numpy(dtype=int)
    results: list[SplitResult] = []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=13)
    for fold, (train_idx, test_idx) in enumerate(skf.split(x, y)):
        results.append(fit_eval_split(x, y, train_idx, test_idx, "random_stratified", fold))

    for split_name, group_col in [
        ("chemical_cold_groupkfold", "chemical_group"),
        ("gene_cold_groupkfold", "gene_group"),
    ]:
        groups = df[group_col].to_numpy()
        n_groups = len(np.unique(groups))
        n_splits = min(5, n_groups)
        splitter = GroupKFold(n_splits=n_splits)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y, groups)):
            if len(np.unique(y[train_idx])) < 2:
                continue
            results.append(fit_eval_split(x, y, train_idx, test_idx, split_name, fold))

    logo = LeaveOneGroupOut()
    groups = df["cell_group"].to_numpy()
    for train_idx, test_idx in logo.split(x, y, groups):
        test_cell = str(df.iloc[test_idx]["cell"].iloc[0])
        if len(np.unique(y[train_idx])) < 2:
            continue
        results.append(fit_eval_split(x, y, train_idx, test_idx, "leave_cell_out", test_cell))

    return pd.DataFrame([r.__dict__ for r in results])


def aggregate_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, sub in fold_metrics.groupby("split_name"):
        row = {"split_name": split, "n_folds": int(len(sub)), "n_test_total": int(sub["n_test"].sum())}
        for metric in ["accuracy", "balanced_accuracy", "f1_macro", "mcc", "auroc", "auprc"]:
            values = pd.to_numeric(sub[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean()) if values.notna().any() else math.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("split_name")


def direct_current_metrics(df: pd.DataFrame) -> dict[str, Any]:
    eval_df = df[df["mean_prob_up"].notna()].copy() if "mean_prob_up" in df.columns else df.copy()
    if "mean_prob_up" not in eval_df.columns:
        return {}
    y = eval_df["y"].to_numpy(dtype=int)
    prob = pd.to_numeric(eval_df["mean_prob_up"], errors="coerce").fillna(0.5).to_numpy()
    out = safe_metrics(y, prob)
    out.update(
        {
            "n": int(len(eval_df)),
            "cell_counts": eval_df["cell"].value_counts().to_dict(),
            "direction_counts": eval_df["external_direction"].value_counts().to_dict(),
        }
    )
    return out


def write_report(summary: dict[str, Any], metrics: pd.DataFrame, path: Path) -> None:
    rows = metrics[
        [
            "split_name",
            "n_folds",
            "n_test_total",
            "accuracy_mean",
            "balanced_accuracy_mean",
            "auroc_mean",
            "mcc_mean",
        ]
    ].copy()
    for col in ["accuracy_mean", "balanced_accuracy_mean", "auroc_mean", "mcc_mean"]:
        rows[col] = rows[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.3f}")
    table_lines = [
        "| " + " | ".join(rows.columns) + " |",
        "| " + " | ".join(["---"] * len(rows.columns)) + " |",
    ]
    for row in rows.itertuples(index=False):
        table_lines.append("| " + " | ".join(str(value) for value in row) + " |")
    lines = [
        "# External CTD exact-cell light retraining diagnostic v1",
        "",
        f"Generated: {summary['generated_on']}",
        "",
        "## 目的",
        "",
        "用外部 exact-cell CTD/PubMed 标签本身重新训练一个轻量模型，检查这些标签在不同划分下是否可学。该实验不替代 DIRECT full，只用于区分任务/标签错配、cold-start 难度和模型架构问题。",
        "",
        "## 数据",
        "",
        f"- rows: {summary['n_rows']}",
        f"- chemicals: {summary['n_chemicals']}",
        f"- genes: {summary['n_genes']}",
        f"- cells: {summary['cell_counts']}",
        f"- directions: {summary['direction_counts']}",
        "",
        "## DIRECT full 在同一外部集合上的当前表现",
        "",
        f"- n: {summary['direct_current'].get('n')}",
        f"- accuracy: {summary['direct_current'].get('accuracy'):.3f}",
        f"- balanced accuracy: {summary['direct_current'].get('balanced_accuracy'):.3f}",
        f"- AUROC: {summary['direct_current'].get('auroc'):.3f}",
        "",
        "## 外部标签重训轻量模型",
        "",
        "\n".join(table_lines),
        "",
        "## 解释边界",
        "",
        "如果 random split 明显高于 chemical-cold split，说明外部标签有可学习信号，但化学冷启动泛化仍困难。如果所有 split 都接近随机，说明 CTD/PubMed exact-cell 标签对当前二分类任务仍然噪声大或条件不足。任何结果都不能直接写成 DIRECT 主模型外部成功。"
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = load_dataset()
    x = build_features(df)
    fold_metrics = run_cv(df, x)
    metrics = aggregate_metrics(fold_metrics)
    summary = {
        "generated_on": date.today().isoformat(),
        "n_rows": int(len(df)),
        "n_chemicals": int(df["ChemicalName"].nunique()),
        "n_genes": int(df["GeneSymbol"].nunique()),
        "cell_counts": df["cell"].value_counts().to_dict(),
        "direction_counts": df["external_direction"].value_counts().to_dict(),
        "feature_set": "Morgan ECFP radius2 1024 bits + transcript 3-mer frequencies from first 2000 nt + cell one-hot",
        "direct_current": direct_current_metrics(df),
    }

    fold_metrics.to_csv(OUT / f"{PREFIX}_fold_metrics.csv", index=False)
    metrics.to_csv(OUT / f"{PREFIX}_summary_metrics.csv", index=False)
    with (OUT / f"{PREFIX}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_report(summary, metrics, OUT / f"{PREFIX}_report_CN.md")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
