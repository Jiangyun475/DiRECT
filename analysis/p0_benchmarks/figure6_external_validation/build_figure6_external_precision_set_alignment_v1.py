#!/usr/bin/env python3
"""Build an L1000-aligned external precision-set audit for Figure 6.

This script deliberately separates:
1. externally locked strong DE labels,
2. DIRECT cold-fold predictions,
3. high-confidence precision-set candidates, and
4. representative explanation cases.

The high-confidence selection never uses correctness or direction-match labels.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score
except Exception:  # pragma: no cover - metrics degrade gracefully if sklearn is unavailable.
    average_precision_score = None
    balanced_accuracy_score = None
    matthews_corrcoef = None
    roc_auc_score = None


HERE = Path(__file__).resolve().parent
P0_ROOT = HERE.parent
PIPELINE_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
DATA_ROOT = PIPELINE_ROOT / "03_DATA/model_input_4cells"

sys.path.insert(0, str(P0_ROOT))
from protocol import CELLS, load_splits, reconstruct_filtered_table  # noqa: E402


@dataclass(frozen=True)
class SourceConfig:
    source_tag: str
    merged_csv: str
    prediction_csv: str
    method_status: str
    method_note: str


SOURCES = [
    SourceConfig(
        source_tag="GSE235681_A549_BPDE",
        merged_csv="figure6_external_de_gse235681_a549_bpde_direct_merged.csv",
        prediction_csv="figure6_external_de_gse235681_a549_bpde_direct_predictions.csv",
        method_status="provisional_simple_de",
        method_note=(
            "RNA-seq Salmon gene-level NumReads pilot DE; regenerate with tximport plus DESeq2/edgeR "
            "before manuscript-final use."
        ),
    ),
    SourceConfig(
        source_tag="GSE26917_MCF7_BaP",
        merged_csv="figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv",
        prediction_csv="figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_predictions.csv",
        method_status="provisional_simple_de",
        method_note="Agilent processed matrix pilot DE; limma is preferred before manuscript-final use.",
    ),
    SourceConfig(
        source_tag="GSE91395_MCF7_TSA",
        merged_csv="figure6_external_de_gse91395_mcf7_tsa_direct_pilot_merged.csv",
        prediction_csv="figure6_external_de_gse91395_mcf7_tsa_direct_pilot_predictions.csv",
        method_status="provisional_simple_de",
        method_note="TempO-Seq processed-count pilot DE; DESeq2/edgeR-style count analysis is preferred.",
    ),
]

ALLOWED_CELLS = set(CELLS)
PRIMARY_FDR = 0.05
PRIMARY_ABS_LOGFC = 0.5
STRINGENT_FDR = 0.01
STRINGENT_ABS_LOGFC = 0.75

GENE_INFO = pd.read_csv(PIPELINE_ROOT / "03_DATA/metadata/gene_info.csv")
LANDMARK_SYMBOLS = set(GENE_INFO.loc[GENE_INFO["feature_space"].eq("landmark"), "gene_symbol"].astype(str))


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False)


def clean_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def clean_id(value: Any) -> str:
    s = clean_str(value)
    if not s:
        return ""
    try:
        f = float(s)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except Exception:
        pass
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    s = clean_str(value).lower()
    return s in {"1", "true", "yes", "y"}


def first_existing(df: pd.DataFrame, cols: list[str], default: Any = np.nan) -> pd.Series:
    out = pd.Series(default, index=df.index)
    for col in cols:
        if col in df.columns:
            out = out.where(out.notna() & (out.astype(str) != ""), df[col])
    return out


def direction_from_logfc(logfc: Any) -> str:
    try:
        x = float(logfc)
    except Exception:
        return ""
    if x > 0:
        return "up"
    if x < 0:
        return "down"
    return ""


def label_from_direction(direction: Any) -> float:
    s = clean_str(direction).lower()
    if s == "up":
        return 1.0
    if s == "down":
        return 0.0
    return np.nan


def predicted_direction_from_prob(prob: float) -> str:
    if pd.isna(prob):
        return ""
    return "up" if float(prob) >= 0.5 else "down"


def prediction_consistency(prob_values: pd.Series) -> float:
    if prob_values.empty:
        return np.nan
    up_rate = float((prob_values >= 0.5).mean())
    return max(up_rate, 1.0 - up_rate)


def fold_list(values: pd.Series) -> str:
    vals = []
    for value in values.dropna().tolist():
        try:
            vals.append(str(int(value)))
        except Exception:
            vals.append(str(value))
    return "|".join(vals)


def load_l1000_cold_lookup() -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    lookup: dict[str, dict[str, Any]] = {}
    summary_rows = []
    for cell in CELLS:
        table = reconstruct_filtered_table(cell, data_root=DATA_ROOT, validate=False)
        splits = load_splits(cell, DATA_ROOT)
        train_smiles_by_fold = {}
        val_smiles_by_fold = {}
        for fold, (train_idx, val_idx) in enumerate(splits):
            train_smiles_by_fold[fold] = set(table.iloc[train_idx]["smiles"].astype(str))
            val_smiles_by_fold[fold] = set(table.iloc[val_idx]["smiles"].astype(str))
        lookup[cell] = {
            "all_smiles": set(table["smiles"].astype(str)),
            "train_smiles_by_fold": train_smiles_by_fold,
            "val_smiles_by_fold": val_smiles_by_fold,
        }
        summary_rows.append(
            {
                "cell": cell,
                "model_rows": int(len(table)),
                "genes": int(table["gene_id"].nunique()),
                "gene_symbols": int(table["gene_symbol"].nunique()),
                "compounds_by_id": int(table["compound_id"].nunique()),
                "compounds_by_smiles": int(table["smiles"].nunique()),
                "up_labels": int((table["label"] == 1).sum()),
                "down_labels": int((table["label"] == 0).sum()),
                "min_abs_zscore": float(table["zscore"].abs().min()),
                "weak_rows_abs_zscore_le_2": int((table["zscore"].abs() <= 2.0).sum()),
            }
        )
    return lookup, pd.DataFrame(summary_rows)


def standardize_events(merged: pd.DataFrame, cfg: SourceConfig) -> pd.DataFrame:
    df = merged.copy()
    df["source_tag"] = cfg.source_tag
    df["global_event_key"] = cfg.source_tag + "::" + df["event_id"].astype(str)
    df["input_cell_line_std"] = first_existing(df, ["input_cell_line", "cell_line", "cell"]).astype(str).str.upper()
    df["source_accession_std"] = first_existing(df, ["source_accession"]).map(clean_str)
    df["source_pmid_std"] = first_existing(df, ["source_pmid"]).map(clean_id)
    df["ChemicalName"] = first_existing(df, ["ChemicalName"]).map(clean_str)
    df["GeneSymbol"] = first_existing(df, ["GeneSymbol"]).map(clean_str)
    df["smiles"] = first_existing(df, ["smiles"]).map(clean_str)
    df["standard_inchikey"] = first_existing(df, ["standard_inchikey"]).map(clean_str)
    feature_space = first_existing(df, ["feature_space"]).map(clean_str)
    inferred_landmark = feature_space.eq("") & df["GeneSymbol"].isin(LANDMARK_SYMBOLS)
    df["feature_space"] = feature_space.mask(inferred_landmark, "landmark")
    df["logFC"] = pd.to_numeric(first_existing(df, ["logFC"]), errors="coerce")
    df["FDR"] = pd.to_numeric(first_existing(df, ["FDR"]), errors="coerce")
    df["pvalue"] = pd.to_numeric(first_existing(df, ["pvalue"]), errors="coerce")
    df["abs_logFC"] = df["logFC"].abs()
    df["direction_from_logFC"] = df["logFC"].map(direction_from_logfc)
    df["external_direction"] = first_existing(df, ["external_direction"]).map(lambda x: clean_str(x).lower())
    df["external_direction_consistent"] = (
        df["direction_from_logFC"].ne("")
        & df["external_direction"].ne("")
        & df["direction_from_logFC"].eq(df["external_direction"])
    )
    df["locked_label"] = df["direction_from_logFC"].map(label_from_direction)
    df["assay_type"] = first_existing(df, ["assay_type"]).map(clean_str)
    df["de_method"] = first_existing(df, ["de_method"]).map(clean_str)
    df["contrast"] = first_existing(df, ["contrast"]).map(clean_str)
    df["dataset_id"] = first_existing(df, ["dataset_id"]).map(clean_str)
    df["method_status"] = cfg.method_status
    df["method_note"] = cfg.method_note

    # One metadata row per event; prediction aggregates are recomputed from per-fold rows.
    keep_cols = [
        "source_tag",
        "global_event_key",
        "event_id",
        "dataset_id",
        "input_cell_line_std",
        "source_accession_std",
        "source_pmid_std",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std",
        "smiles",
        "standard_inchikey",
        "feature_space",
        "logFC",
        "abs_logFC",
        "FDR",
        "pvalue",
        "direction_from_logFC",
        "external_direction",
        "external_direction_consistent",
        "locked_label",
        "assay_type",
        "de_method",
        "contrast",
        "method_status",
        "method_note",
    ]
    if "GeneID_std" not in df.columns:
        df["GeneID_std"] = np.nan
    return df[keep_cols].drop_duplicates("global_event_key").reset_index(drop=True)


def merge_prediction_metadata(pred: pd.DataFrame, events: pd.DataFrame, cfg: SourceConfig) -> pd.DataFrame:
    df = pred.copy()
    df["source_tag"] = cfg.source_tag
    df["global_event_key"] = cfg.source_tag + "::" + df["event_id"].astype(str)
    meta_cols = [c for c in events.columns if c not in {"source_tag", "event_id", "global_event_key"}]
    df = df.merge(events[["global_event_key"] + meta_cols], on="global_event_key", how="left", suffixes=("", "_meta"))
    for col in meta_cols:
        meta_col = f"{col}_meta"
        if meta_col in df.columns:
            if col in df.columns:
                df[col] = df[col].where(df[col].notna(), df[meta_col])
            else:
                df[col] = df[meta_col]
            df = df.drop(columns=[meta_col])
    df["model_cell"] = first_existing(df, ["cell", "input_cell_line_std"]).astype(str).str.upper()
    df["fold"] = pd.to_numeric(first_existing(df, ["fold"]), errors="coerce").astype("Int64")
    df["prob_up"] = pd.to_numeric(first_existing(df, ["prob_up"]), errors="coerce")
    df["confidence"] = pd.to_numeric(first_existing(df, ["confidence"]), errors="coerce")
    df["logit"] = pd.to_numeric(first_existing(df, ["logit"]), errors="coerce")
    df["selected_gene_start"] = pd.to_numeric(first_existing(df, ["selected_gene_start"]), errors="coerce")
    df["selected_gene_end"] = pd.to_numeric(first_existing(df, ["selected_gene_end"]), errors="coerce")
    return df


def annotate_cold_status(pred: pd.DataFrame, lookup: dict[str, dict[str, Any]]) -> pd.DataFrame:
    df = pred.copy()
    seen_values = []
    train_seen_values = []
    val_seen_values = []
    cold_values = []
    for row in df.itertuples(index=False):
        cell = clean_str(getattr(row, "model_cell", "")).upper()
        smiles = clean_str(getattr(row, "smiles", ""))
        fold_value = getattr(row, "fold", pd.NA)
        try:
            fold = int(fold_value)
        except Exception:
            fold = None
        info = lookup.get(cell)
        if not info or not smiles or fold is None:
            seen = False
            train_seen = False
            val_seen = False
            cold = False
        else:
            seen = smiles in info["all_smiles"]
            train_seen = smiles in info["train_smiles_by_fold"].get(fold, set())
            val_seen = smiles in info["val_smiles_by_fold"].get(fold, set())
            cold = not train_seen
        seen_values.append(seen)
        train_seen_values.append(train_seen)
        val_seen_values.append(val_seen)
        cold_values.append(cold)
    df["compound_seen_in_l1000_cell"] = seen_values
    df["compound_seen_in_train_fold"] = train_seen_values
    df["compound_seen_in_val_fold"] = val_seen_values
    df["fold_chemical_cold"] = cold_values
    return df


def aggregate_predictions(pred: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if pred.empty:
        return pd.DataFrame(columns=["global_event_key"])
    rows = []
    for key, group in pred.groupby("global_event_key", sort=False):
        prob = group["prob_up"].dropna()
        if prob.empty:
            mean_prob = np.nan
            med_prob = np.nan
            pred_dir = ""
            pred_cons = np.nan
        else:
            mean_prob = float(prob.mean())
            med_prob = float(prob.median())
            pred_dir = predicted_direction_from_prob(mean_prob)
            pred_cons = prediction_consistency(prob)
        row = {
            "global_event_key": key,
            f"{prefix}_n_folds": int(group["fold"].nunique(dropna=True)),
            f"{prefix}_fold_list": fold_list(group["fold"]),
            f"{prefix}_mean_prob_up": mean_prob,
            f"{prefix}_median_prob_up": med_prob,
            f"{prefix}_predicted_direction": pred_dir,
            f"{prefix}_prediction_consistency": pred_cons,
            f"{prefix}_mean_confidence": float(group["confidence"].mean()) if group["confidence"].notna().any() else np.nan,
            f"{prefix}_median_confidence": float(group["confidence"].median()) if group["confidence"].notna().any() else np.nan,
            f"{prefix}_mean_logit": float(group["logit"].mean()) if group["logit"].notna().any() else np.nan,
            f"{prefix}_selected_gene_start_mean": (
                float(group["selected_gene_start"].mean()) if group["selected_gene_start"].notna().any() else np.nan
            ),
            f"{prefix}_selected_gene_end_mean": (
                float(group["selected_gene_end"].mean()) if group["selected_gene_end"].notna().any() else np.nan
            ),
            f"{prefix}_any_train_seen": bool(group["compound_seen_in_train_fold"].any()),
            f"{prefix}_any_val_seen": bool(group["compound_seen_in_val_fold"].any()),
            f"{prefix}_compound_seen_in_l1000_cell": bool(group["compound_seen_in_l1000_cell"].any()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def add_screen_flags(events: pd.DataFrame) -> pd.DataFrame:
    df = events.copy()
    df["cell_line_allowed"] = df["input_cell_line_std"].isin(ALLOWED_CELLS)
    df["model_cell_matches_input"] = df["model_cell_std"].eq(df["input_cell_line_std"])
    df["feature_space_landmark"] = df["feature_space"].str.lower().eq("landmark")
    df["has_valid_smiles"] = df["smiles"].map(bool)
    df["has_auditable_expression_source"] = df["source_accession_std"].map(bool) & df["source_pmid_std"].map(bool)
    df["single_compound_main"] = ~df["ChemicalName"].str.contains(r"\|", regex=True, na=False)
    df["direction_label_valid"] = df["locked_label"].isin([0.0, 1.0]) & df["external_direction_consistent"]
    df["primary_strong_de"] = (df["FDR"] <= PRIMARY_FDR) & (df["abs_logFC"] >= PRIMARY_ABS_LOGFC)
    df["stringent_strong_de"] = (df["FDR"] <= STRINGENT_FDR) & (df["abs_logFC"] >= STRINGENT_ABS_LOGFC)
    df["cold_evaluable"] = df["cold_n_folds"].fillna(0).astype(float) >= 1
    df["cold_multifold_or_unseen"] = (
        (df["cold_n_folds"].fillna(0).astype(float) >= 3)
        | (~df["cold_compound_seen_in_l1000_cell"].fillna(False))
    )
    required = [
        "cell_line_allowed",
        "model_cell_matches_input",
        "feature_space_landmark",
        "has_valid_smiles",
        "has_auditable_expression_source",
        "single_compound_main",
        "direction_label_valid",
        "primary_strong_de",
        "cold_evaluable",
    ]
    df["binary_evaluable_primary"] = df[required].all(axis=1)
    df["binary_evaluable_stringent"] = df["binary_evaluable_primary"] & df["stringent_strong_de"]
    df["locked_label_name"] = np.where(df["locked_label"] == 1.0, "up", np.where(df["locked_label"] == 0.0, "down", ""))
    df["cold_direction_correct"] = df["binary_evaluable_primary"] & df["cold_predicted_direction"].eq(df["locked_label_name"])
    df["allfold_direction_correct"] = df["allfold_predicted_direction"].eq(df["locked_label_name"])
    reasons = []
    for row in df.itertuples(index=False):
        row_reasons = []
        for col, label in [
            ("cell_line_allowed", "cell_not_in_4_l1000_cells"),
            ("model_cell_matches_input", "model_cell_mismatch"),
            ("feature_space_landmark", "not_l1000_landmark_gene"),
            ("has_valid_smiles", "missing_smiles"),
            ("has_auditable_expression_source", "missing_expression_source_or_pmid"),
            ("single_compound_main", "compound_mixture_or_combo"),
            ("direction_label_valid", "direction_label_invalid_or_conflicts_logfc"),
            ("primary_strong_de", "not_primary_strong_de"),
            ("cold_evaluable", "no_chemical_cold_prediction_fold"),
        ]:
            if not bool(getattr(row, col)):
                row_reasons.append(label)
        reasons.append("|".join(row_reasons) if row_reasons else "pass")
    df["binary_exclusion_reasons"] = reasons
    return df


def metric_summary(df: pd.DataFrame, name: str, score_col: str = "cold_mean_prob_up") -> dict[str, Any]:
    out: dict[str, Any] = {"subset": name, "n": int(len(df))}
    if df.empty:
        return out
    y = df["locked_label"].astype(float).to_numpy()
    score = pd.to_numeric(df[score_col], errors="coerce").to_numpy()
    pred = (score >= 0.5).astype(int)
    valid = np.isfinite(y) & np.isfinite(score)
    y = y[valid].astype(int)
    score = score[valid]
    pred = pred[valid]
    out["n"] = int(len(y))
    if len(y) == 0:
        return out
    out["n_up"] = int((y == 1).sum())
    out["n_down"] = int((y == 0).sum())
    out["positive_rate"] = float((y == 1).mean())
    out["pred_up_rate"] = float((pred == 1).mean())
    out["accuracy"] = float((pred == y).mean())
    if out["n_up"] and out["n_down"]:
        up_support = float((pred[y == 1] == 1).mean())
        down_support = float((pred[y == 0] == 0).mean())
        out["support_up"] = up_support
        out["support_down"] = down_support
        out["balanced_accuracy"] = (
            float(balanced_accuracy_score(y, pred)) if balanced_accuracy_score else (up_support + down_support) / 2.0
        )
        out["auroc"] = float(roc_auc_score(y, score)) if roc_auc_score else np.nan
        out["auprc_up"] = float(average_precision_score(y, score)) if average_precision_score else np.nan
        out["mcc"] = float(matthews_corrcoef(y, pred)) if matthews_corrcoef else np.nan
    else:
        out["support_up"] = np.nan
        out["support_down"] = np.nan
        out["balanced_accuracy"] = np.nan
        out["auroc"] = np.nan
        out["auprc_up"] = np.nan
        out["mcc"] = np.nan
    out["mean_confidence"] = float(pd.to_numeric(df["cold_mean_confidence"], errors="coerce").mean())
    out["median_confidence"] = float(pd.to_numeric(df["cold_median_confidence"], errors="coerce").median())
    out["mean_cold_n_folds"] = float(pd.to_numeric(df["cold_n_folds"], errors="coerce").mean())
    return out


def md_table(df: pd.DataFrame) -> str:
    """Render a small dataframe as a GitHub-flavored Markdown table without tabulate."""
    if df.empty:
        return "_empty_"
    tmp = df.copy()
    for col in tmp.columns:
        if pd.api.types.is_float_dtype(tmp[col]):
            tmp[col] = tmp[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
        else:
            tmp[col] = tmp[col].map(lambda x: "" if pd.isna(x) else str(x))
    headers = [str(c) for c in tmp.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in tmp.itertuples(index=False):
        vals = [str(v).replace("\n", " ").replace("|", "/") for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_threshold_sensitivity(label_pool: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for min_folds in [1, 3, 5]:
        for conf in [0.0, 0.75, 0.80, 0.85, 0.90, 0.95]:
            for consistency in [0.0, 0.80, 1.00]:
                sub = label_pool[
                    (label_pool["cold_n_folds"] >= min_folds)
                    & (label_pool["cold_mean_confidence"] >= conf)
                    & (label_pool["cold_prediction_consistency"] >= consistency)
                ]
                row = metric_summary(sub, f"min_folds_{min_folds}_conf_{conf:.2f}_cons_{consistency:.2f}")
                row["min_cold_folds"] = min_folds
                row["confidence_threshold"] = conf
                row["consistency_threshold"] = consistency
                rows.append(row)
    return pd.DataFrame(rows)


def load_masking_summaries() -> pd.DataFrame:
    configs = [
        ("GSE235681_A549_BPDE", "figure6_highlight_masking_summary_by_event_gse235681_a549_bpde.csv"),
        ("GSE26917_MCF7_BaP", "figure6_highlight_masking_summary_by_event_gse26917_four_contrasts.csv"),
    ]
    frames = []
    for source_tag, filename in configs:
        path = HERE / filename
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "event_id" not in df.columns:
            continue
        df["source_tag"] = source_tag
        df["global_event_key"] = source_tag + "::" + df["event_id"].astype(str)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["global_event_key"])
    mask = pd.concat(frames, ignore_index=True)
    keep = [
        "global_event_key",
        "gene_selected_abs_drop_mean",
        "gene_random_abs_drop_mean",
        "fragment_selected_abs_drop_mean",
        "fragment_random_abs_drop_mean",
        "joint_selected_abs_drop_mean",
        "joint_random_abs_drop_mean",
        "selected_fragment_size_mean",
        "selected_gene_start_mean",
        "selected_gene_end_mean",
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "dual_selectivity_gt10",
    ]
    for col in keep:
        if col not in mask.columns:
            mask[col] = np.nan
    return mask[keep].drop_duplicates("global_event_key")


def add_case_scores(label_pool: pd.DataFrame, masking: pd.DataFrame) -> pd.DataFrame:
    df = label_pool.merge(masking, on="global_event_key", how="left")
    df["has_masking_audit"] = df["gene_selectivity_ratio"].notna() | df["fragment_selectivity_ratio"].notna()
    df["gene_explanation_relaxed"] = df["gene_selectivity_ratio"].fillna(0) >= 1.2
    df["fragment_explanation_relaxed"] = df["fragment_selectivity_ratio"].fillna(0) >= 1.05
    df["joint_explanation_relaxed"] = df["joint_selectivity_ratio"].fillna(0) >= 1.2
    df["dual_explanation_relaxed"] = df["gene_explanation_relaxed"] & df["fragment_explanation_relaxed"]
    df["dual_explanation_strict"] = (
        (df["gene_selectivity_ratio"].fillna(0) >= 1.5)
        & (df["fragment_selectivity_ratio"].fillna(0) >= 1.2)
        & (df["joint_selectivity_ratio"].fillna(0) >= 1.2)
    )
    def safe_log_ratio(x: Any) -> float:
        try:
            v = float(x)
        except Exception:
            return 0.0
        if not np.isfinite(v) or v <= 0:
            return 0.0
        return math.log(min(v, 5.0))

    df["case_selection_score"] = (
        df["cold_mean_confidence"].fillna(0)
        + 0.15 * df["cold_prediction_consistency"].fillna(0)
        + 0.10 * df["abs_logFC"].fillna(0).clip(upper=2.0)
        + 0.15 * df["gene_selectivity_ratio"].map(safe_log_ratio)
        + 0.15 * df["fragment_selectivity_ratio"].map(safe_log_ratio)
        + 0.10 * df["joint_selectivity_ratio"].map(safe_log_ratio)
    )
    return df


def build_dataset_screen(all_rows: pd.DataFrame, label_pool: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["source_tag", "dataset_id", "input_cell_line_std", "ChemicalName", "source_accession_std", "source_pmid_std"]
    for key, group in all_rows.groupby(group_cols, dropna=False, sort=False):
        item = dict(zip(group_cols, key))
        sub = label_pool[label_pool["source_tag"].eq(item["source_tag"]) & label_pool["dataset_id"].eq(item["dataset_id"])]
        item.update(
            {
                "all_predictable_rows": int(len(group)),
                "primary_label_rows": int(len(sub)),
                "stringent_label_rows": int(group["binary_evaluable_stringent"].sum()),
                "cold_multifold_or_unseen_primary_rows": int(sub["cold_multifold_or_unseen"].sum()) if len(sub) else 0,
                "method_status": clean_str(group["method_status"].iloc[0]),
                "method_note": clean_str(group["method_note"].iloc[0]),
                "median_abs_logFC_all": float(group["abs_logFC"].median()) if group["abs_logFC"].notna().any() else np.nan,
                "median_FDR_all": float(group["FDR"].median()) if group["FDR"].notna().any() else np.nan,
            }
        )
        item.update({f"cold_{k}": v for k, v in metric_summary(sub, "primary_label_pool").items() if k != "subset"})
        rows.append(item)
    return pd.DataFrame(rows).sort_values(["primary_label_rows", "all_predictable_rows"], ascending=False)


def build_additional_dataset_queue(processed_screen: pd.DataFrame) -> pd.DataFrame:
    registry_path = HERE / "figure6_external_de_dataset_registry_candidates.csv"
    manual_path = HERE / "figure6_external_de_manual_dataset_audit_v1.csv"
    if not registry_path.exists():
        return pd.DataFrame()
    registry = pd.read_csv(registry_path, low_memory=False)
    registry["pubmed_id"] = registry["pubmed_id"].map(clean_id)
    registry["priority_n_events"] = pd.to_numeric(registry.get("n_matched_exact_cell_events", 0), errors="coerce").fillna(0)
    registry["has_de_signal_bool"] = registry.get("has_de_signal", False).map(as_bool)
    registry["has_transcriptomic_signal_bool"] = registry.get("has_transcriptomic_signal", False).map(as_bool)
    registry["has_control_signal_bool"] = registry.get("has_control_signal", False).map(as_bool)
    registry["has_treatment_signal_bool"] = registry.get("has_treatment_signal", False).map(as_bool)
    if manual_path.exists():
        manual = pd.read_csv(manual_path, low_memory=False)
        manual["pmid"] = manual["pmid"].map(clean_id)
        registry = registry.merge(
            manual[
                [
                    "pmid",
                    "accession",
                    "can_compute_logfc_fdr",
                    "main_text_status",
                    "next_action",
                    "notes",
                ]
            ],
            left_on="pubmed_id",
            right_on="pmid",
            how="left",
            suffixes=("", "_manual"),
        )
    else:
        registry["accession"] = np.nan
        registry["can_compute_logfc_fdr"] = np.nan
        registry["main_text_status"] = np.nan
        registry["next_action"] = np.nan
        registry["notes_manual"] = np.nan

    processed_pmids = set(processed_screen["source_pmid_std"].dropna().astype(str))
    registry["already_processed_local"] = registry["pubmed_id"].isin(processed_pmids)
    registry["single_compound_likely"] = ~registry["compound"].astype(str).str.contains(r"\|", regex=True, na=False)
    registry["priority_score"] = (
        registry["priority_n_events"]
        + 5 * registry["has_de_signal_bool"].astype(int)
        + 3 * registry["has_transcriptomic_signal_bool"].astype(int)
        + 2 * registry["has_control_signal_bool"].astype(int)
        + 2 * registry["has_treatment_signal_bool"].astype(int)
        + 3 * registry["single_compound_likely"].astype(int)
        - 10 * registry["already_processed_local"].astype(int)
    )
    def action(row: pd.Series) -> str:
        if bool(row["already_processed_local"]):
            return "already_processed_local"
        if clean_str(row.get("can_compute_logfc_fdr", "")).lower() == "yes":
            return "download_or_reprocess_now"
        if clean_str(row.get("accession", "")):
            return "accession_known_but_needs_processing_check"
        if row["has_transcriptomic_signal_bool"] and row["has_control_signal_bool"] and row["has_treatment_signal_bool"]:
            return "manual_accession_or_supplement_search"
        return "literature_context_only_for_now"

    registry["recommended_action"] = registry.apply(action, axis=1)
    keep_cols = [
        "dataset_id",
        "pubmed_id",
        "cell_line",
        "compound",
        "title",
        "priority_n_events",
        "has_transcriptomic_signal_bool",
        "has_de_signal_bool",
        "has_control_signal_bool",
        "has_treatment_signal_bool",
        "single_compound_likely",
        "already_processed_local",
        "accession",
        "can_compute_logfc_fdr",
        "main_text_status",
        "recommended_action",
        "priority_score",
        "next_action",
        "notes",
    ]
    for col in keep_cols:
        if col not in registry.columns:
            registry[col] = np.nan
    return registry[keep_cols].sort_values(["already_processed_local", "priority_score"], ascending=[True, False])


def write_report(
    l1000_summary: pd.DataFrame,
    all_rows: pd.DataFrame,
    label_pool: pd.DataFrame,
    candidates: pd.DataFrame,
    threshold: pd.DataFrame,
    dataset_screen: pd.DataFrame,
    queue: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    primary = metric_summary(label_pool, "primary_label_pool")
    high = metric_summary(candidates, "fixed_high_conf_candidates")
    multifold = metric_summary(label_pool[label_pool["cold_multifold_or_unseen"]], "cold_multifold_or_unseen_primary")
    top_queue = queue.head(12) if not queue.empty else pd.DataFrame()
    lines = [
        "# Figure 6 external precision set 筛选结果",
        "",
        "Date: 2026-06-15",
        "",
        "## 1. L1000/DIRECT 对齐口径复核",
        "",
        "训练标签为 `zscore > 2 -> up`、`zscore < -2 -> down`，`|zscore| <= 2` 不进入模型输入。模型输入只含 978 个 L1000 landmark genes，并按 SMILES 做 5-fold chemical-cold split。",
        "",
        md_table(l1000_summary),
        "",
        "## 2. 本轮筛选规则",
        "",
        f"- primary external label: `FDR <= {PRIMARY_FDR}` and `abs(logFC) >= {PRIMARY_ABS_LOGFC}`.",
        f"- stringent external label: `FDR <= {STRINGENT_FDR}` and `abs(logFC) >= {STRINGENT_ABS_LOGFC}`.",
        "- binary scoring 只使用 exact-cell、single-compound、landmark gene、方向与 logFC 一致、且存在 chemical-cold fold prediction 的事件。",
        "- DIRECT 指标使用 cold-only fold 聚合，不使用训练集中见过该 compound 的 fold。",
        "- high-confidence candidates 的阈值固定为 `cold_mean_confidence >= 0.75` 和 `cold_prediction_consistency >= 0.80`，没有使用 correctness 进行筛选。",
        "",
        "## 3. 当前本地数据总体结果",
        "",
        f"- all screened rows: {len(all_rows):,}",
        f"- primary binary label pool: {len(label_pool):,}",
        f"- stringent binary label pool: {int(all_rows['binary_evaluable_stringent'].sum()):,}",
        f"- fixed high-confidence candidate rows: {len(candidates):,}",
        "",
        "Primary label pool cold-only metrics:",
        "",
        md_table(pd.DataFrame([primary])),
        "",
        "Fixed high-confidence candidate cold-only metrics:",
        "",
        md_table(pd.DataFrame([high])),
        "",
        "Cold-multifold-or-unseen primary subset:",
        "",
        md_table(pd.DataFrame([multifold])),
        "",
        "## 4. 数据集层面筛选",
        "",
        md_table(
            dataset_screen[
                [
                    "source_tag",
                    "dataset_id",
                    "input_cell_line_std",
                    "ChemicalName",
                    "primary_label_rows",
                    "stringent_label_rows",
                    "cold_accuracy",
                    "cold_balanced_accuracy",
                    "cold_auroc",
                    "cold_mean_confidence",
                    "method_status",
                ]
            ]
        ),
        "",
        "## 5. 客观判定",
        "",
    ]
    acc = primary.get("accuracy", np.nan)
    high_acc = high.get("accuracy", np.nan)
    if pd.notna(acc) and acc < 0.8:
        lines.extend(
            [
                "当前本地 exact-cell DE 数据在严格对齐后仍然不能作为正文 Figure 6 的成功型 precision validation set。",
                "",
                f"- primary label pool cold-only accuracy = {acc:.3f}，低于 0.80。",
                f"- fixed high-confidence subset accuracy = {high_acc:.3f}，也没有达到 0.80。",
                "- 这不是画法问题，而是当前外部 label pool 与 DIRECT/L1000 任务仍然不够匹配，且部分数据源 DE 方法仍是 pilot/simple DE。",
                "- 可以继续用这些文件做 SI negative audit/funnel，但正文 Figure 6 需要补充新的 exact-cell、strong-response、可复现 DE 数据源。",
            ]
        )
    else:
        lines.append("当前 label pool 达到预设 precision 阈值；仍需检查 DE 方法和 case explanation 后再决定是否入正文。")
    lines.extend(
        [
            "",
            "## 6. 后续优先补数据队列",
            "",
        ]
    )
    if not top_queue.empty:
        lines.append(
            md_table(
                top_queue[
                    [
                        "dataset_id",
                        "pubmed_id",
                        "cell_line",
                        "compound",
                        "priority_n_events",
                        "recommended_action",
                        "priority_score",
                    ]
                ]
            )
        )
    else:
        lines.append("No registry queue available.")
    lines.extend(
        [
            "",
            "## 7. 输出文件",
            "",
            "- `figure6_external_precision_all_screened_rows_v1.csv`",
            "- `figure6_external_precision_label_pool_v1.csv`",
            "- `figure6_external_precision_set_candidates_v1.csv`",
            "- `figure6_external_precision_case_candidates_v1.csv`",
            "- `figure6_external_precision_threshold_sensitivity_v1.csv`",
            "- `figure6_external_precision_dataset_screen_v1.csv`",
            "- `figure6_external_precision_additional_dataset_queue_v1.csv`",
            "- `figure6_external_precision_screen_summary_v1.json`",
        ]
    )
    (HERE / "FIGURE6_EXTERNAL_PRECISION_SET_SCREEN_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cold_lookup, l1000_summary = load_l1000_cold_lookup()
    all_events = []
    all_predictions = []
    for cfg in SOURCES:
        merged = read_csv(HERE / cfg.merged_csv)
        pred = read_csv(HERE / cfg.prediction_csv)
        events = standardize_events(merged, cfg)
        pred = merge_prediction_metadata(pred, events, cfg)
        pred = annotate_cold_status(pred, cold_lookup)
        all_events.append(events)
        all_predictions.append(pred)

    events = pd.concat(all_events, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    allfold = aggregate_predictions(predictions, "allfold")
    cold = aggregate_predictions(predictions[predictions["fold_chemical_cold"]], "cold")
    model_cells = (
        predictions.groupby("global_event_key", sort=False)["model_cell"]
        .agg(lambda x: "|".join(sorted(set(clean_str(v) for v in x if clean_str(v)))))
        .rename("model_cell_std")
        .reset_index()
    )
    screened = events.merge(model_cells, on="global_event_key", how="left")
    screened = screened.merge(allfold, on="global_event_key", how="left")
    screened = screened.merge(cold, on="global_event_key", how="left")
    screened["cold_n_folds"] = screened["cold_n_folds"].fillna(0).astype(int)
    screened["allfold_n_folds"] = screened["allfold_n_folds"].fillna(0).astype(int)
    screened = add_screen_flags(screened)

    masking = load_masking_summaries()
    screened_with_cases = add_case_scores(screened, masking)
    label_pool = screened_with_cases[screened_with_cases["binary_evaluable_primary"]].copy()
    precision_candidates = label_pool[
        (label_pool["cold_mean_confidence"] >= 0.75)
        & (label_pool["cold_prediction_consistency"] >= 0.80)
    ].copy()
    case_candidates = precision_candidates[precision_candidates["cold_direction_correct"]].copy()
    case_candidates = case_candidates.sort_values(
        ["dual_explanation_strict", "dual_explanation_relaxed", "case_selection_score"],
        ascending=[False, False, False],
    )
    threshold = build_threshold_sensitivity(label_pool)
    dataset_screen = build_dataset_screen(screened_with_cases, label_pool)
    queue = build_additional_dataset_queue(dataset_screen)

    outputs = {
        "all_screened_rows": HERE / "figure6_external_precision_all_screened_rows_v1.csv",
        "label_pool": HERE / "figure6_external_precision_label_pool_v1.csv",
        "precision_candidates": HERE / "figure6_external_precision_set_candidates_v1.csv",
        "case_candidates": HERE / "figure6_external_precision_case_candidates_v1.csv",
        "threshold_sensitivity": HERE / "figure6_external_precision_threshold_sensitivity_v1.csv",
        "dataset_screen": HERE / "figure6_external_precision_dataset_screen_v1.csv",
        "additional_dataset_queue": HERE / "figure6_external_precision_additional_dataset_queue_v1.csv",
        "l1000_alignment_audit": HERE / "figure6_l1000_training_filter_alignment_audit_v1.csv",
    }
    l1000_summary.to_csv(outputs["l1000_alignment_audit"], index=False)
    screened_with_cases.to_csv(outputs["all_screened_rows"], index=False)
    label_pool.to_csv(outputs["label_pool"], index=False)
    precision_candidates.to_csv(outputs["precision_candidates"], index=False)
    case_candidates.to_csv(outputs["case_candidates"], index=False)
    threshold.to_csv(outputs["threshold_sensitivity"], index=False)
    dataset_screen.to_csv(outputs["dataset_screen"], index=False)
    queue.to_csv(outputs["additional_dataset_queue"], index=False)

    summary = {
        "l1000_filter": {
            "label_rule": "zscore > 2 -> up; zscore < -2 -> down; weak |zscore| <= 2 excluded",
            "gene_space": "978 L1000 landmark genes",
            "split": "5-fold SMILES chemical-cold",
            "cells": l1000_summary.to_dict(orient="records"),
        },
        "external_filter": {
            "primary_rule": f"FDR <= {PRIMARY_FDR} and abs(logFC) >= {PRIMARY_ABS_LOGFC}",
            "stringent_rule": f"FDR <= {STRINGENT_FDR} and abs(logFC) >= {STRINGENT_ABS_LOGFC}",
            "uses_cold_only_fold_predictions": True,
            "high_conf_fixed_rule": "cold_mean_confidence >= 0.75 and cold_prediction_consistency >= 0.80",
        },
        "counts": {
            "all_screened_rows": int(len(screened_with_cases)),
            "primary_label_pool": int(len(label_pool)),
            "stringent_label_pool": int(screened_with_cases["binary_evaluable_stringent"].sum()),
            "precision_candidates": int(len(precision_candidates)),
            "case_candidates_correct_highconf": int(len(case_candidates)),
            "case_candidates_dual_explanation_relaxed": int(case_candidates["dual_explanation_relaxed"].sum())
            if len(case_candidates)
            else 0,
            "case_candidates_dual_explanation_strict": int(case_candidates["dual_explanation_strict"].sum())
            if len(case_candidates)
            else 0,
        },
        "metrics": {
            "primary_label_pool_cold": metric_summary(label_pool, "primary_label_pool_cold"),
            "precision_candidates_cold": metric_summary(precision_candidates, "precision_candidates_cold"),
            "cold_multifold_or_unseen_primary": metric_summary(
                label_pool[label_pool["cold_multifold_or_unseen"]], "cold_multifold_or_unseen_primary"
            ),
        },
        "outputs": {k: str(v) for k, v in outputs.items()},
        "objective_verdict": (
            "current_local_exact_cell_de_data_do_not_support_main_text_80pct_precision_claim"
            if metric_summary(label_pool, "primary").get("accuracy", 0) < 0.8
            else "passes_initial_precision_threshold_subject_to_de_method_review"
        ),
    }
    (HERE / "figure6_external_precision_screen_summary_v1.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(l1000_summary, screened_with_cases, label_pool, precision_candidates, threshold, dataset_screen, queue, summary)
    print(json.dumps(summary["counts"], indent=2, ensure_ascii=False))
    print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
    print(f"Wrote outputs under {HERE}")


if __name__ == "__main__":
    main()
