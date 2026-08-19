#!/usr/bin/env python3
"""Analyze full-CTD DIRECT predictions for Figure 6 redesign.

Inputs are one or more prediction CSV files produced by
run_environmental_direct_inference.py. The script merges cell-specific outputs,
adds candidate metadata, computes high-confidence external support summaries,
and prepares a strong-case screen for downstream masking/PubMed audit.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build_training_overlap_audit import build_training_lookup

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DEFAULT_CANDIDATES = OUT / "figure6_full_ctd_direct_predictable_candidates.csv"
DEFAULT_CONFLICT = OUT / "figure6_full_ctd_conflict_summary.csv"


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    phat = k / n
    den = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def majority_fraction(values: pd.Series) -> float:
    counts = values.value_counts()
    return float(counts.iloc[0] / counts.sum()) if len(counts) else math.nan


def load_predictions(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame["prediction_source_file"] = path.name
        frames.append(frame)
    pred = pd.concat(frames, ignore_index=True)
    pred = pred.drop_duplicates(["event_id", "cell", "fold", "ChemicalName", "GeneSymbol", "external_direction"])
    return pred


def add_training_overlap(pred: pd.DataFrame) -> pd.DataFrame:
    fold_lookup, universe = build_training_lookup()
    universe_keys = set(universe["standard_inchikey"].dropna().astype(str))
    rows = []
    for _, row in pred[["standard_inchikey", "cell", "fold"]].drop_duplicates().iterrows():
        fl = fold_lookup[(fold_lookup["cell"].eq(row["cell"])) & (fold_lookup["fold"].eq(int(row["fold"])))]
        if fl.empty:
            continue
        fl = fl.iloc[0]
        key = str(row["standard_inchikey"])
        rows.append(
            {
                "standard_inchikey": key,
                "cell": row["cell"],
                "fold": int(row["fold"]),
                "compound_seen_in_train_fold": key in fl["train_inchikeys"],
                "compound_in_val_fold": key in fl["val_inchikeys"],
                "compound_in_cell_universe": key in fl["universe_inchikeys"],
                "in_lincs_training_universe": key in universe_keys,
            }
        )
    flags = pd.DataFrame(rows)
    out = pred.merge(flags, on=["standard_inchikey", "cell", "fold"], how="left")
    out["chemical_cold_checkpoint"] = ~out["compound_seen_in_train_fold"].fillna(False)
    out["external_new_chemical"] = ~out["in_lincs_training_universe"].fillna(False)
    return out


def aggregate(pred: pd.DataFrame, candidates: pd.DataFrame, conflict: pd.DataFrame) -> pd.DataFrame:
    agg = (
        pred.groupby(["event_id", "ChemicalName", "GeneSymbol", "GeneID_std", "external_direction"], dropna=False)
        .agg(
            n_models=("prob_up", "size"),
            n_cells=("cell", "nunique"),
            mean_prob_up=("prob_up", "mean"),
            median_prob_up=("prob_up", "median"),
            mean_confidence=("confidence", "mean"),
            direction_match_rate=("direction_match", "mean"),
            prediction_consistency=("predicted_direction", majority_fraction),
            mean_selected_gene_start=("selected_gene_start", "mean"),
            mean_selected_gene_end=("selected_gene_end", "mean"),
            n_up_votes=("predicted_direction", lambda x: int((x == "up").sum())),
            n_down_votes=("predicted_direction", lambda x: int((x == "down").sum())),
            external_new_chemical=("external_new_chemical", "all"),
            chemical_cold_checkpoint_fraction=("chemical_cold_checkpoint", "mean"),
            PubMedIDs=("PubMedIDs", "first"),
            n_papers=("n_papers", "first"),
            smiles=("smiles", "first"),
            CasRN=("CasRN", "first"),
            standard_inchikey=("standard_inchikey", "first"),
        )
        .reset_index()
    )
    agg["predicted_direction"] = np.where(agg["mean_prob_up"] >= 0.5, "up", "down")
    agg["majority_vote_direction"] = np.where(agg["n_up_votes"] >= agg["n_down_votes"], "up", "down")
    agg["majority_vote_fraction"] = agg[["n_up_votes", "n_down_votes"]].max(axis=1) / agg["n_models"]
    agg["aggregate_match_status"] = np.where(
        agg["predicted_direction"].eq(agg["external_direction"]), "direction_matched", "opposite_direction"
    )
    agg["majority_vote_match_status"] = np.where(
        agg["majority_vote_direction"].eq(agg["external_direction"]), "direction_matched", "opposite_direction"
    )

    meta_cols = [
        "event_id",
        "ctd_rows",
        "direct_single_rows",
        "environmental_like",
        "example_interactions",
        "example_actions",
        "interaction_cell_line_hints",
        "passes_main_ctd_filter",
        "in_l1000_978",
        "gene_title",
        "sequence_length",
        "smiles_source",
        "structure_qc_flag",
        "has_valid_smiles",
        "has_gene_sequence",
    ]
    agg = agg.merge(candidates[[c for c in meta_cols if c in candidates.columns]], on="event_id", how="left")

    conflict_cols = [
        "ChemicalName",
        "GeneID_std",
        "has_conflicting_directions",
        "directions",
        "total_pmids",
    ]
    conflict_small = conflict[[c for c in conflict_cols if c in conflict.columns]].copy()
    conflict_small["GeneID_std"] = conflict_small["GeneID_std"].astype(str)
    agg["GeneID_std"] = agg["GeneID_std"].astype(str)
    agg = agg.merge(conflict_small, on=["ChemicalName", "GeneID_std"], how="left")
    agg["has_conflicting_directions"] = agg["has_conflicting_directions"].fillna(False)
    agg["rank_score"] = (
        agg["mean_confidence"] * 2.0
        + agg["prediction_consistency"]
        + agg["majority_vote_fraction"]
        + np.log1p(pd.to_numeric(agg["n_papers"], errors="coerce").fillna(0)) / 5.0
    )
    return agg.sort_values(["mean_confidence", "prediction_consistency", "rank_score"], ascending=False)


def support_summary(agg: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    thresholds = [0.0, 0.75, 0.85, 0.90, 0.95]
    strata = {
        "all_predictable": agg,
        "nonconflicting": agg[~agg["has_conflicting_directions"]],
        "external_new_nonconflicting": agg[agg["external_new_chemical"] & ~agg["has_conflicting_directions"]],
        "environmental_nonconflicting": agg[agg["environmental_like"].fillna(False) & ~agg["has_conflicting_directions"]],
        "structure_maincase_nonconflicting": agg[
            agg["structure_qc_flag"].eq("mapped_unreviewed") & ~agg["has_conflicting_directions"]
        ],
    }
    rows = []
    for stratum, df in strata.items():
        for threshold in thresholds:
            sub = df[df["mean_confidence"] >= threshold].copy()
            n = len(sub)
            k = int((sub["aggregate_match_status"] == "direction_matched").sum())
            lo, hi = wilson_interval(k, n)
            up_n = int((sub["external_direction"] == "up").sum())
            down_n = int((sub["external_direction"] == "down").sum())
            up_support = float(
                (sub.loc[sub["external_direction"].eq("up"), "aggregate_match_status"] == "direction_matched").mean()
            )
            down_support = float(
                (sub.loc[sub["external_direction"].eq("down"), "aggregate_match_status"] == "direction_matched").mean()
            )
            if math.isnan(up_support) or math.isnan(down_support):
                balanced = math.nan
            else:
                balanced = 0.5 * (up_support + down_support)
            rows.append(
                {
                    "stratum": stratum,
                    "confidence_threshold": threshold,
                    "events": n,
                    "chemicals": int(sub["ChemicalName"].nunique()) if n else 0,
                    "genes": int(sub["GeneSymbol"].nunique()) if n else 0,
                    "direction_matched": k,
                    "opposite_direction": int(n - k),
                    "support_rate": float(k / n) if n else math.nan,
                    "wilson95_low": lo,
                    "wilson95_high": hi,
                    "up_events": up_n,
                    "down_events": down_n,
                    "up_prior": float(up_n / n) if n else math.nan,
                    "up_support": up_support,
                    "down_support": down_support,
                    "balanced_support": balanced,
                    "mean_prediction_consistency": float(sub["prediction_consistency"].mean()) if n else math.nan,
                    "mean_n_papers": float(pd.to_numeric(sub["n_papers"], errors="coerce").mean()) if n else math.nan,
                }
            )
    summary_df = pd.DataFrame(rows)
    summary = {
        "events": int(agg.shape[0]),
        "chemicals": int(agg["ChemicalName"].nunique()),
        "genes": int(agg["GeneSymbol"].nunique()),
        "external_new_events": int(agg["external_new_chemical"].sum()),
        "nonconflicting_events": int((~agg["has_conflicting_directions"]).sum()),
        "environmental_events": int(agg["environmental_like"].fillna(False).sum()),
        "note": "support_rate is external CTD/PubMed direction support, not ordinary binary accuracy",
    }
    return summary_df, summary


def strong_case_screen(agg: pd.DataFrame) -> pd.DataFrame:
    df = agg[
        (agg["aggregate_match_status"] == "direction_matched")
        & (~agg["has_conflicting_directions"])
        & (agg["mean_confidence"] >= 0.90)
        & (agg["prediction_consistency"] >= 0.90)
        & (agg["structure_qc_flag"] == "mapped_unreviewed")
    ].copy()
    df["case_priority_score"] = (
        df["mean_confidence"] * 2.0
        + df["prediction_consistency"]
        + np.log1p(pd.to_numeric(df["n_papers"], errors="coerce").fillna(0))
        + df["environmental_like"].fillna(False).astype(int)
        + df["interaction_cell_line_hints"].astype(str).str.len().gt(0).astype(int)
        + df["external_new_chemical"].astype(int) * 0.5
    )
    df = df.sort_values(["case_priority_score", "n_papers", "mean_confidence"], ascending=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--conflict", type=Path, default=DEFAULT_CONFLICT)
    parser.add_argument("--out-prefix", type=str, default="figure6_full_ctd")
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    candidates["event_id"] = np.arange(len(candidates), dtype=np.int64)
    candidates["GeneID_std"] = candidates["GeneID_std"].astype(str)
    conflict = pd.read_csv(args.conflict)
    conflict["GeneID_std"] = conflict["GeneID_std"].astype(str)

    pred = load_predictions(args.predictions)
    pred = add_training_overlap(pred)
    agg = aggregate(pred, candidates, conflict)
    support, summary = support_summary(agg)
    cases = strong_case_screen(agg)

    pred.to_csv(OUT / f"{args.out_prefix}_predictions_combined.csv", index=False)
    agg.to_csv(OUT / f"{args.out_prefix}_prediction_aggregates_annotated.csv", index=False)
    support.to_csv(OUT / f"{args.out_prefix}_high_confidence_support.csv", index=False)
    cases.to_csv(OUT / f"{args.out_prefix}_strong_case_screen.csv", index=False)
    with (OUT / f"{args.out_prefix}_prediction_audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
