#!/usr/bin/env python3
"""Audit whether Figure 6 environmental chemicals overlap DIRECT training universe."""

from __future__ import annotations

import json
import hashlib
import pickle
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
DATA_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/datasets_classification_test_recommended")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
CANDIDATES = OUT / "figure6_environmental_inference_panel_candidates.csv"
PRED_STRICT = OUT / "figure6_environmental_direct_predictions_stringent.csv"
AGG_STRICT = OUT / "figure6_environmental_direct_prediction_aggregates_stringent.csv"
CELLS = ["A375", "A549", "HT29", "MCF7"]


def inchikey(smiles: object) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def stable_event_key(row: pd.Series) -> str:
    raw = f"{row['standard_inchikey']}|{row['GeneID_std']}|{row['external_direction']}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def add_majority_vote_columns(agg: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    vote = (
        pred.groupby("event_id")
        .agg(
            n_fold_predictions=("predicted_direction", "size"),
            n_up_votes=("predicted_direction", lambda x: int((x == "up").sum())),
            n_down_votes=("predicted_direction", lambda x: int((x == "down").sum())),
        )
        .reset_index()
    )
    vote["majority_vote_direction"] = vote.apply(
        lambda r: "up" if int(r["n_up_votes"]) >= int(r["n_down_votes"]) else "down",
        axis=1,
    )
    vote["majority_vote_fraction"] = vote[["n_up_votes", "n_down_votes"]].max(axis=1) / vote["n_fold_predictions"]
    agg = agg.merge(vote, on="event_id", how="left")
    agg["mean_prob_direction"] = agg["predicted_direction"]
    agg["majority_vote_match_status"] = agg.apply(
        lambda r: "direction_matched" if r["majority_vote_direction"] == r["external_direction"] else "opposite_direction",
        axis=1,
    )
    agg["mean_prob_vs_majority_disagree"] = agg["mean_prob_direction"] != agg["majority_vote_direction"]
    return agg


def build_training_lookup() -> tuple[pd.DataFrame, pd.DataFrame]:
    all_smiles = set()
    cell_graphs = {}
    for cell in CELLS:
        pt_path = DATA_ROOT / cell / f"preprocessed_graphs_{cell}.pt"
        raw = torch.load(pt_path, weights_only=False)
        graph_indices = list(raw["graph_indices"])
        cell_graphs[cell] = graph_indices
        all_smiles.update(str(s) for s in graph_indices)
    smi2key = {s: inchikey(s) for s in sorted(all_smiles)}

    rows = []
    for cell, graph_indices in cell_graphs.items():
        with (DATA_ROOT / cell / "chemical_cold_splits.pkl").open("rb") as f:
            splits = pickle.load(f)
        all_keys = {smi2key[str(s)] for s in graph_indices}
        all_keys.discard(None)
        for fold, (train_idx, val_idx) in enumerate(splits):
            train_keys = {smi2key[str(graph_indices[i])] for i in train_idx}
            val_keys = {smi2key[str(graph_indices[i])] for i in val_idx}
            train_keys.discard(None)
            val_keys.discard(None)
            rows.append(
                {
                    "cell": cell,
                    "fold": fold,
                    "universe_inchikeys": all_keys,
                    "train_inchikeys": train_keys,
                    "val_inchikeys": val_keys,
                }
            )
    fold_lookup = pd.DataFrame(rows)
    universe = (
        fold_lookup.groupby("cell")["universe_inchikeys"]
        .first()
        .reset_index()
        .explode("universe_inchikeys")
        .rename(columns={"universe_inchikeys": "standard_inchikey"})
    )
    return fold_lookup, universe


def main() -> None:
    candidates = pd.read_csv(CANDIDATES)
    chemicals = candidates[["ChemicalName", "standard_inchikey", "smiles"]].drop_duplicates().copy()
    fold_lookup, universe = build_training_lookup()
    universe_keys = set(universe["standard_inchikey"].dropna().astype(str))

    chem_rows = []
    for _, row in chemicals.iterrows():
        key = str(row["standard_inchikey"])
        cells = sorted(universe.loc[universe["standard_inchikey"].eq(key), "cell"].unique().tolist())
        chem_rows.append(
            {
                "ChemicalName": row["ChemicalName"],
                "standard_inchikey": key,
                "smiles": row["smiles"],
                "in_lincs_training_universe": key in universe_keys,
                "overlap_cells": ";".join(cells),
                "n_overlap_cells": len(cells),
            }
        )
    chem_overlap = pd.DataFrame(chem_rows).sort_values(["in_lincs_training_universe", "ChemicalName"], ascending=[False, True])
    chem_overlap.to_csv(OUT / "figure6_training_universe_overlap_by_chemical.csv", index=False)

    pred = pd.read_csv(PRED_STRICT)
    fold_flags = []
    for _, row in pred[["standard_inchikey", "cell", "fold"]].drop_duplicates().iterrows():
        fl = fold_lookup[(fold_lookup["cell"].eq(row["cell"])) & (fold_lookup["fold"].eq(int(row["fold"])))].iloc[0]
        key = str(row["standard_inchikey"])
        fold_flags.append(
            {
                "standard_inchikey": key,
                "cell": row["cell"],
                "fold": int(row["fold"]),
                "compound_seen_in_train_fold": key in fl["train_inchikeys"],
                "compound_in_val_fold": key in fl["val_inchikeys"],
                "compound_in_cell_universe": key in fl["universe_inchikeys"],
            }
        )
    fold_flags = pd.DataFrame(fold_flags)
    fold_flags.to_csv(OUT / "figure6_training_overlap_by_prediction_fold.csv", index=False)

    pred2 = pred.merge(fold_flags, on=["standard_inchikey", "cell", "fold"], how="left")
    pred2["event_key"] = pred2.apply(stable_event_key, axis=1)
    pred2["external_new_chemical"] = ~pred2["compound_in_cell_universe"].fillna(False)
    pred2["chemical_cold_checkpoint"] = ~pred2["compound_seen_in_train_fold"].fillna(False)
    pred2.to_csv(OUT / "figure6_environmental_direct_predictions_stringent_overlap_annotated.csv", index=False)

    agg = pd.read_csv(AGG_STRICT)
    agg2 = agg.merge(chem_overlap[["standard_inchikey", "in_lincs_training_universe", "overlap_cells", "n_overlap_cells"]], on="standard_inchikey", how="left")
    agg2["event_key"] = agg2.apply(stable_event_key, axis=1)
    agg2 = add_majority_vote_columns(agg2, pred2)
    agg2["external_new_chemical"] = ~agg2["in_lincs_training_universe"].fillna(False)
    agg2.to_csv(OUT / "figure6_environmental_direct_prediction_aggregates_stringent_overlap_annotated.csv", index=False)
    agg2[agg2["external_new_chemical"]].to_csv(OUT / "figure6_environmental_direct_prediction_aggregates_stringent_external_new.csv", index=False)
    pred2[pred2["external_new_chemical"]].to_csv(OUT / "figure6_environmental_direct_predictions_stringent_external_new.csv", index=False)
    pred2[pred2["chemical_cold_checkpoint"]].to_csv(OUT / "figure6_environmental_direct_predictions_stringent_chemical_cold_checkpoints.csv", index=False)

    summary = {
        "candidate_chemicals": int(chem_overlap.shape[0]),
        "overlap_chemicals": chem_overlap.loc[chem_overlap["in_lincs_training_universe"], "ChemicalName"].tolist(),
        "n_overlap_chemicals": int(chem_overlap["in_lincs_training_universe"].sum()),
        "strict_events": int(agg2.shape[0]),
        "strict_external_new_events": int(agg2["external_new_chemical"].sum()),
        "strict_overlap_events": int((~agg2["external_new_chemical"]).sum()),
        "external_new_match_rate": float((agg2.loc[agg2["external_new_chemical"], "aggregate_match_status"] == "direction_matched").mean()),
        "external_new_majority_vote_match_rate": float((agg2.loc[agg2["external_new_chemical"], "majority_vote_match_status"] == "direction_matched").mean()),
        "overlap_match_rate": float((agg2.loc[~agg2["external_new_chemical"], "aggregate_match_status"] == "direction_matched").mean()),
        "mean_prob_vs_majority_disagree_events": int(agg2["mean_prob_vs_majority_disagree"].sum()),
        "chemical_cold_checkpoint_predictions": int(pred2["chemical_cold_checkpoint"].sum()),
        "all_strict_fold_predictions": int(pred2.shape[0]),
    }
    with (OUT / "figure6_training_overlap_audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
