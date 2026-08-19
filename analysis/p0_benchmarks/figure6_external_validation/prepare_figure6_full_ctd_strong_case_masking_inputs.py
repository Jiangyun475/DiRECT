#!/usr/bin/env python3
"""Prepare full-CTD strong-case inputs for transcript/fragment masking."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-cases", type=int, default=40)
    args = parser.parse_args()

    strong = pd.read_csv(OUT / "figure6_full_ctd_strong_case_screen.csv")
    candidates = pd.read_csv(OUT / "figure6_full_ctd_direct_predictable_candidates.csv")
    candidates["event_id"] = range(len(candidates))
    rank = pd.read_csv(OUT / "figure6_full_ctd_rank_environmental_enrichment_ranked_events.csv")
    rank_small = rank[
        [
            "ChemicalName",
            "GeneID_std",
            "external_direction",
            "rank_up",
            "rank_down",
            "directional_rank",
            "directional_percentile",
            "score_up",
            "score_down",
        ]
    ].copy()
    rank_small["GeneID_std"] = rank_small["GeneID_std"].astype(str)
    strong["GeneID_std"] = strong["GeneID_std"].astype(str)
    candidates["GeneID_std"] = candidates["GeneID_std"].astype(str)

    df = strong[
        strong["environmental_like"].fillna(False)
        & strong["structure_qc_flag"].eq("mapped_unreviewed")
        & strong["aggregate_match_status"].eq("direction_matched")
        & ~strong["has_conflicting_directions"].fillna(False)
    ].copy()
    df = df.merge(rank_small, on=["ChemicalName", "GeneID_std", "external_direction"], how="left")
    df["directional_rank"] = pd.to_numeric(df["directional_rank"], errors="coerce").fillna(9999)
    df["n_papers"] = pd.to_numeric(df["n_papers"], errors="coerce").fillna(0)
    df["main_case_score"] = (
        3.0 * df["mean_confidence"]
        + 2.0 * df["prediction_consistency"]
        + 1.5 * df["directional_percentile"].fillna(0)
        + df["n_papers"].clip(upper=10) / 5.0
        + df["external_new_chemical"].astype(int) * 0.5
    )
    df = df.sort_values(
        ["main_case_score", "directional_rank", "n_papers", "mean_confidence"],
        ascending=[False, True, False, False],
    )
    # Keep diversity: no more than 5 events per chemical in the masking queue.
    df = df.groupby("ChemicalName", group_keys=False).head(5).head(args.max_cases).copy()
    df = df.merge(
        candidates[
            [
                "event_id",
                "ChemicalName",
                "GeneID_std",
                "external_direction",
                "gene_sequence",
                "smiles",
                "standard_inchikey",
                "PubMedIDs",
                "example_interactions",
                "example_actions",
            ]
        ],
        on=["event_id", "ChemicalName", "GeneID_std", "external_direction"],
        how="left",
        suffixes=("", "_candidate"),
    )
    df["case_no"] = range(1, len(df) + 1)
    df["event_key"] = df["standard_inchikey"].astype(str) + "|" + df["GeneID_std"].astype(str) + "|" + df["external_direction"].astype(str)
    out = OUT / f"figure6_full_ctd_strong_case_masking_input_top{args.max_cases}.csv"
    df.to_csv(out, index=False)
    print({"output": str(out), "cases": int(len(df)), "chemicals": int(df["ChemicalName"].nunique())})


if __name__ == "__main__":
    main()
