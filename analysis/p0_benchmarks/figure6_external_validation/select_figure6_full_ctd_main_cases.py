#!/usr/bin/env python3
"""Select main-text Figure 6 cases from full-CTD masking results.

This script intentionally separates prediction confidence from explanation
strength. High-confidence predictions are not automatically main-text
explanation cases unless selected-region masking is stronger than random
masking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidates",
        type=Path,
        default=DEFAULT_DIR / "figure6_full_ctd_strong_case_masking_input_top40.csv",
    )
    parser.add_argument(
        "--masking",
        type=Path,
        default=DEFAULT_DIR
        / "figure6_highlight_masking_summary_by_event_full_ctd_strong_top40.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DIR,
    )
    parser.add_argument(
        "--prefix",
        default="figure6_full_ctd",
    )
    return parser.parse_args()


def tier_row(row: pd.Series) -> str:
    gene = float(row.get("gene_selectivity_ratio", np.nan))
    frag = float(row.get("fragment_selectivity_ratio", np.nan))
    joint = float(row.get("joint_selectivity_ratio", np.nan))
    n_papers = float(row.get("n_papers", 0) or 0)
    if gene >= 2.0 and frag >= 1.2 and joint >= 1.5:
        return "ideal_dual_main"
    if gene >= 2.0 and joint >= 1.5:
        return "main_transcript_strong"
    if gene >= 1.7 and frag >= 1.2 and joint >= 1.5 and n_papers >= 5:
        return "main_balanced_literature_rich"
    if gene >= 1.7 and frag >= 1.2 and joint >= 1.5:
        return "main_balanced_supportive"
    if gene >= 1.5 and joint >= 1.5:
        return "si_joint_supportive"
    if gene >= 2.0:
        return "si_transcript_only"
    if frag >= 1.2:
        return "si_fragment_only"
    return "weak_or_background"


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cand = pd.read_csv(args.candidates)
    masking = pd.read_csv(args.masking)
    merged = masking.merge(
        cand[
            [
                "case_no",
                "ChemicalName",
                "GeneSymbol",
                "external_direction",
                "mean_confidence",
                "prediction_consistency",
                "directional_rank",
                "directional_percentile",
                "n_papers",
                "external_new_chemical",
                "PubMedIDs",
                "standard_inchikey",
                "smiles",
                "example_interactions",
                "example_actions",
            ]
        ],
        on=["case_no", "ChemicalName", "GeneSymbol", "external_direction"],
        how="left",
    )

    merged["case_tier"] = merged.apply(tier_row, axis=1)
    merged["main_case_score"] = (
        merged["gene_selectivity_ratio"].fillna(0) * 2.0
        + merged["fragment_selectivity_ratio"].fillna(0)
        + merged["joint_selectivity_ratio"].fillna(0) * 1.5
        + merged["mean_confidence"].fillna(0)
        + merged["directional_percentile"].fillna(0)
        + np.log1p(merged["n_papers"].fillna(0)) * 0.2
        + merged["external_new_chemical"].fillna(False).astype(float) * 0.2
    )

    tier_order = {
        "ideal_dual_main": 0,
        "main_transcript_strong": 1,
        "main_balanced_literature_rich": 2,
        "main_balanced_supportive": 3,
        "si_joint_supportive": 4,
        "si_transcript_only": 5,
        "si_fragment_only": 6,
        "weak_or_background": 7,
    }
    merged["tier_order"] = merged["case_tier"].map(tier_order)
    merged = merged.sort_values(
        ["tier_order", "main_case_score", "n_papers"],
        ascending=[True, False, False],
    )

    # Main-text recommendation: at most one event per compound, favoring
    # strong transcript-region masking plus joint perturbation support. Add one
    # balanced canonical literature-rich case when available.
    eligible = merged[
        merged["case_tier"].isin(
            ["ideal_dual_main", "main_transcript_strong", "main_balanced_supportive"]
            + ["main_balanced_literature_rich"]
        )
    ].copy()
    selected_rows = []
    seen_chemicals: set[str] = set()
    for _, row in eligible.iterrows():
        chem = str(row["ChemicalName"])
        if chem in seen_chemicals:
            continue
        selected_rows.append(row)
        seen_chemicals.add(chem)
        if len(selected_rows) >= 4:
            break
    selected = pd.DataFrame(selected_rows)

    # If the algorithm misses a high-literature canonical balanced case, keep
    # it as a named reserve rather than silently replacing stronger QC cases.
    reserves = merged[
        (~merged["case_no"].isin(selected["case_no"] if len(selected) else []))
        & (
            merged["case_tier"].isin(
                [
                    "main_transcript_strong",
                    "main_balanced_supportive",
                    "si_joint_supportive",
                    "si_transcript_only",
                ]
            )
        )
    ].copy()

    tier_path = args.out_dir / f"{args.prefix}_masking_case_tiers.csv"
    main_path = args.out_dir / f"{args.prefix}_main_case_recommendations.csv"
    reserve_path = args.out_dir / f"{args.prefix}_case_reserves_for_si.csv"
    summary_path = args.out_dir / f"{args.prefix}_main_case_selection_summary.json"

    merged.to_csv(tier_path, index=False)
    selected.to_csv(main_path, index=False)
    reserves.to_csv(reserve_path, index=False)

    summary = {
        "events": int(len(merged)),
        "recommended_main_cases": int(len(selected)),
        "tier_counts": {
            str(k): int(v) for k, v in merged["case_tier"].value_counts().items()
        },
        "threshold_counts": {
            "gene_selectivity_ge_2": int((merged["gene_selectivity_ratio"] >= 2).sum()),
            "gene_selectivity_ge_3": int((merged["gene_selectivity_ratio"] >= 3).sum()),
            "fragment_selectivity_ge_1_2": int(
                (merged["fragment_selectivity_ratio"] >= 1.2).sum()
            ),
            "fragment_selectivity_ge_2": int(
                (merged["fragment_selectivity_ratio"] >= 2).sum()
            ),
            "joint_selectivity_ge_1_5": int(
                (merged["joint_selectivity_ratio"] >= 1.5).sum()
            ),
            "joint_selectivity_ge_2": int(
                (merged["joint_selectivity_ratio"] >= 2).sum()
            ),
            "gene_ge_2_and_fragment_ge_1_2": int(
                (
                    (merged["gene_selectivity_ratio"] >= 2)
                    & (merged["fragment_selectivity_ratio"] >= 1.2)
                ).sum()
            ),
            "gene_ge_2_and_joint_ge_1_5": int(
                (
                    (merged["gene_selectivity_ratio"] >= 2)
                    & (merged["joint_selectivity_ratio"] >= 1.5)
                ).sum()
            ),
        },
        "interpretation": (
            "No case passes a strong dual transcript-plus-fragment threshold. "
            "Main cases should be described as transcript-region-forward "
            "perturbation explanations with chemical-fragment support when "
            "fragment selectivity is above random."
        ),
        "outputs": {
            "case_tiers": str(tier_path),
            "main_recommendations": str(main_path),
            "reserves": str(reserve_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
