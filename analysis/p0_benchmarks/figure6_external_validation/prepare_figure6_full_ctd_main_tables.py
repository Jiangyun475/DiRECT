#!/usr/bin/env python3
"""Prepare compact main-text/SI input tables for redesigned Figure 6."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    d = args.work_dir

    funnel = pd.read_csv(d / "figure6_full_ctd_filter_funnel_summary.csv")
    funnel.to_csv(d / "figure6_full_ctd_main_panel_funnel.csv", index=False)

    enrichment = pd.read_csv(
        d / "figure6_full_ctd_rank_environmental_enrichment_summary.csv"
    )
    enrichment[
        enrichment["top_set"].isin(["top10", "top25", "top50", "top100", "top10pct"])
    ].to_csv(d / "figure6_full_ctd_main_panel_enrichment.csv", index=False)

    support = pd.read_csv(d / "figure6_full_ctd_high_confidence_support.csv")
    support[
        support["stratum"].isin(
            [
                "all_predictable",
                "nonconflicting",
                "external_new_nonconflicting",
                "environmental_nonconflicting",
            ]
        )
        & support["confidence_threshold"].isin([0.0, 0.9, 0.95])
    ].to_csv(d / "figure6_full_ctd_main_panel_support.csv", index=False)

    case_cols = [
        "case_no",
        "ChemicalName",
        "GeneSymbol",
        "external_direction",
        "case_tier",
        "mean_confidence",
        "prediction_consistency",
        "directional_rank",
        "directional_percentile",
        "n_papers",
        "external_new_chemical",
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "gene_selected_abs_drop_mean",
        "gene_random_abs_drop_mean",
        "fragment_selected_abs_drop_mean",
        "fragment_random_abs_drop_mean",
        "joint_selected_abs_drop_mean",
        "joint_random_abs_drop_mean",
        "selected_gene_start_mean",
        "selected_gene_end_mean",
        "selected_fragment_size_mean",
        "PubMedIDs",
        "standard_inchikey",
        "smiles",
        "example_interactions",
        "example_actions",
    ]
    cases = pd.read_csv(d / "figure6_full_ctd_main_case_recommendations.csv")
    cases[[c for c in case_cols if c in cases.columns]].to_csv(
        d / "figure6_full_ctd_main_panel_cases.csv", index=False
    )

    cell_main_path = None
    cell_cases_path = d / "figure6_full_ctd_cell_specific_case_candidates.csv"
    if cell_cases_path.exists():
        cell_cases = pd.read_csv(cell_cases_path)
        cell_main = cell_cases[
            cell_cases["cell_case_tier"].isin(
                ["cell_strong_dual", "cell_dual_supportive"]
            )
        ].copy()
        cell_main = cell_main.sort_values(
            ["cell_case_tier", "cell_confidence", "fragment_selectivity_ratio"],
            ascending=[True, False, False],
        )
        cell_main_path = d / "figure6_full_ctd_main_panel_cell_specific_cases.csv"
        cell_main.to_csv(cell_main_path, index=False)

    si_inventory = pd.DataFrame(
        [
            {
                "si_component": "Full CTD filtering funnel",
                "file": "figure6_full_ctd_filter_funnel_summary.csv",
                "purpose": "Report external evidence filtering and alignment counts.",
            },
            {
                "si_component": "All DIRECT-predictable CTD events",
                "file": "figure6_full_ctd_direct_predictable_candidates.csv",
                "purpose": "Complete aligned CTD candidate universe.",
            },
            {
                "si_component": "High-confidence support sensitivity",
                "file": "figure6_full_ctd_high_confidence_support.csv",
                "purpose": "External support rates across confidence thresholds.",
            },
            {
                "si_component": "Rank enrichment by compound",
                "file": "figure6_full_ctd_rank_environmental_enrichment_by_compound.csv",
                "purpose": "Compound-level rank enrichment diagnostics.",
            },
            {
                "si_component": "Rank enrichment ranked events",
                "file": "figure6_full_ctd_rank_environmental_enrichment_ranked_events.csv",
                "purpose": "All ranked gene predictions for environmental panel.",
            },
            {
                "si_component": "PubMed/context audit queue",
                "file": "figure6_full_ctd_pubmed_context_audit_queue.csv",
                "purpose": "Manual or automated literature/context review queue.",
            },
            {
                "si_component": "Structure QC",
                "file": "figure6_full_ctd_structure_qc.csv",
                "purpose": "Compound structure mapping and fragment-case QC.",
            },
            {
                "si_component": "All masking case tiers",
                "file": "figure6_full_ctd_masking_case_tiers.csv",
                "purpose": "All 35 strong-case masking candidates and tiers.",
            },
            {
                "si_component": "Main/reserve masking cases",
                "file": "figure6_full_ctd_case_reserves_for_si.csv",
                "purpose": "Reserve cases not selected for main text.",
            },
            {
                "si_component": "Cell-specific masking candidates",
                "file": "figure6_full_ctd_cell_specific_case_candidates.csv",
                "purpose": "Per-cell case selection because pooled masking dilutes cell-specific explanation signals.",
            },
            {
                "si_component": "Non-L1000 exploratory gene QC",
                "file": "figure6_full_ctd_gene_universe_qc.csv",
                "purpose": "Define exploratory zero-shot transcript-sequence audit scope.",
            },
        ]
    )
    si_inventory.to_csv(d / "figure6_full_ctd_si_table_inventory.csv", index=False)

    print(
        "\n".join(
            [
                str(d / "figure6_full_ctd_main_panel_funnel.csv"),
                str(d / "figure6_full_ctd_main_panel_enrichment.csv"),
                str(d / "figure6_full_ctd_main_panel_support.csv"),
                str(d / "figure6_full_ctd_main_panel_cases.csv"),
                str(cell_main_path) if cell_main_path else "",
                str(d / "figure6_full_ctd_si_table_inventory.csv"),
            ]
        )
    )


if __name__ == "__main__":
    main()
