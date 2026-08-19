#!/usr/bin/env python3
"""Prepare GSE26917 four-contrast DIRECT case candidates for masking."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
MERGED = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv"
DIRECT_INPUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_predictable.csv"
CASE_CANDIDATES = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_case_candidates.csv"
MASKING_INPUT = OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_masking_input.csv"


def main() -> None:
    merged = pd.read_csv(MERGED)
    direct = pd.read_csv(DIRECT_INPUT)
    case_candidates = pd.read_csv(CASE_CANDIDATES)

    strong_events = merged[merged["de_strong_fdr_0_05_abs_logfc_0_5"]].copy()
    if "event_id" in case_candidates.columns:
        high_rank_cases = merged[merged["event_id"].isin(case_candidates["event_id"])].copy()
    else:
        case_keys = case_candidates[["dataset_id", "GeneSymbol", "external_direction"]].drop_duplicates()
        high_rank_cases = merged.merge(
            case_keys,
            on=["dataset_id", "GeneSymbol", "external_direction"],
            how="inner",
        )
    selected = pd.concat([strong_events, high_rank_cases], ignore_index=True)
    selected = selected.drop_duplicates("event_id").copy()
    selected = selected.sort_values(
        [
            "de_strong_fdr_0_05_abs_logfc_0_5",
            "direction_correct",
            "mean_confidence",
            "rank_abs_t_within_contrast",
        ],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    selected["case_no"] = selected.index + 1
    selected["event_key"] = (
        selected["dataset_id"].astype(str)
        + "::"
        + selected["GeneSymbol"].astype(str)
        + "::"
        + selected["external_direction"].astype(str)
    )

    add_cols = [
        "event_id",
        "gene_sequence",
        "ChemicalID_std",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
    ]
    selected = selected.drop(columns=[c for c in add_cols if c in selected.columns and c != "event_id"], errors="ignore")
    selected = selected.merge(direct[add_cols], on="event_id", how="left", validate="one_to_one")
    selected["cell"] = "MCF7"

    out_cols = [
        "case_no",
        "event_key",
        "event_id",
        "dataset_id",
        "contrast_id",
        "cell",
        "cell_line",
        "ChemicalName",
        "ChemicalID_std",
        "smiles",
        "standard_inchikey",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction",
        "aggregate_match_status",
        "direction_correct",
        "mean_confidence",
        "prediction_consistency",
        "direction_aligned_score",
        "logFC",
        "t_stat",
        "pvalue",
        "FDR",
        "de_significant_fdr_0_05",
        "de_strong_fdr_0_05_abs_logfc_0_5",
        "rank_abs_t_within_contrast",
        "mean_selected_gene_start",
        "mean_selected_gene_end",
        "source_accession",
        "source_pmid",
        "contrast",
        "gene_sequence",
    ]
    missing = [c for c in out_cols if c not in selected.columns]
    if missing:
        raise ValueError(f"Missing masking input columns: {missing}")
    selected[out_cols].to_csv(MASKING_INPUT, index=False)
    print(f"wrote {MASKING_INPUT} rows={selected.shape[0]}")
    print(
        selected[
            [
                "case_no",
                "contrast_id",
                "GeneSymbol",
                "external_direction",
                "predicted_direction",
                "direction_correct",
                "mean_confidence",
                "logFC",
                "FDR",
                "de_strong_fdr_0_05_abs_logfc_0_5",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
