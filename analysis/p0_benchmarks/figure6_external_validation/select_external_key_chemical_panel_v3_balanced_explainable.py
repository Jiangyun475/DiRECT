#!/usr/bin/env python3
"""Select a balanced, explanation-prioritized literature-supported panel."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent
INPUT = OUT / "figure6_clean_model_supported_exact_cell_candidates_v3.csv"
PREFIX = "figure6_external_key_chemical_panel_v3_balanced_explainable"

TARGET_N = 100
MAX_PER_CHEMICAL = 4
MAX_PER_GENE = 5

PREFERRED_COLUMNS = [
    "selection_order",
    "selection_phase",
    "ChemicalName",
    "ChemicalID_std",
    "CasRN",
    "standard_inchikey",
    "smiles",
    "structure_review_status",
    "literature_cell",
    "cell",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
    "predicted_direction_majority",
    "mean_prob_up",
    "mean_confidence",
    "prediction_consistency",
    "direction_match_rate",
    "chemical_cold_checkpoint_fraction",
    "external_new_chemical",
    "direct_exact_cell_pmids",
    "n_direct_exact_cell_pmids",
    "pub_years",
    "doi_list",
    "exact_cell_titles",
    "gene_selectivity_ratio",
    "fragment_selectivity_ratio",
    "joint_selectivity_ratio",
    "gene_selected_abs_drop_mean",
    "gene_random_abs_drop_mean",
    "fragment_selected_abs_drop_mean",
    "fragment_random_abs_drop_mean",
    "joint_selected_abs_drop_mean",
    "joint_random_abs_drop_mean",
    "dual_selectivity_gt10",
    "manual_validation_status",
    "success_candidate_status",
]


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["1", "true", "t", "yes", "y"])


def value_counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.astype(str).value_counts().items()}


def load_candidates() -> pd.DataFrame:
    df = pd.read_csv(INPUT, low_memory=False)
    for col in [
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "chemical_cold_checkpoint_fraction",
        "n_direct_exact_cell_pmids",
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in [
        "passes_text_sanity_flag",
        "passes_prediction_candidate_filter",
        "direct_predictable_current",
        "external_new_chemical",
    ]:
        df[col] = bool_series(df[col])
    q = df[
        df["success_candidate_status"].eq("clean_label_model_supported_candidate")
        & df["passes_text_sanity_flag"]
        & df["passes_prediction_candidate_filter"]
        & df["direct_predictable_current"]
        & df["external_direction"].isin(["up", "down"])
        & df["predicted_direction_majority"].isin(["up", "down"])
        & df["mean_confidence"].ge(0.90)
        & df["prediction_consistency"].ge(1.0)
        & df["direction_match_rate"].ge(1.0)
        & df["smiles"].notna()
        & df["standard_inchikey"].notna()
        & df["cell"].astype(str).eq(df["literature_cell"].astype(str))
    ].copy()
    q["has_masking"] = q[
        ["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio"]
    ].notna().any(axis=1)
    q["masking_strength"] = q[
        ["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio"]
    ].fillna(0).max(axis=1)
    return q.sort_values(
        [
            "has_masking",
            "chemical_cold_checkpoint_fraction",
            "external_new_chemical",
            "n_direct_exact_cell_pmids",
            "mean_confidence",
            "masking_strength",
            "ChemicalName",
            "GeneSymbol",
        ],
        ascending=[False, False, False, False, False, False, True, True],
        kind="mergesort",
    )


def select_panel(q: pd.DataFrame) -> pd.DataFrame:
    selected: list[int] = []
    phases: dict[int, str] = {}
    event_keys = set()
    chem_counts: Counter[str] = Counter()
    gene_counts: Counter[str] = Counter()

    def try_add(idx: int, row: pd.Series, phase: str) -> bool:
        key = (row["ChemicalName"], row["GeneSymbol"], row["cell"], row["external_direction"])
        if idx in selected or key in event_keys:
            return False
        if chem_counts[str(row["ChemicalName"])] >= MAX_PER_CHEMICAL:
            return False
        if gene_counts[str(row["GeneSymbol"])] >= MAX_PER_GENE:
            return False
        selected.append(idx)
        phases[idx] = phase
        event_keys.add(key)
        chem_counts[str(row["ChemicalName"])] += 1
        gene_counts[str(row["GeneSymbol"])] += 1
        return True

    # Keep all available perturbation-explanation cases first.
    for idx, row in q[q["has_masking"]].iterrows():
        try_add(idx, row, "explanation_available")

    target_each = TARGET_N // 2
    for direction in ["down", "up"]:
        while q.loc[selected, "external_direction"].eq(direction).sum() < target_each:
            before = len(selected)
            for idx, row in q[q["external_direction"].eq(direction) & ~q.index.isin(selected)].iterrows():
                if try_add(idx, row, f"direction_balance_{direction}"):
                    break
            if len(selected) == before:
                break

    for idx, row in q[~q.index.isin(selected)].iterrows():
        if len(selected) >= TARGET_N:
            break
        try_add(idx, row, "quality_fill")

    panel = q.loc[selected].copy()
    panel.insert(0, "selection_order", range(1, len(panel) + 1))
    panel.insert(1, "selection_phase", [phases[idx] for idx in selected])
    return panel


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    preferred = [c for c in PREFERRED_COLUMNS if c in df.columns]
    helper = {"has_masking", "masking_strength"}
    rest = [c for c in df.columns if c not in preferred and c not in helper]
    return df[preferred + rest]


def main() -> None:
    candidates = load_candidates()
    panel = select_panel(candidates)
    summary = {
        "generated_on": date.today().isoformat(),
        "input_file": str(INPUT),
        "eligible_rows": int(len(candidates)),
        "selected_rows": int(len(panel)),
        "direction_counts": value_counts(panel["external_direction"]),
        "cell_counts": value_counts(panel["cell"]),
        "unique_chemicals": int(panel["ChemicalName"].nunique()),
        "unique_genes": int(panel["GeneSymbol"].nunique()),
        "unique_pmids": int(
            len(
                {
                    p
                    for value in panel["direct_exact_cell_pmids"].dropna().astype(str)
                    for p in value.split("|")
                    if p
                }
            )
        ),
        "median_confidence": float(panel["mean_confidence"].median()),
        "masking_cases": int(panel["has_masking"].sum()),
        "chemical_cold_checkpoint_fraction_counts": value_counts(
            panel["chemical_cold_checkpoint_fraction"]
        ),
        "max_per_chemical": MAX_PER_CHEMICAL,
        "max_per_gene": MAX_PER_GENE,
        "selection_logic": (
            "Supported/concordant exact-cell literature panel; all masking cases are "
            "kept first, then down/up directions are balanced before quality fill."
        ),
    }
    clean_columns(panel).to_csv(OUT / f"{PREFIX}.csv", index=False)
    clean_columns(candidates).to_csv(OUT / f"{PREFIX}_eligible_candidates.csv", index=False)
    with (OUT / f"{PREFIX}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
