#!/usr/bin/env python3
"""Build self-contained data tables for Figure 5 v7.

Figure 5 v7 focuses on whether DIRECT-selected input fragments are useful:
transcript windows are audited against external MOA labels, and selected
chemical substructure families are audited against response direction and
ChEMBL exact structure traceability.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
LEGACY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
STORY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
HERE = STORY / "figure5_v7_fragment_explanation_external_audit"
DATA = HERE / "data"
DOCS = HERE / "docs"
HIGH_CONF_EVENTS = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/high_confidence_events_with_fragment_families.csv"

DATA.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "ester_or_lactone": "Ester/lactone",
    "amide": "Amide",
    "halogenated_aromatic": "Halogenated aromatic",
    "aromatic_ring": "Aromatic ring",
    "aromatic_amine": "Aromatic amine",
    "cyclic_amine": "Cyclic amine",
    "tertiary_amine": "Tertiary amine",
}

MAIN_FAMILIES = [
    "amino_alcohol",
    "aliphatic_heterocycle",
    "heteroaromatic_ring",
    "ester_or_lactone",
    "amide",
    "halogenated_aromatic",
    "aromatic_ring",
    "aromatic_amine",
    "cyclic_amine",
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)


def write_panel_c_representatives() -> None:
    """Choose the most frequent real selected fragment SMILES for each displayed family."""
    events = pd.read_csv(
        HIGH_CONF_EVENTS,
        usecols=[
            "event_id",
            "label",
            "selected_fragment_smiles",
            "selected_family_memberships",
            "confidence",
            "fragment_margin",
        ],
    ).dropna(subset=["selected_fragment_smiles"])
    events["fragment_family"] = events["selected_family_memberships"].fillna("").str.split(";")
    long = events.explode("fragment_family")
    long = long[long["fragment_family"].isin(MAIN_FAMILIES)].copy()
    reps = (
        long.groupby(["fragment_family", "selected_fragment_smiles"], dropna=False)
        .agg(
            representative_fragment_events=("event_id", "count"),
            up_fraction=("label", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_fragment_margin=("fragment_margin", "mean"),
        )
        .reset_index()
        .sort_values(["fragment_family", "representative_fragment_events"], ascending=[True, False])
        .drop_duplicates("fragment_family")
        .rename(columns={"selected_fragment_smiles": "representative_fragment_smiles"})
    )
    reps["family_label"] = reps["fragment_family"].map(FAMILY_LABELS)
    reps = reps[
        [
            "fragment_family",
            "family_label",
            "representative_fragment_smiles",
            "representative_fragment_events",
            "up_fraction",
            "mean_confidence",
            "mean_fragment_margin",
        ]
    ].sort_values("fragment_family")
    reps.to_csv(DATA / "panel_c_selected_substructure_family_representatives.csv", index=False)


def main() -> None:
    # Gene-side population and example panels.
    copy_file(
        LEGACY / "figure5b_moa_set_v2_label_permutation_null.csv",
        DATA / "panel_a_moa_window_permutation_null.csv",
    )
    copy_file(
        LEGACY / "figure5b_moa_set_v2_summary.json",
        DATA / "panel_a_moa_window_summary.json",
    )
    copy_file(
        LEGACY / "figure5_klhl9_glucocorticoid_cases.csv",
        DATA / "panel_b_klhl9_transcript_windows.csv",
    )

    # Chemical-side family response direction, aligned to interpretable families.
    direction = pd.read_csv(LEGACY / "figure5_fragment_direction_enrichment.csv")
    selected = direction[
        direction["fragment_source"].eq("selected") & direction["fragment_family"].isin(MAIN_FAMILIES)
    ].copy()
    selected["family_label"] = selected["fragment_family"].map(FAMILY_LABELS)
    selected = selected.sort_values("log_odds_ratio_up")
    selected.to_csv(DATA / "panel_c_selected_substructure_family_direction.csv", index=False)
    write_panel_c_representatives()

    # Full ChEMBL exact-match audit, no max-300 sampling.
    chembl = pd.read_csv(
        STORY / "outputs_v1/full_chembl_sqlite_audit_v1/sqlite_selected_family_exact_match_summary.csv"
    )
    chembl = chembl[chembl["family"].isin(MAIN_FAMILIES)].copy()
    chembl["family_label"] = chembl["family"].map(FAMILY_LABELS)
    chembl["mapping_rate"] = chembl["mapping_rate_attempted"]
    chembl = chembl.merge(
        selected[
            [
                "fragment_family",
                "n_events",
                "n_compounds",
                "log_odds_ratio_up",
                "bootstrap_log_or_low",
                "bootstrap_log_or_high",
            ]
        ],
        left_on="family",
        right_on="fragment_family",
        how="left",
    )
    chembl = chembl.sort_values("mapping_rate", ascending=True)
    chembl.to_csv(DATA / "panel_d_selected_substructure_family_chembl_traceability.csv", index=False)

    # SI context proof from the previous targeted analysis.
    copy_file(
        STORY / "outputs_v1/down_traceability_story_proof_v1/fragment_vs_context_direction_diagnostics.csv",
        DATA / "si_fragment_vs_context_direction_diagnostics.csv",
    )
    copy_file(
        STORY / "outputs_v1/down_traceability_story_proof_v1/family_direction_breadth_metrics.csv",
        DATA / "si_family_direction_breadth_metrics.csv",
    )

    full_chembl_summary = read_json(
        STORY / "outputs_v1/full_chembl_sqlite_audit_v1/sqlite_full_chembl_exact_audit_summary.json"
    )
    moa_summary = read_json(DATA / "panel_a_moa_window_summary.json")
    summary = {
        "figure_version": "v7_fragment_explanation_external_audit",
        "main_claim": "DIRECT-selected transcript windows and chemical substructures show population-level organization and external traceability.",
        "panel_a_transcript_window_moa": {
            "same_moa_selected_mean": moa_summary["same_selected_jaccard_mean"],
            "different_moa_selected_mean": moa_summary["different_selected_jaccard_mean"],
            "same_moa_random_mean": moa_summary["same_random_jaccard_mean"],
            "pair_rows": moa_summary["pair_rows"],
            "usable_moa_classes": moa_summary["usable_moa_classes"],
            "permutation_p": moa_summary["permutation_p_same_minus_different_selected"],
        },
        "panel_c_main_families": MAIN_FAMILIES,
        "full_chembl_exact_audit": full_chembl_summary,
        "notes": [
            "Panel D is traceability, not prediction accuracy or target-mechanism validation.",
            "ChEMBL exact-match audit uses all selected compound-structure rows in the local audit, without per-family max-300 sampling.",
            "Transcript windows are input-level transcript sequence regions, not promoters/enhancers/causal regulatory elements.",
        ],
    }
    write_json(DATA / "figure5_v7_summary.json", summary)
    write_json(
        DATA / "DATA_MANIFEST.json",
        {
            "created_for": "Figure 5 v7 fragment explanation external audit",
            "data_files": sorted(p.name for p in DATA.glob("*")),
            "source_paths": {
                "moa_permutation_null": str(LEGACY / "figure5b_moa_set_v2_label_permutation_null.csv"),
                "moa_summary": str(LEGACY / "figure5b_moa_set_v2_summary.json"),
                "klhl9_cases": str(LEGACY / "figure5_klhl9_glucocorticoid_cases.csv"),
                "fragment_direction": str(LEGACY / "figure5_fragment_direction_enrichment.csv"),
                "fragment_representatives": str(HIGH_CONF_EVENTS),
                "full_chembl_family_audit": str(
                    STORY / "outputs_v1/full_chembl_sqlite_audit_v1/sqlite_selected_family_exact_match_summary.csv"
                ),
            },
        },
    )
    print(f"Wrote Figure 5 v7 data to {DATA}")


if __name__ == "__main__":
    main()
