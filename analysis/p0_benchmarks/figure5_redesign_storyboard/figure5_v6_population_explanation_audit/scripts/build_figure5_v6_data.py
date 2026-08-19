#!/usr/bin/env python3
"""Build self-contained data tables for Figure 5 v6."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
LEGACY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
STORY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
HERE = STORY / "figure5_v6_population_explanation_audit"
DATA = HERE / "data"
DOCS = HERE / "docs"
DATA.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

STRATEGY = "frag_butina_cut050_min20"
DISPLAY_CLUSTERS = ["C37", "C48", "C13", "C80"]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def copy_file(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copyfile(src, dst)


def main() -> None:
    cluster_path = STORY / f"outputs_v1/cluster_strategy_search_v1/{STRATEGY}_clusters.csv"
    clusters = pd.read_csv(cluster_path)
    cluster_display = clusters[clusters["cluster_label"].isin(DISPLAY_CLUSTERS)].copy()
    cluster_display["cluster_label"] = pd.Categorical(
        cluster_display["cluster_label"], categories=DISPLAY_CLUSTERS, ordered=True
    )
    cluster_display = cluster_display.sort_values("cluster_label")
    cluster_display.to_csv(DATA / "panel_c_response_clusters.csv", index=False)

    recommended_path = (
        STORY
        / "outputs_v1/figure5_down_traceability_candidates_v1/figure5_CD_recommended_candidates_v2.csv"
    )
    recommended = pd.read_csv(recommended_path)
    recommended["cluster_label"] = pd.Categorical(
        recommended["cluster_label"], categories=DISPLAY_CLUSTERS, ordered=True
    )
    recommended = recommended.sort_values("cluster_label")

    trace_part1 = pd.read_csv(
        STORY
        / f"outputs_v1/chembl_conditioned_audit_v1/{STRATEGY}_part1_direct_to_chembl_by_cluster.csv"
    )
    trace_part2 = pd.read_csv(
        STORY
        / f"outputs_v1/chembl_conditioned_audit_v1/{STRATEGY}_part2_chembl_conditioned_by_cluster.csv"
    )
    traceability = trace_part1.merge(
        trace_part2[
            [
                "cluster_label",
                "dominant_direction",
                "chembl_exact_structures_in_cluster",
                "chembl_conditioned_structure_share",
                "chembl_exact_structures_in_dominant_family",
                "chembl_exact_structures_in_cluster_dominant_family",
                "chembl_family_structure_capture_rate",
                "chembl_exact_structures_in_family_same_direction",
                "chembl_exact_structures_in_cluster_same_family_same_direction",
                "chembl_family_direction_structure_capture_rate",
                "chembl_subset_log_or_up",
                "chembl_subset_log_or_low",
                "chembl_subset_log_or_high",
            ]
        ],
        on="cluster_label",
        how="left",
    )
    traceability = traceability[traceability["cluster_label"].isin(DISPLAY_CLUSTERS)].copy()
    traceability["cluster_label"] = pd.Categorical(
        traceability["cluster_label"], categories=DISPLAY_CLUSTERS, ordered=True
    )
    traceability = traceability.sort_values("cluster_label")
    panel_d = recommended.merge(
        traceability[
            [
                "cluster_label",
                "direct_event_rows",
                "direct_unique_structures",
                "chembl_exact_structures",
                "direct_to_chembl_structure_rate",
                "chembl_exact_structures_in_family_same_direction",
                "chembl_exact_structures_in_cluster_same_family_same_direction",
                "chembl_family_direction_structure_capture_rate",
                "chembl_subset_log_or_up",
                "chembl_subset_log_or_low",
                "chembl_subset_log_or_high",
            ]
        ],
        on="cluster_label",
        how="left",
        suffixes=("", "_audit"),
    )
    panel_d.to_csv(DATA / "panel_d_two_denominator_traceability.csv", index=False)

    # Transcript-window MOA panel.
    copy_file(
        LEGACY / "figure5b_moa_set_v2_pairwise_region_similarity.csv",
        DATA / "panel_b_moa_pairwise_region_similarity.csv",
    )
    moa_summary = read_json(LEGACY / "figure5b_moa_set_v2_summary.json")
    dump_json(DATA / "panel_b_moa_summary.json", moa_summary)

    # Chemical-side proof/QC tables for SI and provenance.
    copy_file(
        STORY
        / "outputs_v1/selected_fragment_source_traceability_qc_v1/selected_fragment_source_traceability_qc_v1_fragment_table.csv",
        DATA / "si_selected_fragment_source_traceability_qc_fragment_table.csv",
    )
    copy_file(
        STORY
        / "outputs_v1/selected_fragment_source_traceability_qc_v1/selected_fragment_source_traceability_qc_v1_cluster_table.csv",
        DATA / "si_selected_fragment_source_traceability_qc_cluster_table.csv",
    )
    copy_file(
        STORY
        / "outputs_v1/figure5_down_traceability_candidates_v1/down_candidate_by_family_denominator.csv",
        DATA / "si_down_candidate_by_family_denominator.csv",
    )
    copy_file(
        STORY
        / "outputs_v1/figure5_down_traceability_candidates_v1/down_candidate_by_scaffold_denominator.csv",
        DATA / "si_down_candidate_by_scaffold_denominator.csv",
    )
    copy_file(
        STORY
        / "outputs_v1/down_traceability_story_proof_v1/family_direction_breadth_metrics.csv",
        DATA / "si_family_direction_breadth_metrics.csv",
    )
    copy_file(
        STORY
        / "outputs_v1/down_traceability_story_proof_v1/fragment_to_full_compound_dispersion_metrics.csv",
        DATA / "si_fragment_to_full_compound_dispersion_metrics.csv",
    )
    copy_file(
        STORY
        / "outputs_v1/down_traceability_story_proof_v1/fragment_vs_context_direction_diagnostics.csv",
        DATA / "si_fragment_vs_context_direction_diagnostics.csv",
    )

    qc_summary = read_json(
        STORY
        / "outputs_v1/selected_fragment_source_traceability_qc_v1/selected_fragment_source_traceability_qc_v1_summary.json"
    )
    down_summary = read_json(
        STORY
        / "outputs_v1/figure5_down_traceability_candidates_v1/figure5_down_traceability_candidates_v1_summary.json"
    )
    proof_summary = read_json(
        STORY / "outputs_v1/down_traceability_story_proof_v1/down_traceability_story_proof_v1_summary.json"
    )
    full_chembl_summary = read_json(
        STORY / "outputs_v1/full_chembl_sqlite_audit_v1/sqlite_full_chembl_exact_audit_summary.json"
    )
    panel_a = {
        "model_name": "DIRECT",
        "high_confidence_explanation_events": 66975,
        "transcript_lane": {
            "strict_moa_annotated_events": moa_summary["strict_events_after_moa_filter_and_dedup"],
            "usable_moa_classes": moa_summary["usable_moa_classes"],
            "pair_rows": moa_summary["pair_rows"],
        },
        "chemical_lane": {
            "unique_selected_fragments_all": 3031,
            "high_frequency_selected_fragments": int(clusters["n_items"].sum()),
            "fragment_clusters": int(len(clusters)),
            "events_assigned_cluster_labels": int(clusters["n_events"].sum()),
            "main_traceability_eligible_clusters": qc_summary["n_cluster_main_traceability_eligible"],
        },
        "display_clusters": DISPLAY_CLUSTERS,
    }
    dump_json(DATA / "panel_a_framework_summary.json", panel_a)
    dump_json(
        DATA / "figure5_v6_summary.json",
        {
            "strategy": STRATEGY,
            "display_clusters": DISPLAY_CLUSTERS,
            "panel_a": panel_a,
            "panel_b": moa_summary,
            "selected_fragment_qc": qc_summary,
            "down_candidate_optimization": down_summary,
            "down_traceability_story_proof": proof_summary,
            "full_chembl_exact_audit": full_chembl_summary,
        },
    )

    manifest = {
        "created_for": "Figure 5 v6 population-scale explanation organization and traceability audit",
        "data_files": sorted([p.name for p in DATA.glob("*")]),
        "source_strategy": STRATEGY,
        "display_clusters": DISPLAY_CLUSTERS,
        "source_paths": {
            "cluster_strategy": str(cluster_path),
            "recommended_candidates": str(recommended_path),
            "moa_pairwise": str(LEGACY / "figure5b_moa_set_v2_pairwise_region_similarity.csv"),
            "moa_summary": str(LEGACY / "figure5b_moa_set_v2_summary.json"),
        },
    }
    dump_json(DATA / "DATA_MANIFEST.json", manifest)
    print(f"Wrote Figure 5 v6 data to {DATA}")


if __name__ == "__main__":
    main()
