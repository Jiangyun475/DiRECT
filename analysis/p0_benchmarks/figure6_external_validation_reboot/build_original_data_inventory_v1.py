#!/usr/bin/env python3
"""Build a marked inventory of previous Figure 6 external-validation artifacts.

This reboot script does not modify old outputs. It scans the previous Figure 6
directories, records lightweight file metadata, and assigns conservative
paper-use labels so that the external validation can be rebuilt from a clean
state.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OLD_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
QC_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/clean_balanced_external_de_panel"
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"


SOURCE_DIRS = [OLD_DIR, QC_DIR]


def classify_path(path: Path) -> tuple[str, str, str, str]:
    """Return category, current_status, recommended_use, risk_note."""
    name = path.name.lower()
    suffix = path.suffix.lower()

    if suffix in {".png", ".pdf"}:
        return (
            "old_figure_render",
            "deprecated_visual",
            "do_not_use_main_or_si_without_redesign",
            "old visual design mixes weak accuracy, case examples, and unverified structures",
        )
    if suffix in {".py", ".sh"}:
        if "run_environmental_direct_inference" in name:
            return (
                "old_inference_code",
                "replace",
                "use_as_code_reference_only",
                "old clean_candidates rewrites event_id and can break provenance links",
            )
        return (
            "old_code",
            "reference_only",
            "reuse_logic_after_review",
            "script may encode old assumptions; inspect before reuse",
        )
    if suffix == ".md":
        return (
            "old_report_or_plan",
            "reference_only",
            "mine_for_decisions_not_final_claims",
            "reports contain evolving conclusions; final reboot must cite new marked tables",
        )

    if "nonoverlap_random" in name and ("robust_strong" in name or "summary_by_event" in name):
        return (
            "explainability_nonoverlap_audit",
            "retain_with_scope",
            "candidate_main_case_audit_or_si",
            "robust only for a small BPDE/A549 case set; not evidence of broad external accuracy",
        )
    if "dropped_missing_sequence" in name or "downgraded_cases" in name:
        return (
            "explainability_nonoverlap_audit_failure",
            "retain_as_failure_audit",
            "si_failure_or_qc",
            "use to explain why candidates were removed or downgraded",
        )
    if "external_low_auc" in name or "internal_sanity" in name or "auc_flip" in name:
        return (
            "low_auc_diagnostic",
            "retain",
            "methods_or_si_qc",
            "supports diagnosis that low external AUC is source-specific rather than global inference failure",
        )
    if "structure" in name or "inchikey" in name:
        return (
            "structure_qc",
            "retain_but_manual_confirm_required",
            "required_qc_before_any_structure_figure",
            "chemical identity must be locked by InChIKey/PubChem/CTD before drawing",
        )
    if "checkpoint" in name or "training_data_provenance" in name:
        return (
            "checkpoint_or_training_provenance",
            "retain",
            "required_methods_qc",
            "needed to prove cell-specific checkpoints and training input processing",
        )
    if "gse235681" in name and "bpde" in name:
        if "merged" in name or "prediction" in name or "direct" in name:
            return (
                "external_de_prediction_bpde_a549",
                "provisional_recompute_required",
                "candidate_rebuild_source",
                "best current external source, but predictions should be rerun with v2 provenance",
            )
        return (
            "external_de_source_bpde_a549",
            "provisional_keep",
            "candidate_rebuild_source",
            "RNA-seq exact A549/BPDE source; structure stereochemistry still needs manual confirmation",
        )
    if "gse26917" in name or "_bap" in name or "bap_" in name:
        return (
            "external_de_source_bap_mcf7",
            "low_power_or_context_specific",
            "si_candidate_or_manual_case_only",
            "few strong L1000-overlapping events; not enough for main accuracy validation",
        )
    if "gse91395" in name or "_tsa" in name or "tsa_" in name:
        return (
            "external_de_source_tsa_mcf7",
            "suspicious_reprocess_required",
            "do_not_use_as_success_until_reprocessed",
            "pilot TempO-Seq processing disagrees with L1000 overlap and may have contrast/platform mismatch",
        )
    if "clean_balanced_external_de" in name:
        return (
            "clean_balanced_external_panel_attempt",
            "failed_panel",
            "si_failure_audit_only",
            "balanced panel did not improve accuracy; keep as objective failure diagnosis",
        )
    if "clean_ctd" in name or "full_ctd" in name or "ctd" in name:
        if "auc" in name or "prediction" in name or "predictable" in name:
            return (
                "ctd_prediction_or_auc_attempt",
                "not_valid_as_accuracy_benchmark",
                "si_rank_or_failure_audit_only",
                "CTD/PubMed expression evidence is heterogeneous and often not exact-cell quantitative DE",
            )
        return (
            "ctd_literature_evidence_pool",
            "retain_as_evidence_pool",
            "screening_pool_not_gold_standard",
            "use for literature-supported candidates, not as balanced external accuracy labels",
        )
    if "environmental" in name:
        return (
            "old_environmental_panel",
            "deprecated",
            "do_not_use_main",
            "old Figure 6 environmental story mixed weak labels and pooled checkpoint logic",
        )
    if "key_chemical_panel" in name or "literature_supported" in name:
        return (
            "literature_supported_panel_attempt",
            "manual_review_required",
            "candidate_si_table_after_manual_review",
            "model-first or literature-first panels are biased nominations, not unbiased accuracy tests",
        )
    if "non_l1000" in name or "zero_shot" in name:
        return (
            "non_l1000_exploratory",
            "exploratory_only",
            "si_exploratory_only",
            "outside-L1000 analysis needs separate framing and should not be mixed with main benchmark",
        )
    if "manual" in name or "review" in name:
        return (
            "manual_review_queue",
            "retain_for_human_audit",
            "manual_qc_input",
            "requires blinded/full-text confirmation before being claimed as supported",
        )

    return (
        "uncategorized_old_artifact",
        "review_required",
        "hold_until_reviewed",
        "not assigned by rule; inspect before using",
    )


def count_rows_and_columns(path: Path) -> tuple[int | None, str]:
    if path.suffix.lower() == ".csv":
        try:
            with path.open("r", newline="", errors="replace") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                if path.stat().st_size > 50_000_000:
                    return None, "|".join(header[:60]) + "|ROW_COUNT_SKIPPED_LARGE_FILE"
                n = sum(1 for _ in reader)
            return n, "|".join(header[:60])
        except Exception as exc:  # pragma: no cover - inventory should be fault tolerant
            return None, f"READ_ERROR:{type(exc).__name__}:{exc}"
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(path.read_text(errors="replace"))
            if isinstance(obj, dict):
                return None, "|".join(list(obj.keys())[:60])
            if isinstance(obj, list):
                return len(obj), "json_list"
            return None, type(obj).__name__
        except Exception as exc:  # pragma: no cover
            return None, f"READ_ERROR:{type(exc).__name__}:{exc}"
    return None, ""


def build_inventory() -> pd.DataFrame:
    rows = []
    for base in SOURCE_DIRS:
        for path in sorted(base.glob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            category, status, use, risk = classify_path(path)
            row_count, columns = count_rows_and_columns(path)
            stat = path.stat()
            rows.append(
                {
                    "relative_path": str(rel),
                    "source_dir": str(base.relative_to(ROOT)),
                    "file_name": path.name,
                    "suffix": path.suffix.lower(),
                    "size_bytes": stat.st_size,
                    "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                    "row_count": row_count,
                    "columns_or_json_keys": columns,
                    "artifact_category": category,
                    "current_status": status,
                    "recommended_use": use,
                    "risk_note": risk,
                }
            )
    return pd.DataFrame(rows)


def summarize_by_category(inv: pd.DataFrame) -> pd.DataFrame:
    return (
        inv.groupby(["artifact_category", "current_status", "recommended_use", "risk_note"], dropna=False)
        .agg(n_files=("file_name", "size"), total_size_mb=("size_bytes", lambda s: round(float(s.sum()) / 1e6, 3)))
        .reset_index()
        .sort_values(["artifact_category", "n_files"], ascending=[True, False])
    )


def build_source_decision_table() -> pd.DataFrame:
    rows = [
        {
            "source_or_artifact": "GSE235681 A549 BPDE external DE",
            "data_type": "RNA-seq exact-cell external DE",
            "current_decision": "keep_for_rebuild",
            "main_text_role": "possible focused external DE audit, not broad accuracy benchmark",
            "si_role": "full label/QC/threshold sensitivity",
            "must_fix_before_use": "recompute predictions with v2 provenance; manually lock BPDE stereospecific structure; verify treated/control contrast and DE method",
            "known_result": "strong tier showed modest signal, AUC about 0.65, accuracy about 0.61",
        },
        {
            "source_or_artifact": "GSE26917 MCF7 BaP four contrasts",
            "data_type": "two-color microarray log-ratio contrasts",
            "current_decision": "hold_as_low_power",
            "main_text_role": "not suitable for main accuracy panel unless new stronger events are found",
            "si_role": "manual case or negative/low-power dataset note",
            "must_fix_before_use": "separate contrasts; avoid pooling cell-cycle contexts; verify platform probe mapping",
            "known_result": "too few strong L1000-overlapping events for stable AUC",
        },
        {
            "source_or_artifact": "GSE91395 MCF7 TSA",
            "data_type": "TempO-Seq processed-count pilot DE",
            "current_decision": "reprocess_or_demote",
            "main_text_role": "do not use as success evidence now",
            "si_role": "label-disagreement audit after reprocessing",
            "must_fix_before_use": "redo DE from raw/processed counts with a defined method; verify sample labels; fix TSA stereochemistry/InChIKey",
            "known_result": "direct L1000 overlap external-vs-L1000 agreement about 0.52; DIRECT-vs-L1000 about 0.86",
        },
        {
            "source_or_artifact": "CTD/PubMed full direct mRNA evidence pool",
            "data_type": "literature-derived chemical-gene expression evidence",
            "current_decision": "evidence_pool_only",
            "main_text_role": "screen candidates or support manual examples, not unbiased AUC",
            "si_role": "rank enrichment, support-rate, failure audit",
            "must_fix_before_use": "exact-cell/full-text/manual direction confirmation for any highlighted case",
            "known_result": "heterogeneous cell, dose, time, assay; pooled accuracy was near random",
        },
        {
            "source_or_artifact": "Clean balanced external DE panel v1",
            "data_type": "selected balanced external panel",
            "current_decision": "failed_panel_keep_for_audit",
            "main_text_role": "not a success result",
            "si_role": "objective failure diagnosis",
            "must_fix_before_use": "do not reuse as main validation; use only to motivate rebuild criteria",
            "known_result": "accuracy stayed near 0.5 even after simple logFC/FDR filtering",
        },
        {
            "source_or_artifact": "Non-overlap random explanation audit",
            "data_type": "transcript/fragment/joint masking robustness",
            "current_decision": "retain_with_narrow_scope",
            "main_text_role": "focused explanation audit for robust cases only",
            "si_role": "full random-control details, downgraded and dropped cases",
            "must_fix_before_use": "state that robust cases are selected nominations, not external generalization accuracy",
            "known_result": "4 robust strong cases, all A549/BPDE down-regulation examples",
        },
        {
            "source_or_artifact": "Non-L1000 zero-shot predictions",
            "data_type": "outside-landmark exploratory prediction",
            "current_decision": "separate_exploratory",
            "main_text_role": "avoid mixing with main Figure 6",
            "si_role": "optional exploratory zero-shot transcript-sequence audit",
            "must_fix_before_use": "define evaluation labels independently and avoid claiming benchmark performance",
            "known_result": "candidate exploratory outputs exist but are not validated",
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inventory = build_inventory()
    summary = summarize_by_category(inventory)
    decisions = build_source_decision_table()

    inventory.to_csv(OUT_DIR / "figure6_reboot_original_artifact_inventory_v1.csv", index=False)
    summary.to_csv(OUT_DIR / "figure6_reboot_original_artifact_category_summary_v1.csv", index=False)
    decisions.to_csv(OUT_DIR / "figure6_reboot_source_decision_table_v1.csv", index=False)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dirs": [str(p.relative_to(ROOT)) for p in SOURCE_DIRS],
        "n_files": int(len(inventory)),
        "n_categories": int(inventory["artifact_category"].nunique()),
        "category_counts": inventory["artifact_category"].value_counts().to_dict(),
        "status_counts": inventory["current_status"].value_counts().to_dict(),
        "decision_table_rows": int(len(decisions)),
    }
    (OUT_DIR / "figure6_reboot_original_artifact_inventory_v1_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False)
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
