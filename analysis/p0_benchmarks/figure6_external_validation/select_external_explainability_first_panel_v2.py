#!/usr/bin/env python3
"""Build an explanation-first Figure 6 external panel, v2.

This version intentionally starts from perturbation masking evidence, not from
prediction confidence alone. Main-text cases must pass dual transcript-window
and chemical-fragment selectivity thresholds, have enough replicated model
audits, and preserve compound/gene diversity.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PREFIX = "figure6_external_explainability_first_v2"

# Main-text threshold: this is deliberately stricter than the v1 relaxed panel.
MAIN_STRONG = {
    "gene": 1.50,
    "fragment": 1.20,
    "joint": 1.50,
    "min_models": 5,
    "min_fragment_size": 2.0,
}

EXACT_DE_CORE = {
    "gene": 2.00,
    "fragment": 1.50,
    "joint": 2.00,
    "min_models": 5,
    "min_confidence": 0.75,
    "max_fdr": 0.05,
    "min_abs_logfc": 0.75,
}

STRICT_SUPPORT = {
    "gene": 1.50,
    "fragment": 1.20,
    "joint": 1.20,
    "min_models": 5,
}

SUPPORTIVE = {
    "gene": 1.20,
    "fragment": 1.05,
    "joint": 1.20,
    "min_models": 5,
}

MAIN_TARGET = 6
CORE_TARGET = 4
DIVERSE_REVIEW_TARGET = 5
MAX_MAIN_PER_CHEMICAL = 1
MAX_MAIN_PER_GENE = 1
MAX_MAIN_PER_SOURCE = 2
MAX_BPDE_MAIN = 1


SOURCES = [
    {
        "source_id": "exact_de_gse235681_a549_bpde",
        "evidence_class": "exact_external_de",
        "evidence_strength": 5,
        "masking": "figure6_highlight_masking_summary_by_event_gse235681_a549_bpde.csv",
        "metadata": [
            "figure6_external_de_gse235681_a549_bpde_masking_input.csv",
            "figure6_external_de_gse235681_a549_bpde_direct_merged.csv",
        ],
        "default_cell": "A549",
        "model_audit_scope": "A549 DIRECT folds",
        "external_cell_context": "A549 exact external RNA-seq DE",
        "source_note": "BPDE-treated A549 RNA-seq; strongest cell-matched external DE source.",
        "manual_status_default": "external_de_table_available",
    },
    {
        "source_id": "exact_de_gse26917_mcf7_bap",
        "evidence_class": "exact_external_de",
        "evidence_strength": 5,
        "masking": "figure6_highlight_masking_summary_by_event_gse26917_four_contrasts.csv",
        "metadata": [
            "figure6_external_de_gse26917_mcf7_bap_four_contrasts_masking_input.csv",
            "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv",
        ],
        "default_cell": "MCF7",
        "model_audit_scope": "MCF7 DIRECT folds",
        "external_cell_context": "MCF7 BaP exact external microarray DE",
        "source_note": "MCF7 BaP external DE pilot; no strong dual cases in current masking.",
        "manual_status_default": "external_de_table_available",
    },
    {
        "source_id": "ctd_exact_cell_A375",
        "evidence_class": "ctd_pubmed_exact_cell",
        "evidence_strength": 4,
        "masking": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_A375.csv",
        "metadata": ["figure6_full_ctd_exact_cellline_fullpmid_masking_input_A375.csv"],
        "default_cell": "A375",
        "model_audit_scope": "A375 DIRECT folds",
        "external_cell_context": "PubMed/CTD exact-cell hint: A375",
        "source_note": "CTD direct mRNA with exact-cell PubMed metadata; requires full-text confirmation.",
        "manual_status_default": "needs_manual_fulltext_confirmation",
    },
    {
        "source_id": "ctd_exact_cell_A549",
        "evidence_class": "ctd_pubmed_exact_cell",
        "evidence_strength": 4,
        "masking": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_A549.csv",
        "metadata": ["figure6_full_ctd_exact_cellline_fullpmid_masking_input_A549.csv"],
        "default_cell": "A549",
        "model_audit_scope": "A549 DIRECT folds",
        "external_cell_context": "PubMed/CTD exact-cell hint: A549",
        "source_note": "CTD direct mRNA with exact-cell PubMed metadata; requires full-text confirmation.",
        "manual_status_default": "needs_manual_fulltext_confirmation",
    },
    {
        "source_id": "ctd_exact_cell_HT29",
        "evidence_class": "ctd_pubmed_exact_cell",
        "evidence_strength": 4,
        "masking": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_HT29.csv",
        "metadata": ["figure6_full_ctd_exact_cellline_fullpmid_masking_input_HT29.csv"],
        "default_cell": "HT29",
        "model_audit_scope": "HT29 DIRECT folds",
        "external_cell_context": "PubMed/CTD exact-cell hint: HT29",
        "source_note": "CTD direct mRNA with exact-cell PubMed metadata; requires full-text confirmation.",
        "manual_status_default": "needs_manual_fulltext_confirmation",
    },
    {
        "source_id": "ctd_exact_cell_MCF7",
        "evidence_class": "ctd_pubmed_exact_cell",
        "evidence_strength": 4,
        "masking": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_MCF7.csv",
        "metadata": ["figure6_full_ctd_exact_cellline_fullpmid_masking_input_MCF7.csv"],
        "default_cell": "MCF7",
        "model_audit_scope": "MCF7 DIRECT folds",
        "external_cell_context": "PubMed/CTD exact-cell hint: MCF7",
        "source_note": "CTD direct mRNA with exact-cell PubMed metadata; requires full-text confirmation.",
        "manual_status_default": "needs_manual_fulltext_confirmation",
    },
    {
        "source_id": "ctd_highconf_exact_cell",
        "evidence_class": "ctd_pubmed_exact_cell",
        "evidence_strength": 3,
        "masking": "figure6_highlight_masking_summary_by_event_exact_cellline_highconf.csv",
        "metadata": ["figure6_full_ctd_exact_cellline_highconf_masking_input.csv"],
        "default_cell": "",
        "model_audit_scope": "cell-specific DIRECT folds where available",
        "external_cell_context": "CTD/PubMed exact-cell high-confidence subset",
        "source_note": "Older exact-cell high-confidence masking subset; keep as reserve.",
        "manual_status_default": "needs_manual_fulltext_confirmation",
    },
    {
        "source_id": "full_ctd_strong_top40",
        "evidence_class": "ctd_ranked_direct_mrna",
        "evidence_strength": 3,
        "masking": "figure6_highlight_masking_summary_by_event_full_ctd_strong_top40.csv",
        "metadata": ["figure6_full_ctd_strong_case_masking_input_top40.csv"],
        "default_cell": "A375/A549/HT29/MCF7",
        "model_audit_scope": "20 DIRECT cell-fold audits across four model cells",
        "external_cell_context": "CTD direct mRNA evidence; not cell-line-specific unless manually confirmed",
        "source_note": "Full CTD ranked direct mRNA screen; useful for diverse strong explanation cases.",
        "manual_status_default": "needs_literature_context_review",
    },
    {
        "source_id": "dual_screen_matched_conf075_cons090",
        "evidence_class": "ctd_ranked_direct_mrna",
        "evidence_strength": 3,
        "masking": "figure6_highlight_masking_summary_by_event_dual_screen_matched_conf075_cons090.csv",
        "metadata": ["figure6_external_dual_screen_candidates_matched_conf075_cons090.csv"],
        "default_cell": "A375/A549/HT29/MCF7",
        "model_audit_scope": "20 DIRECT cell-fold audits across four model cells",
        "external_cell_context": "CTD direct single-chemical mRNA evidence; not cell-line-specific unless manually confirmed",
        "source_note": "Direction-matched dual screen; use for diverse explanation-rich reserves/main candidates.",
        "manual_status_default": "needs_literature_context_review",
    },
    {
        "source_id": "dual_screen_matched_conf075_cons090_ckpt3",
        "evidence_class": "ctd_ranked_direct_mrna_low_replication",
        "evidence_strength": 1,
        "masking": "figure6_highlight_masking_summary_by_event_dual_screen_matched_conf075_cons090_ckpt3.csv",
        "metadata": ["figure6_external_dual_screen_candidates_matched_conf075_cons090.csv"],
        "default_cell": "A375/A549/HT29/MCF7",
        "model_audit_scope": "3-checkpoint audit only",
        "external_cell_context": "CTD direct single-chemical mRNA evidence; low-replication masking audit",
        "source_note": "Low-replication audit; do not use as main text unless rerun with full folds.",
        "manual_status_default": "needs_full_masking_rerun",
    },
    {
        "source_id": "v3_external_new",
        "evidence_class": "legacy_environmental_panel",
        "evidence_strength": 2,
        "masking": "figure6_highlight_masking_summary_by_event_v3_external_new.csv",
        "metadata": ["figure6_environmental_highlight_events_v3_external_new.csv"],
        "default_cell": "A375/A549/HT29/MCF7",
        "model_audit_scope": "20 DIRECT cell-fold audits across four model cells",
        "external_cell_context": "legacy Figure 6 environmental panel",
        "source_note": "Legacy environmental panel; useful only if masking is strong.",
        "manual_status_default": "legacy_panel_review_needed",
    },
]


OUTPUT_COLUMNS = [
    "review_row_id",
    "explainability_rank",
    "main_case_order",
    "review_candidate_order",
    "figure6_use",
    "panel_tier",
    "evidence_class",
    "source_id",
    "ChemicalName",
    "cell",
    "external_cell_context",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
    "predicted_direction_resolved",
    "direction_matched_resolved",
    "n_models",
    "model_audit_scope",
    "mean_confidence",
    "prediction_consistency",
    "direction_match_rate",
    "gene_selectivity_ratio",
    "fragment_selectivity_ratio",
    "joint_selectivity_ratio",
    "selected_fragment_size_mean",
    "selected_gene_start_mean",
    "selected_gene_end_mean",
    "explainability_score",
    "gene_selected_abs_drop_mean",
    "gene_random_abs_drop_mean",
    "fragment_selected_abs_drop_mean",
    "fragment_random_abs_drop_mean",
    "joint_selected_abs_drop_mean",
    "joint_random_abs_drop_mean",
    "event_id",
    "case_no",
    "dataset_id",
    "source_accession",
    "source_pmid",
    "PubMedIDs",
    "direct_exact_cell_pmids",
    "exact_cell_pmids",
    "pubmed_urls",
    "doi_list",
    "doi_urls",
    "exact_cell_titles",
    "example_interactions",
    "example_actions",
    "assay_type",
    "de_method",
    "contrast",
    "logFC",
    "FDR",
    "smiles",
    "standard_inchikey",
    "structure_qc_flag",
    "structure_review_status",
    "manual_validation_status",
    "manual_review_required",
    "manual_fulltext_direction_confirmed",
    "manual_cell_line_confirmed",
    "manual_single_compound_confirmed",
    "manual_structure_confirmed",
    "manual_reviewer_notes",
    "main_case_reason",
    "source_note",
]


def read_csv(name: str) -> pd.DataFrame:
    path = HERE / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def clean_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    try:
        f = float(text)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except Exception:
        pass
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def to_num(series: pd.Series | Any) -> pd.Series:
    if isinstance(series, pd.Series):
        return pd.to_numeric(series, errors="coerce")
    return pd.Series(dtype=float)


def first_present(row: pd.Series, columns: list[str], default: Any = "") -> Any:
    for col in columns:
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            return row[col]
    return default


def pmid_urls(value: Any) -> str:
    if pd.isna(value):
        return ""
    pmids = re.findall(r"\b\d{5,9}\b", str(value))
    return "|".join(f"https://pubmed.ncbi.nlm.nih.gov/{p}/" for p in sorted(set(pmids), key=int))


def doi_urls(value: Any) -> str:
    if pd.isna(value):
        return ""
    out = []
    for raw in re.split(r"[|;,]", str(value)):
        token = raw.strip()
        if not token or token.lower() == "nan":
            continue
        out.append(token if token.startswith("http") else f"https://doi.org/{token}")
    return "|".join(out)


def value_counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.astype(str).value_counts(dropna=False).items()}


def coalesce_columns(df: pd.DataFrame, base: str) -> None:
    candidates = [base, f"{base}_meta"]
    if base not in df.columns:
        df[base] = np.nan
    for col in candidates[1:]:
        if col in df.columns:
            df[base] = df[base].where(df[base].notna() & df[base].astype(str).str.len().gt(0), df[col])
            df.drop(columns=[col], inplace=True)


def load_metadata(names: list[str]) -> pd.DataFrame:
    frames = []
    for name in names:
        meta = read_csv(name)
        if meta.empty:
            continue
        meta = meta.copy()
        if "event_id" in meta.columns:
            meta["event_id_key"] = meta["event_id"].map(clean_id)
        if "case_no" in meta.columns:
            meta["case_no_key"] = meta["case_no"].map(clean_id)
        frames.append(meta)
    if not frames:
        return pd.DataFrame()
    meta = pd.concat(frames, ignore_index=True, sort=False)
    keep = [
        "event_id_key",
        "case_no_key",
        "event_id",
        "case_no",
        "dataset_id",
        "input_cell_line",
        "literature_cell",
        "cell",
        "cell_line",
        "ChemicalName",
        "ChemicalID_std",
        "CasRN",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction",
        "predicted_direction_majority",
        "majority_vote_direction",
        "aggregate_match_status",
        "majority_vote_match_status",
        "cell_prediction_match_status",
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "chemical_cold_checkpoint_fraction",
        "external_new_chemical",
        "n_prediction_folds",
        "n_fold_predictions",
        "n_models",
        "n_cells",
        "source_accession",
        "source_pmid",
        "PubMedIDs",
        "direct_exact_cell_pmids",
        "exact_cell_pmids",
        "n_exact_cell_pmids",
        "exact_cell_titles",
        "doi_list",
        "example_interactions",
        "example_actions",
        "Interaction",
        "InteractionActions",
        "assay_type",
        "de_method",
        "contrast",
        "logFC",
        "FDR",
        "smiles",
        "standard_inchikey",
        "structure_qc_flag",
        "structure_review_status",
        "manual_validation_status",
    ]
    keep = [c for c in keep if c in meta.columns]
    meta = meta[keep].copy()
    if "event_id_key" in meta.columns:
        meta = meta.sort_values([c for c in ["event_id_key", "case_no_key"] if c in meta.columns]).drop_duplicates("event_id_key", keep="first")
    return meta


def merge_metadata(mask: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = mask.copy()
    out["event_id_key"] = out["event_id"].map(clean_id)
    if "case_no" in out.columns:
        out["case_no_key"] = out["case_no"].map(clean_id)

    meta = load_metadata(cfg.get("metadata", []))
    if not meta.empty and "event_id_key" in meta.columns:
        out = out.merge(
            meta,
            on="event_id_key",
            how="left",
            suffixes=("", "_meta"),
        )
        for col in [
            "event_id",
            "case_no",
            "dataset_id",
            "input_cell_line",
            "literature_cell",
            "cell",
            "cell_line",
            "ChemicalName",
            "ChemicalID_std",
            "CasRN",
            "GeneSymbol",
            "GeneID_std",
            "external_direction",
            "predicted_direction",
            "predicted_direction_majority",
            "majority_vote_direction",
            "aggregate_match_status",
            "majority_vote_match_status",
            "cell_prediction_match_status",
            "mean_confidence",
            "prediction_consistency",
            "direction_match_rate",
            "chemical_cold_checkpoint_fraction",
            "external_new_chemical",
            "n_prediction_folds",
            "n_fold_predictions",
            "n_models",
            "n_cells",
            "source_accession",
            "source_pmid",
            "PubMedIDs",
            "direct_exact_cell_pmids",
            "exact_cell_pmids",
            "n_exact_cell_pmids",
            "exact_cell_titles",
            "doi_list",
            "example_interactions",
            "example_actions",
            "Interaction",
            "InteractionActions",
            "assay_type",
            "de_method",
            "contrast",
            "logFC",
            "FDR",
            "smiles",
            "standard_inchikey",
            "structure_qc_flag",
            "structure_review_status",
            "manual_validation_status",
        ]:
            coalesce_columns(out, col)

    if "cell" not in out.columns:
        out["cell"] = ""
    out["cell"] = out["cell"].where(out["cell"].notna() & out["cell"].astype(str).str.len().gt(0), cfg.get("default_cell", ""))
    out["source_id"] = cfg["source_id"]
    out["evidence_class"] = cfg["evidence_class"]
    out["evidence_strength"] = int(cfg["evidence_strength"])
    out["model_audit_scope"] = cfg["model_audit_scope"]
    out["external_cell_context"] = cfg["external_cell_context"]
    out["source_note"] = cfg["source_note"]
    if "manual_validation_status" not in out.columns:
        out["manual_validation_status"] = cfg["manual_status_default"]
    out["manual_validation_status"] = out["manual_validation_status"].where(
        out["manual_validation_status"].notna() & out["manual_validation_status"].astype(str).str.len().gt(0),
        cfg["manual_status_default"],
    )
    if "Interaction" in out.columns and "example_interactions" not in out.columns:
        out["example_interactions"] = out["Interaction"]
    if "InteractionActions" in out.columns and "example_actions" not in out.columns:
        out["example_actions"] = out["InteractionActions"]
    return out


def load_all_masking() -> pd.DataFrame:
    frames = []
    for cfg in SOURCES:
        mask = read_csv(cfg["masking"])
        if mask.empty or "event_id" not in mask.columns:
            continue
        frames.append(merge_metadata(mask, cfg))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    for col in [
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "selected_fragment_size_mean",
        "selected_gene_start_mean",
        "selected_gene_end_mean",
        "gene_selected_abs_drop_mean",
        "gene_random_abs_drop_mean",
        "fragment_selected_abs_drop_mean",
        "fragment_random_abs_drop_mean",
        "joint_selected_abs_drop_mean",
        "joint_random_abs_drop_mean",
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "n_models",
        "logFC",
        "FDR",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def score_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["predicted_direction_majority", "majority_vote_direction", "predicted_direction"]:
        if col not in out.columns:
            out[col] = ""
    out["predicted_direction_resolved"] = out.apply(
        lambda r: first_present(r, ["predicted_direction_majority", "majority_vote_direction", "predicted_direction"], ""),
        axis=1,
    )
    for col in ["aggregate_match_status", "majority_vote_match_status", "cell_prediction_match_status"]:
        if col not in out.columns:
            out[col] = ""
    out["direction_matched_resolved"] = (
        out["aggregate_match_status"].astype(str).str.lower().eq("direction_matched")
        | out["majority_vote_match_status"].astype(str).str.lower().eq("direction_matched")
        | out["cell_prediction_match_status"].astype(str).str.lower().eq("direction_matched")
        | out["predicted_direction_resolved"].astype(str).str.lower().eq(out["external_direction"].astype(str).str.lower())
    )

    out["strong_main_threshold"] = (
        out["direction_matched_resolved"]
        & out["n_models"].ge(MAIN_STRONG["min_models"])
        & out["gene_selectivity_ratio"].ge(MAIN_STRONG["gene"])
        & out["fragment_selectivity_ratio"].ge(MAIN_STRONG["fragment"])
        & out["joint_selectivity_ratio"].ge(MAIN_STRONG["joint"])
    )
    out["nontrivial_fragment"] = out["selected_fragment_size_mean"].fillna(0).ge(MAIN_STRONG["min_fragment_size"])
    out["main_ready"] = out["strong_main_threshold"] & out["nontrivial_fragment"]
    out["strict_support_threshold"] = (
        out["direction_matched_resolved"]
        & out["n_models"].ge(STRICT_SUPPORT["min_models"])
        & out["gene_selectivity_ratio"].ge(STRICT_SUPPORT["gene"])
        & out["fragment_selectivity_ratio"].ge(STRICT_SUPPORT["fragment"])
        & out["joint_selectivity_ratio"].ge(STRICT_SUPPORT["joint"])
    )
    out["supportive_threshold"] = (
        out["direction_matched_resolved"]
        & out["n_models"].ge(SUPPORTIVE["min_models"])
        & out["gene_selectivity_ratio"].ge(SUPPORTIVE["gene"])
        & out["fragment_selectivity_ratio"].ge(SUPPORTIVE["fragment"])
        & out["joint_selectivity_ratio"].ge(SUPPORTIVE["joint"])
    )
    out["low_replication_strong"] = (
        out["direction_matched_resolved"]
        & out["n_models"].lt(MAIN_STRONG["min_models"])
        & out["gene_selectivity_ratio"].ge(MAIN_STRONG["gene"])
        & out["fragment_selectivity_ratio"].ge(MAIN_STRONG["fragment"])
        & out["joint_selectivity_ratio"].ge(MAIN_STRONG["joint"])
    )
    out["panel_tier"] = np.select(
        [
            out["main_ready"],
            out["strong_main_threshold"] & ~out["nontrivial_fragment"],
            out["strict_support_threshold"],
            out["supportive_threshold"],
            out["low_replication_strong"],
        ],
        [
            "main_ready_strong_dual",
            "strong_but_trivial_fragment",
            "strict_dual_support",
            "supportive_dual",
            "low_replication_strong",
        ],
        default="weak_or_not_dual_explainable",
    )

    def log_ratio(value: Any) -> float:
        try:
            x = float(value)
        except Exception:
            return 0.0
        if not np.isfinite(x) or x <= 0:
            return 0.0
        return math.log2(min(x, 10.0))

    n_models_bonus = np.log1p(out["n_models"].fillna(0)).clip(upper=math.log1p(20)) / math.log1p(20)
    out["explainability_score"] = (
        0.34 * out["gene_selectivity_ratio"].map(log_ratio)
        + 0.33 * out["fragment_selectivity_ratio"].map(log_ratio)
        + 0.33 * out["joint_selectivity_ratio"].map(log_ratio)
        + 0.10 * n_models_bonus
        + 0.04 * out["mean_confidence"].fillna(0)
        + 0.04 * out["evidence_strength"].fillna(0)
        + 0.10 * out["main_ready"].astype(float)
        - 0.20 * (~out["nontrivial_fragment"]).astype(float)
    )
    return out


def deduplicate(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    out["bio_event_key"] = (
        out["ChemicalName"].astype(str)
        + "::"
        + out["cell"].astype(str)
        + "::"
        + out["GeneSymbol"].astype(str)
        + "::"
        + out["external_direction"].astype(str)
    )
    out["tier_order"] = out["panel_tier"].map(
        {
            "main_ready_strong_dual": 0,
            "strong_but_trivial_fragment": 1,
            "strict_dual_support": 2,
            "supportive_dual": 3,
            "low_replication_strong": 4,
            "weak_or_not_dual_explainable": 5,
        }
    )
    out = (
        out.sort_values(
            ["tier_order", "explainability_score", "evidence_strength", "n_models"],
            ascending=[True, False, False, False],
            kind="mergesort",
        )
        .drop_duplicates("bio_event_key", keep="first")
        .reset_index(drop=True)
    )
    out.insert(0, "explainability_rank", range(1, len(out) + 1))
    return out


def main_case_reason(row: pd.Series) -> str:
    bits = [
        "direction matched",
        f"gene {float(row['gene_selectivity_ratio']):.2f}x",
        f"fragment {float(row['fragment_selectivity_ratio']):.2f}x",
        f"joint {float(row['joint_selectivity_ratio']):.2f}x",
        f"n_models {int(row['n_models'])}",
    ]
    if str(row["evidence_class"]) == "exact_external_de":
        bits.append("cell-matched external DE")
    elif str(row["evidence_class"]) == "ctd_pubmed_exact_cell":
        bits.append("exact-cell CTD/PubMed; manual full text required")
    else:
        bits.append("CTD direct mRNA screen; literature-context review required")
    return "; ".join(bits)


def select_core_main_cases(panel: pd.DataFrame) -> pd.DataFrame:
    """Select the paper-safe core: exact external DE plus very strong masking."""
    eligible = panel[
        panel["main_ready"]
        & panel["evidence_class"].eq("exact_external_de")
        & panel["gene_selectivity_ratio"].ge(EXACT_DE_CORE["gene"])
        & panel["fragment_selectivity_ratio"].ge(EXACT_DE_CORE["fragment"])
        & panel["joint_selectivity_ratio"].ge(EXACT_DE_CORE["joint"])
        & panel["n_models"].ge(EXACT_DE_CORE["min_models"])
        & panel["mean_confidence"].ge(EXACT_DE_CORE["min_confidence"])
        & panel["FDR"].ge(0).fillna(False)
        & panel["FDR"].le(EXACT_DE_CORE["max_fdr"])
        & panel["logFC"].abs().ge(EXACT_DE_CORE["min_abs_logfc"])
    ].copy()
    eligible = eligible.sort_values(
        ["explainability_score", "gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio"],
        ascending=[False, False, False, False],
        kind="mergesort",
    ).head(CORE_TARGET)
    eligible.insert(1, "main_case_order", range(1, len(eligible) + 1))
    eligible["figure6_use"] = "main_core_exact_de"
    eligible["main_case_reason"] = eligible.apply(main_case_reason, axis=1)
    return eligible


def select_diverse_review_candidates(panel: pd.DataFrame, core_cases: pd.DataFrame) -> pd.DataFrame:
    """Select diverse strong cases that need manual literature confirmation."""
    core_keys = set(core_cases["bio_event_key"].astype(str)) if not core_cases.empty else set()
    eligible = panel[
        panel["main_ready"]
        & ~panel["bio_event_key"].astype(str).isin(core_keys)
        & ~panel["evidence_class"].eq("exact_external_de")
        & ~panel["evidence_class"].astype(str).str.contains("low_replication", na=False)
    ].copy()
    eligible = eligible.sort_values(
        ["explainability_score", "evidence_strength", "n_models", "mean_confidence"],
        ascending=[False, False, False, False],
        kind="mergesort",
    )
    selected_idx: list[int] = []
    chem_counts: Counter[str] = Counter()
    gene_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for idx, row in eligible.iterrows():
        chem = str(row["ChemicalName"])
        gene = str(row["GeneSymbol"])
        source = str(row["source_id"])
        if chem_counts[chem] >= MAX_MAIN_PER_CHEMICAL:
            continue
        if gene_counts[gene] >= MAX_MAIN_PER_GENE:
            continue
        if source_counts[source] >= MAX_MAIN_PER_SOURCE:
            continue
        selected_idx.append(idx)
        chem_counts[chem] += 1
        gene_counts[gene] += 1
        source_counts[source] += 1
        if len(selected_idx) >= DIVERSE_REVIEW_TARGET:
            break
    selected = panel.loc[selected_idx].copy()
    selected.insert(1, "review_candidate_order", range(1, len(selected) + 1))
    selected["figure6_use"] = "diverse_candidate_after_review"
    selected["main_case_reason"] = selected.apply(main_case_reason, axis=1)
    return selected


def select_main_cases(panel: pd.DataFrame) -> pd.DataFrame:
    """Deprecated wrapper kept for compatibility; returns exact-DE core only."""
    return select_core_main_cases(panel)


def select_diversity_first_main_cases(panel: pd.DataFrame) -> pd.DataFrame:
    """Old diversity-first selector retained only for audit comparison."""
    eligible = panel[panel["main_ready"]].copy()
    eligible = eligible.sort_values(
        ["explainability_score", "evidence_strength", "n_models", "mean_confidence"],
        ascending=[False, False, False, False],
        kind="mergesort",
    )
    selected_idx: list[int] = []
    chem_counts: Counter[str] = Counter()
    gene_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    bpde_count = 0

    # First pass: strict diversity. This is the paper-facing main set.
    for idx, row in eligible.iterrows():
        chem = str(row["ChemicalName"])
        gene = str(row["GeneSymbol"])
        source = str(row["source_id"])
        if "BPDE" in chem and bpde_count >= MAX_BPDE_MAIN:
            continue
        if chem_counts[chem] >= MAX_MAIN_PER_CHEMICAL:
            continue
        if gene_counts[gene] >= MAX_MAIN_PER_GENE:
            continue
        if source_counts[source] >= MAX_MAIN_PER_SOURCE:
            continue
        selected_idx.append(idx)
        chem_counts[chem] += 1
        gene_counts[gene] += 1
        source_counts[source] += 1
        if "BPDE" in chem:
            bpde_count += 1
        if len(selected_idx) >= MAIN_TARGET:
            break

    selected = panel.loc[selected_idx].copy()
    selected.insert(1, "main_case_order", range(1, len(selected) + 1))
    selected["figure6_use"] = "main_candidate"
    selected["main_case_reason"] = selected.apply(main_case_reason, axis=1)
    return selected


def assign_use(panel: pd.DataFrame, core_cases: pd.DataFrame, review_candidates: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    core_keys = set(core_cases["bio_event_key"].astype(str)) if not core_cases.empty else set()
    review_keys = set(review_candidates["bio_event_key"].astype(str)) if not review_candidates.empty else set()
    out["figure6_use"] = np.select(
        [
            out["bio_event_key"].astype(str).isin(core_keys),
            out["bio_event_key"].astype(str).isin(review_keys),
            out["evidence_class"].eq("exact_external_de") & out["main_ready"],
            out["main_ready"],
            out["strict_support_threshold"],
            out["supportive_threshold"],
            out["low_replication_strong"],
        ],
        [
            "main_core_exact_de",
            "diverse_candidate_after_review",
            "si_exact_de_reserve",
            "main_reserve_or_si",
            "si_strict_support",
            "si_supportive",
            "rerun_full_masking_before_use",
        ],
        default="do_not_use_as_explanation_case",
    )
    if "main_case_order" not in out.columns:
        out["main_case_order"] = np.nan
    order_map = dict(zip(core_cases["bio_event_key"].astype(str), core_cases["main_case_order"])) if not core_cases.empty else {}
    out["main_case_order"] = out["bio_event_key"].astype(str).map(order_map)
    out["review_candidate_order"] = np.nan
    review_order_map = (
        dict(zip(review_candidates["bio_event_key"].astype(str), review_candidates["review_candidate_order"]))
        if not review_candidates.empty
        else {}
    )
    out["review_candidate_order"] = out["bio_event_key"].astype(str).map(review_order_map)
    out["manual_review_required"] = out["figure6_use"].isin(
        [
            "main_core_exact_de",
            "diverse_candidate_after_review",
            "main_reserve_or_si",
            "si_exact_de_reserve",
            "si_strict_support",
            "si_supportive",
        ]
    )
    out["main_case_reason"] = ""
    reason = {}
    if not core_cases.empty:
        reason.update(dict(zip(core_cases["bio_event_key"].astype(str), core_cases["main_case_reason"])))
    if not review_candidates.empty:
        reason.update(dict(zip(review_candidates["bio_event_key"].astype(str), review_candidates["main_case_reason"])))
    out.loc[out["bio_event_key"].astype(str).isin(reason), "main_case_reason"] = out["bio_event_key"].map(reason)
    return out


def build_masking_queue(strong_panel: pd.DataFrame) -> pd.DataFrame:
    """Queue high-quality exact-cell candidates that still lack masking."""
    candidates = read_csv("figure6_external_key_chemical_panel_v1.csv")
    if candidates.empty:
        return pd.DataFrame()
    audited_keys = set(strong_panel["bio_event_key"].astype(str))
    cand = candidates.copy()
    cand["bio_event_key"] = (
        cand["ChemicalName"].astype(str)
        + "::"
        + cand["cell"].astype(str)
        + "::"
        + cand["GeneSymbol"].astype(str)
        + "::"
        + cand["external_direction"].astype(str)
    )
    cand = cand[~cand["bio_event_key"].isin(audited_keys)].copy()
    for col in ["mean_confidence", "chemical_cold_checkpoint_fraction", "n_direct_exact_cell_pmids"]:
        if col in cand.columns:
            cand[col] = pd.to_numeric(cand[col], errors="coerce")
    cand["masking_priority_score"] = (
        cand["mean_confidence"].fillna(0)
        + 0.15 * cand["chemical_cold_checkpoint_fraction"].fillna(0)
        + 0.03 * cand["n_direct_exact_cell_pmids"].fillna(0).clip(upper=5)
    )
    cand = cand.sort_values(
        ["masking_priority_score", "ChemicalName", "GeneSymbol"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    selected = []
    chem_counts: Counter[str] = Counter()
    gene_counts: Counter[str] = Counter()
    for idx, row in cand.iterrows():
        chem = str(row["ChemicalName"])
        gene = str(row["GeneSymbol"])
        if chem_counts[chem] >= 2:
            continue
        if gene_counts[gene] >= 3:
            continue
        selected.append(idx)
        chem_counts[chem] += 1
        gene_counts[gene] += 1
        if len(selected) >= 80:
            break
    out = cand.loc[selected].copy()
    out.insert(0, "masking_queue_rank", range(1, len(out) + 1))
    keep = [
        "masking_queue_rank",
        "ChemicalName",
        "cell",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "mean_confidence",
        "chemical_cold_checkpoint_fraction",
        "direct_exact_cell_pmids",
        "exact_cell_titles",
        "smiles",
        "standard_inchikey",
        "masking_priority_score",
        "manual_validation_status",
        "old_event_id",
        "bio_event_key",
    ]
    return out[[c for c in keep if c in out.columns]]


def clean_for_output(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in OUTPUT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out["pubmed_urls"] = out.apply(
        lambda r: pmid_urls(first_present(r, ["direct_exact_cell_pmids", "exact_cell_pmids", "PubMedIDs", "source_pmid"], "")),
        axis=1,
    )
    out["doi_urls"] = out["doi_list"].map(doi_urls) if "doi_list" in out.columns else ""
    return out[OUTPUT_COLUMNS]


def build_manual_review_template(main_cases: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    review = panel[
        panel["figure6_use"].isin(
            [
                "main_core_exact_de",
                "diverse_candidate_after_review",
                "main_reserve_or_si",
                "si_exact_de_reserve",
                "si_strict_support",
            ]
        )
    ].copy()
    review = review.sort_values(
        ["figure6_use", "explainability_rank"],
        ascending=[True, True],
        kind="mergesort",
    )
    review.insert(0, "review_row_id", range(1, len(review) + 1))
    review["manual_fulltext_direction_confirmed"] = ""
    review["manual_cell_line_confirmed"] = ""
    review["manual_single_compound_confirmed"] = ""
    review["manual_structure_confirmed"] = ""
    review["manual_reviewer_notes"] = ""
    keep = [
        "review_row_id",
        "figure6_use",
        "main_case_order",
        "review_candidate_order",
        "ChemicalName",
        "cell",
        "external_cell_context",
        "GeneSymbol",
        "external_direction",
        "evidence_class",
        "n_models",
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "selected_fragment_size_mean",
        "mean_confidence",
        "PubMedIDs",
        "direct_exact_cell_pmids",
        "exact_cell_pmids",
        "pubmed_urls",
        "exact_cell_titles",
        "example_interactions",
        "example_actions",
        "smiles",
        "standard_inchikey",
        "manual_fulltext_direction_confirmed",
        "manual_cell_line_confirmed",
        "manual_single_compound_confirmed",
        "manual_structure_confirmed",
        "manual_reviewer_notes",
    ]
    return clean_for_output(review)[[c for c in keep if c in clean_for_output(review).columns] + [
        c
        for c in [
            "manual_fulltext_direction_confirmed",
            "manual_cell_line_confirmed",
            "manual_single_compound_confirmed",
            "manual_structure_confirmed",
            "manual_reviewer_notes",
        ]
        if c not in keep
    ]]


def md_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_empty_"
    tmp = df[cols].copy()
    for col in tmp.columns:
        if pd.api.types.is_numeric_dtype(tmp[col]):
            tmp[col] = tmp[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.3f}")
        else:
            tmp[col] = tmp[col].map(lambda x: "" if pd.isna(x) else str(x))
    lines = [
        "| " + " | ".join(tmp.columns) + " |",
        "| " + " | ".join(["---"] * len(tmp.columns)) + " |",
    ]
    for row in tmp.itertuples(index=False):
        lines.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
    return "\n".join(lines)


def write_report(panel: pd.DataFrame, main_cases: pd.DataFrame, queue: pd.DataFrame, summary: dict[str, Any]) -> None:
    review_cases = panel[panel["figure6_use"].eq("diverse_candidate_after_review")].copy()
    report = [
        "# Figure 6 explanation-first external panel v2",
        "",
        "## 核心结论",
        "",
        (
            "这版不再把高置信度当正文主筛选条件。最稳的正文核心只用 exact external DE："
            "direction matched、FDR <= 0.05、|logFC| >= 0.75、mean confidence >= 0.75、"
            "gene window selectivity >= 2.0、fragment selectivity >= 1.5、joint selectivity >= 2.0。"
        ),
        "",
        (
            f"合并已有 masking 审计 {summary['masking_audited_rows_loaded']} 条；"
            f"direction matched {summary['direction_matched_rows']} 条；"
            f"main-ready 强双边解释 {summary['main_ready_cases']} 条；"
            f"可直接作为正文核心的 exact-DE 强解释案例 {summary['main_core_exact_de_cases']} 条；"
            f"人工核对后可考虑进正文的多样性候选 {summary['diverse_candidates_after_review']} 条。"
        ),
        "",
        "## 正文核心案例",
        "",
        md_table(
            main_cases,
            [
                "main_case_order",
                "evidence_class",
                "ChemicalName",
                "cell",
                "GeneSymbol",
                "external_direction",
                "n_models",
                "gene_selectivity_ratio",
                "fragment_selectivity_ratio",
                "joint_selectivity_ratio",
                "selected_fragment_size_mean",
                "logFC",
                "FDR",
            ],
        ),
        "",
        "这些案例虽然都来自 BPDE/A549，但这是当前唯一同时满足 cell-matched external DE 与强双边 masking 的证据块。不要为了多样性把未复核 CTD 案例硬写成正文确定结论。",
        "",
        "## 人工核对后可考虑进正文的多样性候选",
        "",
        md_table(
            review_cases,
            [
                "review_candidate_order",
                "evidence_class",
                "ChemicalName",
                "cell",
                "GeneSymbol",
                "external_direction",
                "n_models",
                "gene_selectivity_ratio",
                "fragment_selectivity_ratio",
                "joint_selectivity_ratio",
                "PubMedIDs",
            ],
        ),
        "",
        "## 为什么这些比旧 100 条更适合正文",
        "",
        "- 旧 100 条主要是 DIRECT 高置信 + CTD/PubMed 支持，很多没有 masking，不能证明解释性强。",
        "- v2 正文核心全部有 transcript-window、chemical-fragment、joint 三类遮挡审计，且 selected mask 明显强于 matched random mask。",
        "- 多样性候选单独列出，必须人工全文确认后才允许从候选升级为正文案例。",
        "- 小分子导致 selected fragment size < 2 的强比值案例不进正文主例，只能放 SI 或重审。",
        "",
        "## 可放 SI 的强/支持案例",
        "",
        md_table(
            panel[panel["figure6_use"].isin(["si_exact_de_reserve", "main_reserve_or_si", "si_strict_support", "si_supportive"])].head(20),
            [
                "figure6_use",
                "panel_tier",
                "evidence_class",
                "ChemicalName",
                "cell",
                "GeneSymbol",
                "external_direction",
                "n_models",
                "gene_selectivity_ratio",
                "fragment_selectivity_ratio",
                "joint_selectivity_ratio",
            ],
        ),
        "",
        "## 仍需人工核对",
        "",
        "- CTD/PubMed exact-cell 或 CTD ranked cases 需要逐条查全文/补充表，确认单一化合物、细胞系、方向、时间剂量和基因读数。",
        "- 所有正文候选都需要核对 SMILES/InChIKey，避免画错结构。",
        "- 这不是无偏外部 accuracy；它应表述为 explanation-first external evidence panel。",
        "",
        "## 后续 masking 队列",
        "",
        f"另输出 {len(queue)} 条高质量 exact-cell 候选作为下一轮 masking 队列，目的是继续寻找更多细胞系明确、解释性强的正文或 SI 例子。",
    ]
    (HERE / f"{PREFIX}_strategy_CN.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> None:
    masking = load_all_masking()
    scored = score_rows(masking)
    eligible_panel = scored[
        scored["direction_matched_resolved"]
        & (
            scored["main_ready"]
            | scored["strict_support_threshold"]
            | scored["supportive_threshold"]
            | scored["low_replication_strong"]
        )
    ].copy()
    panel = deduplicate(eligible_panel)
    main_cases = select_core_main_cases(panel)
    review_candidates = select_diverse_review_candidates(panel, main_cases)
    old_diversity_first = select_diversity_first_main_cases(panel)
    panel = assign_use(panel, main_cases, review_candidates)
    queue = build_masking_queue(panel)

    main_out = clean_for_output(main_cases)
    review_out = clean_for_output(review_candidates)
    old_diversity_out = clean_for_output(old_diversity_first)
    panel_out = clean_for_output(panel)
    review_template = build_manual_review_template(main_cases, panel)

    source_counts = panel["source_id"].value_counts(dropna=False).to_dict() if not panel.empty else {}
    summary = {
        "masking_audited_rows_loaded": int(len(masking)),
        "direction_matched_rows": int(scored["direction_matched_resolved"].sum()) if not scored.empty else 0,
        "eligible_explainability_rows": int(len(eligible_panel)),
        "main_ready_cases": int(panel["main_ready"].sum()) if not panel.empty else 0,
        "main_core_exact_de_cases": int(len(main_cases)),
        "diverse_candidates_after_review": int(len(review_candidates)),
        "old_diversity_first_cases_for_audit_only": int(len(old_diversity_first)),
        "strict_support_cases": int(panel["strict_support_threshold"].sum()) if not panel.empty else 0,
        "supportive_cases": int(panel["supportive_threshold"].sum()) if not panel.empty else 0,
        "low_replication_strong_cases": int(panel["low_replication_strong"].sum()) if not panel.empty else 0,
        "main_cases": int(len(main_cases)),
        "figure6_use_counts": value_counts(panel["figure6_use"]) if not panel.empty else {},
        "panel_tier_counts": value_counts(panel["panel_tier"]) if not panel.empty else {},
        "evidence_class_counts": value_counts(panel["evidence_class"]) if not panel.empty else {},
        "source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "main_case_chemicals": main_cases["ChemicalName"].astype(str).tolist() if not main_cases.empty else [],
        "main_case_genes": main_cases["GeneSymbol"].astype(str).tolist() if not main_cases.empty else [],
        "diverse_review_chemicals": review_candidates["ChemicalName"].astype(str).tolist() if not review_candidates.empty else [],
        "diverse_review_genes": review_candidates["GeneSymbol"].astype(str).tolist() if not review_candidates.empty else [],
        "thresholds": {
            "exact_de_core": EXACT_DE_CORE,
            "main_strong": MAIN_STRONG,
            "strict_support": STRICT_SUPPORT,
            "supportive": SUPPORTIVE,
        },
        "claim_boundary": "Explanation-first external evidence panel; not an unbiased external accuracy estimate.",
        "outputs": {
            "main_cases": str(HERE / f"{PREFIX}_main_cases.csv"),
            "diverse_candidates_after_review": str(HERE / f"{PREFIX}_diverse_candidates_after_review.csv"),
            "old_diversity_first_audit_only": str(HERE / f"{PREFIX}_old_diversity_first_audit_only.csv"),
            "panel": str(HERE / f"{PREFIX}_panel.csv"),
            "manual_review_template": str(HERE / f"{PREFIX}_manual_review_template.csv"),
            "masking_queue": str(HERE / f"{PREFIX}_masking_queue.csv"),
            "strategy": str(HERE / f"{PREFIX}_strategy_CN.md"),
        },
    }

    main_out.to_csv(HERE / f"{PREFIX}_main_cases.csv", index=False)
    review_out.to_csv(HERE / f"{PREFIX}_diverse_candidates_after_review.csv", index=False)
    old_diversity_out.to_csv(HERE / f"{PREFIX}_old_diversity_first_audit_only.csv", index=False)
    panel_out.to_csv(HERE / f"{PREFIX}_panel.csv", index=False)
    review_template.to_csv(HERE / f"{PREFIX}_manual_review_template.csv", index=False)
    queue.to_csv(HERE / f"{PREFIX}_masking_queue.csv", index=False)
    with (HERE / f"{PREFIX}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_report(panel_out, main_out, queue, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
