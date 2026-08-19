#!/usr/bin/env python3
"""Select an explanation-first external Figure 6 panel.

This script does not select cases merely because DIRECT is confident. It starts
from events that already have transcript/fragment/joint masking audits and then
keeps cases where selected transcript windows and selected chemical fragments
outperform matched random masks.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT_PREFIX = "figure6_external_explainability_first"

STRICT = {
    "gene": 1.50,
    "fragment": 1.20,
    "joint": 1.20,
}
RELAXED = {
    "gene": 1.20,
    "fragment": 1.05,
    "joint": 1.20,
}


MASKING_SOURCES = [
    {
        "source_id": "exact_de_gse235681_a549_bpde",
        "evidence_class": "exact_de",
        "cell": "A549",
        "path": "figure6_highlight_masking_summary_by_event_gse235681_a549_bpde.csv",
        "metadata": "figure6_external_de_gse235681_a549_bpde_direct_merged.csv",
        "metadata_key": "event_id",
        "note": "A549 BPDE RNA-seq pilot DE with DIRECT masking audit.",
    },
    {
        "source_id": "exact_de_gse26917_mcf7_bap",
        "evidence_class": "exact_de",
        "cell": "MCF7",
        "path": "figure6_highlight_masking_summary_by_event_gse26917_four_contrasts.csv",
        "metadata": "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv",
        "metadata_key": "event_id",
        "note": "MCF7 BaP microarray pilot DE with DIRECT masking audit.",
    },
    {
        "source_id": "ctd_pubmed_fullpmid_A375",
        "evidence_class": "ctd_pubmed_exact_cell",
        "cell": "A375",
        "path": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_A375.csv",
        "metadata": "figure6_clean_model_supported_exact_cell_candidates_v3.csv",
        "metadata_key": "old_event_id",
        "note": "CTD direct mRNA + PubMed exact-cell metadata; needs full-text confirmation.",
    },
    {
        "source_id": "ctd_pubmed_fullpmid_A549",
        "evidence_class": "ctd_pubmed_exact_cell",
        "cell": "A549",
        "path": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_A549.csv",
        "metadata": "figure6_clean_model_supported_exact_cell_candidates_v3.csv",
        "metadata_key": "old_event_id",
        "note": "CTD direct mRNA + PubMed exact-cell metadata; needs full-text confirmation.",
    },
    {
        "source_id": "ctd_pubmed_fullpmid_HT29",
        "evidence_class": "ctd_pubmed_exact_cell",
        "cell": "HT29",
        "path": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_HT29.csv",
        "metadata": "figure6_clean_model_supported_exact_cell_candidates_v3.csv",
        "metadata_key": "old_event_id",
        "note": "CTD direct mRNA + PubMed exact-cell metadata; needs full-text confirmation.",
    },
    {
        "source_id": "ctd_pubmed_fullpmid_MCF7",
        "evidence_class": "ctd_pubmed_exact_cell",
        "cell": "MCF7",
        "path": "figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_MCF7.csv",
        "metadata": "figure6_clean_model_supported_exact_cell_candidates_v3.csv",
        "metadata_key": "old_event_id",
        "note": "CTD direct mRNA + PubMed exact-cell metadata; needs full-text confirmation.",
    },
    {
        "source_id": "ctd_pubmed_exact_cell_highconf",
        "evidence_class": "ctd_pubmed_exact_cell",
        "cell": "",
        "path": "figure6_highlight_masking_summary_by_event_exact_cellline_highconf.csv",
        "metadata": "figure6_clean_model_supported_exact_cell_candidates_v3.csv",
        "metadata_key": "old_event_id",
        "note": "CTD direct mRNA high-confidence exact-cell subset; needs full-text confirmation.",
    },
]


def clean_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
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


def read_csv(name: str) -> pd.DataFrame:
    path = HERE / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def safe_first(row: pd.Series, columns: list[str], default: Any = "") -> Any:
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


def load_metadata_for_source(cfg: dict[str, str]) -> pd.DataFrame:
    meta = read_csv(cfg["metadata"])
    if meta.empty:
        return meta
    key = cfg["metadata_key"]
    if key not in meta.columns:
        return pd.DataFrame()
    meta = meta.copy()
    meta["metadata_event_key"] = meta[key].map(clean_id)
    if cfg["evidence_class"] == "ctd_pubmed_exact_cell" and cfg.get("cell"):
        cell_col = "literature_cell" if "literature_cell" in meta.columns else "cell"
        if cell_col in meta.columns:
            meta = meta[meta[cell_col].astype(str).eq(cfg["cell"])]
    return meta


def load_masking_rows() -> pd.DataFrame:
    frames = []
    for cfg in MASKING_SOURCES:
        path = HERE / cfg["path"]
        if not path.exists():
            continue
        mask = pd.read_csv(path, low_memory=False)
        if mask.empty or "event_id" not in mask.columns:
            continue
        mask = mask.copy()
        mask["masking_source"] = cfg["source_id"]
        mask["evidence_class"] = cfg["evidence_class"]
        if "cell" not in mask.columns or mask["cell"].isna().all():
            mask["cell"] = cfg.get("cell", "")
        else:
            mask["cell"] = mask["cell"].fillna(cfg.get("cell", ""))
        mask["metadata_event_key"] = mask["event_id"].map(clean_id)

        meta = load_metadata_for_source(cfg)
        if not meta.empty:
            keep_cols = [
                "metadata_event_key",
                "dataset_id",
                "input_cell_line",
                "literature_cell",
                "source_accession",
                "source_pmid",
                "source_pmid_std",
                "PubMedIDs",
                "direct_exact_cell_pmids",
                "n_direct_exact_cell_pmids",
                "pub_years",
                "doi_list",
                "exact_cell_titles",
                "assay_type",
                "de_method",
                "contrast",
                "logFC",
                "FDR",
                "mean_prob_up",
                "median_prob_up",
                "mean_confidence",
                "prediction_consistency",
                "direction_match_rate",
                "predicted_direction",
                "predicted_direction_majority",
                "chemical_cold_checkpoint_fraction",
                "external_new_chemical",
                "smiles",
                "standard_inchikey",
                "structure_review_status",
                "manual_validation_status",
                "manual_cell_event_validation_status",
                "cell_prediction_match_status",
            ]
            keep_cols = [c for c in keep_cols if c in meta.columns]
            meta = meta[keep_cols].drop_duplicates("metadata_event_key")
            mask = mask.merge(meta, on="metadata_event_key", how="left", suffixes=("", "_meta"))
            for base_col in ["cell", "literature_cell"]:
                meta_col = f"{base_col}_meta"
                if meta_col in mask.columns:
                    if base_col in mask.columns:
                        mask[base_col] = mask[base_col].where(
                            mask[base_col].astype(str).str.len().gt(0),
                            mask[meta_col],
                        )
                    else:
                        mask[base_col] = mask[meta_col]
        mask["source_note"] = cfg["note"]
        frames.append(mask)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    for col in [
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "gene_selected_abs_drop_mean",
        "gene_random_abs_drop_mean",
        "fragment_selected_abs_drop_mean",
        "fragment_random_abs_drop_mean",
        "joint_selected_abs_drop_mean",
        "joint_random_abs_drop_mean",
        "mean_confidence",
        "chemical_cold_checkpoint_fraction",
        "logFC",
        "FDR",
    ]:
        if col in out.columns:
            out[col] = to_num(out[col])
    return out


def score_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["predicted_direction_resolved"] = out.apply(
        lambda r: safe_first(r, ["predicted_direction_majority", "predicted_direction"], ""),
        axis=1,
    )
    out["direction_matched_resolved"] = (
        out["aggregate_match_status"].astype(str).str.lower().eq("direction_matched")
        | out["cell_prediction_match_status"].astype(str).str.lower().eq("direction_matched")
        | out["predicted_direction_resolved"].astype(str).str.lower().eq(out["external_direction"].astype(str).str.lower())
    )
    out["strict_explainability"] = (
        out["gene_selectivity_ratio"].ge(STRICT["gene"])
        & out["fragment_selectivity_ratio"].ge(STRICT["fragment"])
        & out["joint_selectivity_ratio"].ge(STRICT["joint"])
    )
    out["relaxed_explainability"] = (
        out["gene_selectivity_ratio"].ge(RELAXED["gene"])
        & out["fragment_selectivity_ratio"].ge(RELAXED["fragment"])
        & out["joint_selectivity_ratio"].ge(RELAXED["joint"])
    )
    out["panel_tier"] = np.select(
        [out["strict_explainability"], out["relaxed_explainability"]],
        ["strict_dual_explainability", "relaxed_dual_explainability"],
        default="not_explainability_strong",
    )

    def log_ratio(value: Any) -> float:
        try:
            x = float(value)
        except Exception:
            return 0.0
        if not np.isfinite(x) or x <= 0:
            return 0.0
        return math.log(min(x, 8.0))

    source_bonus = out["evidence_class"].map({"exact_de": 0.25, "ctd_pubmed_exact_cell": 0.10}).fillna(0.0)
    strict_bonus = out["strict_explainability"].astype(float) * 0.35
    out["explainability_score"] = (
        0.38 * out["gene_selectivity_ratio"].map(log_ratio)
        + 0.32 * out["fragment_selectivity_ratio"].map(log_ratio)
        + 0.30 * out["joint_selectivity_ratio"].map(log_ratio)
        + 0.08 * out["mean_confidence"].fillna(0.0)
        + source_bonus
        + strict_bonus
    )
    return out


def finalize_panel(scored: pd.DataFrame) -> pd.DataFrame:
    has_cell = scored["cell"].notna() & scored["cell"].astype(str).str.len().gt(0)
    eligible = scored[scored["direction_matched_resolved"] & scored["relaxed_explainability"] & has_cell].copy()
    if eligible.empty:
        return eligible
    # Prefer the strongest duplicate audit for the same biological event.
    eligible["bio_event_key"] = (
        eligible["ChemicalName"].astype(str)
        + "::"
        + eligible["cell"].astype(str)
        + "::"
        + eligible["GeneSymbol"].astype(str)
        + "::"
        + eligible["external_direction"].astype(str)
    )
    eligible = (
        eligible.sort_values(
            ["strict_explainability", "explainability_score", "n_models"],
            ascending=[False, False, False],
            kind="mergesort",
        )
        .drop_duplicates("bio_event_key")
        .reset_index(drop=True)
    )
    eligible.insert(0, "explainability_rank", range(1, len(eligible) + 1))
    return eligible


def select_main_cases(panel: pd.DataFrame, target: int = 6, max_per_chemical: int = 4) -> pd.DataFrame:
    strict = panel[panel["strict_explainability"]].copy()
    selected = []
    counts: dict[str, int] = {}
    for idx, row in strict.sort_values("explainability_score", ascending=False).iterrows():
        chem = str(row["ChemicalName"])
        if counts.get(chem, 0) >= max_per_chemical:
            continue
        selected.append(idx)
        counts[chem] = counts.get(chem, 0) + 1
        if len(selected) >= target:
            break
    out = strict.loc[selected].copy()
    out.insert(0, "main_case_order", range(1, len(out) + 1))
    return out


def build_masking_queue(panel: pd.DataFrame) -> pd.DataFrame:
    candidates = read_csv("figure6_external_key_chemical_panel_v1.csv")
    if candidates.empty:
        return pd.DataFrame()
    done_keys = set(
        panel["ChemicalName"].astype(str)
        + "::"
        + panel["cell"].astype(str)
        + "::"
        + panel["GeneSymbol"].astype(str)
        + "::"
        + panel["external_direction"].astype(str)
    )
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
    cand = cand[~cand["bio_event_key"].isin(done_keys)].copy()
    cand["mean_confidence_num"] = to_num(cand["mean_confidence"])
    cand["cold_fraction_num"] = to_num(cand["chemical_cold_checkpoint_fraction"])
    cand["masking_priority_score"] = cand["mean_confidence_num"].fillna(0) + 0.15 * cand["cold_fraction_num"].fillna(0)
    keep = [
        "selection_order",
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
        "bio_event_key",
    ]
    return cand.sort_values("masking_priority_score", ascending=False)[[c for c in keep if c in cand.columns]].head(60)


def clean_for_output(df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "explainability_rank",
        "main_case_order",
        "panel_tier",
        "evidence_class",
        "masking_source",
        "ChemicalName",
        "cell",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction_resolved",
        "mean_confidence",
        "chemical_cold_checkpoint_fraction",
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "explainability_score",
        "gene_selected_abs_drop_mean",
        "gene_random_abs_drop_mean",
        "fragment_selected_abs_drop_mean",
        "fragment_random_abs_drop_mean",
        "joint_selected_abs_drop_mean",
        "joint_random_abs_drop_mean",
        "n_models",
        "event_id",
        "dataset_id",
        "source_accession",
        "source_pmid",
        "direct_exact_cell_pmids",
        "pubmed_urls",
        "doi_list",
        "doi_urls",
        "exact_cell_titles",
        "assay_type",
        "de_method",
        "contrast",
        "logFC",
        "FDR",
        "smiles",
        "standard_inchikey",
        "structure_review_status",
        "manual_validation_status",
        "source_note",
    ]
    for col in ["pubmed_urls", "doi_urls"]:
        if col not in df.columns:
            df[col] = ""
    out = df.copy()
    if "direct_exact_cell_pmids" in out.columns:
        out["pubmed_urls"] = out["direct_exact_cell_pmids"].where(
            out["direct_exact_cell_pmids"].notna(), out.get("source_pmid", "")
        ).map(pmid_urls)
    if "doi_list" in out.columns:
        out["doi_urls"] = out["doi_list"].map(doi_urls)
    return out[[c for c in preferred if c in out.columns]]


def md_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_empty_"
    tmp = df[cols].copy()
    for col in tmp.columns:
        if pd.api.types.is_float_dtype(tmp[col]):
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
    lines = [
        "# Figure 6 explanation-first external panel v1",
        "",
        "## 结论",
        "",
        (
            f"本面板只保留已有 masking 审计且解释性达到阈值的事件："
            f"strict={summary['strict_cases']}，relaxed_total={summary['relaxed_or_strict_cases']}。"
            "这与之前的 100 条高置信支持面板不同；没有 gene/fragment/joint masking 的事件不会进入正文候选。"
        ),
        "",
        "## 判定阈值",
        "",
        f"- strict: gene >= {STRICT['gene']}, fragment >= {STRICT['fragment']}, joint >= {STRICT['joint']}.",
        f"- relaxed: gene >= {RELAXED['gene']}, fragment >= {RELAXED['fragment']}, joint >= {RELAXED['joint']}.",
        "- 所有入选事件必须 direction matched；正文优先 strict。",
        "",
        "## 推荐正文主案例",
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
                "mean_confidence",
                "gene_selectivity_ratio",
                "fragment_selectivity_ratio",
                "joint_selectivity_ratio",
            ],
        ),
        "",
        "## 全部解释性强候选",
        "",
        md_table(
            panel.head(30),
            [
                "explainability_rank",
                "panel_tier",
                "evidence_class",
                "ChemicalName",
                "cell",
                "GeneSymbol",
                "external_direction",
                "gene_selectivity_ratio",
                "fragment_selectivity_ratio",
                "joint_selectivity_ratio",
            ],
        ),
        "",
        "## 仍需扩展 masking 的候选",
        "",
        (
            f"之前 100 条高置信支持面板中，大量事件没有 masking 审计。"
            f"已输出前 {len(queue)} 条优先队列，用于下一轮批量 masking。"
        ),
        "",
        "## 风险边界",
        "",
        "- exact-DE/BPDE 解释性最强，但化合物单一，正文不能全部放 BPDE。",
        "- CTD/PubMed exact-cell 事件仍需人工全文或补充表确认。",
        "- 解释性是 input-level transcript window 和 chemical fragment masking，不要写成 promoter/TF/causal regulatory element。",
    ]
    (HERE / f"{OUT_PREFIX}_panel_v1_strategy_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    masking = load_masking_rows()
    scored = score_rows(masking)
    panel = finalize_panel(scored)
    main_cases = select_main_cases(panel)
    queue = build_masking_queue(panel)

    panel_out = clean_for_output(panel)
    main_out = clean_for_output(main_cases)
    queue_out = queue.copy()
    if not queue_out.empty:
        queue_out.insert(0, "masking_queue_rank", range(1, len(queue_out) + 1))

    summary = {
        "masking_audited_rows_loaded": int(len(masking)),
        "direction_matched_rows": int(scored["direction_matched_resolved"].sum()),
        "strict_cases": int(panel["strict_explainability"].sum()) if not panel.empty else 0,
        "relaxed_or_strict_cases": int(len(panel)),
        "main_cases": int(len(main_cases)),
        "evidence_class_counts": panel["evidence_class"].value_counts(dropna=False).to_dict() if not panel.empty else {},
        "strict_by_evidence_class": panel[panel["strict_explainability"]]["evidence_class"].value_counts(dropna=False).to_dict()
        if not panel.empty
        else {},
        "cell_counts": panel["cell"].value_counts(dropna=False).to_dict() if not panel.empty else {},
        "chemical_counts": panel["ChemicalName"].value_counts(dropna=False).to_dict() if not panel.empty else {},
        "thresholds": {"strict": STRICT, "relaxed": RELAXED},
        "claim_boundary": "Explanation-first panel; not an unbiased external accuracy estimate.",
    }

    panel_out.to_csv(HERE / f"{OUT_PREFIX}_panel_v1.csv", index=False)
    main_out.to_csv(HERE / f"{OUT_PREFIX}_main_cases_v1.csv", index=False)
    queue_out.to_csv(HERE / f"{OUT_PREFIX}_masking_queue_v1.csv", index=False)
    with (HERE / f"{OUT_PREFIX}_summary_v1.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_report(panel_out, main_out, queue_out, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
