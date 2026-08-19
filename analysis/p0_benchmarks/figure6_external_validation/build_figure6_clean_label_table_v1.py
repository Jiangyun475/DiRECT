#!/usr/bin/env python3
"""Build clean CTD-derived external labels for Figure 6.

This script intentionally separates three things that were partially mixed in
earlier Figure 6 attempts:

1. Clean CTD direction labels: direct human mRNA expression rows only.
2. Literature cell-line candidates: direct PMID metadata mentions a target cell.
3. Model-supported candidates: clean labels with matching DIRECT predictions.

The output is still an audit table, not a final manually validated benchmark.
Rows marked as exact-cell candidates must be checked against the paper or its
supplementary data before being used as main-text examples.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
CTD_FULL = ROOT / "03_DATA/CTD_chem_gene_ixns.csv"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
GENE_SEQUENCES = ROOT / "03_DATA/metadata/gene_data_dir/gene_sequences.json"
COMPOUNDINFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
PUBMED_META = OUT / "figure6_full_ctd_pubmed_metadata_full_predictable.csv"
PRED_COMBINED = OUT / "figure6_full_ctd_predictions_combined.csv"

CTD_COLUMNS = [
    "ChemicalName",
    "ChemicalID",
    "CasRN",
    "GeneSymbol",
    "GeneID",
    "GeneForms",
    "Organism",
    "OrganismID",
    "Interaction",
    "InteractionActions",
    "PubMedIDs",
]

TARGET_CELLS = ["A375", "A549", "HT29", "MCF7"]

TARGET_CELL_PATTERNS = {
    "A375": re.compile(r"\bA[- ]?375\b", re.I),
    "A549": re.compile(r"\bA[- ]?549\b", re.I),
    "HT29": re.compile(r"\bHT[- ]?29\b", re.I),
    "MCF7": re.compile(r"\bMCF[- ]?7\b", re.I),
}

DIRECT_INTERACTION_RE = re.compile(
    r"\bresults in (?:increased|decreased) expression of .*\bmRNA\b", re.I
)

DIRTY_INTERACTION_RE = re.compile(
    r"\[|\]|co-treated|cotreatment|co-treatment|promotes the reaction|"
    r"inhibits the reaction|affects the reaction|response to|susceptibility|"
    r"binding|transport|localization|secretion|metabolic processing",
    re.I,
)


def normalize_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def clean_pmid_token(value: object) -> str:
    token = str(value).strip()
    if re.fullmatch(r"\d+\.0", token):
        token = token[:-2]
    elif re.fullmatch(r"\d+\.\d+", token):
        token = str(int(float(token)))
    return token


def split_pmids(value: object) -> list[str]:
    if pd.isna(value):
        return []
    out = []
    for raw in re.split(r"[|;,]", str(value)):
        token = clean_pmid_token(raw)
        if token and token.lower() != "nan":
            out.append(token)
    return out


def join_unique_pmids(values: pd.Series) -> str:
    pmids: list[str] = []
    seen: set[str] = set()
    for value in values:
        for pmid in split_pmids(value):
            if pmid not in seen:
                seen.add(pmid)
                pmids.append(pmid)
    return "|".join(sorted(pmids, key=lambda x: int(x) if x.isdigit() else x))


def join_unique_text(values: pd.Series, sep: str = " || ", limit: int = 4) -> str:
    out = []
    seen = set()
    for value in values.dropna().astype(str):
        item = re.sub(r"\s+", " ", value).strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
        if len(out) >= limit:
            break
    return sep.join(out)


def exact_action_direction(actions: object) -> str:
    tokens = {x.strip().lower() for x in str(actions).split("|") if x.strip()}
    if tokens == {"increases^expression"}:
        return "up"
    if tokens == {"decreases^expression"}:
        return "down"
    return "unknown"


def safe_inchikey_from_smiles(smiles: object) -> str:
    if pd.isna(smiles) or not str(smiles).strip():
        return ""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return ""


def load_gene_info() -> pd.DataFrame:
    gene = pd.read_csv(GENE_INFO, dtype=str).rename(
        columns={"gene_id": "GeneID_std", "gene_symbol": "l1000_gene_symbol"}
    )
    gene["GeneID_std"] = gene["GeneID_std"].astype(str)
    gene["in_l1000_978"] = gene["feature_space"].eq("landmark")
    try:
        seqs = json.loads(GENE_SEQUENCES.read_text(encoding="utf-8"))
    except FileNotFoundError:
        seqs = {}
    seqs = {str(k): str(v) for k, v in seqs.items()}
    gene["gene_sequence"] = gene["GeneID_std"].map(seqs)
    gene["has_gene_sequence"] = gene["gene_sequence"].notna() & gene["gene_sequence"].astype(str).str.len().gt(0)
    keep = [
        "GeneID_std",
        "l1000_gene_symbol",
        "gene_title",
        "gene_type",
        "feature_space",
        "sequence_length",
        "in_l1000_978",
        "has_gene_sequence",
        "gene_sequence",
    ]
    return gene[[c for c in keep if c in gene.columns]].drop_duplicates("GeneID_std")


def load_lincs_compound_map() -> pd.DataFrame:
    comp = pd.read_csv(COMPOUNDINFO, sep="\t", dtype=str).fillna("")
    rows = []
    for _, row in comp.iterrows():
        names = [row.get("cmap_name", ""), row.get("pert_id", "")]
        aliases = re.split(r"[|;,]", row.get("compound_aliases", ""))
        names.extend(aliases)
        for name in names:
            norm = normalize_text(name)
            if not norm:
                continue
            rows.append(
                {
                    "ChemicalName_norm": norm,
                    "lincs_pert_id": row.get("pert_id", ""),
                    "lincs_cmap_name": row.get("cmap_name", ""),
                    "lincs_canonical_smiles": row.get("canonical_smiles", ""),
                    "lincs_inchi_key": row.get("inchi_key", ""),
                }
            )
    raw = pd.DataFrame(rows).drop_duplicates()
    if raw.empty:
        return pd.DataFrame(
            columns=[
                "ChemicalName_norm",
                "lincs_alias_match_count",
                "lincs_pert_id",
                "lincs_cmap_name",
                "lincs_canonical_smiles",
                "lincs_inchi_key",
            ]
        )
    grouped = (
        raw.groupby("ChemicalName_norm", dropna=False)
        .agg(
            lincs_alias_match_count=("lincs_pert_id", "nunique"),
            lincs_pert_id=("lincs_pert_id", lambda x: "|".join(sorted({v for v in x if v})[:5])),
            lincs_cmap_name=("lincs_cmap_name", lambda x: "|".join(sorted({v for v in x if v})[:5])),
            lincs_canonical_smiles=("lincs_canonical_smiles", lambda x: next((v for v in x if v), "")),
            lincs_inchi_key=("lincs_inchi_key", lambda x: next((v for v in x if v), "")),
        )
        .reset_index()
    )
    return grouped


def annotate_ctd_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    df = chunk.copy()
    for col in CTD_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df["ChemicalID_std"] = df["ChemicalID"].astype(str)
    df["GeneID_std"] = df["GeneID"].astype(str)
    df["ChemicalName_norm"] = df["ChemicalName"].map(normalize_text)
    df["GeneSymbol_std"] = df["GeneSymbol"].astype(str).str.upper()
    df["exact_expression_direction"] = df["InteractionActions"].map(exact_action_direction)
    df["is_human"] = df["Organism"].astype(str).eq("Homo sapiens")
    df["is_mrna"] = df["GeneForms"].astype(str).str.contains("mRNA", case=False, na=False)
    df["has_direct_text"] = df["Interaction"].astype(str).str.contains(DIRECT_INTERACTION_RE, na=False)
    df["has_dirty_interaction"] = df["Interaction"].astype(str).str.contains(DIRTY_INTERACTION_RE, na=False)
    df["has_pubmed"] = df["PubMedIDs"].map(lambda x: len(split_pmids(x)) > 0)
    df["is_clean_direct_label_row"] = (
        df["is_human"]
        & df["is_mrna"]
        & df["exact_expression_direction"].isin(["up", "down"])
        & df["has_direct_text"]
        & ~df["has_dirty_interaction"]
        & df["has_pubmed"]
    )
    return df


def build_clean_direct_labels(chunksize: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    funnel = Counter()
    clean_chunks = []
    reader = pd.read_csv(
        CTD_FULL,
        names=CTD_COLUMNS,
        comment="#",
        dtype=str,
        chunksize=chunksize,
        low_memory=False,
    )
    for i, chunk in enumerate(reader, start=1):
        ann = annotate_ctd_chunk(chunk)
        funnel["all_rows"] += len(ann)
        funnel["human_rows"] += int(ann["is_human"].sum())
        funnel["human_mrna_rows"] += int((ann["is_human"] & ann["is_mrna"]).sum())
        funnel["exact_expression_action_rows"] += int(ann["exact_expression_direction"].isin(["up", "down"]).sum())
        funnel["human_mrna_exact_expression_rows"] += int(
            (ann["is_human"] & ann["is_mrna"] & ann["exact_expression_direction"].isin(["up", "down"])).sum()
        )
        funnel["clean_direct_label_rows"] += int(ann["is_clean_direct_label_row"].sum())
        clean = ann[ann["is_clean_direct_label_row"]].copy()
        if not clean.empty:
            clean_chunks.append(clean)
        if i % 5 == 0:
            print(f"processed chunks={i} rows={funnel['all_rows']}", flush=True)
    rows = pd.concat(clean_chunks, ignore_index=True) if clean_chunks else pd.DataFrame(columns=CTD_COLUMNS)
    rows = rows.rename(columns={"exact_expression_direction": "external_direction"})

    group_cols = [
        "ChemicalName",
        "ChemicalName_norm",
        "ChemicalID_std",
        "CasRN",
        "GeneSymbol",
        "GeneSymbol_std",
        "GeneID_std",
        "external_direction",
    ]
    labels = (
        rows.groupby(group_cols, dropna=False)
        .agg(
            clean_direct_ctd_rows=("Interaction", "size"),
            direct_PubMedIDs=("PubMedIDs", join_unique_pmids),
            direct_example_interactions=("Interaction", join_unique_text),
            direct_example_actions=("InteractionActions", join_unique_text),
        )
        .reset_index()
    )
    labels["n_direct_pmids"] = labels["direct_PubMedIDs"].map(lambda x: len(split_pmids(x)))
    labels = labels[labels["n_direct_pmids"].gt(0)].copy()

    conflict = (
        labels.groupby(["ChemicalName", "ChemicalID_std", "CasRN", "GeneSymbol", "GeneID_std"], dropna=False)
        .agg(
            n_clean_directions=("external_direction", "nunique"),
            clean_directions=("external_direction", lambda x: "|".join(sorted(set(x)))),
            direct_PubMedIDs_all=("direct_PubMedIDs", join_unique_pmids),
            clean_label_events=("external_direction", "size"),
            clean_direct_ctd_rows_total=("clean_direct_ctd_rows", "sum"),
        )
        .reset_index()
    )
    conflict["has_direct_conflict"] = conflict["n_clean_directions"].gt(1)

    labels = labels.merge(
        conflict[
            [
                "ChemicalName",
                "ChemicalID_std",
                "CasRN",
                "GeneSymbol",
                "GeneID_std",
                "has_direct_conflict",
                "clean_directions",
                "direct_PubMedIDs_all",
                "clean_direct_ctd_rows_total",
            ]
        ],
        on=["ChemicalName", "ChemicalID_std", "CasRN", "GeneSymbol", "GeneID_std"],
        how="left",
    )
    labels["recommended_clean_label"] = ~labels["has_direct_conflict"].fillna(False)
    summary = {
        "ctd_file": str(CTD_FULL),
        "chunksize": chunksize,
        "funnel_counts": dict(funnel),
        "clean_direct_direction_labels": int(labels.shape[0]),
        "clean_direct_nonconflicting_labels": int(labels["recommended_clean_label"].sum()),
        "direct_conflicting_compound_gene_pairs": int(conflict["has_direct_conflict"].sum()),
    }
    return labels, conflict, summary


def add_gene_and_structure(labels: pd.DataFrame) -> pd.DataFrame:
    out = labels.copy()
    gene = load_gene_info()
    out = out.merge(gene, on="GeneID_std", how="left")
    out["in_l1000_978"] = out["in_l1000_978"].fillna(False)
    out["has_gene_sequence"] = out["has_gene_sequence"].fillna(False)

    lincs = load_lincs_compound_map()
    out = out.merge(lincs, on="ChemicalName_norm", how="left")
    out["smiles"] = out["lincs_canonical_smiles"].fillna("")
    unique_smiles = pd.Series(out["smiles"].dropna().astype(str).unique())
    inchikey_lookup = {smiles: safe_inchikey_from_smiles(smiles) for smiles in unique_smiles if smiles}
    out["standard_inchikey"] = out["smiles"].map(inchikey_lookup).fillna("")
    out["has_valid_smiles"] = out["standard_inchikey"].astype(str).str.len().gt(0)
    out["smiles_source"] = np.where(out["has_valid_smiles"], "lincs_compoundinfo_name_alias", "")
    out["structure_review_status"] = "missing_or_unmapped"
    out.loc[out["has_valid_smiles"], "structure_review_status"] = "unreviewed_lincs_name_alias"
    out.loc[
        out["has_valid_smiles"] & pd.to_numeric(out["lincs_alias_match_count"], errors="coerce").fillna(0).gt(1),
        "structure_review_status",
    ] = "ambiguous_lincs_name_alias"
    out["direct_predictable_current"] = (
        out["recommended_clean_label"]
        & out["in_l1000_978"]
        & out["has_gene_sequence"]
        & out["has_valid_smiles"]
    )
    out["clean_label_without_structure"] = out["recommended_clean_label"] & ~out["has_valid_smiles"]
    return out


def detect_cells_from_text(text: str) -> list[str]:
    return [cell for cell, pattern in TARGET_CELL_PATTERNS.items() if pattern.search(text)]


def text_has_gene(text: str, gene_symbol: str) -> bool:
    gene = str(gene_symbol).strip()
    if not gene:
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9-]){re.escape(gene)}(?![A-Za-z0-9-])", text, re.I))


def text_has_chemical(text: str, chemical_name: str) -> bool:
    chem = normalize_text(chemical_name)
    if not chem:
        return False
    return chem in normalize_text(text)


def build_direct_pmid_table(labels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    iter_cols = [
        "clean_label_id",
        "ChemicalName",
        "ChemicalID_std",
        "CasRN",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "direct_PubMedIDs",
        "recommended_clean_label",
        "direct_predictable_current",
        "standard_inchikey",
        "smiles",
        "structure_review_status",
    ]
    for row in labels[[c for c in iter_cols if c in labels.columns]].itertuples(index=False):
        for pmid in split_pmids(row.direct_PubMedIDs):
            rows.append(
                {
                    "clean_label_id": row.clean_label_id,
                    "ChemicalName": row.ChemicalName,
                    "ChemicalID_std": row.ChemicalID_std,
                    "CasRN": row.CasRN,
                    "GeneSymbol": row.GeneSymbol,
                    "GeneID_std": row.GeneID_std,
                    "external_direction": row.external_direction,
                    "direct_PubMedID": pmid,
                    "recommended_clean_label": row.recommended_clean_label,
                    "direct_predictable_current": row.direct_predictable_current,
                    "standard_inchikey": row.standard_inchikey,
                    "smiles": row.smiles,
                    "structure_review_status": row.structure_review_status,
                }
            )
    pmid_rows = pd.DataFrame(rows)
    if pmid_rows.empty or not PUBMED_META.exists():
        return pmid_rows

    meta = pd.read_csv(PUBMED_META, dtype=str).fillna("")
    meta["pmid"] = meta["pmid"].map(clean_pmid_token)
    meta["pubmed_text"] = (meta["title"].fillna("") + " " + meta["abstract"].fillna("")).str.replace(r"\s+", " ", regex=True)
    pmid_rows = pmid_rows.merge(meta, left_on="direct_PubMedID", right_on="pmid", how="left")
    pmid_rows["pubmed_metadata_available"] = pmid_rows["title"].notna() & pmid_rows["title"].astype(str).str.len().gt(0)
    pmid_rows["detected_direct_cells_clean"] = pmid_rows["pubmed_text"].fillna("").map(lambda x: "|".join(detect_cells_from_text(x)))
    pmid_rows["chemical_mentioned_in_title_abstract"] = [
        text_has_chemical(text, chem) for text, chem in zip(pmid_rows["pubmed_text"].fillna(""), pmid_rows["ChemicalName"])
    ]
    pmid_rows["gene_mentioned_in_title_abstract"] = [
        text_has_gene(text, gene) for text, gene in zip(pmid_rows["pubmed_text"].fillna(""), pmid_rows["GeneSymbol"])
    ]
    pmid_rows["manual_cell_event_validation_status"] = "not_exact_cell_candidate"
    pmid_rows.loc[
        pmid_rows["detected_direct_cells_clean"].astype(str).str.len().gt(0),
        "manual_cell_event_validation_status",
    ] = "needs_manual_fulltext_confirmation"
    return pmid_rows


def build_exact_cell_candidates(direct_pmids: pd.DataFrame) -> pd.DataFrame:
    if direct_pmids.empty:
        return direct_pmids
    rows = []
    for row in direct_pmids.itertuples(index=False):
        cells = str(getattr(row, "detected_direct_cells_clean", "") or "").split("|")
        for cell in [c for c in cells if c in TARGET_CELLS]:
            rows.append(
                {
                    "clean_label_id": row.clean_label_id,
                    "literature_cell": cell,
                    "ChemicalName": row.ChemicalName,
                    "ChemicalID_std": row.ChemicalID_std,
                    "CasRN": row.CasRN,
                    "GeneSymbol": row.GeneSymbol,
                    "GeneID_std": row.GeneID_std,
                    "external_direction": row.external_direction,
                    "direct_PubMedID": row.direct_PubMedID,
                    "title": getattr(row, "title", ""),
                    "abstract": getattr(row, "abstract", ""),
                    "pubYear": getattr(row, "pubYear", ""),
                    "doi": getattr(row, "doi", ""),
                    "chemical_mentioned_in_title_abstract": row.chemical_mentioned_in_title_abstract,
                    "gene_mentioned_in_title_abstract": row.gene_mentioned_in_title_abstract,
                    "recommended_clean_label": row.recommended_clean_label,
                    "direct_predictable_current": row.direct_predictable_current,
                    "standard_inchikey": row.standard_inchikey,
                    "smiles": row.smiles,
                    "structure_review_status": row.structure_review_status,
                    "manual_cell_event_validation_status": "needs_manual_fulltext_confirmation",
                }
            )
    exact = pd.DataFrame(rows).drop_duplicates()
    if exact.empty:
        return exact

    grouped = (
        exact.groupby(
            [
                "clean_label_id",
                "literature_cell",
                "ChemicalName",
                "ChemicalID_std",
                "CasRN",
                "GeneSymbol",
                "GeneID_std",
                "external_direction",
            ],
            dropna=False,
        )
        .agg(
            direct_exact_cell_pmids=("direct_PubMedID", lambda x: "|".join(sorted(set(map(str, x))))),
            n_direct_exact_cell_pmids=("direct_PubMedID", "nunique"),
            exact_cell_titles=("title", lambda x: " || ".join(list(pd.Series(x).dropna().astype(str).drop_duplicates())[:4])),
            pub_years=("pubYear", lambda x: "|".join(sorted({str(v) for v in x if str(v) and str(v) != "nan"}))),
            doi_list=("doi", lambda x: "|".join(sorted({str(v) for v in x if str(v) and str(v) != "nan"}))),
            any_chemical_mentioned_in_title_abstract=("chemical_mentioned_in_title_abstract", "max"),
            any_gene_mentioned_in_title_abstract=("gene_mentioned_in_title_abstract", "max"),
            standard_inchikey=("standard_inchikey", "first"),
            smiles=("smiles", "first"),
            structure_review_status=("structure_review_status", "first"),
            recommended_clean_label=("recommended_clean_label", "first"),
            direct_predictable_current=("direct_predictable_current", "first"),
        )
        .reset_index()
    )
    grouped["manual_cell_event_validation_status"] = "needs_manual_fulltext_confirmation"
    return grouped


def aggregate_cell_predictions() -> pd.DataFrame:
    if not PRED_COMBINED.exists():
        return pd.DataFrame()
    pred = pd.read_csv(PRED_COMBINED, dtype={"GeneID_std": str})
    key_cols = ["ChemicalName", "ChemicalID_std", "CasRN", "GeneSymbol", "GeneID_std", "external_direction", "cell"]
    pred["direction_match"] = pd.to_numeric(pred["direction_match"], errors="coerce")
    grouped = (
        pred.groupby(key_cols, dropna=False)
        .agg(
            old_event_id=("event_id", "first"),
            n_prediction_folds=("fold", "nunique"),
            mean_prob_up=("prob_up", "mean"),
            median_prob_up=("prob_up", "median"),
            mean_confidence=("confidence", "mean"),
            prediction_consistency=("predicted_direction", lambda x: float(x.value_counts().iloc[0] / len(x)) if len(x) else math.nan),
            direction_match_rate=("direction_match", "mean"),
            predicted_direction_majority=("predicted_direction", lambda x: x.value_counts().index[0] if len(x) else ""),
            chemical_cold_checkpoint_fraction=("chemical_cold_checkpoint", "mean"),
            external_new_chemical=("external_new_chemical", "first"),
        )
        .reset_index()
    )
    grouped["cell_prediction_match_status"] = np.where(
        grouped["direction_match_rate"].ge(0.5),
        "direction_matched",
        "opposite_direction",
    )
    return grouped


def load_masking_summaries() -> pd.DataFrame:
    frames = []
    for cell in TARGET_CELLS:
        path = OUT / f"figure6_highlight_masking_summary_by_event_exact_cellline_fullpmid_{cell}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["literature_cell"] = cell
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    mask = pd.concat(frames, ignore_index=True)
    keep = [
        "literature_cell",
        "event_id",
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
    ]
    return mask[[c for c in keep if c in mask.columns]].rename(columns={"event_id": "old_event_id"})


def build_success_candidates(exact: pd.DataFrame) -> pd.DataFrame:
    if exact.empty:
        return exact
    pred = aggregate_cell_predictions()
    if pred.empty:
        return exact
    merged = exact.merge(
        pred,
        left_on=[
            "ChemicalName",
            "ChemicalID_std",
            "CasRN",
            "GeneSymbol",
            "GeneID_std",
            "external_direction",
            "literature_cell",
        ],
        right_on=[
            "ChemicalName",
            "ChemicalID_std",
            "CasRN",
            "GeneSymbol",
            "GeneID_std",
            "external_direction",
            "cell",
        ],
        how="left",
    )
    mask = load_masking_summaries()
    if not mask.empty:
        merged = merged.merge(mask, on=["literature_cell", "old_event_id"], how="left")

    merged["passes_prediction_candidate_filter"] = (
        merged["direct_predictable_current"].fillna(False)
        & merged["cell_prediction_match_status"].eq("direction_matched")
        & pd.to_numeric(merged["mean_confidence"], errors="coerce").ge(0.90)
        & pd.to_numeric(merged["prediction_consistency"], errors="coerce").ge(0.80)
    )
    merged["passes_text_sanity_flag"] = (
        merged["any_chemical_mentioned_in_title_abstract"].fillna(False)
        | merged["any_gene_mentioned_in_title_abstract"].fillna(False)
    )
    merged["manual_validation_status"] = "needs_manual_fulltext_confirmation"
    merged["success_candidate_status"] = np.where(
        merged["passes_prediction_candidate_filter"],
        "clean_label_model_supported_candidate",
        "not_model_supported_or_low_confidence",
    )
    return merged.sort_values(
        ["passes_prediction_candidate_filter", "mean_confidence", "prediction_consistency", "n_direct_exact_cell_pmids"],
        ascending=[False, False, False, False],
    )


def write_summary(
    labels: pd.DataFrame,
    direct_pmids: pd.DataFrame,
    exact: pd.DataFrame,
    success: pd.DataFrame,
    conflict: pd.DataFrame,
    summary: dict,
) -> dict:
    out = dict(summary)
    out.update(
        {
            "clean_labels_with_valid_smiles": int(labels["has_valid_smiles"].sum()),
            "clean_labels_l1000": int(labels["in_l1000_978"].sum()),
            "clean_direct_predictable_labels": int(labels["direct_predictable_current"].sum()),
            "clean_direct_pmid_rows": int(direct_pmids.shape[0]),
            "direct_pmid_rows_with_pubmed_metadata": int(direct_pmids.get("pubmed_metadata_available", pd.Series(dtype=bool)).sum())
            if not direct_pmids.empty
            else 0,
            "exact_cell_candidate_rows": int(exact.shape[0]),
            "exact_cell_candidate_rows_direct_predictable": int(exact.get("direct_predictable_current", pd.Series(dtype=bool)).sum())
            if not exact.empty
            else 0,
            "model_supported_exact_cell_candidates": int(success.get("passes_prediction_candidate_filter", pd.Series(dtype=bool)).sum())
            if not success.empty
            else 0,
            "success_candidates_with_existing_masking": int(success.get("gene_selectivity_ratio", pd.Series(dtype=float)).notna().sum())
            if not success.empty and "gene_selectivity_ratio" in success.columns
            else 0,
            "smiles_source_counts": labels["smiles_source"].replace("", "missing").value_counts(dropna=False).to_dict(),
            "structure_review_status_counts": labels["structure_review_status"].value_counts(dropna=False).to_dict(),
            "exact_cell_counts": exact["literature_cell"].value_counts(dropna=False).to_dict() if not exact.empty else {},
            "success_candidate_cell_counts": success.loc[
                success.get("passes_prediction_candidate_filter", pd.Series(False, index=success.index)),
                "literature_cell",
            ].value_counts(dropna=False).to_dict()
            if not success.empty
            else {},
            "important_boundary": (
                "Exact-cell candidates are detected from title/abstract metadata and must be manually "
                "confirmed in the article or supplementary data before main-text use."
            ),
        }
    )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunksize", type=int, default=300_000)
    parser.add_argument(
        "--suffix",
        default="v1",
        help="Output suffix used in figure6_clean_*_<suffix> files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = args.suffix.strip().lstrip("_")

    labels, conflict, summary = build_clean_direct_labels(args.chunksize)
    labels = add_gene_and_structure(labels)
    labels = labels.sort_values(
        ["direct_predictable_current", "recommended_clean_label", "n_direct_pmids", "clean_direct_ctd_rows"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    labels.insert(0, "clean_label_id", np.arange(len(labels), dtype=int))

    direct_pmids = build_direct_pmid_table(labels)
    exact = build_exact_cell_candidates(direct_pmids)
    success = build_success_candidates(exact)

    labels.to_csv(OUT / f"figure6_clean_ctd_direct_expression_labels_{suffix}.csv", index=False)
    labels[labels["direct_predictable_current"]].to_csv(
        OUT / f"figure6_clean_ctd_direct_predictable_labels_{suffix}.csv", index=False
    )
    conflict.to_csv(OUT / f"figure6_clean_ctd_direct_conflicts_{suffix}.csv", index=False)
    direct_pmids.to_csv(OUT / f"figure6_clean_ctd_direct_pmid_table_{suffix}.csv", index=False)
    exact.to_csv(OUT / f"figure6_clean_exact_cell_candidate_labels_{suffix}.csv", index=False)
    success.to_csv(OUT / f"figure6_clean_model_supported_exact_cell_candidates_{suffix}.csv", index=False)

    success_review = success[success.get("passes_prediction_candidate_filter", pd.Series(False, index=success.index))].copy()
    success_review.to_csv(OUT / f"figure6_clean_success_manual_review_queue_{suffix}.csv", index=False)

    final_summary = write_summary(labels, direct_pmids, exact, success, conflict, summary)
    with (OUT / f"figure6_clean_label_table_{suffix}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(final_summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
