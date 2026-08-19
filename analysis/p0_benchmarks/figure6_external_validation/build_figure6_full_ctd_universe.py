#!/usr/bin/env python3
"""Build the full-CTD external evidence universe for redesigned Figure 6.

This script treats CTD as an external evidence pool rather than a balanced
classification benchmark. It builds strict human direct mRNA expression events,
adds structure/transcript availability flags, and prepares the current
DIRECT-predictable subset.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
CTD_FULL = ROOT / "03_DATA/CTD_chem_gene_ixns.csv"
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
SPLITS_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline/splits_v6_n2/splits_v6_n2")
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
GENE_SEQUENCES = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")
COMPOUNDINFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"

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

INDIRECT_ACTION_PATTERN = re.compile(
    r"cotreatment|co-treatment|reaction|response|susceptibility|secretion|activity|binding|"
    r"transport|localization|metabolic processing|mutagenesis|stability",
    re.IGNORECASE,
)

INDIRECT_INTERACTION_PATTERN = re.compile(
    r"\[|\]|co-treated|cotreatment|inhibits the reaction|promotes the reaction|"
    r"response to|susceptibility|secretion|activity|binding|transport|localization",
    re.IGNORECASE,
)

ENVIRONMENTAL_PATTERN = re.compile(
    r"bisphenol|phthalate|benzo\(a\)pyrene|benzopyrene|tetrachlorodibenzodioxin|\bTCDD\b|"
    r"dioxin|PCB|biphenyl|ozone|aflatoxin|formaldehyde|acetaldehyde|hydrogen peroxide|"
    r"rotenone|paraquat|chlorpyrifos|atrazine|deoxynivalenol|benzene|toluene|xylene|"
    r"trichloroethylene|tetrachloroethylene|vinyl chloride|styrene|butadiene|acrylamide|"
    r"nonylphenol|octylphenol|zearalenone|tributyltin|mercur|cadmium|arsenic|lead|"
    r"nickel|chromium|cobalt|hydroquinone|naphthalene|glyphosate|malathion|fumonisin",
    re.IGNORECASE,
)

CELL_LINE_PATTERN = re.compile(
    r"\b(A375|A549|HT29|HT-29|MCF7|MCF-7|HepG2|HEK293|HEK-293|HeLa|Jurkat|"
    r"THP-1|HL-60|HUVEC|BEAS-2B|HaCaT|HCT116|HCT-116|Caco-2|SH-SY5Y|"
    r"U2OS|U-2 OS|PC12|RAW264\.7)\b",
    re.IGNORECASE,
)


def normalize_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def split_pmids(value: object) -> list[str]:
    if pd.isna(value):
        return []
    out = []
    for item in re.split(r"[|;,]", str(value)):
        item = item.strip()
        if item and item.lower() != "nan":
            out.append(item)
    return out


def join_unique(values: list[object], sep: str = "|", limit: int | None = None) -> str:
    seen = []
    exists = set()
    for value in values:
        if pd.isna(value):
            continue
        for item in str(value).split(sep):
            item = item.strip()
            if item and item not in exists:
                exists.add(item)
                seen.append(item)
    if limit is not None:
        seen = seen[:limit]
    return sep.join(seen)


def infer_direction(actions: object) -> str:
    text = str(actions).lower()
    has_up = "increases^expression" in text
    has_down = "decreases^expression" in text
    if has_up and not has_down:
        return "up"
    if has_down and not has_up:
        return "down"
    if has_up and has_down:
        return "mixed"
    return "unknown"


def safe_inchikey(smiles: object) -> str:
    if pd.isna(smiles) or not str(smiles).strip():
        return ""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return ""


def load_gene_maps() -> tuple[pd.DataFrame, dict[str, str]]:
    gene_info = pd.read_csv(GENE_INFO, dtype=str)
    gene_info["GeneID_std"] = gene_info["gene_id"].astype(str)
    gene_info["GeneSymbol_std"] = gene_info["gene_symbol"].astype(str).str.upper()
    with GENE_SEQUENCES.open("r", encoding="utf-8") as f:
        seqs = json.load(f)
    seqs = {str(k): str(v) for k, v in seqs.items()}
    return gene_info, seqs


def load_splits_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for path in sorted(SPLITS_ROOT.glob("subset_*/full_data.pkl")):
        df = pd.read_pickle(path)
        df["subset"] = path.parent.name
        frames.append(df)
    splits = pd.concat(frames, ignore_index=True)
    splits["ChemicalName_norm"] = splits["ChemicalName"].map(normalize_text)
    splits["GeneSymbol_std"] = splits["GeneSymbol"].astype(str).str.upper()
    splits["GeneID_std"] = splits["GeneID_std"].astype(str)
    splits["ChemicalID_std"] = splits["ChemicalID_std"].astype(str)
    splits["standard_inchikey"] = splits["smiles"].map(safe_inchikey)

    chem = (
        splits.dropna(subset=["smiles"])
        .sort_values(["ChemicalName", "GeneSymbol"])
        .drop_duplicates(["ChemicalID_std", "CasRN", "ChemicalName_norm"])
        [[
            "ChemicalName",
            "ChemicalName_norm",
            "ChemicalID_std",
            "CasRN",
            "smiles",
            "standard_inchikey",
        ]]
        .copy()
    )
    gene = (
        splits.dropna(subset=["gene_sequence"])
        .drop_duplicates(["GeneID_std", "GeneSymbol_std"])
        [["GeneID_std", "GeneSymbol_std", "gene_sequence"]]
        .copy()
    )
    return chem, gene


def load_lincs_compound_map() -> pd.DataFrame:
    comp = pd.read_csv(COMPOUNDINFO, sep="\t", dtype=str)
    rows = []
    for _, row in comp.iterrows():
        names = [row.get("cmap_name", ""), row.get("pert_id", "")]
        aliases = str(row.get("compound_aliases", "") or "")
        names.extend(re.split(r"[|;,]", aliases))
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
    out = pd.DataFrame(rows).drop_duplicates("ChemicalName_norm")
    return out


def annotate_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    df = chunk.copy()
    for col in CTD_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df["ChemicalName_norm"] = df["ChemicalName"].map(normalize_text)
    df["GeneSymbol_std"] = df["GeneSymbol"].astype(str).str.upper()
    df["GeneID_std"] = df["GeneID"].astype(str)
    df["ChemicalID_std"] = df["ChemicalID"].astype(str)
    df["ctd_direction"] = df["InteractionActions"].map(infer_direction)
    df["is_human"] = df["Organism"].astype(str).eq("Homo sapiens")
    df["is_mrna"] = df["GeneForms"].astype(str).str.contains("mRNA", case=False, na=False)
    df["has_expression_action"] = df["ctd_direction"].isin(["up", "down", "mixed"])
    df["has_single_direction"] = df["ctd_direction"].isin(["up", "down"])
    df["has_indirect_action"] = df["InteractionActions"].astype(str).str.contains(INDIRECT_ACTION_PATTERN, na=False)
    df["has_indirect_interaction"] = df["Interaction"].astype(str).str.contains(INDIRECT_INTERACTION_PATTERN, na=False)
    df["is_direct_single_expression"] = (
        df["is_human"]
        & df["is_mrna"]
        & df["has_single_direction"]
        & ~df["has_indirect_action"]
        & ~df["has_indirect_interaction"]
    )
    df["is_environmental_like"] = df["ChemicalName"].astype(str).str.contains(ENVIRONMENTAL_PATTERN, na=False)
    df["interaction_cell_line_hint"] = df["Interaction"].astype(str).map(
        lambda x: "|".join(sorted(set(m.group(1) for m in CELL_LINE_PATTERN.finditer(x))))
    )
    df["pmid_count_row"] = df["PubMedIDs"].map(lambda x: len(set(split_pmids(x))))
    return df


def build_full_ctd_events(chunksize: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    funnel = Counter()
    kept = []
    reader = pd.read_csv(
        CTD_FULL,
        names=CTD_COLUMNS,
        comment="#",
        dtype=str,
        chunksize=chunksize,
        low_memory=False,
    )
    for i, chunk in enumerate(reader, start=1):
        ann = annotate_chunk(chunk)
        funnel["all_rows"] += len(ann)
        funnel["human_rows"] += int(ann["is_human"].sum())
        funnel["human_mrna_rows"] += int((ann["is_human"] & ann["is_mrna"]).sum())
        funnel["human_mrna_expression_rows"] += int((ann["is_human"] & ann["is_mrna"] & ann["has_expression_action"]).sum())
        funnel["human_mrna_single_direction_rows"] += int(
            (ann["is_human"] & ann["is_mrna"] & ann["has_single_direction"]).sum()
        )
        funnel["human_mrna_direct_single_expression_rows"] += int(ann["is_direct_single_expression"].sum())
        direct = ann[ann["is_human"] & ann["is_mrna"] & ann["has_expression_action"]].copy()
        if not direct.empty:
            kept.append(direct)
        if i % 5 == 0:
            print(f"processed chunks={i} rows={funnel['all_rows']}", flush=True)

    rows = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=CTD_COLUMNS)
    rows["event_direction"] = rows["ctd_direction"]
    rows["pmid_list"] = rows["PubMedIDs"].map(lambda x: "|".join(sorted(set(split_pmids(x)))))

    group_cols = [
        "ChemicalName",
        "ChemicalName_norm",
        "ChemicalID_std",
        "CasRN",
        "GeneSymbol",
        "GeneSymbol_std",
        "GeneID_std",
        "event_direction",
    ]
    events = (
        rows[rows["event_direction"].isin(["up", "down"])]
        .groupby(group_cols, dropna=False)
        .agg(
            ctd_rows=("Interaction", "size"),
            direct_single_rows=("is_direct_single_expression", "sum"),
            environmental_like=("is_environmental_like", "max"),
            PubMedIDs=("pmid_list", lambda x: join_unique(list(x))),
            n_pmids=("pmid_list", lambda x: len(set("|".join([v for v in x if isinstance(v, str)]).split("|")) - {""})),
            example_interactions=("Interaction", lambda x: join_unique(list(x), sep=" || ", limit=3)),
            example_actions=("InteractionActions", lambda x: join_unique(list(x), sep=" || ", limit=3)),
            interaction_cell_line_hints=("interaction_cell_line_hint", lambda x: join_unique(list(x))),
        )
        .reset_index()
        .rename(columns={"event_direction": "external_direction"})
    )
    events["passes_main_ctd_filter"] = events["direct_single_rows"] > 0

    pair_conflict = (
        events.groupby(["ChemicalName", "ChemicalID_std", "CasRN", "GeneSymbol", "GeneID_std"], dropna=False)
        .agg(
            n_directions=("external_direction", "nunique"),
            directions=("external_direction", lambda x: "|".join(sorted(set(x)))),
            total_pmids=("PubMedIDs", lambda x: len(set("|".join([v for v in x if isinstance(v, str)]).split("|")) - {""})),
            total_rows=("ctd_rows", "sum"),
            has_main_filter_event=("passes_main_ctd_filter", "max"),
        )
        .reset_index()
    )
    pair_conflict["has_conflicting_directions"] = pair_conflict["n_directions"] > 1

    summary = {
        "ctd_file": str(CTD_FULL),
        "chunksize": chunksize,
        "funnel_counts": dict(funnel),
        "human_mrna_expression_event_rows": int(rows.shape[0]),
        "aggregated_direction_events": int(events.shape[0]),
        "main_filter_direction_events": int(events["passes_main_ctd_filter"].sum()),
        "compound_gene_pairs": int(pair_conflict.shape[0]),
        "conflicting_direction_pairs": int(pair_conflict["has_conflicting_directions"].sum()),
    }
    return events, pair_conflict, summary


def add_alignment(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    gene_info, gene_sequences = load_gene_maps()
    split_chem, split_gene = load_splits_metadata()
    lincs_chem = load_lincs_compound_map()

    out = events.copy()
    out = out.merge(
        gene_info[["GeneID_std", "gene_symbol", "gene_title", "feature_space", "has_sequence", "sequence_length"]],
        on="GeneID_std",
        how="left",
    )
    out["in_l1000_978"] = out["feature_space"].eq("landmark")
    out["gene_sequence"] = out["GeneID_std"].map(gene_sequences)
    out = out.merge(split_gene, on=["GeneID_std", "GeneSymbol_std"], how="left", suffixes=("", "_splits"))
    out["gene_sequence"] = out["gene_sequence"].fillna(out["gene_sequence_splits"])
    out = out.drop(columns=[c for c in ["gene_sequence_splits"] if c in out.columns])
    out["has_gene_sequence"] = out["gene_sequence"].notna() & out["gene_sequence"].astype(str).str.len().gt(0)

    out = out.merge(
        split_chem,
        on=["ChemicalID_std", "CasRN", "ChemicalName_norm"],
        how="left",
        suffixes=("", "_splits"),
    )
    out = out.merge(lincs_chem, on="ChemicalName_norm", how="left")
    out["smiles_source"] = ""
    out.loc[out["smiles"].notna() & out["smiles"].astype(str).str.len().gt(0), "smiles_source"] = "splits_v6_n2"
    use_lincs = out["smiles_source"].eq("") & out["lincs_canonical_smiles"].notna() & out["lincs_canonical_smiles"].astype(str).str.len().gt(0)
    out.loc[use_lincs, "smiles"] = out.loc[use_lincs, "lincs_canonical_smiles"]
    out.loc[use_lincs, "smiles_source"] = "lincs_compoundinfo_name_alias"
    out["standard_inchikey"] = out["smiles"].map(safe_inchikey)
    out["has_valid_smiles"] = out["standard_inchikey"].astype(str).str.len().gt(0)
    out["structure_qc_flag"] = "missing_or_unmapped"
    out.loc[out["has_valid_smiles"], "structure_qc_flag"] = "mapped_unreviewed"
    small_or_nonideal = out["ChemicalName"].astype(str).str.contains(
        r"ozone|formaldehyde|mercur|cadmium|arsenic|lead|nickel|chromium|cobalt|hydrogen peroxide",
        case=False,
        na=False,
    )
    out.loc[out["has_valid_smiles"] & small_or_nonideal, "structure_qc_flag"] = "mapped_but_poor_fragment_case"
    out["direct_predictable_current"] = (
        out["passes_main_ctd_filter"] & out["has_valid_smiles"] & out["has_gene_sequence"] & out["in_l1000_978"]
    )
    out["non_l1000_needs_sequence"] = out["passes_main_ctd_filter"] & ~out["in_l1000_978"]

    structure_qc = (
        out.groupby(["ChemicalName", "ChemicalID_std", "CasRN", "smiles_source", "structure_qc_flag"], dropna=False)
        .agg(
            direction_events=("external_direction", "size"),
            genes=("GeneSymbol", "nunique"),
            pmids=("PubMedIDs", lambda x: len(set("|".join([v for v in x if isinstance(v, str)]).split("|")) - {""})),
            standard_inchikey=("standard_inchikey", lambda x: next((v for v in x if isinstance(v, str) and v), "")),
            smiles=("smiles", lambda x: next((v for v in x if isinstance(v, str) and v), "")),
            environmental_like=("environmental_like", "max"),
        )
        .reset_index()
        .sort_values(["direction_events", "pmids"], ascending=False)
    )

    gene_qc = (
        out.groupby(["GeneSymbol", "GeneID_std", "in_l1000_978", "has_gene_sequence"], dropna=False)
        .agg(
            direction_events=("external_direction", "size"),
            chemicals=("ChemicalName", "nunique"),
            main_filter_events=("passes_main_ctd_filter", "sum"),
        )
        .reset_index()
        .sort_values(["main_filter_events", "direction_events"], ascending=False)
    )
    return out, structure_qc, gene_qc


def write_funnel(summary: dict, aligned: pd.DataFrame, conflict: pd.DataFrame) -> pd.DataFrame:
    rows = []
    counts = summary["funnel_counts"]
    for stage in [
        "all_rows",
        "human_rows",
        "human_mrna_rows",
        "human_mrna_expression_rows",
        "human_mrna_single_direction_rows",
        "human_mrna_direct_single_expression_rows",
    ]:
        rows.append({"stage": stage, "count": int(counts.get(stage, 0)), "level": "row"})
    rows.extend(
        [
            {"stage": "aggregated_direction_events", "count": int(aligned.shape[0]), "level": "event"},
            {
                "stage": "main_filter_direction_events",
                "count": int(aligned["passes_main_ctd_filter"].sum()),
                "level": "event",
            },
            {
                "stage": "main_filter_with_valid_smiles",
                "count": int((aligned["passes_main_ctd_filter"] & aligned["has_valid_smiles"]).sum()),
                "level": "event",
            },
            {
                "stage": "main_filter_l1000_gene",
                "count": int((aligned["passes_main_ctd_filter"] & aligned["in_l1000_978"]).sum()),
                "level": "event",
            },
            {
                "stage": "current_direct_predictable",
                "count": int(aligned["direct_predictable_current"].sum()),
                "level": "event",
            },
            {
                "stage": "non_l1000_main_filter_candidates",
                "count": int(aligned["non_l1000_needs_sequence"].sum()),
                "level": "event",
            },
            {
                "stage": "conflicting_compound_gene_pairs",
                "count": int(conflict["has_conflicting_directions"].sum()),
                "level": "pair",
            },
        ]
    )
    return pd.DataFrame(rows)


def build_pubmed_context_queue(aligned: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    candidates = aligned[
        aligned["direct_predictable_current"]
        & aligned["PubMedIDs"].notna()
        & aligned["has_valid_smiles"]
    ].copy()
    candidates["priority_score"] = (
        candidates["n_pmids"].fillna(0).astype(float).clip(upper=10)
        + 2.0 * candidates["environmental_like"].fillna(False).astype(int)
        + 2.0 * candidates["interaction_cell_line_hints"].astype(str).str.len().gt(0).astype(int)
        + 1.0 * candidates["structure_qc_flag"].eq("mapped_unreviewed").astype(int)
    )
    candidates = candidates.sort_values(["priority_score", "n_pmids", "ctd_rows"], ascending=False).head(max_rows)
    rows = []
    for _, row in candidates.iterrows():
        for pmid in split_pmids(row["PubMedIDs"]):
            rows.append(
                {
                    "ChemicalName": row["ChemicalName"],
                    "GeneSymbol": row["GeneSymbol"],
                    "GeneID_std": row["GeneID_std"],
                    "external_direction": row["external_direction"],
                    "PubMedID": pmid,
                    "n_pmids_for_event": row["n_pmids"],
                    "environmental_like": row["environmental_like"],
                    "interaction_cell_line_hints": row["interaction_cell_line_hints"],
                    "context_class": "needs_pubmed_review",
                    "cell_line": "",
                    "tissue": "",
                    "species": "",
                    "assay": "",
                    "dose": "",
                    "time": "",
                    "reported_direction": "",
                    "manual_review_status": "not_started",
                }
            )
    return pd.DataFrame(rows).drop_duplicates()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--pubmed-queue-events", type=int, default=300)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    events, conflict, summary = build_full_ctd_events(args.chunksize)
    aligned, structure_qc, gene_qc = add_alignment(events)
    funnel = write_funnel(summary, aligned, conflict)
    pubmed_queue = build_pubmed_context_queue(aligned, args.pubmed_queue_events)

    events.to_csv(OUT / "figure6_full_ctd_human_mrna_expression_events_unaligned.csv", index=False)
    aligned.to_csv(OUT / "figure6_full_ctd_human_mrna_expression_events.csv", index=False)
    aligned[aligned["direct_predictable_current"]].to_csv(
        OUT / "figure6_full_ctd_direct_predictable_candidates.csv", index=False
    )
    conflict.to_csv(OUT / "figure6_full_ctd_conflict_summary.csv", index=False)
    funnel.to_csv(OUT / "figure6_full_ctd_filter_funnel_summary.csv", index=False)
    structure_qc.to_csv(OUT / "figure6_full_ctd_structure_qc.csv", index=False)
    gene_qc.to_csv(OUT / "figure6_full_ctd_gene_universe_qc.csv", index=False)
    pubmed_queue.to_csv(OUT / "figure6_full_ctd_pubmed_context_audit_queue.csv", index=False)

    summary.update(
        {
            "aligned_direction_events": int(aligned.shape[0]),
            "current_direct_predictable_events": int(aligned["direct_predictable_current"].sum()),
            "current_direct_predictable_chemicals": int(
                aligned.loc[aligned["direct_predictable_current"], "ChemicalName"].nunique()
            ),
            "current_direct_predictable_genes": int(
                aligned.loc[aligned["direct_predictable_current"], "GeneSymbol"].nunique()
            ),
            "main_filter_with_valid_smiles": int((aligned["passes_main_ctd_filter"] & aligned["has_valid_smiles"]).sum()),
            "main_filter_l1000_events": int((aligned["passes_main_ctd_filter"] & aligned["in_l1000_978"]).sum()),
            "non_l1000_main_filter_candidates": int(aligned["non_l1000_needs_sequence"].sum()),
            "pubmed_context_queue_rows": int(pubmed_queue.shape[0]),
        }
    )
    with (OUT / "figure6_full_ctd_universe_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
