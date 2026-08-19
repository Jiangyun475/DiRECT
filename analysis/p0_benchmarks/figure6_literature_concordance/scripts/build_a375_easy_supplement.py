#!/usr/bin/env python3
"""Build an A375 easy-supplement shard from local exact-cell CTD/PubMed matches.

This script intentionally ignores DIRECT prediction columns and reads only the
local exact-cell literature event-match table. The output is still "unfrozen":
rows marked here should receive full-text/table checks before any formal freeze.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
FOLDER = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_literature_concordance"
EXT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"

CURRENT = FOLDER / "data/frozen/event_table_candidate_94_unfrozen.csv"
MATCHES = EXT / "figure6_full_ctd_exact_cellline_pubmed_event_matches_fullpmid.csv"

OUT_SHARD = FOLDER / "data/reviewer_B/events_B_A375_easy5_strict_supp.csv"
OUT_CAND = FOLDER / "data/candidate_pmids/candidates_B_A375_easy5_strict_supp.csv"
OUT_RESERVE = FOLDER / "data/candidate_pmids/candidates_B_A375_easy5_strict_reserve.csv"
OUT_MERGED = FOLDER / "data/frozen/event_table_candidate_118_A375_easy5_strict_unfrozen.csv"


MERGE_KEYS = {
    # PMID 17103032: exact A375 title; abstract confirms DNA microarray and
    # differential expression. AKT1 is already present in candidate_94.
    ("17103032", "Arbutin", "ARFIP2"),
    ("17103032", "Arbutin", "ARHGEF2"),
    ("17103032", "Arbutin", "FBXO11"),
    ("17103032", "Arbutin", "HTATSF1"),
    ("17103032", "Arbutin", "INPP4B"),
    ("17103032", "Arbutin", "JUN"),
    ("17103032", "Arbutin", "PIN1"),
    ("17103032", "Arbutin", "POLE2"),
    ("17103032", "Arbutin", "PRKX"),
    ("17103032", "Arbutin", "SCCPDH"),
    ("17103032", "Arbutin", "TES"),
    ("17103032", "Arbutin", "TGFB3"),
    ("17103032", "Arbutin", "TRAM2"),
    # PMID 22321511: exact human melanoma/A375 CTD mRNA interactions.
    ("22321511", "Thiostrepton", "CCND1"),
    ("22321511", "Thiostrepton", "CDKN1A"),
    ("22321511", "Thiostrepton", "GADD45A"),
    ("22321511", "Thiostrepton", "HMOX1"),
    ("22321511", "Thiostrepton", "HSPA1A"),
    ("22321511", "Thiostrepton", "HSPA4"),
    ("22321511", "Thiostrepton", "HSPA8"),
    ("22321511", "Thiostrepton", "HSPB1"),
    ("22321511", "Thiostrepton", "HSPD1"),
    ("22321511", "Thiostrepton", "IL1B"),
    ("22321511", "Thiostrepton", "TP53"),
}


RESERVE_PMIDS = {
    "38460933",  # local manual audit: accession and single-compound context need review
    "25477506",  # title centers on aurin; celastrol/geldanamycin rows need full-text check
    "14512786",  # PPARG direction should be checked in full text before inclusion
    "28868958",  # abstract does not directly expose BCL2 mRNA direction
}


def assay_for(pmid: str) -> str:
    if pmid == "17103032":
        return "microarray"
    if pmid == "22321511":
        return "microarray"
    return "qPCR"


def fig_ref_for(pmid: str) -> str:
    if pmid == "17103032":
        return "CTD curated mRNA interaction; paper abstract confirms A375 DNA microarray"
    if pmid == "22321511":
        return "CTD curated mRNA interaction; exact A375 melanoma paper"
    return "CTD curated mRNA interaction; exact A375 PubMed match"


def note_for(pmid: str) -> str:
    if pmid == "17103032":
        return "A375 exact-cell DNA microarray paper; CTD supplies gene-level mRNA direction; full-text/table check before freeze."
    if pmid == "22321511":
        return "A375 human melanoma study; CTD supplies gene-level mRNA direction; full-text/table check before freeze."
    return "A375 exact-cell CTD mRNA interaction; full-text/table check before freeze."


def compound_in_training(name: str) -> str:
    # The current overlap file contains none of these added A375 compounds.
    return "N"


def main() -> None:
    current = pd.read_csv(CURRENT, dtype=str)
    matches = pd.read_csv(MATCHES, dtype=str).fillna("")
    matches = matches[matches["literature_cell"].eq("A375")].copy()

    existing_keys = set(
        zip(
            current["compound_name"].str.lower(),
            current["gene_symbol"].str.upper(),
            current["cell_line"],
        )
    )

    rows = []
    for pmid, compound, gene in sorted(MERGE_KEYS):
        hit = matches[
            matches["pmid"].eq(pmid)
            & matches["ChemicalName"].eq(compound)
            & matches["GeneSymbol"].eq(gene)
        ]
        if len(hit) != 1:
            raise RuntimeError(f"Expected one local match for {(pmid, compound, gene)}, got {len(hit)}")
        r = hit.iloc[0]
        key = (compound.lower(), gene.upper(), "A375")
        if key in existing_keys:
            continue
        rows.append(r)

    max_id = max(int(str(x)[2:]) for x in current["event_id"] if str(x).startswith("LC"))
    out_rows = []
    cand_rows = []
    for offset, r in enumerate(rows, start=1):
        eid = f"LC{max_id + offset:04d}"
        pmid = str(r["pmid"])
        compound = str(r["ChemicalName"])
        gene = str(r["GeneSymbol"])
        out_rows.append(
            {
                "event_id": eid,
                "pmid": pmid,
                "supporting_pmids": "",
                "compound_name": compound,
                "inchikey": r["standard_inchikey"],
                "smiles": r["smiles"],
                "smiles_source": f"local exact-cell CTD match; {r['structure_qc_flag']}",
                "cell_line": "A375",
                "gene_symbol": gene,
                "readout_type": assay_for(pmid),
                "dose": "not stated",
                "time": "not stated",
                "lit_direction": str(r["external_direction"]).lower(),
                "evidence_quote": r["example_interactions"],
                "fig_table_ref": fig_ref_for(pmid),
                "reviewer": "B",
                "date_extracted": "2026-06-25",
                "compound_in_training": compound_in_training(compound),
                "gene_predictable": "Y",
                "notes": note_for(pmid),
                "direct_pred_direction": "",
                "direct_confidence": "",
                "match": "",
            }
        )
        cand_rows.append(
            {
                "pmid": pmid,
                "source": "local CTD exact-cell PubMed event match",
                "query_or_ctd_record": r["example_interactions"],
                "compound_name": compound,
                "gene_symbol": gene,
                "cell_line": "A375",
                "year": r["pmid_year"],
                "screened_status": "accepted_unfrozen_easy5",
                "exclude_reason": "",
                "reviewer": "B",
            }
        )

    shard = pd.DataFrame(out_rows, columns=current.columns)
    merged = pd.concat([current, shard], ignore_index=True)

    reserve = matches[matches["pmid"].isin(RESERVE_PMIDS)].copy()
    reserve = reserve[
        [
            "pmid",
            "pmid_title",
            "pmid_year",
            "ChemicalName",
            "GeneSymbol",
            "external_direction",
            "example_interactions",
            "structure_qc_flag",
            "standard_inchikey",
            "smiles",
        ]
    ]
    reserve["screened_status"] = "reserve_needs_manual_fulltext_or_accession_check"
    reserve["reviewer"] = "B"

    OUT_SHARD.parent.mkdir(parents=True, exist_ok=True)
    OUT_CAND.parent.mkdir(parents=True, exist_ok=True)
    shard.to_csv(OUT_SHARD, index=False)
    pd.DataFrame(cand_rows).to_csv(OUT_CAND, index=False)
    reserve.to_csv(OUT_RESERVE, index=False)
    merged.to_csv(OUT_MERGED, index=False)

    print(f"wrote shard: {OUT_SHARD} ({len(shard)} rows)")
    print(f"wrote candidates: {OUT_CAND} ({len(cand_rows)} rows)")
    print(f"wrote reserve: {OUT_RESERVE} ({len(reserve)} rows)")
    print(f"wrote merged: {OUT_MERGED} ({len(merged)} rows)")
    print("A375 rows:", int((merged["cell_line"] == "A375").sum()))
    print("added by PMID:")
    print(shard.groupby(["pmid", "compound_name", "lit_direction"]).size().to_string())


if __name__ == "__main__":
    main()
