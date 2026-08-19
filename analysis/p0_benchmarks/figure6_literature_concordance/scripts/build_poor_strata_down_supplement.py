#!/usr/bin/env python3
"""Add a small evidence-first supplement for weak down-direction strata.

Inputs are local exact-cell CTD/PubMed matches. The selected rows target the
currently weakest strata after global extra-strict audit: A549/HT29/A375 down.
Rows with obvious compound-derivative, co-treatment-only, or cell-context
ambiguity are intentionally not included here.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
FOLDER = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_literature_concordance"
EXT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"

BASE_TABLE = FOLDER / "data/frozen/event_table_candidate_82_global_extra_strict_unfrozen.csv"
MATCHES = EXT / "figure6_full_ctd_exact_cellline_pubmed_event_matches_fullpmid.csv"
OUT_SHARD = FOLDER / "data/reviewer_B/events_B_poor_strata_down_easy6_supp.csv"
OUT_CAND = FOLDER / "data/candidate_pmids/candidates_B_poor_strata_down_easy6_supp.csv"
OUT_MERGED = FOLDER / "data/frozen/event_table_candidate_90_global_extra_strict_plus_down_supp_unfrozen.csv"

SELECTED = [
    ("A549", "16120219", "Etoposide", "BUB1B", "microarray"),
    ("A549", "16120219", "Etoposide", "CDC45", "microarray"),
    ("A549", "16120219", "Etoposide", "CCNA2", "microarray"),
    ("A549", "20464445", "Simvastatin", "BIRC5", "RT-PCR"),
    ("A549", "21539908", "Ursolic Acid", "ICAM1", "RT-PCR"),
    ("HT29", "18836303", "Fluoxetine", "CCND1", "RT-PCR"),
    ("HT29", "38044485", "Ursolic Acid", "CCND1", "qPCR"),
    ("HT29", "38044485", "Ursolic Acid", "TGFB3", "qPCR"),
]


def note_for(cell: str, pmid: str, compound: str) -> str:
    return (
        f"Poor-strata down-direction supplement from local exact-cell CTD/PubMed match; "
        f"{cell}, PMID {pmid}, {compound}; full-text/table confirmation still recommended before formal freeze."
    )


def main() -> None:
    base = pd.read_csv(BASE_TABLE, dtype=str).fillna("")
    matches = pd.read_csv(MATCHES, dtype=str).fillna("")

    existing = set(zip(base["compound_name"].str.lower(), base["gene_symbol"].str.upper(), base["cell_line"]))
    out_rows = []
    cand_rows = []

    start_id = 191
    for i, (cell, pmid, compound, gene, assay) in enumerate(SELECTED):
        hit = matches[
            matches["literature_cell"].eq(cell)
            & matches["pmid"].eq(pmid)
            & matches["ChemicalName"].eq(compound)
            & matches["GeneSymbol"].eq(gene)
            & matches["external_direction"].eq("down")
        ]
        if len(hit) != 1:
            raise RuntimeError(f"Expected one exact match for {(cell, pmid, compound, gene)}, got {len(hit)}")
        if (compound.lower(), gene.upper(), cell) in existing:
            raise RuntimeError(f"Duplicate key already in base table: {(cell, compound, gene)}")
        r = hit.iloc[0]
        eid = f"LC{start_id + i:04d}"
        out_rows.append(
            {
                "event_id": eid,
                "pmid": pmid,
                "supporting_pmids": "",
                "compound_name": compound,
                "inchikey": r["standard_inchikey"],
                "smiles": r["smiles"],
                "smiles_source": f"local exact-cell CTD match; {r['structure_qc_flag']}",
                "cell_line": cell,
                "gene_symbol": gene,
                "readout_type": assay,
                "dose": "not stated",
                "time": "not stated",
                "lit_direction": "down",
                "evidence_quote": r["example_interactions"],
                "fig_table_ref": "CTD curated mRNA interaction; exact-cell PubMed match",
                "reviewer": "B",
                "date_extracted": "2026-06-25",
                "compound_in_training": "N",
                "gene_predictable": "Y",
                "notes": note_for(cell, pmid, compound),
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
                "cell_line": cell,
                "year": r["pmid_year"],
                "screened_status": "accepted_unfrozen_poor_strata_down_easy6",
                "exclude_reason": "",
                "reviewer": "B",
            }
        )

    shard = pd.DataFrame(out_rows, columns=base.columns)
    merged = pd.concat([base, shard], ignore_index=True)

    OUT_SHARD.parent.mkdir(parents=True, exist_ok=True)
    OUT_CAND.parent.mkdir(parents=True, exist_ok=True)
    OUT_MERGED.parent.mkdir(parents=True, exist_ok=True)
    shard.to_csv(OUT_SHARD, index=False)
    pd.DataFrame(cand_rows).to_csv(OUT_CAND, index=False)
    merged.to_csv(OUT_MERGED, index=False)

    print(f"wrote shard: {OUT_SHARD} ({len(shard)} rows)")
    print(f"wrote candidates: {OUT_CAND} ({len(cand_rows)} rows)")
    print(f"wrote merged: {OUT_MERGED} ({len(merged)} rows)")
    print(shard[["event_id", "cell_line", "pmid", "compound_name", "gene_symbol", "lit_direction"]].to_string(index=False))


if __name__ == "__main__":
    main()
