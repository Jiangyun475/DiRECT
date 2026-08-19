#!/usr/bin/env python3
"""Create a manual PubMed audit scaffold for Figure 6 v3 highlight events."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
HIGHLIGHTS = OUT / "figure6_environmental_highlight_events_v3_external_new.csv"


def split_pmids(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).replace(",", "|").split("|") if x.strip()]


def main() -> None:
    highlights = pd.read_csv(HIGHLIGHTS)
    rows = []
    for _, row in highlights.iterrows():
        for pmid in split_pmids(row.get("PubMedIDs", "")):
            rows.append(
                {
                    "case_no": int(row["case_no"]),
                    "event_key": row.get("event_key", ""),
                    "chemical": row["ChemicalName"],
                    "gene": row["GeneSymbol"],
                    "direct_direction": row["predicted_direction"],
                    "ctd_direction": row["external_direction"],
                    "audit_status": "pending_manual_review",
                    "pmid": pmid,
                    "species": "",
                    "cell_or_tissue": "",
                    "dose": "",
                    "time": "",
                    "assay": "",
                    "reported_readout": "",
                    "reported_direction": "",
                    "matches_direct_direction": "",
                    "matches_ctd_direction": "",
                    "context_compatibility": "",
                    "notes": "",
                    "ctd_interaction": row.get("Interaction", ""),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "figure6_highlight_pubmed_manual_audit_scaffold.csv", index=False)
    summary = (
        out.groupby(["case_no", "chemical", "gene", "direct_direction", "ctd_direction"])
        .agg(n_pmids=("pmid", "nunique"))
        .reset_index()
    )
    summary.to_csv(OUT / "figure6_highlight_pubmed_manual_audit_summary.csv", index=False)
    print(f"Wrote {len(out)} PMID rows for {summary.shape[0]} highlight events.")


if __name__ == "__main__":
    main()
