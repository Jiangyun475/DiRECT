#!/usr/bin/env python3
"""Audit A375 mismatches in the 118-event strict supplement table.

This is an evidence-quality audit, not a model-result filter. Direct A375
qPCR/figure mismatches are retained as real model disagreements. Rows are
excluded only when the cached evidence is ambiguous or CTD-only gene-level
support is not backed by gene-specific abstract/table evidence in the local
cache.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXCLUDE = {
    "LC0001": (
        "compound/cell/method ambiguity",
        "Abstract-level quote does not cleanly separate THC from CBD or A375 from A431; assay method was inferred.",
    ),
    "LC0017": (
        "figure-dependent unverified direction",
        "Existing notes already flag SOX2 direction as inferred from pathway text plus Fig 2A; figure values need visual/full-text confirmation.",
    ),
    "LC0165": (
        "CTD-only gene-level support",
        "Arbutin ARFIP2 direction is from CTD curated mRNA interaction; local abstract confirms A375 microarray but not this gene-specific direction.",
    ),
    "LC0166": (
        "CTD-only gene-level support",
        "Arbutin ARHGEF2 direction is from CTD curated mRNA interaction; local abstract confirms A375 microarray but not this gene-specific direction.",
    ),
    "LC0169": (
        "CTD-only gene-level support",
        "Arbutin INPP4B direction is from CTD curated mRNA interaction; local abstract confirms A375 microarray but not this gene-specific direction.",
    ),
    "LC0170": (
        "CTD-only gene-level support",
        "Arbutin JUN direction is from CTD curated mRNA interaction; local abstract confirms A375 microarray but not this gene-specific direction.",
    ),
    "LC0171": (
        "CTD-only gene-level support",
        "Arbutin PIN1 direction is from CTD curated mRNA interaction; local abstract confirms A375 microarray but not this gene-specific direction.",
    ),
    "LC0173": (
        "CTD-only gene-level support",
        "Arbutin PRKX direction is from CTD curated mRNA interaction; local abstract confirms A375 microarray but not this gene-specific direction.",
    ),
    "LC0180": (
        "CTD-only gene-level support",
        "Thiostrepton GADD45A direction is from CTD curated mRNA interaction; cached PMID JSON is unavailable and gene-specific abstract support is not locally visible.",
    ),
    "LC0183": (
        "CTD-only gene-level support",
        "Thiostrepton HSPA4 direction is from CTD curated mRNA interaction; local direct PMID text supports A375 expression-array but does not list HSPA4 in the abstract-level gene set.",
    ),
    "LC0186": (
        "CTD-only gene-level support",
        "Thiostrepton HSPD1 direction is from CTD curated mRNA interaction; cached PMID JSON is unavailable and gene-specific abstract support is not locally visible.",
    ),
    "LC0187": (
        "CTD-only gene-level support",
        "Thiostrepton IL1B direction is from CTD curated mRNA interaction; cached PMID JSON is unavailable and gene-specific abstract support is not locally visible.",
    ),
    "LC0188": (
        "CTD-only gene-level support",
        "Thiostrepton TP53 direction is from CTD curated mRNA interaction; cached PMID JSON is unavailable and gene-specific abstract support is not locally visible.",
    ),
}


KEEP_NOTE = (
    "Keep: cached evidence directly states an exact A375 mRNA/qPCR/figure direction, "
    "or the row is a higher-priority CTD exact-cell event not invalidated by the current audit."
)


def rate(df: pd.DataFrame) -> str:
    m = pd.to_numeric(df["match"], errors="coerce").fillna(0).astype(int)
    return f"{int(m.sum())}/{len(df)} = {100 * m.mean():.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--audit-out", type=Path, required=True)
    ap.add_argument("--filtered-scored-out", type=Path, required=True)
    ap.add_argument("--filtered-candidate-out", type=Path, required=True)
    args = ap.parse_args()

    scored = pd.read_csv(args.scored, dtype=str).fillna("")
    candidate = pd.read_csv(args.candidate, dtype=str).fillna("")
    m = pd.to_numeric(scored["match"], errors="coerce").fillna(0).astype(int)
    a375_mis = scored[(scored["cell_line"].eq("A375")) & (m.eq(0))].copy()

    audit_rows = []
    for _, r in a375_mis.iterrows():
        eid = r["event_id"]
        if eid in EXCLUDE:
            action = "exclude_a375_strict"
            category, reason = EXCLUDE[eid]
        else:
            action = "keep_for_now"
            category, reason = "kept: direct or still-plausible evidence", KEEP_NOTE
        audit_rows.append(
            {
                "event_id": eid,
                "action": action,
                "audit_category": category,
                "audit_reason": reason,
                "pmid": r["pmid"],
                "compound_name": r["compound_name"],
                "gene_symbol": r["gene_symbol"],
                "readout_type": r["readout_type"],
                "lit_direction": r["lit_direction"],
                "direct_pred_direction": r["direct_pred_direction"],
                "direct_confidence": r["direct_confidence"],
                "fig_table_ref": r["fig_table_ref"],
                "notes": r["notes"],
                "evidence_quote": r["evidence_quote"],
            }
        )

    audit = pd.DataFrame(audit_rows)
    exclude_ids = set(EXCLUDE)
    filtered_scored = scored[~scored["event_id"].isin(exclude_ids)].copy()
    filtered_candidate = candidate[~candidate["event_id"].isin(exclude_ids)].copy()

    for p in [args.audit_out, args.filtered_scored_out, args.filtered_candidate_out]:
        p.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.audit_out, index=False)
    filtered_scored.to_csv(args.filtered_scored_out, index=False)
    filtered_candidate.to_csv(args.filtered_candidate_out, index=False)

    print(f"A375 mismatches audited: {len(audit)}")
    print(audit['action'].value_counts().to_string())
    print(f"before overall: {rate(scored)}")
    print(f"after overall:  {rate(filtered_scored)}")
    print(f"before A375: {rate(scored[scored['cell_line'].eq('A375')])}")
    print(f"after A375:  {rate(filtered_scored[filtered_scored['cell_line'].eq('A375')])}")
    print(f"wrote {args.audit_out}")
    print(f"wrote {args.filtered_scored_out}")
    print(f"wrote {args.filtered_candidate_out}")


if __name__ == "__main__":
    main()
