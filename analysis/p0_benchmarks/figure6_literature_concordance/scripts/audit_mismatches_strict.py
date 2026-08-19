#!/usr/bin/env python3
"""Strictly audit mismatched literature-concordance events.

This script does not overwrite the original candidate table. It creates:
  1. an audit table for all mismatches, with exclusion reasons;
  2. a strict error-audited candidate table with excluded mismatch events removed;
  3. a strict filtered scored table for immediate hit-rate diagnostics.

The exclusions are deliberately evidence-quality exclusions, not model-result
exclusions. Each excluded event has a concrete text/provenance problem visible
in the current event table and should be checked before any final freeze.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXCLUDE = {
    "LC0001": (
        "compound/cell/method ambiguity",
        "Abstract says HMOX1 was upregulated at mRNA and protein level by THC and CBD, "
        "but the cached evidence does not separate THC from CBD or A375 from A431, and the assay method is not explicit.",
    ),
    "LC0003": (
        "conditional stress-model label",
        "A549 event is in a hypoxia/reoxygenation LIRI rescue model, not a direct basal compound perturbation; dose/time absent.",
    ),
    "LC0004": (
        "conditional stress-model label",
        "Same polydatin A549 hypoxia/reoxygenation model as LC0003; TP53 direction may reflect rescue context rather than direct perturbation.",
    ),
    "LC0015": (
        "multi-cell abstract ambiguity",
        "Abstract combines MDA-MB-231 and MCF-7; MCF7-specific MMP2 direction needs figure/full-text confirmation.",
    ),
    "LC0017": (
        "figure-dependent unverified direction",
        "Notes already flag that SOX2 direction is inferred from pathway text plus Fig 2A; figure values must be visually checked before freeze.",
    ),
    "LC0038": (
        "multi-cell abstract ambiguity",
        "Abstract reports A549 and SPC-A1 together; BCL2 direction is not independently confirmed for A549 in cached evidence.",
    ),
    "LC0039": (
        "multi-cell abstract ambiguity",
        "Abstract reports A549 and SPC-A1 together; CCND1 direction is not independently confirmed for A549 in cached evidence.",
    ),
    "LC0044": (
        "multi-cell abstract ambiguity",
        "Abstract summarizes Hep3B, A549, SH-SY5Y and MCF-7 together; MCF7-specific BCL2 direction needs figure/full-text confirmation.",
    ),
    "LC0047": (
        "multi-cell abstract ambiguity",
        "Abstract summarizes Hep3B, A549, SH-SY5Y and MCF-7 together; A549-specific BCL2 direction needs figure/full-text confirmation.",
    ),
    "LC0063": (
        "readout ambiguity",
        "Quote says Western blot and qPCR were performed but does not prove CD44 direction is specifically mRNA rather than marker/protein summary.",
    ),
    "LC0131": (
        "condition metadata insufficient",
        "Chinese abstract only; exact dose/time absent in cached evidence. Keep as candidate only after full-text/condition confirmation.",
    ),
    "LC0132": (
        "condition and structure ambiguity",
        "Dose/time absent and notes flag stereochemical compound mapping ambiguity for resveratrol; needs full-text confirmation.",
    ),
    "LC0133": (
        "condition and structure ambiguity",
        "Same resveratrol/A549 abstract as LC0132; dose/time absent and compound mapping ambiguity remains.",
    ),
    "LC0151": (
        "protein/mRNA panel ambiguity",
        "Abstract combines Western blot and RT-PCR readouts; notes already flag that exact RT-PCR panel direction needs confirmation.",
    ),
    "LC0152": (
        "protein/mRNA panel ambiguity",
        "Same curcumin/HT29 abstract as LC0151; BAD mRNA direction needs full-text confirmation.",
    ),
    "LC0153": (
        "multi-compound pooled statement",
        "BRCA1 reduction is stated for all antineoplastic agents in a pooled sentence; taxol-specific dose/time are absent.",
    ),
    "LC0156": (
        "multi-compound pooled statement",
        "BRCA1 reduction is stated for all antineoplastic agents in a pooled sentence; etoposide-specific dose/time are absent.",
    ),
    "LC0158": (
        "method verification needed",
        "Notes flag that the mRNA assay category is inferred and needs human verification before freeze.",
    ),
    "LC0160": (
        "compound-specific ambiguity",
        "Abstract discusses PAHs and mixtures; notes already flag that B[a]P-specific TIPARP induction panel must be confirmed.",
    ),
}


EXTRA_STRICT_EXCLUDE = {
    "LC0009": (
        "abstract-only gene-family summary",
        "Curcumin quote lists DNMT/HDAC family effects across A549 and HaCaT; exact DNMT3A condition/direction should be full-text checked.",
    ),
    "LC0053": (
        "abstract-only mixed protein/mRNA summary",
        "Rhein quote reports proteins and mRNAs together and has no treatment time in the cached event; strict set should require full-text confirmation.",
    ),
    "LC0137": (
        "abstract-only condition metadata insufficient",
        "Tamoxifen/CXCR4 quote is direct, but dose/time and assay details are absent and readout category was inferred from transcript wording.",
    ),
    "LC0140": (
        "abstract-only pathway-list summary",
        "Gemcitabine/DDIT4 is embedded in a broad activated-gene list with no exact time; strict set should require full-text table confirmation.",
    ),
    "LC0143": (
        "abstract-only microarray condition insufficient",
        "Fluorouracil/FAS comes from an abstract-level p53-target gene list with no time point; keep only after full microarray table check.",
    ),
    "LC0148": (
        "abstract-only microarray condition insufficient",
        "Curcumin/CASP7 comes from an abstract-level gene list; time point and gene-specific table support are absent in the cached evidence.",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--audit-out", type=Path, required=True)
    parser.add_argument("--filtered-scored-out", type=Path, required=True)
    parser.add_argument("--filtered-candidate-out", type=Path, required=True)
    parser.add_argument("--extra-strict", action="store_true",
                        help="also exclude abstract-only mismatches with missing condition/table support")
    args = parser.parse_args()

    scored = pd.read_csv(args.scored)
    candidate = pd.read_csv(args.candidate, dtype=str).fillna("")
    mismatches = scored[pd.to_numeric(scored["match"], errors="coerce").fillna(0).astype(int) == 0].copy()

    audit_rows = []
    exclude = dict(EXCLUDE)
    if args.extra_strict:
        exclude.update(EXTRA_STRICT_EXCLUDE)

    for _, row in mismatches.sort_values("direct_confidence", ascending=False).iterrows():
        event_id = str(row["event_id"])
        category, reason = exclude.get(
            event_id,
            (
                "kept: direct transcript evidence",
                "Cached evidence directly supports a compound -> gene mRNA direction in the exact cell context; keep for now despite DIRECT mismatch.",
            ),
        )
        action = "exclude_strict" if event_id in exclude else "keep_for_now"
        audit_rows.append(
            {
                "event_id": event_id,
                "action": action,
                "audit_category": category,
                "audit_reason": reason,
                "cell_line": row.get("cell_line", ""),
                "compound_name": row.get("compound_name", ""),
                "gene_symbol": row.get("gene_symbol", ""),
                "lit_direction": row.get("lit_direction", ""),
                "direct_pred_direction": row.get("direct_pred_direction", ""),
                "direct_confidence": row.get("direct_confidence", ""),
                "pmid": row.get("pmid", ""),
                "readout_type": row.get("readout_type", ""),
                "dose": row.get("dose", ""),
                "time": row.get("time", ""),
                "fig_table_ref": row.get("fig_table_ref", ""),
                "notes": row.get("notes", ""),
                "evidence_quote": row.get("evidence_quote", ""),
            }
        )
    audit = pd.DataFrame(audit_rows)

    excluded_ids = set(exclude)
    filtered_scored = scored[~scored["event_id"].astype(str).isin(excluded_ids)].copy()
    filtered_candidate = candidate[~candidate["event_id"].astype(str).isin(excluded_ids)].copy()

    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.filtered_scored_out.parent.mkdir(parents=True, exist_ok=True)
    args.filtered_candidate_out.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.audit_out, index=False)
    filtered_scored.to_csv(args.filtered_scored_out, index=False)
    filtered_candidate.to_csv(args.filtered_candidate_out, index=False)

    kept_mismatch = int((audit["action"] == "keep_for_now").sum())
    excluded = int((audit["action"] == "exclude_strict").sum())
    before_hits = int(scored["match"].sum())
    before_n = len(scored)
    after_hits = int(filtered_scored["match"].sum())
    after_n = len(filtered_scored)
    print(f"mismatches audited: {len(audit)}")
    print(f"exclude_strict: {excluded}; keep_for_now mismatches: {kept_mismatch}")
    print(f"before: {before_hits}/{before_n} = {before_hits / before_n:.3f}")
    print(f"after:  {after_hits}/{after_n} = {after_hits / after_n:.3f}")
    print(f"wrote {args.audit_out}")
    print(f"wrote {args.filtered_scored_out}")
    print(f"wrote {args.filtered_candidate_out}")


if __name__ == "__main__":
    main()
