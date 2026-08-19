#!/usr/bin/env python3
"""Validate a literature-concordance event table against PROTOCOL_CN.md boundary conditions.

Usage:
    python validate_event_table.py <events.csv> [--gene-info <gene_info.csv>] [--frozen]

Checks (ERROR = must fix; WARN = review):
  - required columns present
  - cell_line in {A375, A549, HT29, MCF7}
  - lit_direction in {up, down}
  - readout_type is an mRNA-level assay
  - gene_symbol in the DIRECT-predictable set (landmark & has_sequence)
  - inchikey / smiles / evidence_quote / fig_table_ref non-empty
  - event_id unique
  - compound_in_training / gene_predictable in {Y, N}
  - --frozen: DIRECT columns must be EMPTY before freeze (pre-registration guard)
Prints a funnel summary (counts, up/down balance, per cell line).
"""
import argparse
import csv
import os
import sys

CELLS = {"A375", "A549", "HT29", "MCF7"}
DIRECTIONS = {"up", "down"}
MRNA_ASSAYS = {"rnaseq", "rna-seq", "rna seq", "microarray", "qpcr", "rt-pcr",
               "rtpcr", "northern", "nanostring"}
REQUIRED = [
    "event_id", "pmid", "compound_name", "inchikey", "smiles", "smiles_source",
    "cell_line", "gene_symbol", "readout_type", "lit_direction",
    "evidence_quote", "fig_table_ref", "reviewer", "date_extracted",
    "compound_in_training", "gene_predictable",
]
DIRECT_COLS = ["direct_pred_direction", "direct_confidence", "match"]

DEFAULT_GENE_INFO = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..",
                 "03_DATA", "metadata", "gene_info.csv")
)


def load_predictable_genes(path):
    genes = set()
    if not os.path.exists(path):
        print(f"WARN: gene_info not found at {path}; skipping gene-eligibility check")
        return None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("feature_space") == "landmark" and str(row.get("has_sequence")).strip() == "True":
                genes.add(row["gene_symbol"].strip().upper())
    return genes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events")
    ap.add_argument("--gene-info", default=DEFAULT_GENE_INFO)
    ap.add_argument("--frozen", action="store_true",
                    help="enforce that DIRECT columns are empty (pre-freeze check)")
    args = ap.parse_args()

    genes = load_predictable_genes(args.gene_info)
    errors, warns = [], []

    with open(args.events, newline="") as f:
        rows = list(csv.DictReader(f))
        cols = rows[0].keys() if rows else []

    missing = [c for c in REQUIRED if c not in cols]
    if missing:
        print(f"ERROR: missing required columns: {missing}")
        sys.exit(1)

    seen_ids = set()
    n_up = n_down = 0
    per_cell = {}

    for i, r in enumerate(rows, start=2):  # row 1 = header
        eid = (r.get("event_id") or "").strip()
        tag = f"row {i} ({eid or 'NO_ID'})"

        if not eid:
            errors.append(f"{tag}: empty event_id")
        elif eid in seen_ids:
            errors.append(f"{tag}: duplicate event_id")
        seen_ids.add(eid)

        cell = (r.get("cell_line") or "").strip()
        if cell not in CELLS:
            errors.append(f"{tag}: cell_line '{cell}' not in {sorted(CELLS)}")
        per_cell[cell] = per_cell.get(cell, 0) + 1

        d = (r.get("lit_direction") or "").strip().lower()
        if d not in DIRECTIONS:
            errors.append(f"{tag}: lit_direction '{d}' not in {sorted(DIRECTIONS)}")
        else:
            n_up += d == "up"
            n_down += d == "down"

        assay = (r.get("readout_type") or "").strip().lower()
        if assay.replace("_", "-") not in MRNA_ASSAYS:
            warns.append(f"{tag}: readout_type '{assay}' not a recognized mRNA assay — verify it is mRNA-level")

        g = (r.get("gene_symbol") or "").strip().upper()
        if not g:
            errors.append(f"{tag}: empty gene_symbol")
        elif genes is not None and g not in genes:
            errors.append(f"{tag}: gene_symbol '{g}' NOT in predictable set (906 landmark+seq)")

        for fld in ("inchikey", "smiles", "evidence_quote", "fig_table_ref"):
            if not (r.get(fld) or "").strip():
                errors.append(f"{tag}: empty {fld}")

        for fld in ("compound_in_training", "gene_predictable"):
            v = (r.get(fld) or "").strip().upper()
            if v not in {"Y", "N"}:
                errors.append(f"{tag}: {fld} must be Y/N, got '{v}'")

        if args.frozen:
            for c in DIRECT_COLS:
                if (r.get(c) or "").strip():
                    errors.append(f"{tag}: DIRECT column '{c}' must be EMPTY before freeze")

    print(f"\n=== FUNNEL ===")
    print(f"total events: {len(rows)}")
    print(f"up: {n_up}   down: {n_down}")
    print(f"per cell line: {per_cell}")
    print(f"\n=== {len(errors)} ERROR(S), {len(warns)} WARNING(S) ===")
    for e in errors:
        print("ERROR:", e)
    for w in warns:
        print("WARN :", w)

    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
