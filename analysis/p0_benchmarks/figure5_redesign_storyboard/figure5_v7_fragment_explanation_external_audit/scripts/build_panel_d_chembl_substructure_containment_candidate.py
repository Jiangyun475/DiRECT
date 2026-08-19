#!/usr/bin/env python3
"""ChEMBL substructure-containment audit for Figure 5D candidates.

This audit asks the structure-level question:

    How many ChEMBL molecules contain the selected fragment/query used to
    represent each unsupervised DIRECT structure group?

It is intentionally different from the earlier full-compound exact-match audit,
which asked whether the complete DIRECT compound structure itself appears in
ChEMBL.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/figure5_v7_fragment_explanation_external_audit"
DATA = HERE / "data"
OUT = DATA / "chembl_substructure_containment_candidate"
OUT.mkdir(parents=True, exist_ok=True)

PANEL_C = DATA / "panel_c_unsupervised_structure_groups_candidate.csv"
CHEMBL_DB = Path("/home/data/jiangyun/tmp/chembl36_sqlite/chembl_36/chembl_36_sqlite/chembl_36.db")


def dump_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_query(fragment: str) -> Chem.Mol | None:
    """Use SMARTS first because selected fragments can be incomplete aromatic pieces."""
    query = Chem.MolFromSmarts(str(fragment))
    if query is not None:
        return query
    mol = Chem.MolFromSmiles(str(fragment), sanitize=False)
    if mol is None:
        return None
    return Chem.MolFromSmarts(Chem.MolToSmarts(mol))


def load_queries() -> pd.DataFrame:
    panel = pd.read_csv(PANEL_C).copy()
    rows = []
    for row in panel.itertuples(index=False):
        query = build_query(row.representative_fragment_smiles)
        rows.append(
            {
                "structure_group": row.structure_group,
                "cluster_rank": int(row.cluster_rank),
                "cluster_id": int(row.cluster_id),
                "direction": row.direction,
                "n_events": int(row.n_events),
                "log_odds_ratio_up": float(row.log_odds_ratio_up),
                "posthoc_label": row.posthoc_label,
                "representative_fragment_smiles": row.representative_fragment_smiles,
                "query_smarts": Chem.MolToSmarts(query) if query is not None else None,
                "query_valid": query is not None,
                "_query_mol": query,
            }
        )
    return pd.DataFrame(rows)


def iter_chembl_chunks(chunk_size: int = 100_000):
    if not CHEMBL_DB.exists():
        raise FileNotFoundError(f"Missing ChEMBL SQLite database: {CHEMBL_DB}")
    conn = sqlite3.connect(CHEMBL_DB)
    query = """
        SELECT
            cs.molregno,
            cs.canonical_smiles,
            cs.standard_inchi_key,
            md.chembl_id,
            md.pref_name,
            md.max_phase
        FROM compound_structures cs
        JOIN molecule_dictionary md ON md.molregno = cs.molregno
        WHERE cs.canonical_smiles IS NOT NULL
    """
    return conn, pd.read_sql_query(query, conn, chunksize=chunk_size)


def main() -> None:
    queries = load_queries()
    valid_queries = queries[queries["query_valid"]].copy()
    if valid_queries.empty:
        raise RuntimeError("No valid substructure queries were built from panel C fragments.")

    query_mols = {
        str(row["structure_group"]): row["_query_mol"]
        for _, row in valid_queries.iterrows()
    }
    meta = {
        str(row["structure_group"]): row.drop(labels=["_query_mol"]).to_dict()
        for _, row in valid_queries.iterrows()
    }

    counts = {group: 0 for group in query_mols}
    examples = {group: [] for group in query_mols}
    valid_molecules = 0
    invalid_molecules = 0
    total_rows = 0

    conn, chunks = iter_chembl_chunks()
    try:
        for chunk in chunks:
            for row in chunk.itertuples(index=False):
                total_rows += 1
                mol = Chem.MolFromSmiles(str(row.canonical_smiles))
                if mol is None:
                    invalid_molecules += 1
                    continue
                valid_molecules += 1
                for group, query in query_mols.items():
                    if mol.HasSubstructMatch(query, useChirality=False):
                        counts[group] += 1
                        if len(examples[group]) < 8:
                            examples[group].append(
                                {
                                    "chembl_id": row.chembl_id,
                                    "pref_name": row.pref_name,
                                    "max_phase": row.max_phase,
                                    "canonical_smiles": row.canonical_smiles,
                                    "standard_inchi_key": row.standard_inchi_key,
                                }
                            )
            print(
                f"processed {total_rows:,} ChEMBL rows; valid={valid_molecules:,}; invalid={invalid_molecules:,}",
                flush=True,
            )
    finally:
        conn.close()

    rows = []
    example_rows = []
    for group, count in counts.items():
        item = dict(meta[group])
        item["chembl_molecules_containing_query"] = int(count)
        item["chembl_valid_molecules_scanned"] = int(valid_molecules)
        item["chembl_containment_rate"] = float(count / max(valid_molecules, 1))
        rows.append(item)
        for ex in examples[group]:
            example_rows.append({"structure_group": group, **ex})

    summary = pd.DataFrame(rows).sort_values(
        ["chembl_molecules_containing_query", "n_events"],
        ascending=[False, False],
    )
    summary.to_csv(OUT / "panel_d_chembl_substructure_containment_summary.csv", index=False)
    pd.DataFrame(example_rows).to_csv(OUT / "panel_d_chembl_substructure_containment_examples.csv", index=False)
    dump_json(
        OUT / "panel_d_chembl_substructure_containment_run_summary.json",
        {
            "chembl_version": "ChEMBL 36 SQLite",
            "audit_unit": "ChEMBL molecule contains representative selected-fragment query",
            "chembl_db": str(CHEMBL_DB),
            "n_chembl_rows_with_smiles": int(total_rows),
            "n_valid_chembl_molecules_scanned": int(valid_molecules),
            "n_invalid_chembl_molecules": int(invalid_molecules),
            "n_structure_groups": int(len(summary)),
            "output_summary": str(OUT / "panel_d_chembl_substructure_containment_summary.csv"),
        },
    )
    print(summary.drop(columns=["query_smarts"]).to_string(index=False))
    print(f"Wrote ChEMBL substructure-containment audit to {OUT}")


if __name__ == "__main__":
    main()
