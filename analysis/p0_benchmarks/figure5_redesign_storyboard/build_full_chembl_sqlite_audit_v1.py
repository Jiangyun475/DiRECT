#!/usr/bin/env python3
"""Local ChEMBL SQLite exact-match audit for Figure 5 v4.

The previous expanded ChEMBL panel sampled at most 300 rows per selected
fragment family. This script removes that sampling cap and uses the local
ChEMBL 36 SQLite database for exact standard InChIKey matching.

Audit unit:
    selected compound-structure x family or compound-structure x cluster rows

This is intentionally a traceability audit only. It asks whether the full
compound structures that carry DIRECT-selected handles can be exactly found in
ChEMBL; it does not validate targets, MOA labels, or response directions.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
FULL = OUT / "full_chembl_sqlite_audit_v1"
FULL.mkdir(parents=True, exist_ok=True)

HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/"
    "high_confidence_events_with_fragment_families.csv"
)
CLUSTER_EVENTS = OUT / "main_unsupervised_cluster_event_assignments.csv"
CHEMBL_DB = Path("/home/data/jiangyun/tmp/chembl36_sqlite/chembl_36/chembl_36_sqlite/chembl_36.db")

MAIN_FAMILIES = [
    "amino_alcohol",
    "amide",
    "aromatic_amine",
    "aromatic_ring",
    "halogenated_aromatic",
    "heteroaromatic_ring",
    "aliphatic_heterocycle",
    "ester_or_lactone",
    "tertiary_amine",
    "cyclic_amine",
    "urea_or_carbamate",
    "sulfonamide",
    "hydroxamate",
    "phenol_or_aryl_ether",
    "unassigned",
    "unassigned_aliphatic",
    "unassigned_heteroatom",
]


def dump_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_inchikey(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def add_inchikeys(df: pd.DataFrame) -> pd.DataFrame:
    unique_smiles = df["smiles"].dropna().astype(str).drop_duplicates()
    smiles_to_key = {smiles: safe_inchikey(smiles) for smiles in unique_smiles}
    out = df.copy()
    out["standard_inchikey"] = out["smiles"].map(smiles_to_key)
    return out


def load_family_universe() -> pd.DataFrame:
    cols = [
        "event_id",
        "compound_id",
        "smiles",
        "confidence",
        "fragment_margin",
        "selected_family_memberships",
        "selected_family_primary",
    ]
    events = pd.read_csv(HIGH_CONF, usecols=cols)
    events["event_id"] = events["event_id"].astype(int)
    events["family"] = events["selected_family_memberships"].fillna("").astype(str).str.split(";")
    events = events.explode("family")
    events = events[events["family"].isin(MAIN_FAMILIES)].copy()
    events = add_inchikeys(events)
    return (
        events.sort_values(
            ["family", "compound_id", "standard_inchikey", "confidence", "fragment_margin"],
            ascending=[True, True, True, False, False],
        )
        .drop_duplicates(["family", "compound_id", "standard_inchikey"])
        .copy()
    )


def load_cluster_universe() -> pd.DataFrame:
    events = pd.read_csv(
        CLUSTER_EVENTS,
        usecols=[
            "event_id",
            "compound_id",
            "smiles",
            "confidence",
            "fragment_margin",
            "selected_fragment_smiles",
            "selected_family_primary",
            "cluster_rank",
            "cluster_label",
        ],
    )
    events["event_id"] = events["event_id"].astype(int)
    events = add_inchikeys(events)
    return (
        events.sort_values(
            ["cluster_rank", "compound_id", "standard_inchikey", "confidence", "fragment_margin"],
            ascending=[True, True, True, False, False],
        )
        .drop_duplicates(["cluster_rank", "compound_id", "standard_inchikey"])
        .copy()
    )


def fetch_chembl_matches(inchikeys: list[str]) -> pd.DataFrame:
    if not CHEMBL_DB.exists():
        raise FileNotFoundError(f"Missing local ChEMBL SQLite database: {CHEMBL_DB}")
    conn = sqlite3.connect(CHEMBL_DB)
    try:
        chunks = []
        chunk_size = 900
        for start in range(0, len(inchikeys), chunk_size):
            keys = inchikeys[start : start + chunk_size]
            placeholders = ",".join(["?"] * len(keys))
            query = f"""
                SELECT
                    cs.standard_inchi_key AS standard_inchikey,
                    md.chembl_id AS molecule_chembl_id,
                    md.pref_name,
                    md.max_phase
                FROM compound_structures cs
                JOIN molecule_dictionary md ON md.molregno = cs.molregno
                WHERE cs.standard_inchi_key IN ({placeholders})
            """
            chunks.append(pd.read_sql_query(query, conn, params=keys))
        if chunks:
            out = pd.concat(chunks, ignore_index=True)
        else:
            out = pd.DataFrame(columns=["standard_inchikey", "molecule_chembl_id", "pref_name", "max_phase"])
    finally:
        conn.close()
    return out.sort_values(["standard_inchikey", "molecule_chembl_id"]).drop_duplicates(["standard_inchikey"])


def annotate_mapping(df: pd.DataFrame, match: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(match, on="standard_inchikey", how="left")
    out["chembl_exact_mapped"] = out["molecule_chembl_id"].notna()
    out["chembl_query_source"] = "ChEMBL36 SQLite standard_inchi_key exact match"
    return out


def summarize_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        attempted = group.drop_duplicates(["compound_id", "standard_inchikey"])
        row.update(
            {
                "attempted_compound_structure_rows": int(len(attempted)),
                "unique_compound_ids": int(attempted["compound_id"].nunique()),
                "valid_inchikey_rows": int(attempted["standard_inchikey"].notna().sum()),
                "exact_mapped_rows": int(attempted["chembl_exact_mapped"].sum()),
            }
        )
        row["mapping_rate_valid_inchikey"] = row["exact_mapped_rows"] / max(row["valid_inchikey_rows"], 1)
        row["mapping_rate_attempted"] = row["exact_mapped_rows"] / max(row["attempted_compound_structure_rows"], 1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("attempted_compound_structure_rows", ascending=False)


def main() -> None:
    family_universe = load_family_universe()
    cluster_universe = load_cluster_universe()
    all_keys = sorted(
        pd.concat(
            [family_universe["standard_inchikey"], cluster_universe["standard_inchikey"]],
            ignore_index=True,
        )
        .dropna()
        .unique()
    )
    match = fetch_chembl_matches(all_keys)
    family_mapped = annotate_mapping(family_universe, match)
    cluster_mapped = annotate_mapping(cluster_universe, match)
    compound_universe = (
        pd.concat(
            [
                family_mapped[["compound_id", "smiles", "standard_inchikey", "chembl_exact_mapped", "molecule_chembl_id"]],
                cluster_mapped[["compound_id", "smiles", "standard_inchikey", "chembl_exact_mapped", "molecule_chembl_id"]],
            ],
            ignore_index=True,
        )
        .drop_duplicates(["compound_id", "standard_inchikey"])
        .copy()
    )

    family_mapped.to_csv(FULL / "sqlite_selected_compound_family_exact_match_rows.csv", index=False)
    cluster_mapped.to_csv(FULL / "sqlite_selected_compound_cluster_exact_match_rows.csv", index=False)
    compound_universe.to_csv(FULL / "sqlite_selected_compound_exact_match_rows.csv", index=False)

    family_summary = summarize_group(family_mapped, ["family"])
    cluster_summary = summarize_group(cluster_mapped, ["cluster_rank", "cluster_label"])
    family_summary.to_csv(FULL / "sqlite_selected_family_exact_match_summary.csv", index=False)
    cluster_summary.to_csv(FULL / "sqlite_selected_cluster_exact_match_summary.csv", index=False)
    match.to_csv(FULL / "sqlite_chembl36_inchikey_exact_matches.csv", index=False)

    compound_summary = {
        "chembl_version": "ChEMBL 36 SQLite",
        "audit_unit": "selected compound-structure rows; exact standard InChIKey match",
        "n_high_confidence_events": int(pd.read_csv(HIGH_CONF, usecols=["event_id"])["event_id"].nunique()),
        "n_unique_compound_ids": int(compound_universe["compound_id"].nunique()),
        "n_unique_compound_structure_rows": int(len(compound_universe)),
        "n_unique_smiles": int(compound_universe["smiles"].nunique()),
        "n_unique_inchikeys_in_audit_rows": int(len(all_keys)),
        "n_exact_mapped_inchikeys_in_audit_rows": int(match["standard_inchikey"].nunique()),
        "inchikey_query_completeness": 1.0,
        "n_exact_mapped_compound_structure_rows": int(compound_universe["chembl_exact_mapped"].sum()),
        "mapping_rate_compound_structure_rows": float(
            compound_universe["chembl_exact_mapped"].sum() / max(len(compound_universe), 1)
        ),
        "mapping_rate_unique_inchikeys": float(match["standard_inchikey"].nunique() / max(len(all_keys), 1)),
    }
    dump_json(FULL / "sqlite_full_chembl_exact_audit_summary.json", compound_summary)
    print(json.dumps(compound_summary, indent=2))
    print(f"Wrote local ChEMBL exact-match audit to {FULL}")


if __name__ == "__main__":
    main()
