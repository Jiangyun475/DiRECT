#!/usr/bin/env python3
"""Corrected Figure 5E external audit using source-preserving atom SMARTS.

This diagnostic script fixes the invalid Figure 5E matching path that used
selected_fragment_smiles directly as substructure queries. It derives each
query from the original selected atom indices within the full source compound.

Outputs are candidate audit tables only. The main figure script is not edited.
"""

from __future__ import annotations

import math
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
STORY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
HERE = STORY / "figure5_v7_fragment_explanation_external_audit"
SRC = STORY / "outputs_v1/figure5e_external_substructure_consistency_fast_v3"
V1_SRC = STORY / "outputs_v1/figure5e_external_substructure_consistency_v1"
HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/high_confidence_events_with_fragment_families.csv"
)
FIG6 = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
CTD_EVENTS = FIG6 / "figure6_full_ctd_human_mrna_expression_events.csv"
CHEMBL_LIB = (
    HERE
    / "data/figure5de_selected_vs_random_chembl_target_sublib_candidate/chembl_substruct_library_index.csv"
)
DATA = HERE / "data"
DATA.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]


def parse_atoms(text: object) -> list[int]:
    return [int(x) for x in str(text).split(",") if x.strip()]


def mol_from_smiles(text: object) -> Chem.Mol | None:
    if pd.isna(text):
        return None
    try:
        return Chem.MolFromSmiles(str(text))
    except Exception:
        return None


def query_from_smarts(text: str) -> Chem.Mol | None:
    if not text:
        return None
    try:
        return Chem.MolFromSmarts(text)
    except Exception:
        return None


def atom_smarts_from_source(row: pd.Series) -> tuple[str, bool, int]:
    mol = mol_from_smiles(row["smiles"])
    if mol is None:
        return "", False, 0
    atoms = parse_atoms(row["selected_fragment_atoms"])
    atom_set = set(atoms)
    if not atoms:
        return "", False, 0
    bonds = [
        bond.GetIdx()
        for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in atom_set and bond.GetEndAtomIdx() in atom_set
    ]
    try:
        smarts = Chem.MolFragmentToSmarts(mol, atomsToUse=atoms, bondsToUse=bonds)
    except Exception:
        return "", False, len(atoms)
    query = query_from_smarts(smarts)
    self_hit = bool(query is not None and mol.HasSubstructMatch(query, useChirality=False))
    return smarts, self_hit, len(atoms)


def query_signature(smarts: str) -> tuple[tuple[str, int], ...]:
    query = query_from_smarts(smarts)
    if query is None:
        return tuple()
    counts = Counter(atom.GetSymbol() for atom in query.GetAtoms())
    return tuple(sorted(counts.items()))


def ci_log_or(up_in: int, down_in: int, up_out: int, down_out: int) -> tuple[float, float, float, float]:
    if up_in + down_in == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    log_or = math.log(((up_in + 0.5) * (down_out + 0.5)) / ((down_in + 0.5) * (up_out + 0.5)))
    se = math.sqrt(
        1 / (up_in + 0.5)
        + 1 / (down_in + 0.5)
        + 1 / (up_out + 0.5)
        + 1 / (down_out + 0.5)
    )
    _, p = fisher_exact([[up_in, down_in], [up_out, down_out]])
    return float(log_or), float(log_or - 1.96 * se), float(log_or + 1.96 * se), float(p)


def bh_qvalues(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce").fillna(1.0).clip(lower=0, upper=1).to_numpy(float)
    order = p.argsort()
    ranked = p[order]
    n = len(p)
    q = ranked * n / (pd.Series(range(1, n + 1)).to_numpy(float))
    q = pd.Series(q[::-1]).cummin().to_numpy()[::-1]
    out = pd.Series(index=pvals.index, dtype=float)
    out.iloc[order] = q.clip(0, 1)
    return out


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(SRC / "figure5e_panel_c_groups_used.csv")
    panel = panel[panel["proposed_group_label"].isin(GROUP_ORDER)].copy()
    fragments = pd.read_csv(SRC / "figure5e_panel_c_group_fragments_used.csv")
    fragments = fragments[fragments["proposed_group_label"].isin(GROUP_ORDER)].copy()
    high = pd.read_csv(
        HIGH_CONF,
        usecols=[
            "event_id",
            "smiles",
            "label",
            "confidence",
            "selected_fragment_smiles",
            "selected_fragment_atoms",
            "compound_id",
            "gene_symbol",
        ],
    )
    return panel, fragments, high


def build_fragment_query_manifest(
    panel: pd.DataFrame, fragments: pd.DataFrame, high: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for group in GROUP_ORDER:
        meta = panel[panel["proposed_group_label"].eq(group)].iloc[0]
        group_fragments = fragments[fragments["proposed_group_label"].eq(group)].copy()
        rep_fragment = str(meta["representative_item"])
        rep_smarts = ""
        rep_signature: tuple[tuple[str, int], ...] = tuple()

        for frag in group_fragments.sort_values("n_events", ascending=False).itertuples(index=False):
            source_rows = high[high["selected_fragment_smiles"].eq(str(frag.fragment_smiles))]
            source_rows = source_rows.sort_values("confidence", ascending=False)
            smarts = ""
            self_hit = False
            source_event_id = ""
            source_smiles = ""
            atom_count = 0
            for _, source_row in source_rows.iterrows():
                smarts, self_hit, atom_count = atom_smarts_from_source(source_row)
                if self_hit:
                    source_event_id = str(source_row["event_id"])
                    source_smiles = str(source_row["smiles"])
                    break
            signature = query_signature(smarts)
            if str(frag.fragment_smiles) == rep_fragment:
                rep_smarts = smarts
                rep_signature = signature
            rows.append(
                {
                    "group": group,
                    "internal_direction": meta["direction"],
                    "internal_log_or_up": float(meta["log_odds_ratio_up"]),
                    "fragment_smiles": frag.fragment_smiles,
                    "fragment_internal_events": int(frag.n_events),
                    "fragment_internal_up_fraction": float(frag.up_fraction),
                    "representative_fragment": rep_fragment,
                    "is_representative": str(frag.fragment_smiles) == rep_fragment,
                    "atom_smarts": smarts,
                    "atom_smarts_self_hit": self_hit,
                    "atom_count": atom_count,
                    "element_signature": repr(signature),
                    "source_event_id": source_event_id,
                    "source_smiles": source_smiles,
                }
            )

        if not rep_smarts:
            rep_row = pd.DataFrame(rows)
            rep_row = rep_row[(rep_row["group"].eq(group)) & (rep_row["is_representative"])]
            if len(rep_row):
                rep_smarts = str(rep_row.iloc[0]["atom_smarts"])
                rep_signature = query_signature(rep_smarts)

        for row in rows:
            if row["group"] != group:
                continue
            signature = query_signature(str(row["atom_smarts"]))
            row["same_signature_as_representative"] = signature == rep_signature
            row["retained_in_quality_filtered_union"] = bool(
                row["atom_smarts_self_hit"] and row["same_signature_as_representative"]
            )

    fragment_manifest = pd.DataFrame(rows)
    query_rows: list[dict[str, object]] = []
    for group in GROUP_ORDER:
        meta = panel[panel["proposed_group_label"].eq(group)].iloc[0]
        sub = fragment_manifest[fragment_manifest["group"].eq(group)].copy()
        rep = sub[sub["is_representative"]].head(1)
        rep_smarts = str(rep.iloc[0]["atom_smarts"]) if len(rep) else ""
        filtered = sub[sub["retained_in_quality_filtered_union"]]["atom_smarts"].dropna().astype(str).unique().tolist()
        all_queries = sub[sub["atom_smarts_self_hit"]]["atom_smarts"].dropna().astype(str).unique().tolist()
        query_rows.extend(
            [
                {
                    "group": group,
                    "strategy": "representative_atom_smarts",
                    "internal_direction": meta["direction"],
                    "internal_log_or_up": float(meta["log_odds_ratio_up"]),
                    "query_text": rep_smarts,
                    "n_queries": int(bool(rep_smarts)),
                    "queries": [rep_smarts] if rep_smarts else [],
                },
                {
                    "group": group,
                    "strategy": "quality_filtered_union_atom_smarts",
                    "internal_direction": meta["direction"],
                    "internal_log_or_up": float(meta["log_odds_ratio_up"]),
                    "query_text": ";".join(filtered),
                    "n_queries": len(filtered),
                    "queries": filtered,
                },
                {
                    "group": group,
                    "strategy": "any_self_hit_union_atom_smarts",
                    "internal_direction": meta["direction"],
                    "internal_log_or_up": float(meta["log_odds_ratio_up"]),
                    "query_text": ";".join(all_queries),
                    "n_queries": len(all_queries),
                    "queries": all_queries,
                },
            ]
        )
    return fragment_manifest, pd.DataFrame(query_rows)


def hit_compounds(compounds: pd.DataFrame, query_texts: list[str], id_col: str, smiles_col: str) -> set[str]:
    queries = [query_from_smarts(text) for text in query_texts if text]
    queries = [query for query in queries if query is not None]
    if not queries:
        return set()
    hits: set[str] = set()
    for row in compounds.itertuples(index=False):
        mol = getattr(row, "mol_obj")
        if mol is None:
            continue
        for query in queries:
            try:
                if mol.HasSubstructMatch(query, useChirality=False):
                    hits.add(str(getattr(row, id_col)))
                    break
            except Exception:
                continue
    return hits


def audit_expression_dataset(
    rows: pd.DataFrame,
    queries: pd.DataFrame,
    *,
    dataset: str,
    id_col: str,
    smiles_col: str,
    is_up_col: str,
) -> pd.DataFrame:
    compounds = rows[[id_col, smiles_col]].dropna().drop_duplicates(id_col).copy()
    compounds["mol_obj"] = compounds[smiles_col].map(mol_from_smiles)
    records: list[dict[str, object]] = []
    for qrow in queries.itertuples(index=False):
        hits = hit_compounds(compounds, list(qrow.queries), id_col, smiles_col)
        exposed = rows[rows[id_col].astype(str).isin(hits)].copy()
        background = rows[~rows[id_col].astype(str).isin(hits)].copy()
        up_in = int(exposed[is_up_col].sum())
        down_in = int((~exposed[is_up_col]).sum())
        up_out = int(background[is_up_col].sum())
        down_out = int((~background[is_up_col]).sum())
        log_or, low, high, p = ci_log_or(up_in, down_in, up_out, down_out)
        expected_sign = 1 if qrow.internal_direction == "up" else -1
        records.append(
            {
                "dataset": dataset,
                "group": qrow.group,
                "strategy": qrow.strategy,
                "internal_direction": qrow.internal_direction,
                "internal_log_or_up": qrow.internal_log_or_up,
                "n_queries": qrow.n_queries,
                "hit_compounds": len(hits),
                "exposed_events": len(exposed),
                "up_in": up_in,
                "down_in": down_in,
                "up_fraction": up_in / max(up_in + down_in, 1),
                "background_up_fraction": up_out / max(up_out + down_out, 1),
                "log_or_up": log_or,
                "log_or_low": low,
                "log_or_high": high,
                "fisher_p": p,
                "direction_match": bool(math.isfinite(log_or) and math.copysign(1, log_or) == expected_sign),
            }
        )
    out = pd.DataFrame(records)
    out["bh_q"] = bh_qvalues(out["fisher_p"])
    return out


def load_cmap24() -> pd.DataFrame:
    rows = pd.read_csv(V1_SRC / "figure5e_cmap24_external_response_rows_used.csv")
    rows = rows[rows["external_direction"].isin(["up", "down"])].copy()
    rows["external_is_up"] = rows["external_direction"].eq("up")
    if "direct_explanation_overlap" in rows.columns:
        rows = rows[~rows["direct_explanation_overlap"].astype(bool)].copy()
    return rows


def load_ctd_recovered() -> pd.DataFrame:
    recovery = DATA / "figure5e_ctd_chembl_local_structure_recovery_candidate.csv"
    if not CTD_EVENTS.exists() or not recovery.exists():
        return pd.DataFrame()
    rows = pd.read_csv(CTD_EVENTS, dtype=str)
    rows = rows[rows["external_direction"].isin(["up", "down"])].copy()
    rows = rows[rows["passes_main_ctd_filter"].astype(str).str.lower().eq("true")].copy()
    recovered = pd.read_csv(recovery)
    rows = rows.merge(
        recovered[
            [
                "ChemicalName",
                "ChemicalID_std",
                "CasRN",
                "resolved_smiles",
                "resolved_inchikey",
                "resolved_has_valid_smiles",
            ]
        ],
        on=["ChemicalName", "ChemicalID_std", "CasRN"],
        how="left",
    )
    rows = rows[rows["resolved_has_valid_smiles"].fillna(False).astype(bool)].copy()
    rows["event_is_up"] = rows["external_direction"].eq("up")
    return rows


def scan_chembl_counts(queries: pd.DataFrame) -> pd.DataFrame:
    if not CHEMBL_LIB.exists():
        return pd.DataFrame()
    query_records = []
    for qrow in queries.itertuples(index=False):
        qms = [query_from_smarts(text) for text in list(qrow.queries) if text]
        qms = [query for query in qms if query is not None]
        query_records.append(
            {
                "group": qrow.group,
                "strategy": qrow.strategy,
                "internal_direction": qrow.internal_direction,
                "n_queries": qrow.n_queries,
                "query_mols": qms,
                "count": 0,
                "examples": [],
            }
        )

    valid_mols = 0
    for chunk in pd.read_csv(CHEMBL_LIB, chunksize=100_000):
        for row in chunk.itertuples(index=False):
            mol = mol_from_smiles(row.canonical_smiles)
            if mol is None:
                continue
            valid_mols += 1
            for record in query_records:
                for query in record["query_mols"]:
                    try:
                        if mol.HasSubstructMatch(query, useChirality=False):
                            record["count"] += 1
                            if len(record["examples"]) < 3:
                                record["examples"].append(str(row.molecule_chembl_id))
                            break
                    except Exception:
                        continue
    rows = []
    for record in query_records:
        rows.append(
            {
                "group": record["group"],
                "strategy": record["strategy"],
                "internal_direction": record["internal_direction"],
                "n_queries": record["n_queries"],
                "chembl_hit_molecules": record["count"],
                "chembl_valid_molecules_scanned": valid_mols,
                "chembl_hit_rate": record["count"] / max(valid_mols, 1),
                "example_chembl_ids": ";".join(record["examples"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-chembl",
        action="store_true",
        help="Skip the slow full-ChEMBL coverage scan and write expression-audit tables only.",
    )
    args = parser.parse_args()

    panel, fragments, high = load_inputs()
    fragment_manifest, query_manifest = build_fragment_query_manifest(panel, fragments, high)

    cmap = load_cmap24()
    expression_tables = [
        audit_expression_dataset(
            cmap,
            query_manifest,
            dataset="CMap2020_24h_exclude_explanation_overlap",
            id_col="ChemicalID_std",
            smiles_col="smiles",
            is_up_col="external_is_up",
        )
    ]
    ctd = load_ctd_recovered()
    if len(ctd):
        expression_tables.append(
            audit_expression_dataset(
                ctd,
                query_manifest,
                dataset="CTD_direct_mRNA_recovered",
                id_col="resolved_inchikey",
                smiles_col="resolved_smiles",
                is_up_col="event_is_up",
            )
        )
    expression = pd.concat(expression_tables, ignore_index=True)
    chembl = pd.DataFrame() if args.skip_chembl else scan_chembl_counts(query_manifest)

    fragment_manifest.to_csv(DATA / "figure5e_atom_smarts_fragment_query_qc_candidate.csv", index=False)
    query_manifest.drop(columns=["queries"]).to_csv(DATA / "figure5e_atom_smarts_query_manifest_candidate.csv", index=False)
    expression.to_csv(DATA / "figure5e_atom_smarts_corrected_external_expression_audit_candidate.csv", index=False)
    if not args.skip_chembl:
        chembl.to_csv(DATA / "figure5e_atom_smarts_corrected_chembl_coverage_candidate.csv", index=False)

    compact = expression[
        (expression["dataset"].eq("CMap2020_24h_exclude_explanation_overlap"))
        & (expression["strategy"].isin(["representative_atom_smarts", "quality_filtered_union_atom_smarts"]))
    ][
        [
            "group",
            "strategy",
            "internal_direction",
            "n_queries",
            "hit_compounds",
            "exposed_events",
            "up_in",
            "down_in",
            "log_or_up",
            "fisher_p",
            "direction_match",
        ]
    ]
    print("\nCMap2020 corrected expression audit")
    print(compact.to_string(index=False))
    print("\nFragment-level QC retained flags")
    print(
        fragment_manifest[
            [
                "group",
                "fragment_smiles",
                "fragment_internal_events",
                "fragment_internal_up_fraction",
                "atom_smarts_self_hit",
                "same_signature_as_representative",
                "retained_in_quality_filtered_union",
            ]
        ].to_string(index=False)
    )
    print("\nChEMBL corrected coverage")
    if args.skip_chembl:
        print("Skipped (--skip-chembl).")
    else:
        print(chembl.to_string(index=False))


if __name__ == "__main__":
    main()
