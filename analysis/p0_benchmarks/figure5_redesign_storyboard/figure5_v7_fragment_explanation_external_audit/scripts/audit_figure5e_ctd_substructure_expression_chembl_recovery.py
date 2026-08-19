#!/usr/bin/env python3
"""Audit Figure 5C structure groups against CTD expression events.

This is a diagnostic script, not a manuscript plotter. It asks whether the
six current Figure 5C selected-fragment groups are externally auditable in the
broader CTD human direct mRNA expression universe after adding an offline
ChEMBL name/synonym structure-recovery pass.
"""

from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "figure5_v7_fragment_explanation_external_audit"
)
SRC = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "outputs_v1/figure5e_external_substructure_consistency_fast_v3"
)
FIG6 = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
CTD_EVENTS = FIG6 / "figure6_full_ctd_human_mrna_expression_events.csv"
CHEMBL_DB = Path("/home/data/jiangyun/tmp/chembl36_sqlite/chembl_36/chembl_36_sqlite/chembl_36.db")
DATA = HERE / "data"
DATA.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]


def normalize_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def safe_mol(smiles: object) -> Chem.Mol | None:
    if pd.isna(smiles):
        return None
    text = str(smiles).strip()
    if not text:
        return None
    try:
        return Chem.MolFromSmiles(text)
    except Exception:
        return None


def safe_query(pattern: object) -> Chem.Mol | None:
    if pd.isna(pattern):
        return None
    text = str(pattern).strip()
    if not text:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is not None:
        return mol
    try:
        return Chem.MolFromSmarts(text)
    except Exception:
        return None


def safe_inchikey(smiles: object) -> str:
    mol = safe_mol(smiles)
    if mol is None:
        return ""
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return ""


def clear_stereo_query(pattern: str) -> tuple[str, Chem.Mol | None]:
    mol = safe_query(pattern)
    if mol is None:
        return "", None
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToSmiles(mol, canonical=True), mol
    except Exception:
        return "", mol


def bh_q(values: pd.Series) -> pd.Series:
    p = pd.to_numeric(values, errors="coerce").fillna(1.0).clip(lower=0.0, upper=1.0)
    order = p.sort_values().index
    n = len(p)
    q = pd.Series(1.0, index=p.index, dtype=float)
    prev = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        original_rank = n - rank + 1
        val = min(prev, float(p.loc[idx]) * n / max(original_rank, 1))
        q.loc[idx] = val
        prev = val
    return q


def ci_log_or(up_in: int, down_in: int, up_out: int, down_out: int) -> tuple[float, float, float, float]:
    log_or = math.log(((up_in + 0.5) * (down_out + 0.5)) / ((down_in + 0.5) * (up_out + 0.5)))
    se = math.sqrt(
        1 / (up_in + 0.5)
        + 1 / (down_in + 0.5)
        + 1 / (up_out + 0.5)
        + 1 / (down_out + 0.5)
    )
    _, p = fisher_exact([[up_in, down_in], [up_out, down_out]])
    return float(log_or), float(log_or - 1.96 * se), float(log_or + 1.96 * se), float(p)


def load_groups() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(SRC / "figure5e_panel_c_groups_used.csv")
    fragments = pd.read_csv(SRC / "figure5e_panel_c_group_fragments_used.csv")
    panel = panel[panel["proposed_group_label"].isin(GROUP_ORDER)].copy()
    fragments = fragments[fragments["proposed_group_label"].isin(GROUP_ORDER)].copy()
    return panel, fragments


def build_queries(panel: pd.DataFrame, fragments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in GROUP_ORDER:
        meta = panel[panel["proposed_group_label"].eq(group)].iloc[0]
        group_frags = (
            fragments.loc[fragments["proposed_group_label"].eq(group), "fragment_smiles"]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .tolist()
        )
        rep = str(meta["representative_item"])
        strategies: list[tuple[str, list[str]]] = [
            ("representative_fragment", [rep]),
            ("any_selected_fragment", group_frags),
        ]
        nostereo = []
        for frag in group_frags:
            text, mol = clear_stereo_query(frag)
            if text and mol is not None:
                nostereo.append(text)
        rep_nostereo, rep_mol_nostereo = clear_stereo_query(rep)
        if rep_nostereo and rep_mol_nostereo is not None:
            strategies.append(("representative_fragment_no_stereo", [rep_nostereo]))
        if nostereo:
            strategies.append(("any_selected_fragment_no_stereo", sorted(set(nostereo))))
        for strategy, query_texts in strategies:
            query_pairs = [(q, safe_query(q)) for q in query_texts]
            query_pairs = [(q, m) for q, m in query_pairs if m is not None]
            rows.append(
                {
                    "group": group,
                    "strategy": strategy,
                    "internal_direction": meta["direction"],
                    "internal_log_or_up": float(meta["log_odds_ratio_up"]),
                    "representative_item": rep,
                    "query_text": ";".join(query_texts),
                    "n_queries": len(query_pairs),
                    "queries": query_pairs,
                }
            )
    return pd.DataFrame(rows)


def load_ctd_events() -> pd.DataFrame:
    usecols = [
        "ChemicalName",
        "ChemicalName_norm",
        "ChemicalID_std",
        "CasRN",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "direct_single_rows",
        "PubMedIDs",
        "n_pmids",
        "passes_main_ctd_filter",
        "smiles",
        "standard_inchikey",
        "smiles_source",
        "has_valid_smiles",
        "structure_qc_flag",
    ]
    df = pd.read_csv(CTD_EVENTS, usecols=usecols, dtype=str)
    df = df[df["external_direction"].isin(["up", "down"])].copy()
    df = df[df["passes_main_ctd_filter"].astype(str).str.lower().eq("true")].copy()
    df["ChemicalName_norm"] = df["ChemicalName"].map(normalize_text)
    df["CasRN_norm"] = df["CasRN"].map(normalize_text)
    df["event_is_up"] = df["external_direction"].eq("up")
    df["has_valid_smiles_bool"] = df["has_valid_smiles"].astype(str).str.lower().eq("true")
    return df


def choose_first(values: pd.Series) -> str:
    for value in values:
        if pd.notna(value) and str(value).strip() and str(value).strip().lower() != "nan":
            return str(value).strip()
    return ""


def load_current_chemical_map(events: pd.DataFrame) -> pd.DataFrame:
    chem = (
        events.groupby(["ChemicalName", "ChemicalName_norm", "ChemicalID_std", "CasRN", "CasRN_norm"], dropna=False)
        .agg(
            direction_events=("external_direction", "size"),
            genes=("GeneSymbol", "nunique"),
            pmids=("PubMedIDs", lambda x: len(set("|".join([v for v in x if isinstance(v, str)]).split("|")) - {""})),
            current_smiles=("smiles", choose_first),
            current_inchikey=("standard_inchikey", choose_first),
            current_smiles_source=("smiles_source", choose_first),
            current_structure_qc_flag=("structure_qc_flag", choose_first),
            current_has_valid_smiles=("has_valid_smiles_bool", "max"),
        )
        .reset_index()
    )
    return chem


def scan_chembl_for_queries(query_norms: set[str]) -> pd.DataFrame:
    if not CHEMBL_DB.exists():
        return pd.DataFrame()
    records = []
    con = sqlite3.connect(str(CHEMBL_DB))
    dict_sql = """
        select md.molregno, md.chembl_id, md.pref_name as match_text,
               'chembl_pref_name' as match_source, cs.canonical_smiles, cs.standard_inchi_key
        from molecule_dictionary md
        join compound_structures cs on md.molregno = cs.molregno
        where cs.canonical_smiles is not null
    """
    syn_sql = """
        select md.molregno, md.chembl_id, ms.synonyms as match_text,
               'chembl_synonym' as match_source, cs.canonical_smiles, cs.standard_inchi_key
        from molecule_synonyms ms
        join molecule_dictionary md on ms.molregno = md.molregno
        join compound_structures cs on ms.molregno = cs.molregno
        where cs.canonical_smiles is not null
    """
    try:
        for sql in [dict_sql, syn_sql]:
            for chunk in pd.read_sql_query(sql, con, chunksize=250_000):
                chunk["match_norm"] = chunk["match_text"].map(normalize_text)
                hit = chunk[chunk["match_norm"].isin(query_norms)].copy()
                if not hit.empty:
                    records.append(hit)
    finally:
        con.close()
    if not records:
        return pd.DataFrame()
    out = pd.concat(records, ignore_index=True)
    out = out.drop_duplicates(["match_norm", "standard_inchi_key"])
    return out


def recover_chemical_structures(chem: pd.DataFrame) -> pd.DataFrame:
    query_norms = set(chem["ChemicalName_norm"].dropna().astype(str))
    query_norms.update(x for x in chem["CasRN_norm"].dropna().astype(str) if x)
    query_norms.discard("")
    chembl = scan_chembl_for_queries(query_norms)

    by_norm: dict[str, dict[str, str]] = {}
    if not chembl.empty:
        chembl = chembl.sort_values(["match_source", "chembl_id", "standard_inchi_key"])
        for row in chembl.itertuples(index=False):
            if row.match_norm not in by_norm:
                by_norm[str(row.match_norm)] = {
                    "chembl_id": str(row.chembl_id),
                    "chembl_match_text": str(row.match_text),
                    "chembl_match_source": str(row.match_source),
                    "chembl_smiles": str(row.canonical_smiles),
                    "chembl_inchikey": str(row.standard_inchi_key),
                }

    rows = []
    for row in chem.itertuples(index=False):
        current_smiles = str(row.current_smiles or "")
        current_ik = str(row.current_inchikey or "")
        current_valid = bool(row.current_has_valid_smiles) and current_smiles and current_ik
        match = by_norm.get(str(row.ChemicalName_norm), {})
        if not match and str(row.CasRN_norm):
            match = by_norm.get(str(row.CasRN_norm), {})
        if current_valid:
            resolved_smiles = current_smiles
            resolved_ik = current_ik
            source = str(row.current_smiles_source or "current_ctd_mapping")
            recovery_status = "current_valid_smiles"
        elif match:
            resolved_smiles = match["chembl_smiles"]
            resolved_ik = match["chembl_inchikey"] or safe_inchikey(match["chembl_smiles"])
            source = match["chembl_match_source"]
            recovery_status = "recovered_from_chembl"
        else:
            resolved_smiles = ""
            resolved_ik = ""
            source = ""
            recovery_status = "missing_after_local_recovery"
        rows.append(
            {
                "ChemicalName": row.ChemicalName,
                "ChemicalName_norm": row.ChemicalName_norm,
                "ChemicalID_std": row.ChemicalID_std,
                "CasRN": row.CasRN,
                "direction_events": int(row.direction_events),
                "genes": int(row.genes),
                "pmids": int(row.pmids),
                "resolved_smiles": resolved_smiles,
                "resolved_inchikey": resolved_ik,
                "resolved_source": source,
                "recovery_status": recovery_status,
                "current_smiles_source": row.current_smiles_source,
                "current_structure_qc_flag": row.current_structure_qc_flag,
                "chembl_id": match.get("chembl_id", ""),
                "chembl_match_text": match.get("chembl_match_text", ""),
            }
        )
    out = pd.DataFrame(rows)
    out["resolved_has_valid_smiles"] = out["resolved_smiles"].astype(str).str.len().gt(0) & out[
        "resolved_inchikey"
    ].astype(str).str.len().gt(0)
    return out


def hit_compounds(compounds: pd.DataFrame, queries: list[tuple[str, Chem.Mol]]) -> tuple[set[str], dict[str, list[str]]]:
    hits: set[str] = set()
    matched: dict[str, list[str]] = {}
    for row in compounds.itertuples(index=False):
        mol = row.mol
        if mol is None:
            continue
        row_hits: list[str] = []
        for query_text, query_mol in queries:
            try:
                if mol.HasSubstructMatch(query_mol, useChirality=False):
                    row_hits.append(query_text)
            except Exception:
                continue
        if row_hits:
            key = str(row.resolved_inchikey)
            hits.add(key)
            matched[key] = row_hits
    return hits, matched


def audit_groups(events: pd.DataFrame, chem_map: pd.DataFrame, queries: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapped_events = events.merge(
        chem_map[
            [
                "ChemicalName",
                "ChemicalID_std",
                "CasRN",
                "resolved_smiles",
                "resolved_inchikey",
                "resolved_source",
                "recovery_status",
                "resolved_has_valid_smiles",
            ]
        ],
        on=["ChemicalName", "ChemicalID_std", "CasRN"],
        how="left",
    )
    mapped_events = mapped_events[mapped_events["resolved_has_valid_smiles"].fillna(False)].copy()
    mapped_events["compound_key"] = mapped_events["resolved_inchikey"].astype(str)
    compounds = (
        mapped_events[
            ["compound_key", "ChemicalName", "ChemicalID_std", "CasRN", "resolved_smiles", "resolved_inchikey", "resolved_source"]
        ]
        .drop_duplicates("compound_key")
        .copy()
    )
    compounds["mol"] = compounds["resolved_smiles"].map(safe_mol)
    total_up = int(mapped_events["event_is_up"].sum())
    total_down = int((~mapped_events["event_is_up"]).sum())

    records = []
    examples = []
    for qrow in queries.itertuples(index=False):
        hitset, matched = hit_compounds(compounds, qrow.queries)
        exposed = mapped_events[mapped_events["compound_key"].isin(hitset)].copy()
        background = mapped_events[~mapped_events["compound_key"].isin(hitset)].copy()
        up_in = int(exposed["event_is_up"].sum())
        down_in = int((~exposed["event_is_up"]).sum())
        up_out = int(background["event_is_up"].sum())
        down_out = int((~background["event_is_up"]).sum())
        if up_in + down_in:
            log_or, low, high, p = ci_log_or(up_in, down_in, up_out, down_out)
        else:
            log_or, low, high, p = float("nan"), float("nan"), float("nan"), float("nan")
        expected_sign = 1 if qrow.internal_direction == "up" else -1
        records.append(
            {
                "group": qrow.group,
                "strategy": qrow.strategy,
                "internal_direction": qrow.internal_direction,
                "internal_log_or_up": qrow.internal_log_or_up,
                "representative_item": qrow.representative_item,
                "query_text": qrow.query_text,
                "n_queries": qrow.n_queries,
                "ctd_mapped_events": len(mapped_events),
                "ctd_mapped_compounds": compounds.shape[0],
                "ctd_total_up": total_up,
                "ctd_total_down": total_down,
                "hit_compounds": len(hitset),
                "exposed_events": len(exposed),
                "exposed_genes": int(exposed["GeneSymbol"].nunique()) if not exposed.empty else 0,
                "exposed_pmids": int(
                    len(set("|".join(exposed["PubMedIDs"].dropna().astype(str).tolist()).split("|")) - {""})
                )
                if not exposed.empty
                else 0,
                "up_in": up_in,
                "down_in": down_in,
                "up_fraction_in": up_in / max(up_in + down_in, 1),
                "up_out": up_out,
                "down_out": down_out,
                "log_or_up": log_or,
                "log_or_low": low,
                "log_or_high": high,
                "fisher_p": p,
                "direction_match": bool(math.isfinite(log_or) and math.copysign(1, log_or) == expected_sign),
            }
        )
        if hitset:
            hit_events = (
                exposed.groupby(
                    ["compound_key", "ChemicalName", "ChemicalID_std", "CasRN", "resolved_smiles", "resolved_source"],
                    dropna=False,
                )
                .agg(
                    events=("external_direction", "size"),
                    up_events=("event_is_up", "sum"),
                    genes=("GeneSymbol", "nunique"),
                    pmids=("PubMedIDs", lambda x: len(set("|".join([v for v in x if isinstance(v, str)]).split("|")) - {""})),
                )
                .reset_index()
                .sort_values(["events", "pmids"], ascending=False)
                .head(20)
            )
            for ex in hit_events.itertuples(index=False):
                examples.append(
                    {
                        "group": qrow.group,
                        "strategy": qrow.strategy,
                        "compound_key": ex.compound_key,
                        "ChemicalName": ex.ChemicalName,
                        "ChemicalID_std": ex.ChemicalID_std,
                        "CasRN": ex.CasRN,
                        "resolved_source": ex.resolved_source,
                        "events": int(ex.events),
                        "up_events": int(ex.up_events),
                        "down_events": int(ex.events - ex.up_events),
                        "genes": int(ex.genes),
                        "pmids": int(ex.pmids),
                        "resolved_smiles": ex.resolved_smiles,
                        "matched_queries": ";".join(matched.get(str(ex.compound_key), [])),
                    }
                )

    summary = pd.DataFrame(records)
    summary["bh_q"] = bh_q(summary["fisher_p"])
    return summary, pd.DataFrame(examples)


def main() -> None:
    panel, fragments = load_groups()
    queries = build_queries(panel, fragments)
    events = load_ctd_events()
    current = load_current_chemical_map(events)
    recovered = recover_chemical_structures(current)
    summary, examples = audit_groups(events, recovered, queries)

    recovered.to_csv(DATA / "figure5e_ctd_chembl_local_structure_recovery_candidate.csv", index=False)
    queries.drop(columns=["queries"]).to_csv(DATA / "figure5e_ctd_substructure_query_manifest_candidate.csv", index=False)
    summary.to_csv(DATA / "figure5e_ctd_substructure_expression_audit_candidate.csv", index=False)
    examples.to_csv(DATA / "figure5e_ctd_substructure_expression_hit_examples_candidate.csv", index=False)

    recovery_counts = recovered["recovery_status"].value_counts(dropna=False).to_dict()
    print("CTD chemical structure recovery:", recovery_counts)
    compact = summary[
        summary["strategy"].isin(["representative_fragment", "any_selected_fragment", "representative_fragment_no_stereo"])
    ][
        [
            "group",
            "strategy",
            "internal_direction",
            "hit_compounds",
            "exposed_events",
            "exposed_genes",
            "up_in",
            "down_in",
            "log_or_up",
            "bh_q",
            "direction_match",
        ]
    ].copy()
    print(compact.to_string(index=False, max_colwidth=48))


if __name__ == "__main__":
    main()
