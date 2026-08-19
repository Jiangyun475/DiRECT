#!/usr/bin/env python3
"""Full ChEMBL exact-match audit for Figure 5 redesign.

This removes the previous max-300-per-family sampling limit. It audits all
selected compound-structure/family rows and all selected compound-structure/
cluster rows from the high-confidence explanation set. The script can run
cache-only or fetch missing exact molecule matches from the ChEMBL API.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
FULL = OUT / "full_chembl_exact_audit"
FULL.mkdir(parents=True, exist_ok=True)

HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/"
    "high_confidence_events_with_fragment_families.csv"
)
CLUSTER_EVENTS = OUT / "main_unsupervised_cluster_event_assignments.csv"
OLD_CACHE = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/cache/chembl_molecule_map_by_inchikey.json"
EXPANDED_CACHE = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation/external_support_v2/"
    "chembl_expanded/cache/chembl_molecule_map_by_inchikey.json"
)
LOCAL_CACHE = FULL / "chembl_molecule_map_by_inchikey_full.json"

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


class ChemblClient:
    def __init__(self, delay: float = 0.04, timeout: int = 30):
        self.session = requests.Session()
        self.base = "https://www.ebi.ac.uk/chembl/api/data"
        self.delay = delay
        self.timeout = timeout
        self.last = 0.0

    def get_molecule_by_inchikey(self, inchikey: str) -> list[dict]:
        elapsed = time.time() - self.last
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        url = f"{self.base}/molecule.json"
        params = {"molecule_structures__standard_inchi_key": inchikey, "limit": 5}
        for attempt in range(5):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                self.last = time.time()
                if response.status_code == 429:
                    time.sleep(2 + attempt)
                    continue
                response.raise_for_status()
                data = response.json()
                return [
                    {
                        "molecule_chembl_id": m.get("molecule_chembl_id"),
                        "pref_name": m.get("pref_name"),
                        "max_phase": m.get("max_phase"),
                    }
                    for m in data.get("molecules", [])
                    if m.get("molecule_chembl_id")
                ]
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return []


def load_json(path: Path, default):
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return default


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


def seed_cache() -> dict:
    cache: dict = {}
    for path in [OLD_CACHE, EXPANDED_CACHE, LOCAL_CACHE]:
        cache.update(load_json(path, {}))
    dump_json(LOCAL_CACHE, cache)
    return cache


def load_high_conf_events() -> pd.DataFrame:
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
    return events


def add_inchikeys(df: pd.DataFrame) -> pd.DataFrame:
    unique_smiles = df["smiles"].dropna().astype(str).drop_duplicates()
    smiles_to_key = {smiles: safe_inchikey(smiles) for smiles in unique_smiles}
    out = df.copy()
    out["standard_inchikey"] = out["smiles"].map(smiles_to_key)
    return out


def build_universes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    family_events = add_inchikeys(load_high_conf_events())
    family_universe = (
        family_events.sort_values(["family", "compound_id", "confidence", "fragment_margin"], ascending=[True, True, False, False])
        .drop_duplicates(["family", "compound_id", "standard_inchikey"])
        .copy()
    )

    cluster_events = pd.read_csv(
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
    cluster_events["event_id"] = cluster_events["event_id"].astype(int)
    cluster_events = add_inchikeys(cluster_events)
    cluster_universe = (
        cluster_events.sort_values(["cluster_rank", "compound_id", "confidence", "fragment_margin"], ascending=[True, True, False, False])
        .drop_duplicates(["cluster_rank", "compound_id", "standard_inchikey"])
        .copy()
    )
    compound_universe = (
        pd.concat(
            [
                family_universe[["compound_id", "smiles", "standard_inchikey"]],
                cluster_universe[["compound_id", "smiles", "standard_inchikey"]],
            ],
            ignore_index=True,
        )
        .drop_duplicates(["compound_id", "standard_inchikey"])
        .copy()
    )
    return family_universe, cluster_universe, compound_universe


def fetch_missing(cache: dict, inchikeys: list[str], limit: int | None, delay: float) -> dict:
    missing = [key for key in inchikeys if key and key not in cache]
    if limit is not None:
        missing = missing[:limit]
    client = ChemblClient(delay=delay)
    for idx, key in enumerate(missing, 1):
        cache[key] = client.get_molecule_by_inchikey(key)
        if idx % 50 == 0:
            dump_json(LOCAL_CACHE, cache)
            print(f"Fetched {idx}/{len(missing)} missing InChIKeys")
    dump_json(LOCAL_CACHE, cache)
    return cache


def annotate_mapping(df: pd.DataFrame, cache: dict) -> pd.DataFrame:
    out = df.copy()
    out["chembl_cache_queried"] = out["standard_inchikey"].map(lambda k: bool(k in cache) if pd.notna(k) else False)
    out["chembl_exact_mapped"] = out["standard_inchikey"].map(lambda k: bool(cache.get(k)) if pd.notna(k) else False)
    out["molecule_chembl_id"] = out["standard_inchikey"].map(
        lambda k: cache.get(k, [{}])[0].get("molecule_chembl_id") if pd.notna(k) and cache.get(k) else pd.NA
    )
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
                "attempted_compounds": int(len(attempted)),
                "unique_compound_ids": int(attempted["compound_id"].nunique()),
                "valid_inchikey_compounds": int(attempted["standard_inchikey"].notna().sum()),
                "queried_compounds": int(attempted["chembl_cache_queried"].sum()),
                "exact_mapped_compounds": int(attempted["chembl_exact_mapped"].sum()),
            }
        )
        denom = max(row["valid_inchikey_compounds"], 1)
        row["mapping_rate_valid_inchikey"] = row["exact_mapped_compounds"] / denom
        row["mapping_rate_attempted"] = row["exact_mapped_compounds"] / max(row["attempted_compounds"], 1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("attempted_compounds", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--fetch-limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0.04)
    args = parser.parse_args()

    family_universe, cluster_universe, compound_universe = build_universes()
    cache = seed_cache()
    all_keys = sorted(
        pd.concat(
            [
                family_universe["standard_inchikey"],
                cluster_universe["standard_inchikey"],
            ],
            ignore_index=True,
        )
        .dropna()
        .unique()
    )
    if args.fetch_missing:
        cache = fetch_missing(cache, all_keys, args.fetch_limit, args.delay)

    family_mapped = annotate_mapping(family_universe, cache)
    cluster_mapped = annotate_mapping(cluster_universe, cache)
    compound_mapped = annotate_mapping(compound_universe, cache)

    family_mapped.to_csv(FULL / "full_selected_compound_family_exact_match_rows.csv", index=False)
    cluster_mapped.to_csv(FULL / "full_selected_compound_cluster_exact_match_rows.csv", index=False)
    compound_mapped.to_csv(FULL / "full_selected_compound_exact_match_rows.csv", index=False)

    family_summary = summarize_group(family_mapped, ["family"])
    cluster_summary = summarize_group(cluster_mapped, ["cluster_rank", "cluster_label"])
    queried_keys = {key for key in all_keys if key in cache}
    mapped_keys = {key for key in all_keys if bool(cache.get(key))}
    compound_summary = {
        "n_high_confidence_events": int(pd.read_csv(HIGH_CONF, usecols=["event_id"])["event_id"].nunique()),
        "n_unique_compounds": int(compound_mapped["compound_id"].nunique()),
        "n_unique_compound_structure_rows": int(len(compound_mapped.drop_duplicates(["compound_id", "standard_inchikey"]))),
        "n_unique_smiles": int(compound_mapped["smiles"].nunique()),
        "n_unique_inchikeys_in_audit_rows": int(len(all_keys)),
        "n_valid_inchikey_compounds": int(compound_mapped["standard_inchikey"].notna().sum()),
        "n_cache_queried_compounds": int(compound_mapped["chembl_cache_queried"].sum()),
        "n_exact_mapped_compounds": int(compound_mapped["chembl_exact_mapped"].sum()),
        "n_cache_queried_inchikeys_in_audit_rows": int(len(queried_keys)),
        "n_exact_mapped_inchikeys_in_audit_rows": int(len(mapped_keys)),
        "inchikey_query_completeness": float(len(queried_keys) / max(len(all_keys), 1)),
        "overall_mapping_rate_valid_inchikey": float(
            compound_mapped["chembl_exact_mapped"].sum() / max(compound_mapped["standard_inchikey"].notna().sum(), 1)
        ),
        "overall_mapping_rate_all_compounds": float(
            compound_mapped["chembl_exact_mapped"].sum() / max(compound_mapped["compound_id"].nunique(), 1)
        ),
        "cache_size_inchikeys": int(len(cache)),
        "cache_mapped_inchikeys": int(sum(bool(v) for v in cache.values())),
        "fetch_missing": bool(args.fetch_missing),
        "fetch_limit": args.fetch_limit,
    }
    family_summary.to_csv(FULL / "full_selected_family_exact_match_summary.csv", index=False)
    cluster_summary.to_csv(FULL / "full_selected_cluster_exact_match_summary.csv", index=False)
    dump_json(FULL / "full_chembl_exact_audit_summary.json", compound_summary)
    print(json.dumps(compound_summary, indent=2))
    print(f"Wrote full ChEMBL exact-match audit to {FULL}")


if __name__ == "__main__":
    main()
