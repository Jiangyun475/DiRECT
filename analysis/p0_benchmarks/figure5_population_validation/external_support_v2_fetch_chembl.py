#!/usr/bin/env python3
"""Fetch expanded ChEMBL exact-match support for Figure 5E.

This is intentionally separate from `external_support_v2_analyze.py` because it
uses the ChEMBL API. It builds a selected-fragment family focus universe, queries
exact structure matches by InChIKey, fetches human binding assay targets, and
summarizes target-family spectra.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
FIG5 = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
REFRAME = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527"
OLD_TABLES = REFRAME / "tables"
OLD_CACHE = REFRAME / "cache"
OUT = FIG5 / "external_support_v2" / "chembl_expanded"
CACHE = OUT / "cache"

HIGH_CONF = OLD_TABLES / "high_confidence_events_with_fragment_families.csv"

FAMILIES = [
    "amino_alcohol",
    "aromatic_amine",
    "aromatic_ring",
    "halogenated_aromatic",
    "amide",
    "heteroaromatic_ring",
    "aliphatic_heterocycle",
    "tertiary_amine",
    "cyclic_amine",
]

TARGET_ORDER = [
    "kinase",
    "nuclear_receptor",
    "enzyme_other",
    "protease",
    "transporter",
    "ion_channel",
    "other_or_unclassified",
]

TARGET_LABELS = {
    "kinase": "Kinase",
    "nuclear_receptor": "Nuclear\nreceptor",
    "enzyme_other": "Other\nenzyme",
    "protease": "Protease",
    "transporter": "Transporter",
    "ion_channel": "Ion\nchannel",
    "other_or_unclassified": "Other",
}

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "halogenated_aromatic": "Halogenated aromatic",
    "amide": "Amide",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "tertiary_amine": "Tertiary amine",
    "cyclic_amine": "Cyclic amine",
}

COLORS = {
    "ink": "#202020",
    "muted": "#666666",
    "selected": "#B74A2A",
}


class ChemblClient:
    def __init__(self, delay: float = 0.08, timeout: int = 40):
        self.session = requests.Session()
        self.delay = delay
        self.timeout = timeout
        self.base = "https://www.ebi.ac.uk/chembl/api/data"
        self.last = 0.0

    def get_json(self, endpoint: str, params: dict | None = None) -> dict:
        elapsed = time.time() - self.last
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        url = f"{self.base}/{endpoint}"
        for attempt in range(5):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
                self.last = time.time()
                if r.status_code == 429:
                    time.sleep(2 + attempt)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(endpoint)


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default):
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return default


def dump_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def seed_cache(name: str, default):
    path = CACHE / name
    if path.exists():
        return load_json(path, default)
    old = OLD_CACHE / name
    value = load_json(old, default)
    dump_json(path, value)
    return value


def safe_inchikey(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def top_level_target_family(classes: list[str], target_name: str | None) -> str:
    text = " ".join(classes + [str(target_name or "")]).lower()
    rules = [
        ("kinase", ["kinase", "tk protein kinase", "st protein kinase"]),
        ("ion_channel", ["ion channel", "voltage-gated", "ligand-gated"]),
        ("nuclear_receptor", ["nuclear receptor", "steroid receptor", "glucocorticoid receptor"]),
        ("protease", ["protease", "peptidase"]),
        ("transporter", ["transporter", "slc", "abc transporter"]),
        ("enzyme_other", ["enzyme", "oxidoreductase", "transferase", "hydrolase", "lyase", "isomerase"]),
    ]
    for label, needles in rules:
        if any(n in text for n in needles):
            return label
    return "other_or_unclassified"


def build_focus(max_per_family: int) -> pd.DataFrame:
    cols = [
        "event_id",
        "compound_id",
        "smiles",
        "confidence",
        "selected_family_memberships",
        "fragment_margin",
        "label",
        "cell",
        "gene_id",
    ]
    events = pd.read_csv(HIGH_CONF, usecols=cols)
    events["family"] = events["selected_family_memberships"].fillna("").str.split(";")
    focus = events.explode("family")
    focus = focus[focus["family"].isin(FAMILIES)].copy()
    focus = (
        focus.sort_values(["family", "confidence", "fragment_margin"], ascending=[True, False, False])
        .drop_duplicates(["family", "compound_id"])
        .groupby("family", group_keys=False)
        .head(max_per_family)
        .copy()
    )
    focus["standard_inchikey"] = focus["smiles"].map(safe_inchikey)
    focus.to_csv(OUT / "chembl_expanded_focus_compounds.csv", index=False)
    return focus


def fetch_molecules(client: ChemblClient, inchikeys: list[str]) -> dict:
    cache = seed_cache("chembl_molecule_map_by_inchikey.json", {})
    missing = [k for k in inchikeys if k and k not in cache]
    for i, key in enumerate(missing, 1):
        data = client.get_json("molecule.json", params={"molecule_structures__standard_inchi_key": key, "limit": 5})
        mols = data.get("molecules", [])
        cache[key] = [
            {
                "molecule_chembl_id": m.get("molecule_chembl_id"),
                "pref_name": m.get("pref_name"),
                "max_phase": m.get("max_phase"),
            }
            for m in mols
            if m.get("molecule_chembl_id")
        ]
        if i % 50 == 0:
            dump_json(CACHE / "chembl_molecule_map_by_inchikey.json", cache)
    dump_json(CACHE / "chembl_molecule_map_by_inchikey.json", cache)
    return cache


def fetch_activities(client: ChemblClient, molecule_ids: list[str]) -> dict:
    cache = seed_cache("chembl_activities_by_molecule.json", {})
    missing = [m for m in molecule_ids if m and m not in cache]
    for i, mol_id in enumerate(missing, 1):
        acts = []
        offset = 0
        while True:
            data = client.get_json(
                "activity.json",
                params={
                    "molecule_chembl_id": mol_id,
                    "target_organism": "Homo sapiens",
                    "assay_type": "B",
                    "confidence_score__gte": 7,
                    "pchembl_value__isnull": "false",
                    "limit": 1000,
                    "offset": offset,
                },
            )
            for a in data.get("activities", []):
                acts.append(
                    {
                        "activity_id": a.get("activity_id"),
                        "target_chembl_id": a.get("target_chembl_id"),
                        "target_pref_name": a.get("target_pref_name"),
                        "pchembl_value": a.get("pchembl_value"),
                        "standard_type": a.get("standard_type"),
                        "confidence_score": a.get("confidence_score"),
                    }
                )
            if data.get("page_meta", {}).get("next") is None:
                break
            offset += 1000
            if offset >= 5000:
                break
        cache[mol_id] = acts
        if i % 25 == 0:
            dump_json(CACHE / "chembl_activities_by_molecule.json", cache)
    dump_json(CACHE / "chembl_activities_by_molecule.json", cache)
    return cache


def fetch_target_map(client: ChemblClient, target_ids: list[str]) -> dict:
    target_cache = seed_cache("chembl_targets.json", {})
    component_cache = seed_cache("chembl_target_components.json", {})
    class_cache = seed_cache("chembl_protein_classes.json", {})

    for i, tid in enumerate([x for x in target_ids if x and x not in target_cache], 1):
        target_cache[tid] = client.get_json(f"target/{tid}.json")
        if i % 50 == 0:
            dump_json(CACHE / "chembl_targets.json", target_cache)
    dump_json(CACHE / "chembl_targets.json", target_cache)

    component_ids = set()
    for t in target_cache.values():
        for comp in t.get("target_components") or []:
            cid = comp.get("component_id")
            if cid is not None:
                component_ids.add(str(cid))
    for i, cid in enumerate([x for x in component_ids if x not in component_cache], 1):
        component_cache[cid] = client.get_json(f"target_component/{cid}.json")
        if i % 50 == 0:
            dump_json(CACHE / "chembl_target_components.json", component_cache)
    dump_json(CACHE / "chembl_target_components.json", component_cache)

    class_ids = set()
    for comp in component_cache.values():
        for item in comp.get("protein_classifications") or []:
            pcid = item.get("protein_classification_id") or item.get("protein_class_id")
            if pcid is not None:
                class_ids.add(str(pcid))
    for i, pcid in enumerate([x for x in class_ids if x not in class_cache], 1):
        class_cache[pcid] = client.get_json(f"protein_classification/{pcid}.json")
        if i % 100 == 0:
            dump_json(CACHE / "chembl_protein_classes.json", class_cache)
    dump_json(CACHE / "chembl_protein_classes.json", class_cache)

    out = {}
    for tid, t in target_cache.items():
        classes = []
        genes = []
        for comp in t.get("target_components") or []:
            cid = comp.get("component_id")
            if cid is None:
                continue
            for syn in comp.get("target_component_synonyms") or []:
                if syn.get("syn_type") == "GENE_SYMBOL":
                    genes.append(syn.get("component_synonym"))
            comp_detail = component_cache.get(str(cid), {})
            for item in comp_detail.get("protein_classifications") or []:
                pcid = item.get("protein_classification_id") or item.get("protein_class_id")
                pc = class_cache.get(str(pcid), {})
                if pc.get("protein_class_desc"):
                    classes.append(pc["protein_class_desc"])
                elif pc.get("pref_name"):
                    classes.append(pc["pref_name"])
        out[tid] = {
            "target_pref_name": t.get("pref_name"),
            "gene_symbols": sorted(set(g for g in genes if g)),
            "protein_classes": sorted(set(classes)),
        }
    return out


def plot_heatmap(contingency: pd.DataFrame) -> None:
    frac = contingency.div(contingency.sum(axis=1), axis=0).fillna(0)
    frac = frac.loc[frac.sum(axis=1) > 0, TARGET_ORDER]
    rows = frac.index.tolist()
    data = frac.to_numpy()
    labels = [FAMILY_LABELS.get(x, x) for x in rows]
    fig, ax = plt.subplots(figsize=(7.4, max(3.0, 0.46 * len(rows) + 1.0)), constrained_layout=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "chembl_direct", ["#F7F7F7", "#EEE4E0", "#D99A80", COLORS["selected"]]
    )
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(rows)), labels)
    ax.set_xticks(np.arange(len(TARGET_ORDER)), [TARGET_LABELS[x] for x in TARGET_ORDER])
    ax.set_title("Expanded ChEMBL exact-mapped target-family spectra", loc="left", fontweight="bold")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if val >= 0.08:
                ax.text(j, i, f"{val * 100:.0f}%", ha="center", va="center", fontsize=6.2, color="white" if val > 0.55 else COLORS["ink"])
    cbar = fig.colorbar(im, ax=ax, shrink=0.75)
    cbar.set_label("compound-target fraction")
    fig.savefig(OUT / "chembl_expanded_target_family_heatmap.png", dpi=450, bbox_inches="tight")
    fig.savefig(OUT / "chembl_expanded_target_family_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-family", type=int, default=300)
    args = parser.parse_args()
    ensure_dirs()

    focus = build_focus(args.max_per_family)
    client = ChemblClient()
    status = client.get_json("status.json")
    mol_map = fetch_molecules(client, sorted(focus["standard_inchikey"].dropna().unique()))

    mapped_rows = []
    for row in focus.itertuples(index=False):
        mols = mol_map.get(row.standard_inchikey, []) if row.standard_inchikey else []
        for m in mols[:1]:
            mapped_rows.append(
                {
                    "family": row.family,
                    "compound_id": row.compound_id,
                    "smiles": row.smiles,
                    "standard_inchikey": row.standard_inchikey,
                    **m,
                }
            )
    mapped = pd.DataFrame(mapped_rows)
    mapped.to_csv(OUT / "chembl_expanded_exact_mapped_compounds.csv", index=False)
    molecule_ids = sorted(mapped["molecule_chembl_id"].dropna().unique()) if len(mapped) else []
    activities = fetch_activities(client, molecule_ids)
    target_ids = sorted({a.get("target_chembl_id") for acts in activities.values() for a in acts if a.get("target_chembl_id")})
    target_map = fetch_target_map(client, target_ids)

    act_rows = []
    for row in mapped.itertuples(index=False):
        acts = activities.get(row.molecule_chembl_id, [])
        best = {}
        for a in acts:
            tid = a.get("target_chembl_id")
            if not tid:
                continue
            try:
                pchembl = float(a.get("pchembl_value"))
            except Exception:
                continue
            if tid not in best or pchembl > best[tid]["pchembl_value"]:
                best[tid] = {**a, "pchembl_value": pchembl}
        for tid, a in best.items():
            t = target_map.get(tid, {})
            classes = t.get("protein_classes") or []
            act_rows.append(
                {
                    "family": row.family,
                    "compound_id": row.compound_id,
                    "molecule_chembl_id": row.molecule_chembl_id,
                    "target_chembl_id": tid,
                    "target_pref_name": t.get("target_pref_name") or a.get("target_pref_name"),
                    "gene_symbols": ";".join(t.get("gene_symbols") or []),
                    "protein_classes": "; ".join(classes),
                    "target_family": top_level_target_family(classes, t.get("target_pref_name") or a.get("target_pref_name")),
                    "best_pchembl_value": a["pchembl_value"],
                    "standard_type": a.get("standard_type"),
                    "chembl_version": status.get("chembl_db_version"),
                    "chembl_release_date": status.get("chembl_release_date"),
                }
            )
    act = pd.DataFrame(act_rows)
    act.to_csv(OUT / "chembl_expanded_compound_target_family_long.csv", index=False)

    mapping = (
        focus.groupby("family")
        .agg(attempted_compound_family_rows=("compound_id", "nunique"))
        .reset_index()
        .merge(
            mapped.groupby("family")
            .agg(
                exact_mapped_compound_family_rows=("compound_id", "nunique"),
                exact_mapped_unique_chembl_molecules=("molecule_chembl_id", "nunique"),
            )
            .reset_index(),
            on="family",
            how="left",
        )
        .fillna(0)
    )
    mapping["mapping_rate"] = mapping["exact_mapped_compound_family_rows"] / mapping["attempted_compound_family_rows"]
    mapping.to_csv(OUT / "chembl_expanded_mapping_success_by_family.csv", index=False)

    if len(act):
        contingency = pd.crosstab(act["family"], act["target_family"]).reindex(columns=TARGET_ORDER, fill_value=0)
        contingency.to_csv(OUT / "chembl_expanded_target_family_contingency.csv")
        plot_heatmap(contingency)
    else:
        contingency = pd.DataFrame()

    summary = {
        "chembl_db_version": status.get("chembl_db_version"),
        "chembl_release_date": status.get("chembl_release_date"),
        "max_per_family": args.max_per_family,
        "families": FAMILIES,
        "focus_compound_family_rows": int(len(focus)),
        "exact_mapped_compound_family_rows": int(len(mapped)),
        "exact_mapped_molecules": int(mapped["molecule_chembl_id"].nunique()) if len(mapped) else 0,
        "compound_target_rows": int(len(act)),
        "target_families": int(act["target_family"].nunique()) if len(act) else 0,
    }
    with (OUT / "chembl_expanded_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
