#!/usr/bin/env python3
"""Full-ChEMBL substructure containment for current Figure 5C D/U groups."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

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
CHEMBL_LIB = HERE / "data/figure5de_selected_vs_random_chembl_target_sublib_candidate/chembl_substruct_library_index.csv"
DATA = HERE / "data"

GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]


def safe_query(pattern: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(str(pattern))
    if mol is not None:
        return mol
    mol = Chem.MolFromSmarts(str(pattern))
    if mol is not None:
        return mol
    return None


def load_queries() -> pd.DataFrame:
    panel = pd.read_csv(SRC / "figure5e_panel_c_groups_used.csv")
    panel = panel[panel["proposed_group_label"].isin(GROUP_ORDER)].copy()
    rows = []
    for row in panel.itertuples(index=False):
        query = safe_query(str(row.representative_item))
        rows.append(
            {
                "group": row.proposed_group_label,
                "cluster_rank": int(row.cluster_rank),
                "cluster_label": row.cluster_label,
                "direction": row.direction,
                "n_events": int(row.n_events),
                "log_odds_ratio_up": float(row.log_odds_ratio_up),
                "dominant_family": row.dominant_family,
                "representative_item": row.representative_item,
                "query_valid": query is not None,
                "query_smarts": Chem.MolToSmarts(query) if query is not None else "",
                "_query_mol": query,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    queries = load_queries()
    valid = queries[queries["query_valid"]].copy()
    counts = {str(row["group"]): 0 for _, row in valid.iterrows()}
    examples = {str(row["group"]): [] for _, row in valid.iterrows()}
    query_mols = {str(row["group"]): row["_query_mol"] for _, row in valid.iterrows()}

    scanned = 0
    valid_mols = 0
    invalid_mols = 0
    for chunk in pd.read_csv(CHEMBL_LIB, chunksize=100_000):
        for row in chunk.itertuples(index=False):
            scanned += 1
            mol = Chem.MolFromSmiles(str(row.canonical_smiles))
            if mol is None:
                invalid_mols += 1
                continue
            valid_mols += 1
            for group, query in query_mols.items():
                try:
                    hit = mol.HasSubstructMatch(query, useChirality=False)
                except Exception:
                    hit = False
                if hit:
                    counts[group] += 1
                    if len(examples[group]) < 12:
                        examples[group].append(
                            {
                                "group": group,
                                "molecule_chembl_id": row.molecule_chembl_id,
                                "molregno": row.molregno,
                                "canonical_smiles": row.canonical_smiles,
                            }
                        )
        print(f"processed {scanned:,} ChEMBL rows", flush=True)

    rows = []
    for row in valid.itertuples(index=False):
        count = int(counts[str(row.group)])
        rows.append(
            {
                "group": row.group,
                "cluster_rank": row.cluster_rank,
                "cluster_label": row.cluster_label,
                "direction": row.direction,
                "n_events": row.n_events,
                "log_odds_ratio_up": row.log_odds_ratio_up,
                "dominant_family": row.dominant_family,
                "representative_item": row.representative_item,
                "query_smarts": row.query_smarts,
                "chembl_molecules_containing_query": count,
                "chembl_valid_molecules_scanned": int(valid_mols),
                "chembl_containment_rate": count / max(valid_mols, 1),
            }
        )
    summary = pd.DataFrame(rows).sort_values("group")
    examples_df = pd.DataFrame([item for group_items in examples.values() for item in group_items])
    summary.to_csv(DATA / "figure5c_current_groups_full_chembl_containment_candidate.csv", index=False)
    examples_df.to_csv(DATA / "figure5c_current_groups_full_chembl_containment_examples_candidate.csv", index=False)
    print(summary.to_string(index=False))
    print(f"valid_mols={valid_mols:,}; invalid_mols={invalid_mols:,}; scanned={scanned:,}")


if __name__ == "__main__":
    main()
