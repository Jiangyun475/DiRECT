#!/usr/bin/env python3
"""Audit Figure 5E six-group external coverage across datasets and match rules.

This script is deliberately diagnostic. It does not overwrite manuscript figures.
It asks whether the six Panel C selected-fragment groups can be externally covered
by changing only the matching rule or by switching to other already staged
external response datasets.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import fisher_exact


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
STORY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
HERE = STORY / "figure5_v7_fragment_explanation_external_audit"
SRC = STORY / "outputs_v1/figure5e_external_substructure_consistency_fast_v3"
V1_SRC = STORY / "outputs_v1/figure5e_external_substructure_consistency_v1"
FIG6 = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
DATA = HERE / "data"
DATA.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]


DATASETS: list[tuple[str, Path, str]] = [
    (
        "CMap2020_24h_current",
        V1_SRC / "figure5e_cmap24_external_response_rows_used.csv",
        "Current Figure 5E CMap2020 24h staged rows",
    ),
    (
        "CMap2020_6h_random1k_combined",
        FIG6 / "figure6_l1000_like_cmap2020_6h_time_shift_random1k_v1_combined.csv",
        "CMap2020 6h time-shift random1k combined",
    ),
    (
        "Phase1_MCF7_24h_random1k",
        FIG6 / "figure6_l1000_like_phase1_mcf7_24h_decontam_random1k_v1.csv",
        "LINCS Phase I MCF7 24h decontaminated random1k",
    ),
    (
        "GEO_additional_recovered_MCF7",
        FIG6 / "v2_runs/figure6_external_de_additional_recovered_geo_mcf7_direct_v2_cleaned_input.csv",
        "Recovered GEO MCF7 external DE rows",
    ),
    (
        "GEO_more_exact_cell_MCF7",
        FIG6 / "v2_runs/figure6_external_de_more_exact_cell_mcf7_direct_v2_cleaned_input.csv",
        "More exact-cell MCF7 external DE rows",
    ),
    (
        "GEO_GSE310291_MCF7_ER",
        FIG6 / "v2_runs/figure6_external_de_gse310291_mcf7_er_perturbation_direct_v2_cleaned_input.csv",
        "GSE310291 MCF7 ER perturbation rows",
    ),
    (
        "GEO_GSE25412_MCF7_resveratrol",
        FIG6 / "v2_runs/figure6_external_de_gse25412_mcf7_resveratrol_direct_v2_cleaned_input.csv",
        "GSE25412 MCF7 resveratrol rows",
    ),
    (
        "GEO_GSE2584_MCF7_5FU",
        FIG6 / "v2_runs/figure6_external_de_gse2584_mcf7_5fu_direct_v2_cleaned_input.csv",
        "GSE2584 MCF7 5-FU rows",
    ),
    (
        "GEO_GSE9008_A549_resveratrol",
        FIG6 / "v2_runs/figure6_external_de_gse9008_a549_resveratrol_direct_v2_cleaned_input.csv",
        "GSE9008 A549 resveratrol rows",
    ),
    (
        "GEO_GSE146982_A549_metformin",
        FIG6 / "v2_runs/figure6_external_de_gse146982_a549_metformin_direct_v2_cleaned_input.csv",
        "GSE146982 A549 metformin rows",
    ),
    (
        "GEO_GSE235681_A549_BPDE",
        FIG6 / "v2_runs/figure6_external_de_gse235681_a549_bpde_direct_v2_cleaned_input.csv",
        "GSE235681 A549 BPDE rows",
    ),
]


def safe_query(pattern: str | float | None) -> Chem.Mol | None:
    if pattern is None or pd.isna(pattern):
        return None
    text = str(pattern)
    mol = Chem.MolFromSmiles(text)
    if mol is not None:
        return mol
    mol = Chem.MolFromSmiles(text, sanitize=False)
    if mol is not None:
        return mol
    try:
        return Chem.MolFromSmarts(text)
    except Exception:
        return None


def safe_mol(smiles: str | float | None) -> Chem.Mol | None:
    if smiles is None or pd.isna(smiles):
        return None
    try:
        return Chem.MolFromSmiles(str(smiles))
    except Exception:
        return None


def clear_stereo(mol: Chem.Mol) -> Chem.Mol:
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    return mol


def mol_to_query_smiles(mol: Chem.Mol | None) -> str:
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""


def mcs_query(mols: list[Chem.Mol]) -> tuple[str, Chem.Mol | None]:
    if len(mols) == 0:
        return "", None
    if len(mols) == 1:
        return mol_to_query_smiles(mols[0]), mols[0]
    try:
        res = rdFMCS.FindMCS(
            mols,
            timeout=10,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            matchValences=False,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
        )
        if res.canceled or not res.smartsString:
            return "", None
        return res.smartsString, Chem.MolFromSmarts(res.smartsString)
    except Exception:
        return "", None


def representative_scaffold_query(smiles: str) -> tuple[str, Chem.Mol | None]:
    mol = safe_query(smiles)
    if mol is None:
        return "", None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(clear_stereo(mol))
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return "", None
        return Chem.MolToSmiles(scaffold, canonical=True), scaffold
    except Exception:
        return "", None


def load_groups() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(SRC / "figure5e_panel_c_groups_used.csv")
    fragments = pd.read_csv(SRC / "figure5e_panel_c_group_fragments_used.csv")
    panel = panel[panel["proposed_group_label"].isin(GROUP_ORDER)].copy()
    fragments = fragments[fragments["proposed_group_label"].isin(GROUP_ORDER)].copy()
    return panel, fragments


def build_query_sets(panel: pd.DataFrame, fragments: pd.DataFrame) -> pd.DataFrame:
    records = []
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
        raw_mols = [safe_query(x) for x in group_frags]
        raw_mols = [m for m in raw_mols if m is not None]
        nostereo_mols = [clear_stereo(m) for m in raw_mols]
        mcs_smarts, mcs_mol = mcs_query(nostereo_mols)
        scaffold_smiles, scaffold_mol = representative_scaffold_query(rep)

        strategies: list[tuple[str, list[tuple[str, Chem.Mol]], str]] = [
            (
                "any_selected_fragment",
                [(x, safe_query(x)) for x in group_frags if safe_query(x) is not None],
                ";".join(group_frags),
            ),
            (
                "representative_fragment",
                [(rep, safe_query(rep))] if safe_query(rep) is not None else [],
                rep,
            ),
            (
                "any_selected_fragment_no_stereo",
                [
                    (mol_to_query_smiles(clear_stereo(safe_query(x))), clear_stereo(safe_query(x)))
                    for x in group_frags
                    if safe_query(x) is not None
                ],
                ";".join(sorted({mol_to_query_smiles(m) for m in nostereo_mols if m is not None})),
            ),
            (
                "representative_fragment_no_stereo",
                [(mol_to_query_smiles(clear_stereo(safe_query(rep))), clear_stereo(safe_query(rep)))]
                if safe_query(rep) is not None
                else [],
                mol_to_query_smiles(clear_stereo(safe_query(rep))) if safe_query(rep) is not None else "",
            ),
            (
                "group_mcs_core",
                [(mcs_smarts, mcs_mol)] if mcs_mol is not None else [],
                mcs_smarts,
            ),
            (
                "representative_murcko_scaffold",
                [(scaffold_smiles, scaffold_mol)] if scaffold_mol is not None else [],
                scaffold_smiles,
            ),
        ]
        for strategy, queries, query_text in strategies:
            records.append(
                {
                    "group": group,
                    "strategy": strategy,
                    "internal_direction": meta["direction"],
                    "internal_log_or_up": meta["log_odds_ratio_up"],
                    "representative_item": rep,
                    "query_text": query_text,
                    "n_queries": len(queries),
                    "queries": queries,
                }
            )
    return pd.DataFrame(records)


def load_external(path: Path) -> pd.DataFrame:
    usecols = None
    header = pd.read_csv(path, nrows=0)
    preferred = [
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "ChemicalID_std",
        "smiles",
        "standard_inchikey",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "logFC",
        "direct_explanation_overlap",
    ]
    usecols = [c for c in preferred if c in header.columns]
    rows = pd.read_csv(path, usecols=usecols)
    rows = rows.dropna(subset=["smiles", "external_direction"]).copy()
    rows = rows[rows["external_direction"].isin(["up", "down"])].copy()
    if "direct_explanation_overlap" in rows.columns:
        rows = rows[~rows["direct_explanation_overlap"].astype(bool)].copy()
    if "ChemicalID_std" not in rows.columns:
        rows["ChemicalID_std"] = ""
    if "standard_inchikey" not in rows.columns:
        rows["standard_inchikey"] = ""
    if "ChemicalName" not in rows.columns:
        rows["ChemicalName"] = rows["ChemicalID_std"].astype(str)
    rows["compound_key"] = rows["ChemicalID_std"].fillna("").astype(str)
    missing_key = rows["compound_key"].eq("") | rows["compound_key"].eq("nan")
    rows.loc[missing_key, "compound_key"] = rows.loc[missing_key, "standard_inchikey"].fillna("").astype(str)
    still_missing = rows["compound_key"].eq("") | rows["compound_key"].eq("nan")
    rows.loc[still_missing, "compound_key"] = rows.loc[still_missing, "ChemicalName"].fillna("").astype(str)
    rows["external_is_up"] = rows["external_direction"].eq("up")
    return rows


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


def hit_compounds(compounds: pd.DataFrame, queries: list[tuple[str, Chem.Mol]]) -> tuple[set[str], dict[str, list[str]]]:
    hits: set[str] = set()
    matched_queries: dict[str, list[str]] = {}
    for compound in compounds.itertuples(index=False):
        mol = compound.mol
        if mol is None:
            continue
        compound_hits: list[str] = []
        for query_name, query_mol in queries:
            if query_mol is None:
                continue
            try:
                if mol.HasSubstructMatch(query_mol, useChirality=False):
                    compound_hits.append(query_name)
            except Exception:
                pass
        if compound_hits:
            key = str(compound.compound_key)
            hits.add(key)
            matched_queries[key] = compound_hits
    return hits, matched_queries


def summarize_dataset(dataset_name: str, path: Path, note: str, queries: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    rows = load_external(path)
    compounds = rows[["compound_key", "ChemicalID_std", "ChemicalName", "smiles", "standard_inchikey"]].drop_duplicates(
        "compound_key"
    )
    compounds = compounds.copy()
    compounds["mol"] = compounds["smiles"].map(safe_mol)

    records = []
    examples = []
    total_up = int(rows["external_is_up"].sum())
    total_down = int((~rows["external_is_up"]).sum())
    for qrow in queries.itertuples(index=False):
        hitset, matched_queries = hit_compounds(compounds, qrow.queries)
        exposed_mask = rows["compound_key"].astype(str).isin(hitset)
        exposed = rows[exposed_mask]
        background = rows[~exposed_mask]
        up_in = int(exposed["external_is_up"].sum())
        down_in = int((~exposed["external_is_up"]).sum())
        up_out = int(background["external_is_up"].sum())
        down_out = int((~background["external_is_up"]).sum())
        if up_in + down_in > 0:
            log_or, low, high, p = ci_log_or(up_in, down_in, up_out, down_out)
        else:
            log_or, low, high, p = float("nan"), float("nan"), float("nan"), float("nan")
        expected_sign = 1 if qrow.internal_direction == "up" else -1
        records.append(
            {
                "dataset": dataset_name,
                "dataset_note": note,
                "path": str(path),
                "strategy": qrow.strategy,
                "group": qrow.group,
                "internal_direction": qrow.internal_direction,
                "internal_log_or_up": qrow.internal_log_or_up,
                "representative_item": qrow.representative_item,
                "query_text": qrow.query_text,
                "n_queries": qrow.n_queries,
                "n_external_rows": len(rows),
                "n_external_compounds": len(compounds),
                "external_total_up": total_up,
                "external_total_down": total_down,
                "hit_compounds": len(hitset),
                "exposed_events": len(exposed),
                "up_in": up_in,
                "down_in": down_in,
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
            sample = compounds[compounds["compound_key"].astype(str).isin(hitset)].head(8)
            for ex in sample.itertuples(index=False):
                examples.append(
                    {
                        "dataset": dataset_name,
                        "strategy": qrow.strategy,
                        "group": qrow.group,
                        "compound_key": ex.compound_key,
                        "ChemicalID_std": ex.ChemicalID_std,
                        "ChemicalName": ex.ChemicalName,
                        "standard_inchikey": ex.standard_inchikey,
                        "smiles": ex.smiles,
                        "matched_queries": ";".join(matched_queries.get(str(ex.compound_key), [])),
                    }
                )
    return records, examples


def main() -> None:
    panel, fragments = load_groups()
    queries = build_query_sets(panel, fragments)
    query_manifest = queries.drop(columns=["queries"]).copy()
    query_manifest.to_csv(DATA / "figure5e_external_dataset_query_manifest_candidate.csv", index=False)

    all_records: list[dict] = []
    all_examples: list[dict] = []
    for dataset_name, path, note in DATASETS:
        if not path.exists():
            continue
        records, examples = summarize_dataset(dataset_name, path, note, queries)
        all_records.extend(records)
        all_examples.extend(examples)

    summary = pd.DataFrame(all_records)
    examples = pd.DataFrame(all_examples)
    summary.to_csv(DATA / "figure5e_external_dataset_coverage_strategy_audit_candidate.csv", index=False)
    examples.to_csv(DATA / "figure5e_external_dataset_coverage_strategy_examples_candidate.csv", index=False)

    compact = summary[
        summary["strategy"].isin(
            [
                "any_selected_fragment",
                "representative_fragment",
                "any_selected_fragment_no_stereo",
                "group_mcs_core",
                "representative_murcko_scaffold",
            ]
        )
    ][
        [
            "dataset",
            "strategy",
            "group",
            "internal_direction",
            "hit_compounds",
            "exposed_events",
            "up_in",
            "down_in",
            "log_or_up",
            "direction_match",
            "query_text",
        ]
    ].copy()
    compact.to_csv(DATA / "figure5e_external_dataset_coverage_strategy_compact_candidate.csv", index=False)
    print(compact.to_string(index=False, max_colwidth=42))


if __name__ == "__main__":
    main()
