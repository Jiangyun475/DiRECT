#!/usr/bin/env python3
"""Build Figure 6 external validation candidate tables.

This script uses the local CTD-style environmental/toxicology expression
dataset and compares it with the current DIRECT high-confidence event table.
It also prepares a candidate panel for environmental chemical inference if the
direct overlap is too small for a main figure.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
CTD_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline/splits_v6_n2/splits_v6_n2")
HIGH_CONF = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/high_confidence_events_with_fragment_families.csv"
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"

ENVIRONMENTAL_PATTERN = re.compile(
    "|".join(
        [
            "bisphenol",
            "phthalate",
            "benzo\\(a\\)pyrene",
            "benzopyrene",
            "tetrachlorodibenzodioxin",
            "\\bTCDD\\b",
            "dioxin",
            "PCB",
            "biphenyl",
            "ozone",
            "aflatoxin",
            "formaldehyde",
            "acetaldehyde",
            "hydrogen peroxide",
            "hydroperoxide",
            "rotenone",
            "paraquat",
            "chlorpyrifos",
            "atrazine",
            "deoxynivalenol",
            "benzene",
            "toluene",
            "xylene",
            "trichloroethylene",
            "tetrachloroethylene",
            "vinyl chloride",
            "styrene",
            "butadiene",
            "acrylamide",
            "nonylphenol",
            "octylphenol",
            "zearalenone",
            "tributyltin",
            "mercur",
            "cadmium",
            "arsenic",
            "lead",
            "nickel",
            "chromium",
            "cobalt",
            "hydroquinone",
            "naphthalene",
            "glyphosate",
            "malathion",
            "fumonisin",
        ]
    ),
    re.IGNORECASE,
)

LIKELY_THERAPEUTIC_PATTERN = re.compile(
    "|".join(
        [
            "dexamethasone",
            "estradiol",
            "tamoxifen",
            "bicalutamide",
            "trichostatin",
            "vorinostat",
            "doxorubicin",
            "vinblastine",
            "hydrocortisone",
            "progesterone",
            "insulin",
            "rapamycin",
            "metformin",
            "aspirin",
        ]
    ),
    re.IGNORECASE,
)

PRIORITY_CHEMICALS = [
    "Benzo(a)pyrene",
    "Tetrachlorodibenzodioxin",
    "bisphenol A",
    "Ozone",
    "Aflatoxin B1",
    "Formaldehyde",
    "Hydrogen Peroxide",
    "bisphenol S",
    "Rotenone",
    "Paraquat",
    "Diethylhexyl Phthalate",
    "Dibutyl Phthalate",
    "Chlorpyrifos",
    "Atrazine",
    "deoxynivalenol",
    "Benzene",
    "Zearalenone",
    "tributyltin",
    "Acrylamide",
    "nonylphenol",
]


def safe_inchikey(smiles: object) -> str | None:
    if pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def direction_from_actions(actions: object, label: object) -> str:
    text = str(actions).lower()
    has_up = "increases^expression" in text
    has_down = "decreases^expression" in text
    if has_up and not has_down:
        return "up"
    if has_down and not has_up:
        return "down"
    if has_up and has_down:
        return "mixed"
    try:
        return "up" if int(label) == 1 else "down"
    except Exception:
        return "unknown"


def load_ctd() -> pd.DataFrame:
    frames = []
    for path in sorted(CTD_ROOT.glob("subset_*/full_data.pkl")):
        df = pd.read_pickle(path)
        df["subset"] = path.parent.name
        frames.append(df)
    ctd = pd.concat(frames, ignore_index=True)
    ctd = ctd.drop_duplicates(["ChemicalID_std", "GeneID_std", "Interaction", "PubMedIDs", "label"]).copy()
    ctd["chemical_name_norm"] = ctd["ChemicalName"].map(normalize_name)
    ctd["gene_symbol_norm"] = ctd["GeneSymbol"].astype(str).str.upper()
    ctd["external_direction"] = [direction_from_actions(a, lab) for a, lab in zip(ctd["InteractionActions"], ctd["label"])]
    ctd["standard_inchikey"] = ctd["smiles"].map(safe_inchikey)
    ctd["is_human_mrna"] = ctd["Organism"].eq("Homo sapiens") & ctd["GeneForms"].astype(str).str.contains("mRNA", case=False, na=False)
    ctd["is_environmental_candidate"] = ctd["ChemicalName"].astype(str).str.contains(ENVIRONMENTAL_PATTERN, na=False)
    ctd["is_likely_therapeutic"] = ctd["ChemicalName"].astype(str).str.contains(LIKELY_THERAPEUTIC_PATTERN, na=False)
    ctd["is_priority_environmental"] = ctd["ChemicalName"].astype(str).isin(PRIORITY_CHEMICALS)
    return ctd


def pubmed_count(values: pd.Series) -> int:
    pmids = set()
    for value in values.dropna().astype(str):
        for item in re.split(r"[;|,]", value):
            item = item.strip()
            if item and item.lower() != "nan":
                pmids.add(item)
    return len(pmids)


def summarize_chemicals(ctd: pd.DataFrame) -> pd.DataFrame:
    env = ctd[ctd["is_human_mrna"] & ctd["is_environmental_candidate"] & ~ctd["is_likely_therapeutic"]].copy()
    summary = (
        env.groupby(["ChemicalName", "ChemicalID_std", "CasRN"], dropna=False)
        .agg(
            ctd_rows=("GeneSymbol", "size"),
            ctd_genes=("GeneSymbol", "nunique"),
            ctd_pmids=("PubMedIDs", pubmed_count),
            up_rows=("external_direction", lambda x: int((x == "up").sum())),
            down_rows=("external_direction", lambda x: int((x == "down").sum())),
            mixed_rows=("external_direction", lambda x: int((x == "mixed").sum())),
            valid_smiles=("standard_inchikey", lambda x: int(x.notna().any())),
            standard_inchikey=("standard_inchikey", lambda x: next((v for v in x if pd.notna(v)), "")),
            smiles=("smiles", lambda x: next((v for v in x if pd.notna(v)), "")),
        )
        .reset_index()
    )
    summary["priority_score"] = (
        summary["ctd_genes"].clip(upper=200)
        + 0.5 * summary["ctd_pmids"].clip(upper=80)
        + 20 * summary["valid_smiles"]
        + summary["ChemicalName"].isin(PRIORITY_CHEMICALS).astype(int) * 25
    )
    summary = summary.sort_values(["priority_score", "ctd_genes", "ctd_pmids"], ascending=False)
    return summary


def load_high_conf() -> pd.DataFrame:
    cols = [
        "event_id",
        "cell",
        "fold",
        "compound_id",
        "gene_id",
        "gene_symbol",
        "smiles",
        "label",
        "logit",
        "prob",
        "confidence",
        "gene_selected_abs_drop",
        "gene_random_abs_drop",
        "fragment_selected_abs_drop",
        "fragment_random_abs_drop",
        "gene_margin",
        "fragment_margin",
        "selected_gene_start",
        "selected_gene_end",
        "selected_fragment_smiles",
        "selected_family_memberships",
        "cmap_name",
        "compound_target",
        "compound_moa",
    ]
    high = pd.read_csv(HIGH_CONF, usecols=cols)
    high["gene_symbol_norm"] = high["gene_symbol"].astype(str).str.upper()
    high["gene_id_std"] = high["gene_id"].astype(str)
    high["model_direction"] = high["label"].map({1.0: "up", 0.0: "down", 1: "up", 0: "down"}).fillna("unknown")
    high["standard_inchikey"] = high["smiles"].map(safe_inchikey)
    high["transcript_selectivity"] = high["gene_selected_abs_drop"] / high["gene_random_abs_drop"].clip(lower=1e-6)
    high["fragment_selectivity"] = high["fragment_selected_abs_drop"] / high["fragment_random_abs_drop"].clip(lower=1e-6)
    return high


def build_overlap(ctd: pd.DataFrame, high: pd.DataFrame) -> pd.DataFrame:
    ctd_eval = ctd[
        ctd["is_human_mrna"]
        & ctd["is_environmental_candidate"]
        & ~ctd["is_likely_therapeutic"]
        & ctd["standard_inchikey"].notna()
        & ctd["external_direction"].isin(["up", "down", "mixed"])
    ].copy()
    ctd_eval["gene_id_std"] = ctd_eval["GeneID_std"].astype(str)

    ctd_collapsed = (
        ctd_eval.groupby(["standard_inchikey", "gene_id_std"], dropna=False)
        .agg(
            ChemicalName=("ChemicalName", "first"),
            ChemicalID_std=("ChemicalID_std", "first"),
            CasRN=("CasRN", "first"),
            GeneSymbol=("GeneSymbol", "first"),
            GeneID_std=("GeneID_std", "first"),
            external_directions=("external_direction", lambda x: ";".join(sorted(set(x)))),
            n_ctd_rows=("GeneSymbol", "size"),
            n_ctd_pmids=("PubMedIDs", pubmed_count),
            PubMedIDs=("PubMedIDs", lambda x: ";".join(sorted(set(str(v) for v in x.dropna())))),
            representative_interaction=("Interaction", "first"),
        )
        .reset_index()
    )
    ctd_collapsed["external_direction_consensus"] = ctd_collapsed["external_directions"].map(
        lambda x: x if x in {"up", "down"} else "mixed"
    )

    merged = high.merge(ctd_collapsed, on=["standard_inchikey", "gene_id_std"], how="inner")
    if len(merged) == 0:
        return merged
    merged["direction_match_status"] = "not_evaluable"
    merged.loc[merged["external_direction_consensus"].eq("mixed"), "direction_match_status"] = "mixed"
    merged.loc[
        merged["external_direction_consensus"].isin(["up", "down"])
        & merged["model_direction"].eq(merged["external_direction_consensus"]),
        "direction_match_status",
    ] = "match"
    merged.loc[
        merged["external_direction_consensus"].isin(["up", "down"])
        & ~merged["model_direction"].eq(merged["external_direction_consensus"]),
        "direction_match_status",
    ] = "opposite"
    merged["dual_selective_gt10"] = (merged["transcript_selectivity"] >= 10) & (merged["fragment_selectivity"] >= 10)
    merged["figure6_priority_score"] = (
        10 * merged["dual_selective_gt10"].astype(int)
        + merged["confidence"]
        + merged["n_ctd_pmids"].clip(upper=10)
        + (merged["direction_match_status"].eq("match")).astype(int) * 5
    )
    return merged.sort_values(["figure6_priority_score", "confidence"], ascending=False)


def build_inference_candidates(ctd: pd.DataFrame, chem_summary: pd.DataFrame) -> pd.DataFrame:
    env = ctd[
        ctd["is_human_mrna"]
        & ctd["is_environmental_candidate"]
        & ~ctd["is_likely_therapeutic"]
        & ctd["standard_inchikey"].notna()
        & ctd["external_direction"].isin(["up", "down"])
    ].copy()
    priority_names = chem_summary.head(25)["ChemicalName"].tolist()
    env = env[env["ChemicalName"].isin(priority_names)].copy()
    env["rank_within_chemical"] = (
        env.groupby("ChemicalName")["n_papers"].rank(method="first", ascending=False)
    )
    env = env.sort_values(["ChemicalName", "n_papers", "GeneSymbol"], ascending=[True, False, True])
    panel = env.groupby("ChemicalName", group_keys=False).head(30).copy()
    cols = [
        "ChemicalName",
        "ChemicalID_std",
        "CasRN",
        "standard_inchikey",
        "smiles",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "InteractionActions",
        "Interaction",
        "PubMedIDs",
        "n_papers",
        "gene_sequence",
    ]
    return panel[cols]


def build_manual_review_queue(overlap: pd.DataFrame, inference: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if len(overlap):
        for row in overlap.head(80).itertuples(index=False):
            rows.append(
                {
                    "source": "direct_ctd_overlap",
                    "chemical": row.ChemicalName,
                    "gene": row.GeneSymbol,
                    "model_direction": row.model_direction,
                    "external_direction": row.external_direction_consensus,
                    "match_status": row.direction_match_status,
                    "pmids": row.PubMedIDs,
                    "search_query": f'"{row.ChemicalName}" {row.GeneSymbol} mRNA expression',
                    "notes": "Prioritize qPCR/RNA-seq/microarray direction evidence; record cell, dose, time.",
                }
            )
    for row in inference.head(120).itertuples(index=False):
        rows.append(
            {
                "source": "environmental_inference_candidate",
                "chemical": row.ChemicalName,
                "gene": row.GeneSymbol,
                "model_direction": "",
                "external_direction": row.external_direction,
                "match_status": "pending_direct_inference",
                "pmids": row.PubMedIDs,
                "search_query": f'"{row.ChemicalName}" {row.GeneSymbol} mRNA expression',
                "notes": "Run DIRECT inference first; then audit top predictions.",
            }
        )
    return pd.DataFrame(rows).drop_duplicates(["source", "chemical", "gene", "search_query"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ctd = load_ctd()
    chem_summary = summarize_chemicals(ctd)
    high = load_high_conf()
    overlap = build_overlap(ctd, high)
    inference = build_inference_candidates(ctd, chem_summary)
    review = build_manual_review_queue(overlap, inference)

    ctd_cols = [
        "ChemicalName",
        "ChemicalID",
        "ChemicalID_std",
        "CasRN",
        "GeneSymbol",
        "GeneID_std",
        "GeneForms",
        "Organism",
        "InteractionActions",
        "Interaction",
        "external_direction",
        "PubMedIDs",
        "n_papers",
        "smiles",
        "standard_inchikey",
        "gene_sequence",
        "is_environmental_candidate",
        "is_likely_therapeutic",
        "is_priority_environmental",
    ]
    ctd[ctd_cols].to_csv(OUT / "figure6_ctd_expression_universe.csv", index=False)
    chem_summary.to_csv(OUT / "figure6_environmental_ctd_priority_chemicals.csv", index=False)
    overlap.to_csv(OUT / "figure6_ctd_direct_overlap_events.csv", index=False)
    inference.to_csv(OUT / "figure6_environmental_inference_panel_candidates.csv", index=False)
    review.to_csv(OUT / "figure6_manual_pubmed_review_queue.csv", index=False)

    status_counts = overlap["direction_match_status"].value_counts().to_dict() if len(overlap) else {}
    evaluable = int(sum(status_counts.get(k, 0) for k in ["match", "opposite"]))
    summary = {
        "ctd_rows": int(len(ctd)),
        "ctd_chemicals": int(ctd["ChemicalName"].nunique()),
        "ctd_genes": int(ctd["GeneSymbol"].nunique()),
        "human_mrna_rows": int(ctd["is_human_mrna"].sum()),
        "environmental_human_mrna_rows": int(
            (ctd["is_human_mrna"] & ctd["is_environmental_candidate"] & ~ctd["is_likely_therapeutic"]).sum()
        ),
        "environmental_priority_chemicals": int(len(chem_summary)),
        "high_confidence_events": int(len(high)),
        "direct_direct_ctd_overlap_events": int(len(overlap)),
        "direct_overlap_status_counts": status_counts,
        "direct_overlap_direction_match_rate_evaluable": (
            status_counts.get("match", 0) / evaluable if evaluable else None
        ),
        "direct_overlap_dual_selective_gt10": int(overlap["dual_selective_gt10"].sum()) if len(overlap) else 0,
        "environmental_inference_candidate_rows": int(len(inference)),
        "manual_review_queue_rows": int(len(review)),
    }
    with (OUT / "figure6_external_validation_build_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
