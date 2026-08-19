#!/usr/bin/env python3
"""Build an all-978-gene rank-enrichment inference panel for Figure 6.

The full CTD event table only contains reported compound-gene pairs. True rank
enrichment needs a background: for each selected compound, score all 978
landmark genes, then ask whether CTD-supported genes are enriched near the top
of the compound-specific ranking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DEFAULT_EVENTS = OUT / "figure6_full_ctd_human_mrna_expression_events.csv"
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
GENE_SEQS = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")


def load_genes() -> pd.DataFrame:
    genes = pd.read_csv(GENE_INFO, dtype=str)
    with GENE_SEQS.open("r", encoding="utf-8") as f:
        seqs = json.load(f)
    genes["GeneID_std"] = genes["gene_id"].astype(str)
    genes["GeneSymbol"] = genes["gene_symbol"].astype(str)
    genes["gene_sequence"] = genes["GeneID_std"].map({str(k): str(v) for k, v in seqs.items()})
    genes = genes[genes["feature_space"].eq("landmark") & genes["gene_sequence"].notna()].copy()
    return genes[["GeneID_std", "GeneSymbol", "gene_title", "sequence_length", "gene_sequence"]]


def choose_chemicals(events: pd.DataFrame, max_chemicals: int, environmental_only: bool) -> pd.DataFrame:
    base = events[
        events["passes_main_ctd_filter"]
        & events["has_valid_smiles"]
        & events["smiles"].notna()
        & events["structure_qc_flag"].eq("mapped_unreviewed")
    ].copy()
    if environmental_only:
        base = base[base["environmental_like"].fillna(False)].copy()
    summary = (
        base.groupby(["ChemicalName", "ChemicalID_std", "CasRN", "standard_inchikey", "smiles"], dropna=False)
        .agg(
            ctd_direction_events=("external_direction", "size"),
            ctd_genes=("GeneID_std", "nunique"),
            ctd_pmids=("PubMedIDs", lambda x: len(set("|".join([v for v in x if isinstance(v, str)]).split("|")) - {""})),
            environmental_like=("environmental_like", "max"),
            up_events=("external_direction", lambda x: int((x == "up").sum())),
            down_events=("external_direction", lambda x: int((x == "down").sum())),
        )
        .reset_index()
    )
    summary["rank_panel_priority"] = (
        summary["ctd_genes"].clip(upper=978)
        + 0.5 * summary["ctd_pmids"].clip(upper=100)
        + 100 * summary["environmental_like"].fillna(False).astype(int)
    )
    summary = summary.sort_values(["rank_panel_priority", "ctd_genes", "ctd_pmids"], ascending=False)
    return summary.head(max_chemicals).copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--max-chemicals", type=int, default=80)
    parser.add_argument("--environmental-only", action="store_true")
    parser.add_argument("--out-prefix", type=str, default="figure6_full_ctd_rank_panel")
    args = parser.parse_args()

    events = pd.read_csv(args.events)
    events["GeneID_std"] = events["GeneID_std"].astype(str)
    genes = load_genes()
    chemicals = choose_chemicals(events, args.max_chemicals, args.environmental_only)

    evidence = events[
        events["passes_main_ctd_filter"]
        & events["has_valid_smiles"]
        & events["external_direction"].isin(["up", "down"])
    ].copy()
    evidence["GeneID_std"] = evidence["GeneID_std"].astype(str)
    evidence = evidence.sort_values(["n_pmids", "ctd_rows"], ascending=False).drop_duplicates(
        ["standard_inchikey", "GeneID_std", "external_direction"]
    )

    rows = []
    for _, chem in chemicals.iterrows():
        chem_key = chem["standard_inchikey"]
        ev = evidence[evidence["standard_inchikey"].eq(chem_key)].copy()
        ev_best = ev.sort_values(["n_pmids", "ctd_rows"], ascending=False).drop_duplicates(["GeneID_std"])
        ev_map = ev_best.set_index("GeneID_std")
        for _, gene in genes.iterrows():
            gid = str(gene["GeneID_std"])
            if gid in ev_map.index:
                erow = ev_map.loc[gid]
                external_direction = erow["external_direction"]
                PubMedIDs = erow["PubMedIDs"]
                n_pmids = erow["n_pmids"]
                ctd_rows = erow["ctd_rows"]
                has_ctd_evidence = True
            else:
                external_direction = "unknown"
                PubMedIDs = ""
                n_pmids = 0
                ctd_rows = 0
                has_ctd_evidence = False
            rows.append(
                {
                    "ChemicalName": chem["ChemicalName"],
                    "ChemicalID_std": chem["ChemicalID_std"],
                    "CasRN": chem["CasRN"],
                    "standard_inchikey": chem_key,
                    "smiles": chem["smiles"],
                    "GeneSymbol": gene["GeneSymbol"],
                    "GeneID_std": gid,
                    "gene_title": gene["gene_title"],
                    "sequence_length": gene["sequence_length"],
                    "gene_sequence": gene["gene_sequence"],
                    "external_direction": external_direction,
                    "has_ctd_evidence": has_ctd_evidence,
                    "PubMedIDs": PubMedIDs,
                    "n_pmids": n_pmids,
                    "ctd_rows": ctd_rows,
                    "chemical_ctd_genes": chem["ctd_genes"],
                    "chemical_ctd_pmids": chem["ctd_pmids"],
                    "chemical_environmental_like": chem["environmental_like"],
                }
            )
    panel = pd.DataFrame(rows)
    panel.to_csv(OUT / f"{args.out_prefix}_candidates.csv", index=False)
    chemicals.to_csv(OUT / f"{args.out_prefix}_chemicals.csv", index=False)
    summary = {
        "chemicals": int(chemicals.shape[0]),
        "events": int(panel.shape[0]),
        "ctd_evidence_rows": int(panel["has_ctd_evidence"].sum()),
        "genes_per_chemical": int(genes.shape[0]),
        "environmental_only": bool(args.environmental_only),
    }
    with (OUT / f"{args.out_prefix}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
