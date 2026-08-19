#!/usr/bin/env python3
"""Audit high-confidence A549/BPDE v2 events against structure and L1000 labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
SCRIPT_DIR = PIPELINE6 / "main_model_exp15_01/scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from main_model_eval import load_dataset_table  # noqa: E402

OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
HIGHCONF = OUT_DIR / "figure6_reboot_v2_bpde_a549_highconf_review_queue.csv"
STRICT_AGG = OUT_DIR / "v2_runs/figure6_external_de_gse235681_a549_bpde_direct_v2_strict_aggregates_fdr0p05_abslogfc1p0.csv"
FULL_AGG = OUT_DIR / "v2_runs/figure6_external_de_gse235681_a549_bpde_direct_v2_aggregates.csv"
COMPOUNDINFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
CTD_CHEM = ROOT / "03_DATA/CTD_chemicals.csv"


def direction_from_label(label: int) -> str:
    return "up" if int(label) == 1 else "down"


def structure_audit(events: pd.DataFrame) -> pd.DataFrame:
    comp = pd.read_csv(COMPOUNDINFO, sep="\t", dtype=str)
    comp["inchi_first_block"] = comp["inchi_key"].fillna("").astype(str).str.split("-").str[0]
    rows = []
    for row in events[["ChemicalName", "ChemicalID_std", "standard_inchikey", "smiles"]].drop_duplicates().itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.smiles))
        rdkit_inchikey = inchi.MolToInchiKey(mol) if mol is not None else ""
        can_iso = Chem.MolToSmiles(mol, isomericSmiles=True) if mol is not None else ""
        can_noiso = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else ""
        full_hits = comp[comp["inchi_key"].eq(str(row.standard_inchikey))]
        first_block = str(row.standard_inchikey).split("-")[0] if pd.notna(row.standard_inchikey) else ""
        block_hits = comp[comp["inchi_first_block"].eq(first_block)] if first_block else comp.iloc[0:0]
        ctd_hits = pd.DataFrame()
        if CTD_CHEM.exists():
            try:
                ctd = pd.read_csv(CTD_CHEM, dtype=str)
                possible_cols = [c for c in ctd.columns if c.lower() in {"chemicalid", "chemicalid_std", "chemicalid"}]
                if possible_cols:
                    ctd_hits = ctd[ctd[possible_cols[0]].eq(str(row.ChemicalID_std))]
            except Exception:
                ctd_hits = pd.DataFrame()
        rows.append(
            {
                "ChemicalName": row.ChemicalName,
                "ChemicalID_std": row.ChemicalID_std,
                "input_standard_inchikey": row.standard_inchikey,
                "rdkit_inchikey_from_input_smiles": rdkit_inchikey,
                "full_inchikey_matches_input": bool(rdkit_inchikey and rdkit_inchikey == str(row.standard_inchikey)),
                "connectivity_block_matches_input": bool(
                    rdkit_inchikey and rdkit_inchikey.split("-")[0] == str(row.standard_inchikey).split("-")[0]
                ),
                "canonical_smiles_isomeric": can_iso,
                "canonical_smiles_nonisomeric": can_noiso,
                "lincs_full_inchikey_hits": int(len(full_hits)),
                "lincs_connectivity_block_hits": int(len(block_hits)),
                "lincs_pert_ids_full_hit": "|".join(full_hits["pert_id"].dropna().unique()[:10]) if len(full_hits) else "",
                "lincs_pert_ids_block_hit": "|".join(block_hits["pert_id"].dropna().unique()[:10]) if len(block_hits) else "",
                "ctd_rows_for_chemical_id": int(len(ctd_hits)),
                "structure_decision": "connectivity_pass_not_lincs_brd_manual_stereo_review"
                if rdkit_inchikey and rdkit_inchikey.split("-")[0] == str(row.standard_inchikey).split("-")[0]
                else "structure_problem",
            }
        )
    return pd.DataFrame(rows)


def load_l1000_training(cell: str = "A549") -> pd.DataFrame:
    train = load_dataset_table(str(ROOT / "03_DATA/model_input_4cells" / cell))
    train["compound_id"] = train["compound_id"].astype(str)
    train["gene_id"] = train["gene_id"].astype(str)
    train["training_direction"] = train["label"].astype(int).map(direction_from_label)
    train["abs_zscore"] = pd.to_numeric(train["zscore"], errors="coerce").abs()
    return train


def l1000_gene_and_direct_overlap(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = load_l1000_training("A549")
    comp = pd.read_csv(COMPOUNDINFO, sep="\t", dtype=str, usecols=["pert_id", "inchi_key", "cmap_name", "canonical_smiles"])
    inchikey_to_brd = comp.dropna(subset=["inchi_key"]).drop_duplicates("inchi_key").set_index("inchi_key")["pert_id"].to_dict()
    events = events.copy()
    events["compound_id_from_full_inchikey"] = events["standard_inchikey"].map(inchikey_to_brd)
    events["GeneID_std_str"] = events["GeneID_std"].astype(str)

    direct = events.merge(
        train,
        left_on=["compound_id_from_full_inchikey", "GeneID_std_str"],
        right_on=["compound_id", "gene_id"],
        how="left",
        suffixes=("_external", "_l1000"),
    )
    direct_cols = [
        "source_event_id",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction",
        "mean_prob_up",
        "mean_confidence",
        "logFC",
        "FDR",
        "standard_inchikey",
        "compound_id_from_full_inchikey",
        "compound_id",
        "training_direction",
        "zscore",
        "label",
    ]
    direct = direct[[c for c in direct_cols if c in direct.columns]].copy()
    direct["has_direct_l1000_same_compound_gene"] = direct["compound_id"].notna()
    direct["external_vs_l1000_match"] = np.where(
        direct["has_direct_l1000_same_compound_gene"],
        direct["external_direction"].eq(direct["training_direction"]),
        np.nan,
    )
    direct["direct_vs_l1000_match"] = np.where(
        direct["has_direct_l1000_same_compound_gene"],
        direct["predicted_direction"].eq(direct["training_direction"]),
        np.nan,
    )

    gene_rows = []
    for ev in events.itertuples(index=False):
        sub = train[train["gene_id"].eq(str(ev.GeneID_std))]
        if sub.empty:
            gene_rows.append(
                {
                    "source_event_id": ev.source_event_id,
                    "GeneSymbol": ev.GeneSymbol,
                    "GeneID_std": ev.GeneID_std,
                    "external_direction": ev.external_direction,
                    "predicted_direction": ev.predicted_direction,
                    "mean_confidence": ev.mean_confidence,
                    "n_l1000_a549_training_events_for_gene": 0,
                    "l1000_gene_up_fraction": np.nan,
                    "l1000_gene_down_fraction": np.nan,
                    "l1000_gene_majority_direction": "",
                    "external_matches_gene_majority": np.nan,
                    "direct_matches_gene_majority": np.nan,
                    "median_abs_zscore_for_gene": np.nan,
                }
            )
            continue
        counts = sub["training_direction"].value_counts()
        majority = counts.idxmax()
        up_frac = float(counts.get("up", 0) / len(sub))
        down_frac = float(counts.get("down", 0) / len(sub))
        gene_rows.append(
            {
                "source_event_id": ev.source_event_id,
                "GeneSymbol": ev.GeneSymbol,
                "GeneID_std": ev.GeneID_std,
                "external_direction": ev.external_direction,
                "predicted_direction": ev.predicted_direction,
                "mean_confidence": ev.mean_confidence,
                "n_l1000_a549_training_events_for_gene": int(len(sub)),
                "l1000_gene_up_fraction": up_frac,
                "l1000_gene_down_fraction": down_frac,
                "l1000_gene_majority_direction": majority,
                "external_matches_gene_majority": bool(ev.external_direction == majority),
                "direct_matches_gene_majority": bool(ev.predicted_direction == majority),
                "median_abs_zscore_for_gene": float(sub["abs_zscore"].median()),
            }
        )
    return direct, pd.DataFrame(gene_rows)


def compact_event_table(events: pd.DataFrame, direct: pd.DataFrame, gene_context: pd.DataFrame) -> pd.DataFrame:
    merged = events.merge(
        direct[["source_event_id", "has_direct_l1000_same_compound_gene", "compound_id_from_full_inchikey"]],
        on="source_event_id",
        how="left",
    ).merge(
        gene_context[
            [
                "source_event_id",
                "n_l1000_a549_training_events_for_gene",
                "l1000_gene_up_fraction",
                "l1000_gene_majority_direction",
                "external_matches_gene_majority",
                "direct_matches_gene_majority",
            ]
        ],
        on="source_event_id",
        how="left",
    )
    keep = [
        "source_event_id",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction",
        "mean_prob_up",
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "logFC",
        "FDR",
        "has_direct_l1000_same_compound_gene",
        "compound_id_from_full_inchikey",
        "n_l1000_a549_training_events_for_gene",
        "l1000_gene_up_fraction",
        "l1000_gene_majority_direction",
        "external_matches_gene_majority",
        "direct_matches_gene_majority",
    ]
    return merged[[c for c in keep if c in merged.columns]].sort_values(
        ["direction_match_rate", "mean_confidence"], ascending=[False, False]
    )


def write_report(summary: dict, structure: pd.DataFrame, compact: pd.DataFrame) -> None:
    def md_table(df: pd.DataFrame, max_rows: int = 20) -> str:
        d = df.head(max_rows).copy()
        for col in d.columns:
            d[col] = d[col].map(lambda x: "" if pd.isna(x) else str(x))
        return "\n".join(
            [
                "| " + " | ".join(d.columns) + " |",
                "| " + " | ".join(["---"] * len(d.columns)) + " |",
                *["| " + " | ".join(row) + " |" for row in d.astype(str).values.tolist()],
            ]
        )

    report = f"""# Figure 6 reboot v2 high-confidence audit: A549/BPDE

## 1. Scope

This audit checks the 13 high-confidence events from the strict A549/BPDE v2 panel:

```text
external source: GSE235681
cell: A549
chemical: BPDE
external label filter: FDR <= 0.05 and |logFC| >= 1.0
DIRECT confidence filter: mean_confidence >= 0.90
checkpoints: A549 fold0-4 only
```

## 2. Summary

```json
{json.dumps(summary, indent=2, ensure_ascii=False)}
```

Interpretation:

1. These are high-confidence nominations, not an unbiased external benchmark.
2. There is no direct same-compound L1000 overlap for BPDE because BPDE is not mapped to a LINCS BRD perturbagen by full InChIKey.
3. Gene-level A549 L1000 context is still useful: it tells whether a gene tends to be up/down across A549 training perturbations, but it does not validate BPDE-specific direction.

## 3. Structure audit

{md_table(structure)}

## 4. High-confidence event audit

{md_table(compact, max_rows=30)}

## 5. Decision

Current result:

```text
13 high-confidence strict events
10 direction-matched against the pilot external DE label
3 high-confidence disagreements: BAMBI, YTHDF1, EDN1
```

This is useful for manual QC and explanation-audit candidate selection, but it still should not be written as a broad external accuracy result.

Next required checks:

1. manually verify BPDE stereochemistry against PubChem/CTD or the paper/source material;
2. verify the pilot DE directions for BAMBI, YTHDF1 and EDN1 from the original counts or a DESeq2/edgeR rerun;
3. only after manual DE and structure QC should correct high-confidence cases enter a main Figure 6 explanation audit.
"""
    (OUT_DIR / "FIGURE6_REBOOT_V2_HIGHCONF_AUDIT_CN.md").write_text(report)


def main() -> None:
    high = pd.read_csv(HIGHCONF)
    strict = pd.read_csv(STRICT_AGG)
    events = strict[strict["mean_confidence"] >= 0.90].copy()
    # Keep the same ordering/fields as the review queue where possible.
    structure = structure_audit(events)
    direct, gene_context = l1000_gene_and_direct_overlap(events)
    compact = compact_event_table(events, direct, gene_context)

    n = len(events)
    n_correct = int(events["external_direction"].eq(events["predicted_direction"]).sum())
    summary = {
        "n_highconf_events": int(n),
        "n_direction_matched_external": n_correct,
        "accuracy_vs_pilot_external_label": float(n_correct / n) if n else None,
        "n_wrong_highconf": int(n - n_correct),
        "wrong_highconf_genes": events.loc[
            ~events["external_direction"].eq(events["predicted_direction"]), "GeneSymbol"
        ].tolist(),
        "n_direct_same_compound_gene_l1000_overlap": int(direct["has_direct_l1000_same_compound_gene"].sum()),
        "n_genes_with_a549_l1000_gene_context": int((gene_context["n_l1000_a549_training_events_for_gene"] > 0).sum()),
        "structure_decisions": structure["structure_decision"].value_counts().to_dict(),
        "review_queue_rows_input": int(len(high)),
    }

    structure.to_csv(OUT_DIR / "figure6_reboot_v2_bpde_structure_audit.csv", index=False)
    direct.to_csv(OUT_DIR / "figure6_reboot_v2_bpde_highconf_l1000_direct_overlap.csv", index=False)
    gene_context.to_csv(OUT_DIR / "figure6_reboot_v2_bpde_highconf_l1000_gene_context.csv", index=False)
    compact.to_csv(OUT_DIR / "figure6_reboot_v2_bpde_highconf_compact_audit.csv", index=False)
    (OUT_DIR / "figure6_reboot_v2_bpde_highconf_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_report(summary, structure, compact)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
