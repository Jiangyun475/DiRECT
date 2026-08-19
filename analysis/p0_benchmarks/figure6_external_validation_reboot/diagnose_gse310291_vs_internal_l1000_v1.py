#!/usr/bin/env python3
"""Compare GSE310291 external directions with internal MCF7 L1000 labels."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"
INTERNAL = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/datasets_classification_test_recommended/MCF7/dataset.csv")
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"

AGG = REBOOT / "v2_runs/figure6_external_de_gse310291_mcf7_er_perturbation_direct_v2_aggregates.csv"
OUT_CSV = REBOOT / "figure6_gse310291_vs_internal_l1000_overlap_v1.csv"
OUT_JSON = REBOOT / "figure6_gse310291_vs_internal_l1000_overlap_v1_summary.json"


def compound_id_groups() -> dict[str, list[str]]:
    comp = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str).fillna("")
    wanted = {
        "Estradiol": "VOXZDWNPVJITMN-ZBRFXRBCSA-N",
        "Fulvestrant": "VWUXBMIQPBEWFH-WCCTWKNTSA-N",
    }
    out: dict[str, list[str]] = {}
    for name, key in wanted.items():
        ids = sorted(comp.loc[comp["inchi_key"].eq(key), "pert_id"].dropna().unique().tolist())
        out[name] = ids
    return out


def summarize(df: pd.DataFrame, name: str) -> dict[str, object]:
    if df.empty:
        return {"name": name, "n": 0}
    return {
        "name": name,
        "n": int(len(df)),
        "external_vs_internal_agreement": float((df["external_direction"] == df["internal_direction"]).mean()),
        "direct_vs_internal_agreement": float((df["predicted_direction"] == df["internal_direction"]).mean()),
        "direct_vs_external_agreement": float((df["predicted_direction"] == df["external_direction"]).mean()),
        "external_direction": df["external_direction"].value_counts().to_dict(),
        "internal_direction": df["internal_direction"].value_counts().to_dict(),
        "predicted_direction": df["predicted_direction"].value_counts().to_dict(),
    }


def main() -> None:
    ids_by_name = compound_id_groups()
    internal = pd.read_csv(INTERNAL, dtype={"compound_id": str, "gene_id": str})
    internal["internal_direction"] = internal["label"].map({1: "up", 0: "down"})
    agg = pd.read_csv(AGG, dtype={"GeneID_std": str})

    rows = []
    internal_counts = {}
    for chem, ids in ids_by_name.items():
        sub_internal = internal[internal["compound_id"].isin(ids)].copy()
        internal_counts[chem] = {
            "compound_ids": ids,
            "internal_rows": int(len(sub_internal)),
            "internal_label_counts": sub_internal["internal_direction"].value_counts().to_dict(),
        }
        ext = agg[agg["ChemicalName"].eq(chem)].copy()
        if sub_internal.empty or ext.empty:
            continue
        merged = ext.merge(
            sub_internal[["compound_id", "gene_id", "zscore", "label", "internal_direction"]],
            left_on="GeneID_std",
            right_on="gene_id",
            how="inner",
        )
        merged["internal_compound_id"] = merged["compound_id"]
        rows.append(merged)

    overlap = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    overlap.to_csv(OUT_CSV, index=False)

    summary = {
        "compound_id_groups": ids_by_name,
        "internal_counts": internal_counts,
        "overall": summarize(overlap, "overall"),
        "by_chemical": {
            chem: summarize(group, chem) for chem, group in overlap.groupby("ChemicalName")
        } if not overlap.empty else {},
        "by_dataset": {
            ds: summarize(group, ds) for ds, group in overlap.groupby("dataset_id")
        } if not overlap.empty else {},
        "outputs": {"csv": str(OUT_CSV), "json": str(OUT_JSON)},
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
