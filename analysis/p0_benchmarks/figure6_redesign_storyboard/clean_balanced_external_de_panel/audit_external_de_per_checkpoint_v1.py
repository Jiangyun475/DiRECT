#!/usr/bin/env python3
"""Report per-checkpoint external DE accuracy for the current route filters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
SOURCE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/clean_balanced_external_de_panel"

DATASETS = [
    {
        "source_label": "GSE235681_A549_BPDE",
        "cell_line": "A549",
        "predictions": SOURCE / "figure6_external_de_gse235681_a549_bpde_direct_predictions.csv",
        "merged": SOURCE / "figure6_external_de_gse235681_a549_bpde_direct_merged.csv",
        "summary": SOURCE / "figure6_external_de_gse235681_a549_bpde_direct_prediction_summary.json",
    },
    {
        "source_label": "GSE26917_MCF7_BaP_four_contrasts",
        "cell_line": "MCF7",
        "predictions": SOURCE / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_predictions.csv",
        "merged": SOURCE / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv",
        "summary": SOURCE / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_prediction_summary.json",
    },
    {
        "source_label": "GSE91395_MCF7_TSA",
        "cell_line": "MCF7",
        "predictions": SOURCE / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_predictions.csv",
        "merged": SOURCE / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_merged.csv",
        "summary": SOURCE / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_prediction_summary.json",
    },
]


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def load_summary(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def canonical_checkpoints(cell: str) -> list[str]:
    root = Path("/home/data/jiangyun/cgi_data_pipeline6/results_direct_legacy")
    return [
        str(root / cell / f"direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt")
        for fold in range(5)
    ]


def add_quality_columns(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    out["abs_logFC"] = pd.to_numeric(out["logFC"], errors="coerce").abs()
    out["FDR"] = pd.to_numeric(out["FDR"], errors="coerce")
    out["direction_correct_bool"] = as_bool(out["direction_correct"])
    out["valid_direction"] = out["external_direction"].isin(["up", "down"])
    out["has_structure"] = out["smiles"].notna() & out["standard_inchikey"].notna()
    out["is_l1000"] = out["GeneID_std"].notna()
    if "feature_space" in out.columns:
        out["is_l1000"] = out["is_l1000"] | out["feature_space"].astype(str).isin(["landmark", "l1000_978"])
    out["quality_base"] = out["valid_direction"] & out["has_structure"] & out["is_l1000"]
    out["strong_05_05"] = out["quality_base"] & out["FDR"].le(0.05) & out["abs_logFC"].ge(0.5)
    out["strong_05_10"] = out["quality_base"] & out["FDR"].le(0.05) & out["abs_logFC"].ge(1.0)
    out["strong_01_10"] = out["quality_base"] & out["FDR"].le(0.01) & out["abs_logFC"].ge(1.0)
    out["strong_05_05_conf90"] = out["strong_05_05"] & pd.to_numeric(out["mean_confidence"], errors="coerce").ge(0.90)
    return out


def summarize_events(source_label: str, events: pd.DataFrame, route: str, mask: pd.Series) -> dict[str, object]:
    sub = events[mask]
    return {
        "source_label": source_label,
        "level": "aggregate_5fold_mean",
        "route": route,
        "cell_line": sub["cell_line"].iloc[0] if "cell_line" in sub.columns and len(sub) else "",
        "fold": "aggregate",
        "n_events": int(len(sub)),
        "n_correct": int(sub["direction_correct_bool"].sum()) if len(sub) else 0,
        "accuracy": float(sub["direction_correct_bool"].mean()) if len(sub) else np.nan,
        "n_up": int((sub["external_direction"] == "up").sum()) if len(sub) else 0,
        "n_down": int((sub["external_direction"] == "down").sum()) if len(sub) else 0,
        "mean_confidence": float(pd.to_numeric(sub["mean_confidence"], errors="coerce").mean()) if len(sub) else np.nan,
    }


def summarize_folds(source_label: str, raw: pd.DataFrame, events: pd.DataFrame, route: str, mask: pd.Series) -> list[dict[str, object]]:
    event_cols = ["event_id", "logFC", "FDR", "mean_confidence", "quality_base", "strong_05_05", "strong_05_10", "strong_01_10", "strong_05_05_conf90"]
    event_cols = [c for c in event_cols if c in events.columns]
    eligible = events.loc[mask, event_cols].drop_duplicates("event_id")
    joined = raw.merge(eligible[["event_id"]], on="event_id", how="inner")
    rows = []
    for (cell, fold), g in joined.groupby(["cell", "fold"], sort=True):
        rows.append(
            {
                "source_label": source_label,
                "level": "single_checkpoint",
                "route": route,
                "cell_line": cell,
                "fold": int(fold),
                "n_events": int(len(g)),
                "n_correct": int(g["direction_match"].sum()),
                "accuracy": float(g["direction_match"].mean()) if len(g) else np.nan,
                "n_up": int((g["external_direction"] == "up").sum()),
                "n_down": int((g["external_direction"] == "down").sum()),
                "mean_confidence": float(pd.to_numeric(g["confidence"], errors="coerce").mean()),
            }
        )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    provenance = []
    for item in DATASETS:
        events = add_quality_columns(pd.read_csv(item["merged"]))
        raw = pd.read_csv(item["predictions"])
        summary = load_summary(item["summary"])
        provenance.append(
            {
                "source_label": item["source_label"],
                "intended_cell_line": item["cell_line"],
                "prediction_file": str(item["predictions"]),
                "merged_file": str(item["merged"]),
                "summary_file": str(item["summary"]),
                "n_checkpoints": summary.get("n_checkpoints"),
                "cells_in_summary": "|".join(summary.get("cells", [])),
                "n_fold_predictions": summary.get("n_fold_predictions"),
                "n_events": summary.get("n_events"),
                "fold_level_direction_match_rate_all": summary.get("fold_level_direction_match_rate"),
                "aggregate_direction_match_rate_all": summary.get("aggregate_direction_match_rate"),
                "checkpoints": "|".join(summary.get("checkpoints", []) or canonical_checkpoints(item["cell_line"])),
            }
        )
        routes = {
            "all_predictable_l1000_external": events["quality_base"],
            "quality_FDR05_abslogFC05": events["strong_05_05"],
            "quality_FDR05_abslogFC10": events["strong_05_10"],
            "quality_FDR01_abslogFC10": events["strong_01_10"],
            "quality_FDR05_abslogFC05_conf_ge_0.90": events["strong_05_05_conf90"],
        }
        for route, mask in routes.items():
            rows.append(summarize_events(item["source_label"], events, route, mask))
            rows.extend(summarize_folds(item["source_label"], raw, events, route, mask))

    out = pd.DataFrame(rows)
    prov = pd.DataFrame(provenance)
    out.to_csv(OUT / "figure6_external_de_per_checkpoint_accuracy_v1.csv", index=False)
    prov.to_csv(OUT / "figure6_external_de_checkpoint_usage_provenance_v1.csv", index=False)

    quality = out[out["route"].eq("quality_FDR05_abslogFC05")]
    summary_rows = []
    for level, g in quality.groupby("level"):
        summary_rows.append(
            {
                "level": level,
                "n_rows": int(len(g)),
                "mean_accuracy_across_rows": float(g["accuracy"].mean()),
                "min_accuracy": float(g["accuracy"].min()),
                "max_accuracy": float(g["accuracy"].max()),
            }
        )
    summary = {
        "note": "Aggregate rows use each dataset's matching cell-specific 5-fold mean probability. Single-checkpoint rows show the five individual folds.",
        "quality_FDR05_abslogFC05_accuracy_summary": summary_rows,
        "provenance": provenance,
    }
    (OUT / "figure6_external_de_per_checkpoint_accuracy_v1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
