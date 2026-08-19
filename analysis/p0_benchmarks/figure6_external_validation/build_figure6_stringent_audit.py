#!/usr/bin/env python3
"""Build a stringent direct-expression subset for Figure 6.

The broad CTD candidate panel includes co-treatment, reaction-mediated, and
response/susceptibility interactions. Those records are useful for discovery
queues but are too indirect for a main-figure expression-direction audit. This
script filters to direct single-chemical mRNA expression records and applies the
filter to already-computed DIRECT predictions.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
CANDIDATES = OUT / "figure6_environmental_inference_panel_candidates.csv"
PRED = OUT / "figure6_environmental_direct_predictions.csv"
AGG = OUT / "figure6_environmental_direct_prediction_aggregates.csv"

INDIRECT_PATTERN = re.compile(
    r"co-treated|cotreatment|\[|\]|inhibits the reaction|promotes the reaction|"
    r"decreases\^reaction|increases\^reaction|affects\^cotreatment|"
    r"susceptibility|response to|secretion|activity",
    re.IGNORECASE,
)


def is_direct_single_chemical_expression(row: pd.Series) -> bool:
    interaction = str(row["Interaction"])
    actions = str(row["InteractionActions"])
    if INDIRECT_PATTERN.search(interaction) or INDIRECT_PATTERN.search(actions):
        return False
    chem = re.escape(str(row["ChemicalName"]))
    gene = re.escape(str(row["GeneSymbol"]))
    pattern = rf"^{chem} results in (increased|decreased) expression of {gene} mRNA$"
    return bool(re.match(pattern, interaction, flags=re.IGNORECASE))


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    phat = k / n
    den = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def main() -> None:
    candidates = pd.read_csv(CANDIDATES).reset_index().rename(columns={"index": "event_id"})
    candidates["is_direct_single_chemical_expression"] = candidates.apply(is_direct_single_chemical_expression, axis=1)
    flags = candidates[["event_id", "Interaction", "InteractionActions", "is_direct_single_chemical_expression"]].copy()
    flags.to_csv(OUT / "figure6_ctd_direct_expression_flags.csv", index=False)

    pred = pd.read_csv(PRED).merge(flags, on="event_id", how="left")
    agg = pd.read_csv(AGG).merge(flags, on="event_id", how="left")
    pred_strict = pred[pred["is_direct_single_chemical_expression"].fillna(False)].copy()
    agg_strict = agg[agg["is_direct_single_chemical_expression"].fillna(False)].copy()

    pred_strict.to_csv(OUT / "figure6_environmental_direct_predictions_stringent.csv", index=False)
    agg_strict.to_csv(OUT / "figure6_environmental_direct_prediction_aggregates_stringent.csv", index=False)

    n = len(agg_strict)
    k = int((agg_strict["aggregate_match_status"] == "direction_matched").sum())
    hi = agg_strict[agg_strict["mean_confidence"] >= 0.75]
    hi_k = int((hi["aggregate_match_status"] == "direction_matched").sum())
    lo, hi_ci = wilson_interval(k, n)
    summary = {
        "filter": "direct single-chemical mRNA expression only; excludes co-treatment, reaction-mediated, response/susceptibility records",
        "broad_events": int(candidates.shape[0]),
        "stringent_events": int(n),
        "excluded_events": int((~candidates["is_direct_single_chemical_expression"]).sum()),
        "stringent_chemicals": int(agg_strict["ChemicalName"].nunique()),
        "stringent_genes": int(agg_strict["GeneSymbol"].nunique()),
        "aggregate_matched": k,
        "aggregate_opposite": int((agg_strict["aggregate_match_status"] == "opposite_direction").sum()),
        "aggregate_direction_match_rate": float(k / n) if n else None,
        "wilson95_low": float(lo),
        "wilson95_high": float(hi_ci),
        "high_confidence_events_ge_0_75": int(len(hi)),
        "high_confidence_matched_ge_0_75": hi_k,
        "high_confidence_match_rate_ge_0_75": float(hi_k / len(hi)) if len(hi) else None,
        "direct_rows_by_chemical": agg_strict.groupby("ChemicalName").size().sort_values(ascending=False).to_dict(),
    }
    with (OUT / "figure6_environmental_direct_prediction_summary_stringent.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
