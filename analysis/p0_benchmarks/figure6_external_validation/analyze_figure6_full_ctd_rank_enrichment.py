#!/usr/bin/env python3
"""Compute CTD rank enrichment from all-gene DIRECT prediction panels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"


def load_predictions(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        df["source_file"] = path.name
        frames.append(df)
    pred = pd.concat(frames, ignore_index=True)
    pred = pred.drop_duplicates(["event_id", "cell", "fold", "ChemicalName", "GeneID_std"])
    return pred


def aggregate(pred: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    agg = (
        pred.groupby(["event_id", "ChemicalName", "GeneSymbol", "GeneID_std"], dropna=False)
        .agg(
            n_models=("prob_up", "size"),
            n_cells=("cell", "nunique"),
            mean_prob_up=("prob_up", "mean"),
            median_prob_up=("prob_up", "median"),
            mean_confidence=("confidence", "mean"),
            prediction_consistency=("predicted_direction", lambda x: float(x.value_counts().iloc[0] / len(x))),
            n_up_votes=("predicted_direction", lambda x: int((x == "up").sum())),
            n_down_votes=("predicted_direction", lambda x: int((x == "down").sum())),
            selected_gene_start_mean=("selected_gene_start", "mean"),
            selected_gene_end_mean=("selected_gene_end", "mean"),
        )
        .reset_index()
    )
    meta_cols = [
        "event_id",
        "standard_inchikey",
        "smiles",
        "external_direction",
        "has_ctd_evidence",
        "PubMedIDs",
        "n_pmids",
        "ctd_rows",
        "chemical_ctd_genes",
        "chemical_ctd_pmids",
        "chemical_environmental_like",
    ]
    agg = agg.merge(panel[[c for c in meta_cols if c in panel.columns]], on="event_id", how="left")
    agg["score_up"] = agg["mean_prob_up"]
    agg["score_down"] = 1.0 - agg["mean_prob_up"]
    agg["score_directional"] = np.where(
        agg["external_direction"].eq("down"),
        agg["score_down"],
        agg["score_up"],
    )
    return agg


def rank_within_compound(agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, sub in agg.groupby("ChemicalName", dropna=False):
        sub = sub.copy()
        sub["rank_up"] = sub["score_up"].rank(method="min", ascending=False)
        sub["rank_down"] = sub["score_down"].rank(method="min", ascending=False)
        sub["rank_confidence"] = sub["mean_confidence"].rank(method="min", ascending=False)
        sub["percentile_up"] = 1.0 - (sub["rank_up"] - 1) / max(len(sub) - 1, 1)
        sub["percentile_down"] = 1.0 - (sub["rank_down"] - 1) / max(len(sub) - 1, 1)
        sub["directional_rank"] = np.where(sub["external_direction"].eq("down"), sub["rank_down"], sub["rank_up"])
        sub["directional_percentile"] = np.where(
            sub["external_direction"].eq("down"),
            sub["percentile_down"],
            sub["percentile_up"],
        )
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def hypergeom_tail_at_least(k: int, n: int, K: int, N: int) -> float:
    # P[X >= k] for drawing n from N with K successes, implemented in log-space.
    if N <= 0 or K < 0 or n < 0:
        return math.nan
    max_x = min(K, n)
    if k > max_x:
        return 0.0
    denom = math.lgamma(N + 1) - math.lgamma(n + 1) - math.lgamma(N - n + 1)
    terms = []
    for x in range(k, max_x + 1):
        if n - x > N - K:
            continue
        logp = (
            math.lgamma(K + 1)
            - math.lgamma(x + 1)
            - math.lgamma(K - x + 1)
            + math.lgamma(N - K + 1)
            - math.lgamma(n - x + 1)
            - math.lgamma(N - K - (n - x) + 1)
            - denom
        )
        terms.append(logp)
    if not terms:
        return 0.0
    m = max(terms)
    return float(min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms)))


def enrichment_tables(ranked: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    top_specs = [10, 25, 50, 100, "top5pct", "top10pct"]
    rows = []
    for chem, sub in ranked.groupby("ChemicalName", dropna=False):
        N = len(sub)
        ev_any = sub[sub["has_ctd_evidence"].fillna(False)]
        ev_up = sub[sub["external_direction"].eq("up")]
        ev_down = sub[sub["external_direction"].eq("down")]
        for spec in top_specs:
            if isinstance(spec, str):
                frac = 0.05 if spec == "top5pct" else 0.10
                n = max(1, int(round(N * frac)))
                label = spec
            else:
                n = min(int(spec), N)
                label = f"top{spec}"
            top_conf = sub.nsmallest(n, "rank_confidence")
            top_up = sub.nsmallest(n, "rank_up")
            top_down = sub.nsmallest(n, "rank_down")
            k_any = int(top_conf["has_ctd_evidence"].fillna(False).sum())
            k_up = int(top_up["external_direction"].eq("up").sum())
            k_down = int(top_down["external_direction"].eq("down").sum())
            rows.append(
                {
                    "ChemicalName": chem,
                    "top_set": label,
                    "N_genes": N,
                    "top_n": n,
                    "ctd_evidence_genes": int(ev_any.shape[0]),
                    "ctd_up_genes": int(ev_up.shape[0]),
                    "ctd_down_genes": int(ev_down.shape[0]),
                    "confidence_top_ctd_hits": k_any,
                    "up_score_top_up_hits": k_up,
                    "down_score_top_down_hits": k_down,
                    "confidence_hit_rate": float(k_any / n),
                    "up_direction_hit_rate": float(k_up / n),
                    "down_direction_hit_rate": float(k_down / n),
                    "confidence_expected_hits": float(n * ev_any.shape[0] / N),
                    "up_expected_hits": float(n * ev_up.shape[0] / N),
                    "down_expected_hits": float(n * ev_down.shape[0] / N),
                    "confidence_enrichment": float((k_any / n) / (ev_any.shape[0] / N)) if ev_any.shape[0] else math.nan,
                    "up_enrichment": float((k_up / n) / (ev_up.shape[0] / N)) if ev_up.shape[0] else math.nan,
                    "down_enrichment": float((k_down / n) / (ev_down.shape[0] / N)) if ev_down.shape[0] else math.nan,
                    "confidence_hypergeom_p": hypergeom_tail_at_least(k_any, n, ev_any.shape[0], N),
                    "up_hypergeom_p": hypergeom_tail_at_least(k_up, n, ev_up.shape[0], N),
                    "down_hypergeom_p": hypergeom_tail_at_least(k_down, n, ev_down.shape[0], N),
                }
            )
    per_chem = pd.DataFrame(rows)
    summary = (
        per_chem.groupby("top_set", dropna=False)
        .agg(
            chemicals=("ChemicalName", "nunique"),
            mean_confidence_enrichment=("confidence_enrichment", "mean"),
            median_confidence_enrichment=("confidence_enrichment", "median"),
            mean_up_enrichment=("up_enrichment", "mean"),
            median_up_enrichment=("up_enrichment", "median"),
            mean_down_enrichment=("down_enrichment", "mean"),
            median_down_enrichment=("down_enrichment", "median"),
            total_confidence_hits=("confidence_top_ctd_hits", "sum"),
            total_up_hits=("up_score_top_up_hits", "sum"),
            total_down_hits=("down_score_top_down_hits", "sum"),
            total_confidence_expected=("confidence_expected_hits", "sum"),
            total_up_expected=("up_expected_hits", "sum"),
            total_down_expected=("down_expected_hits", "sum"),
        )
        .reset_index()
    )
    summary["pooled_confidence_enrichment"] = summary["total_confidence_hits"] / summary["total_confidence_expected"].replace(0, np.nan)
    summary["pooled_up_enrichment"] = summary["total_up_hits"] / summary["total_up_expected"].replace(0, np.nan)
    summary["pooled_down_enrichment"] = summary["total_down_hits"] / summary["total_down_expected"].replace(0, np.nan)
    info = {
        "ranked_events": int(ranked.shape[0]),
        "chemicals": int(ranked["ChemicalName"].nunique()),
        "genes_per_chemical_min": int(ranked.groupby("ChemicalName").size().min()),
        "genes_per_chemical_max": int(ranked.groupby("ChemicalName").size().max()),
        "ctd_evidence_rows": int(ranked["has_ctd_evidence"].fillna(False).sum()),
        "note": "rank enrichment uses all 978 landmark genes per selected compound; unknown-direction rows are ranking background, not negative labels",
    }
    return per_chem, summary, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out-prefix", type=str, default="figure6_full_ctd_rank_enrichment")
    args = parser.parse_args()

    panel = pd.read_csv(args.panel)
    panel["event_id"] = np.arange(len(panel), dtype=np.int64)
    pred = load_predictions(args.predictions)
    agg = aggregate(pred, panel)
    ranked = rank_within_compound(agg)
    per_chem, summary, info = enrichment_tables(ranked)

    ranked.to_csv(OUT / f"{args.out_prefix}_ranked_events.csv", index=False)
    per_chem.to_csv(OUT / f"{args.out_prefix}_by_compound.csv", index=False)
    summary.to_csv(OUT / f"{args.out_prefix}_summary.csv", index=False)
    with (OUT / f"{args.out_prefix}_summary.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
