#!/usr/bin/env python
"""Audit two routes for stronger selected-substructure direction bias.

Route 1: compare existing unsupervised grouping strategies globally.
Route 2: test whether selected-fragment clusters have stronger bias for specific genes.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


BASE = Path("05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard")
SEARCH_DIR = BASE / "outputs_v1" / "cluster_strategy_search_v1"
OUT_DIR = BASE / "outputs_v1" / "structure_direction_route_audit_v1"
EVENT_PATH = BASE / "outputs_v1" / "main_unsupervised_cluster_event_assignments.csv"
MAIN_CLUSTER_SUMMARY = BASE / "outputs_v1" / "main_unsupervised_cluster_summary.csv"
PANEL_C_CURRENT = (
    BASE
    / "figure5_v7_fragment_explanation_external_audit"
    / "data"
    / "panel_c_unsupervised_structure_groups_candidate.csv"
)


def bh_qvalues(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce").fillna(1.0).to_numpy(dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = q
    return pd.Series(out, index=pvals.index)


def add_effect_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["up_n", "down_n", "n_events", "n_compounds", "n_genes", "n_items"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["direction_from_counts"] = np.where(df["up_n"] >= df["down_n"], "up", "down")
    df["dominant_n"] = df[["up_n", "down_n"]].max(axis=1)
    df["minor_n"] = df[["up_n", "down_n"]].min(axis=1)
    df["dominant_fraction"] = df["dominant_n"] / df["n_events"]
    df["dominant_ratio_raw"] = (df["dominant_n"] + 0.5) / (df["minor_n"] + 0.5)
    df["direction_or_vs_background"] = np.exp(pd.to_numeric(df["abs_log_or"], errors="coerce"))
    return df


def route1_global_strategy_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    clusters = pd.read_csv(SEARCH_DIR / "all_strategy_cluster_summary_with_q.csv")
    clusters = add_effect_columns(clusters)
    clusters["multi_item_group"] = clusters["n_items"].fillna(0) >= 3

    tiers = {
        "permissive_n100": {
            "n_events": 100,
            "n_compounds": 50,
            "n_genes": 50,
            "multi_item": False,
        },
        "robust_n300": {
            "n_events": 300,
            "n_compounds": 100,
            "n_genes": 100,
            "multi_item": False,
        },
        "main_safe_n500": {
            "n_events": 500,
            "n_compounds": 300,
            "n_genes": 200,
            "multi_item": False,
        },
        "multi_item_n300": {
            "n_events": 300,
            "n_compounds": 100,
            "n_genes": 100,
            "multi_item": True,
        },
    }

    rows = []
    top_rows = []
    for tier_name, rule in tiers.items():
        m = (
            (clusters["n_events"] >= rule["n_events"])
            & (clusters["n_compounds"] >= rule["n_compounds"])
            & (clusters["n_genes"] >= rule["n_genes"])
        )
        if rule["multi_item"]:
            m &= clusters["multi_item_group"]
        tier = clusters.loc[m].copy()
        for strategy, sub in tier.groupby("strategy"):
            sub = sub.sort_values("abs_log_or", ascending=False)
            top = sub.iloc[0]
            rows.append(
                {
                    "support_tier": tier_name,
                    "strategy": strategy,
                    "unit": top.get("unit"),
                    "n_passing_clusters": len(sub),
                    "assigned_events_represented": int(sub["n_events"].sum()),
                    "max_abs_log_or": top["abs_log_or"],
                    "max_direction_or_vs_background": top[
                        "direction_or_vs_background"
                    ],
                    "max_dominant_fraction": sub["dominant_fraction"].max(),
                    "top3_mean_abs_log_or": sub["abs_log_or"].head(3).mean(),
                    "top6_median_abs_log_or": sub["abs_log_or"].head(6).median(),
                    "top_cluster_label": top["cluster_label"],
                    "top_cluster_n_events": int(top["n_events"]),
                    "top_cluster_up_fraction": top["up_fraction"],
                    "top_cluster_direction": top["direction"],
                    "top_cluster_representative": top["representative_item"],
                    "top_cluster_interpretable_family": top[
                        "interpretable_family"
                    ],
                }
            )
        keep_cols = [
            "strategy",
            "unit",
            "method",
            "cluster_rank",
            "cluster_label",
            "n_events",
            "n_items",
            "n_compounds",
            "n_unique_structures",
            "n_genes",
            "up_n",
            "down_n",
            "up_fraction",
            "direction",
            "dominant_fraction",
            "dominant_ratio_raw",
            "log_odds_ratio_up",
            "abs_log_or",
            "direction_or_vs_background",
            "fisher_p",
            "bh_q",
            "dominant_family",
            "interpretable_family",
            "representative_item",
        ]
        top_rows.append(
            tier.sort_values("abs_log_or", ascending=False)
            .head(80)
            .assign(support_tier=tier_name)[["support_tier"] + keep_cols]
        )

    strategy_summary = pd.DataFrame(rows).sort_values(
        ["support_tier", "max_abs_log_or"], ascending=[True, False]
    )
    top_candidates = pd.concat(top_rows, ignore_index=True)

    strategy_summary.to_csv(
        OUT_DIR / "route1_global_strategy_effect_summary.csv", index=False
    )
    top_candidates.to_csv(
        OUT_DIR / "route1_global_top_direction_biased_clusters.csv", index=False
    )
    return strategy_summary, top_candidates


def route2_gene_conditioned_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    events = pd.read_csv(EVENT_PATH)
    panel_c = pd.read_csv(PANEL_C_CURRENT)
    main_summary = pd.read_csv(MAIN_CLUSTER_SUMMARY)

    s_map = panel_c[["structure_group", "cluster_rank"]].drop_duplicates()
    events = events.merge(s_map, how="left", on="cluster_rank")
    events["is_up"] = events["label"].astype(int) == 1

    gene_totals = (
        events.groupby(["gene_id", "gene_symbol"], dropna=False)
        .agg(
            gene_total_events=("event_id", "size"),
            gene_up_total=("is_up", "sum"),
            gene_compounds_total=("compound_id", "nunique"),
        )
        .reset_index()
    )
    gene_totals["gene_down_total"] = (
        gene_totals["gene_total_events"] - gene_totals["gene_up_total"]
    )
    gene_totals["gene_up_fraction"] = (
        gene_totals["gene_up_total"] / gene_totals["gene_total_events"]
    )

    pair = (
        events.groupby(
            ["gene_id", "gene_symbol", "cluster_rank", "cluster_label"],
            dropna=False,
        )
        .agg(
            n_in=("event_id", "size"),
            up_in=("is_up", "sum"),
            compounds_in=("compound_id", "nunique"),
            cells_in=("cell", "nunique"),
            example_fragment=("selected_fragment_smiles", "first"),
            structure_group=("structure_group", lambda s: next((x for x in s if pd.notna(x)), "")),
        )
        .reset_index()
    )
    pair["down_in"] = pair["n_in"] - pair["up_in"]
    pair = pair.merge(gene_totals, on=["gene_id", "gene_symbol"], how="left")
    pair["n_out"] = pair["gene_total_events"] - pair["n_in"]
    pair["up_out"] = pair["gene_up_total"] - pair["up_in"]
    pair["down_out"] = pair["gene_down_total"] - pair["down_in"]
    pair = pair[pair["n_out"] > 0].copy()

    # Haldane-Anscombe correction keeps finite log-ORs when one cell is zero.
    pair["log_or_cluster_vs_same_gene_bg"] = np.log(
        ((pair["up_in"] + 0.5) * (pair["down_out"] + 0.5))
        / ((pair["down_in"] + 0.5) * (pair["up_out"] + 0.5))
    )
    pair["or_cluster_vs_same_gene_bg"] = np.exp(
        pair["log_or_cluster_vs_same_gene_bg"].abs()
    )
    pair["up_fraction_in"] = pair["up_in"] / pair["n_in"]
    pair["up_fraction_gene_bg"] = pair["up_out"] / pair["n_out"]
    pair["delta_up_fraction_vs_gene_bg"] = (
        pair["up_fraction_in"] - pair["up_fraction_gene_bg"]
    )
    pair["dominant_direction_in"] = np.where(pair["up_in"] >= pair["down_in"], "up", "down")
    pair["dominant_fraction_in"] = pair[["up_in", "down_in"]].max(axis=1) / pair["n_in"]
    pair["dominant_ratio_raw_in"] = (
        pair[["up_in", "down_in"]].max(axis=1) + 0.5
    ) / (pair[["up_in", "down_in"]].min(axis=1) + 0.5)

    pvals = []
    for r in pair.itertuples(index=False):
        _, p = fisher_exact([[r.up_in, r.down_in], [r.up_out, r.down_out]])
        pvals.append(p)
    pair["fisher_p_same_gene_bg"] = pvals
    pair["bh_q_same_gene_bg"] = bh_qvalues(pair["fisher_p_same_gene_bg"])
    pair["complete_direction_in"] = (pair["up_in"] == 0) | (pair["down_in"] == 0)

    merge_cols = [
        "cluster_rank",
        "n_unique_fragments",
        "n_compounds",
        "n_genes",
        "dominant_manual_family",
        "representative_fragment_smiles",
        "representative_fragment_events",
        "log_odds_ratio_up",
    ]
    pair = pair.merge(main_summary[merge_cols], on="cluster_rank", how="left")
    pair = pair.rename(columns={"log_odds_ratio_up": "global_cluster_log_or_up"})
    pair["abs_gene_conditioned_log_or"] = pair[
        "log_or_cluster_vs_same_gene_bg"
    ].abs()

    pair = pair.sort_values("abs_gene_conditioned_log_or", ascending=False)
    pair.to_csv(OUT_DIR / "route2_all_gene_conditioned_cluster_bias.csv", index=False)

    threshold_rows = []
    tiers = {
        "gene_exploratory_n8": {
            "n_in": 8,
            "n_out": 30,
            "gene_total_events": 40,
            "compounds_in": 8,
        },
        "gene_moderate_n10": {
            "n_in": 10,
            "n_out": 35,
            "gene_total_events": 45,
            "compounds_in": 10,
        },
        "gene_high_support_n15": {
            "n_in": 15,
            "n_out": 40,
            "gene_total_events": 55,
            "compounds_in": 15,
        },
    }
    top_frames = []
    for tier_name, rule in tiers.items():
        m = (
            (pair["n_in"] >= rule["n_in"])
            & (pair["n_out"] >= rule["n_out"])
            & (pair["gene_total_events"] >= rule["gene_total_events"])
            & (pair["compounds_in"] >= rule["compounds_in"])
        )
        sub = pair.loc[m].copy()
        threshold_rows.append(
            {
                "support_tier": tier_name,
                "n_pairs": len(sub),
                "n_significant_q05": int((sub["bh_q_same_gene_bg"] < 0.05).sum()),
                "max_abs_log_or": sub["abs_gene_conditioned_log_or"].max(),
                "median_top20_abs_log_or": sub["abs_gene_conditioned_log_or"]
                .head(20)
                .median(),
                "n_pairs_abs_log_or_ge_1": int(
                    (sub["abs_gene_conditioned_log_or"] >= 1.0).sum()
                ),
                "n_pairs_abs_log_or_ge_1_5": int(
                    (sub["abs_gene_conditioned_log_or"] >= 1.5).sum()
                ),
                "n_pairs_dominant_fraction_ge_0_8": int(
                    (sub["dominant_fraction_in"] >= 0.8).sum()
                ),
            }
        )
        keep_cols = [
            "gene_symbol",
            "gene_id",
            "cluster_rank",
            "cluster_label",
            "structure_group",
            "n_in",
            "up_in",
            "down_in",
            "up_fraction_in",
            "gene_up_fraction",
            "up_fraction_gene_bg",
            "delta_up_fraction_vs_gene_bg",
            "dominant_direction_in",
            "dominant_fraction_in",
            "dominant_ratio_raw_in",
            "log_or_cluster_vs_same_gene_bg",
            "or_cluster_vs_same_gene_bg",
            "fisher_p_same_gene_bg",
            "bh_q_same_gene_bg",
            "compounds_in",
            "cells_in",
            "gene_total_events",
            "global_cluster_log_or_up",
            "dominant_manual_family",
            "representative_fragment_smiles",
        ]
        top_frames.append(
            sub.sort_values("abs_gene_conditioned_log_or", ascending=False)
            .head(80)
            .assign(support_tier=tier_name)[["support_tier"] + keep_cols]
        )

    tier_summary = pd.DataFrame(threshold_rows)
    gene_top = pd.concat(top_frames, ignore_index=True)
    tier_summary.to_csv(OUT_DIR / "route2_gene_conditioned_summary.csv", index=False)
    gene_top.to_csv(OUT_DIR / "route2_gene_conditioned_top_pairs.csv", index=False)

    current_s = pair[pair["structure_group"].astype(str).str.startswith("S")].copy()
    current_s.to_csv(
        OUT_DIR / "route2_current_s_groups_gene_conditioned_pairs.csv", index=False
    )

    return tier_summary, gene_top


def write_readme(
    route1_summary: pd.DataFrame,
    route1_top: pd.DataFrame,
    route2_summary: pd.DataFrame,
    route2_top: pd.DataFrame,
) -> None:
    current = pd.read_csv(PANEL_C_CURRENT)
    current["abs_log_or"] = current["log_odds_ratio_up"].abs()
    current["direction_or_vs_background"] = np.exp(current["abs_log_or"])

    lines = []
    lines.append("# Structure Direction Route Audit V1")
    lines.append("")
    lines.append("This audit compares two ways to strengthen Figure 5C/D direction-bias evidence.")
    lines.append("")
    lines.append("## Current panel C reference")
    lines.append("")
    lines.append(
        f"Current S1-S6 max |logOR| = {current['abs_log_or'].max():.3f}; "
        f"max OR vs background = {current['direction_or_vs_background'].max():.2f}."
    )
    lines.append("")
    lines.append("## Route 1: global regrouping")
    lines.append("")
    for tier in route1_summary["support_tier"].drop_duplicates():
        sub = route1_summary[route1_summary["support_tier"] == tier].head(5)
        lines.append(f"Top strategies under {tier}:")
        for r in sub.itertuples(index=False):
            lines.append(
                f"- {r.strategy}: max |logOR| {r.max_abs_log_or:.3f}, "
                f"OR {r.max_direction_or_vs_background:.2f}, top {r.top_cluster_label}, "
                f"n={r.top_cluster_n_events}, direction={r.top_cluster_direction}."
            )
        lines.append("")
    lines.append("## Route 2: gene-conditioned cluster bias")
    lines.append("")
    for r in route2_summary.itertuples(index=False):
        lines.append(
            f"- {r.support_tier}: {r.n_pairs} passing gene-cluster pairs; "
            f"{r.n_pairs_abs_log_or_ge_1} have |logOR| >= 1; "
            f"{r.n_pairs_abs_log_or_ge_1_5} have |logOR| >= 1.5; "
            f"max |logOR| {r.max_abs_log_or:.3f}."
        )
    lines.append("")
    lines.append("Top robust gene-conditioned examples are in route2_gene_conditioned_top_pairs.csv.")
    lines.append("")
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    route1_summary, route1_top = route1_global_strategy_audit()
    route2_summary, route2_top = route2_gene_conditioned_audit()
    write_readme(route1_summary, route1_top, route2_summary, route2_top)
    print(f"Wrote audit outputs to {OUT_DIR}")
    print("")
    print("Route 1 strategy summary:")
    print(route1_summary.head(20).to_string(index=False))
    print("")
    print("Route 2 summary:")
    print(route2_summary.to_string(index=False))


if __name__ == "__main__":
    main()
