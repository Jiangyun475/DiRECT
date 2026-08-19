#!/usr/bin/env python3
"""Expanded Figure 5C clustering-parameter search.

This script intentionally reruns a wider grid than search_cluster_strategies_v1.
The main target is selected-fragment clustering for Figure 5C; scaffold and
full-compound groupings are retained as sensitivity controls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
sys.path.insert(0, str(HERE))

from search_cluster_strategies_v1 import Strategy, load_events, summarize_strategy  # noqa: E402


OUT = HERE / "outputs_v1" / "cluster_strategy_search_expanded_v2"
OUT.mkdir(parents=True, exist_ok=True)


def cutoff_tag(x: float) -> str:
    return f"{int(round(x * 100)):03d}"


def min_tag(x: int) -> str:
    return f"{x:03d}"


def expanded_strategies() -> list[Strategy]:
    specs: list[Strategy] = []

    # Main Figure 5C search: selected DIRECT fragments.
    frag_mins = [5, 10, 20, 30, 50, 75, 100]
    frag_cutoffs = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    frag_radii = [1, 2, 3]
    for min_events in frag_mins:
        for radius in frag_radii:
            for cutoff in frag_cutoffs:
                for method in ["butina", "graph_components"]:
                    specs.append(
                        Strategy(
                            name=f"frag_{method}_r{radius}_cut{cutoff_tag(cutoff)}_min{min_tag(min_events)}",
                            unit="selected_fragment",
                            method=method,
                            source_col="selected_fragment_smiles",
                            min_events_per_item=min_events,
                            cutoff=cutoff,
                            radius=radius,
                            bits=1024,
                        )
                    )

    # Hierarchical clustering is useful as an algorithmic control, but it is
    # redundant across the full grid. Run a focused subset.
    for min_events in [10, 20, 50]:
        for cutoff in [0.40, 0.60, 0.80]:
            specs.append(
                Strategy(
                    name=f"frag_hierarchical_r2_cut{cutoff_tag(cutoff)}_min{min_tag(min_events)}",
                    unit="selected_fragment",
                    method="hierarchical",
                    source_col="selected_fragment_smiles",
                    min_events_per_item=min_events,
                    cutoff=cutoff,
                    radius=2,
                    bits=1024,
                )
            )

    # Sensitivity controls: scaffold and full-compound groupings should not be
    # promoted as the main Figure 5C result, but they reveal whether stronger
    # effects only appear after moving away from selected fragments.
    for min_events in [10, 20, 50]:
        for radius in [1, 2, 3]:
            for cutoff in [0.35, 0.50, 0.65, 0.80]:
                for method in ["butina", "graph_components"]:
                    specs.append(
                        Strategy(
                            name=f"scaffold_{method}_r{radius}_cut{cutoff_tag(cutoff)}_min{min_tag(min_events)}",
                            unit="murcko_scaffold",
                            method=method,
                            source_col="murcko_scaffold",
                            min_events_per_item=min_events,
                            cutoff=cutoff,
                            radius=radius,
                            bits=1024,
                        )
                    )

    for min_events in [10, 20]:
        for radius in [1, 2]:
            for cutoff in [0.35, 0.50, 0.65]:
                specs.append(
                    Strategy(
                        name=f"full_butina_r{radius}_cut{cutoff_tag(cutoff)}_min{min_tag(min_events)}",
                        unit="full_compound",
                        method="butina",
                        source_col="smiles",
                        min_events_per_item=min_events,
                        cutoff=cutoff,
                        radius=radius,
                        bits=1024,
                    )
                )

    specs.append(
        Strategy(
            name="selected_family_baseline_expanded_ref",
            unit="selected_family",
            method="family",
            source_col="selected_fragment_smiles",
            min_events_per_item=20,
            cutoff=1.0,
            radius=2,
            bits=1024,
        )
    )
    return specs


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


def add_direction_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["abs_log_or"] = pd.to_numeric(df["log_odds_ratio_up"], errors="coerce").abs()
    df["direction_or_vs_background"] = np.exp(df["abs_log_or"])
    df["dominant_fraction"] = df[["up_n", "down_n"]].max(axis=1) / df["n_events"]
    df["dominant_ratio_raw"] = (df[["up_n", "down_n"]].max(axis=1) + 0.5) / (
        df[["up_n", "down_n"]].min(axis=1) + 0.5
    )
    df["direction_sign"] = np.where(df["log_odds_ratio_up"] >= 0, "up", "down")
    return df


def support_mask(df: pd.DataFrame, tier: str) -> pd.Series:
    if tier == "n100":
        return (df["n_events"] >= 100) & (df["n_compounds"] >= 50) & (df["n_genes"] >= 50)
    if tier == "n300":
        return (df["n_events"] >= 300) & (df["n_compounds"] >= 150) & (df["n_genes"] >= 150)
    if tier == "n500":
        return (df["n_events"] >= 500) & (df["n_compounds"] >= 300) & (df["n_genes"] >= 200)
    if tier == "n500_multi_item":
        return (
            (df["n_events"] >= 500)
            & (df["n_compounds"] >= 300)
            & (df["n_genes"] >= 200)
            & (df["n_items"] >= 2)
        )
    raise ValueError(tier)


def panel_score_for_strategy(clusters: pd.DataFrame, tier: str) -> dict:
    eligible = clusters[support_mask(clusters, tier)].copy()
    up = eligible[eligible["log_odds_ratio_up"] > 0].sort_values("abs_log_or", ascending=False)
    down = eligible[eligible["log_odds_ratio_up"] < 0].sort_values("abs_log_or", ascending=False)
    top_up = up.head(3)
    top_down = down.head(3)
    panel = pd.concat([top_down, top_up], ignore_index=True)

    if len(clusters) == 0:
        first = {}
    else:
        first = clusters.iloc[0].to_dict()

    row = {
        "support_tier": tier,
        "strategy": first.get("strategy"),
        "unit": first.get("unit"),
        "method": first.get("method"),
        "cutoff": first.get("cutoff"),
        "radius": np.nan,
        "min_events_per_item": first.get("min_events_per_item"),
        "n_eligible_clusters": len(eligible),
        "eligible_up_clusters": len(up),
        "eligible_down_clusters": len(down),
        "panel_rows": len(panel),
        "panel_has_3_up_3_down": bool(len(top_up) >= 3 and len(top_down) >= 3),
        "panel_mean_abs_log_or": float(panel["abs_log_or"].mean()) if len(panel) else np.nan,
        "panel_min_abs_log_or": float(panel["abs_log_or"].min()) if len(panel) else np.nan,
        "panel_median_abs_log_or": float(panel["abs_log_or"].median()) if len(panel) else np.nan,
        "panel_mean_direction_or": float(panel["direction_or_vs_background"].mean()) if len(panel) else np.nan,
        "max_abs_log_or": float(eligible["abs_log_or"].max()) if len(eligible) else np.nan,
        "max_direction_or_vs_background": float(eligible["direction_or_vs_background"].max()) if len(eligible) else np.nan,
        "max_dominant_fraction": float(eligible["dominant_fraction"].max()) if len(eligible) else np.nan,
        "assigned_events_in_eligible_clusters": int(eligible["n_events"].sum()) if len(eligible) else 0,
    }
    return row


def parse_radius_from_name(name: str) -> float:
    for part in str(name).split("_"):
        if part.startswith("r") and part[1:].isdigit():
            return float(part[1:])
    return np.nan


def write_brief_report(strategy_scores: pd.DataFrame, top_clusters: pd.DataFrame, failures: list[dict]) -> None:
    lines: list[str] = []
    lines.append("# Expanded Cluster Strategy Search V2")
    lines.append("")
    lines.append(f"Strategies attempted: {strategy_scores['strategy'].nunique() if len(strategy_scores) else 0}")
    lines.append(f"Failures: {len(failures)}")
    lines.append("")
    lines.append("## Best selected-fragment strategies for Figure 5C")
    lines.append("")
    sel = strategy_scores[
        (strategy_scores["unit"] == "selected_fragment")
        & (strategy_scores["support_tier"] == "n500")
        & (strategy_scores["panel_has_3_up_3_down"])
    ].sort_values(["panel_mean_abs_log_or", "panel_min_abs_log_or"], ascending=False)
    for r in sel.head(10).itertuples(index=False):
        lines.append(
            f"- {r.strategy}: panel mean |logOR|={r.panel_mean_abs_log_or:.3f}, "
            f"min |logOR|={r.panel_min_abs_log_or:.3f}, max |logOR|={r.max_abs_log_or:.3f}, "
            f"eligible up/down={r.eligible_up_clusters}/{r.eligible_down_clusters}."
        )
    lines.append("")
    lines.append("## Strongest selected-fragment clusters under n500")
    lines.append("")
    sel_top = top_clusters[
        (top_clusters["unit"] == "selected_fragment") & (top_clusters["support_tier"] == "n500")
    ].head(20)
    for r in sel_top.itertuples(index=False):
        lines.append(
            f"- {r.strategy} {r.cluster_label}: n={r.n_events}, "
            f"up_fraction={r.up_fraction:.3f}, logOR={r.log_odds_ratio_up:.3f}, "
            f"OR={r.direction_or_vs_background:.2f}, rep={r.representative_item}."
        )
    lines.append("")
    (OUT / "EXPANDED_V2_BRIEF_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    specs = expanded_strategies()
    events = load_events()
    print(f"Loaded {len(events):,} events; running {len(specs)} strategies")

    all_clusters: list[pd.DataFrame] = []
    summaries: list[dict] = []
    failures: list[dict] = []

    for i, spec in enumerate(specs, start=1):
        print(f"[{i:03d}/{len(specs):03d}] {spec.name}", flush=True)
        try:
            clusters, _panel, summary = summarize_strategy(events, spec)
            clusters = add_direction_columns(clusters)
            clusters["radius"] = spec.radius
            all_clusters.append(clusters)
            summary = dict(summary)
            summary["radius"] = spec.radius
            summaries.append(summary)
        except Exception as exc:  # keep the grid running and inspect failures later
            failures.append({"strategy": spec.name, "error": repr(exc)})

    clusters_df = pd.concat(all_clusters, ignore_index=True) if all_clusters else pd.DataFrame()
    summary_df = pd.DataFrame(summaries)
    if len(clusters_df):
        clusters_df["bh_q_within_expanded_grid"] = bh_qvalues(clusters_df["fisher_p"])
        clusters_df = clusters_df.sort_values(["unit", "strategy", "n_events"], ascending=[True, True, False])

    score_rows: list[dict] = []
    top_frames: list[pd.DataFrame] = []
    if len(clusters_df):
        for strategy, sub in clusters_df.groupby("strategy", sort=False):
            for tier in ["n100", "n300", "n500", "n500_multi_item"]:
                row = panel_score_for_strategy(sub, tier)
                row["radius"] = parse_radius_from_name(strategy)
                score_rows.append(row)
                eligible = sub[support_mask(sub, tier)].copy()
                if len(eligible):
                    top_frames.append(
                        eligible.sort_values("abs_log_or", ascending=False)
                        .head(50)
                        .assign(support_tier=tier)
                    )

    strategy_scores = pd.DataFrame(score_rows)
    if len(strategy_scores):
        strategy_scores = strategy_scores.sort_values(
            ["support_tier", "unit", "panel_has_3_up_3_down", "panel_mean_abs_log_or"],
            ascending=[True, True, False, False],
        )
    top_clusters = pd.concat(top_frames, ignore_index=True) if top_frames else pd.DataFrame()
    if len(top_clusters):
        top_clusters = top_clusters.sort_values(
            ["support_tier", "unit", "abs_log_or"], ascending=[True, True, False]
        )

    clusters_df.to_csv(OUT / "expanded_v2_all_cluster_summary.csv", index=False)
    summary_df.to_csv(OUT / "expanded_v2_strategy_comparison_summary.csv", index=False)
    strategy_scores.to_csv(OUT / "expanded_v2_strategy_panel_scores.csv", index=False)
    top_clusters.to_csv(OUT / "expanded_v2_top_clusters_by_support_tier.csv", index=False)
    (OUT / "expanded_v2_failures.json").write_text(
        json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT / "expanded_v2_grid_metadata.json").write_text(
        json.dumps(
            {
                "n_strategies": len(specs),
                "n_success": len(summaries),
                "n_failures": len(failures),
                "strategies": [s.__dict__ for s in specs],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_brief_report(strategy_scores, top_clusters, failures)

    print(f"Wrote expanded search outputs to {OUT}")
    if len(strategy_scores):
        cols = [
            "support_tier",
            "strategy",
            "unit",
            "panel_has_3_up_3_down",
            "panel_mean_abs_log_or",
            "panel_min_abs_log_or",
            "max_abs_log_or",
            "eligible_up_clusters",
            "eligible_down_clusters",
        ]
        print(
            strategy_scores[
                (strategy_scores["unit"] == "selected_fragment")
                & (strategy_scores["support_tier"] == "n500")
            ]
            .sort_values("panel_mean_abs_log_or", ascending=False)
            .head(20)[cols]
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
