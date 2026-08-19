#!/usr/bin/env python3
"""Summarize Figure 6 non-overlap random masking detail tables.

This is a fast, post-hoc summarizer for detail files produced by
run_external_highlight_masking_nonoverlap_random_v1.py. It avoids rerunning
model masking when only event-level robust statistics are needed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


OUT = Path("/home/data/jiangyun/cgi_data_pipeline7/05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation")
PREFIX = "figure6_external_explainability_nonoverlap_random_v1"


def summarize_metric(group: pd.DataFrame, metric: str) -> dict[str, Any]:
    selected_col = f"{metric}_selected_abs_drop"
    random_col = f"{metric}_random_abs_drop"
    model_cols = ["cell", "fold"]

    selected_by_model = group.drop_duplicates(model_cols)[model_cols + [selected_col]].copy()
    selected_mean = float(selected_by_model[selected_col].mean())
    selected_median = float(selected_by_model[selected_col].median())

    random_by_repeat = group.groupby("repeat", sort=False)[random_col].mean()
    random_mean = float(random_by_repeat.mean())
    random_median = float(random_by_repeat.median())
    random_p95 = float(random_by_repeat.quantile(0.95))
    random_p99 = float(random_by_repeat.quantile(0.99))
    p_mean = float((1 + (random_by_repeat >= selected_mean).sum()) / (1 + len(random_by_repeat)))

    per_model_random = group.groupby(model_cols, sort=False)[random_col].agg(
        random_model_median="median",
        random_model_p95=lambda x: x.quantile(0.95),
    )
    per_model = selected_by_model.merge(per_model_random, on=model_cols, how="left")
    pass_median_frac = float((per_model[selected_col] > per_model["random_model_median"]).mean())
    pass_p95_frac = float((per_model[selected_col] > per_model["random_model_p95"]).mean())

    return {
        f"{metric}_selected_mean": selected_mean,
        f"{metric}_selected_median": selected_median,
        f"{metric}_random_mean": random_mean,
        f"{metric}_random_median": random_median,
        f"{metric}_random_p95": random_p95,
        f"{metric}_random_p99": random_p99,
        f"{metric}_ratio": float(selected_mean / max(random_mean, 1e-6)),
        f"{metric}_empirical_p_mean": p_mean,
        f"{metric}_selected_gt_random_mean_p95": bool(selected_mean > random_p95),
        f"{metric}_selected_gt_random_mean_p99": bool(selected_mean > random_p99),
        f"{metric}_model_pass_median_frac": pass_median_frac,
        f"{metric}_model_pass_p95_frac": pass_p95_frac,
    }


def bootstrap_ratio_ci(group: pd.DataFrame, metric: str, n_boot: int, seed: int) -> tuple[float, float]:
    if n_boot <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    selected_col = f"{metric}_selected_abs_drop"
    random_col = f"{metric}_random_abs_drop"
    model_cols = ["cell", "fold"]

    model_rows = []
    for _, sub in group.groupby(model_cols, sort=False):
        random_by_repeat = sub.groupby("repeat", sort=False)[random_col].mean().to_numpy(dtype=float)
        model_rows.append((float(sub[selected_col].iloc[0]), random_by_repeat))
    if not model_rows:
        return math.nan, math.nan

    n_models = len(model_rows)
    ratios = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_models, size=n_models)
        selected_vals = np.fromiter((model_rows[i][0] for i in idx), dtype=float, count=n_models)
        random_vals = np.fromiter(
            (model_rows[i][1][int(rng.integers(0, len(model_rows[i][1])))] for i in idx),
            dtype=float,
            count=n_models,
        )
        ratios[b] = selected_vals.mean() / max(random_vals.mean(), 1e-6)
    return float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def summarize(detail: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for row_index, (key, group) in enumerate(detail.groupby("robust_event_key", sort=False, dropna=False)):
        first = group.iloc[0]
        out: dict[str, Any] = {
            "robust_event_key": key,
            "source_id": first.get("source_id", ""),
            "figure6_use_original": first.get("figure6_use", ""),
            "panel_tier_original": first.get("panel_tier", ""),
            "event_id": first.get("event_id", ""),
            "case_no": first.get("case_no", np.nan),
            "ChemicalName": first.get("ChemicalName", ""),
            "GeneSymbol": first.get("GeneSymbol", ""),
            "GeneID_std": first.get("GeneID_std", ""),
            "external_direction": first.get("external_direction", ""),
            "n_model_evals": int(group[["cell", "fold"]].drop_duplicates().shape[0]),
            "random_repeats": int(group["repeat"].nunique()),
            "target_cells_evaluated": ",".join(sorted(group["cell"].astype(str).unique())),
            "gene_random_overlap_max": float(group["gene_random_overlap_frac"].max()),
            "gene_random_limited_frac": float(group["gene_random_limited"].astype(bool).mean()),
            "fragment_random_jaccard_max": float(group["fragment_random_jaccard"].max()),
            "fragment_random_limited_frac": float(group["fragment_random_limited"].astype(bool).mean()),
            "selected_fragment_size_mean": float(group.drop_duplicates(["cell", "fold"])["selected_fragment_size"].mean()),
            "num_candidate_fragments_min": int(group["num_candidate_fragments"].min()),
        }
        for metric in ["gene", "fragment", "joint"]:
            out.update(summarize_metric(group, metric))
            lo, hi = bootstrap_ratio_ci(group, metric, args.bootstrap_repeats, args.seed + row_index * 17)
            out[f"{metric}_ratio_ci95_low"] = lo
            out[f"{metric}_ratio_ci95_high"] = hi
        rows.append(out)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    summary["passes_nonoverlap_quality"] = (
        summary["gene_random_overlap_max"].le(args.max_gene_overlap)
        & summary["fragment_random_jaccard_max"].le(args.max_fragment_jaccard)
        & summary["gene_random_limited_frac"].le(args.max_limited_frac)
        & summary["fragment_random_limited_frac"].le(args.max_limited_frac)
    )
    summary["passes_ratio_threshold"] = (
        summary["gene_ratio"].ge(args.min_gene_ratio)
        & summary["fragment_ratio"].ge(args.min_fragment_ratio)
        & summary["joint_ratio"].ge(args.min_joint_ratio)
    )
    summary["passes_random_p95"] = (
        summary["gene_selected_gt_random_mean_p95"]
        & summary["fragment_selected_gt_random_mean_p95"]
        & summary["joint_selected_gt_random_mean_p95"]
    )
    summary["passes_ci_low_gt1"] = (
        summary["gene_ratio_ci95_low"].gt(1.0)
        & summary["fragment_ratio_ci95_low"].gt(1.0)
        & summary["joint_ratio_ci95_low"].gt(1.0)
    )
    summary["passes_stability"] = (
        summary["gene_model_pass_median_frac"].ge(args.min_model_pass_frac)
        & summary["fragment_model_pass_median_frac"].ge(args.min_model_pass_frac)
        & summary["joint_model_pass_median_frac"].ge(args.min_model_pass_frac)
    )
    summary["robust_explainability_tier"] = np.select(
        [
            summary["passes_nonoverlap_quality"]
            & summary["passes_ratio_threshold"]
            & summary["passes_random_p95"]
            & summary["passes_ci_low_gt1"]
            & summary["passes_stability"],
            summary["passes_nonoverlap_quality"]
            & summary["passes_ratio_threshold"]
            & summary["passes_ci_low_gt1"],
            summary["passes_nonoverlap_quality"]
            & summary["gene_ratio"].ge(1.5)
            & summary["fragment_ratio"].ge(1.2)
            & summary["joint_ratio"].ge(1.5),
        ],
        ["robust_strong", "robust_supportive", "effect_size_only"],
        default="not_robust",
    )
    tier_order = {"robust_strong": 0, "robust_supportive": 1, "effect_size_only": 2, "not_robust": 3}
    summary["_tier_order"] = summary["robust_explainability_tier"].map(tier_order).fillna(9)
    summary = summary.sort_values(
        ["_tier_order", "gene_ratio", "fragment_ratio", "joint_ratio"],
        ascending=[True, False, False, False],
    ).drop(columns=["_tier_order"])
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suffix", required=True)
    p.add_argument("--detail", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--summary", type=Path)
    p.add_argument("--run-summary", type=Path)
    p.add_argument("--bootstrap-repeats", type=int, default=500)
    p.add_argument("--seed", type=int, default=20260617)
    p.add_argument("--max-gene-overlap", type=float, default=0.2)
    p.add_argument("--max-fragment-jaccard", type=float, default=0.2)
    p.add_argument("--max-limited-frac", type=float, default=0.05)
    p.add_argument("--min-gene-ratio", type=float, default=2.0)
    p.add_argument("--min-fragment-ratio", type=float, default=1.5)
    p.add_argument("--min-joint-ratio", type=float, default=2.0)
    p.add_argument("--min-model-pass-frac", type=float, default=0.8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    detail_path = args.detail or OUT / f"{PREFIX}_detail_{args.suffix}.csv"
    input_path = args.input or OUT / f"{PREFIX}_input_{args.suffix}.csv"
    summary_path = args.summary or OUT / f"{PREFIX}_summary_by_event_{args.suffix}.csv"
    run_summary_path = args.run_summary or OUT / f"{PREFIX}_run_summary_{args.suffix}.json"

    detail = pd.read_csv(detail_path, low_memory=False)
    input_rows = int(pd.read_csv(input_path, usecols=[0]).shape[0]) if input_path.exists() else None
    summary = summarize(detail, args)
    summary.to_csv(summary_path, index=False)

    run_summary = {
        "input_rows": input_rows,
        "detail_rows": int(len(detail)),
        "summary_rows": int(len(summary)),
        "random_repeats": int(detail["repeat"].nunique()) if "repeat" in detail.columns else None,
        "bootstrap_repeats": int(args.bootstrap_repeats),
        "max_gene_overlap": float(args.max_gene_overlap),
        "max_fragment_jaccard": float(args.max_fragment_jaccard),
        "tier_counts": summary["robust_explainability_tier"].value_counts(dropna=False).to_dict()
        if not summary.empty
        else {},
        "outputs": {
            "input": str(input_path),
            "detail": str(detail_path),
            "summary": str(summary_path),
        },
    }
    run_summary_path.write_text(json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(run_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
