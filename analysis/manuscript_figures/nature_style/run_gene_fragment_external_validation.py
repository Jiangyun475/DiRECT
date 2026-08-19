#!/usr/bin/env python3
"""Cell-stratified transcript-window external feature validation.

This script uses the full v2 causal explanation event table as the event
universe, but it never treats the 831k rows as one biological mechanism. All
primary estimates are computed per cell line, then summarized across cells.

The external-annotation analysis is intentionally conservative: only genes with
validated transcript-coordinate annotations are included in the feature-overlap
test. Events for other genes remain in the QC tables but are excluded from the
external feature enrichment claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats
except Exception:  # pragma: no cover
    stats = None

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
DEFAULT_CASES = Path(
    "/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/"
    "cv5_explain_v2_causal/cases/all_ranked_cases.csv"
)
DEFAULT_GENE_INFO = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_info.csv")
DEFAULT_GENE_SEQS = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_sequences.json")
DEFAULT_ANNOT = Path(
    "/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/"
    "cv5_explain/cds_domain_drug_class_analysis/cds_uniprot_domain_annotations_validated.csv"
)
DEFAULT_OUT = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nature_style_rewrite_cn/gene_fragment_external_validation"
CELLS = ["A375", "A549", "HT29", "MCF7"]
GENE_MAX_LEN = 2000
FEATURE_LABELS = {
    "CDS": "CDS",
    "CDS_start_100nt": "CDS start 100 nt",
    "CDS_start_250nt": "CDS start 250 nt",
    "early_CDS_300nt": "Early CDS 300 nt",
    "UniProt_domain_or_region": "UniProt domain/region",
    "UniProt_motif": "UniProt motif",
    "UniProt_site": "UniProt site",
}


def read_gene_lengths(gene_info_path: Path, gene_seq_path: Path) -> pd.DataFrame:
    gene_info = pd.read_csv(gene_info_path)
    gene_info["gene_id"] = gene_info["gene_id"].astype(str)
    with open(gene_seq_path, "r", encoding="utf-8") as f:
        seqs = {str(k): str(v).upper() for k, v in json.load(f).items()}
    seq_len = pd.DataFrame(
        [{"gene_id": gid, "model_sequence_length_json": len(seq)} for gid, seq in seqs.items()]
    )
    out = gene_info.merge(seq_len, on="gene_id", how="outer")
    out["sequence_length_source"] = np.where(
        out["model_sequence_length_json"].notna(),
        "gene_sequences_json",
        "gene_info_csv",
    )
    out["model_sequence_length"] = out["model_sequence_length_json"].fillna(out["sequence_length"])
    out["visible_len"] = out["model_sequence_length"].clip(upper=GENE_MAX_LEN)
    return out[
        [
            "gene_id",
            "gene_symbol",
            "gene_title",
            "sequence_length",
            "model_sequence_length",
            "visible_len",
            "sequence_length_source",
        ]
    ].copy()


def load_events(cases_path: Path, gene_info_path: Path, gene_seq_path: Path) -> pd.DataFrame:
    usecols = [
        "cell",
        "fold",
        "dataset_index",
        "compound_id",
        "gene_id",
        "label",
        "logit",
        "prob",
        "selected_gene_start",
        "selected_gene_end",
        "random_gene_start",
        "random_gene_end",
        "gene_selected_abs_drop",
        "gene_random_abs_drop",
        "gene_margin",
        "correct",
        "selected_fragment_atoms",
        "random_fragment_atoms",
        "fragment_selected_abs_drop",
        "fragment_random_abs_drop",
        "combined_explain_score",
    ]
    events = pd.read_csv(cases_path, usecols=lambda c: c in usecols)
    events["gene_id"] = events["gene_id"].astype(str)
    events["event_id"] = (
        events["cell"].astype(str)
        + "_fold"
        + events["fold"].astype(str)
        + "_idx"
        + events["dataset_index"].astype(str)
    )
    gene = read_gene_lengths(gene_info_path, gene_seq_path)
    events = events.merge(gene, on="gene_id", how="left")
    events["visible_len"] = events["visible_len"].fillna(GENE_MAX_LEN).astype(int)
    events["selected_len"] = events["selected_gene_end"] - events["selected_gene_start"]
    events["original_random_len"] = events["random_gene_end"] - events["random_gene_start"]
    events["selected_center"] = (events["selected_gene_start"] + events["selected_gene_end"]) / 2.0
    events["original_random_center"] = (events["random_gene_start"] + events["random_gene_end"]) / 2.0
    events["selected_start_bin250"] = (events["selected_gene_start"] // 250) * 250
    events["correct_bool"] = events["correct"].astype(str).str.lower().eq("true")
    events["high_faithfulness"] = (
        (events["gene_selected_abs_drop"] >= 1.0)
        & (events["gene_margin"] >= 0.5)
    )
    events["correct_high_faithfulness"] = events["high_faithfulness"] & events["correct_bool"]
    events["long_gene_gt2000"] = events["model_sequence_length"] > GENE_MAX_LEN
    return events


def deterministic_int(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:12], 16)


def overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(float(a1), float(b1)) - max(float(a0), float(b0)))


def choose_control_start(row: pd.Series, bin_size: int) -> tuple[int, str]:
    length = int(row["selected_len"])
    visible = int(row["visible_len"])
    selected_start = int(row["selected_gene_start"])
    selected_end = int(row["selected_gene_end"])
    if length <= 0 or visible <= length:
        return 0, "fallback_visible_too_short"

    max_start = visible - length
    selected_bin = (selected_start // bin_size) * bin_size
    ranges = [
        (selected_bin, min(selected_bin + bin_size - 1, max_start), f"bin{bin_size}"),
        ((selected_start // 500) * 500, min(((selected_start // 500) * 500) + 499, max_start), "bin500"),
        (max(0, selected_start - 250), min(max_start, selected_start + 250), "local500"),
        (0, max_start, "same_gene_anywhere"),
    ]
    event_key = str(row["event_id"])
    for lo, hi, level in ranges:
        lo = int(max(0, lo))
        hi = int(min(max_start, hi))
        if hi < lo:
            continue
        candidates = []
        # Step 10 keeps generation cheap while preserving position matching.
        for s in range(lo, hi + 1, 10):
            ov = overlap_len(s, s + length, selected_start, selected_end)
            if ov / max(length, 1) <= 0.5:
                candidates.append(s)
        if not candidates:
            for s in range(lo, hi + 1):
                ov = overlap_len(s, s + length, selected_start, selected_end)
                if ov / max(length, 1) <= 0.5:
                    candidates.append(s)
        if candidates:
            idx = deterministic_int(f"{event_key}|{level}|{length}") % len(candidates)
            return int(candidates[idx]), level
    # Last resort: exact same location. This row is excluded from strict primary
    # analysis by match_level.
    return selected_start, "failed_same_as_selected"


def add_position_matched_controls(events: pd.DataFrame, bin_size: int = 250) -> pd.DataFrame:
    starts = []
    levels = []
    for _, row in events.iterrows():
        start, level = choose_control_start(row, bin_size)
        starts.append(start)
        levels.append(level)
    out = events.copy()
    out["position_random_start"] = starts
    out["position_random_end"] = out["position_random_start"] + out["selected_len"]
    out["position_match_level"] = levels
    out["position_random_center"] = (
        out["position_random_start"] + out["position_random_end"]
    ) / 2.0
    return out


def load_external_features(annot_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    annot = pd.read_csv(annot_path)
    if annot.empty:
        return pd.DataFrame(), pd.DataFrame()
    annot["gene_id"] = annot["gene_id"].astype(str)
    valid = annot[
        annot["model_sequence_exact_refseq_match"].astype(str).str.lower().eq("true")
        | annot["model_sequence_prefix_of_refseq"].astype(str).str.lower().eq("true")
    ].copy()

    coord_cols = ["cds_start_nt", "cds_end_nt", "domain_nt_start", "domain_nt_end"]
    for col in coord_cols:
        if col in valid.columns:
            valid[col] = pd.to_numeric(valid[col], errors="coerce")

    feature_rows = []
    cds = valid[["gene_id", "gene_symbol", "cds_start_nt", "cds_end_nt"]].drop_duplicates()
    for _, row in cds.iterrows():
        if pd.isna(row["cds_start_nt"]) or pd.isna(row["cds_end_nt"]):
            continue
        gene_id = row["gene_id"]
        sym = row["gene_symbol"]
        cds_start = float(row["cds_start_nt"])
        cds_end = float(row["cds_end_nt"])
        feature_rows.extend(
            [
                {
                    "gene_id": gene_id,
                    "gene_symbol": sym,
                    "feature_type": "CDS",
                    "feature_name": "CDS",
                    "feature_start": cds_start,
                    "feature_end": cds_end,
                    "feature_source": "RefSeq",
                },
                {
                    "gene_id": gene_id,
                    "gene_symbol": sym,
                    "feature_type": "CDS_start_100nt",
                    "feature_name": "CDS start +/-100-like downstream window",
                    "feature_start": cds_start,
                    "feature_end": cds_start + 100,
                    "feature_source": "RefSeq",
                },
                {
                    "gene_id": gene_id,
                    "gene_symbol": sym,
                    "feature_type": "CDS_start_250nt",
                    "feature_name": "CDS start +/-250-like downstream window",
                    "feature_start": cds_start,
                    "feature_end": cds_start + 250,
                    "feature_source": "RefSeq",
                },
                {
                    "gene_id": gene_id,
                    "gene_symbol": sym,
                    "feature_type": "early_CDS_300nt",
                    "feature_name": "early CDS 300 nt",
                    "feature_start": cds_start,
                    "feature_end": min(cds_end, cds_start + 300),
                    "feature_source": "RefSeq",
                },
            ]
        )

    domain_rows = valid.dropna(subset=["domain_nt_start", "domain_nt_end"]).copy()
    for _, row in domain_rows.iterrows():
        name = str(row.get("domain_name", ""))
        lower = name.lower()
        if "active site" in lower or "binding site" in lower:
            ftype = "UniProt_site"
        elif "motif" in lower:
            ftype = "UniProt_motif"
        elif "domain" in lower or "region" in lower:
            ftype = "UniProt_domain_or_region"
        else:
            ftype = "UniProt_feature"
        feature_rows.append(
            {
                "gene_id": row["gene_id"],
                "gene_symbol": row["gene_symbol"],
                "feature_type": ftype,
                "feature_name": name,
                "feature_start": float(row["domain_nt_start"]),
                "feature_end": float(row["domain_nt_end"]),
                "feature_source": str(row.get("domain_source", "UniProt")),
            }
        )

    features = pd.DataFrame(feature_rows)
    if features.empty:
        return valid, features
    features["feature_start"] = features["feature_start"].clip(lower=0)
    features["feature_end"] = features["feature_end"].clip(lower=0, upper=GENE_MAX_LEN)
    features = features[features["feature_end"] > features["feature_start"]].copy()
    return valid, features


def score_window_feature_overlap(events: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame()
    rows = []
    feature_groups = {
        gene_id: g.copy()
        for gene_id, g in features.groupby("gene_id", sort=False)
    }
    kinds = [
        ("selected", "selected_gene_start", "selected_gene_end"),
        ("original_random", "random_gene_start", "random_gene_end"),
        ("position_random", "position_random_start", "position_random_end"),
    ]
    for _, ev in events.iterrows():
        gfeatures = feature_groups.get(str(ev["gene_id"]))
        if gfeatures is None:
            continue
        window_len = max(float(ev["selected_len"]), 1.0)
        for feature_type, fg in gfeatures.groupby("feature_type", sort=False):
            for kind, start_col, end_col in kinds:
                w0 = float(ev[start_col])
                w1 = float(ev[end_col])
                overlaps = [
                    overlap_len(w0, w1, r["feature_start"], r["feature_end"])
                    for _, r in fg.iterrows()
                ]
                max_ov = max(overlaps) if overlaps else 0.0
                total_ov = min(window_len, sum(overlaps))
                rows.append(
                    {
                        "event_id": ev["event_id"],
                        "cell": ev["cell"],
                        "fold": ev["fold"],
                        "dataset_index": ev["dataset_index"],
                        "compound_id": ev["compound_id"],
                        "gene_id": ev["gene_id"],
                        "gene_symbol": ev.get("gene_symbol", ""),
                        "feature_type": feature_type,
                        "kind": kind,
                        "hit": max_ov > 0,
                        "max_overlap_len": max_ov,
                        "total_overlap_len_capped": total_ov,
                        "overlap_fraction_window": total_ov / window_len,
                        "window_len": window_len,
                        "gene_margin": ev["gene_margin"],
                        "gene_selected_abs_drop": ev["gene_selected_abs_drop"],
                        "correct_bool": ev["correct_bool"],
                        "high_faithfulness": ev["high_faithfulness"],
                        "correct_high_faithfulness": ev["correct_high_faithfulness"],
                        "long_gene_gt2000": ev["long_gene_gt2000"],
                        "position_match_level": ev["position_match_level"],
                    }
                )
    return pd.DataFrame(rows)


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 17) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(sample.mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sign_test_p(sel: np.ndarray, ctrl: np.ndarray) -> float:
    sel = np.asarray(sel).astype(bool)
    ctrl = np.asarray(ctrl).astype(bool)
    wins = int(((sel == True) & (ctrl == False)).sum())
    losses = int(((sel == False) & (ctrl == True)).sum())
    n = wins + losses
    if n == 0 or stats is None:
        return np.nan
    return float(stats.binomtest(wins, n=n, p=0.5, alternative="greater").pvalue)


def bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray([1.0 if pd.isna(x) else float(x) for x in pvals])
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        true_rank = n - rank + 1
        val = min(prev, p[idx] * n / true_rank)
        q[idx] = val
        prev = val
    return q.tolist()


def summarize_overlaps(overlaps: pd.DataFrame, analysis_filter: str) -> pd.DataFrame:
    if overlaps.empty:
        return pd.DataFrame()
    df = overlaps.copy()
    if analysis_filter == "correct_high_faithfulness":
        df = df[df["correct_high_faithfulness"]]
    elif analysis_filter == "high_faithfulness":
        df = df[df["high_faithfulness"]]
    elif analysis_filter == "long_gene_gt2000_correct_high":
        df = df[df["correct_high_faithfulness"] & df["long_gene_gt2000"]]
    elif analysis_filter != "all_events":
        raise ValueError(f"Unknown analysis filter: {analysis_filter}")
    df = df[df["position_match_level"].isin(["bin250", "bin500"])]
    if df.empty:
        return pd.DataFrame()

    rows = []
    for cell in CELLS + ["cross_cell_unweighted_mean"]:
        for feature_type in sorted(df["feature_type"].unique()):
            if cell == "cross_cell_unweighted_mean":
                per_cell_rows = []
                for c in CELLS:
                    per_cell_rows.append(_summarize_one(df, c, feature_type))
                valid = [r for r in per_cell_rows if r is not None and r["n_events"] > 0]
                if not valid:
                    continue
                rows.append(
                    {
                        "analysis_filter": analysis_filter,
                        "cell": cell,
                        "feature_type": feature_type,
                        "n_events": int(sum(r["n_events"] for r in valid)),
                        "selected_hit_rate": float(np.mean([r["selected_hit_rate"] for r in valid])),
                        "original_random_hit_rate": float(np.mean([r["original_random_hit_rate"] for r in valid])),
                        "position_random_hit_rate": float(np.mean([r["position_random_hit_rate"] for r in valid])),
                        "selected_minus_position_hit_rate": float(
                            np.mean([r["selected_minus_position_hit_rate"] for r in valid])
                        ),
                        "ci_low": float(np.min([r["ci_low"] for r in valid])),
                        "ci_high": float(np.max([r["ci_high"] for r in valid])),
                        "sign_test_p": np.nan,
                    }
                )
                continue
            row = _summarize_one(df, cell, feature_type)
            if row is not None:
                row["analysis_filter"] = analysis_filter
                rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    mask = out["cell"].ne("cross_cell_unweighted_mean")
    qvals = bh_fdr(out.loc[mask, "sign_test_p"].tolist())
    out["fdr_q"] = np.nan
    out.loc[mask, "fdr_q"] = qvals
    return out


def _summarize_one(df: pd.DataFrame, cell: str, feature_type: str) -> dict | None:
    sub = df[(df["cell"] == cell) & (df["feature_type"] == feature_type)]
    if sub.empty:
        return None
    wide_hit = sub.pivot_table(
        index="event_id",
        columns="kind",
        values="hit",
        aggfunc="max",
    )
    wide_frac = sub.pivot_table(
        index="event_id",
        columns="kind",
        values="overlap_fraction_window",
        aggfunc="max",
    )
    needed = ["selected", "original_random", "position_random"]
    if any(c not in wide_hit.columns for c in needed):
        return None
    wide_hit = wide_hit[needed].dropna()
    wide_frac = wide_frac[needed].reindex(wide_hit.index).fillna(0.0)
    if wide_hit.empty:
        return None
    diff_hit = wide_hit["selected"].astype(float) - wide_hit["position_random"].astype(float)
    diff_frac = wide_frac["selected"].astype(float) - wide_frac["position_random"].astype(float)
    ci_low, ci_high = bootstrap_ci(diff_hit.to_numpy())
    p = sign_test_p(wide_hit["selected"].to_numpy(), wide_hit["position_random"].to_numpy())
    return {
        "cell": cell,
        "feature_type": feature_type,
        "n_events": int(len(wide_hit)),
        "selected_hit_rate": float(wide_hit["selected"].mean()),
        "original_random_hit_rate": float(wide_hit["original_random"].mean()),
        "position_random_hit_rate": float(wide_hit["position_random"].mean()),
        "selected_minus_position_hit_rate": float(diff_hit.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "selected_overlap_fraction_mean": float(wide_frac["selected"].mean()),
        "position_overlap_fraction_mean": float(wide_frac["position_random"].mean()),
        "selected_minus_position_overlap_fraction": float(diff_frac.mean()),
        "sign_test_p": p,
    }


def write_qc(
    events: pd.DataFrame,
    eligible_events: pd.DataFrame,
    annot: pd.DataFrame,
    features: pd.DataFrame,
    out_dir: Path,
) -> None:
    annotated_gene_ids = set(features["gene_id"].astype(str)) if not features.empty else set()
    events["has_external_annotation"] = events["gene_id"].astype(str).isin(annotated_gene_ids)
    qc = {
        "event_rows": int(len(events)),
        "unique_genes_in_events": int(events["gene_id"].nunique()),
        "cells": {c: int((events["cell"] == c).sum()) for c in CELLS},
        "correct_high_faithfulness_rows": int(events["correct_high_faithfulness"].sum()),
        "long_gene_gt2000_rows": int(events["long_gene_gt2000"].sum()),
        "annotated_feature_genes": int(len(annotated_gene_ids)),
        "annotated_event_rows": int(events["has_external_annotation"].sum()),
        "annotated_correct_high_faithfulness_rows": int(
            (events["has_external_annotation"] & events["correct_high_faithfulness"]).sum()
        ),
        "position_match_levels_for_annotated_events": (
            eligible_events["position_match_level"].value_counts().to_dict()
            if "position_match_level" in eligible_events.columns
            else {}
        ),
        "interpretation": (
            "External-feature enrichment must be interpreted per cell. The current run is limited "
            "to genes with validated transcript-coordinate annotations."
        ),
    }
    (out_dir / "outputs/qc_summary.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    by_cell = (
        events.groupby("cell")
        .agg(
            n_events=("event_id", "count"),
            n_genes=("gene_id", "nunique"),
            correct_high_faithfulness=("correct_high_faithfulness", "sum"),
            annotated_events=("has_external_annotation", "sum"),
            annotated_correct_high=(
                "has_external_annotation",
                lambda x: int((x & events.loc[x.index, "correct_high_faithfulness"]).sum()),
            ),
        )
        .reset_index()
    )
    by_cell.to_csv(out_dir / "outputs/qc_by_cell.csv", index=False)
    if not annot.empty:
        annot.to_csv(out_dir / "annotations/validated_transcript_annotations_used.csv", index=False)
    if not features.empty:
        features.to_csv(out_dir / "annotations/visible_external_features_used.csv", index=False)


def plot_feature_forest(summary: pd.DataFrame, out_dir: Path, analysis_filter: str) -> None:
    sub = summary[
        (summary["analysis_filter"] == analysis_filter)
        & summary["cell"].isin(CELLS)
    ].copy()
    if sub.empty:
        return
    preferred = [
        "CDS",
        "CDS_start_100nt",
        "CDS_start_250nt",
        "early_CDS_300nt",
        "UniProt_domain_or_region",
        "UniProt_motif",
        "UniProt_site",
    ]
    features = [f for f in preferred if f in set(sub["feature_type"])]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.8), sharex=True, sharey=True)
    axes = axes.ravel()
    color = "#2f6f91"
    for ax, cell in zip(axes, CELLS):
        cdf = sub[sub["cell"] == cell].set_index("feature_type").reindex(features)
        y = np.arange(len(features))
        x = cdf["selected_minus_position_hit_rate"].to_numpy(dtype=float)
        lo = cdf["ci_low"].to_numpy(dtype=float)
        hi = cdf["ci_high"].to_numpy(dtype=float)
        xerr = np.vstack([x - lo, hi - x])
        ax.errorbar(x, y, xerr=xerr, fmt="o", color=color, ecolor="#8fb7c9", lw=1.4, ms=4)
        ax.axvline(0, color="#333333", lw=0.8)
        n_min = int(cdf["n_events"].min()) if cdf["n_events"].notna().any() else 0
        n_max = int(cdf["n_events"].max()) if cdf["n_events"].notna().any() else 0
        ax.set_title(f"{cell} (n={n_min}-{n_max})", fontsize=9)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_xlim(-0.55, 0.55)
    for ax in axes:
        ax.set_yticks(np.arange(len(features)))
        ax.set_yticklabels([FEATURE_LABELS.get(f, f) for f in features], fontsize=7)
    axes[2].set_xlabel("Selected - position-matched random hit rate", fontsize=8)
    axes[3].set_xlabel("Selected - position-matched random hit rate", fontsize=8)
    fig.suptitle("External feature enrichment by cell line", fontsize=10, y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_gene_fragment_external_feature_forest_{analysis_filter}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"fig_gene_fragment_external_feature_forest_{analysis_filter}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_control_bars(summary: pd.DataFrame, out_dir: Path, analysis_filter: str) -> None:
    sub = summary[
        (summary["analysis_filter"] == analysis_filter)
        & summary["cell"].isin(CELLS)
    ].copy()
    if sub.empty:
        return
    feature_order = [x for x in ["CDS_start_250nt", "early_CDS_300nt", "UniProt_motif", "UniProt_domain_or_region"] if x in set(sub["feature_type"])]
    if not feature_order:
        feature_order = sorted(sub["feature_type"].unique())
    fig, axes = plt.subplots(len(feature_order), 1, figsize=(7.2, 1.35 * len(feature_order)), sharex=True)
    if len(feature_order) == 1:
        axes = [axes]
    colors = {"selected": "#b84a39", "original_random": "#8a8a8a", "position_random": "#3e6c8a"}
    for ax, feature in zip(axes, feature_order):
        fdf = sub[sub["feature_type"] == feature].set_index("cell").reindex(CELLS)
        x = np.arange(len(CELLS))
        width = 0.24
        ax.bar(x - width, fdf["selected_hit_rate"], width=width, color=colors["selected"], label="selected")
        ax.bar(x, fdf["original_random_hit_rate"], width=width, color=colors["original_random"], label="original random")
        ax.bar(x + width, fdf["position_random_hit_rate"], width=width, color=colors["position_random"], label="position-matched")
        ax.set_ylabel(FEATURE_LABELS.get(feature, feature), fontsize=7)
        ax.set_ylim(0, 1.04)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[-1].set_xticks(np.arange(len(CELLS)))
    axes[-1].set_xticklabels(CELLS)
    axes[0].legend(frameon=False, ncol=3, fontsize=7, loc="upper right")
    fig.suptitle("Selected, original-random and position-matched overlap rates", fontsize=9, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_gene_fragment_external_control_bars_{analysis_filter}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"fig_gene_fragment_external_control_bars_{analysis_filter}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_qc_funnel(out_dir: Path) -> None:
    qc = json.loads((out_dir / "outputs/qc_summary.json").read_text(encoding="utf-8"))
    labels = [
        "all events",
        "correct high-faith",
        "annotated events",
        "annotated correct high",
    ]
    values = [
        qc["event_rows"],
        qc["correct_high_faithfulness_rows"],
        qc["annotated_event_rows"],
        qc["annotated_correct_high_faithfulness_rows"],
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    bars = ax.bar(labels, values, color=["#4c6f8c", "#6a9a8b", "#c08c4a", "#b84a39"])
    ax.set_ylabel("Event count")
    ax.set_title("External annotation coverage limits the feature-validation set")
    ax.tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:,}", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_gene_fragment_external_qc_funnel.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig_gene_fragment_external_qc_funnel.pdf", bbox_inches="tight")
    plt.close(fig)


def write_readme(out_dir: Path, summary: pd.DataFrame) -> None:
    qc = json.loads((out_dir / "outputs/qc_summary.json").read_text(encoding="utf-8"))
    main = summary[
        (summary["analysis_filter"] == "correct_high_faithfulness")
        & summary["cell"].isin(CELLS)
    ].copy()
    if main.empty:
        headline = "No externally annotated correct high-faithfulness events were available."
    else:
        headline = (
            "Primary analysis is cell-stratified selected vs position-matched random "
            "overlap among externally annotated, correct high-faithfulness events."
        )
    text = f"""# Gene Fragment External Validation

{headline}

Important boundary:

```text
The 831,240 event table is used as a data universe, not as one pooled biological mechanism.
All primary estimates are computed separately for A375, A549, HT29 and MCF7.
Cross-cell rows are descriptive summaries only.
```

QC:

```json
{json.dumps(qc, indent=2)}
```

Main outputs:

```text
outputs/events_with_position_matched_controls.csv
outputs/window_feature_overlap_long.csv
outputs/feature_enrichment_summary_by_cell.csv
figures/fig_gene_fragment_external_feature_forest_correct_high_faithfulness.png
figures/fig_gene_fragment_external_control_bars_correct_high_faithfulness.png
figures/fig_gene_fragment_external_qc_funnel.png
```

Interpretation rule:

```text
Only features that remain enriched against position-matched controls within a cell line
can be discussed as external transcript/protein feature support. Original-random
enrichment alone is not sufficient because selected windows have input-start bias.
```
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ap.add_argument("--gene_info", type=Path, default=DEFAULT_GENE_INFO)
    ap.add_argument("--gene_sequences", type=Path, default=DEFAULT_GENE_SEQS)
    ap.add_argument("--annotation", type=Path, default=DEFAULT_ANNOT)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    out_dir = args.out_dir
    for sub in ["outputs", "figures", "annotations"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    print("Loading events...")
    events = load_events(args.cases, args.gene_info, args.gene_sequences)
    print(f"events={len(events):,}")

    print("Loading external transcript/domain annotations...")
    annot, features = load_external_features(args.annotation)
    annotated_gene_ids = set(features["gene_id"].astype(str)) if not features.empty else set()
    events["has_external_annotation"] = events["gene_id"].astype(str).isin(annotated_gene_ids)

    print("Building position-matched controls for externally annotated events...")
    eligible = events[events["has_external_annotation"]].copy()
    eligible = add_position_matched_controls(eligible) if not eligible.empty else eligible
    strict = eligible[eligible["position_match_level"].isin(["bin250", "bin500"])].copy() if not eligible.empty else eligible
    events.to_csv(out_dir / "outputs/events_all_qc_universe.csv", index=False)
    eligible.to_csv(out_dir / "outputs/events_with_position_matched_controls.csv", index=False)
    strict.to_csv(out_dir / "outputs/events_external_annotation_eligible.csv", index=False)

    print("Scoring feature overlap...")
    overlaps = score_window_feature_overlap(strict, features)
    overlaps.to_csv(out_dir / "outputs/window_feature_overlap_long.csv", index=False)

    summaries = []
    for filt in [
        "all_events",
        "high_faithfulness",
        "correct_high_faithfulness",
        "long_gene_gt2000_correct_high",
    ]:
        summaries.append(summarize_overlaps(overlaps, filt))
    summary = pd.concat([s for s in summaries if s is not None and not s.empty], ignore_index=True)
    summary.to_csv(out_dir / "outputs/feature_enrichment_summary_by_cell.csv", index=False)

    write_qc(events, eligible, annot, features, out_dir)
    fig_dir = out_dir / "figures"
    for filt in ["all_events", "high_faithfulness", "correct_high_faithfulness"]:
        plot_feature_forest(summary, fig_dir, filt)
        plot_control_bars(summary, fig_dir, filt)
    plot_qc_funnel(out_dir)
    write_readme(out_dir, summary)
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
