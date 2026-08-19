#!/usr/bin/env python3
"""Analyze transcript-region biological context and drug-class consistency.

This script intentionally separates two evidence layers:

1. CDS/protein-domain overlap needs external transcript/CDS/domain annotation.
   The script generates a template and computes overlaps only when an
   annotation CSV is provided.
2. Drug-class consistency can be computed from local model explanation outputs
   plus local LINCS compound MOA annotations.

The model input is mRNA/cDNA-like sequence, so outputs should be interpreted as
transcript-region analyses, not promoter or TF-binding evidence.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from scipy import stats
except Exception:  # pragma: no cover - scipy is optional in this environment.
    stats = None

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional.
    plt = None


ROOT = Path("main_model_exp15_01")
DEFAULT_EXPLAIN_ROOT = ROOT / "cv5_explain"
DEFAULT_OUT = DEFAULT_EXPLAIN_ROOT / "cds_domain_drug_class_analysis"
DEFAULT_GENE_INFO = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_info.csv")
DEFAULT_COMPOUND_INFO = Path("/home/data/jiangyun/data/lincs2020/all_data/compoundinfo_beta.txt")

PRIORITY_GENES = ["JAK1", "JAK2", "MAPK1", "MAPK3", "HDAC1", "HDAC6", "PSME1", "ATF3"]


def norm_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def parse_interval(s) -> tuple[float, float]:
    if pd.isna(s) or str(s).strip() == "":
        return (np.nan, np.nan)
    a, b = str(s).replace(":", "-").split("-")[:2]
    return (float(a), float(b))


def overlap_len(a0, a1, b0, b1) -> float:
    if any(pd.isna(x) for x in [a0, a1, b0, b1]):
        return np.nan
    return max(0.0, min(float(a1), float(b1)) - max(float(a0), float(b0)))


def jaccard(a0, a1, b0, b1) -> float:
    ov = overlap_len(a0, a1, b0, b1)
    if pd.isna(ov):
        return np.nan
    union = max(float(a1), float(b1)) - min(float(a0), float(b0))
    return ov / union if union > 0 else np.nan


def overlap_coeff(a0, a1, b0, b1) -> float:
    ov = overlap_len(a0, a1, b0, b1)
    if pd.isna(ov):
        return np.nan
    denom = min(float(a1) - float(a0), float(b1) - float(b0))
    return ov / denom if denom > 0 else np.nan


def center_distance(a0, a1, b0, b1) -> float:
    if any(pd.isna(x) for x in [a0, a1, b0, b1]):
        return np.nan
    return abs((float(a0) + float(a1)) * 0.5 - (float(b0) + float(b1)) * 0.5)


def load_gene_info(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["gene_id"] = df["gene_id"].astype(str)
    return df


def load_compound_info(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    keep = ["pert_id", "cmap_name", "target", "moa", "canonical_smiles", "compound_aliases"]
    keep = [c for c in keep if c in df.columns]
    df = df[keep].copy()
    df = df.rename(
        columns={
            "pert_id": "compound_id",
            "target": "compound_target",
            "moa": "compound_moa",
        }
    )
    df["compound_id"] = df["compound_id"].astype(str)
    # Multiple rows per compound are common when targets/MOAs are multi-label.
    grouped = (
        df.groupby("compound_id", dropna=False)
        .agg(
            cmap_name=("cmap_name", lambda x: first_nonempty(x)),
            compound_target=("compound_target", lambda x: join_unique(x)),
            compound_moa=("compound_moa", lambda x: join_unique(x)),
            canonical_smiles=("canonical_smiles", lambda x: first_nonempty(x)),
            compound_aliases=("compound_aliases", lambda x: join_unique(x)),
        )
        .reset_index()
    )
    return grouped


def first_nonempty(values: Iterable) -> str:
    for v in values:
        s = norm_text(v)
        if s:
            return s
    return ""


def join_unique(values: Iterable) -> str:
    out = []
    for v in values:
        s = norm_text(v)
        if s and s.lower() != "nan" and s not in out:
            out.append(s)
    return "; ".join(out)


def split_moa(moa: str) -> list[str]:
    moa = norm_text(moa)
    if not moa:
        return []
    parts = []
    for chunk in moa.replace("|", ";").split(";"):
        chunk = chunk.strip()
        if chunk:
            parts.append(chunk)
    return parts


def collect_selected_region_events(explain_root: Path, gene_info: pd.DataFrame, compound_info: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pred_path in sorted(explain_root.glob("*/fold*/outputs/val_predictions.csv")):
        cell = pred_path.parts[-4]
        fold = int(pred_path.parts[-3].replace("fold", ""))
        out_dir = pred_path.parent
        mask_path = out_dir / "val_mask_faithfulness.csv"
        if not mask_path.exists():
            continue
        pred_cols = [
            "dataset_index",
            "compound_id",
            "gene_id",
            "label",
            "logit",
            "prob",
            "zscore",
            "top_gene_start",
            "top_gene_end",
            "top_weight",
        ]
        mask_cols = [
            "dataset_index",
            "selected_gene_start",
            "selected_gene_end",
            "random_gene_start",
            "random_gene_end",
            "gene_selected_abs_drop",
            "gene_random_abs_drop",
            "selected_weight",
            "gene_selection",
            "gene_causal_score_mode",
        ]
        pred = pd.read_csv(pred_path, usecols=lambda c: c in pred_cols)
        mask = pd.read_csv(mask_path, usecols=lambda c: c in mask_cols)
        merged = pred.merge(mask, on="dataset_index", how="inner")
        merged["cell"] = cell
        merged["fold"] = fold
        rows.append(merged)
    if not rows:
        return pd.DataFrame()
    events = pd.concat(rows, ignore_index=True)
    events["gene_id"] = events["gene_id"].astype(str)
    events["compound_id"] = events["compound_id"].astype(str)
    events = events.merge(
        gene_info[
            [
                "gene_id",
                "gene_symbol",
                "ensembl_id",
                "gene_title",
                "feature_space",
                "sequence_length",
            ]
        ],
        on="gene_id",
        how="left",
    )
    events = events.merge(compound_info, on="compound_id", how="left")
    events["selected_len"] = events["selected_gene_end"] - events["selected_gene_start"]
    events["random_len"] = events["random_gene_end"] - events["random_gene_start"]
    events["selected_center"] = (events["selected_gene_start"] + events["selected_gene_end"]) * 0.5
    events["random_center"] = (events["random_gene_start"] + events["random_gene_end"]) * 0.5
    events["gene_margin"] = events["gene_selected_abs_drop"] - events["gene_random_abs_drop"]
    return events


def build_priority_gene_status(gene_info: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    status_rows = []
    for symbol in PRIORITY_GENES:
        g = gene_info[gene_info["gene_symbol"].astype(str).eq(symbol)]
        if g.empty:
            status_rows.append(
                {
                    "gene_symbol": symbol,
                    "in_current_978_landmark_genes": False,
                    "gene_id": "",
                    "sequence_length": np.nan,
                    "selected_event_count": 0,
                    "high_confidence_candidate_count": 0,
                    "note": "Not in current model gene universe; no model-selected transcript regions are available.",
                }
            )
            continue
        gene_id = str(g.iloc[0]["gene_id"])
        ev = events[events["gene_id"].astype(str).eq(gene_id)] if not events.empty else pd.DataFrame()
        status_rows.append(
            {
                "gene_symbol": symbol,
                "in_current_978_landmark_genes": True,
                "gene_id": gene_id,
                "sequence_length": g.iloc[0].get("sequence_length", np.nan),
                "selected_event_count": int(len(ev)),
                "high_confidence_candidate_count": np.nan,
                "note": "Available for transcript-region/domain overlap after CDS/domain annotations are supplied.",
            }
        )
    return pd.DataFrame(status_rows)


def write_domain_annotation_template(out_dir: Path, status: pd.DataFrame) -> Path:
    rows = []
    for r in status.itertuples(index=False):
        rows.append(
            {
                "gene_symbol": r.gene_symbol,
                "gene_id": r.gene_id,
                "transcript_accession": "",
                "transcript_source": "NCBI RefSeq",
                "transcript_length_nt": r.sequence_length,
                "cds_start_nt": "",
                "cds_end_nt": "",
                "protein_accession": "",
                "domain_source": "UniProt/Pfam",
                "domain_id": "",
                "domain_name": "",
                "domain_aa_start": "",
                "domain_aa_end": "",
                "domain_nt_start": "",
                "domain_nt_end": "",
                "annotation_evidence_url": "",
                "notes": "Fill from RefSeq CDS and UniProt/Pfam. Coordinates must match the model transcript sequence.",
            }
        )
    out = out_dir / "cds_domain_annotation_template.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def compute_domain_overlap(events: pd.DataFrame, annotation_path: Path, out_dir: Path, rng: np.random.Generator) -> dict:
    ann = pd.read_csv(annotation_path)
    if ann.empty:
        return {"status": "skipped", "reason": "annotation file is empty"}
    required = {"gene_id", "domain_name", "cds_start_nt", "cds_end_nt"}
    missing = sorted(required - set(ann.columns))
    if missing:
        return {"status": "skipped", "reason": f"annotation file missing columns: {missing}"}
    ann["gene_id"] = ann["gene_id"].astype(str)
    for col in ["cds_start_nt", "cds_end_nt", "domain_aa_start", "domain_aa_end", "domain_nt_start", "domain_nt_end"]:
        if col in ann.columns:
            ann[col] = pd.to_numeric(ann[col], errors="coerce")
    if "domain_nt_start" not in ann.columns:
        ann["domain_nt_start"] = np.nan
    if "domain_nt_end" not in ann.columns:
        ann["domain_nt_end"] = np.nan
    needs_nt = ann["domain_nt_start"].isna() | ann["domain_nt_end"].isna()
    aa_ok = ann.get("domain_aa_start", pd.Series(np.nan, index=ann.index)).notna() & ann.get(
        "domain_aa_end", pd.Series(np.nan, index=ann.index)
    ).notna()
    idx = needs_nt & aa_ok & ann["cds_start_nt"].notna()
    ann.loc[idx, "domain_nt_start"] = ann.loc[idx, "cds_start_nt"] + (ann.loc[idx, "domain_aa_start"] - 1) * 3
    ann.loc[idx, "domain_nt_end"] = ann.loc[idx, "cds_start_nt"] + ann.loc[idx, "domain_aa_end"] * 3

    usable = ann[ann["domain_nt_start"].notna() & ann["domain_nt_end"].notna()].copy()
    if usable.empty:
        return {"status": "skipped", "reason": "no usable domain_nt_start/domain_nt_end intervals"}

    ev = events[events["gene_id"].astype(str).isin(set(usable["gene_id"]))].copy()
    if ev.empty:
        return {"status": "skipped", "reason": "no selected events for annotated genes"}

    rows = []
    for domain in usable.itertuples(index=False):
        d = domain._asdict()
        sub = ev[ev["gene_id"].eq(str(d["gene_id"]))]
        for e in sub.itertuples(index=False):
            selected_overlap = overlap_len(e.selected_gene_start, e.selected_gene_end, d["domain_nt_start"], d["domain_nt_end"])
            random_overlap = overlap_len(e.random_gene_start, e.random_gene_end, d["domain_nt_start"], d["domain_nt_end"])
            domain_len = d["domain_nt_end"] - d["domain_nt_start"]
            rows.append(
                {
                    "cell": e.cell,
                    "fold": e.fold,
                    "dataset_index": e.dataset_index,
                    "compound_id": e.compound_id,
                    "cmap_name": e.cmap_name,
                    "compound_moa": e.compound_moa,
                    "compound_target": e.compound_target,
                    "gene_id": e.gene_id,
                    "gene_symbol": e.gene_symbol,
                    "selected_gene_start": e.selected_gene_start,
                    "selected_gene_end": e.selected_gene_end,
                    "random_gene_start": e.random_gene_start,
                    "random_gene_end": e.random_gene_end,
                    "domain_name": d.get("domain_name", ""),
                    "domain_source": d.get("domain_source", ""),
                    "domain_nt_start": d["domain_nt_start"],
                    "domain_nt_end": d["domain_nt_end"],
                    "domain_len": domain_len,
                    "selected_domain_overlap_nt": selected_overlap,
                    "random_domain_overlap_nt": random_overlap,
                    "selected_domain_overlap_frac": selected_overlap / domain_len if domain_len > 0 else np.nan,
                    "random_domain_overlap_frac": random_overlap / domain_len if domain_len > 0 else np.nan,
                    "selected_hits_domain": selected_overlap > 0,
                    "random_hits_domain": random_overlap > 0,
                    "gene_selected_abs_drop": e.gene_selected_abs_drop,
                    "gene_random_abs_drop": e.gene_random_abs_drop,
                }
            )
    overlap_df = pd.DataFrame(rows)
    overlap_df.to_csv(out_dir / "cds_domain_overlap_events.csv", index=False)

    summary = (
        overlap_df.groupby(["gene_symbol", "domain_name"], dropna=False)
        .agg(
            n=("dataset_index", "count"),
            selected_hit_rate=("selected_hits_domain", "mean"),
            random_hit_rate=("random_hits_domain", "mean"),
            selected_overlap_frac_mean=("selected_domain_overlap_frac", "mean"),
            random_overlap_frac_mean=("random_domain_overlap_frac", "mean"),
            selected_minus_random_hit_rate=("selected_hits_domain", lambda x: np.nan),
        )
        .reset_index()
    )
    # Compute paired hit-rate margin explicitly to avoid groupby cross-column awkwardness.
    margins = []
    for (gene, domain), g in overlap_df.groupby(["gene_symbol", "domain_name"], dropna=False):
        margins.append(
            {
                "gene_symbol": gene,
                "domain_name": domain,
                "selected_minus_random_hit_rate": float(g["selected_hits_domain"].mean() - g["random_hits_domain"].mean()),
                "selected_minus_random_overlap_frac": float(
                    g["selected_domain_overlap_frac"].mean() - g["random_domain_overlap_frac"].mean()
                ),
            }
        )
    summary = summary.drop(columns=["selected_minus_random_hit_rate"]).merge(
        pd.DataFrame(margins), on=["gene_symbol", "domain_name"], how="left"
    )
    summary.to_csv(out_dir / "cds_domain_overlap_summary.csv", index=False)

    if plt is not None:
        plot_domain_overlap(summary, out_dir)

    return {
        "status": "completed",
        "annotated_domain_rows": int(len(usable)),
        "event_domain_rows": int(len(overlap_df)),
        "summary_rows": int(len(summary)),
    }


def plot_domain_overlap(summary: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if summary.empty:
        return
    label = summary["gene_symbol"].astype(str) + "\n" + summary["domain_name"].astype(str).str.slice(0, 32)
    x = np.arange(len(summary))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(7, len(summary) * 0.8), 4.5))
    ax.bar(x - width / 2, summary["selected_hit_rate"], width, label="Selected")
    ax.bar(x + width / 2, summary["random_hit_rate"], width, label="Random")
    ax.set_ylabel("Domain hit rate")
    ax.set_xticks(x)
    ax.set_xticklabels(label, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("Selected transcript regions vs matched random controls")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_cds_domain_hit_rate.png", dpi=220)
    fig.savefig(fig_dir / "fig01_cds_domain_hit_rate.pdf")
    plt.close(fig)


def expand_events_by_moa(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    annotated = events[events["compound_moa"].fillna("").astype(str).str.len() > 0].copy()
    for r in annotated.itertuples(index=False):
        for moa in split_moa(r.compound_moa):
            d = r._asdict()
            d["drug_class"] = moa
            rows.append(d)
    return pd.DataFrame(rows)


def sample_records(g: pd.DataFrame, max_n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(g) <= max_n:
        return g
    return g.sample(n=max_n, random_state=int(rng.integers(0, 2**31 - 1)))


def pair_metrics(a, b, prefix_a: str = "selected", prefix_b: str = "selected") -> dict:
    a0, a1 = getattr(a, f"{prefix_a}_gene_start"), getattr(a, f"{prefix_a}_gene_end")
    b0, b1 = getattr(b, f"{prefix_b}_gene_start"), getattr(b, f"{prefix_b}_gene_end")
    return {
        "jaccard": jaccard(a0, a1, b0, b1),
        "overlap_coeff": overlap_coeff(a0, a1, b0, b1),
        "center_distance": center_distance(a0, a1, b0, b1),
    }


def analyze_drug_class_consistency(
    events: pd.DataFrame,
    out_dir: Path,
    rng: np.random.Generator,
    min_compounds_per_class: int = 5,
    min_events_per_class: int = 200,
    max_events_per_cell_gene_class: int = 40,
    max_pair_rows: int = 200_000,
) -> dict:
    expanded = expand_events_by_moa(events)
    if expanded.empty:
        return {"status": "skipped", "reason": "no events with compound_moa"}

    class_counts = (
        expanded.groupby("drug_class")
        .agg(n_events=("dataset_index", "count"), n_compounds=("compound_id", "nunique"), n_genes=("gene_id", "nunique"))
        .reset_index()
        .sort_values(["n_compounds", "n_events"], ascending=False)
    )
    class_counts.to_csv(out_dir / "drug_class_counts.csv", index=False)

    usable_classes = set(
        class_counts[
            (class_counts["n_compounds"] >= min_compounds_per_class)
            & (class_counts["n_events"] >= min_events_per_class)
        ]["drug_class"]
    )
    expanded = expanded[expanded["drug_class"].isin(usable_classes)].copy()
    if expanded.empty:
        return {"status": "skipped", "reason": "no drug class passed minimum count filters"}

    unique_compounds = (
        expanded[
            [
                "compound_id",
                "cmap_name",
                "compound_target",
                "compound_moa",
                "canonical_smiles",
                "compound_aliases",
            ]
        ]
        .drop_duplicates()
        .sort_values(["compound_moa", "compound_id"])
    )
    unique_compounds.to_csv(out_dir / "drug_class_compound_annotation_seed.csv", index=False)

    pair_rows = []
    # Strict control: compare within and between classes only for the same cell and gene.
    for (cell, gene_id), g0 in expanded.groupby(["cell", "gene_id"], sort=False):
        if g0["drug_class"].nunique() < 2:
            continue
        sampled = []
        for cls, gc in g0.groupby("drug_class", sort=False):
            sampled.append(sample_records(gc, max_events_per_cell_gene_class, rng))
        g = pd.concat(sampled, ignore_index=True)
        by_class = {cls: sub.reset_index(drop=True) for cls, sub in g.groupby("drug_class", sort=False)}

        for cls, sub in by_class.items():
            if len(sub) < 2:
                continue
            idx_pairs = itertools.combinations(range(len(sub)), 2)
            for i, j in idx_pairs:
                a, b = sub.iloc[i], sub.iloc[j]
                selected = pair_metrics(a, b, "selected", "selected")
                random = pair_metrics(a, b, "random", "random")
                pair_rows.append(
                    {
                        "pair_type": "within_class",
                        "cell": cell,
                        "gene_id": gene_id,
                        "gene_symbol": a.get("gene_symbol", ""),
                        "class_a": cls,
                        "class_b": cls,
                        "compound_a": a.compound_id,
                        "compound_b": b.compound_id,
                        "selected_jaccard": selected["jaccard"],
                        "random_jaccard": random["jaccard"],
                        "selected_overlap_coeff": selected["overlap_coeff"],
                        "random_overlap_coeff": random["overlap_coeff"],
                        "selected_center_distance": selected["center_distance"],
                        "random_center_distance": random["center_distance"],
                    }
                )
                if len(pair_rows) >= max_pair_rows:
                    break
            if len(pair_rows) >= max_pair_rows:
                break
        if len(pair_rows) >= max_pair_rows:
            break

        classes = list(by_class.keys())
        for ca, cb in itertools.combinations(classes, 2):
            a_sub, b_sub = by_class[ca], by_class[cb]
            if a_sub.empty or b_sub.empty:
                continue
            n_pairs = min(len(a_sub) * len(b_sub), max(10, max_events_per_cell_gene_class))
            for _ in range(n_pairs):
                a = a_sub.iloc[int(rng.integers(0, len(a_sub)))]
                b = b_sub.iloc[int(rng.integers(0, len(b_sub)))]
                selected = pair_metrics(a, b, "selected", "selected")
                random = pair_metrics(a, b, "random", "random")
                pair_rows.append(
                    {
                        "pair_type": "between_class",
                        "cell": cell,
                        "gene_id": gene_id,
                        "gene_symbol": a.get("gene_symbol", ""),
                        "class_a": ca,
                        "class_b": cb,
                        "compound_a": a.compound_id,
                        "compound_b": b.compound_id,
                        "selected_jaccard": selected["jaccard"],
                        "random_jaccard": random["jaccard"],
                        "selected_overlap_coeff": selected["overlap_coeff"],
                        "random_overlap_coeff": random["overlap_coeff"],
                        "selected_center_distance": selected["center_distance"],
                        "random_center_distance": random["center_distance"],
                    }
                )
                if len(pair_rows) >= max_pair_rows:
                    break
            if len(pair_rows) >= max_pair_rows:
                break
        if len(pair_rows) >= max_pair_rows:
            break

    pairs = pd.DataFrame(pair_rows)
    if pairs.empty:
        return {"status": "skipped", "reason": "no pairwise comparisons after same-cell/same-gene control"}
    pairs["selected_minus_random_jaccard"] = pairs["selected_jaccard"] - pairs["random_jaccard"]
    pairs.to_csv(out_dir / "drug_class_pairwise_region_similarity_sample.csv", index=False)

    summary = (
        pairs.groupby("pair_type")
        .agg(
            n_pairs=("selected_jaccard", "count"),
            selected_jaccard_mean=("selected_jaccard", "mean"),
            selected_jaccard_std=("selected_jaccard", "std"),
            random_jaccard_mean=("random_jaccard", "mean"),
            selected_overlap_coeff_mean=("selected_overlap_coeff", "mean"),
            random_overlap_coeff_mean=("random_overlap_coeff", "mean"),
            selected_center_distance_mean=("selected_center_distance", "mean"),
            random_center_distance_mean=("random_center_distance", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "drug_class_consistency_summary.csv", index=False)

    stats_report = compute_consistency_stats(pairs, rng)
    with open(out_dir / "drug_class_consistency_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_report, f, indent=2, ensure_ascii=False)

    class_summary = (
        pairs[pairs["pair_type"].eq("within_class")]
        .groupby("class_a")
        .agg(
            n_pairs=("selected_jaccard", "count"),
            selected_jaccard_mean=("selected_jaccard", "mean"),
            random_jaccard_mean=("random_jaccard", "mean"),
            selected_center_distance_mean=("selected_center_distance", "mean"),
        )
        .reset_index()
        .sort_values(["n_pairs", "selected_jaccard_mean"], ascending=[False, False])
    )
    class_summary.to_csv(out_dir / "drug_class_within_class_summary.csv", index=False)
    focus_patterns = [
        "JAK",
        "HDAC",
        "MEK",
        "P38 MAPK",
        "MAP kinase",
        "EGFR",
        "FGFR",
        "FLT3",
        "VEGFR",
        "CDK",
        "RAF",
        "Topoisomerase",
    ]
    focus_rows = []
    for pat in focus_patterns:
        hit = class_summary[class_summary["class_a"].astype(str).str.contains(pat, case=False, regex=False)].copy()
        if hit.empty:
            continue
        hit.insert(0, "focus_family", pat)
        hit["selected_minus_random_jaccard"] = hit["selected_jaccard_mean"] - hit["random_jaccard_mean"]
        focus_rows.append(hit)
    if focus_rows:
        pd.concat(focus_rows, ignore_index=True).to_csv(out_dir / "focused_mechanism_family_summary.csv", index=False)

    if plt is not None:
        plot_drug_class_consistency(pairs, out_dir)

    return {
        "status": "completed",
        "events_with_moa_expanded": int(len(expanded)),
        "usable_classes": int(len(usable_classes)),
        "pair_rows": int(len(pairs)),
        "within_pairs": int((pairs["pair_type"] == "within_class").sum()),
        "between_pairs": int((pairs["pair_type"] == "between_class").sum()),
        **stats_report,
    }


def compute_consistency_stats(pairs: pd.DataFrame, rng: np.random.Generator) -> dict:
    out = {}
    within = pairs[pairs["pair_type"].eq("within_class")]["selected_jaccard"].dropna().to_numpy()
    between = pairs[pairs["pair_type"].eq("between_class")]["selected_jaccard"].dropna().to_numpy()
    within_random = pairs[pairs["pair_type"].eq("within_class")]["random_jaccard"].dropna().to_numpy()
    out["within_selected_jaccard_mean"] = float(np.mean(within)) if len(within) else None
    out["between_selected_jaccard_mean"] = float(np.mean(between)) if len(between) else None
    out["within_random_jaccard_mean"] = float(np.mean(within_random)) if len(within_random) else None
    out["within_minus_between_selected_jaccard"] = (
        float(np.mean(within) - np.mean(between)) if len(within) and len(between) else None
    )
    out["within_selected_minus_random_jaccard"] = (
        float(np.mean(within) - np.mean(within_random)) if len(within) and len(within_random) else None
    )
    if stats is not None and len(within) > 1 and len(between) > 1:
        out["mannwhitney_within_vs_between_p"] = float(stats.mannwhitneyu(within, between, alternative="greater").pvalue)
    if stats is not None and len(within) > 1 and len(within_random) > 1:
        out["mannwhitney_within_selected_vs_random_p"] = float(
            stats.mannwhitneyu(within, within_random, alternative="greater").pvalue
        )
    return out


def plot_drug_class_consistency(pairs: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_df = pairs.copy()
    if len(plot_df) > 50000:
        plot_df = plot_df.sample(n=50000, random_state=7)
    data = [
        plot_df[plot_df["pair_type"].eq("within_class")]["selected_jaccard"].dropna().to_numpy(),
        plot_df[plot_df["pair_type"].eq("between_class")]["selected_jaccard"].dropna().to_numpy(),
        plot_df[plot_df["pair_type"].eq("within_class")]["random_jaccard"].dropna().to_numpy(),
    ]
    labels = ["within class\nselected", "between class\nselected", "within class\nrandom"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("Transcript-region Jaccard")
    ax.set_title("Drug-class consistency of selected transcript regions")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_drug_class_region_jaccard.png", dpi=220)
    fig.savefig(fig_dir / "fig02_drug_class_region_jaccard.pdf")
    plt.close(fig)


def write_readme(out_dir: Path, report: dict) -> None:
    lines = [
        "# CDS/domain and drug-class transcript-region analysis",
        "",
        "This directory is generated by:",
        "",
        "```bash",
        "python main_model_exp15_01/scripts/analyze_cds_domain_and_drug_class_regions.py",
        "```",
        "",
        "Interpretation boundary:",
        "",
        "```text",
        "The current gene input is mRNA/cDNA-like sequence. These analyses evaluate transcript-region context, not promoter TF-binding or enhancer mechanisms.",
        "```",
        "",
        "Key outputs:",
        "",
        "```text",
        "selected_region_events_moa_annotated.csv",
        "priority_gene_panel_status.csv",
        "priority_gene_selected_events.csv",
        "cds_domain_annotation_template.csv",
        "drug_class_counts.csv",
        "drug_class_pairwise_region_similarity_sample.csv",
        "drug_class_consistency_summary.csv",
        "drug_class_consistency_stats.json",
        "drug_class_consistency_tiers/",
        "```",
        "",
        "CDS/domain analysis status:",
        "",
        "```json",
        json.dumps(report.get("domain_overlap", {}), indent=2, ensure_ascii=False),
        "```",
        "",
        "Drug-class consistency status:",
        "",
        "```json",
        json.dumps(report.get("drug_class_consistency", {}), indent=2, ensure_ascii=False),
        "```",
        "",
        "Drug-class consistency tier status:",
        "",
        "```json",
        json.dumps(report.get("drug_class_consistency_tiers", {}), indent=2, ensure_ascii=False),
        "```",
        "",
        "Critical caveat for the requested target genes:",
        "",
        "```text",
        "JAK1, JAK2, MAPK1, MAPK3, HDAC1, and ATF3 are not in the current 978-gene model universe. They can appear as drug targets in compound annotations, but the current model has no selected transcript regions for them. HDAC6 and PSME1 are present.",
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--explain_root", type=Path, default=DEFAULT_EXPLAIN_ROOT)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gene_info", type=Path, default=DEFAULT_GENE_INFO)
    ap.add_argument("--compound_info", type=Path, default=DEFAULT_COMPOUND_INFO)
    ap.add_argument("--domain_annotation_csv", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min_compounds_per_class", type=int, default=5)
    ap.add_argument("--min_events_per_class", type=int, default=200)
    ap.add_argument("--max_events_per_cell_gene_class", type=int, default=40)
    ap.add_argument("--max_pair_rows", type=int, default=200000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    gene_info = load_gene_info(args.gene_info)
    compound_info = load_compound_info(args.compound_info)
    events = collect_selected_region_events(args.explain_root, gene_info, compound_info)
    if events.empty:
        raise SystemExit(f"No selected-region events found under {args.explain_root}")

    counts = {
        "all_events": int(len(events)),
        "unique_cells": int(events["cell"].nunique()),
        "unique_folds": int(events[["cell", "fold"]].drop_duplicates().shape[0]),
        "unique_compounds": int(events["compound_id"].nunique()),
        "unique_genes": int(events["gene_id"].nunique()),
        "events_with_moa": int(events["compound_moa"].fillna("").astype(str).str.len().gt(0).sum()),
    }

    moa_events = events[events["compound_moa"].fillna("").astype(str).str.len() > 0].copy()
    moa_events.to_csv(args.out_dir / "selected_region_events_moa_annotated.csv", index=False)

    status = build_priority_gene_status(gene_info, events)
    # Add high-confidence candidate counts from the existing final validation table when available.
    final_candidates = args.explain_root / "final_validation" / "final_validation_candidates.csv"
    if final_candidates.exists():
        cand = pd.read_csv(final_candidates)
        cand["gene_id"] = cand["gene_id"].astype(str)
        cnt = cand.groupby("gene_id").size().to_dict()
        status["high_confidence_candidate_count"] = status["gene_id"].astype(str).map(cnt).fillna(0).astype(int)
    status.to_csv(args.out_dir / "priority_gene_panel_status.csv", index=False)

    present_gene_ids = set(status.loc[status["in_current_978_landmark_genes"], "gene_id"].astype(str))
    panel_events = events[events["gene_id"].astype(str).isin(present_gene_ids)].copy()
    panel_events.to_csv(args.out_dir / "priority_gene_selected_events.csv", index=False)

    template_path = write_domain_annotation_template(args.out_dir, status)

    report = {
        "input_counts": counts,
        "domain_annotation_template": str(template_path),
    }
    if args.domain_annotation_csv and args.domain_annotation_csv.exists():
        report["domain_overlap"] = compute_domain_overlap(events, args.domain_annotation_csv, args.out_dir, rng)
    else:
        report["domain_overlap"] = {
            "status": "skipped",
            "reason": "No --domain_annotation_csv provided. Fill cds_domain_annotation_template.csv from RefSeq/UniProt/Pfam first.",
        }

    report["drug_class_consistency"] = analyze_drug_class_consistency(
        events,
        args.out_dir,
        rng,
        min_compounds_per_class=args.min_compounds_per_class,
        min_events_per_class=args.min_events_per_class,
        max_events_per_cell_gene_class=args.max_events_per_cell_gene_class,
        max_pair_rows=args.max_pair_rows,
    )

    tier_specs = {
        "all": pd.Series(True, index=events.index),
        "faithful_margin_gt0_drop_ge1": (events["gene_margin"] > 0) & (events["gene_selected_abs_drop"] >= 1.0),
        "high_margin_ge0p5_drop_ge1": (events["gene_margin"] >= 0.5) & (events["gene_selected_abs_drop"] >= 1.0),
        "strict_margin_ge1_drop_ge2": (events["gene_margin"] >= 1.0) & (events["gene_selected_abs_drop"] >= 2.0),
    }
    tier_reports = {}
    tier_rows = []
    tier_root = args.out_dir / "drug_class_consistency_tiers"
    tier_root.mkdir(parents=True, exist_ok=True)
    for tier, mask in tier_specs.items():
        tier_events = events[mask].copy()
        tier_out = tier_root / tier
        tier_out.mkdir(parents=True, exist_ok=True)
        rep = analyze_drug_class_consistency(
            tier_events,
            tier_out,
            np.random.default_rng(args.seed),
            min_compounds_per_class=args.min_compounds_per_class,
            min_events_per_class=max(100, args.min_events_per_class // 2),
            max_events_per_cell_gene_class=min(args.max_events_per_cell_gene_class, 30),
            max_pair_rows=min(args.max_pair_rows, 60000),
        )
        tier_reports[tier] = rep
        tier_rows.append({"tier": tier, "input_events": int(len(tier_events)), **rep})
    report["drug_class_consistency_tiers"] = tier_reports
    pd.DataFrame(tier_rows).to_csv(tier_root / "tier_summary.csv", index=False)

    with open(args.out_dir / "analysis_run_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    write_readme(args.out_dir, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
