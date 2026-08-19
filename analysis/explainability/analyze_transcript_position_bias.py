#!/usr/bin/env python3
"""Analyze transcript-position bias in corrected gene-region explanations.

The model sees the first gene_max_len nt of each mRNA/cDNA-like transcript.
This script asks whether selected transcript windows are enriched toward the
5-prime/model-input start relative to the matched random windows already used
in the perturbation faithfulness files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats
except Exception:  # pragma: no cover - scipy is expected in the project env
    stats = None


EXPLAIN_DIR = Path("main_model_exp15_01/cv5_explain")
OUT_DIR = EXPLAIN_DIR / "transcript_position_bias"
GENE_INFO = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_info.csv")
CDS_ANNOT = EXPLAIN_DIR / "cds_domain_drug_class_analysis" / "cds_uniprot_domain_annotations_validated.csv"
CELLS = ["A375", "A549", "HT29", "MCF7"]
N_FOLDS = 5
GENE_MAX_LEN = 2000


def load_events() -> pd.DataFrame:
    dfs = []
    for cell in CELLS:
        for fold in range(N_FOLDS):
            path = EXPLAIN_DIR / cell / f"fold{fold}" / "outputs" / "val_mask_faithfulness.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df["cell"] = cell
            df["fold"] = fold
            dfs.append(df)
    if not dfs:
        raise FileNotFoundError("No val_mask_faithfulness.csv files found")

    events = pd.concat(dfs, ignore_index=True)
    gene = pd.read_csv(GENE_INFO)[["gene_id", "gene_symbol", "sequence_length"]]
    gene["gene_id"] = gene["gene_id"].astype(str)
    events["gene_id"] = events["gene_id"].astype(str)
    events = events.merge(gene, on="gene_id", how="left")

    events["visible_len"] = events["sequence_length"].clip(upper=GENE_MAX_LEN)
    events["selected_len"] = events["selected_gene_end"] - events["selected_gene_start"]
    events["random_len"] = events["random_gene_end"] - events["random_gene_start"]
    events["selected_center"] = (events["selected_gene_start"] + events["selected_gene_end"]) / 2.0
    events["random_center"] = (events["random_gene_start"] + events["random_gene_end"]) / 2.0
    events["selected_mid_norm"] = events["selected_center"] / events["visible_len"]
    events["random_mid_norm"] = events["random_center"] / events["visible_len"]
    events["selected_start_norm"] = events["selected_gene_start"] / events["visible_len"]
    events["random_start_norm"] = events["random_gene_start"] / events["visible_len"]
    events["selected_first1000_overlap"] = (
        np.minimum(events["selected_gene_end"], 1000) - np.minimum(events["selected_gene_start"], 1000)
    ).clip(lower=0) / events["selected_len"].replace(0, np.nan)
    events["random_first1000_overlap"] = (
        np.minimum(events["random_gene_end"], 1000) - np.minimum(events["random_gene_start"], 1000)
    ).clip(lower=0) / events["random_len"].replace(0, np.nan)
    events["selected_center_first1000"] = events["selected_center"] < 1000
    events["random_center_first1000"] = events["random_center"] < 1000
    events["selected_start_first1000"] = events["selected_gene_start"] < 1000
    events["random_start_first1000"] = events["random_gene_start"] < 1000
    events["gene_faith_margin"] = events["gene_selected_abs_drop"] - events["gene_random_abs_drop"]

    bins = [0, 1000, 2000, np.inf]
    labels = ["len_le_1000", "len_1001_2000", "len_gt_2000"]
    events["gene_length_bin"] = pd.cut(events["sequence_length"], bins=bins, labels=labels, right=True)
    return events


def summarize_group(df: pd.DataFrame, label: str) -> dict:
    if df.empty:
        return {"filter": label, "n": 0}
    center_diff = df["selected_mid_norm"] - df["random_mid_norm"]
    first1000_diff = df["selected_center_first1000"].astype(float) - df["random_center_first1000"].astype(float)
    overlap_diff = df["selected_first1000_overlap"] - df["random_first1000_overlap"]

    out = {
        "filter": label,
        "n": len(df),
        "selected_start_mean": df["selected_gene_start"].mean(),
        "random_start_mean": df["random_gene_start"].mean(),
        "selected_center_mean": df["selected_center"].mean(),
        "random_center_mean": df["random_center"].mean(),
        "selected_mid_norm_mean": df["selected_mid_norm"].mean(),
        "random_mid_norm_mean": df["random_mid_norm"].mean(),
        "selected_minus_random_mid_norm": center_diff.mean(),
        "selected_center_first1000_frac": df["selected_center_first1000"].mean(),
        "random_center_first1000_frac": df["random_center_first1000"].mean(),
        "selected_minus_random_center_first1000_frac": first1000_diff.mean(),
        "selected_start_first1000_frac": df["selected_start_first1000"].mean(),
        "random_start_first1000_frac": df["random_start_first1000"].mean(),
        "selected_first1000_overlap_mean": df["selected_first1000_overlap"].mean(),
        "random_first1000_overlap_mean": df["random_first1000_overlap"].mean(),
        "selected_minus_random_first1000_overlap": overlap_diff.mean(),
        "gene_selected_abs_drop_mean": df["gene_selected_abs_drop"].mean(),
        "gene_random_abs_drop_mean": df["gene_random_abs_drop"].mean(),
        "gene_faith_margin_mean": df["gene_faith_margin"].mean(),
    }
    if stats is not None and len(df) > 1:
        out["wilcoxon_mid_norm_p_selected_lt_random"] = float(
            stats.wilcoxon(center_diff, alternative="less").pvalue
        )
        out["wilcoxon_first1000_overlap_p_selected_gt_random"] = float(
            stats.wilcoxon(overlap_diff, alternative="greater").pvalue
        )
    return out


def build_summaries(events: pd.DataFrame) -> None:
    filters = {
        "all_events": events,
        "gene_faithful_selected_gt_random": events[events["gene_faith_margin"] > 0],
        "gene_high_margin_ge0p5": events[events["gene_faith_margin"] >= 0.5],
        "gene_drop_ge1": events[events["gene_selected_abs_drop"] >= 1.0],
        "gene_high_margin_ge0p5_drop_ge1": events[
            (events["gene_faith_margin"] >= 0.5) & (events["gene_selected_abs_drop"] >= 1.0)
        ],
        "long_genes_gt2000_only": events[events["sequence_length"] > 2000],
    }
    summary = pd.DataFrame([summarize_group(df, label) for label, df in filters.items()])
    summary.to_csv(OUT_DIR / "transcript_position_bias_summary.csv", index=False)

    rows = []
    for filt, df in filters.items():
        for (cell, length_bin), g in df.groupby(["cell", "gene_length_bin"], observed=True):
            row = summarize_group(g, f"{filt}|{cell}|{length_bin}")
            row["base_filter"] = filt
            row["cell"] = cell
            row["gene_length_bin"] = str(length_bin)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / "transcript_position_bias_by_cell_length.csv", index=False)

    bin_edges = np.arange(0, GENE_MAX_LEN + 250, 250)
    hist_rows = []
    for filt, df in filters.items():
        sel_counts, _ = np.histogram(df["selected_gene_start"].clip(0, GENE_MAX_LEN), bins=bin_edges)
        rnd_counts, _ = np.histogram(df["random_gene_start"].clip(0, GENE_MAX_LEN), bins=bin_edges)
        for i in range(len(bin_edges) - 1):
            hist_rows.append({
                "filter": filt,
                "bin_start": int(bin_edges[i]),
                "bin_end": int(bin_edges[i + 1]),
                "selected_count": int(sel_counts[i]),
                "random_count": int(rnd_counts[i]),
                "selected_frac": sel_counts[i] / max(sel_counts.sum(), 1),
                "random_frac": rnd_counts[i] / max(rnd_counts.sum(), 1),
            })
    pd.DataFrame(hist_rows).to_csv(OUT_DIR / "transcript_position_start_bin_counts_250nt.csv", index=False)


def build_cds_limited(events: pd.DataFrame) -> None:
    if not CDS_ANNOT.exists():
        return
    cds = pd.read_csv(CDS_ANNOT)
    if cds.empty:
        return
    cds_core = (
        cds[["gene_id", "gene_symbol", "cds_start_nt", "cds_end_nt"]]
        .drop_duplicates()
        .copy()
    )
    cds_core["gene_id"] = cds_core["gene_id"].astype(str)
    sub = events.merge(cds_core, on=["gene_id", "gene_symbol"], how="inner")
    if sub.empty:
        return
    sub["selected_overlaps_cds_start_250nt"] = (
        (sub["selected_gene_start"] <= sub["cds_start_nt"] + 250)
        & (sub["selected_gene_end"] >= sub["cds_start_nt"])
    )
    sub["random_overlaps_cds_start_250nt"] = (
        (sub["random_gene_start"] <= sub["cds_start_nt"] + 250)
        & (sub["random_gene_end"] >= sub["cds_start_nt"])
    )
    rows = []
    for gene_symbol, g in sub.groupby("gene_symbol"):
        rows.append({
            "gene_symbol": gene_symbol,
            "n_events": len(g),
            "cds_start_nt": int(g["cds_start_nt"].iloc[0]),
            "cds_end_nt": int(g["cds_end_nt"].iloc[0]),
            "selected_overlaps_cds_start_250nt_frac": g["selected_overlaps_cds_start_250nt"].mean(),
            "random_overlaps_cds_start_250nt_frac": g["random_overlaps_cds_start_250nt"].mean(),
            "selected_minus_random_cds_start_overlap": (
                g["selected_overlaps_cds_start_250nt"].astype(float)
                - g["random_overlaps_cds_start_250nt"].astype(float)
            ).mean(),
            "selected_mid_norm_mean": g["selected_mid_norm"].mean(),
            "random_mid_norm_mean": g["random_mid_norm"].mean(),
            "gene_faith_margin_mean": g["gene_faith_margin"].mean(),
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "cds_start_limited_summary_hdac6_psme1.csv", index=False)


def plot_figures(events: pd.DataFrame) -> None:
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    high = events[(events["gene_faith_margin"] >= 0.5) & (events["gene_selected_abs_drop"] >= 1.0)]
    bins = np.arange(0, GENE_MAX_LEN + 100, 100)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(events["selected_gene_start"], bins=bins, density=True, alpha=0.55, label="Selected", color="#2F6FAD")
    ax.hist(events["random_gene_start"], bins=bins, density=True, alpha=0.45, label="Matched random", color="#C44E52")
    ax.axvline(1000, color="#333333", lw=1, ls="--")
    ax.set_xlabel("Window start in model-visible transcript input (nt)")
    ax.set_ylabel("Density")
    ax.set_title("Selected vs matched-random transcript window starts")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_position_start_distribution_all.png", dpi=180)
    fig.savefig(fig_dir / "fig_position_start_distribution_all.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(high["selected_gene_start"], bins=bins, density=True, alpha=0.55, label="Selected", color="#2F6FAD")
    ax.hist(high["random_gene_start"], bins=bins, density=True, alpha=0.45, label="Matched random", color="#C44E52")
    ax.axvline(1000, color="#333333", lw=1, ls="--")
    ax.set_xlabel("Window start in model-visible transcript input (nt)")
    ax.set_ylabel("Density")
    ax.set_title("High-faithfulness events: selected vs random starts")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_position_start_distribution_high_faithfulness.png", dpi=180)
    fig.savefig(fig_dir / "fig_position_start_distribution_high_faithfulness.pdf")
    plt.close(fig)

    by = pd.read_csv(OUT_DIR / "transcript_position_bias_by_cell_length.csv")
    plot_df = by[by["base_filter"].eq("all_events")].copy()
    plot_df = plot_df[plot_df["gene_length_bin"].isin(["len_le_1000", "len_1001_2000", "len_gt_2000"])]
    order = ["len_le_1000", "len_1001_2000", "len_gt_2000"]
    agg = plot_df.groupby("gene_length_bin", observed=True)[
        ["selected_center_first1000_frac", "random_center_first1000_frac"]
    ].mean().reindex(order)

    x = np.arange(len(agg))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, agg["selected_center_first1000_frac"], width, label="Selected", color="#2F6FAD")
    ax.bar(x + width / 2, agg["random_center_first1000_frac"], width, label="Matched random", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(["<=1000 nt", "1001-2000 nt", ">2000 nt"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction with window center < 1000 nt")
    ax.set_title("5-prime/input-start bias by full transcript length")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_first1000_center_fraction_by_gene_length.png", dpi=180)
    fig.savefig(fig_dir / "fig_first1000_center_fraction_by_gene_length.pdf")
    plt.close(fig)


def write_readme(summary: pd.DataFrame) -> None:
    all_row = summary[summary["filter"].eq("all_events")].iloc[0].to_dict()
    high_row = summary[summary["filter"].eq("gene_high_margin_ge0p5_drop_ge1")].iloc[0].to_dict()
    doc = {
        "n_events_all": int(all_row["n"]),
        "all_selected_center_first1000_frac": float(all_row["selected_center_first1000_frac"]),
        "all_random_center_first1000_frac": float(all_row["random_center_first1000_frac"]),
        "all_selected_minus_random_first1000_overlap": float(all_row["selected_minus_random_first1000_overlap"]),
        "high_faithfulness_n": int(high_row["n"]),
        "high_selected_center_first1000_frac": float(high_row["selected_center_first1000_frac"]),
        "high_random_center_first1000_frac": float(high_row["random_center_first1000_frac"]),
        "high_selected_minus_random_first1000_overlap": float(high_row["selected_minus_random_first1000_overlap"]),
        "interpretation": (
            "Selected transcript windows show a measurable enrichment toward the 5-prime/model-input "
            "start relative to matched random windows. This is a model-visible transcript-region "
            "bias, not promoter or TF-motif discovery."
        ),
    }
    (OUT_DIR / "position_bias_key_results.json").write_text(json.dumps(doc, indent=2) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    events = load_events()
    event_cols = [
        "cell", "fold", "dataset_index", "compound_id", "gene_id", "gene_symbol",
        "sequence_length", "visible_len", "label", "selected_gene_start", "selected_gene_end",
        "random_gene_start", "random_gene_end", "selected_mid_norm", "random_mid_norm",
        "selected_first1000_overlap", "random_first1000_overlap",
        "selected_center_first1000", "random_center_first1000",
        "gene_selected_abs_drop", "gene_random_abs_drop", "gene_faith_margin",
        "selected_gene_slot", "selected_gene_rank", "selected_weight",
    ]
    events[event_cols].to_csv(OUT_DIR / "transcript_position_events_minimal.csv", index=False)
    build_summaries(events)
    build_cds_limited(events)
    plot_figures(events)
    summary = pd.read_csv(OUT_DIR / "transcript_position_bias_summary.csv")
    write_readme(summary)
    print(f"wrote transcript position bias analysis to {OUT_DIR}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
