#!/usr/bin/env python3
"""Cross-cell self-consistency analysis for gene transcript region selection.

For each (compound_id, gene_id) pair appearing in ≥ 2 cell lines' validation sets,
compute pairwise Jaccard of selected transcript windows across cells.

Compare three groups:
  self     : same drug × same gene, different cells  (this script)
  within   : same drug class × same gene, different drugs (from existing analysis)
  random   : matched random windows (from existing analysis)

Expected order if drug-conditioned routing is robust: self > within > random
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import mannwhitneyu

DEFAULT_EXPLAIN_DIR = Path("main_model_exp15_01/cv5_explain")
DEFAULT_OUT_DIR = Path("main_model_exp15_01/cv5_explain/cross_cell_robustness")
DEFAULT_COMPOUND_INFO = Path("/home/data/jiangyun/data/lincs2020/all_data/compoundinfo_beta.txt")
DEFAULT_GENE_INFO = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/gene_data/gene_info.csv")

CELLS = ["A375", "A549", "HT29", "MCF7"]
N_FOLDS = 5


def interval_jaccard(s1: float, e1: float, s2: float, e2: float) -> float:
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


def load_all_predictions(explain_dir: Path) -> pd.DataFrame:
    dfs = []
    for cell in CELLS:
        for fold in range(N_FOLDS):
            p = explain_dir / cell / f"fold{fold}" / "outputs" / "val_predictions.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df["cell"] = cell
            df["fold"] = fold
            dfs.append(df)
    if not dfs:
        raise FileNotFoundError(f"No val_predictions.csv found under {explain_dir}")
    return pd.concat(dfs, ignore_index=True)


def load_faithfulness(explain_dir: Path) -> pd.DataFrame:
    dfs = []
    for cell in CELLS:
        for fold in range(N_FOLDS):
            p = explain_dir / cell / f"fold{fold}" / "outputs" / "val_mask_faithfulness.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df["cell"] = cell
            df["fold"] = fold
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def compute_self_consistency(
    pred: pd.DataFrame,
    faith: pd.DataFrame,
    min_cells: int = 2,
    faithfulness_min: float = 0.0,
) -> pd.DataFrame:
    # Merge faithfulness into pred on (cell, fold, dataset_index)
    faith_sub = faith[["cell", "fold", "dataset_index",
                        "selected_gene_start", "selected_gene_end",
                        "selected_gene_causal_score"]].copy()
    merged = pred.merge(faith_sub, on=["cell", "fold", "dataset_index"], how="inner")

    if faithfulness_min > 0:
        merged = merged[merged["selected_gene_causal_score"] >= faithfulness_min]

    rows = []
    for (cid, gid), grp in merged.groupby(["compound_id", "gene_id"]):
        cells_present = grp["cell"].unique()
        if len(cells_present) < min_cells:
            continue
        # one selected window per (cell, fold) occurrence - take the one with highest causal_score
        best = grp.loc[grp.groupby("cell")["selected_gene_causal_score"].idxmax()]
        windows = best[["cell", "selected_gene_start", "selected_gene_end"]].values.tolist()
        jaccards = []
        for (c1, s1, e1), (c2, s2, e2) in combinations(windows, 2):
            if c1 == c2:
                continue  # skip same cell (should not happen after groupby best)
            jaccards.append(interval_jaccard(s1, e1, s2, e2))
        if not jaccards:
            continue
        rows.append({
            "compound_id": cid,
            "gene_id": gid,
            "n_cells": len(cells_present),
            "mean_self_jaccard": float(np.mean(jaccards)),
            "median_self_jaccard": float(np.median(jaccards)),
            "n_pairs": len(jaccards),
            "mean_causal_score": float(best["selected_gene_causal_score"].mean()),
        })
    return pd.DataFrame(rows)


def make_figure(
    self_df: pd.DataFrame,
    within_jaccard: float,
    random_jaccard: float,
    out_dir: Path,
    suffix: str = "",
) -> None:
    self_vals = self_df["mean_self_jaccard"].values

    # Stats
    stat_w, p_w = mannwhitneyu(self_vals, np.full(len(self_vals), within_jaccard),
                                alternative="greater")
    stat_r, p_r = mannwhitneyu(self_vals, np.full(len(self_vals), random_jaccard),
                                alternative="greater")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})

    # Left: boxplot comparison
    ax = axes[0]
    colors = ["#2166AC", "#4DAC26", "#D6604D"]
    data = [self_vals, np.full(500, within_jaccard), np.full(500, random_jaccard)]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops={"color": "black", "linewidth": 2})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([
        f"Self-consistency\n(cross-cell, n={len(self_vals)})",
        f"Within-class\n(reference: {within_jaccard:.3f})",
        f"Random baseline\n(reference: {random_jaccard:.3f})",
    ], fontsize=8.5)
    ax.set_ylabel("Jaccard similarity of selected transcript window", fontsize=9)
    ax.set_title("Cross-cell robustness of transcript region selection", fontsize=9.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Annotate means
    for xi, vals in [(1, self_vals), (2, [within_jaccard]), (3, [random_jaccard])]:
        ax.text(xi, np.mean(vals) + 0.01, f"μ={np.mean(vals):.3f}",
                ha="center", fontsize=8, fontweight="bold")

    # p-value annotations
    ax.text(0.02, 0.98, f"self vs random: p={p_r:.3e}\nself vs within-class: p={p_w:.3e}",
            transform=ax.transAxes, fontsize=7.5, va="top", style="italic", color="#333333")

    # Right: histogram of self-consistency values
    ax2 = axes[1]
    ax2.hist(self_vals, bins=30, color="#2166AC", alpha=0.8, edgecolor="white")
    ax2.axvline(np.mean(self_vals), color="#2166AC", linestyle="--", linewidth=1.5,
                label=f"self mean={np.mean(self_vals):.3f}")
    ax2.axvline(within_jaccard, color="#4DAC26", linestyle="--", linewidth=1.5,
                label=f"within-class={within_jaccard:.3f}")
    ax2.axvline(random_jaccard, color="#D6604D", linestyle="--", linewidth=1.5,
                label=f"random={random_jaccard:.3f}")
    ax2.set_xlabel("Mean cross-cell Jaccard per drug-gene pair", fontsize=9)
    ax2.set_ylabel("Count", fontsize=9)
    ax2.set_title("Distribution of self-consistency", fontsize=9.5)
    ax2.legend(fontsize=7.5)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = out_dir / f"fig_cross_cell_robustness{suffix}.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"saved {path}")
    plt.close(fig)

    # Stats summary
    stats = {
        "n_drug_gene_pairs": int(len(self_df)),
        "self_mean_jaccard": float(np.mean(self_vals)),
        "self_median_jaccard": float(np.median(self_vals)),
        "within_class_reference": float(within_jaccard),
        "random_reference": float(random_jaccard),
        "self_minus_random": float(np.mean(self_vals) - random_jaccard),
        "self_minus_within_class": float(np.mean(self_vals) - within_jaccard),
        "mannwhitney_self_vs_random_p": float(p_r),
        "mannwhitney_self_vs_within_p": float(p_w),
        "suffix": suffix,
    }
    with open(out_dir / f"cross_cell_robustness_stats{suffix}.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--explain_dir", type=Path, default=DEFAULT_EXPLAIN_DIR)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--compound_info", type=Path, default=DEFAULT_COMPOUND_INFO)
    ap.add_argument("--gene_info", type=Path, default=DEFAULT_GENE_INFO)
    ap.add_argument("--min_cells", type=int, default=2)
    ap.add_argument("--faithfulness_min", type=float, default=0.0,
                    help="Minimum selected_gene_causal_score to include event")
    # Reference values from existing drug-class-consistency analysis (high-faithfulness tier)
    ap.add_argument("--within_jaccard_ref", type=float, default=0.3225,
                    help="Within-class selected Jaccard from drug class consistency (high tier)")
    ap.add_argument("--random_jaccard_ref", type=float, default=0.2623,
                    help="Random Jaccard from drug class consistency (high tier)")
    args = ap.parse_args()

    print("Loading predictions...")
    pred = load_all_predictions(args.explain_dir)
    print(f"  {len(pred)} events across cells/folds")

    print("Loading faithfulness...")
    faith = load_faithfulness(args.explain_dir)
    print(f"  {len(faith)} faithfulness records")

    # Load compound names for output table
    cpd_info = pd.read_csv(args.compound_info, sep="\t")[["pert_id", "cmap_name", "moa"]]
    cpd_info = cpd_info.rename(columns={"pert_id": "compound_id"})
    gene_info = pd.read_csv(args.gene_info)[["gene_id", "gene_symbol"]]
    gene_info["gene_id"] = gene_info["gene_id"].astype(str)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for faith_min, suffix in [(0.0, "_all"), (0.5, "_faith0p5"), (1.0, "_faith1p0")]:
        print(f"\n=== faithfulness_min={faith_min} ===")
        self_df = compute_self_consistency(pred, faith, min_cells=args.min_cells,
                                           faithfulness_min=faith_min)
        if len(self_df) == 0:
            print("  No pairs found, skipping")
            continue

        # Annotate with names
        self_df["gene_id"] = self_df["gene_id"].astype(str)
        self_df = self_df.merge(cpd_info, on="compound_id", how="left")
        self_df = self_df.merge(gene_info, on="gene_id", how="left")
        self_df = self_df.sort_values("mean_self_jaccard", ascending=False)
        self_df.to_csv(args.out_dir / f"cross_cell_self_consistency{suffix}.csv", index=False)
        print(f"  {len(self_df)} pairs saved")
        print("Top 10 most self-consistent drug-gene pairs:")
        print(self_df[["compound_id", "cmap_name", "gene_symbol", "n_cells",
                        "mean_self_jaccard", "mean_causal_score", "moa"]].head(10).to_string(index=False))

        make_figure(self_df, args.within_jaccard_ref, args.random_jaccard_ref,
                    args.out_dir, suffix=suffix)


if __name__ == "__main__":
    main()
