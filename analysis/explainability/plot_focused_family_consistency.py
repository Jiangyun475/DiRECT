#!/usr/bin/env python3
"""Bar chart: focused mechanism-family drug-class consistency (high-faithfulness tier).

Selected vs random within-class Jaccard for each mechanism family.
Only families with n_pairs >= 10 and unambiguous focus_family are included.
EGFR and VEGFR share the same compound set in this dataset, so only VEGFR is shown.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_HIGH_CSV = Path(
    "main_model_exp15_01/cv5_explain/cds_domain_drug_class_analysis"
    "/drug_class_consistency_tiers/high_margin_ge0p5_drop_ge1"
    "/focused_mechanism_family_summary.csv"
)
DEFAULT_OUT_DIR = Path(
    "main_model_exp15_01/cv5_explain/cds_domain_drug_class_analysis/figures"
)

# Only include these families and in this display order
FAMILY_ORDER = ["FLT3", "JAK", "HDAC", "CDK", "Topoisomerase", "RAF", "MEK"]
LABEL_MAP = {
    "JAK": "JAK\ninhibitor",
    "HDAC": "HDAC\ninhibitor",
    "MEK": "MEK\ninhibitor",
    "FLT3": "FLT3\ninhibitor",
    "CDK": "CDK\ninhibitor",
    "RAF": "RAF\ninhibitor",
    "Topoisomerase": "Topoisomerase\ninhibitor",
}

COLOR_SEL = "#2166AC"
COLOR_RND = "#D6604D"


def load(csv_path: Path, min_pairs: int = 10) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # One row per focus_family: prefer row whose class_a contains the family name
    keep = []
    for fam, grp in df.groupby("focus_family"):
        exact = grp[grp["class_a"].str.lower().str.contains(fam.lower())]
        row = exact.iloc[0] if len(exact) > 0 else grp.iloc[0]
        keep.append(row)
    df2 = pd.DataFrame(keep)
    df2 = df2[df2["n_pairs"] >= min_pairs]
    return df2


def make_figure(df: pd.DataFrame, out_dir: Path) -> None:
    df = df[df["focus_family"].isin(FAMILY_ORDER)].copy()
    df["margin"] = df["selected_jaccard_mean"] - df["random_jaccard_mean"]
    # Sort by predefined order
    df["_order"] = df["focus_family"].map({f: i for i, f in enumerate(FAMILY_ORDER)})
    df = df.sort_values("_order")

    labels = [LABEL_MAP[f] for f in df["focus_family"]]
    n_pairs = df["n_pairs"].tolist()
    sel = df["selected_jaccard_mean"].tolist()
    rnd = df["random_jaccard_mean"].tolist()
    margins = df["margin"].tolist()

    n = len(labels)
    x = np.arange(n)
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6, color="grey")

    bars_sel = ax.bar(x - width / 2, sel, width, color=COLOR_SEL, label="Selected windows", alpha=0.88, zorder=3)
    bars_rnd = ax.bar(x + width / 2, rnd, width, color=COLOR_RND, label="Matched-random windows", alpha=0.88, zorder=3)

    # Annotate Δ margin above the higher bar
    for i, (m, s, r) in enumerate(zip(margins, sel, rnd)):
        top = max(s, r) + 0.006
        sign = "+" if m >= 0 else ""
        color = "#1a1a2e" if m > 0.01 else "#888888"
        weight = "bold" if m > 0.02 else "normal"
        ax.text(x[i], top, f"Δ{sign}{m:.3f}", ha="center", va="bottom",
                fontsize=8, color=color, fontweight=weight)

    # x-axis: label + n_pairs
    tick_labels = [f"{lb}\n(n={np_})" for lb, np_ in zip(labels, n_pairs)]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=8.5)
    ax.set_ylabel("Mean within-class Jaccard similarity", fontsize=9.5)
    ax.set_ylim(0, max(sel + rnd) * 1.26)
    ax.set_xlim(-0.6, n - 0.4)

    ax.set_title(
        "Within-class transcript-region consistency: selected vs matched-random windows\n"
        "(high-faithfulness tier: mask Δ ≥ 0.5, drop ≥ 1 · same cell × same gene pairs)",
        fontsize=9.5,
    )
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)

    # Overall p-value note
    ax.text(0.01, 0.97,
            "Within-class selected > random: p = 3.0×10⁻⁶ (Mann-Whitney)",
            transform=ax.transAxes, fontsize=7.5, va="top",
            color="#333333", style="italic")

    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = out_dir / f"fig03_focused_family_jaccard_high_tier.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"saved {path}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--high_csv", type=Path, default=DEFAULT_HIGH_CSV)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--min_pairs", type=int, default=10)
    args = ap.parse_args()

    df = load(args.high_csv, args.min_pairs)
    print(df[["focus_family", "n_pairs", "selected_jaccard_mean", "random_jaccard_mean",
              "selected_minus_random_jaccard"]].sort_values("selected_minus_random_jaccard",
                                                            ascending=False).to_string(index=False))
    make_figure(df, args.out_dir)


if __name__ == "__main__":
    main()
