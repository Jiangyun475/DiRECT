#!/usr/bin/env python3
"""Plot Figure 2: chemical cold-start performance comparison.

Inputs:
  main_model_exp15_01/fair_baselines/FAIR_ALL_RESULTS_LONG.csv

Outputs:
  main_model_exp15_01/nmi_v3_figures/figure2_performance.png
  main_model_exp15_01/nmi_v3_figures/figure2_performance.pdf
  main_model_exp15_01/nmi_v3_figures/figure2_performance_summary.csv
  main_model_exp15_01/nmi_v3_figures/figure2_paired_deltas.csv
  main_model_exp15_01/nmi_v3_figures/FIGURE_README.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_ORDER = [
    "MinimalConcat_drug_only",
    "MinimalConcat_gene_only",
    "ML_rf",
    "DeepCE-cls-direction",
    "MinimalConcat_all",
    "DIRECT_full_cv5_augbest",
]

METHOD_LABELS = {
    "MinimalConcat_drug_only": "Drug-only",
    "MinimalConcat_gene_only": "Gene-only",
    "ML_rf": "Random forest",
    "DeepCE-cls-direction": "DeepCE-direction",
    "MinimalConcat_all": "MinimalConcat",
    "DIRECT_full_cv5_augbest": "DIRECT",
}

CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]
CELL_COLORS = {
    "A375": "#35658A",
    "A549": "#C65A38",
    "HT29": "#6D8E3F",
    "MCF7": "#7B5EA7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="main_model_exp15_01/fair_baselines/FAIR_ALL_RESULTS_LONG.csv",
        help="Long-form fair baseline result CSV.",
    )
    parser.add_argument(
        "--out_dir",
        default="main_model_exp15_01/nmi_v3_figures",
        help="Output directory for figure and source tables.",
    )
    return parser.parse_args()


def clean_results(df: pd.DataFrame) -> pd.DataFrame:
    missing = {"method", "cell", "fold", "auroc"} - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    df = df[df["method"].isin(METHOD_ORDER)].copy()
    df["method_label"] = df["method"].map(METHOD_LABELS)
    df["cell"] = pd.Categorical(df["cell"], CELL_ORDER, ordered=True)
    df["method"] = pd.Categorical(df["method"], METHOD_ORDER, ordered=True)
    df = df.sort_values(["method", "cell", "fold"]).reset_index(drop=True)

    expected = {(m, c, f) for m in METHOD_ORDER for c in CELL_ORDER for f in range(5)}
    observed = {(r.method, str(r.cell), int(r.fold)) for r in df.itertuples()}
    missing_rows = sorted(expected - observed)
    if missing_rows:
        raise ValueError(
            "Figure 2 requires complete 4-cell x 5-fold results for the six main methods. "
            f"Missing rows include: {missing_rows[:10]}"
        )
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["method", "method_label"], observed=True)["auroc"]
        .agg(folds="count", mean="mean", std="std", min="min", max="max")
        .reset_index()
    )
    full_mean = summary.loc[
        summary["method"].astype(str) == "DIRECT_full_cv5_augbest", "mean"
    ].iloc[0]
    summary["delta_vs_full"] = summary["mean"] - full_mean
    return summary.sort_values("method").reset_index(drop=True)


def build_paired_deltas(df: pd.DataFrame) -> pd.DataFrame:
    key = ["cell", "fold"]
    pivot = df.pivot_table(index=key, columns="method", values="auroc", observed=True)
    full = pivot["DIRECT_full_cv5_augbest"]
    out = pd.DataFrame(
        {
            "cell": pivot.index.get_level_values("cell").astype(str).to_list(),
            "fold": pivot.index.get_level_values("fold").astype(int).to_list(),
            "delta_vs_deepce": full - pivot["DeepCE-cls-direction"],
            "delta_vs_minimalconcat": full - pivot["MinimalConcat_all"],
        }
    ).reset_index(drop=True)
    return out.sort_values(["cell", "fold"]).reset_index(drop=True)


def jitter(n: int, width: float = 0.15) -> np.ndarray:
    if n == 1:
        return np.zeros(1)
    return np.linspace(-width, width, n)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E7E1D6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_figure(df: pd.DataFrame, summary: pd.DataFrame, deltas: pd.DataFrame, out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(12.5, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel A: overall method comparison.
    x = np.arange(len(METHOD_ORDER))
    means = summary.set_index("method").loc[METHOD_ORDER, "mean"].to_numpy()
    stds = summary.set_index("method").loc[METHOD_ORDER, "std"].to_numpy()
    bar_colors = ["#CFD3D6"] * (len(METHOD_ORDER) - 1) + ["#8B2F27"]
    ax_a.bar(x, means, yerr=stds, capsize=3, color=bar_colors, edgecolor="#3B3B3B", linewidth=0.6)
    for xi, method in zip(x, METHOD_ORDER):
        sub = df[df["method"].astype(str) == method].copy()
        offsets = []
        colors = []
        yvals = []
        for cell in CELL_ORDER:
            cell_vals = sub[sub["cell"].astype(str) == cell]["auroc"].to_numpy()
            offsets.extend(xi + jitter(len(cell_vals), width=0.11))
            yvals.extend(cell_vals)
            colors.extend([CELL_COLORS[cell]] * len(cell_vals))
        ax_a.scatter(offsets, yvals, s=20, color=colors, edgecolor="white", linewidth=0.35, zorder=3)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=35, ha="right")
    ax_a.set_ylabel("AUROC")
    ax_a.set_ylim(0.50, 0.93)
    ax_a.set_title("A  Baseline comparison")
    style_axes(ax_a)

    # Panel B: per-cell distribution for the full model.
    full = df[df["method"].astype(str) == "DIRECT_full_cv5_augbest"].copy()
    for i, cell in enumerate(CELL_ORDER):
        vals = full[full["cell"].astype(str) == cell]["auroc"].to_numpy()
        ax_b.scatter(i + jitter(len(vals), width=0.08), vals, s=30, color=CELL_COLORS[cell],
                     edgecolor="white", linewidth=0.45, zorder=3)
        mean = vals.mean()
        sd = vals.std(ddof=1)
        ax_b.errorbar(i, mean, yerr=sd, fmt="o", color="#222222", markersize=4,
                      capsize=4, linewidth=1.2, zorder=4)
        ax_b.text(i, mean + 0.010, f"{mean:.3f}", ha="center", va="bottom", fontsize=8)
    ax_b.set_xticks(np.arange(len(CELL_ORDER)))
    ax_b.set_xticklabels(CELL_ORDER)
    ax_b.set_ylabel("AUROC")
    ax_b.set_ylim(0.84, 0.925)
    ax_b.set_title("B  DIRECT by cell line")
    style_axes(ax_b)

    # Panel C: matched fold-level improvements.
    comparisons = [
        ("delta_vs_deepce", "Full - DeepCE"),
        ("delta_vs_minimalconcat", "Full - MinimalConcat"),
    ]
    for i, (col, label) in enumerate(comparisons):
        for j, cell in enumerate(CELL_ORDER):
            vals = deltas[deltas["cell"].astype(str) == cell][col].to_numpy()
            offs = i + jitter(len(vals), width=0.08)
            ax_c.scatter(offs, vals, s=30, color=CELL_COLORS[cell], edgecolor="white",
                         linewidth=0.45, zorder=3, label=cell if i == 0 else None)
        mean = deltas[col].mean()
        sd = deltas[col].std(ddof=1)
        ax_c.errorbar(i, mean, yerr=sd, fmt="o", color="#222222", markersize=4,
                      capsize=4, linewidth=1.2, zorder=4)
        positive = int((deltas[col] > 0).sum())
        ax_c.text(i, mean + 0.006, f"{positive}/20 > 0\nmean {mean:+.3f}",
                  ha="center", va="bottom", fontsize=8)
    ax_c.axhline(0, color="#444444", linestyle="--", linewidth=0.9)
    ax_c.set_xticks(np.arange(len(comparisons)))
    ax_c.set_xticklabels([label for _, label in comparisons], rotation=20, ha="right")
    ax_c.set_ylabel("Delta AUROC")
    ax_c.set_ylim(-0.005, 0.035)
    ax_c.set_title("C  Matched fold improvement")
    style_axes(ax_c)
    ax_c.legend(frameon=False, loc="upper right", title="Cell line", title_fontsize=8)

    fig.suptitle(
        "Figure 2. Chemical cold-start response direction prediction across four cell lines",
        fontsize=12,
        y=1.03,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figure2_performance.png", dpi=400, bbox_inches="tight")
    fig.savefig(out_dir / "figure2_performance.pdf", bbox_inches="tight")
    plt.close(fig)


def write_readme(out_dir: Path, summary: pd.DataFrame, deltas: pd.DataFrame) -> None:
    full = summary[summary["method"].astype(str) == "DIRECT_full_cv5_augbest"].iloc[0]
    deepce = summary[summary["method"].astype(str) == "DeepCE-cls-direction"].iloc[0]
    concat = summary[summary["method"].astype(str) == "MinimalConcat_all"].iloc[0]
    readme = f"""# Figure 2 README

Files:

```text
figure2_performance.png
figure2_performance.pdf
figure2_performance_summary.csv
figure2_paired_deltas.csv
```

Source data:

```text
main_model_exp15_01/fair_baselines/FAIR_ALL_RESULTS_LONG.csv
```

Scientific question:

Does DIRECT improve compound-level chemical cold-start response direction prediction relative to external, internal, traditional ML, and single-modality baselines, and is the improvement consistent across matched cell-line folds?

Panel A:

Bar plot of AUROC across six methods. Bars show mean AUROC across 20 cell-line folds; error bars show standard deviation; overlaid points are individual cell-line folds colored by cell line.

Panel B:

Per-cell AUROC distribution of DIRECT across five chemical-cold folds. Points are folds; black marker and error bar show mean +/- standard deviation.

Panel C:

Matched fold-level AUROC differences for DIRECT relative to DeepCE-cls-direction and MinimalConcat_all. The dashed horizontal line marks no improvement.

Objective results:

```text
DIRECT mean AUROC = {full['mean']:.4f} +/- {full['std']:.4f}
DeepCE-cls-direction mean AUROC = {deepce['mean']:.4f} +/- {deepce['std']:.4f}
MinimalConcat_all mean AUROC = {concat['mean']:.4f} +/- {concat['std']:.4f}
Full - DeepCE mean delta = {deltas['delta_vs_deepce'].mean():+.4f}; positive folds = {(deltas['delta_vs_deepce'] > 0).sum()}/20
Full - MinimalConcat mean delta = {deltas['delta_vs_minimalconcat'].mean():+.4f}; positive folds = {(deltas['delta_vs_minimalconcat'] > 0).sum()}/20
```

Interpretation boundary:

This figure supports a moderate but fold-consistent predictive gain under compound-level chemical cold-start evaluation. It does not by itself establish biological mechanism or explainability; those claims require selected-vs-random perturbation analyses.
"""
    (out_dir / "FIGURE_README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    df = clean_results(pd.read_csv(input_path))
    summary = build_summary(df)
    deltas = build_paired_deltas(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "figure2_performance_summary.csv", index=False)
    deltas.to_csv(out_dir / "figure2_paired_deltas.csv", index=False)
    plot_figure(df, summary, deltas, out_dir)
    write_readme(out_dir, summary, deltas)
    print(f"Wrote {out_dir / 'figure2_performance.png'}")
    print(f"Wrote {out_dir / 'figure2_performance.pdf'}")
    print(f"Wrote {out_dir / 'FIGURE_README.md'}")


if __name__ == "__main__":
    main()
