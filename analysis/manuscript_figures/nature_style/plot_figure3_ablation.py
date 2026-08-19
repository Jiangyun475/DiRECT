#!/usr/bin/env python3
"""Plot Figure 3: augmentation and routing ablation diagnostics.

Inputs:
  main_model_exp15_01/fair_baselines/FAIR_ALL_RESULTS_SUMMARY.csv
  main_model_exp15_01/fair_baselines/ADAPTIVE_ABLATION_RESULTS.csv

Outputs:
  main_model_exp15_01/nmi_v3_figures/figure3_ablation.png
  main_model_exp15_01/nmi_v3_figures/figure3_ablation.pdf
  main_model_exp15_01/nmi_v3_figures/figure3_ablation_source.csv
  main_model_exp15_01/nmi_v3_figures/figure3_routing_diagnostic_source.csv
  main_model_exp15_01/nmi_v3_figures/FIGURE_README.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FULL_METHOD = "DIRECT_full_cv5_augbest"
NO_AUG_METHOD = "DIRECT_no_aug"
ROUTING_METHODS = [
    "DIRECT_no_gene_span",
    "DIRECT_no_dropedge",
    "DIRECT_no_drug_router",
    "DIRECT_top1",
    "DIRECT_global_readout",
    "DIRECT_no_consistency",
]
METHOD_LABELS = {
    FULL_METHOD: "Full",
    NO_AUG_METHOD: "No augmentation",
    "DIRECT_no_gene_span": "No gene span mask",
    "DIRECT_no_dropedge": "No dropedge",
    "DIRECT_no_drug_router": "No drug router",
    "DIRECT_top1": "Top-1 routing",
    "DIRECT_global_readout": "Global readout",
    "DIRECT_no_consistency": "No consistency",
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
        "--summary",
        default="main_model_exp15_01/fair_baselines/FAIR_ALL_RESULTS_SUMMARY.csv",
        help="Method-level fair baseline and ablation summary CSV.",
    )
    parser.add_argument(
        "--ablation",
        default="main_model_exp15_01/fair_baselines/ADAPTIVE_ABLATION_RESULTS.csv",
        help="Fold-level adaptive ablation result CSV.",
    )
    parser.add_argument(
        "--out_dir",
        default="main_model_exp15_01/nmi_v3_figures",
        help="Output directory for Figure 3 files.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def load_inputs(summary_path: Path, ablation_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(summary_path)
    ablation = pd.read_csv(ablation_path)
    require_columns(summary, {"method", "count", "mean", "std", "min", "max"}, str(summary_path))
    require_columns(ablation, {"method", "cell", "fold", "auroc"}, str(ablation_path))

    needed = {FULL_METHOD, NO_AUG_METHOD, *ROUTING_METHODS}
    missing_methods = needed - set(summary["method"])
    if missing_methods:
        raise ValueError(f"Summary CSV missing methods: {sorted(missing_methods)}")

    ablation = ablation[ablation["method"].isin({NO_AUG_METHOD, *ROUTING_METHODS})].copy()
    ablation["cell"] = pd.Categorical(ablation["cell"], CELL_ORDER, ordered=True)
    ablation["fold"] = ablation["fold"].astype(int)
    ablation["auroc"] = ablation["auroc"].astype(float)
    return summary, ablation


def unique_fold_rows(ablation: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate appended rows while preserving raw replicate counts."""
    grouped = (
        ablation.groupby(["method", "cell", "fold"], observed=True)
        .agg(auroc=("auroc", "mean"), raw_rows=("auroc", "size"))
        .reset_index()
    )
    grouped["method_label"] = grouped["method"].map(METHOD_LABELS)
    return grouped.sort_values(["method", "cell", "fold"]).reset_index(drop=True)


def build_main_source(summary: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    source = summary[summary["method"].isin([FULL_METHOD, NO_AUG_METHOD])].copy()
    source["method_label"] = source["method"].map(METHOD_LABELS)
    full_mean = float(source.loc[source["method"] == FULL_METHOD, "mean"].iloc[0])
    source["delta_vs_full_mean"] = source["mean"] - full_mean
    source["source_level"] = "summary"

    no_aug_cells = (
        folds[folds["method"] == NO_AUG_METHOD]
        .groupby(["method", "method_label", "cell"], observed=True)["auroc"]
        .agg(count="count", mean="mean", std="std", min="min", max="max")
        .reset_index()
    )
    no_aug_cells["delta_vs_full_mean"] = no_aug_cells["mean"] - full_mean
    no_aug_cells["source_level"] = "cell_fold"
    out = pd.concat([source, no_aug_cells], ignore_index=True, sort=False)
    return out


def build_routing_source(summary: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    full_mean = float(summary.loc[summary["method"] == FULL_METHOD, "mean"].iloc[0])
    cell_sets = (
        folds[folds["method"].isin(ROUTING_METHODS)]
        .groupby("method", observed=True)["cell"]
        .agg(lambda x: ";".join(sorted({str(v) for v in x})))
        .rename("cells")
    )
    unique_folds = (
        folds[folds["method"].isin(ROUTING_METHODS)]
        .groupby("method", observed=True)["auroc"]
        .size()
        .rename("unique_cell_folds_after_dedup")
    )
    source = summary[summary["method"].isin(ROUTING_METHODS)].copy()
    source["method_label"] = source["method"].map(METHOD_LABELS)
    source = source.merge(cell_sets, on="method", how="left")
    source = source.merge(unique_folds, on="method", how="left")
    source["delta_vs_full_mean"] = source["mean"] - full_mean
    source["interpretation"] = "diagnostic_mixed_coverage_summary"
    order = {method: i for i, method in enumerate(ROUTING_METHODS)}
    return source.sort_values("method", key=lambda s: s.map(order)).reset_index(drop=True)


def jitter(n: int, width: float = 0.11) -> np.ndarray:
    if n == 1:
        return np.zeros(1)
    return np.linspace(-width, width, n)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E7E1D6", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_figure(
    summary: pd.DataFrame,
    folds: pd.DataFrame,
    main_source: pd.DataFrame,
    routing_source: pd.DataFrame,
    out_dir: Path,
) -> None:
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

    fig = plt.figure(figsize=(12.0, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.15, 1.45])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    main = summary.set_index("method").loc[[FULL_METHOD, NO_AUG_METHOD]]
    x = np.arange(2)
    colors = ["#8B2F27", "#D8B25E"]
    ax_a.bar(
        x,
        main["mean"].to_numpy(),
        yerr=main["std"].to_numpy(),
        capsize=4,
        color=colors,
        edgecolor="#303030",
        linewidth=0.7,
    )
    no_aug = folds[folds["method"] == NO_AUG_METHOD]
    for cell in CELL_ORDER:
        vals = no_aug[no_aug["cell"].astype(str) == cell]["auroc"].to_numpy()
        ax_a.scatter(
            np.full(len(vals), 1.0) + jitter(len(vals), width=0.10),
            vals,
            s=27,
            color=CELL_COLORS[cell],
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
            label=cell,
        )
    delta = float(main.loc[NO_AUG_METHOD, "mean"] - main.loc[FULL_METHOD, "mean"])
    ax_a.text(0.5, 0.922, f"Delta = {delta:+.4f}", ha="center", va="top", fontsize=9)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["Full", "No aug"], rotation=20, ha="right")
    ax_a.set_ylabel("AUROC")
    ax_a.set_ylim(0.84, 0.925)
    ax_a.set_title("A  Primary ablation")
    style_axes(ax_a)

    for i, cell in enumerate(CELL_ORDER):
        vals = no_aug[no_aug["cell"].astype(str) == cell]["auroc"].to_numpy()
        ax_b.scatter(
            i + jitter(len(vals), width=0.08),
            vals,
            s=31,
            color=CELL_COLORS[cell],
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )
        mean = vals.mean()
        sd = vals.std(ddof=1)
        ax_b.errorbar(i, mean, yerr=sd, fmt="o", color="#222222", markersize=4, capsize=4, zorder=4)
        ax_b.text(i, mean + 0.006, f"{mean:.3f}", ha="center", va="bottom", fontsize=8)
    full_mean = float(main.loc[FULL_METHOD, "mean"])
    ax_b.axhline(full_mean, color="#8B2F27", linestyle="--", linewidth=1.0)
    ax_b.text(3.45, full_mean + 0.001, "full mean", color="#8B2F27", fontsize=8, ha="right")
    ax_b.set_xticks(np.arange(len(CELL_ORDER)))
    ax_b.set_xticklabels(CELL_ORDER)
    ax_b.set_ylabel("No-augmentation AUROC")
    ax_b.set_ylim(0.84, 0.925)
    ax_b.set_title("B  No-augmentation by cell line")
    style_axes(ax_b)

    routing = routing_source.set_index("method").loc[ROUTING_METHODS].reset_index()
    y = np.arange(len(routing))
    ax_c.barh(
        y,
        routing["mean"].to_numpy(),
        color=["#D8B25E", "#CDA172", "#9E7A3C", "#B08A77", "#6E8B8B", "#7C789A"],
        edgecolor="#303030",
        linewidth=0.6,
    )
    ax_c.axvline(full_mean, color="#8B2F27", linestyle="--", linewidth=1.0)
    for yi, row in routing.iterrows():
        ax_c.text(
            row["mean"] + 0.001,
            yi,
            f"n={int(row['count'])}, delta={row['delta_vs_full_mean']:+.3f}",
            ha="left",
            va="center",
            fontsize=8,
        )
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(routing["method_label"].to_list())
    ax_c.set_xlabel("Mean AUROC across available folds")
    ax_c.set_title("C  Routing/readout diagnostics")
    ax_c.set_xlim(0.84, 0.925)
    style_axes(ax_c)

    fig.suptitle(
        "Figure 3. Augmentation ablation and routing diagnostics for DIRECT",
        fontsize=12,
        y=1.03,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figure3_ablation.png", dpi=400, bbox_inches="tight")
    fig.savefig(out_dir / "figure3_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def readme_section(main_source: pd.DataFrame, routing_source: pd.DataFrame) -> str:
    full = main_source[(main_source["method"] == FULL_METHOD) & (main_source["source_level"] == "summary")].iloc[0]
    no_aug = main_source[(main_source["method"] == NO_AUG_METHOD) & (main_source["source_level"] == "summary")].iloc[0]
    routing_lines = "\n".join(
        f"{row.method_label}: mean delta vs full = {row.delta_vs_full_mean:+.4f}; summary n = {int(row.count)}; unique cell-folds after dedup = {int(row.unique_cell_folds_after_dedup)}; cells = {row.cells}"
        for row in routing_source.itertuples()
    )
    return f"""# Figure 3 README

Files:

```text
figure3_ablation.png
figure3_ablation.pdf
figure3_ablation_source.csv
figure3_routing_diagnostic_source.csv
```

Source data:

```text
main_model_exp15_01/fair_baselines/FAIR_ALL_RESULTS_SUMMARY.csv
main_model_exp15_01/fair_baselines/ADAPTIVE_ABLATION_RESULTS.csv
```

Scientific question:

Does response-preserving data augmentation materially improve DIRECT, and how should routing/readout ablations be interpreted when their fold coverage is incomplete?

Panel A:

Primary full-vs-no-augmentation ablation. Bars show method-level mean AUROC and standard deviation from `FAIR_ALL_RESULTS_SUMMARY.csv`; overlaid points show available no-augmentation fold results from `ADAPTIVE_ABLATION_RESULTS.csv`.

Panel B:

No-augmentation fold distribution by cell line. The dashed line marks the full-model summary mean.

Panel C:

Input-component and routing/readout diagnostic ablations. Bars show mean AUROC from `FAIR_ALL_RESULTS_SUMMARY.csv`. The dashed line marks the full-model 20-fold summary mean. Labels report the available result count in the summary table and the mean delta relative to the full-model summary. Because coverage is incomplete or mixed for several ablations, this panel is descriptive and should not be read as a fully paired inferential ablation.

Objective results:

```text
Full mean AUROC = {full['mean']:.4f} +/- {full['std']:.4f}; n = {int(full['count'])}
No-augmentation mean AUROC = {no_aug['mean']:.4f} +/- {no_aug['std']:.4f}; n = {int(no_aug['count'])}
No-augmentation delta vs full = {no_aug['delta_vs_full_mean']:+.4f}
{routing_lines}
```

Interpretation boundary:

The primary result is the full-vs-no-augmentation comparison, which shows a small AUROC reduction after removing augmentation. Routing/readout ablations are diagnostic because available fold coverage differs by ablation and cell line.
"""


def update_readme(out_dir: Path, section: str) -> None:
    readme_path = out_dir / "FIGURE_README.md"
    old = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    marker = "# Figure 3 README"
    if marker in old:
        old = old[: old.index(marker)].rstrip() + "\n\n"
    elif old.strip():
        old = old.rstrip() + "\n\n"
    readme_path.write_text(old + section, encoding="utf-8")


def main() -> None:
    args = parse_args()
    summary, ablation = load_inputs(Path(args.summary), Path(args.ablation))
    folds = unique_fold_rows(ablation)
    main_source = build_main_source(summary, folds)
    routing_source = build_routing_source(summary, folds)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_source.to_csv(out_dir / "figure3_ablation_source.csv", index=False)
    routing_source.to_csv(out_dir / "figure3_routing_diagnostic_source.csv", index=False)
    plot_figure(summary, folds, main_source, routing_source, out_dir)
    update_readme(out_dir, readme_section(main_source, routing_source))

    print(f"Wrote {out_dir / 'figure3_ablation.png'}")
    print(f"Wrote {out_dir / 'figure3_ablation.pdf'}")
    print(f"Wrote {out_dir / 'figure3_ablation_source.csv'}")
    print(f"Wrote {out_dir / 'figure3_routing_diagnostic_source.csv'}")
    print(f"Wrote {out_dir / 'FIGURE_README.md'}")


if __name__ == "__main__":
    main()
