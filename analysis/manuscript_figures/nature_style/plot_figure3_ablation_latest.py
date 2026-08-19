#!/usr/bin/env python3
"""Plot manuscript-ready Figure 3: structural and augmentation ablations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6")
BASE = ROOT / "main_model_exp15_01"
OUT = BASE / "nmi_v3_figures"

STRUCT_LONG = BASE / "fair_baselines" / "MANUSCRIPT_STRUCTURAL_ABLATION_AVAILABLE_FOLDS_20260507.csv"
STRUCT_SUMMARY = BASE / "fair_baselines" / "MANUSCRIPT_STRUCTURAL_ABLATION_AVAILABLE_SUMMARY_20260507.csv"
AUG_LONG = BASE / "fair_baselines" / "MANUSCRIPT_TIER1_ABLATION_DEDUP.csv"
AUG_SUMMARY = BASE / "fair_baselines" / "MANUSCRIPT_TIER1_ABLATION_SUMMARY.csv"

STRUCT_ORDER = ["Full", "MinimalConcat", "No drug-conditioned router", "Top-1 proposal"]
AUG_ORDER = ["Full", "No augmentation", "No gene span mask", "No graph dropedge"]
CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]
CELL_COLORS = {
    "A375": "#2F5D7C",
    "A549": "#B85035",
    "HT29": "#667F35",
    "MCF7": "#73549B",
}
METHOD_FILL = {
    "Full": "#7C2D26",
    "MinimalConcat": "#C7A44C",
    "No drug-conditioned router": "#7A9895",
    "Top-1 proposal": "#8E78A8",
    "No augmentation": "#C7A44C",
    "No gene span mask": "#7A9895",
    "No graph dropedge": "#8E78A8",
}


def jitter(n: int, width: float = 0.105) -> np.ndarray:
    if n <= 1:
        return np.zeros(n)
    return np.linspace(-width, width, n)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E9E3D7", linewidth=0.8)
    ax.set_axisbelow(True)


def add_delta(df: pd.DataFrame) -> pd.DataFrame:
    full = df[df["method"].astype(str) == "Full"][["cell", "fold", "auroc"]].rename(columns={"auroc": "full_auroc"})
    out = df.merge(full, on=["cell", "fold"], how="left")
    out["delta_vs_full"] = out["auroc"] - out["full_auroc"]
    return out


def plot_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    summary: pd.DataFrame,
    order: list[str],
    title: str,
    xticklabels: list[str],
    label_cells: bool = False,
) -> None:
    df = df[df["method"].astype(str).isin(order)].copy()
    summary = summary[summary["method"].astype(str).isin(order)].copy()
    summary = summary.set_index("method").loc[order]
    x = np.arange(len(order))

    for (_cell, _fold), sub in df.groupby(["cell", "fold"], observed=True):
        sub = sub.set_index(sub["method"].astype(str)).reindex(order)
        if sub["auroc"].notna().sum() >= 2:
            ax.plot(x, sub["auroc"].to_numpy(dtype=float), color="#C9C1B2", linewidth=0.45, alpha=0.42, zorder=1)

    for i, method in enumerate(order):
        sub = df[df["method"].astype(str) == method]
        mean = float(summary.loc[method, "mean_auroc"])
        sd = float(summary.loc[method, "std_auroc"])
        n = int(summary.loc[method, "n"])
        ax.errorbar(i, mean, yerr=sd, fmt="none", ecolor="#252525", elinewidth=1.0, capsize=3.5, zorder=4)
        ax.hlines(mean, i - 0.28, i + 0.28, color="#1F1F1F", linewidth=2.2, zorder=5)
        ax.scatter([i], [mean], s=94, marker="s", color=METHOD_FILL[method], edgecolor="#1F1F1F", linewidth=0.7, zorder=6)

        for cell in CELL_ORDER:
            vals = sub[sub["cell"].astype(str) == cell]["auroc"].to_numpy()
            ax.scatter(
                np.full(len(vals), i) + jitter(len(vals)),
                vals,
                s=25,
                color=CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.35,
                alpha=0.90,
                zorder=7,
                label=cell if label_cells and i == 0 else None,
            )

        if method == "Full":
            top_text = f"n={n}"
        else:
            delta_col = "mean_delta_vs_full" if "mean_delta_vs_full" in summary.columns else "delta_vs_full"
            delta = float(summary.loc[method, delta_col])
            top_text = f"Δ={delta:+.4f}\nn={n}"
        ax.text(i, 0.929, top_text, ha="center", va="top", fontsize=8)

    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels)
    ax.set_ylim(0.845, 0.934)
    ax.set_ylabel("AUROC")
    style_axes(ax)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    struct = pd.read_csv(STRUCT_LONG)
    struct_summary = pd.read_csv(STRUCT_SUMMARY)
    aug = pd.read_csv(AUG_LONG)
    aug_summary = pd.read_csv(AUG_SUMMARY)

    fig = plt.figure(figsize=(12.2, 5.15), constrained_layout=False)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    fig.subplots_adjust(left=0.065, right=0.985, top=0.79, bottom=0.20, wspace=0.10)
    fig.patch.set_facecolor("#FBF8F1")
    for ax in axes:
        ax.set_facecolor("#FBF8F1")

    plot_panel(
        axes[0],
        struct,
        struct_summary,
        STRUCT_ORDER,
        "A  Structural ablations",
        ["Full", "Minimal\nconcat", "No drug\nrouter", "Top-1\nproposal"],
        label_cells=True,
    )
    plot_panel(
        axes[1],
        aug,
        aug_summary,
        AUG_ORDER,
        "B  Input augmentation ablations",
        ["Full", "No\naugmentation", "No gene\nspan mask", "No graph\ndropedge"],
        label_cells=False,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        title="Cell line:",
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.975),
        ncol=4,
        columnspacing=1.1,
        handletextpad=0.35,
        borderaxespad=0.0,
        title_fontsize=9,
    )
    for text in legend.get_texts():
        text.set_fontsize(8.5)
    fig.text(
        0.01,
        0.055,
        "Each point is one matched cell-line-fold. Squares and horizontal lines indicate the mean; whiskers indicate SD. "
        "Global readout is not shown because only 5 folds are available and is treated as a diagnostic analysis.",
        ha="left",
        va="bottom",
        fontsize=8,
        color="#333333",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    for stem in [
        "figure3_structural_and_augmentation_ablation_latest",
        "figure3_structural_and_augmentation_ablation_draft",
    ]:
        fig.savefig(OUT / f"{stem}.png", dpi=450, bbox_inches="tight")
        fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
        print(f"wrote {OUT / f'{stem}.png'}")
        print(f"wrote {OUT / f'{stem}.pdf'}")
    plt.close(fig)

    add_delta(struct).to_csv(OUT / "figure3_structural_ablation_paired_delta_source.csv", index=False)
    add_delta(aug).to_csv(OUT / "figure3_augmentation_ablation_paired_delta_source.csv", index=False)


if __name__ == "__main__":
    main()
