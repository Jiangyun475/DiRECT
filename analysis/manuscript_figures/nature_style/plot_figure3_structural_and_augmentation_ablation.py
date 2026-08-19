#!/usr/bin/env python3
"""Plot combined structural and augmentation ablation figure for manuscript draft."""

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
STRUCT_MISSING = BASE / "fair_baselines" / "MANUSCRIPT_STRUCTURAL_ABLATION_MISSING_FOLDS_20260507.csv"
AUG_LONG = BASE / "fair_baselines" / "MANUSCRIPT_TIER1_ABLATION_DEDUP.csv"
AUG_SUMMARY = BASE / "fair_baselines" / "MANUSCRIPT_TIER1_ABLATION_SUMMARY.csv"

STRUCT_ORDER = ["Full", "MinimalConcat", "No drug-conditioned router", "Top-1 proposal", "Global readout"]
AUG_ORDER = ["Full", "No augmentation", "No gene span mask", "No graph dropedge"]
CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]
CELL_COLORS = {"A375": "#35658A", "A549": "#C65A38", "HT29": "#6D8E3F", "MCF7": "#7B5EA7"}
METHOD_COLORS = ["#8B2F27", "#D8B25E", "#6E8B8B", "#7B5EA7", "#B08A77"]


def jitter(n: int, width: float = 0.11) -> np.ndarray:
    if n <= 1:
        return np.zeros(n)
    return np.linspace(-width, width, n)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E7E1D6", linewidth=0.8)
    ax.set_axisbelow(True)


def add_paired_delta(df: pd.DataFrame) -> pd.DataFrame:
    full = df[df["method"].astype(str) == "Full"][["cell", "fold", "auroc"]].rename(columns={"auroc": "full_auroc"})
    out = df.merge(full, on=["cell", "fold"], how="left")
    out["delta_vs_full"] = out["auroc"] - out["full_auroc"]
    return out


def main() -> None:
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

    struct = pd.read_csv(STRUCT_LONG)
    struct_summary = pd.read_csv(STRUCT_SUMMARY)
    aug = pd.read_csv(AUG_LONG)
    aug_summary = pd.read_csv(AUG_SUMMARY)
    missing = pd.read_csv(STRUCT_MISSING)
    struct["method"] = pd.Categorical(struct["method"], STRUCT_ORDER, ordered=True)
    aug["method"] = pd.Categorical(aug["method"], AUG_ORDER, ordered=True)
    struct_delta = add_paired_delta(struct)
    aug_delta = add_paired_delta(aug)

    fig = plt.figure(figsize=(13.0, 8.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # A: structural available fold AUROC
    ss = struct_summary.set_index("method").loc[STRUCT_ORDER]
    x = np.arange(len(STRUCT_ORDER))
    ax_a.bar(
        x,
        ss["mean_auroc"].to_numpy(),
        yerr=ss["std_auroc"].fillna(0).to_numpy(),
        capsize=4,
        color=METHOD_COLORS,
        edgecolor="#303030",
        linewidth=0.7,
    )
    for i, method in enumerate(STRUCT_ORDER):
        sub = struct[struct["method"].astype(str) == method]
        for cell in CELL_ORDER:
            vals = sub[sub["cell"].astype(str) == cell]["auroc"].to_numpy()
            ax_a.scatter(
                np.full(len(vals), i) + jitter(len(vals), 0.08),
                vals,
                s=20,
                color=CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
                label=cell if i == 0 else None,
            )
        n = int(ss.loc[method, "n"])
        ax_a.text(i, ss.loc[method, "mean_auroc"] + 0.024, f"n={n}", ha="center", va="bottom", fontsize=8)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["Full", "Minimal\nconcat", "No drug\nrouter", "Top-1", "Global\nreadout"])
    ax_a.set_ylabel("AUROC")
    ax_a.set_ylim(0.84, 0.935)
    ax_a.set_title("A  Structural ablations from available folds")
    ax_a.legend(frameon=False, loc="lower right")
    style_axes(ax_a)

    # B: paired structural deltas
    struct_methods = STRUCT_ORDER[1:]
    positions = np.arange(len(struct_methods))
    box_data = [struct_delta[struct_delta["method"].astype(str) == m]["delta_vs_full"].dropna().to_numpy() for m in struct_methods]
    bp = ax_b.boxplot(box_data, positions=positions, widths=0.52, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], METHOD_COLORS[1:]):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    for i, method in enumerate(struct_methods):
        sub = struct_delta[struct_delta["method"].astype(str) == method]
        for cell in CELL_ORDER:
            vals = sub[sub["cell"].astype(str) == cell]["delta_vs_full"].dropna().to_numpy()
            ax_b.scatter(np.full(len(vals), i) + jitter(len(vals), 0.08), vals, s=22, color=CELL_COLORS[cell], edgecolor="white", linewidth=0.35, zorder=3)
        mean_delta = float(ss.loc[method, "mean_delta_vs_full"])
        n = int(ss.loc[method, "n_paired"])
        ax_b.text(i, 0.010, f"{mean_delta:+.4f}\nn={n}", ha="center", va="bottom", fontsize=8)
    ax_b.axhline(0, color="#202020", linestyle="--", linewidth=0.9)
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels(["Minimal\nconcat", "No drug\nrouter", "Top-1", "Global\nreadout"])
    ax_b.set_ylabel("AUROC difference vs full")
    ax_b.set_ylim(-0.025, 0.018)
    ax_b.set_title("B  Matched-fold structural differences")
    style_axes(ax_b)

    # C: augmentation ablations
    aus = aug_summary.set_index("method").loc[AUG_ORDER]
    x2 = np.arange(len(AUG_ORDER))
    ax_c.bar(
        x2,
        aus["mean_auroc"].to_numpy(),
        yerr=aus["std_auroc"].to_numpy(),
        capsize=4,
        color=METHOD_COLORS[:4],
        edgecolor="#303030",
        linewidth=0.7,
    )
    for i, method in enumerate(AUG_ORDER):
        sub = aug[aug["method"].astype(str) == method]
        for cell in CELL_ORDER:
            vals = sub[sub["cell"].astype(str) == cell]["auroc"].to_numpy()
            ax_c.scatter(np.full(len(vals), i) + jitter(len(vals), 0.08), vals, s=20, color=CELL_COLORS[cell], edgecolor="white", linewidth=0.35, zorder=3)
        ax_c.text(i, aus.loc[method, "mean_auroc"] + 0.024, f"n={int(aus.loc[method, 'n'])}", ha="center", va="bottom", fontsize=8)
    ax_c.set_xticks(x2)
    ax_c.set_xticklabels(["Full", "No aug", "No gene\nmask", "No graph\ndropedge"])
    ax_c.set_ylabel("AUROC")
    ax_c.set_ylim(0.84, 0.935)
    ax_c.set_title("C  Input augmentation ablations")
    style_axes(ax_c)

    # D: structural coverage heatmap
    cov_methods = STRUCT_ORDER[1:]
    cov = []
    for method in cov_methods:
        row = []
        for cell in CELL_ORDER:
            n_have = len(struct[(struct["method"].astype(str) == method) & (struct["cell"].astype(str) == cell)])
            row.append(n_have / 5.0)
        cov.append(row)
    im = ax_d.imshow(np.array(cov), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax_d.set_xticks(np.arange(len(CELL_ORDER)))
    ax_d.set_xticklabels(CELL_ORDER)
    ax_d.set_yticks(np.arange(len(cov_methods)))
    ax_d.set_yticklabels(["Minimal concat", "No drug router", "Top-1", "Global readout"])
    for i, method in enumerate(cov_methods):
        for j, cell in enumerate(CELL_ORDER):
            n_have = int(len(struct[(struct["method"].astype(str) == method) & (struct["cell"].astype(str) == cell)]))
            ax_d.text(j, i, f"{n_have}/5", ha="center", va="center", color="#111111", fontsize=9)
    ax_d.set_title("D  Structural ablation fold coverage")
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.04)
    cbar.set_label("Fold coverage")

    fig.suptitle("Figure 3 draft. Structural and input-augmentation ablations", fontsize=13, y=1.02)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figure3_structural_and_augmentation_ablation_draft.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "figure3_structural_and_augmentation_ablation_draft.pdf", bbox_inches="tight")
    plt.close(fig)

    struct_delta.to_csv(OUT / "figure3_structural_ablation_paired_delta_source.csv", index=False)
    missing.to_csv(OUT / "figure3_structural_ablation_missing_folds.csv", index=False)
    print(f"wrote {OUT / 'figure3_structural_and_augmentation_ablation_draft.png'}")
    print(f"wrote {OUT / 'figure3_structural_and_augmentation_ablation_draft.pdf'}")


if __name__ == "__main__":
    main()
