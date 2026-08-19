#!/usr/bin/env python3
"""Plot manuscript Figure 3 from deduplicated Tier-1 ablation results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_ORDER = ["Full", "No augmentation", "No gene span mask", "No graph dropedge"]
METHOD_LABELS = {
    "Full": "Full",
    "No augmentation": "No\naugmentation",
    "No gene span mask": "No gene\nspan mask",
    "No graph dropedge": "No graph\ndropedge",
}
METHOD_COLORS = {
    "Full": "#8B2F27",
    "No augmentation": "#D8B25E",
    "No gene span mask": "#6E8B8B",
    "No graph dropedge": "#7B5EA7",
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
    parser.add_argument("--dedup", default="main_model_exp15_01/fair_baselines/MANUSCRIPT_TIER1_ABLATION_DEDUP.csv")
    parser.add_argument("--summary", default="main_model_exp15_01/fair_baselines/MANUSCRIPT_TIER1_ABLATION_SUMMARY.csv")
    parser.add_argument("--per_cell", default="main_model_exp15_01/fair_baselines/MANUSCRIPT_TIER1_ABLATION_PER_CELL.csv")
    parser.add_argument("--out_dir", default="main_model_exp15_01/nmi_v3_figures")
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def jitter(n: int, width: float = 0.11) -> np.ndarray:
    if n <= 1:
        return np.zeros(n)
    return np.linspace(-width, width, n)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E7E1D6", linewidth=0.8)
    ax.set_axisbelow(True)


def load_data(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dedup = pd.read_csv(args.dedup)
    summary = pd.read_csv(args.summary)
    per_cell = pd.read_csv(args.per_cell)
    require_columns(dedup, {"method", "cell", "fold", "auroc"}, args.dedup)
    require_columns(summary, {"method", "n", "mean_auroc", "std_auroc", "delta_vs_full"}, args.summary)
    require_columns(per_cell, {"method", "cell", "n", "mean_auroc", "std_auroc", "delta_vs_full"}, args.per_cell)
    for df in (dedup, summary, per_cell):
        df["method"] = pd.Categorical(df["method"], METHOD_ORDER, ordered=True)
    dedup["cell"] = pd.Categorical(dedup["cell"], CELL_ORDER, ordered=True)
    per_cell["cell"] = pd.Categorical(per_cell["cell"], CELL_ORDER, ordered=True)
    return dedup.sort_values(["method", "cell", "fold"]), summary.sort_values("method"), per_cell.sort_values(["method", "cell"])


def paired_delta(dedup: pd.DataFrame) -> pd.DataFrame:
    full = dedup[dedup["method"].astype(str) == "Full"][["cell", "fold", "auroc"]].rename(columns={"auroc": "full_auroc"})
    ab = dedup[dedup["method"].astype(str) != "Full"][["method", "cell", "fold", "auroc"]]
    out = ab.merge(full, on=["cell", "fold"], how="left")
    out["delta_vs_full"] = out["auroc"] - out["full_auroc"]
    if out["full_auroc"].isna().any():
        raise ValueError("Missing paired full AUROC for some ablation rows.")
    return out


def plot(dedup: pd.DataFrame, summary: pd.DataFrame, per_cell: pd.DataFrame, out_dir: Path) -> None:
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
    delta = paired_delta(dedup)
    fig = plt.figure(figsize=(12.0, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.25])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    x = np.arange(len(METHOD_ORDER))
    sm = summary.set_index("method").loc[METHOD_ORDER]
    means = sm["mean_auroc"].to_numpy()
    stds = sm["std_auroc"].to_numpy()
    ax_a.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        color=[METHOD_COLORS[m] for m in METHOD_ORDER],
        edgecolor="#303030",
        linewidth=0.7,
    )
    for i, method in enumerate(METHOD_ORDER):
        sub = dedup[dedup["method"].astype(str) == method]
        for cell in CELL_ORDER:
            vals = sub[sub["cell"].astype(str) == cell]["auroc"].to_numpy()
            ax_a.scatter(
                np.full(len(vals), i) + jitter(len(vals), 0.08),
                vals,
                s=22,
                color=CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
                label=cell if i == 0 else None,
            )
        ax_a.text(i, means[i] + stds[i] + 0.003, f"{means[i]:.4f}", ha="center", va="bottom", fontsize=8)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER])
    ax_a.set_ylabel("AUROC")
    ax_a.set_ylim(0.84, 0.925)
    ax_a.set_title("A  Tier-1 ablations")
    ax_a.legend(frameon=False, loc="lower right")
    style_axes(ax_a)

    ab_methods = METHOD_ORDER[1:]
    positions = np.arange(len(ab_methods))
    box_data = [delta[delta["method"].astype(str) == m]["delta_vs_full"].to_numpy() for m in ab_methods]
    bp = ax_b.boxplot(
        box_data,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#202020", "linewidth": 1.2},
        boxprops={"edgecolor": "#303030", "linewidth": 0.8},
        whiskerprops={"color": "#303030", "linewidth": 0.8},
        capprops={"color": "#303030", "linewidth": 0.8},
    )
    for patch, method in zip(bp["boxes"], ab_methods):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(0.72)
    for i, method in enumerate(ab_methods):
        sub = delta[delta["method"].astype(str) == method]
        for cell in CELL_ORDER:
            vals = sub[sub["cell"].astype(str) == cell]["delta_vs_full"].to_numpy()
            ax_b.scatter(
                np.full(len(vals), i) + jitter(len(vals), 0.09),
                vals,
                s=24,
                color=CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
        mean_delta = float(summary[summary["method"].astype(str) == method]["delta_vs_full"].iloc[0])
        ax_b.text(i, 0.006, f"mean {mean_delta:+.4f}", ha="center", va="bottom", fontsize=8)
    ax_b.axhline(0, color="#202020", linestyle="--", linewidth=0.9)
    ax_b.set_xticks(positions)
    ax_b.set_xticklabels([METHOD_LABELS[m] for m in ab_methods])
    ax_b.set_ylabel("AUROC difference vs full")
    ax_b.set_ylim(-0.018, 0.010)
    ax_b.set_title("B  Matched fold differences")
    style_axes(ax_b)

    width = 0.24
    for j, method in enumerate(ab_methods):
        sub = per_cell[per_cell["method"].astype(str) == method].set_index("cell").loc[CELL_ORDER]
        offsets = np.arange(len(CELL_ORDER)) + (j - 1) * width
        ax_c.bar(
            offsets,
            sub["delta_vs_full"].to_numpy(),
            width=width,
            color=METHOD_COLORS[method],
            edgecolor="#303030",
            linewidth=0.45,
            label=METHOD_LABELS[method].replace("\n", " "),
        )
    ax_c.axhline(0, color="#202020", linestyle="--", linewidth=0.9)
    ax_c.set_xticks(np.arange(len(CELL_ORDER)))
    ax_c.set_xticklabels(CELL_ORDER)
    ax_c.set_ylabel("Per-cell mean AUROC difference")
    ax_c.set_ylim(-0.010, 0.004)
    ax_c.set_title("C  Cell-line-resolved effects")
    ax_c.legend(frameon=False, loc="lower right")
    style_axes(ax_c)

    fig.suptitle("Figure 3. Input augmentation ablations for DIRECT", fontsize=12, y=1.03)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figure3_tier1_ablation.png", dpi=400, bbox_inches="tight")
    fig.savefig(out_dir / "figure3_tier1_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def write_readme(out_dir: Path, summary: pd.DataFrame) -> None:
    table_lines = [
        "| method | n | mean_auroc | std_auroc | delta_vs_full |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        table_lines.append(
            f"| {row.method} | {int(row.n)} | {row.mean_auroc:.4f} | {row.std_auroc:.4f} | {row.delta_vs_full:+.4f} |"
        )
    text = "\n".join(
        [
            "# Figure 3: Tier-1 Ablation",
            "",
            "This figure uses deduplicated 20 cell-line-fold results only.",
            "",
            "Files:",
            "",
            "```text",
            "figure3_tier1_ablation.png",
            "figure3_tier1_ablation.pdf",
            "figure3_tier1_ablation_source.csv",
            "figure3_tier1_ablation_summary.csv",
            "figure3_tier1_ablation_per_cell.csv",
            "figure3_tier1_ablation_paired_delta.csv",
            "```",
            "",
            "Summary:",
            "",
            *table_lines,
            "",
        ]
    )
    (out_dir / "FIGURE3_TIER1_ABLATION_README.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    dedup, summary, per_cell = load_data(args)
    delta = paired_delta(dedup)
    plot(dedup, summary, per_cell, out_dir)
    dedup.to_csv(out_dir / "figure3_tier1_ablation_source.csv", index=False)
    summary.to_csv(out_dir / "figure3_tier1_ablation_summary.csv", index=False)
    per_cell.to_csv(out_dir / "figure3_tier1_ablation_per_cell.csv", index=False)
    delta.to_csv(out_dir / "figure3_tier1_ablation_paired_delta.csv", index=False)
    write_readme(out_dir, summary)
    print(f"wrote {out_dir / 'figure3_tier1_ablation.png'}")
    print(f"wrote {out_dir / 'figure3_tier1_ablation.pdf'}")


if __name__ == "__main__":
    main()
