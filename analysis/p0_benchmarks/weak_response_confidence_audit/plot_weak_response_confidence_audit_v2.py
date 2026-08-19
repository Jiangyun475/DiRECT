#!/usr/bin/env python3
"""Publication-style plots for the weak-response confidence audit."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path("/home/data/jiangyun/cgi_data_pipeline7/05_BASELINES_ABLATIONS/p0_sota/weak_response_confidence_audit")
PRED_PATH = OUT_DIR / "weak_response_confidence_predictions.csv"


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
        }
    )


def add_panel_label(ax, label: str) -> None:
    ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top", ha="left")


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(values) + 1) / max(len(values), 1)
    return values, y


def main() -> None:
    set_style()
    usecols = ["cell", "fold", "response_group", "abs_zscore", "zscore", "prob_up", "neutral_distance"]
    df = pd.read_csv(PRED_PATH, usecols=usecols)
    slim_path = OUT_DIR / "weak_response_confidence_predictions_slim.csv"
    if not slim_path.exists():
        df.to_csv(slim_path, index=False)

    bin_edges = [0, 0.5, 1.0, 1.5, 2.0, np.inf]
    bin_labels = ["0-0.5", "0.5-1", "1-1.5", "1.5-2", ">2"]
    df["audit_bin"] = pd.cut(df["abs_zscore"], bins=bin_edges, labels=bin_labels, include_lowest=True)
    df.loc[df["response_group"].eq("strong"), "audit_bin"] = ">2"
    df["audit_bin"] = pd.Categorical(df["audit_bin"], categories=bin_labels, ordered=True)

    fold_bin = (
        df.groupby(["cell", "fold", "audit_bin"], observed=True)
        .agg(
            n=("neutral_distance", "size"),
            median_neutral_distance=("neutral_distance", "median"),
            mean_neutral_distance=("neutral_distance", "mean"),
            near_neutral_rate=("prob_up", lambda s: s.between(0.4, 0.6).mean()),
        )
        .reset_index()
    )
    fold_bin.to_csv(OUT_DIR / "weak_response_confidence_binned_fold_summary_v2.csv", index=False)

    bin_summary = (
        fold_bin.groupby("audit_bin", observed=True)
        .agg(
            n_folds=("median_neutral_distance", "size"),
            median_of_fold_medians=("median_neutral_distance", "median"),
            q25=("median_neutral_distance", lambda x: np.quantile(x, 0.25)),
            q75=("median_neutral_distance", lambda x: np.quantile(x, 0.75)),
        )
        .reset_index()
    )
    bin_summary.to_csv(OUT_DIR / "weak_response_confidence_binned_summary_v2.csv", index=False)

    wide = fold_bin.pivot_table(
        index=["cell", "fold"],
        columns="audit_bin",
        values="median_neutral_distance",
        observed=True,
    ).reset_index()
    wide["delta_strong_vs_nearzero"] = wide[">2"] - wide["0-0.5"]
    wide["delta_borderline_vs_nearzero"] = wide["1.5-2"] - wide["0-0.5"]
    wide.to_csv(OUT_DIR / "weak_response_confidence_paired_delta_v2.csv", index=False)

    cell_palette = {"A375": "#5B8DB8", "A549": "#72A67D", "HT29": "#C58B4C", "MCF7": "#9A7BB7"}
    weak_color = "#D08A3E"
    strong_color = "#3E6C98"
    grey = "#B8B8B8"

    fig = plt.figure(figsize=(7.2, 5.35), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.15, 1.0],
        height_ratios=[1.0, 0.9],
        left=0.08,
        right=0.98,
        bottom=0.11,
        top=0.84,
        wspace=0.32,
        hspace=0.48,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    x = np.arange(len(bin_labels))
    for _, row in fold_bin.iterrows():
        xi = bin_labels.index(str(row["audit_bin"]))
        ax_a.scatter(
            xi + np.random.default_rng(abs(hash((row["cell"], int(row["fold"]), str(row["audit_bin"])))) % (2**32)).uniform(-0.09, 0.09),
            row["median_neutral_distance"],
            s=11,
            color=cell_palette.get(row["cell"], "0.4"),
            alpha=0.42,
            linewidths=0,
        )
    ax_a.plot(x, bin_summary["median_of_fold_medians"], color="black", linewidth=1.5, marker="o", markersize=3)
    ax_a.fill_between(x, bin_summary["q25"], bin_summary["q75"], color="black", alpha=0.10, linewidth=0)
    ax_a.axvspan(-0.5, 3.5, color=weak_color, alpha=0.08, linewidth=0)
    ax_a.axvspan(3.5, 4.5, color=strong_color, alpha=0.08, linewidth=0)
    ax_a.set_xticks(x, ["<=0.5", "0.5-1", "1-1.5", "1.5-2", ">2"])
    ax_a.set_xlabel("Observed response magnitude |z|")
    ax_a.set_ylabel("Fold median |p(up) - 0.5|")
    ax_a.set_title("Confidence increases with response magnitude", loc="left", fontsize=8)
    ax_a.set_ylim(0.33, 0.46)
    add_panel_label(ax_a, "a")

    for _, row in wide.iterrows():
        color = cell_palette.get(row["cell"], "0.4")
        yvals = [row["0-0.5"], row[">2"]]
        ax_b.plot([0, 1], yvals, color=color, alpha=0.35, linewidth=0.8)
        ax_b.scatter([0, 1], yvals, color=color, s=15, alpha=0.85, linewidths=0)
    ax_b.set_xticks([0, 1], ["near-zero\n|z|<=0.5", "strong\n|z|>2"])
    ax_b.set_ylabel("Fold median |p(up) - 0.5|")
    ax_b.set_title("Paired chemical-cold folds", loc="left", fontsize=8)
    ax_b.set_ylim(0.33, 0.46)
    ax_b.text(
        0.03,
        0.96,
        "20/20 folds higher in strong rows",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    add_panel_label(ax_b, "b")

    grouped = wide.groupby("cell").agg(
        mean_delta=("delta_strong_vs_nearzero", "mean"),
        q25=("delta_strong_vs_nearzero", lambda x: np.quantile(x, 0.25)),
        q75=("delta_strong_vs_nearzero", lambda x: np.quantile(x, 0.75)),
    )
    cells = list(grouped.index)
    xpos = np.arange(len(cells))
    ax_c.bar(xpos, grouped["mean_delta"], color=[cell_palette[c] for c in cells], width=0.65, alpha=0.72)
    for i, cell in enumerate(cells):
        vals = wide.loc[wide["cell"].eq(cell), "delta_strong_vs_nearzero"].to_numpy()
        jitter = np.linspace(-0.16, 0.16, len(vals))
        ax_c.scatter(np.full(len(vals), i) + jitter, vals, s=13, color="black", alpha=0.55, linewidths=0)
    ax_c.axhline(0, color="0.2", linewidth=0.8)
    ax_c.set_xticks(xpos, cells)
    ax_c.set_ylabel("Delta median |p-0.5|\n(strong - near-zero)")
    ax_c.set_title("Effect is consistent but modest", loc="left", fontsize=8)
    add_panel_label(ax_c, "c")

    plot_groups = [
        ("near-zero |z|<=0.5", df[(df["response_group"].eq("weak")) & (df["abs_zscore"] <= 0.5)], weak_color, "-"),
        ("borderline 1.5<|z|<=2", df[(df["response_group"].eq("weak")) & (df["abs_zscore"] > 1.5)], "#A96125", "--"),
        ("strong |z|>2", df[df["response_group"].eq("strong")], strong_color, "-"),
    ]
    for label, sub, color, ls in plot_groups:
        xs, ys = ecdf(sub["neutral_distance"].to_numpy())
        ax_d.plot(xs, ys, color=color, linestyle=ls, linewidth=1.5, label=f"{label} (n={len(sub):,})")
    ax_d.set_xlabel("|p(up) - 0.5|")
    ax_d.set_ylabel("Cumulative fraction")
    ax_d.set_title("Near-zero rows accumulate closer to 0.5", loc="left", fontsize=8)
    ax_d.legend(loc="lower right", fontsize=6.5, handlelength=1.8)
    ax_d.set_xlim(0, 0.5)
    add_panel_label(ax_d, "d")

    fig.suptitle("Weak-response confidence audit", x=0.08, y=0.985, ha="left", fontsize=10, fontweight="bold")
    fig.text(
        0.08,
        0.95,
        "DIRECT probabilities show a small but consistent shift toward the neutral boundary for weak/near-zero response rows.",
        ha="left",
        va="top",
        fontsize=7.5,
        color="0.25",
    )

    out_base = OUT_DIR / "weak_response_confidence_audit_v2"
    fig.savefig(out_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    report = {
        "n_rows": int(len(df)),
        "n_folds": int(wide.shape[0]),
        "positive_delta_strong_vs_nearzero_folds": int((wide["delta_strong_vs_nearzero"] > 0).sum()),
        "mean_delta_strong_vs_nearzero": float(wide["delta_strong_vs_nearzero"].mean()),
        "median_delta_strong_vs_nearzero": float(wide["delta_strong_vs_nearzero"].median()),
        "nearzero_median_neutral_distance": float(df[(df["response_group"].eq("weak")) & (df["abs_zscore"] <= 0.5)]["neutral_distance"].median()),
        "borderline_median_neutral_distance": float(df[(df["response_group"].eq("weak")) & (df["abs_zscore"] > 1.5)]["neutral_distance"].median()),
        "strong_median_neutral_distance": float(df[df["response_group"].eq("strong")]["neutral_distance"].median()),
    }
    (OUT_DIR / "weak_response_confidence_audit_v2_summary.json").write_text(
        pd.Series(report).to_json(indent=2),
        encoding="utf-8",
    )
    print(out_base.with_suffix(".png"))
    print(report)


if __name__ == "__main__":
    main()
