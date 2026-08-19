#!/usr/bin/env python3
"""Plot original vs exclude-selected fragment-control comparison."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OLD_FIG_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/nmi_v3_figures/figure4_faithfulness")
NEW_FIG_ROOT = ROOT / "figures" / "figure4_faithfulness"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


OLD_OVERALL = OLD_FIG_ROOT / "table3_perturbation_faithfulness_overall.csv"
OLD_CELL = OLD_FIG_ROOT / "table4_perturbation_faithfulness_per_cell_margin.csv"
NEW_OVERALL = NEW_FIG_ROOT / "table9_fragment_exclude_selected_overall.json"
NEW_CELL = NEW_FIG_ROOT / "table8_fragment_exclude_selected_per_fold.csv"


COLORS = {
    "ink": "#1E2633",
    "muted": "#667085",
    "grid": "#E5E9EF",
    "selected": "#B84A3A",
    "random": "#3F718E",
    "original": "#8E99A8",
    "new": "#B84A3A",
    "A375": "#74834B",
    "A549": "#C07A4A",
    "HT29": "#C1A447",
    "MCF7": "#7B6BA0",
}


def parse_mean_sd(text: str) -> tuple[float, float]:
    value = str(text).strip()
    if "+/-" not in value:
        return float(value), 0.0
    mean, sd = value.split("+/-")
    return float(mean.strip()), float(sd.strip())


def load_old_overall() -> dict[str, dict[str, float]]:
    rows = {}
    with OLD_OVERALL.open(newline="") as handle:
        for row in csv.DictReader(handle):
            selected, selected_sd = parse_mean_sd(row["selected_logit_drop"])
            random, random_sd = parse_mean_sd(row["random_logit_drop"])
            rows[row["explanation_target"]] = {
                "selected": selected,
                "selected_sd": selected_sd,
                "random": random,
                "random_sd": random_sd,
                "margin": float(row["selected_minus_random_margin"].replace("+", "")),
                "folds": int(row["selected_gt_random_folds"]),
            }
    return rows


def load_old_cell_fragment_margin() -> pd.DataFrame:
    return pd.read_csv(OLD_CELL)[["cell", "Chemical fragment"]].rename(
        columns={"Chemical fragment": "old_fragment_margin"}
    )


def load_new_overall() -> dict[str, float]:
    payload = json.loads(NEW_OVERALL.read_text(encoding="utf-8"))
    with NEW_CELL.open(newline="") as handle:
        df = pd.read_csv(handle)
    return {
        "selected": float(df["fragment_selected_logit_drop"].mean()),
        "selected_sd": float(df["fragment_selected_logit_drop"].std(ddof=1)),
        "random": float(df["fragment_random_logit_drop"].mean()),
        "random_sd": float(df["fragment_random_logit_drop"].std(ddof=1)),
        "margin": float(df["fragment_selected_minus_random_logit_drop"].mean()),
        "identical_selected_random": int(payload["identical_selected_random"]),
        "identical_selected_random_frac": float(payload["identical_selected_random_frac"]),
        "same_size_frac": float(payload["size_match_frac"]),
        "same_size_n": int(payload["random_fragment_path_counts"]["same_size_exclude_selected"]),
        "closest_size_n": int(payload["random_fragment_path_counts"]["closest_size_exclude_selected"]),
        "n_events": int(payload["n_events"]),
    }


def load_new_cell_fragment_margin() -> pd.DataFrame:
    df = pd.read_csv(NEW_CELL)
    return df.groupby("cell", as_index=False)["fragment_selected_minus_random_logit_drop"].mean().rename(
        columns={"fragment_selected_minus_random_logit_drop": "new_fragment_margin"}
    )


def clean_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#AEB8C2")
    ax.tick_params(colors=COLORS["muted"], labelsize=7)
    ax.grid(axis="y", color=COLORS["grid"], lw=0.7, zorder=0)


def panel_label(ax, letter: str, title: str):
    ax.text(-0.05, 1.08, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(0.04, 1.075, title, transform=ax.transAxes, fontsize=8, fontweight="bold", color=COLORS["ink"], va="top")


def plot_overall(ax, old_overall, new_overall):
    panel_label(ax, "A", "Overall fragment masking")
    clean_axis(ax)
    controls = ["Original\nself-match 42.5%", "Exclude-selected\nself-match 0%"]
    x = np.arange(len(controls))
    width = 0.28

    old = old_overall["Chemical fragment"]
    ax.bar(x[0] - width / 2, old["selected"], width=width, color=COLORS["selected"], edgecolor="#7C2E24", linewidth=0.5, zorder=3)
    ax.bar(x[0] + width / 2, old["random"], width=width, color=COLORS["random"], edgecolor="#25485A", linewidth=0.5, zorder=3)
    ax.errorbar(x[0] - width / 2, old["selected"], yerr=old["selected_sd"], color="#7C2E24", capsize=2.0, lw=0.7, zorder=4)
    ax.errorbar(x[0] + width / 2, old["random"], yerr=old["random_sd"], color="#25485A", capsize=2.0, lw=0.7, zorder=4)
    ax.text(x[0], max(old["selected"], old["random"]) + 0.08, f"margin +{old['margin']:.3f}", ha="center", va="bottom", fontsize=6.5, color=COLORS["ink"])

    ax.bar(x[1] - width / 2, new_overall["selected"], width=width, color=COLORS["selected"], edgecolor="#7C2E24", linewidth=0.5, zorder=3)
    ax.bar(x[1] + width / 2, new_overall["random"], width=width, color=COLORS["random"], edgecolor="#25485A", linewidth=0.5, zorder=3)
    ax.errorbar(x[1] - width / 2, new_overall["selected"], yerr=new_overall["selected_sd"], color="#7C2E24", capsize=2.0, lw=0.7, zorder=4)
    ax.errorbar(x[1] + width / 2, new_overall["random"], yerr=new_overall["random_sd"], color="#25485A", capsize=2.0, lw=0.7, zorder=4)
    ax.text(x[1], max(new_overall["selected"], new_overall["random"]) + 0.08, f"margin +{new_overall['margin']:.3f}", ha="center", va="bottom", fontsize=6.5, color=COLORS["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels(controls, fontsize=7.2)
    ax.set_ylabel("Mean absolute logit drop", fontsize=7.2, color=COLORS["muted"])
    ax.set_ylim(0, max(old["selected"], new_overall["selected"]) + 0.7)
    ax.legend(
        handles=[
            Line2D([0], [0], color=COLORS["selected"], lw=6, label="Selected"),
            Line2D([0], [0], color=COLORS["random"], lw=6, label="Random"),
        ],
        loc="upper left",
        frameon=False,
        fontsize=6.8,
        handlelength=1.0,
    )
    ax.text(
        0.03,
        -0.20,
        f"Original self-match = {old_overall['Chemical fragment']['folds']} folds, 42.5% of events; new control: 0 identical events; same-size {new_overall['same_size_frac']:.1%}, closest-size {1 - new_overall['same_size_frac']:.1%}.",
        transform=ax.transAxes,
        fontsize=6.2,
        color=COLORS["muted"],
        va="top",
    )


def plot_cell_margins(ax, old_cell, new_cell):
    panel_label(ax, "B", "Cell-level fragment margin")
    clean_axis(ax)
    cells = ["A375", "A549", "HT29", "MCF7"]
    merged = old_cell.merge(new_cell, on="cell", how="inner").set_index("cell").loc[cells].reset_index()
    x = np.arange(len(cells))
    for idx, row in merged.iterrows():
        color = COLORS[row["cell"]]
        ax.plot([x[idx] - 0.16, x[idx] + 0.16], [row["old_fragment_margin"], row["new_fragment_margin"]], color=color, lw=1.4, alpha=0.9, zorder=2)
        ax.scatter(x[idx] - 0.16, row["old_fragment_margin"], s=28, color="#9AA4B2", edgecolor="white", linewidth=0.55, zorder=3)
        ax.scatter(x[idx] + 0.16, row["new_fragment_margin"], s=34, color=color, edgecolor="white", linewidth=0.55, zorder=4)
        ax.text(x[idx] + 0.16, row["new_fragment_margin"] + 0.03, f"+{row['new_fragment_margin'] - row['old_fragment_margin']:.3f}", ha="center", va="bottom", fontsize=5.9, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(cells, fontsize=7.2)
    ax.set_ylabel("Selected - random logit drop", fontsize=7.2, color=COLORS["muted"])
    ax.set_ylim(0, max(merged["new_fragment_margin"].max(), merged["old_fragment_margin"].max()) + 0.18)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="#9AA4B2", lw=0, markersize=4.8, label="Original control"),
            Line2D([0], [0], marker="o", color=COLORS["new"], lw=0, markersize=5.2, label="Exclude-selected"),
        ],
        loc="upper left",
        frameon=False,
        fontsize=6.6,
        handletextpad=0.3,
    )


def main():
    old_overall = load_old_overall()
    new_overall = load_new_overall()
    old_cell = load_old_cell_fragment_margin()
    new_cell = load_new_cell_fragment_margin()

    fig = plt.figure(figsize=(8.0, 4.15), facecolor="white")
    gs = fig.add_gridspec(
        1,
        2,
        left=0.08,
        right=0.985,
        top=0.89,
        bottom=0.13,
        width_ratios=[1.08, 1.0],
        wspace=0.32,
    )
    fig.suptitle(
        "Original vs exclude-selected fragment controls",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=10.0,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    plot_overall(ax_a, old_overall, new_overall)
    plot_cell_margins(ax_b, old_cell, new_cell)
    for stem in ["figure4_fragment_control_comparison", "figure4_fragment_control_comparison_nmi"]:
        fig.savefig(OUT_DIR / f"{stem}.png", dpi=450)
        fig.savefig(OUT_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
