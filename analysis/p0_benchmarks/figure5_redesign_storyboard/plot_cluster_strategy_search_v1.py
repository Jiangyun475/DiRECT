#!/usr/bin/env python3
"""Plot strategy-search summary for Figure 5 chemical cluster redesign."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
SEARCH = HERE / "outputs_v1/cluster_strategy_search_v1"
FIG = HERE / "figures_v4"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {
    "fragment": "#4D7F6F",
    "scaffold": "#B84D32",
    "compound": "#4E79A7",
    "family": "#8C6D9F",
    "muted": "#666666",
    "grid": "#E7E7E7",
}


def strategy_color(unit: str) -> str:
    if "fragment" in unit:
        return COLORS["fragment"]
    if "scaffold" in unit:
        return COLORS["scaffold"]
    if "compound" in unit:
        return COLORS["compound"]
    return COLORS["family"]


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    ax.tick_params(labelsize=7)


def main() -> None:
    summary = pd.read_csv(SEARCH / "strategy_comparison_summary.csv")
    strict = pd.read_csv(SEARCH / "strategy_strict_interpretable_summary.csv")
    merged = summary.merge(strict, on="strategy", how="left", suffixes=("", "_strict"))
    merged["panel_min_hit_strict"] = merged["panel_min_hit"].fillna(0)
    merged["label"] = merged["strategy"].str.replace("_", "\n", regex=False)
    merged = merged.sort_values("composite_score", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6), constrained_layout=True)
    y = np.arange(len(merged))
    colors = [strategy_color(u) for u in merged["unit"]]

    axes[0].barh(y, merged["composite_score"], color=colors, height=0.62)
    axes[0].set_yticks(y, merged["label"])
    axes[0].set_xlabel("initial composite score")
    axes[0].set_title("Strategy score", loc="left", fontweight="bold")
    style_axis(axes[0])

    axes[1].barh(y, merged["event_coverage"] * 100, color=colors, height=0.62)
    axes[1].set_yticks(y, [])
    axes[1].set_xlabel("assigned event coverage (%)")
    axes[1].set_title("Coverage", loc="left", fontweight="bold")
    style_axis(axes[1])

    axes[2].barh(y, merged["panel_min_hit_strict"] * 100, color=colors, height=0.62)
    axes[2].set_yticks(y, [])
    axes[2].set_xlabel("strict 2-up/2-down panel min ChEMBL hit (%)")
    axes[2].set_title("Strict panel traceability", loc="left", fontweight="bold")
    style_axis(axes[2])
    axes[2].axvline(20, color="#444444", linewidth=0.8, linestyle="--")
    axes[2].text(20.5, len(merged) - 0.2, "20%", fontsize=7, color=COLORS["muted"], va="top")

    fig.savefig(FIG / "supp_figure5_cluster_strategy_search_v1.png", dpi=350)
    fig.savefig(FIG / "supp_figure5_cluster_strategy_search_v1.pdf")
    plt.close(fig)
    print(f"Wrote {FIG / 'supp_figure5_cluster_strategy_search_v1.png'}")


if __name__ == "__main__":
    main()
