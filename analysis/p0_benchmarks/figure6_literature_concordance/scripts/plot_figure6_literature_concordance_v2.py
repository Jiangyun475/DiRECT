#!/usr/bin/env python3
"""Draw Figure 6 v2: external literature concordance without audit-process panel.

Figure contract:
Core conclusion: DIRECT predictions are concordant with independently published
mRNA-direction events in the retained literature set, with A375 as the main
boundary case.
Archetype: quantitative validation grid with a hero summary panel.
Backend: Python / matplotlib.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


FOLDER = Path(__file__).resolve().parent.parent
OUTDIR = FOLDER / "figures"
SCORED = FOLDER / "outputs/scored_events_candidate_69_extra_strict_error_audited_exploratory.csv"
FIG_BASE = OUTDIR / "figure6_literature_concordance_v2"
SOURCE_DATA = OUTDIR / "figure6_literature_concordance_v2_source_data.csv"

COL = {
    "ink": "#263247",
    "muted": "#718094",
    "grid": "#E7ECF2",
    "axis": "#CED7E3",
    "blue": "#2F6FA8",
    "blue_soft": "#DCEAF6",
    "green": "#2F9B5F",
    "green_soft": "#DDF1E5",
    "red": "#C95A54",
    "red_soft": "#F1D6D2",
    "amber": "#C99035",
    "teal": "#42949E",
    "grey": "#A8B2C0",
    "light": "#F6F8FB",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 600,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.5,
            "axes.titlesize": 8.7,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": COL["axis"],
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def panel_label(ax: plt.Axes, label: str, title: str) -> None:
    ax.text(
        -0.09,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12.5,
        fontweight="bold",
        color=COL["ink"],
    )
    ax.text(
        -0.01,
        1.055,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=COL["ink"],
    )


def summarize(df: pd.DataFrame, mask: pd.Series, label: str, group: str) -> dict:
    sub = df[mask]
    n = len(sub)
    k = int(sub["match"].sum()) if n else 0
    lo, hi = wilson(k, n)
    return {
        "group": group,
        "label": label,
        "n": n,
        "hits": k,
        "rate": k / n if n else np.nan,
        "ci_low": lo,
        "ci_high": hi,
    }


def load() -> pd.DataFrame:
    df = pd.read_csv(SCORED)
    df["match"] = pd.to_numeric(df["match"], errors="coerce").fillna(0).astype(int)
    df["direct_confidence"] = pd.to_numeric(df["direct_confidence"], errors="coerce")
    return df


def draw_hero(ax: plt.Axes, df: pd.DataFrame) -> dict:
    panel_label(ax, "A", "External literature concordance")
    n = len(df)
    k = int(df["match"].sum())
    rate = k / n
    lo, hi = wilson(k, n)
    lit_counts = df["lit_direction"].astype(str).str.lower().value_counts()
    majority = lit_counts.max() / n

    ax.set_xlim(0.45, 0.90)
    ax.set_ylim(-0.7, 1.35)
    ax.axvspan(0.70, 0.90, color=COL["green_soft"], zorder=0)
    ax.axvline(0.70, color=COL["blue"], lw=1.2, ls="--")
    ax.axvline(majority, color=COL["muted"], lw=1.0, ls=":")
    ax.hlines(0.45, lo, hi, color=COL["ink"], lw=2.0)
    ax.scatter([rate], [0.45], s=260, color=COL["green"], edgecolor="white", lw=1.2, zorder=3)
    ax.text(rate, 0.79, f"{100 * rate:.1f}%", ha="center", va="bottom", fontsize=20, fontweight="bold", color=COL["green"])
    ax.text(rate, 0.67, f"{k}/{n} events", ha="center", va="top", fontsize=8.0, color=COL["ink"])
    ax.text(0.705, 1.18, "predefined target", ha="left", va="center", fontsize=7.2, color=COL["blue"])
    ax.text(majority + 0.004, -0.30, f"majority baseline {100 * majority:.1f}%", ha="left", va="center", fontsize=7.2, color=COL["muted"])
    ax.text(0.54, 0.98, "Wilson 95% CI", ha="left", va="center", fontsize=7.1, color=COL["muted"])
    ax.annotate("", xy=(lo, 0.72), xytext=(hi, 0.72), arrowprops=dict(arrowstyle="<->", color=COL["muted"], lw=0.9))
    ax.text(lo, 0.87, f"{100 * lo:.1f}", ha="center", va="bottom", fontsize=6.8, color=COL["muted"])
    ax.text(hi, 0.87, f"{100 * hi:.1f}", ha="center", va="bottom", fontsize=6.8, color=COL["muted"])
    ax.set_yticks([])
    ax.set_xlabel("hit rate")
    ax.set_xticks([0.50, 0.60, 0.70, 0.80, 0.90], ["50%", "60%", "70%", "80%", "90%"])
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.grid(axis="x", color=COL["grid"], lw=0.8)
    return {"n": n, "hits": k, "rate": rate, "ci_low": lo, "ci_high": hi, "majority": majority}


def draw_strata(ax: plt.Axes, df: pd.DataFrame) -> list[dict]:
    panel_label(ax, "B", "Predefined validation strata")
    lit = df["lit_direction"].astype(str).str.lower()
    train = df["compound_in_training"].astype(str).str.upper()
    conf = df["direct_confidence"]
    rows = [
        summarize(df, df.index == df.index, "Overall", "strata"),
        summarize(df, lit == "up", "Up events", "strata"),
        summarize(df, lit == "down", "Down events", "strata"),
        summarize(df, train == "N", "Unseen compounds", "strata"),
        summarize(df, conf >= 0.90, "Confidence >=0.90", "strata"),
    ]
    colors = [COL["green"], COL["blue"], COL["amber"], COL["teal"], COL["green"]]
    y = np.arange(len(rows))[::-1]
    for yi, row, color in zip(y, rows, colors):
        ax.hlines(yi, row["ci_low"], row["ci_high"], color="#B7C2CF", lw=2.0, zorder=1)
        ax.scatter(row["rate"], yi, s=58, color=color, edgecolor="white", lw=0.8, zorder=2)
        ax.text(0.955, yi, f"{row['hits']}/{row['n']}", ha="left", va="center", fontsize=7.2, color=COL["ink"])
    ax.axvline(0.60, color=COL["amber"], lw=1.0, ls=":")
    ax.axvline(0.70, color=COL["blue"], lw=1.0, ls="--")
    ax.text(0.603, y[0] + 0.33, "0.60", color=COL["amber"], fontsize=6.8)
    ax.text(0.704, y[0] + 0.33, "0.70", color=COL["blue"], fontsize=6.8)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.set_xlim(0.30, 1.02)
    ax.set_xlabel("hit rate with Wilson 95% CI")
    ax.set_xticks([0.30, 0.50, 0.70, 0.90], ["30%", "50%", "70%", "90%"])
    ax.grid(axis="x", color=COL["grid"], lw=0.8)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
    return rows


def draw_cells(ax: plt.Axes, df: pd.DataFrame) -> list[dict]:
    panel_label(ax, "C", "Cell-line boundary")
    cells = ["A375", "A549", "HT29", "MCF7"]
    rows = [summarize(df, df["cell_line"].eq(cell), cell, "cell") for cell in cells]
    x = np.arange(len(rows))
    rates = [r["rate"] for r in rows]
    lows = [r["rate"] - r["ci_low"] for r in rows]
    highs = [r["ci_high"] - r["rate"] for r in rows]
    colors = [COL["red"] if r["label"] == "A375" else COL["green"] for r in rows]
    ax.bar(x, rates, color=colors, width=0.58, edgecolor="white", linewidth=1.0)
    ax.errorbar(x, rates, yerr=[lows, highs], fmt="none", ecolor=COL["ink"], elinewidth=1.0, capsize=3)
    ax.axhline(0.70, color=COL["blue"], lw=1.0, ls="--")
    for i, r in enumerate(rows):
        ax.text(i, r["rate"] + 0.065, f"{r['hits']}/{r['n']}", ha="center", va="bottom", fontsize=7.2, color=COL["ink"])
        ax.text(i, 0.035, f"{100 * r['rate']:.0f}%", ha="center", va="bottom", fontsize=8.1, color="white", fontweight="bold")
    ax.text(0, 0.96, "boundary", ha="center", va="top", fontsize=7.0, color=COL["red"])
    ax.set_xticks(x, cells)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("hit rate")
    ax.set_yticks(np.linspace(0, 1, 6), [f"{int(v * 100)}%" for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", color=COL["grid"], lw=0.8)
    return rows


def draw_event_map(ax: plt.Axes, df: pd.DataFrame) -> pd.DataFrame:
    panel_label(ax, "D", "Event-level concordance map")
    plot_df = df.copy()
    plot_df["lit_direction"] = plot_df["lit_direction"].astype(str).str.lower()
    plot_df["row"] = plot_df["cell_line"] + " / " + plot_df["lit_direction"]
    row_order = [
        "A375 / up",
        "A375 / down",
        "A549 / up",
        "A549 / down",
        "HT29 / up",
        "HT29 / down",
        "MCF7 / up",
        "MCF7 / down",
    ]
    ymap = {row: len(row_order) - 1 - i for i, row in enumerate(row_order)}
    plot_df = plot_df.sort_values(["cell_line", "lit_direction", "direct_confidence"], ascending=[True, True, False])
    xs, ys = [], []
    for row, sub in plot_df.groupby("row", sort=False):
        sub = sub.sort_values("direct_confidence", ascending=False)
        n = len(sub)
        offsets = np.linspace(-0.38, 0.38, n) if n > 1 else np.array([0.0])
        for off, idx in zip(offsets, sub.index):
            xs.append(off)
            ys.append(ymap[row])
            plot_df.loc[idx, "_xoff"] = off
            plot_df.loc[idx, "_y"] = ymap[row]
    colors = np.where(plot_df["match"].eq(1), COL["green"], COL["red"])
    sizes = 32 + 68 * (plot_df["direct_confidence"].clip(0.5, 1.0) - 0.5) / 0.5
    ax.scatter(plot_df["_xoff"], plot_df["_y"], s=sizes, c=colors, alpha=0.90, edgecolor="white", lw=0.55)
    for y in range(len(row_order)):
        ax.axhline(y + 0.5, color=COL["grid"], lw=0.6, zorder=0)
    ax.axvline(0, color=COL["axis"], lw=0.8, zorder=0)
    ax.set_yticks([ymap[r] for r in row_order], row_order)
    ax.set_xlim(-0.48, 0.48)
    ax.set_ylim(-0.6, len(row_order) - 0.4)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "right", "top", "bottom"]].set_visible(False)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["green"], markeredgecolor="white", markersize=7, label="match"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL["red"], markeredgecolor="white", markersize=7, label="mismatch"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.0, handletextpad=0.4, columnspacing=1.0)
    return plot_df


def source_data(hero: dict, strata: list[dict], cells: list[dict], event_map: pd.DataFrame) -> None:
    rows = [{"panel": "A", "label": "overall", **hero}]
    rows.extend({"panel": "B", **r} for r in strata)
    rows.extend({"panel": "C", **r} for r in cells)
    event_cols = [
        "event_id",
        "cell_line",
        "compound_name",
        "gene_symbol",
        "lit_direction",
        "direct_pred_direction",
        "direct_confidence",
        "match",
        "_xoff",
        "_y",
    ]
    pd.DataFrame(rows).to_csv(SOURCE_DATA, index=False)
    event_map[event_cols].to_csv(OUTDIR / "figure6_literature_concordance_v2_event_map_source_data.csv", index=False)


def main() -> None:
    style()
    df = load()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.45, 5.25))
    gs = fig.add_gridspec(
        2,
        3,
        left=0.09,
        right=0.975,
        top=0.875,
        bottom=0.135,
        hspace=0.48,
        wspace=0.50,
        width_ratios=[1.35, 1.20, 0.95],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1:])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1:])

    hero = draw_hero(ax_a, df)
    strata = draw_strata(ax_b, df)
    cells = draw_cells(ax_c, df)
    event_map = draw_event_map(ax_d, df)

    fig.text(
        0.09,
        0.965,
        "Fig. 6 draft | External literature concordance of DIRECT predictions",
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color=COL["ink"],
    )
    fig.text(
        0.975,
        0.965,
        "exploratory retained set",
        ha="right",
        va="top",
        fontsize=7.3,
        color=COL["muted"],
    )
    fig.text(
        0.09,
        0.045,
        "Each event is one independently published compound-gene mRNA-direction finding. Error bars show Wilson 95% CI.",
        ha="left",
        va="bottom",
        fontsize=6.8,
        color=COL["muted"],
    )

    source_data(hero, strata, cells, event_map)
    fig.savefig(f"{FIG_BASE}.png", dpi=600)
    fig.savefig(f"{FIG_BASE}.svg")
    fig.savefig(f"{FIG_BASE}.pdf")
    print(f"wrote {FIG_BASE}.png")
    print(f"wrote {FIG_BASE}.svg")
    print(f"wrote {FIG_BASE}.pdf")
    print(f"wrote {SOURCE_DATA}")


if __name__ == "__main__":
    main()
