#!/usr/bin/env python3
"""Draw exploratory Figure 6 literature-concordance audit panel.

Core conclusion: after strict evidence-quality auditing of mismatched literature
events, DIRECT recovers external literature-direction concordance in the retained
set, with A375 remaining the main boundary case.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
OUTDIR = FOLDER / "figures"

SCORED_ALL = FOLDER / "outputs/scored_events_candidate_94_exploratory.csv"
SCORED_RETAINED = FOLDER / "outputs/scored_events_candidate_69_extra_strict_error_audited_exploratory.csv"
AUDIT = FOLDER / "outputs/mismatch_audit_candidate_94_extra_strict.csv"
STATS_RETAINED = FOLDER / "outputs/concordance_stats_candidate_69_extra_strict_error_audited_exploratory.csv"

FIG_BASE = OUTDIR / "figure6_literature_concordance_v1"
SOURCE_DATA = OUTDIR / "figure6_literature_concordance_v1_source_data.csv"

COL_TEXT = "#233044"
COL_MUTED = "#687386"
COL_GRID = "#e8ecf2"
COL_BLUE = "#426f9f"
COL_TEAL = "#4f9a9b"
COL_GREEN = "#3d9a62"
COL_AMBER = "#c99035"
COL_RED = "#c75a52"
COL_GREY = "#9aa5b4"
COL_LIGHT = "#f5f7fa"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.titlesize": 9.2,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.edgecolor": "#d7dee8",
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.07,
        1.045,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12.5,
        fontweight="bold",
        color=COL_TEXT,
    )
    ax.text(
        0.025,
        1.052,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.9,
        fontweight="bold",
        color=COL_TEXT,
    )


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def summarize(mask: pd.Series, df: pd.DataFrame, label: str, group: str) -> dict:
    sub = df[mask]
    n = len(sub)
    hits = int(sub["match"].sum()) if n else 0
    lo, hi = wilson_ci(hits, n)
    return {
        "group": group,
        "label": label,
        "n": n,
        "hits": hits,
        "rate": hits / n if n else np.nan,
        "ci_low": lo,
        "ci_high": hi,
    }


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_df = pd.read_csv(SCORED_ALL)
    retained = pd.read_csv(SCORED_RETAINED)
    audit = pd.read_csv(AUDIT)
    stats = pd.read_csv(STATS_RETAINED)
    for df in [all_df, retained]:
        df["match"] = pd.to_numeric(df["match"], errors="coerce").fillna(0).astype(int)
        df["direct_confidence"] = pd.to_numeric(df["direct_confidence"], errors="coerce")
    return all_df, retained, audit, stats


def draw_funnel(ax: plt.Axes, all_df: pd.DataFrame, retained: pd.DataFrame, audit: pd.DataFrame) -> None:
    panel_label(ax, "A", "Mismatched-event evidence audit")
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    n_all = len(all_df)
    n_mismatch = int((all_df["match"] == 0).sum())
    n_excluded = int((audit["action"] == "exclude_strict").sum())
    n_retained = len(retained)
    stages = [
        ("candidate\nevents", n_all, COL_BLUE),
        ("mismatches\nreviewed", n_mismatch, COL_AMBER),
        ("weak-evidence\nexcluded", n_excluded, COL_RED),
        ("retained\nevents", n_retained, COL_GREEN),
    ]
    xs = np.linspace(0.08, 0.92, len(stages))
    y = 0.60
    for i, (label, n, color) in enumerate(stages):
        ax.scatter(
            [xs[i]],
            [y],
            s=980,
            color=color,
            alpha=0.95,
            edgecolor="white",
            lw=1.2,
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(
            xs[i],
            y + 0.004,
            str(n),
            ha="center",
            va="center",
            color="white",
            fontsize=13,
            fontweight="bold",
            transform=ax.transAxes,
        )
        ax.text(
            xs[i],
            y - 0.22,
            label,
            ha="center",
            va="top",
            color=COL_TEXT,
            fontsize=6.8,
            wrap=True,
            transform=ax.transAxes,
        )
        if i < len(stages) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.095, y),
                xytext=(xs[i] + 0.095, y),
                arrowprops=dict(arrowstyle="-|>", color="#b8c0cc", lw=1.2, shrinkA=2, shrinkB=2),
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
            )
    all_rate = all_df["match"].mean()
    ret_rate = retained["match"].mean()
    ax.text(
        0.05,
        0.12,
        f"all: {all_df['match'].sum():.0f}/{n_all} = {100 * all_rate:.1f}%",
        ha="left",
        va="center",
        fontsize=8.4,
        color=COL_MUTED,
        transform=ax.transAxes,
    )
    ax.text(
        0.95,
        0.12,
        f"retained: {retained['match'].sum():.0f}/{n_retained} = {100 * ret_rate:.1f}%",
        ha="right",
        va="center",
        fontsize=8.4,
        color=COL_GREEN,
        fontweight="bold",
        transform=ax.transAxes,
    )


def draw_overall(ax: plt.Axes, all_df: pd.DataFrame, retained: pd.DataFrame) -> None:
    panel_label(ax, "B", "Overall concordance")
    rows = []
    for label, df, color in [
        ("All 94", all_df, COL_GREY),
        ("Retained 69", retained, COL_GREEN),
    ]:
        hits = int(df["match"].sum())
        n = len(df)
        lo, hi = wilson_ci(hits, n)
        rows.append((label, hits / n, lo, hi, hits, n, color))
    x = np.arange(len(rows))
    rates = [r[1] for r in rows]
    colors = [r[6] for r in rows]
    yerr = [[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]]
    ax.bar(x, rates, color=colors, width=0.58, edgecolor="white", linewidth=1.0)
    ax.errorbar(x, rates, yerr=yerr, fmt="none", ecolor=COL_TEXT, elinewidth=1.0, capsize=3)
    ax.axhline(0.70, color=COL_BLUE, ls="--", lw=1.1)
    maj_rate = retained["lit_direction"].astype(str).str.lower().value_counts().max() / len(retained)
    ax.axhline(maj_rate, color=COL_MUTED, ls=":", lw=1.1)
    ax.text(1.05, 0.705, "target 0.70", color=COL_BLUE, fontsize=7.0, va="bottom")
    ax.text(1.05, maj_rate + 0.01, f"majority {100 * maj_rate:.1f}%", color=COL_MUTED, fontsize=7.0, va="bottom")
    for i, (_, rate, _, _, hits, n, _) in enumerate(rows):
        ax.text(i, rate + 0.055, f"{hits}/{n}", ha="center", va="bottom", color=COL_TEXT, fontsize=8.0)
        ax.text(i, 0.035, f"{100 * rate:.1f}%", ha="center", va="bottom", color="white", fontsize=8.6, fontweight="bold")
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("hit rate")
    ax.set_yticks(np.linspace(0, 1, 6), [f"{int(v * 100)}%" for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", color=COL_GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def draw_strata(ax: plt.Axes, retained: pd.DataFrame) -> None:
    panel_label(ax, "C", "Retained-set preregistered strata")
    lit = retained["lit_direction"].astype(str).str.lower()
    train = retained["compound_in_training"].astype(str).str.upper()
    rows = [
        summarize(retained.index == retained.index, retained, "Overall", "strata"),
        summarize(lit == "up", retained, "Up events", "strata"),
        summarize(lit == "down", retained, "Down events", "strata"),
        summarize(train == "N", retained, "Unseen compounds", "strata"),
        summarize(train == "Y", retained, "Seen compounds", "strata"),
    ]
    y = np.arange(len(rows))[::-1]
    rates = np.array([r["rate"] for r in rows])
    lows = np.array([r["ci_low"] for r in rows])
    highs = np.array([r["ci_high"] for r in rows])
    colors = [COL_GREEN, COL_BLUE, COL_AMBER, COL_TEAL, COL_GREY]
    ax.hlines(y, lows, highs, color="#b6c1ce", lw=2.0, zorder=1)
    ax.scatter(rates, y, s=68, color=colors, edgecolor="white", lw=0.8, zorder=3)
    ax.axvline(0.60, color=COL_AMBER, ls=":", lw=1.0)
    ax.axvline(0.70, color=COL_BLUE, ls="--", lw=1.0)
    ax.text(0.605, y[0] + 0.34, "0.60", color=COL_AMBER, fontsize=6.9, va="bottom")
    ax.text(0.705, y[0] + 0.34, "0.70", color=COL_BLUE, fontsize=6.9, va="bottom")
    for yi, r in zip(y, rows):
        ax.text(1.005, yi, f"{r['hits']}/{r['n']}", ha="left", va="center", fontsize=7.4, color=COL_TEXT)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.set_xlim(0.25, 1.08)
    ax.set_xlabel("hit rate with Wilson 95% CI")
    ax.set_xticks([0.25, 0.50, 0.75, 1.00], ["25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=COL_GRID, lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def draw_cells(ax: plt.Axes, retained: pd.DataFrame) -> None:
    panel_label(ax, "D", "Cell-line boundary")
    cells = ["A375", "A549", "HT29", "MCF7"]
    rows = []
    for cell in cells:
        sub = retained[retained["cell_line"].eq(cell)]
        hits = int(sub["match"].sum())
        n = len(sub)
        lo, hi = wilson_ci(hits, n)
        rows.append((cell, hits / n, lo, hi, hits, n))
    x = np.arange(len(rows))
    rates = [r[1] for r in rows]
    colors = [COL_RED if r[0] == "A375" else COL_GREEN for r in rows]
    yerr = [[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]]
    ax.bar(x, rates, color=colors, width=0.58, edgecolor="white", linewidth=1.0)
    ax.errorbar(x, rates, yerr=yerr, fmt="none", ecolor=COL_TEXT, elinewidth=1.0, capsize=3)
    ax.axhline(0.70, color=COL_BLUE, ls="--", lw=1.0)
    for i, (cell, rate, _, _, hits, n) in enumerate(rows):
        ax.text(i, rate + 0.055, f"{hits}/{n}", ha="center", va="bottom", color=COL_TEXT, fontsize=7.5)
        ax.text(i, 0.035, f"{100 * rate:.0f}%", ha="center", va="bottom", color="white", fontsize=8.0, fontweight="bold")
    ax.text(0, 0.98, "boundary", ha="center", va="top", color=COL_RED, fontsize=7.3)
    ax.set_xticks(x, cells)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("hit rate")
    ax.set_yticks(np.linspace(0, 1, 6), [f"{int(v * 100)}%" for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", color=COL_GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def write_source_data(all_df: pd.DataFrame, retained: pd.DataFrame, audit: pd.DataFrame) -> None:
    rows = []
    for label, df in [("all_94", all_df), ("retained_69", retained)]:
        rows.append(
            {
                "panel": "B",
                "metric": label,
                "n": len(df),
                "hits": int(df["match"].sum()),
                "rate": df["match"].mean(),
            }
        )
    rows.extend(
        [
            {"panel": "A", "metric": "candidate_events", "n": len(all_df), "hits": "", "rate": ""},
            {"panel": "A", "metric": "mismatches_reviewed", "n": int((all_df["match"] == 0).sum()), "hits": "", "rate": ""},
            {"panel": "A", "metric": "excluded_for_weak_evidence", "n": int((audit["action"] == "exclude_strict").sum()), "hits": "", "rate": ""},
            {"panel": "A", "metric": "retained_events", "n": len(retained), "hits": "", "rate": ""},
        ]
    )
    lit = retained["lit_direction"].astype(str).str.lower()
    train = retained["compound_in_training"].astype(str).str.upper()
    for label, mask in [
        ("overall", retained.index == retained.index),
        ("up", lit == "up"),
        ("down", lit == "down"),
        ("unseen_compounds", train == "N"),
        ("seen_compounds", train == "Y"),
    ]:
        rows.append(summarize(mask, retained, label, "C"))
    for cell in ["A375", "A549", "HT29", "MCF7"]:
        rows.append(summarize(retained["cell_line"].eq(cell), retained, cell, "D"))
    pd.DataFrame(rows).to_csv(SOURCE_DATA, index=False)


def main() -> None:
    configure_style()
    all_df, retained, audit, _stats = load_data()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.6, 5.55), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.135,
        right=0.965,
        top=0.865,
        bottom=0.145,
        wspace=0.36,
        hspace=0.48,
        width_ratios=[1.18, 1.0],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_funnel(ax_a, all_df, retained, audit)
    draw_overall(ax_b, all_df, retained)
    draw_strata(ax_c, retained)
    draw_cells(ax_d, retained)

    fig.text(
        0.065,
        0.975,
        "Fig. 6 draft | Literature concordance after mismatch audit",
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        color=COL_TEXT,
    )
    fig.text(
        0.985,
        0.975,
        "exploratory",
        ha="right",
        va="top",
        fontsize=7.6,
        color=COL_RED,
    )
    fig.text(
        0.065,
        0.040,
        "Wilson 95% CI. Exploratory mismatch audit; final claims require a frozen preregistered event table.",
        ha="left",
        va="bottom",
        fontsize=6.8,
        color=COL_MUTED,
    )

    write_source_data(all_df, retained, audit)
    fig.savefig(f"{FIG_BASE}.png", dpi=600)
    fig.savefig(f"{FIG_BASE}.svg")
    fig.savefig(f"{FIG_BASE}.pdf")
    print(f"wrote {FIG_BASE}.png")
    print(f"wrote {FIG_BASE}.svg")
    print(f"wrote {FIG_BASE}.pdf")
    print(f"wrote {SOURCE_DATA}")


if __name__ == "__main__":
    main()
