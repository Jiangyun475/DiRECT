#!/usr/bin/env python3
"""Draw Figure 6 v5 from the minimally cleaned 78-event literature set."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
FOLDER = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_literature_concordance"
FILTERED = (
    ROOT
    / "05_BASELINES_ABLATIONS/paper_me/SI_literature_validation_90"
    / "rebuild_20260723/filtered_original90_78"
)
INPUT = FILTERED / "original90_filtered_78_scored.csv"
REMOVED = FILTERED / "original90_removed_12_events.csv"
FIG_DIR = FOLDER / "figures"
FILTERED_FIG_DIR = FILTERED / "figures"
OUT_BASENAME = "figure6_literature_concordance_filtered78_v5"


PAL = {
    "blue": "#253494",
    "blue2": "#225AA6",
    "teal": "#1F82B9",
    "cyan": "#37ACC3",
    "cyan2": "#48B9C3",
    "green": "#A9D98E",
    "pale": "#E6F5B2",
    "soft": "#E8EDF2",
    "gold": "#E4B34B",
    "red": "#C75D52",
    "ink": "#2F3437",
    "muted": "#667078",
    "grid": "#E5E5E5",
    "edge": "#40464A",
    "box_edge": "#CFD5DB",
    "white": "#FFFFFF",
}

CELL_COLORS = {
    "A375": PAL["blue"],
    "A549": PAL["teal"],
    "HT29": PAL["cyan"],
    "MCF7": PAL["green"],
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    half /= denom
    return center - half, center + half


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(INPUT, dtype={"pmid": str})
    removed = pd.read_csv(REMOVED, dtype={"pmid": str})
    df["match"] = pd.to_numeric(df["match"], errors="raise").astype(int)
    df["direct_confidence"] = pd.to_numeric(
        df["direct_confidence"], errors="raise"
    )
    return df, removed


def panel_title(ax: plt.Axes, label: str, title: str) -> None:
    ax.set_title(
        f"({label})  {title}",
        loc="left",
        fontsize=11.4,
        fontweight="bold",
        color=PAL["ink"],
        pad=11,
    )


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = PAL["box_edge"],
    fontsize: float = 8.2,
    weight: str = "normal",
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=0.9,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=PAL["ink"],
        linespacing=1.22,
    )


def arrow(ax: plt.Axes, x1: float, x2: float, y: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y),
            (x2, y),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.0,
            color=PAL["edge"],
            shrinkA=2,
            shrinkB=2,
        )
    )


def segmented_bar(
    ax: plt.Axes,
    *,
    y: float,
    title: str,
    labels: list[str],
    values: list[int],
    colors: list[str],
    total: int,
) -> None:
    ax.text(
        0.02,
        y + 0.092,
        title,
        fontsize=8.3,
        fontweight="bold",
        color=PAL["ink"],
        ha="left",
        va="center",
    )
    x0, width, height = 0.02, 0.96, 0.055
    cursor = x0
    for label, value, color in zip(labels, values, colors):
        part = width * value / total
        ax.add_patch(
            Rectangle(
                (cursor, y),
                part,
                height,
                facecolor=color,
                edgecolor=PAL["white"],
                linewidth=0.9,
            )
        )
        if part >= 0.105:
            text_color = PAL["white"] if color not in (PAL["green"], PAL["pale"]) else PAL["ink"]
            ax.text(
                cursor + part / 2,
                y + height / 2,
                f"{label}  {value}",
                ha="center",
                va="center",
                fontsize=7.4,
                fontweight="bold",
                color=text_color,
            )
        else:
            ax.text(
                cursor + part / 2,
                y - 0.025,
                f"{label} {value}",
                ha="center",
                va="top",
                fontsize=6.8,
                color=PAL["ink"],
            )
        cursor += part


def draw_panel_a(ax: plt.Axes, df: pd.DataFrame, removed: pd.DataFrame) -> None:
    panel_title(ax, "a", "Evidence review and analysis-set composition")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rounded_box(
        ax,
        0.02,
        0.69,
        0.235,
        0.20,
        "Original curated set\n90 events · 44 papers",
        facecolor="#F7FAFC",
        fontsize=8.5,
        weight="bold",
    )
    rounded_box(
        ax,
        0.355,
        0.65,
        0.29,
        0.28,
        "Primary-evidence review\n\n4 incorrect events removed\n8 unresolved events removed",
        facecolor="#FFF9E8",
        edgecolor="#D9C27B",
        fontsize=7.9,
    )
    rounded_box(
        ax,
        0.745,
        0.69,
        0.235,
        0.20,
        "Analysis set\n78 events · 40 papers",
        facecolor="#E7F5F4",
        edgecolor=PAL["cyan2"],
        fontsize=8.5,
        weight="bold",
    )
    arrow(ax, 0.267, 0.345, 0.79)
    arrow(ax, 0.657, 0.735, 0.79)

    incorrect_n = int((removed["evidence_status"] == "exclude").sum())
    unresolved_n = len(removed) - incorrect_n
    if (incorrect_n, unresolved_n) != (4, 8):
        raise RuntimeError("Expected four incorrect and eight unresolved events")

    direction = df["lit_direction"].value_counts()
    cells = (
        df["cell_line"]
        .value_counts()
        .reindex(["A375", "A549", "HT29", "MCF7"])
    )
    compound = df["compound_in_training"].value_counts()

    segmented_bar(
        ax,
        y=0.46,
        title="Reported direction",
        labels=["Up", "Down"],
        values=[int(direction["up"]), int(direction["down"])],
        colors=[PAL["teal"], PAL["blue"]],
        total=len(df),
    )
    segmented_bar(
        ax,
        y=0.255,
        title="Cell line",
        labels=["A375", "A549", "HT29", "MCF7"],
        values=[int(cells[x]) for x in ["A375", "A549", "HT29", "MCF7"]],
        colors=[CELL_COLORS[x] for x in ["A375", "A549", "HT29", "MCF7"]],
        total=len(df),
    )
    segmented_bar(
        ax,
        y=0.05,
        title="Compound status",
        labels=["Training-excluded", "Overlap"],
        values=[int(compound["N"]), int(compound["Y"])],
        colors=[PAL["cyan2"], PAL["pale"]],
        total=len(df),
    )


def draw_panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    panel_title(ax, "b", "Literature–DIRECT direction agreement")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ct = pd.crosstab(df["lit_direction"], df["direct_pred_direction"])
    up_up = int(ct.loc["up", "up"])
    up_down = int(ct.loc["up", "down"])
    down_up = int(ct.loc["down", "up"])
    down_down = int(ct.loc["down", "down"])
    n_up, n_down = up_up + up_down, down_up + down_down
    hits, n = up_up + down_down, len(df)

    ax.text(
        0.48,
        0.94,
        "DIRECT prediction",
        ha="center",
        va="center",
        fontsize=8.7,
        fontweight="bold",
        color=PAL["ink"],
    )
    ax.text(0.37, 0.855, "Up", ha="center", fontsize=8.1, color=PAL["ink"])
    ax.text(0.61, 0.855, "Down", ha="center", fontsize=8.1, color=PAL["ink"])
    ax.text(
        0.165,
        0.65,
        f"Literature up\n(n = {n_up})",
        ha="right",
        va="center",
        fontsize=8.0,
        linespacing=1.2,
        color=PAL["ink"],
    )
    ax.text(
        0.165,
        0.33,
        f"Literature down\n(n = {n_down})",
        ha="right",
        va="center",
        fontsize=8.0,
        linespacing=1.2,
        color=PAL["ink"],
    )

    x0, y0, cw, ch = 0.22, 0.14, 0.24, 0.32
    matrix = [
        (x0, y0 + ch, PAL["teal"], up_up, "match", PAL["white"]),
        (x0 + cw, y0 + ch, "#F2E7C7", up_down, "mismatch", PAL["ink"]),
        (x0, y0, "#F2E7C7", down_up, "mismatch", PAL["ink"]),
        (x0 + cw, y0, PAL["blue"], down_down, "match", PAL["white"]),
    ]
    for x, y, color, value, label, text_color in matrix:
        ax.add_patch(
            Rectangle(
                (x, y),
                cw,
                ch,
                facecolor=color,
                edgecolor=PAL["white"],
                linewidth=1.5,
            )
        )
        ax.text(
            x + cw / 2,
            y + ch / 2 + 0.035,
            str(value),
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold",
            color=text_color,
        )
        ax.text(
            x + cw / 2,
            y + ch / 2 - 0.065,
            label,
            ha="center",
            va="center",
            fontsize=7.2,
            color=text_color,
        )
    ax.add_patch(
        Rectangle(
            (x0, y0),
            2 * cw,
            2 * ch,
            facecolor="none",
            edgecolor=PAL["box_edge"],
            linewidth=0.9,
        )
    )

    ax.plot([0.75, 0.75], [0.14, 0.79], color=PAL["box_edge"], lw=0.9)
    metrics = [
        ("Overall", hits, n, PAL["blue2"]),
        ("Reported up", up_up, n_up, PAL["teal"]),
        ("Reported down", down_down, n_down, PAL["blue"]),
    ]
    for (label, correct, total, color), y in zip(metrics, [0.72, 0.49, 0.26]):
        ax.text(
            0.79,
            y,
            label,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=PAL["ink"],
        )
        ax.text(
            0.79,
            y - 0.085,
            f"{correct}/{total}  ({100 * correct / total:.1f}%)",
            ha="left",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=color,
        )


def summarize(df: pd.DataFrame, label: str, mask: pd.Series) -> dict[str, object]:
    subset = df.loc[mask]
    n = len(subset)
    hits = int(subset["match"].sum())
    low, high = wilson_ci(hits, n)
    return {
        "label": label,
        "n": n,
        "hits": hits,
        "rate": hits / n,
        "low": low,
        "high": high,
    }


def forest_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    rows = [
        summarize(df, "Overall", pd.Series(True, index=df.index)),
        summarize(df, "Reported up", df["lit_direction"].eq("up")),
        summarize(df, "Reported down", df["lit_direction"].eq("down")),
    ]
    for cell in ["A375", "A549", "HT29", "MCF7"]:
        rows.append(summarize(df, cell, df["cell_line"].eq(cell)))
    return rows


def draw_panel_c(
    fig: plt.Figure,
    subgrid: mpl.gridspec.SubplotSpec,
    df: pd.DataFrame,
) -> None:
    grid = subgrid.subgridspec(
        1,
        3,
        width_ratios=[0.27, 0.55, 0.28],
        wspace=0.03,
    )
    ax_l = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1])
    ax_r = fig.add_subplot(grid[0, 2])
    panel_title(ax_l, "c", "Concordance across directions and cell lines")

    rows = forest_rows(df)
    y = np.arange(len(rows), 0, -1)
    colors = [
        PAL["blue2"],
        PAL["teal"],
        PAL["blue"],
        CELL_COLORS["A375"],
        CELL_COLORS["A549"],
        CELL_COLORS["HT29"],
        CELL_COLORS["MCF7"],
    ]

    for table_ax in (ax_l, ax_r):
        table_ax.set_xlim(0, 1)
        table_ax.set_ylim(0.35, 7.75)
        table_ax.axis("off")

    ax_l.text(
        0.00,
        7.45,
        "Group",
        fontsize=8.1,
        fontweight="bold",
        color=PAL["muted"],
        ha="left",
    )
    ax_l.text(
        0.76,
        7.45,
        "n/N",
        fontsize=8.1,
        fontweight="bold",
        color=PAL["muted"],
        ha="left",
    )
    ax_r.text(
        0.02,
        7.45,
        "Concordance (95% CI)",
        fontsize=8.1,
        fontweight="bold",
        color=PAL["muted"],
        ha="left",
    )

    ax.set_xlim(30, 100)
    ax.set_ylim(0.35, 7.75)
    ax.axvline(
        50,
        color="#9AA1A7",
        linewidth=0.9,
        linestyle=(0, (4, 3)),
        zorder=0,
    )
    ax.text(
        50,
        7.42,
        "50%",
        fontsize=7.4,
        color=PAL["muted"],
        ha="center",
        va="center",
    )
    ax.set_yticks([])
    ax.set_xlabel("Direction concordance (%)", fontsize=9.2, labelpad=8)
    ax.set_xticks(np.arange(30, 101, 10))
    ax.set_xticklabels([f"{value}%" for value in np.arange(30, 101, 10)])
    ax.tick_params(axis="x", labelsize=8.0, length=3)
    ax.grid(axis="x", color=PAL["grid"], linewidth=0.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(PAL["edge"])

    for axis in (ax_l, ax, ax_r):
        axis.axhline(4.5, color=PAL["grid"], lw=0.9)

    for index, (row, yy, color) in enumerate(zip(rows, y, colors)):
        rate = 100 * float(row["rate"])
        low = 100 * float(row["low"])
        high = 100 * float(row["high"])
        weight = "bold" if index <= 2 else "normal"
        ax.errorbar(
            rate,
            yy,
            xerr=[[rate - low], [high - rate]],
            fmt="o",
            markersize=6.1 if index == 0 else 5.3,
            color=color,
            ecolor=color,
            elinewidth=1.45 if index == 0 else 1.15,
            capsize=3.2,
            capthick=1.0,
            zorder=3,
        )
        ax_l.text(
            0.00,
            yy,
            str(row["label"]),
            fontsize=8.5,
            fontweight=weight,
            color=color if index <= 2 else PAL["ink"],
            ha="left",
            va="center",
        )
        ax_l.text(
            0.76,
            yy,
            f"{int(row['hits'])}/{int(row['n'])}",
            fontsize=8.5,
            fontweight=weight,
            color=color if index <= 2 else PAL["ink"],
            ha="left",
            va="center",
        )
        ax_r.text(
            0.02,
            yy,
            f"{rate:.1f}%  ({low:.1f}–{high:.1f})",
            fontsize=8.4,
            fontweight=weight,
            color=color if index <= 2 else PAL["ink"],
            ha="left",
            va="center",
        )


def write_source_data(df: pd.DataFrame, removed: pd.DataFrame) -> None:
    event_columns = [
        "event_id",
        "cell_line",
        "pmid",
        "compound_name",
        "gene_symbol",
        "readout_type",
        "lit_direction",
        "direct_pred_direction",
        "direct_confidence",
        "match",
        "compound_in_training",
        "fig_table_ref",
    ]
    summary = pd.DataFrame(forest_rows(df))
    summary["rate_pct"] = 100 * summary["rate"].astype(float)
    summary["ci95_low_pct"] = 100 * summary["low"].astype(float)
    summary["ci95_high_pct"] = 100 * summary["high"].astype(float)
    screening = pd.DataFrame(
        [
            {"stage": "Original curated table", "event_count": 90, "paper_count": 44},
            {
                "stage": "Incorrect events removed",
                "event_count": int((removed["evidence_status"] == "exclude").sum()),
                "paper_count": np.nan,
            },
            {
                "stage": "Unresolved events removed",
                "event_count": int((removed["evidence_status"] != "exclude").sum()),
                "paper_count": np.nan,
            },
            {
                "stage": "Analysis set",
                "event_count": len(df),
                "paper_count": df["pmid"].nunique(),
            },
        ]
    )
    for directory in (FIG_DIR, FILTERED_FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        df[event_columns].to_csv(
            directory / f"{OUT_BASENAME}_source_data.csv", index=False
        )
        summary.to_csv(
            directory / f"{OUT_BASENAME}_summary_source_data.csv", index=False
        )
        screening.to_csv(
            directory / f"{OUT_BASENAME}_screening_source_data.csv", index=False
        )


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )
    df, removed = load_data()
    if len(df) != 78 or df["pmid"].nunique() != 40:
        raise RuntimeError("Figure 6 v5 requires 78 events from 40 papers")
    write_source_data(df, removed)

    fig = plt.figure(figsize=(13.3, 8.7), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.05, 0.95],
        height_ratios=[0.94, 1.06],
        left=0.055,
        right=0.965,
        top=0.955,
        bottom=0.085,
        wspace=0.18,
        hspace=0.27,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    draw_panel_a(ax_a, df, removed)
    draw_panel_b(ax_b, df)
    draw_panel_c(fig, grid[1, :], df)
    fig.text(
        0.51,
        0.027,
        "Supportive retrospective analysis of 78 evidence-supported mRNA direction events from 40 publications; error bars are Wilson 95% confidence intervals.",
        fontsize=8.1,
        color=PAL["muted"],
        ha="center",
        va="center",
    )

    for directory in (FIG_DIR, FILTERED_FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / OUT_BASENAME
        fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
        fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(FIG_DIR / f"{OUT_BASENAME}.png")
    print(FILTERED_FIG_DIR / f"{OUT_BASENAME}.png")


if __name__ == "__main__":
    main()
