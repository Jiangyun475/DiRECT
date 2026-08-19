#!/usr/bin/env python3
"""Clean Figure 6: literature-supported DIRECT case panel.

The figure is designed to communicate one message:
high-confidence DIRECT nominations can be paired with exact-cell literature
support and input-level perturbation explanations. It is a case/evidence panel,
not an external accuracy benchmark.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch


OUT = Path(__file__).resolve().parent
PANEL = OUT / "figure6_external_key_chemical_panel_v3_balanced_explainable.csv"
PNG = OUT / "figure6_literature_supported_direct_panel_v3_balanced_map.png"
PDF = OUT / "figure6_literature_supported_direct_panel_v3_balanced_map.pdf"
SCATTER_PNG = OUT / "figure6_literature_supported_direct_panel_v3_balanced_scatter.png"
SCATTER_PDF = OUT / "figure6_literature_supported_direct_panel_v3_balanced_scatter.pdf"
LEGEND = OUT / "FIGURE6_LITERATURE_SUPPORTED_PANEL_V3_LEGEND_CN.md"

INK = "#22313f"
MUTED = "#68798b"
GRID = "#dde4ed"
BG = "#ffffff"
BLUE = "#3f6fa9"
TEAL = "#1b9e77"
ORANGE = "#d95f02"
PURPLE = "#7b61a8"
RED = "#c83b3b"
DOWN = "#386cb0"
LIGHT_BLUE = "#d9e6f5"
LIGHT_TEAL = "#d8efe8"
LIGHT_ORANGE = "#f5e3d2"

DIRECTION_COLORS = {"up": RED, "down": DOWN}


def label(ax, letter: str, title: str) -> None:
    ax.text(
        -0.04,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color=INK,
        va="bottom",
    )
    ax.text(
        0.04,
        1.08,
        title,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=INK,
        va="bottom",
    )


def clean(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def card(ax, xy, wh, title, value, subtitle, color, face) -> None:
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        transform=ax.transAxes,
        fc=face,
        ec="none",
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.035,
        y + 0.135,
        value,
        transform=ax.transAxes,
        fontsize=23,
        fontweight="bold",
        color=color,
        va="bottom",
    )
    ax.text(x + 0.035, y + 0.070, subtitle, transform=ax.transAxes, fontsize=8.2, color=MUTED)


def draw_summary(ax, df: pd.DataFrame) -> None:
    ax.set_axis_off()
    label(ax, "a", "What this panel shows")
    pmids = {
        p
        for value in df["direct_exact_cell_pmids"].dropna().astype(str)
        for p in value.split("|")
        if p
    }
    median_conf = float(pd.to_numeric(df["mean_confidence"], errors="coerce").median())
    ax.text(
        0.02,
        0.77,
        "A curated set of DIRECT full predictions with exact-cell literature support",
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.02,
        0.66,
        "The panel is used to display biologically readable high-confidence nominations and their input-level explanations.",
        transform=ax.transAxes,
        fontsize=9.5,
        color=MUTED,
    )
    card(ax, (0.02, 0.18), (0.17, 0.33), "case panel", str(len(df)), "balanced cases", ORANGE, LIGHT_ORANGE)
    card(ax, (0.215, 0.18), (0.17, 0.33), "coverage", str(df["ChemicalName"].nunique()), "compounds", BLUE, LIGHT_BLUE)
    card(ax, (0.410, 0.18), (0.17, 0.33), "coverage", str(df["GeneSymbol"].nunique()), "genes", TEAL, LIGHT_TEAL)
    card(ax, (0.605, 0.18), (0.17, 0.33), "evidence", str(len(pmids)), "unique PMIDs", PURPLE, "#e6ddf0")
    card(ax, (0.800, 0.18), (0.17, 0.33), "confidence", f"{median_conf:.3f}", "median DIRECT score", INK, "#eef2f6")


def plot_direction_cell(ax, df: pd.DataFrame) -> None:
    label(ax, "b", "Cell-line coverage")
    order = ["MCF7", "A549", "HT29", "A375"]
    tab = pd.crosstab(df["cell"], df["external_direction"]).reindex(order).fillna(0)
    bottom = np.zeros(len(order))
    for direction in ["up", "down"]:
        values = tab.get(direction, pd.Series(0, index=order)).values
        ax.bar(order, values, bottom=bottom, color=DIRECTION_COLORS[direction], width=0.62, label=direction)
        bottom += values
    for i, total in enumerate(bottom):
        ax.text(i, total + 2.3, str(int(total)), ha="center", fontsize=8, color=INK)
    ax.set_ylabel("cases")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.set_ylim(0, max(bottom) * 1.20)
    clean(ax)


def plot_confidence(ax, df: pd.DataFrame) -> None:
    label(ax, "c", "High-confidence predictions")
    x = pd.to_numeric(df["mean_confidence"], errors="coerce").dropna()
    sns.kdeplot(x=x, ax=ax, fill=True, color=TEAL, alpha=0.26, lw=1.8)
    ax.hist(x, bins=np.linspace(0.90, 0.99, 18), color=TEAL, alpha=0.45, edgecolor="white")
    median = float(x.median())
    ax.axvline(median, color=INK, ls="--", lw=1.2)
    ax.text(median + 0.002, ax.get_ylim()[1] * 0.87, f"median {median:.3f}", fontsize=8, color=INK)
    ax.set_xlabel("mean DIRECT confidence")
    ax.set_ylabel("cases")
    ax.grid(axis="y", color=GRID, lw=0.8)
    clean(ax)


def plot_compounds(ax, df: pd.DataFrame) -> None:
    label(ax, "d", "Most represented compounds")
    counts = df["ChemicalName"].value_counts().head(12).sort_values()
    colors = [ORANGE if v >= 6 else BLUE for v in counts.values]
    ax.barh(counts.index, counts.values, color=colors, height=0.64)
    for i, v in enumerate(counts.values):
        ax.text(v + 0.15, i, str(int(v)), va="center", fontsize=8, color=INK)
    ax.set_xlabel("cases")
    ax.set_xlim(0, max(counts.values) + 1.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    clean(ax)
    ax.tick_params(axis="y", labelsize=8)


def plot_explanation(ax, df: pd.DataFrame) -> None:
    label(ax, "f", "Input perturbation faithfulness")
    items = [
        ("Transcript\nregion", "gene_selected_abs_drop_mean", "gene_random_abs_drop_mean", BLUE),
        ("Chemical\nfragment", "fragment_selected_abs_drop_mean", "fragment_random_abs_drop_mean", TEAL),
        ("Joint\ninput", "joint_selected_abs_drop_mean", "joint_random_abs_drop_mean", ORANGE),
    ]
    data = []
    positions = []
    colors = []
    xticks = []
    for i, (name, selected, random, color) in enumerate(items):
        sub = df[[selected, random]].apply(pd.to_numeric, errors="coerce").dropna()
        data.extend([sub[random].values, sub[selected].values])
        positions.extend([i * 3, i * 3 + 0.85])
        colors.extend(["#cbd5df", color])
        xticks.append(i * 3 + 0.43)
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.58,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "lw": 1.2},
        whiskerprops={"color": MUTED, "lw": 0.9},
        capprops={"color": MUTED, "lw": 0.9},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set(facecolor=color, edgecolor="white", alpha=0.95)
    ax.set_xticks(xticks)
    ax.set_xticklabels([x[0] for x in items], fontsize=8)
    ax.set_ylabel("absolute probability drop")
    ax.grid(axis="y", color=GRID, lw=0.8)
    clean(ax)
    ax.text(0.02, 0.97, "gray: random; color: selected", transform=ax.transAxes, fontsize=8, color=MUTED, va="top")


def plot_selectivity_screen(ax, df: pd.DataFrame, fig) -> None:
    label(ax, "e", "Input selectivity screen")
    mask = df[
        ["ChemicalName", "cell", "GeneSymbol", "external_direction", "mean_confidence",
         "gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio"]
    ].copy()
    for col in [
        "mean_confidence",
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
    ]:
        mask[col] = pd.to_numeric(mask[col], errors="coerce")
    mask = mask.dropna(
        subset=["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio", "mean_confidence"]
    )
    highlighted = mask[mask["joint_selectivity_ratio"] >= 1.5].copy()
    conf = mask["mean_confidence"]
    denom = max(1e-6, float(conf.max() - conf.min()))
    sizes = 58 + 135 * (conf - conf.min()) / denom
    sc = ax.scatter(
        mask["gene_selectivity_ratio"],
        mask["fragment_selectivity_ratio"],
        c=mask["joint_selectivity_ratio"],
        s=sizes,
        cmap="viridis",
        alpha=0.82,
        edgecolor="white",
        linewidth=0.65,
        zorder=3,
    )
    ax.axvline(2.0, color=INK, lw=1.0, ls="--", alpha=0.55)
    ax.axhline(1.0, color=INK, lw=1.0, ls="--", alpha=0.55)
    ax.scatter(
        highlighted["gene_selectivity_ratio"],
        highlighted["fragment_selectivity_ratio"],
        facecolor="none",
        edgecolor="#e45756",
        s=230,
        linewidth=1.6,
        zorder=4,
    )
    label_rows = (
        highlighted.sort_values("joint_selectivity_ratio", ascending=False)
        .drop_duplicates("GeneSymbol")
        .head(4)
    )
    label_offsets = {
        "TP53": (0.07, 0.055),
        "EBP": (0.07, 0.070),
        "BAX": (0.07, 0.035),
        "JUN": (0.07, 0.050),
    }
    for _, row in label_rows.iterrows():
        dx, dy = label_offsets.get(str(row["GeneSymbol"]), (0.07, 0.035))
        ax.text(
            row["gene_selectivity_ratio"] + dx,
            row["fragment_selectivity_ratio"] + dy,
            str(row["GeneSymbol"]),
            fontsize=7.2,
            fontweight="bold",
            color=INK,
            zorder=5,
        )
    ax.set_xlabel("Transcript-region selectivity ratio")
    ax.set_ylabel("Chemical-fragment selectivity ratio")
    ax.set_xlim(0.55, max(5.7, float(mask["gene_selectivity_ratio"].max()) + 0.35))
    ax.set_ylim(0.72, max(1.78, float(mask["fragment_selectivity_ratio"].max()) + 0.16))
    ax.grid(color=GRID, lw=0.8, alpha=0.85)
    clean(ax)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Joint selectivity ratio", color=MUTED)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)
    ax.text(
        0.02,
        0.98,
        f"n={len(mask)} masking-tested; red outline: joint ratio >= 1.5",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
        va="top",
    )


def representative_cases(df: pd.DataFrame) -> pd.DataFrame:
    priority = df.copy()
    priority["pmid"] = priority["direct_exact_cell_pmids"].astype(str).str.split("|").str[0]
    priority = priority.sort_values(
        ["chemical_cold_checkpoint_fraction", "mean_confidence"],
        ascending=[False, False],
    )
    chosen = []
    seen_compounds = set()
    seen_cells = set()
    for _, row in priority.iterrows():
        if row["ChemicalName"] in seen_compounds and len(chosen) < 6:
            continue
        chosen.append(row)
        seen_compounds.add(row["ChemicalName"])
        seen_cells.add(row["cell"])
        if len(chosen) == 8:
            break
    out = pd.DataFrame(chosen)
    return out[["ChemicalName", "cell", "GeneSymbol", "external_direction", "mean_confidence", "pmid"]]


def draw_case_table(ax, df: pd.DataFrame) -> None:
    ax.set_axis_off()
    label(ax, "f", "Representative supported nominations")
    cases = representative_cases(df)
    headers = ["compound", "cell", "gene", "dir.", "conf.", "PMID"]
    x = [0.02, 0.34, 0.47, 0.58, 0.68, 0.80]
    y0 = 0.86
    for xi, h in zip(x, headers):
        ax.text(xi, y0, h, transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=INK)
    ax.plot([0.02, 0.98], [0.81, 0.81], transform=ax.transAxes, color=GRID, lw=1.0)
    for i, row in enumerate(cases.itertuples(index=False), start=1):
        y = y0 - i * 0.085
        direction_color = DIRECTION_COLORS[str(row.external_direction)]
        chem = str(row.ChemicalName)
        if len(chem) > 28:
            chem = chem[:26] + ".."
        values = [
            chem,
            row.cell,
            row.GeneSymbol,
            "up" if row.external_direction == "up" else "down",
            f"{float(row.mean_confidence):.3f}",
            row.pmid,
        ]
        for xi, value in zip(x, values):
            color = direction_color if value in {"up", "down"} else INK
            weight = "bold" if value in {"up", "down"} else "normal"
            ax.text(xi, y, str(value), transform=ax.transAxes, fontsize=8.2, color=color, fontweight=weight)
        ax.plot([0.02, 0.98], [y - 0.030, y - 0.030], transform=ax.transAxes, color="#eef2f6", lw=0.8)


def write_legend(df: pd.DataFrame) -> None:
    text = f"""# Figure 6 Legend Draft

**Figure 6. Literature-supported DIRECT nominations and input-level explanations.**

**a**, Curated evidence panel used to illustrate DIRECT full high-confidence nominations with exact-cell literature support. The selected balanced panel contains 100 compound-cell-gene response cases from 46 compounds, 60 genes, and 70 unique PubMed records.
**b**, Cell-line and response-direction coverage of the selected case panel.
**c**, Distribution of mean DIRECT confidence across the selected cases.
**d**, Most represented compounds in the selected panel.
**e**, Input selectivity screen. Each point is a case with available perturbation analysis; the x-axis and y-axis show transcript-region and chemical-fragment selectivity ratios, color shows joint selectivity, and red outlines mark cases with joint selectivity ratio >= 1.5.
**f**, Perturbation analysis for cases with available masking results, comparing selected transcript regions, selected chemical fragments, and joint selected inputs against matched random perturbations.

Suggested text boundary: this figure is a literature-supported case/evidence panel for high-confidence DIRECT nominations and model-faithful input-level explanations. It should not be described as an unbiased external accuracy benchmark.
"""
    LEGEND.write_text(text, encoding="utf-8")


def main() -> None:
    df = pd.read_csv(PANEL, low_memory=False)
    numeric_cols = [
        "mean_confidence",
        "chemical_cold_checkpoint_fraction",
        "gene_selected_abs_drop_mean",
        "gene_random_abs_drop_mean",
        "fragment_selected_abs_drop_mean",
        "fragment_random_abs_drop_mean",
        "joint_selected_abs_drop_mean",
        "joint_random_abs_drop_mean",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    sns.set_theme(style="white", font="DejaVu Sans")
    fig = plt.figure(figsize=(13.8, 9.2), dpi=300, facecolor=BG)
    gs = fig.add_gridspec(3, 6, height_ratios=[0.82, 1.15, 1.78], hspace=0.70, wspace=0.82)

    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0:2])
    ax_c = fig.add_subplot(gs[1, 2:4])
    ax_d = fig.add_subplot(gs[1, 4:6])
    ax_e = fig.add_subplot(gs[2, 0:4])
    ax_f = fig.add_subplot(gs[2, 4:6])

    draw_summary(ax_a, df)
    plot_direction_cell(ax_b, df)
    plot_confidence(ax_c, df)
    plot_compounds(ax_d, df)
    plot_selectivity_screen(ax_e, df, fig)
    plot_explanation(ax_f, df)

    fig.suptitle(
        "Literature-supported DIRECT nominations and input-level explanations",
        fontsize=15,
        fontweight="bold",
        color=INK,
        y=0.985,
    )
    fig.savefig(PNG, bbox_inches="tight")
    fig.savefig(PDF, bbox_inches="tight")
    fig.savefig(SCATTER_PNG, bbox_inches="tight")
    fig.savefig(SCATTER_PDF, bbox_inches="tight")
    write_legend(df)
    print(PNG)
    print(PDF)
    print(SCATTER_PNG)
    print(SCATTER_PDF)
    print(LEGEND)


if __name__ == "__main__":
    main()
