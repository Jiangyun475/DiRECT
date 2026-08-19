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
PANEL = OUT / "figure6_external_key_chemical_panel_v1_supported_n150_balanced.csv"
PNG = OUT / "figure6_literature_supported_direct_panel_v3_balanced_map.png"
PDF = OUT / "figure6_literature_supported_direct_panel_v3_balanced_map.pdf"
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
    card(ax, (0.02, 0.18), (0.17, 0.33), "case panel", "150", "compound-cell-gene events", ORANGE, LIGHT_ORANGE)
    card(ax, (0.215, 0.18), (0.17, 0.33), "coverage", "53", "compounds", BLUE, LIGHT_BLUE)
    card(ax, (0.410, 0.18), (0.17, 0.33), "coverage", "78", "genes", TEAL, LIGHT_TEAL)
    card(ax, (0.605, 0.18), (0.17, 0.33), "evidence", "87", "unique PMIDs", PURPLE, "#e6ddf0")
    card(ax, (0.800, 0.18), (0.17, 0.33), "confidence", "0.955", "median DIRECT score", INK, "#eef2f6")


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
    label(ax, "e", "Input perturbation faithfulness")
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


def plot_case_map(ax, df: pd.DataFrame) -> None:
    label(ax, "e", "Representative literature-supported map")
    top = df.sort_values(
        ["chemical_cold_checkpoint_fraction", "mean_confidence"],
        ascending=[False, False],
    ).head(34).copy()

    def short_name(value: str, limit: int = 19) -> str:
        text = str(value)
        return text if len(text) <= limit else text[: limit - 2] + ".."

    top["case_label"] = [
        f"{short_name(row.ChemicalName)} - {row.GeneSymbol}" for row in top.itertuples(index=False)
    ]
    y_labels = top["case_label"].tolist()[::-1]
    y_pos = {v: i for i, v in enumerate(y_labels)}
    cell_order = ["A375", "A549", "HT29", "MCF7"]
    x_pos = {v: i for i, v in enumerate(cell_order)}
    for row in top.itertuples(index=False):
        conf = float(row.mean_confidence)
        size = 40 + 520 * max(0.0, conf - 0.90)
        ax.scatter(
            x_pos[row.cell],
            y_pos[row.case_label],
            s=size,
            color=DIRECTION_COLORS[row.external_direction],
            edgecolor="white",
            linewidth=0.8,
            alpha=0.95,
        )
    ax.set_xticks(range(len(cell_order)))
    ax.set_xticklabels(cell_order)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=6.5)
    ax.set_xlim(-0.45, len(cell_order) - 0.55)
    ax.set_ylim(-0.8, len(y_labels) - 0.2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    clean(ax)
    ax.tick_params(axis="y", length=0)
    ax.text(
        0.01,
        0.98,
        "red: up; blue: down; point size: confidence",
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

**a**, Curated evidence panel used to illustrate DIRECT full high-confidence nominations with exact-cell literature support. The selected panel contains 150 compound-cell-gene response cases from 53 compounds, 78 genes, and 87 unique PubMed records.
**b**, Cell-line and response-direction coverage of the selected case panel.
**c**, Distribution of mean DIRECT confidence across the selected cases.
**d**, Most represented compounds in the selected panel.
**e**, Representative case map showing selected compound-cell-gene events across the four modeled cell lines. Red and blue indicate up- and down-regulated responses; point size indicates DIRECT confidence.
**f**, Representative supported nominations with compound, cell line, gene, direction, DIRECT confidence, and PMID.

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
    fig = plt.figure(figsize=(13.8, 9.1), dpi=300, facecolor=BG)
    gs = fig.add_gridspec(3, 6, height_ratios=[0.82, 1.15, 1.70], hspace=0.68, wspace=0.80)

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
    plot_case_map(ax_e, df)
    draw_case_table(ax_f, df)

    fig.suptitle(
        "Literature-supported DIRECT nominations and input-level explanations",
        fontsize=15,
        fontweight="bold",
        color=INK,
        y=0.985,
    )
    fig.savefig(PNG, bbox_inches="tight")
    fig.savefig(PDF, bbox_inches="tight")
    write_legend(df)
    print(PNG)
    print(PDF)
    print(LEGEND)


if __name__ == "__main__":
    main()
