#!/usr/bin/env python3
"""Draw a cleaner NMI-facing Figure 5 with MOA-set Figure 5B.

Figure logic:
A. Graphical composition of the perturbation-supported event set.
B. Population-level transcript-window organization.
C. Representative KLHL9 transcript-window routing example.
D. Fragment-family association with response direction.
E. Expanded ChEMBL exact-match audit and mapped-subset target-family spectrum.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw


RDLogger.DisableLog("rdApp.*")


HERE = Path(__file__).resolve().parent
CHEMBL_EXPANDED = HERE / "external_support_v2" / "chembl_expanded"

EVENT_N = 66_975
EVENT_CELL_COUNTS = {"HT29": 20_532, "A375": 19_400, "A549": 14_021, "MCF7": 13_022}
EVENT_RESPONSE_COUNTS = {"down": 37_471, "up": 29_504}

OUT_PNG = HERE / "figure5_v6_moa_set_clean.png"
OUT_PDF = HERE / "figure5_v6_moa_set_clean.pdf"

COLORS = {
    "ink": "#252525",
    "muted": "#686868",
    "grid": "#E7E7E7",
    "up": "#B84D32",
    "up_light": "#DDA083",
    "down": "#4F79A8",
    "same": "#B84D32",
    "different": "#C8B89D",
    "random": "#B7B7B7",
    "chembl": "#387568",
    "chembl_light": "#9CC7BA",
    "track": "#E9E9E9",
    "cell1": "#5E8C9A",
    "cell2": "#B79C64",
    "cell3": "#8E6A9E",
    "cell4": "#6F8D5D",
}

CELL_COLORS = {
    "HT29": COLORS["cell1"],
    "A375": COLORS["cell2"],
    "A549": COLORS["cell3"],
    "MCF7": COLORS["cell4"],
}

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "halogenated_aromatic": "Halogenated aromatic",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "ester_or_lactone": "Ester/lactone",
    "tertiary_amine": "Tertiary amine",
    "cyclic_amine": "Cyclic amine",
}

COMPOUND_LABELS = {
    "beclomethasone-dipropionate": "beclomethasone-dip.",
    "clobetasol": "clobetasol",
    "dexamethasone": "dexamethasone",
    "methylprednisolone": "methylprednisolone",
    "triamcinolone": "triamcinolone",
}

TARGET_ORDER = [
    "kinase",
    "nuclear_receptor",
    "enzyme_other",
    "protease",
    "transporter",
    "ion_channel",
    "other_or_unclassified",
]

TARGET_LABELS = {
    "kinase": "Kin.",
    "nuclear_receptor": "Nuc.\nrec.",
    "enzyme_other": "Enz.",
    "protease": "Prot.",
    "transporter": "Trans.",
    "ion_channel": "Ion",
    "other_or_unclassified": "Other",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.8,
            "axes.titlesize": 9.0,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def load_json(name: str) -> dict:
    with (HERE / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def title(ax: plt.Axes, letter: str, text: str) -> None:
    ax.set_title(f"{letter.lower()}  {text}", loc="left", fontweight="bold", color=COLORS["ink"], pad=6)


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(colors=COLORS["ink"], width=0.65)
    ax.xaxis.label.set_color(COLORS["ink"])
    ax.yaxis.label.set_color(COLORS["ink"])
    ax.spines["left"].set_color("#454545")
    ax.spines["bottom"].set_color("#454545")


def draw_a_event_set(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "A", "High-confidence explanation set")

    dot_ax = parent.inset_axes([0.04, 0.22, 0.38, 0.58])
    dot_ax.set_aspect("equal")
    dot_ax.axis("off")
    n_dots = 100
    down_dots = round(EVENT_RESPONSE_COUNTS["down"] / EVENT_N * n_dots)
    colors = [COLORS["down"]] * down_dots + [COLORS["up"]] * (n_dots - down_dots)
    xs, ys = [], []
    for i in range(n_dots):
        xs.append(i % 10)
        ys.append(9 - i // 10)
    dot_ax.scatter(xs, ys, s=34, c=colors, edgecolor="white", linewidth=0.45)
    dot_ax.set_xlim(-0.7, 9.7)
    dot_ax.set_ylim(-0.7, 9.7)
    parent.text(0.04, 0.82, f"n={EVENT_N:,}", transform=parent.transAxes, fontsize=12.5, fontweight="bold", color=COLORS["ink"])
    parent.text(0.04, 0.12, "response composition", transform=parent.transAxes, fontsize=6.8, color=COLORS["muted"])
    parent.scatter([0.055, 0.205], [0.075, 0.075], s=30, c=[COLORS["down"], COLORS["up"]], transform=parent.transAxes, clip_on=False)
    parent.text(0.075, 0.075, "down 56%", transform=parent.transAxes, va="center", fontsize=6.8, color=COLORS["muted"])
    parent.text(0.225, 0.075, "up 44%", transform=parent.transAxes, va="center", fontsize=6.8, color=COLORS["muted"])

    bar_ax = parent.inset_axes([0.52, 0.34, 0.43, 0.28])
    style_axis(bar_ax)
    left = 0
    for cell, count in EVENT_CELL_COUNTS.items():
        bar_ax.barh([0], [count], left=left, color=CELL_COLORS[cell], height=0.45, edgecolor="white", linewidth=0.8)
        if count / EVENT_N > 0.18:
            bar_ax.text(left + count / 2, 0, cell, ha="center", va="center", fontsize=6.5, color="white")
        left += count
    bar_ax.set_xlim(0, EVENT_N)
    bar_ax.set_yticks([])
    bar_ax.set_xticks([])
    bar_ax.set_title("cell-line composition", loc="left", fontsize=7.0, color=COLORS["muted"], pad=1)
    for side in ["left", "bottom"]:
        bar_ax.spines[side].set_visible(False)
    y0 = 0.21
    for i, (cell, count) in enumerate(EVENT_CELL_COUNTS.items()):
        x = 0.53 + (i % 2) * 0.22
        y = y0 - (i // 2) * 0.08
        parent.scatter([x], [y], s=28, c=CELL_COLORS[cell], transform=parent.transAxes, clip_on=False)
        parent.text(x + 0.025, y, f"{cell} {count:,}", transform=parent.transAxes, va="center", fontsize=6.6, color=COLORS["muted"])


def draw_b_transcript_organization(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "B", "Transcript-window organization by shared MOA")

    s = load_json("figure5b_moa_set_v2_summary.json")
    vals = [
        s["same_selected_jaccard_mean"],
        s["different_selected_jaccard_mean"],
        s["same_random_jaccard_mean"],
    ]
    labels = ["same\nmechanism\nselected", "different\nmechanism\nselected", "same\nmechanism\nrandom"]
    colors = [COLORS["same"], COLORS["different"], COLORS["random"]]

    bar_ax = parent.inset_axes([0.04, 0.18, 0.50, 0.68])
    style_axis(bar_ax)
    x = np.arange(3)
    bar_ax.bar(x, vals, width=0.58, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    bar_ax.set_ylim(0, 0.90)
    bar_ax.set_yticks([0, 0.3, 0.6, 0.9])
    bar_ax.set_xticks(x, labels)
    bar_ax.set_ylabel("window overlap (Jaccard)")
    bar_ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    for xi, val in zip(x, vals):
        bar_ax.text(xi, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, color=COLORS["ink"])
    bar_ax.set_xlim(-0.55, 2.55)

    null = pd.read_csv(HERE / "figure5b_moa_set_v2_label_permutation_null.csv")
    specs = [
        ("same_selected_minus_random_jaccard", s["same_selected_minus_random_jaccard"], "selected vs random"),
        ("same_minus_different_selected_jaccard", s["same_minus_different_selected_jaccard"], "mechanism effect"),
    ]
    for i, (col, obs, label) in enumerate(specs):
        ax = parent.inset_axes([0.64, 0.54 - i * 0.35, 0.28, 0.24])
        vals_null = null[col]
        ax.hist(vals_null, bins=34, color="#D6D6D6", edgecolor="white", linewidth=0.25)
        ax.axvline(obs, color=COLORS["same"], linewidth=1.7)
        lo = min(vals_null.min(), obs)
        hi = max(vals_null.max(), obs)
        span = hi - lo
        ax.set_xlim(lo - 0.08 * span, hi + 0.20 * span)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title(label, loc="left", fontsize=6.6, color=COLORS["ink"], pad=1)
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#555555")
    parent.text(
        0.92,
        0.08,
        f"{s['pair_rows']:,} pairs; {s['usable_moa_classes']} MOA classes; 5,000 permutations",
        transform=parent.transAxes,
        ha="right",
        fontsize=6.5,
        color=COLORS["muted"],
    )


def draw_c_klhl9(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "C", "Representative KLHL9 transcript-window routing")
    cases = pd.read_csv(HERE / "figure5_klhl9_glucocorticoid_cases.csv")
    cases = cases.sort_values(["selected_gene_start", "selected_gene_end"]).reset_index(drop=True)
    overlap_start = float(cases["selected_gene_start"].max())
    overlap_end = float(cases["selected_gene_end"].min())
    x_max = 1500

    ax = parent.inset_axes([0.08, 0.20, 0.86, 0.58])
    style_axis(ax)
    y = np.arange(len(cases))[::-1]
    labels = [COMPOUND_LABELS.get(str(name), str(name)) for name in cases["cmap_name"]]
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.75, len(cases) - 0.25)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_xlabel("KLHL9 transcript coordinate (nt)")
    ax.axvline(545, color=COLORS["muted"], linewidth=0.75, linestyle="--", zorder=2)
    ax.text(550, len(cases) - 0.35, "CDS start", fontsize=6.2, color=COLORS["muted"], va="top")
    ax.axvspan(overlap_start, overlap_end, color=COLORS["same"], alpha=0.07, zorder=0)
    for yy, (_, row) in zip(y, cases.iterrows()):
        start = float(row["selected_gene_start"])
        end = float(row["selected_gene_end"])
        ax.plot([0, x_max], [yy, yy], color=COLORS["track"], linewidth=6.0, solid_capstyle="butt", zorder=1)
        ax.plot([start, end], [yy, yy], color=COLORS["up_light"], linewidth=7.0, solid_capstyle="butt", alpha=0.85, zorder=3)
        ax.plot([overlap_start, overlap_end], [yy, yy], color=COLORS["same"], linewidth=7.0, solid_capstyle="butt", zorder=4)
    ax.plot([], [], color=COLORS["up_light"], linewidth=5, label="selected")
    ax.plot([], [], color=COLORS["same"], linewidth=5, label="shared")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False, ncol=2, handlelength=1.6, borderaxespad=0)
    ax.text(0.995, 1.01, "mean Jaccard=0.951", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3, color=COLORS["muted"])


def draw_d_fragment_direction(ax: plt.Axes) -> None:
    ax.axis("off")
    title(ax, "D", "Selected fragment families and response direction")
    plot_ax = ax.inset_axes([0.00, 0.02, 0.60, 0.86])
    style_axis(plot_ax)
    data = pd.read_csv(HERE / "figure5_fragment_direction_enrichment.csv")
    keep = [
        "amino_alcohol",
        "aliphatic_heterocycle",
        "heteroaromatic_ring",
        "ester_or_lactone",
        "amide",
        "halogenated_aromatic",
        "aromatic_ring",
        "aromatic_amine",
    ]
    data = data[(data["fragment_source"] == "selected") & data["fragment_family"].isin(keep)].copy()
    data["label"] = data["fragment_family"].map(FAMILY_LABELS)
    data = data.sort_values("log_odds_ratio_up")
    y = np.arange(len(data))
    vals = data["log_odds_ratio_up"].to_numpy()
    lows = data["bootstrap_log_or_low"].to_numpy()
    highs = data["bootstrap_log_or_high"].to_numpy()
    plot_ax.axvspan(-0.65, 0, color=COLORS["down"], alpha=0.045, zorder=0)
    plot_ax.axvspan(0, 1.12, color=COLORS["up"], alpha=0.035, zorder=0)
    plot_ax.axvline(0, color="#4A4A4A", linewidth=0.75)
    for yy, val, lo, hi in zip(y, vals, lows, highs):
        color = COLORS["up"] if val >= 0 else COLORS["down"]
        plot_ax.plot([lo, hi], [yy, yy], color="#B8B8B8", linewidth=1.0, zorder=1)
        plot_ax.plot([0, val], [yy, yy], color=color, linewidth=3.8, solid_capstyle="round", alpha=0.82, zorder=2)
        plot_ax.scatter([val], [yy], s=28, color=color, edgecolor="white", linewidth=0.55, zorder=3)
    short_labels = {
        "Amino alcohol": "Amino alcohol",
        "Aliphatic heterocycle": "Aliph. heterocycle",
        "Heteroaromatic ring": "Heteroarom. ring",
        "Ester/lactone": "Ester/lactone",
        "Amide": "Amide",
        "Halogenated aromatic": "Halogenated",
        "Aromatic ring": "Aromatic ring",
        "Aromatic amine": "Aromatic amine",
    }
    plot_ax.set_yticks(y, [short_labels.get(x, x) for x in data["label"]])
    plot_ax.tick_params(axis="y", labelsize=6.2)
    plot_ax.set_xlim(-0.62, 1.12)
    plot_ax.set_xlabel("log odds toward up response")
    plot_ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    gallery = [
        ("amino_alcohol", "C[C@H](N)[C@@H](CO)OC", "Amino alcohol"),
        ("aliphatic_heterocycle", "C[C@H](O)[C@@H]1Occ[C@@H]1C", "Aliph.\nheterocycle"),
        ("heteroaromatic_ring", "Cc1cc[nH]c1[C@H](C)N", "Heteroarom.\nring"),
        ("ester_or_lactone", "CCOC(C)=O", "Ester/\nlactone"),
        ("amide", "C=CC(=O)NO", "Amide"),
        ("halogenated_aromatic", "Fc1cccc(I)c1", "Halogen.\narom."),
        ("aromatic_ring", "c1ccccc1", "Aromatic\nring"),
        ("aromatic_amine", "Nc1ccccc1", "Arom.\namine"),
    ]
    ax.text(0.66, 0.90, "representative selected substructures", transform=ax.transAxes, fontsize=6.4, color=COLORS["muted"])
    for idx, (_, smiles, label) in enumerate(gallery):
        row, col = divmod(idx, 2)
        mol_ax = ax.inset_axes([0.65 + col * 0.18, 0.70 - row * 0.17, 0.13, 0.10])
        mol_ax.axis("off")
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            img = Draw.MolToImage(mol, size=(155, 92), kekulize=True)
            mol_ax.imshow(img)
        ax.text(
            0.715 + col * 0.18,
            0.675 - row * 0.17,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=5.0,
            linespacing=0.9,
            color=COLORS["ink"],
        )


def draw_e_chembl(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "E", "ChEMBL traceability of selected chemical handles")

    mapping = pd.read_csv(CHEMBL_EXPANDED / "chembl_expanded_mapping_success_by_family.csv").set_index("family")
    contingency = pd.read_csv(CHEMBL_EXPANDED / "chembl_expanded_target_family_contingency.csv", index_col=0)
    summary = load_json_from_path(CHEMBL_EXPANDED / "chembl_expanded_summary.json")

    family_order = [
        "halogenated_aromatic",
        "aromatic_amine",
        "aromatic_ring",
        "heteroaromatic_ring",
        "aliphatic_heterocycle",
        "cyclic_amine",
        "amide",
        "tertiary_amine",
        "amino_alcohol",
    ]
    family_order = [fam for fam in family_order if fam in mapping.index]
    bar_ax = parent.inset_axes([0.03, 0.20, 0.25, 0.66])
    style_axis(bar_ax)
    y = np.arange(len(family_order))
    rates = mapping.loc[family_order, "mapping_rate"].to_numpy() * 100
    bar_ax.barh(y, rates, color=COLORS["chembl"], height=0.52, alpha=0.92)
    bar_ax.set_yticks(y, [FAMILY_LABELS.get(f, f) for f in family_order])
    bar_ax.invert_yaxis()
    bar_ax.set_xlim(0, 100)
    bar_ax.set_xlabel("exact match (%)", labelpad=2)
    bar_ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    bar_ax.tick_params(axis="y", length=0, labelsize=6.0)
    bar_ax.tick_params(axis="x", labelsize=6.2)
    for yy, fam, rate in zip(y, family_order, rates):
        matched = int(mapping.loc[fam, "exact_mapped_compound_family_rows"])
        attempted = int(mapping.loc[fam, "attempted_compound_family_rows"])
        label = f"{matched}/{attempted}"
        x = min(rate + 2, 98)
        ha = "left" if rate < 82 else "right"
        bar_ax.text(x, yy, label, va="center", ha=ha, fontsize=5.6, color=COLORS["ink"])

    for col in TARGET_ORDER:
        if col not in contingency.columns:
            contingency[col] = 0
    row_totals = contingency[TARGET_ORDER].sum(axis=1)
    heat_rows = [
        "aromatic_amine",
        "aromatic_ring",
        "halogenated_aromatic",
        "heteroaromatic_ring",
        "amide",
        "aliphatic_heterocycle",
    ]
    heat_rows = [row for row in heat_rows if row in contingency.index and row_totals.loc[row] >= 20]
    counts = contingency.loc[heat_rows, TARGET_ORDER].fillna(0)
    frac = counts.div(counts.sum(axis=1), axis=0)

    heat_ax = parent.inset_axes([0.45, 0.25, 0.47, 0.56])
    cmap = mcolors.LinearSegmentedColormap.from_list("chembl_teal", ["#F7F7F7", "#DDECE7", COLORS["chembl_light"], COLORS["chembl"]])
    data = frac.to_numpy(dtype=float)
    heat_ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    heat_labels = {
        "aromatic_amine": "Aromatic amine",
        "aromatic_ring": "Aromatic ring",
        "halogenated_aromatic": "Halogenated",
        "heteroaromatic_ring": "Heteroaromatic",
        "amide": "Amide",
        "aliphatic_heterocycle": "Aliph. heterocycle",
    }
    heat_ax.set_yticks(np.arange(len(heat_rows)), [heat_labels.get(f, FAMILY_LABELS.get(f, f)) for f in heat_rows])
    heat_ax.set_xticks(np.arange(len(TARGET_ORDER)), [TARGET_LABELS[c] for c in TARGET_ORDER])
    heat_ax.tick_params(axis="x", labelsize=5.6, pad=1)
    heat_ax.tick_params(axis="y", length=0, labelsize=6.0)
    heat_ax.set_xticks(np.arange(-0.5, len(TARGET_ORDER), 1), minor=True)
    heat_ax.set_yticks(np.arange(-0.5, len(heat_rows), 1), minor=True)
    heat_ax.grid(which="minor", color="white", linewidth=1.0)
    heat_ax.tick_params(which="minor", bottom=False, left=False)
    for i, fam in enumerate(heat_rows):
        total = int(counts.loc[fam].sum())
        for j, col in enumerate(TARGET_ORDER):
            val = frac.loc[fam, col]
            if val >= 0.15:
                heat_ax.text(j, i, f"{val * 100:.0f}", ha="center", va="center", fontsize=5.8, color="white" if val > 0.55 else COLORS["ink"])
    heat_ax.set_xlim(-0.5, len(TARGET_ORDER) - 0.5)
    for side in ["top", "right", "left", "bottom"]:
        heat_ax.spines[side].set_visible(False)

    parent.text(
        0.45,
        0.91,
        f"{summary['exact_mapped_compound_family_rows']}/{summary['focus_compound_family_rows']} audited rows; "
        f"{summary['exact_mapped_molecules']} ChEMBL molecules; heatmap values are row %",
        transform=parent.transAxes,
        fontsize=6.2,
        color=COLORS["muted"],
    )


def load_json_from_path(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    setup_style()
    fig = plt.figure(figsize=(11.8, 8.15), constrained_layout=False)
    gs = fig.add_gridspec(
        3,
        2,
        left=0.075,
        right=0.975,
        top=0.955,
        bottom=0.075,
        wspace=0.28,
        hspace=0.44,
        height_ratios=[0.95, 0.74, 1.60],
        width_ratios=[0.92, 1.58],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])

    draw_a_event_set(ax_a)
    draw_b_transcript_organization(ax_b)
    draw_c_klhl9(ax_c)
    draw_d_fragment_direction(ax_d)
    draw_e_chembl(ax_e)

    fig.savefig(OUT_PNG, dpi=450, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
