#!/usr/bin/env python3
"""Draw two candidate versions of revised Figure 5."""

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
from rdkit import Chem
from rdkit.Chem import Draw


HERE = Path(__file__).resolve().parent

EVENT_N = 66_975
EVENT_CELL_COUNTS = {"HT29": 20_532, "A375": 19_400, "A549": 14_021, "MCF7": 13_022}
EVENT_RESPONSE_COUNTS = {"down": 37_471, "up": 29_504}

OUT = {
    "v1_png": HERE / "figure5_v1_safe_submission.png",
    "v1_pdf": HERE / "figure5_v1_safe_submission.pdf",
    "v2_png": HERE / "figure5_v2_evidence_flow.png",
    "v2_pdf": HERE / "figure5_v2_evidence_flow.pdf",
    "v3_png": HERE / "figure5_v3_enhanced_explanation.png",
    "v3_pdf": HERE / "figure5_v3_enhanced_explanation.pdf",
}

COLORS = {
    "ink": "#202020",
    "muted": "#666666",
    "grid": "#ECECEC",
    "panel": "#FFFFFF",
    "selected": "#B74A2A",
    "selected_light": "#D99A80",
    "between": "#C9B79B",
    "control": "#B8B8B8",
    "cell": "#8B97A6",
    "up": "#B74A2A",
    "down": "#4E79A7",
    "cds": "#F6F7F9",
    "window": "#B74A2A",
    "track": "#E8E8E8",
    "domain1": "#D9CEDF",
    "domain2": "#D8CAAE",
    "domain3": "#BBD9D1",
    "ci": "#6F6F6F",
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
}

TARGET_LABELS = {
    "kinase": "Kinase",
    "nuclear_receptor": "Nuclear\nreceptor",
    "enzyme_other": "Other\nenzyme",
    "protease": "Protease",
    "transporter": "Transporter",
    "ion_channel": "Ion\nchannel",
    "other_or_unclassified": "Other /\nunclassified",
}

COMPOUND_LABELS = {
    "beclomethasone-dipropionate": "beclomethasone-dip.",
    "clobetasol": "clobetasol",
    "dexamethasone": "dexamethasone",
    "methylprednisolone": "methylprednisolone",
    "triamcinolone": "triamcinolone",
}

CHEMBL_EXAMPLES = [
    ("Aromatic amine", "APITOLISIB", "PI3K / MTOR", "kinase"),
    ("Aromatic amine", "DANUSERTIB", "Aurora / ABL", "kinase"),
    ("Amino alcohol", "DOXORUBICIN", "TOP2 / receptor spectrum", "mixed"),
    ("Amino alcohol", "VINBLASTINE", "TUBB / ABCB1", "mixed"),
]


def load_json(name: str) -> dict:
    with (HERE / name).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(COLORS["panel"])
    ax.tick_params(colors=COLORS["ink"], width=0.7)
    ax.xaxis.label.set_color(COLORS["ink"])
    ax.yaxis.label.set_color(COLORS["ink"])
    for spine in ax.spines.values():
        spine.set_color("#333333")


def title(ax: plt.Axes, letter: str, text: str) -> None:
    ax.set_title(f"{letter.lower()}  {text}", loc="left", fontweight="bold", color=COLORS["ink"], pad=6)


def parse_atom_list(value: object) -> list[int]:
    if pd.isna(value):
        return []
    return [int(x) for x in str(value).replace('"', "").split(",") if x.strip()]


def mol_image(smiles: str, atoms: list[int], size: tuple[int, int] = (360, 220)) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    Chem.rdDepictor.Compute2DCoords(mol)
    atoms = [a for a in atoms if 0 <= a < mol.GetNumAtoms()]
    img = Draw.MolToImage(
        mol,
        size=size,
        highlightAtoms=atoms,
        highlightColor=mcolors.to_rgb(COLORS["up"]),
    )
    return np.asarray(img)


def draw_a_bars(ax: plt.Axes) -> None:
    s = load_json("figure5_jaccard_permutation_summary.json")
    vals = [
        s["within_selected_jaccard_mean"],
        s["between_selected_jaccard_mean"],
        s["within_random_jaccard_mean"],
    ]
    labels = ["same mechanism\nselected", "different mechanism\nselected", "same mechanism\nrandom"]
    colors = [COLORS["selected"], COLORS["between"], COLORS["control"]]
    x = np.arange(3)

    ax.bar(x, vals, width=0.55, color=colors, edgecolor="white", lw=0.7, zorder=3)
    ax.set_xlim(-0.55, 3.05)
    ax.set_ylim(0.0, 0.90)
    ax.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax.set_xticks(x, labels)
    ax.set_ylabel("Window overlap (Jaccard)")
    ax.grid(axis="y", color=COLORS["grid"], lw=0.55, alpha=0.8, zorder=0)
    for xi, val in zip(x, vals):
        ax.text(xi, val + 0.026, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2, color=COLORS["ink"])
    ax.text(0.02, 0.94, f"n={EVENT_N:,} faithful events", transform=ax.transAxes, fontsize=6.9, color=COLORS["muted"])
    ax.text(2.42, 0.765, "+0.300\nvs random", ha="left", va="center", fontsize=7.3, color=COLORS["up"])
    ax.text(2.42, 0.625, "+0.077\nvs different mechanism", ha="left", va="center", fontsize=7.0, color=COLORS["up"])
    title(ax, "A", "DIRECT window consistency")


def draw_a_points(ax: plt.Axes) -> None:
    s = load_json("figure5_jaccard_permutation_summary.json")
    vals = np.array(
        [
            s["within_random_jaccard_mean"],
            s["between_selected_jaccard_mean"],
            s["within_selected_jaccard_mean"],
        ]
    )
    labels = ["same mechanism\nrandom", "different mechanism\nselected", "same mechanism\nselected"]
    colors = [COLORS["control"], COLORS["between"], COLORS["selected"]]
    x = np.arange(3)

    ax.plot(x, vals, color=COLORS["grid"], lw=1.1, zorder=1)
    ax.scatter(x, vals, s=[130, 150, 180], color=colors, edgecolor="white", lw=0.9, zorder=3)
    for xi, val in zip(x, vals):
        ax.text(xi, val + 0.035, f"{val:.3f}", ha="center", fontsize=8.0, color=COLORS["ink"])
    ax.set_ylim(0.30, 0.82)
    ax.set_yticks([0.3, 0.5, 0.7])
    ax.set_xticks(x, labels)
    ax.set_ylabel("Window overlap (Jaccard)")
    ax.grid(axis="y", color=COLORS["grid"], lw=0.5, alpha=0.7)
    ax.text(
        0.02,
        0.86,
        "+0.300 vs random\n+0.077 vs different mechanism",
        color=COLORS["up"],
        fontsize=7.0,
        ha="left",
        va="top",
        transform=ax.transAxes,
    )
    ax.text(0.02, 0.96, f"n={EVENT_N:,}", transform=ax.transAxes, fontsize=6.9, color=COLORS["muted"], va="top")
    title(ax, "A", "DIRECT window consistency")


def draw_b_permutation(parent: plt.Axes, variant: str) -> None:
    parent.axis("off")
    title(parent, "B", "Permutation support")
    null = pd.read_csv(HERE / "figure5_jaccard_label_permutation_null.csv")
    s = load_json("figure5_jaccard_permutation_summary.json")
    sub = parent.inset_axes([0.02, 0.18, 0.46, 0.64])
    sub2 = parent.inset_axes([0.53, 0.18, 0.45, 0.64])
    specs = [
        (sub, "within_selected_minus_random_jaccard", s["within_selected_minus_random_jaccard"], "selected vs random"),
        (sub2, "within_minus_between_selected_jaccard", s["within_minus_between_selected_jaccard"], "same vs different"),
    ]
    for ax, col, obs, lab in specs:
        vals = null[col]
        bins = 36 if variant == "safe" else 42
        ax.hist(vals, bins=bins, color="#D8D8D8", edgecolor="white", lw=0.25)
        ax.axvline(obs, color=COLORS["up"], lw=1.8)
        lo = min(vals.min(), obs)
        hi = max(vals.max(), obs)
        span = hi - lo
        ax.set_xlim(lo - 0.06 * span, hi + 0.18 * span)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title(lab, fontsize=6.9, color=COLORS["ink"], pad=2)
        ax.text(0.58, 0.88, "p=0.0002", transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color=COLORS["up"])
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#333333")
        ax.tick_params(axis="x", length=0)
    parent.text(0.98, 0.04, "5,000 label permutations", transform=parent.transAxes, fontsize=6.6, color=COLORS["muted"], ha="right")


def draw_c_klhl9(
    ax: plt.Axes,
    variant: str,
    letter: str = "C",
    panel_title: str = "KLHL9 glucocorticoid example",
) -> None:
    cases = pd.read_csv(HERE / "figure5_klhl9_glucocorticoid_cases.csv")
    summary = load_json("figure5_klhl9_glucocorticoid_summary.json")
    cases = cases.sort_values(["selected_gene_start", "selected_gene_end"]).reset_index(drop=True)
    x_max = 1500
    y = np.arange(len(cases))[::-1] + 1.55
    labels = [COMPOUND_LABELS.get(str(name), str(name)) for name in cases["cmap_name"]]
    overlap_start = float(cases["selected_gene_start"].max())
    overlap_end = float(cases["selected_gene_end"].min())

    ax.set_xlim(0, x_max)
    ax.set_ylim(0.25, len(cases) + 1.95)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_xlabel("KLHL9 transcript coordinate (nt)")
    ax.axvline(float(summary["cds_start_nt"]), color="#666666", lw=0.8, ls="--")
    ax.text(float(summary["cds_start_nt"]) + 8, len(cases) + 1.66, "CDS start 545", fontsize=6.5, color=COLORS["muted"], va="top")

    if variant == "enhanced":
        ax.axvspan(overlap_start, overlap_end, ymin=0.30, ymax=0.82, color=COLORS["selected"], alpha=0.06, zorder=0)
        ax.plot([], [], color=COLORS["selected_light"], lw=6, label="selected window")
        ax.plot([], [], color=COLORS["selected"], lw=6, label="common segment")
        ax.legend(
            loc="upper left",
            frameon=False,
            bbox_to_anchor=(0.00, 1.035),
            handlelength=1.7,
            borderaxespad=0,
            ncol=2,
            fontsize=6.7,
            labelcolor=COLORS["muted"],
        )

    domains = [
        ("CDS", float(summary["cds_start_nt"]), x_max, COLORS["cds"], 0.30),
        ("BTB/POZ", 623, 1007, COLORS["domain1"], 0.55),
        ("BACK", 989, 1274, COLORS["domain2"], 0.80),
        ("BTB-Kelch", 1004, 1310, COLORS["domain3"], 1.05),
    ]
    for lab, start, end, color, y0 in domains:
        ax.add_patch(
            patches.Rectangle(
                (start, y0),
                min(end, x_max) - start,
                0.22,
                facecolor=color,
                edgecolor="#666666",
                lw=0.45,
                zorder=2,
            )
        )
        if lab == "CDS":
            continue
        ax.text((start + min(end, x_max)) / 2, y0 + 0.11, lab, ha="center", va="center", fontsize=5.3, color=COLORS["ink"])

    bar_colors = [COLORS["selected"]] * len(cases)
    line_width = 7.4 if variant == "safe" else 8.4
    alpha = 0.98 if variant == "safe" else 0.94

    for yy, (_, row), color in zip(y, cases.iterrows(), bar_colors):
        start = float(row["selected_gene_start"])
        end = float(row["selected_gene_end"])
        ax.plot([0, x_max], [yy, yy], color=COLORS["track"], lw=6.2, solid_capstyle="butt", zorder=1)
        if variant == "enhanced":
            ax.plot([start, end], [yy, yy], color=COLORS["selected_light"], lw=8.0, alpha=0.88, solid_capstyle="butt", zorder=3)
            ax.plot([overlap_start, overlap_end], [yy, yy], color=COLORS["selected"], lw=8.0, alpha=0.98, solid_capstyle="butt", zorder=4)
            ax.plot([start, start], [yy - 0.20, yy + 0.20], color="#8F3A22", lw=0.75, alpha=0.62, zorder=5)
            ax.plot([end, end], [yy - 0.20, yy + 0.20], color="#8F3A22", lw=0.75, alpha=0.62, zorder=5)
        else:
            ax.plot([start, end], [yy, yy], color=color, lw=line_width, alpha=alpha, solid_capstyle="butt", zorder=3)

    if variant == "enhanced":
        stats_text = "5 compounds; mean Jaccard=0.951"
        y_stats = 0.96
    else:
        stats_text = "selected windows 524-1270 nt; mean Jaccard=0.951; control p=0.274"
        y_stats = 0.96
    ax.text(
        0.99,
        y_stats,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=COLORS["muted"],
    )
    if panel_title:
        title(ax, letter, panel_title)


def draw_d_fragments(
    ax: plt.Axes,
    variant: str,
    letter: str = "D",
    panel_title: str = "Selected chemical fragment direction",
) -> None:
    data = pd.read_csv(HERE / "figure5_fragment_direction_enrichment.csv")
    data = data[(data["fragment_source"] == "selected") & data["fragment_family"].isin(FAMILY_LABELS)].copy()
    data["label"] = data["fragment_family"].map(FAMILY_LABELS)
    data = data.sort_values("log_odds_ratio_up")
    y = np.arange(len(data))
    values = data["log_odds_ratio_up"].to_numpy()
    low = data["bootstrap_log_or_low"].to_numpy()
    high = data["bootstrap_log_or_high"].to_numpy()

    ax.axvline(0, color="#333333", lw=0.8)
    for yy, val, lo, hi in zip(y, values, low, high):
        color = COLORS["up"] if val >= 0 else COLORS["down"]
        if variant == "safe":
            ax.plot([lo, hi], [yy, yy], color=COLORS["ci"], lw=0.9, alpha=0.72)
            ax.scatter([val], [yy], s=48, color=color, edgecolor="white", lw=0.6, zorder=3)
        elif variant == "enhanced":
            ax.plot([lo, hi], [yy, yy], color="#B8B8B8", lw=1.0, alpha=0.78, zorder=1)
            ax.plot([0, val], [yy, yy], color=color, lw=4.8, alpha=0.82, solid_capstyle="round", zorder=2)
            ax.scatter([val], [yy], s=38, color=color, edgecolor="white", lw=0.55, zorder=3)
        else:
            ax.barh(yy, val, height=0.45, color=color, alpha=0.88)
            ax.plot([lo, hi], [yy, yy], color=COLORS["ci"], lw=0.65, alpha=0.72)
    ax.set_yticks(y, data["label"])
    ax.set_xlim(-0.62, 1.20)
    ax.set_xlabel("Log odds toward up response")
    ax.grid(axis="x", color=COLORS["grid"], lw=0.5, alpha=0.75)
    if variant == "enhanced":
        ax.axvspan(-0.62, 0, color=COLORS["down"], alpha=0.035, zorder=0)
        ax.axvspan(0, 1.20, color=COLORS["up"], alpha=0.025, zorder=0)
        ax.set_axisbelow(True)
    title(ax, letter, panel_title)


def draw_e_chembl(
    ax: plt.Axes,
    fig: plt.Figure,
    variant: str,
    letter: str = "E",
    panel_title: str = "ChEMBL target-family subset",
) -> None:
    chembl = load_json("figure5_chembl_fragment_target_summary.json")
    contingency = pd.read_csv(HERE / "figure5_chembl_event_level_target_family_contingency.csv", index_col=0)
    rows = ["amino_alcohol", "aromatic_amine"]
    cols = ["kinase", "nuclear_receptor", "enzyme_other", "protease", "transporter", "ion_channel", "other_or_unclassified"]
    frac = contingency.reindex(rows)[cols].fillna(0)
    frac = frac.div(frac.sum(axis=1), axis=0)
    data = frac.to_numpy()

    cmap = mcolors.LinearSegmentedColormap.from_list("chembl_direct", ["#F7F7F7", "#EEE4E0", "#D99A80", "#B74A2A"])
    ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks([0, 1], ["Amino alcohol", "Aromatic amine"])
    ax.set_xticks(np.arange(len(cols)), [TARGET_LABELS[c] for c in cols])
    ax.tick_params(axis="x", labelrotation=0)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            color = "white" if value > 0.55 else COLORS["ink"]
            ax.text(j, i, f"{value * 100:.0f}%", ha="center", va="center", fontsize=6.7, color=color)

    title(ax, letter, panel_title)
    ax.text(
        1.0,
        1.045,
        f"n={chembl['target_annotated_event_rows']:,}; V=0.740",
        transform=ax.transAxes,
        fontsize=6.4,
        color=COLORS["muted"],
        ha="right",
        va="bottom",
        clip_on=False,
    )


def draw_a_population_and_permutation(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "A", "Population-level transcript-window organization")

    bar_ax = parent.inset_axes([0.02, 0.12, 0.45, 0.74])
    style_axis(bar_ax)
    s = load_json("figure5_jaccard_permutation_summary.json")
    vals = [
        s["within_selected_jaccard_mean"],
        s["between_selected_jaccard_mean"],
        s["within_random_jaccard_mean"],
    ]
    labels = ["same\nmechanism", "different\nmechanism", "same\nmechanism\nrandom"]
    colors = [COLORS["selected"], COLORS["between"], COLORS["control"]]
    x = np.arange(3)
    bar_ax.bar(x, vals, width=0.55, color=colors, edgecolor="white", lw=0.7, zorder=3)
    bar_ax.set_ylim(0, 0.90)
    bar_ax.set_yticks([0.0, 0.3, 0.6, 0.9])
    bar_ax.set_xticks(x, labels)
    bar_ax.set_ylabel("Window overlap (Jaccard)")
    bar_ax.grid(axis="y", color=COLORS["grid"], lw=0.55, zorder=0)
    for xi, val in zip(x, vals):
        bar_ax.text(xi, val + 0.022, f"{val:.3f}", ha="center", fontsize=7.8, color=COLORS["ink"])
    bar_ax.text(0.03, 0.94, f"n={EVENT_N:,}", transform=bar_ax.transAxes, fontsize=6.9, color=COLORS["muted"])
    bar_ax.text(2.55, 0.72, "+0.300\nvs random", ha="left", va="center", fontsize=7.0, color=COLORS["up"])
    bar_ax.text(2.55, 0.57, "+0.077\nvs different", ha="left", va="center", fontsize=6.8, color=COLORS["up"])
    bar_ax.set_xlim(-0.55, 3.25)

    null = pd.read_csv(HERE / "figure5_jaccard_label_permutation_null.csv")
    specs = [
        ("within_selected_minus_random_jaccard", s["within_selected_minus_random_jaccard"], "selected vs random"),
        ("within_minus_between_selected_jaccard", s["within_minus_between_selected_jaccard"], "same vs different"),
    ]
    for i, (col, obs, lab) in enumerate(specs):
        ax = parent.inset_axes([0.54 + i * 0.225, 0.22, 0.19, 0.56])
        vals_null = null[col]
        ax.hist(vals_null, bins=34, color="#D8D8D8", edgecolor="white", lw=0.25)
        ax.axvline(obs, color=COLORS["up"], lw=1.7)
        lo = min(vals_null.min(), obs)
        hi = max(vals_null.max(), obs)
        span = hi - lo
        ax.set_xlim(lo - 0.06 * span, hi + 0.22 * span)
        ax.set_title(lab, fontsize=6.8, color=COLORS["ink"], pad=2)
        ax.text(0.55, 0.86, "p=0.0002", transform=ax.transAxes, fontsize=6.2, color=COLORS["up"])
        ax.set_yticks([])
        ax.set_xticks([])
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#333333")
    parent.text(0.98, 0.05, "5,000 label permutations", transform=parent.transAxes, ha="right", fontsize=6.6, color=COLORS["muted"])


def draw_chemical_substructures(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "C", "Matched chemical substructures in the KLHL9 example")
    cases = pd.read_csv(HERE / "figure5_klhl9_glucocorticoid_cases.csv")
    cases = cases.sort_values(["selected_gene_start", "selected_gene_end"]).reset_index(drop=True)
    n = len(cases)
    for i, (_, row) in enumerate(cases.iterrows()):
        left = 0.012 + i * (0.976 / n)
        ax = parent.inset_axes([left, 0.12, 0.17, 0.70])
        ax.axis("off")
        img = mol_image(row["smiles"], parse_atom_list(row["selected_fragment_atoms"]), size=(320, 210))
        if img is not None:
            ax.imshow(img)
        name = COMPOUND_LABELS.get(str(row["cmap_name"]), str(row["cmap_name"]))
        parent.text(left + 0.085, 0.86, name, transform=parent.transAxes, ha="center", va="bottom", fontsize=6.7, color=COLORS["ink"])
    parent.text(
        0.012,
        0.04,
        "Red atoms mark the DIRECT-selected chemical substructure; green windows in panel B mark the matched transcript handles.",
        transform=parent.transAxes,
        fontsize=6.7,
        color=COLORS["muted"],
    )


def draw_chembl_rich(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "E", "ChEMBL target-family alignment")
    chembl = load_json("figure5_chembl_fragment_target_summary.json")
    contingency = pd.read_csv(HERE / "figure5_chembl_event_level_target_family_contingency.csv", index_col=0)
    rows = ["amino_alcohol", "aromatic_amine"]
    cols = ["kinase", "nuclear_receptor", "enzyme_other", "protease", "transporter", "ion_channel", "other_or_unclassified"]
    frac = contingency.reindex(rows)[cols].fillna(0)
    frac = frac.div(frac.sum(axis=1), axis=0)
    data = frac.to_numpy()

    parent.text(
        0.02,
        0.84,
        f"{chembl['exact_mapped_molecules']} mapped molecules; {chembl['target_annotated_event_rows']:,} event-target rows; V=0.740",
        transform=parent.transAxes,
        fontsize=6.4,
        color=COLORS["muted"],
    )

    heat_ax = parent.inset_axes([0.02, 0.20, 0.58, 0.54])
    cmap = mcolors.LinearSegmentedColormap.from_list("chembl_direct", ["#F7F7F7", "#EEE4E0", "#D99A80", "#B74A2A"])
    heat_ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    heat_ax.set_yticks([0, 1], ["Amino alcohol", "Aromatic amine"])
    short_labels = ["Kinase", "Nuclear\nrec.", "Other\nenzyme", "Protease", "Transporter", "Ion\nchannel", "Other"]
    heat_ax.set_xticks(np.arange(len(cols)), short_labels)
    heat_ax.tick_params(axis="x", labelrotation=0, labelsize=5.8)
    heat_ax.tick_params(axis="y", labelsize=7.0)
    heat_ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    heat_ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    heat_ax.grid(which="minor", color="white", lw=1.0)
    heat_ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            color = "white" if value > 0.55 else COLORS["ink"]
            heat_ax.text(j, i, f"{value * 100:.0f}%", ha="center", va="center", fontsize=6.4, color=color)
    for side in ["top", "right"]:
        heat_ax.spines[side].set_visible(False)

    ex_ax = parent.inset_axes([0.66, 0.20, 0.32, 0.54])
    ex_ax.axis("off")
    ex_ax.text(
        0.00,
        0.98,
        "mapped examples",
        transform=ex_ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color=COLORS["ink"],
    )
    y = 0.78
    for family, name, target, target_family in CHEMBL_EXAMPLES:
        color = COLORS["up"] if family == "Aromatic amine" else COLORS["down"]
        ex_ax.scatter([0.02], [y + 0.01], s=28, color=color, transform=ex_ax.transAxes, clip_on=False)
        ex_ax.text(0.08, y + 0.04, name, transform=ex_ax.transAxes, ha="left", va="top", fontsize=6.5, color=COLORS["ink"])
        ex_ax.text(0.08, y - 0.06, f"{target}; {target_family}", transform=ex_ax.transAxes, ha="left", va="top", fontsize=5.8, color=COLORS["muted"])
        y -= 0.20


def draw_a_explanation_units(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "A", "High-confidence set")

    parent.text(0.05, 0.52, f"{EVENT_N:,}", transform=parent.transAxes, fontsize=24, fontweight="bold", color=COLORS["ink"], va="center")
    parent.text(0.05, 0.33, "events", transform=parent.transAxes, fontsize=7.6, color=COLORS["muted"], va="center")

    resp_ax = parent.inset_axes([0.25, 0.28, 0.25, 0.42])
    style_axis(resp_ax)
    resp_labels = ["down", "up"]
    resp_vals = [EVENT_RESPONSE_COUNTS[k] for k in resp_labels]
    resp_colors = [COLORS["down"], COLORS["up"]]
    resp_ax.barh(np.arange(2), resp_vals, color=resp_colors, height=0.42, alpha=0.88)
    resp_ax.set_yticks(np.arange(2), resp_labels)
    resp_ax.set_xticks([])
    resp_ax.set_title("response", fontsize=7.2, color=COLORS["muted"], pad=2)
    for yy, val in enumerate(resp_vals):
        resp_ax.text(val + 850, yy, f"{val:,}", va="center", fontsize=6.8, color=COLORS["ink"])
    resp_ax.set_xlim(0, max(resp_vals) * 1.25)
    for side in ["bottom", "top", "right"]:
        resp_ax.spines[side].set_visible(False)

    cell_ax = parent.inset_axes([0.58, 0.18, 0.36, 0.56])
    style_axis(cell_ax)
    cells = list(EVENT_CELL_COUNTS)
    vals = [EVENT_CELL_COUNTS[c] for c in cells]
    y = np.arange(len(cells))
    cell_ax.barh(y, vals, color=COLORS["selected"], height=0.42, alpha=0.86)
    cell_ax.set_yticks(y, cells)
    cell_ax.invert_yaxis()
    cell_ax.set_xticks([])
    cell_ax.set_title("cell lines", fontsize=7.2, color=COLORS["muted"], pad=2)
    for yy, val in zip(y, vals):
        cell_ax.text(val + 420, yy, f"{val:,}", va="center", fontsize=6.8, color=COLORS["ink"])
    cell_ax.set_xlim(0, max(vals) * 1.20)
    for side in ["bottom", "top", "right"]:
        cell_ax.spines[side].set_visible(False)


def draw_b_transcript_organization(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "B", "Transcript-window organization")

    bar_ax = parent.inset_axes([0.02, 0.18, 0.46, 0.68])
    style_axis(bar_ax)
    s = load_json("figure5_jaccard_permutation_summary.json")
    vals = [
        s["within_selected_jaccard_mean"],
        s["between_selected_jaccard_mean"],
        s["within_random_jaccard_mean"],
    ]
    labels = ["same\nmechanism", "different\nmechanism", "same\nmechanism\nrandom"]
    colors = [COLORS["selected"], COLORS["between"], COLORS["control"]]
    x = np.arange(3)
    bar_ax.bar(x, vals, width=0.55, color=colors, edgecolor="white", lw=0.7, zorder=3)
    bar_ax.set_ylim(0, 0.90)
    bar_ax.set_yticks([0.0, 0.3, 0.6, 0.9])
    bar_ax.set_xticks(x, labels)
    bar_ax.set_ylabel("Window overlap")
    bar_ax.grid(axis="y", color=COLORS["grid"], lw=0.55, zorder=0)
    for xi, val in zip(x, vals):
        bar_ax.text(xi, val + 0.022, f"{val:.3f}", ha="center", fontsize=7.8, color=COLORS["ink"])
    bar_ax.text(0.03, 0.94, f"n={EVENT_N:,}", transform=bar_ax.transAxes, fontsize=6.9, color=COLORS["muted"])
    bar_ax.text(2.55, 0.70, "+0.300\nvs random", ha="left", va="center", fontsize=7.0, color=COLORS["up"])
    bar_ax.text(2.55, 0.54, "+0.077\nvs different", ha="left", va="center", fontsize=6.8, color=COLORS["up"])
    bar_ax.set_xlim(-0.55, 3.28)

    null = pd.read_csv(HERE / "figure5_jaccard_label_permutation_null.csv")
    specs = [
        ("within_selected_minus_random_jaccard", s["within_selected_minus_random_jaccard"], "selected vs random"),
        ("within_minus_between_selected_jaccard", s["within_minus_between_selected_jaccard"], "same vs different"),
    ]
    for i, (col, obs, lab) in enumerate(specs):
        ax = parent.inset_axes([0.56 + i * 0.215, 0.28, 0.18, 0.48])
        vals_null = null[col]
        ax.hist(vals_null, bins=34, color="#D8D8D8", edgecolor="white", lw=0.25)
        ax.axvline(obs, color=COLORS["up"], lw=1.7)
        lo = min(vals_null.min(), obs)
        hi = max(vals_null.max(), obs)
        span = hi - lo
        ax.set_xlim(lo - 0.06 * span, hi + 0.22 * span)
        ax.set_title(lab, fontsize=6.8, color=COLORS["ink"], pad=2)
        ax.text(0.54, 0.84, "p=0.0002", transform=ax.transAxes, fontsize=6.2, color=COLORS["up"])
        ax.set_yticks([])
        ax.set_xticks([])
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#333333")
    parent.text(0.98, 0.08, "5,000 label permutations", transform=parent.transAxes, ha="right", fontsize=6.6, color=COLORS["muted"])


def draw_c_klhl9_inset(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "C", "Representative KLHL9 routing example")
    cases = pd.read_csv(HERE / "figure5_klhl9_glucocorticoid_cases.csv")
    cases = cases.sort_values(["selected_gene_start", "selected_gene_end"]).reset_index(drop=True)
    overlap_start = float(cases["selected_gene_start"].max())
    overlap_end = float(cases["selected_gene_end"].min())
    x_max = 1500

    ax = parent.inset_axes([0.10, 0.22, 0.86, 0.56])
    style_axis(ax)
    y = np.arange(len(cases))[::-1]
    labels = [COMPOUND_LABELS.get(str(name), str(name)) for name in cases["cmap_name"]]
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.7, len(cases) - 0.25)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=6.1)
    ax.set_xticks([0, 545, 1000, 1500], ["0", "545", "1000", "1500"])
    ax.tick_params(axis="x", labelsize=6.1)
    ax.axvline(545, color=COLORS["muted"], lw=0.75, ls="--", zorder=2)
    ax.axvspan(overlap_start, overlap_end, color=COLORS["selected"], alpha=0.07, zorder=0)
    for yy, (_, row) in zip(y, cases.iterrows()):
        start = float(row["selected_gene_start"])
        end = float(row["selected_gene_end"])
        ax.plot([0, x_max], [yy, yy], color=COLORS["track"], lw=5.5, solid_capstyle="butt", zorder=1)
        ax.plot([start, end], [yy, yy], color=COLORS["selected_light"], lw=6.4, solid_capstyle="butt", alpha=0.88, zorder=3)
        ax.plot([overlap_start, overlap_end], [yy, yy], color=COLORS["selected"], lw=6.4, solid_capstyle="butt", alpha=0.96, zorder=4)
    ax.set_xlabel("KLHL9 transcript coordinate (nt)", fontsize=6.2, labelpad=2)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    parent.text(
        0.10,
        0.09,
        "mean Jaccard=0.951; same-class control P=0.274",
        transform=parent.transAxes,
        fontsize=6.4,
        color=COLORS["muted"],
    )


def draw_c_paired_klhl9(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "C", "KLHL9 paired example")
    top_ax = parent.inset_axes([0.02, 0.50, 0.96, 0.37])
    style_axis(top_ax)
    draw_c_klhl9(top_ax, "enhanced", letter="", panel_title=None)
    top_ax.set_xlabel("")

    cases = pd.read_csv(HERE / "figure5_klhl9_glucocorticoid_cases.csv")
    cases = cases.sort_values(["selected_gene_start", "selected_gene_end"]).reset_index(drop=True)
    n = len(cases)
    for i, (_, row) in enumerate(cases.iterrows()):
        left = 0.02 + i * (0.96 / n)
        ax = parent.inset_axes([left, 0.08, 0.165, 0.22])
        ax.axis("off")
        img = mol_image(row["smiles"], parse_atom_list(row["selected_fragment_atoms"]), size=(300, 185))
        if img is not None:
            ax.imshow(img)
        name = COMPOUND_LABELS.get(str(row["cmap_name"]), str(row["cmap_name"]))
        parent.text(left + 0.082, 0.32, name, transform=parent.transAxes, ha="center", va="bottom", fontsize=6.4, color=COLORS["ink"])


def draw_e_chembl_coverage(parent: plt.Axes) -> None:
    parent.axis("off")
    title(parent, "E", "ChEMBL coverage")
    mapping = pd.read_csv(HERE / "figure5_chembl_mapping_success_by_family.csv")
    total = mapping[mapping["selected_family"] == "total"].iloc[0]
    family_rows = mapping[mapping["selected_family"].isin(["aromatic_amine", "amino_alcohol"])].copy()
    family_rows["label"] = family_rows["selected_family"].map(FAMILY_LABELS)

    attempted = int(total["attempted_compound_family_rows"])
    matched = int(total["exact_mapped_compound_family_rows"])
    molecules = int(total["exact_mapped_unique_chembl_molecules"])
    rate = float(total["mapping_rate"]) * 100

    parent.text(0.08, 0.73, f"{rate:.1f}%", transform=parent.transAxes, fontsize=24, fontweight="bold", color=COLORS["selected"], va="center")
    parent.text(0.40, 0.75, f"{matched:,} / {attempted:,}", transform=parent.transAxes, fontsize=12.0, fontweight="bold", color=COLORS["ink"], va="center")
    parent.text(0.40, 0.64, f"{molecules} mapped molecules", transform=parent.transAxes, fontsize=7.2, color=COLORS["muted"], va="center")

    x0, y0, w, h = 0.08, 0.48, 0.82, 0.065
    parent.add_patch(patches.Rectangle((x0, y0), w, h, transform=parent.transAxes, facecolor="#E3E3E3", edgecolor="none"))
    parent.add_patch(patches.Rectangle((x0, y0), w * (rate / 100), h, transform=parent.transAxes, facecolor=COLORS["selected"], edgecolor="none"))
    parent.text(x0, y0 - 0.06, "selected records", transform=parent.transAxes, fontsize=6.7, color=COLORS["muted"], ha="left")
    parent.text(x0 + w, y0 - 0.06, "exact matches", transform=parent.transAxes, fontsize=6.7, color=COLORS["muted"], ha="right")

    bar_ax = parent.inset_axes([0.16, 0.15, 0.72, 0.23])
    style_axis(bar_ax)
    family_rows = family_rows.sort_values("mapping_rate")
    y = np.arange(len(family_rows))
    vals = family_rows["mapping_rate"] * 100
    bar_ax.barh(y, vals, color=COLORS["selected"], height=0.42, alpha=0.88)
    bar_ax.set_yticks(y, family_rows["label"])
    bar_ax.set_xlim(0, 100)
    bar_ax.set_xlabel("Coverage in tested families (%)")
    bar_ax.grid(axis="x", color=COLORS["grid"], lw=0.5)
    for yy, val in zip(y, vals):
        bar_ax.text(val + 2.0, yy, f"{val:.1f}%", va="center", fontsize=7.0, color=COLORS["ink"])
    for side in ["top", "right"]:
        bar_ax.spines[side].set_visible(False)


def make_v3() -> None:
    fig = plt.figure(figsize=(12.2, 11.2), constrained_layout=False)
    gs = fig.add_gridspec(
        4,
        2,
        left=0.085,
        right=0.975,
        top=0.95,
        bottom=0.075,
        wspace=0.24,
        hspace=0.50,
        height_ratios=[0.86, 1.00, 1.48, 1.16],
        width_ratios=[1.16, 1.0],
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, :])
    ax_c = fig.add_subplot(gs[2, :])
    ax_d = fig.add_subplot(gs[3, 0])
    ax_e = fig.add_subplot(gs[3, 1])

    draw_a_explanation_units(ax_a)
    draw_b_transcript_organization(ax_b)
    draw_c_paired_klhl9(ax_c)
    style_axis(ax_d)
    draw_d_fragments(ax_d, "enhanced", letter="D", panel_title="Fragment direction")
    draw_e_chembl_coverage(ax_e)

    fig.savefig(OUT["v3_png"], dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT["v3_pdf"], bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_v1() -> None:
    fig = plt.figure(figsize=(11.7, 8.9), constrained_layout=False)
    gs = fig.add_gridspec(
        3,
        2,
        left=0.105,
        right=0.975,
        top=0.93,
        bottom=0.095,
        wspace=0.24,
        hspace=0.50,
        width_ratios=[1.55, 1.0],
        height_ratios=[1.02, 1.10, 1.16],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])
    for ax in [ax_a, ax_c, ax_d, ax_e]:
        style_axis(ax)
    draw_a_bars(ax_a)
    draw_b_permutation(ax_b, "safe")
    draw_c_klhl9(ax_c, "safe")
    draw_d_fragments(ax_d, "safe")
    draw_e_chembl(ax_e, fig, "safe")
    fig.savefig(OUT["v1_png"], dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT["v1_pdf"], bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_v2() -> None:
    fig = plt.figure(figsize=(11.7, 8.9), constrained_layout=False)
    gs = fig.add_gridspec(
        3,
        2,
        left=0.105,
        right=0.975,
        top=0.93,
        bottom=0.095,
        wspace=0.22,
        hspace=0.46,
        width_ratios=[1.20, 1.0],
        height_ratios=[0.92, 1.22, 1.12],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])
    for ax in [ax_a, ax_c, ax_d, ax_e]:
        style_axis(ax)
    draw_a_points(ax_a)
    draw_b_permutation(ax_b, "flow")
    draw_c_klhl9(ax_c, "flow")
    draw_d_fragments(ax_d, "flow")
    draw_e_chembl(ax_e, fig, "flow")
    fig.savefig(OUT["v2_png"], dpi=450, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT["v2_pdf"], bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    setup_style()
    make_v1()
    make_v2()
    make_v3()
    for key in ["v1_png", "v1_pdf", "v2_png", "v2_pdf", "v3_png", "v3_pdf"]:
        print(f"Wrote {OUT[key]}")


if __name__ == "__main__":
    main()
