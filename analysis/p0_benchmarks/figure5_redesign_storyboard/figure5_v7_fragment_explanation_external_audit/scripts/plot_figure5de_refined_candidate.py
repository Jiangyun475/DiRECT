#!/usr/bin/env python3
"""Refined Figure 5D/E candidates from selected-vs-random ChEMBL target audit."""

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
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/figure5_v7_fragment_explanation_external_audit"
DATA = HERE / "data/figure5de_selected_vs_random_chembl_target_candidate"
FIG = HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#242424",
    "muted": "#6B6B6B",
    "grid": "#ECECEC",
    "selected": "#C45A3B",
    "selected_low": "#E3A28D",
    "random": "#B8B8B8",
    "heat": "Greens",
}

TARGET_ORDER = [
    "kinase",
    "gpcr",
    "nuclear_receptor",
    "ion_channel",
    "transporter",
    "protease",
    "epigenetic_regulator",
    "enzyme_other",
    "other_or_unclassified",
]
TARGET_LABELS = {
    "kinase": "Kinase",
    "gpcr": "GPCR",
    "nuclear_receptor": "Nuclear\nreceptor",
    "ion_channel": "Ion\nchannel",
    "transporter": "Transporter",
    "protease": "Protease",
    "epigenetic_regulator": "Epigenetic",
    "enzyme_other": "Other\nenzyme",
    "other_or_unclassified": "Other /\nunclassified",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.2,
            "axes.titlesize": 7.2,
            "axes.labelsize": 6.3,
            "xtick.labelsize": 5.6,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def draw_panel_d() -> None:
    support = pd.read_csv(DATA / "figure5d_group_selected_vs_random_support_summary.csv")
    delta = pd.read_csv(DATA / "figure5d_group_selected_vs_random_concentration_delta.csv")
    groups = sorted(delta["structure_group"].tolist())
    selected = support[support["source"].eq("selected")].set_index("structure_group").loc[groups]
    random = support[support["source"].eq("random")].set_index("structure_group").loc[groups]

    y = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(3.75, 2.45), constrained_layout=True)
    ax.barh(
        y + 0.16,
        selected["top_target_family_share"] * 100,
        height=0.30,
        color=[COLORS["selected_low"] if n < 50 else COLORS["selected"] for n in selected["target_annotated_molecules"]],
        label="selected",
    )
    ax.barh(
        y - 0.16,
        random["top_target_family_share"] * 100,
        height=0.30,
        color=COLORS["random"],
        label="matched random",
    )
    ax.set_yticks(y, groups)
    ax.set_xlim(0, 115)
    ax.set_xlabel("top target-family share (%)")
    ax.set_title("D  Target-family concentration", loc="left", fontweight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.08), ncol=2, handlelength=1.3, columnspacing=1.2)
    for yy, group in zip(y, groups):
        n_sel = int(selected.loc[group, "target_annotated_molecules"])
        n_rnd = int(random.loc[group, "target_annotated_molecules"])
        ax.text(
            113,
            yy + 0.16,
            f"n={n_sel:,}",
            va="center",
            ha="right",
            fontsize=5.1,
            color=COLORS["muted"] if n_sel >= 50 else COLORS["selected"],
        )
        ax.text(113, yy - 0.16, f"n={n_rnd:,}", va="center", ha="right", fontsize=5.1, color=COLORS["muted"])
    fig.savefig(FIG / "panel_d_selected_vs_random_chembl_target_concentration_refined_candidate.png", dpi=450)
    fig.savefig(FIG / "panel_d_selected_vs_random_chembl_target_concentration_refined_candidate.pdf")
    plt.close(fig)


def draw_panel_e() -> None:
    support = pd.read_csv(DATA / "figure5d_group_selected_vs_random_support_summary.csv")
    heat = pd.read_csv(DATA / "figure5e_group_target_family_counts_long.csv")
    selected_support = support[support["source"].eq("selected")].set_index("structure_group")
    groups = sorted(selected_support.index.tolist())
    selected_heat = heat[heat["source"].eq("selected")].copy()
    matrix = (
        selected_heat.pivot_table(index="structure_group", columns="target_family", values="molecule_count", aggfunc="sum", fill_value=0)
        .reindex(index=groups, columns=TARGET_ORDER, fill_value=0)
    )
    frac = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    row_labels = [f"{g}  n={int(selected_support.loc[g, 'target_annotated_molecules']):,}" for g in groups]

    fig, ax = plt.subplots(figsize=(4.95, 2.55), constrained_layout=True)
    vals = frac.to_numpy() * 100
    im = ax.imshow(vals, aspect="auto", cmap=COLORS["heat"], vmin=0, vmax=100)
    ax.set_yticks(np.arange(len(groups)), row_labels)
    ax.set_xticks(np.arange(len(TARGET_ORDER)), [TARGET_LABELS[x] for x in TARGET_ORDER], rotation=35, ha="right")
    ax.set_title("E  Selected-group ChEMBL target spectrum", loc="left", fontweight="bold")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            val = vals[i, j]
            if val >= 3:
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=5.0, color=COLORS["ink"])
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("% target-annotated molecules")
    fig.savefig(FIG / "panel_e_selected_group_chembl_target_family_spectrum_refined_candidate.png", dpi=450)
    fig.savefig(FIG / "panel_e_selected_group_chembl_target_family_spectrum_refined_candidate.pdf")
    plt.close(fig)


def main() -> None:
    setup_style()
    draw_panel_d()
    draw_panel_e()
    print(f"Wrote refined Figure 5D/E candidate panels to {FIG}")


if __name__ == "__main__":
    main()
