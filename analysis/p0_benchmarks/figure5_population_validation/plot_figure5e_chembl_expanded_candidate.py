#!/usr/bin/env python3
"""Draw a compact candidate Figure 5E panel from the expanded ChEMBL audit."""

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
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation/external_support_v2/chembl_expanded"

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
    "kinase": "Kinase",
    "nuclear_receptor": "Nuclear\nreceptor",
    "enzyme_other": "Other\nenzyme",
    "protease": "Protease",
    "transporter": "Transporter",
    "ion_channel": "Ion\nchannel",
    "other_or_unclassified": "Other",
}

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "halogenated_aromatic": "Halogenated aromatic",
    "amide": "Amide",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "tertiary_amine": "Tertiary amine",
    "cyclic_amine": "Cyclic amine",
}

ROW_ORDER = [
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

COLORS = {
    "ink": "#232323",
    "muted": "#6B6B6B",
    "grid": "#DADADA",
    "bar": "#B64B2A",
}


def main() -> None:
    mapping = pd.read_csv(OUT / "chembl_expanded_mapping_success_by_family.csv").set_index("family")
    contingency = pd.read_csv(OUT / "chembl_expanded_target_family_contingency.csv", index_col=0)
    for col in TARGET_ORDER:
        if col not in contingency.columns:
            contingency[col] = 0

    rows = [family for family in ROW_ORDER if family in mapping.index]
    contingency = contingency.reindex(rows).fillna(0)
    totals = contingency[TARGET_ORDER].sum(axis=1)
    frac = contingency[TARGET_ORDER].div(totals.replace(0, np.nan), axis=0)

    fig = plt.figure(figsize=(8.6, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 4.2], wspace=0.08)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1], sharey=ax_bar)

    y = np.arange(len(rows))
    rates = mapping.loc[rows, "mapping_rate"].to_numpy()
    ax_bar.barh(y, rates * 100, color=COLORS["bar"], height=0.58)
    ax_bar.set_xlim(0, 100)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([FAMILY_LABELS.get(row, row) for row in rows], fontsize=8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Exact match (%)", fontsize=8)
    ax_bar.set_title("ChEMBL audit coverage", loc="left", fontsize=9, fontweight="bold")
    ax_bar.grid(axis="x", color=COLORS["grid"], linewidth=0.6, alpha=0.7)
    ax_bar.tick_params(axis="x", labelsize=7)
    ax_bar.tick_params(axis="y", length=0)
    for spine in ["top", "right", "left"]:
        ax_bar.spines[spine].set_visible(False)
    for i, row in enumerate(rows):
        mapped = int(mapping.loc[row, "exact_mapped_compound_family_rows"])
        attempted = int(mapping.loc[row, "attempted_compound_family_rows"])
        ax_bar.text(
            min(rates[i] * 100 + 2, 98),
            i,
            f"{mapped}/{attempted}",
            va="center",
            ha="left" if rates[i] < 0.82 else "right",
            fontsize=6.6,
            color=COLORS["ink"],
        )

    data = frac.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "direct_chembl", ["#F8F8F8", "#F0E1DB", "#D89478", COLORS["bar"]]
    )
    cmap.set_bad("#F2F2F2")
    im = ax_heat.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax_heat.set_xticks(np.arange(len(TARGET_ORDER)), [TARGET_LABELS[x] for x in TARGET_ORDER], fontsize=7)
    ax_heat.tick_params(axis="y", left=False, labelleft=False)
    ax_heat.set_title("Target-family spectrum among exact-mapped compounds", loc="left", fontsize=9, fontweight="bold")
    for spine in ["top", "right", "left", "bottom"]:
        ax_heat.spines[spine].set_visible(False)
    ax_heat.set_xticks(np.arange(-0.5, len(TARGET_ORDER), 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax_heat.grid(which="minor", color="white", linewidth=1.0)
    ax_heat.tick_params(which="minor", bottom=False, left=False)

    for i, row in enumerate(rows):
        n_targets = int(totals.loc[row]) if row in totals.index and not pd.isna(totals.loc[row]) else 0
        for j, col in enumerate(TARGET_ORDER):
            val = frac.loc[row, col] if row in frac.index else np.nan
            if pd.notna(val) and val >= 0.10:
                ax_heat.text(
                    j,
                    i,
                    f"{val * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color="white" if val > 0.55 else COLORS["ink"],
                )
        if n_targets == 0:
            ax_heat.text(3, i, "no qualifying human binding activity", ha="center", va="center", fontsize=6.2, color=COLORS["muted"])
        else:
            ax_heat.text(len(TARGET_ORDER) + 0.05, i, f"n={n_targets}", va="center", ha="left", fontsize=6.5, color=COLORS["muted"])

    ax_heat.set_xlim(-0.5, len(TARGET_ORDER) + 0.85)
    cbar = fig.colorbar(im, ax=ax_heat, shrink=0.78, pad=0.015)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("Fraction of compound-target rows", fontsize=8)
    fig.suptitle("External traceability of selected chemical handles", x=0.01, ha="left", fontsize=10.5, fontweight="bold")

    for suffix in ["png", "pdf"]:
        fig.savefig(OUT / f"candidate_panelE_chembl_expanded_audit.{suffix}", dpi=450, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
