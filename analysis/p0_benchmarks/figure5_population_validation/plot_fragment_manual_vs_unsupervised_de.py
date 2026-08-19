#!/usr/bin/env python3
"""Supplementary D/E-style comparison of manual SMARTS families and unsupervised clusters."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
AUDIT = HERE / "fragment_unsupervised_audit"
CHEMBL = HERE / "external_support_v2/chembl_expanded"
HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/"
    "high_confidence_events_with_fragment_families.csv"
)

OUT_PNG = AUDIT / "manual_vs_unsupervised_DE_comparison.png"
OUT_PDF = AUDIT / "manual_vs_unsupervised_DE_comparison.pdf"

COLORS = {
    "ink": "#262626",
    "muted": "#6A6A6A",
    "grid": "#E8E8E8",
    "up": "#B84D32",
    "down": "#4F79A8",
    "manual": "#B84D32",
    "cluster": "#5E7F95",
    "chembl": "#3F7D70",
}

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "halogenated_aromatic": "Halogenated",
    "heteroaromatic_ring": "Heteroarom. ring",
    "aliphatic_heterocycle": "Aliph. heterocycle",
    "ester_or_lactone": "Ester/lactone",
    "cyclic_amine": "Cyclic amine",
    "tertiary_amine": "Tertiary amine",
}


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.titlesize": 9,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def log_odds_table(events: pd.DataFrame, group_col: str, groups: list) -> pd.DataFrame:
    rows = []
    total_up = int((events["label"] == 1).sum())
    total_down = int((events["label"] == 0).sum())
    for group in groups:
        mask = events[group_col].eq(group)
        up = int(((events["label"] == 1) & mask).sum())
        down = int(((events["label"] == 0) & mask).sum())
        other_up = total_up - up
        other_down = total_down - down
        odds_ratio, p = fisher_exact([[up, down], [other_up, other_down]])
        # Haldane correction for finite log odds.
        log_or = np.log(((up + 0.5) / (down + 0.5)) / ((other_up + 0.5) / (other_down + 0.5)))
        se = np.sqrt(1 / (up + 0.5) + 1 / (down + 0.5) + 1 / (other_up + 0.5) + 1 / (other_down + 0.5))
        rows.append(
            {
                group_col: group,
                "n_events": int(mask.sum()),
                "up_fraction": up / max(up + down, 1),
                "log_odds_ratio_up": float(log_or),
                "low": float(log_or - 1.96 * se),
                "high": float(log_or + 1.96 * se),
                "p": float(p),
            }
        )
    return pd.DataFrame(rows)


def draw_direction(ax: plt.Axes, df: pd.DataFrame, label_col: str, title: str, color_mode: str = "signed") -> None:
    df = df.sort_values("log_odds_ratio_up")
    y = np.arange(len(df))
    ax.axvline(0, color="#555555", linewidth=0.75)
    for yy, row in zip(y, df.itertuples(index=False)):
        val = row.log_odds_ratio_up
        color = COLORS["up"] if (color_mode == "signed" and val >= 0) else COLORS["down"] if color_mode == "signed" else COLORS["cluster"]
        ax.plot([row.low, row.high], [yy, yy], color="#BBBBBB", linewidth=1.0)
        ax.plot([0, val], [yy, yy], color=color, linewidth=3.2, solid_capstyle="round", alpha=0.82)
        ax.scatter([val], [yy], s=24, color=color, edgecolor="white", linewidth=0.45, zorder=3)
    ax.set_yticks(y, df[label_col])
    ax.set_xlabel("log odds toward up response")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)


def draw_mapping(ax: plt.Axes, df: pd.DataFrame, label_col: str, title: str, color: str) -> None:
    df = df.sort_values("mapping_rate")
    y = np.arange(len(df))
    rates = df["mapping_rate"].to_numpy() * 100
    ax.barh(y, rates, color=color, height=0.56)
    ax.set_yticks(y, df[label_col])
    ax.set_xlim(0, 100)
    ax.set_xlabel("exact ChEMBL match (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5)
    for yy, row, rate in zip(y, df.itertuples(index=False), rates):
        ax.text(min(rate + 2, 98), yy, f"{int(row.exact_mapped_rows)}/{int(row.attempted_rows)}", va="center", fontsize=6.2)


def main() -> None:
    setup()
    events = pd.read_csv(
        HIGH_CONF,
        usecols=["event_id", "compound_id", "smiles", "label", "selected_fragment_smiles", "selected_family_primary"],
    )
    events["label"] = events["label"].astype(int)

    manual_keep = [
        "amino_alcohol",
        "aliphatic_heterocycle",
        "heteroaromatic_ring",
        "ester_or_lactone",
        "amide",
        "halogenated_aromatic",
        "aromatic_ring",
        "aromatic_amine",
    ]
    manual_direction = log_odds_table(events, "selected_family_primary", manual_keep)
    manual_direction["label"] = manual_direction["selected_family_primary"].map(FAMILY_LABELS)

    cluster_assign = pd.read_csv(AUDIT / "fragment_level_unsupervised_cluster_assignments.csv")
    cluster_summary = pd.read_csv(AUDIT / "unsupervised_cluster_summary.csv")
    top_clusters = cluster_summary.head(8)[["cluster_id", "cluster_rank", "n_events", "dominant_manual_family"]].copy()
    frag_to_cluster = dict(zip(cluster_assign["selected_fragment_smiles"], cluster_assign["cluster_id"]))
    clustered_events = events[events["selected_fragment_smiles"].isin(frag_to_cluster)].copy()
    clustered_events["cluster_id"] = clustered_events["selected_fragment_smiles"].map(frag_to_cluster)
    cluster_direction = log_odds_table(clustered_events, "cluster_id", top_clusters["cluster_id"].tolist())
    cluster_direction = cluster_direction.merge(top_clusters, on="cluster_id", how="left")
    cluster_direction["label"] = cluster_direction.apply(
        lambda r: f"C{int(r.cluster_rank)} ({FAMILY_LABELS.get(r.dominant_manual_family, r.dominant_manual_family)})",
        axis=1,
    )

    manual_mapping = pd.read_csv(CHEMBL / "chembl_expanded_mapping_success_by_family.csv")
    manual_mapping = manual_mapping[manual_mapping["family"].isin(manual_keep)].copy()
    manual_mapping["label"] = manual_mapping["family"].map(FAMILY_LABELS)
    manual_mapping = manual_mapping.rename(
        columns={
            "attempted_compound_family_rows": "attempted_rows",
            "exact_mapped_compound_family_rows": "exact_mapped_rows",
        }
    )

    focus = pd.read_csv(CHEMBL / "chembl_expanded_focus_compounds.csv", usecols=["event_id", "compound_id", "family"])
    mapped = pd.read_csv(CHEMBL / "chembl_expanded_exact_mapped_compounds.csv", usecols=["compound_id"]).drop_duplicates()
    focus = focus.merge(events[["event_id", "selected_fragment_smiles"]], on="event_id", how="left")
    focus = focus[focus["selected_fragment_smiles"].isin(frag_to_cluster)].copy()
    focus["cluster_id"] = focus["selected_fragment_smiles"].map(frag_to_cluster)
    focus = focus.merge(top_clusters[["cluster_id", "cluster_rank", "dominant_manual_family"]], on="cluster_id", how="inner")
    focus_rows = focus.drop_duplicates(["cluster_id", "compound_id"]).copy()
    focus_rows["mapped"] = focus_rows["compound_id"].isin(set(mapped["compound_id"]))
    cluster_mapping = (
        focus_rows.groupby(["cluster_id", "cluster_rank", "dominant_manual_family"])
        .agg(attempted_rows=("compound_id", "count"), exact_mapped_rows=("mapped", "sum"))
        .reset_index()
    )
    cluster_mapping["mapping_rate"] = cluster_mapping["exact_mapped_rows"] / cluster_mapping["attempted_rows"]
    cluster_mapping["label"] = cluster_mapping.apply(
        lambda r: f"C{int(r.cluster_rank)} ({FAMILY_LABELS.get(r.dominant_manual_family, r.dominant_manual_family)})",
        axis=1,
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.0), constrained_layout=True)
    draw_direction(axes[0, 0], manual_direction, "label", "Manual SMARTS families: response direction")
    draw_direction(axes[0, 1], cluster_direction, "label", "Unsupervised clusters: response direction", color_mode="cluster")
    draw_mapping(axes[1, 0], manual_mapping, "label", "Manual SMARTS families: ChEMBL exact match", COLORS["chembl"])
    draw_mapping(axes[1, 1], cluster_mapping, "label", "Unsupervised clusters: ChEMBL exact match", COLORS["cluster"])
    axes[1, 1].text(
        0.0,
        -0.23,
        "Cluster panel uses the existing ChEMBL audit rows projected onto top unsupervised clusters.",
        transform=axes[1, 1].transAxes,
        fontsize=6.4,
        color=COLORS["muted"],
    )
    fig.savefig(OUT_PNG, dpi=350)
    fig.savefig(OUT_PDF)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
