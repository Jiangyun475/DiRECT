#!/usr/bin/env python3
"""Plot SI audit for SMARTS dictionary imbalance and unsupervised fragment groups."""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/figure5_v7_fragment_explanation_external_audit"
AUDIT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation/fragment_unsupervised_audit"
DATA = HERE / "data"
FIG = HERE / "figures"
DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

OUT_TABLE = DATA / "si_fragment_dictionary_imbalance_structure_groups.csv"
OUT_SUMMARY = DATA / "si_fragment_dictionary_imbalance_direction_by_family.csv"
OUT_PNG = FIG / "supp_figure5_v7_fragment_dictionary_imbalance.png"
OUT_PDF = FIG / "supp_figure5_v7_fragment_dictionary_imbalance.pdf"

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "cyclic_amine": "Cyclic amine",
    "ester_or_lactone": "Ester/lactone",
    "halogenated_aromatic": "Halogenated",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "tertiary_amine": "Tertiary amine",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "unassigned": "Fallback",
    "unassigned_heteroatom": "Fallback heteroatom",
    "unassigned_aliphatic": "Fallback aliphatic",
    "urea_or_carbamate": "Urea/carbamate",
}

SHORT_FAMILY_LABELS = {
    "Amino alcohol": "amino alc.",
    "Cyclic amine": "cyclic amine",
    "Aliphatic heterocycle": "aliph. het.",
    "Fallback": "fallback",
    "Fallback heteroatom": "fallback het.",
    "Tertiary amine": "tert. amine",
    "Aromatic ring": "arom. ring",
}

COLORS = {
    "ink": "#222222",
    "muted": "#666666",
    "axis": "#555555",
    "grid": "#EAEAEA",
    "up": "#C45A3B",
    "down": "#3F6FA6",
    "near": "#A9A9A9",
    "up_light": "#E8B19F",
    "down_light": "#9CB6D6",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(colors=COLORS["ink"], width=0.5)
    ax.spines["left"].set_color(COLORS["axis"])
    ax.spines["bottom"].set_color(COLORS["axis"])
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.xaxis.label.set_color(COLORS["ink"])
    ax.yaxis.label.set_color(COLORS["ink"])


def title(ax: plt.Axes, letter: str, text: str) -> None:
    ax.text(-0.055, 1.08, letter.lower(), transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="top")
    ax.text(0.0, 1.08, text, transform=ax.transAxes, fontsize=8.3, fontweight="bold", va="top")


def log_or(up: float, down: float, total_up: float, total_down: float) -> float:
    other_up = total_up - up
    other_down = total_down - down
    return math.log(((up + 0.5) / (down + 0.5)) / ((other_up + 0.5) / (other_down + 0.5)))


def compact_n(value: float | int) -> str:
    value = int(round(value))
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def mol_image(smiles: str, size: tuple[int, int] = (190, 115)) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
    if mol is None:
        return np.ones((size[1], size[0], 3), dtype=float)
    return np.asarray(Draw.MolToImage(mol, size=size, kekulize=True))


def load_cluster_table() -> pd.DataFrame:
    clusters = pd.read_csv(AUDIT / "unsupervised_cluster_summary.csv")
    total_events = clusters["n_events"].sum()
    total_up = float((clusters["n_events"] * clusters["up_fraction"]).sum())
    total_down = float(total_events - total_up)
    clusters["up_n"] = clusters["n_events"] * clusters["up_fraction"]
    clusters["down_n"] = clusters["n_events"] - clusters["up_n"]
    clusters["log_odds_ratio_up"] = [
        log_or(row.up_n, row.down_n, total_up, total_down)
        for row in clusters.itertuples(index=False)
    ]
    clusters["direction_bucket"] = np.select(
        [clusters["log_odds_ratio_up"] <= -0.4, clusters["log_odds_ratio_up"] >= 0.4],
        ["down-associated", "up-associated"],
        default="near-neutral",
    )
    clusters["family_label"] = clusters["dominant_manual_family"].map(FAMILY_LABELS).fillna(clusters["dominant_manual_family"])
    return clusters


def selected_structure_groups(clusters: pd.DataFrame) -> pd.DataFrame:
    down = clusters[(clusters["n_events"] >= 100) & (clusters["log_odds_ratio_up"] <= -0.4)].sort_values(
        ["n_events", "log_odds_ratio_up"], ascending=[False, True]
    ).head(6)
    up = clusters[(clusters["n_events"] >= 100) & (clusters["log_odds_ratio_up"] >= 0.4)].sort_values(
        ["n_events", "log_odds_ratio_up"], ascending=[False, False]
    ).head(6)
    groups = pd.concat([down, up], ignore_index=True).copy()
    groups.insert(0, "structure_group", [f"Structure group {i}" for i in range(1, len(groups) + 1)])
    groups["short_group"] = [f"S{i}" for i in range(1, len(groups) + 1)]
    keep = [
        "structure_group",
        "short_group",
        "cluster_rank",
        "cluster_id",
        "n_events",
        "up_n",
        "down_n",
        "up_fraction",
        "log_odds_ratio_up",
        "direction_bucket",
        "dominant_manual_family",
        "family_label",
        "dominant_manual_family_fraction",
        "n_unique_fragments",
        "representative_fragment_smiles",
        "representative_fragment_events",
    ]
    groups[keep].to_csv(OUT_TABLE, index=False)
    return groups[keep]


def draw_panel_a(ax: plt.Axes) -> None:
    title(ax, "A", "SMARTS dictionary view compresses uneven family sizes")
    panel = pd.read_csv(DATA / "panel_c_selected_substructure_family_direction.csv").copy()
    panel["family_label"] = panel["fragment_family"].map(FAMILY_LABELS).fillna(panel["family_label"])
    panel = panel.sort_values("n_events", ascending=True)
    y = np.arange(len(panel))
    ax.barh(y, panel["down_n"], color=COLORS["down_light"], height=0.58, label="down events")
    ax.barh(y, panel["up_n"], left=panel["down_n"], color=COLORS["up_light"], height=0.58, label="up events")
    ax.set_yticks(y, [f"{r.family_label}  n={compact_n(r.n_events)}" for r in panel.itertuples(index=False)])
    ax.set_xlabel("selected-fragment family events")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.45)
    ax.legend(frameon=False, loc="lower right", fontsize=6.0)
    style_axis(ax)


def draw_panel_b(ax: plt.Axes, groups: pd.DataFrame) -> None:
    title(ax, "B", "Unsupervised structure groups reveal multiple down-associated clusters")
    plot = groups.sort_values("log_odds_ratio_up", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot))
    colors = [COLORS["up"] if v >= 0 else COLORS["down"] for v in plot["log_odds_ratio_up"]]
    ax.axvline(0, color=COLORS["axis"], linewidth=0.6)
    ax.barh(y, plot["log_odds_ratio_up"], color=colors, height=0.54)
    labels = [
        f"{r.short_group}  {SHORT_FAMILY_LABELS.get(r.family_label, r.family_label)}\nn={compact_n(r.n_events)}"
        for r in plot.itertuples(index=False)
    ]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelsize=5.7)
    ax.set_xlabel("log odds toward up response")
    ax.set_xlim(-1.18, 1.18)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.45)
    for yy, row in zip(y, plot.itertuples(index=False)):
        xpos = row.log_odds_ratio_up + (0.035 if row.log_odds_ratio_up >= 0 else -0.035)
        ha = "left" if row.log_odds_ratio_up >= 0 else "right"
        ax.text(xpos, yy, f"{row.log_odds_ratio_up:.2f}", va="center", ha=ha, fontsize=5.8, color=COLORS["ink"])
    style_axis(ax)


def draw_panel_c(parent: plt.Axes, groups: pd.DataFrame) -> None:
    parent.axis("off")
    title(parent, "C", "Example selected structures for neutral structure-group labels")
    for idx, row in enumerate(groups.itertuples(index=False)):
        rr, cc = divmod(idx, 4)
        x0 = 0.03 + cc * 0.24
        y0 = 0.72 - rr * 0.30
        mol_ax = parent.inset_axes([x0, y0, 0.16, 0.13])
        mol_ax.axis("off")
        mol_ax.imshow(mol_image(row.representative_fragment_smiles))
        color = COLORS["up"] if row.log_odds_ratio_up >= 0 else COLORS["down"]
        parent.text(
            x0 + 0.08,
            y0 - 0.025,
            f"{row.short_group}: {row.family_label}\nlogOR={row.log_odds_ratio_up:.2f}, n={compact_n(row.n_events)}",
            transform=parent.transAxes,
            ha="center",
            va="top",
            fontsize=5.5,
            linespacing=0.95,
            color=color,
        )


def draw_panel_d(ax: plt.Axes, clusters: pd.DataFrame) -> pd.DataFrame:
    title(ax, "D", "Structure groups map to broad and fallback labels")
    focus = clusters[clusters["n_events"] >= 100].copy()
    counts = (
        focus.groupby(["family_label", "direction_bucket"])
        .size()
        .rename("n_structure_groups")
        .reset_index()
    )
    order = (
        counts.groupby("family_label")["n_structure_groups"].sum().sort_values(ascending=True).index.tolist()
    )
    buckets = ["down-associated", "near-neutral", "up-associated"]
    colors = {
        "down-associated": COLORS["down"],
        "near-neutral": COLORS["near"],
        "up-associated": COLORS["up"],
    }
    pivot = counts.pivot(index="family_label", columns="direction_bucket", values="n_structure_groups").reindex(order).fillna(0)
    y = np.arange(len(pivot))
    left = np.zeros(len(pivot))
    for bucket in buckets:
        vals = pivot.get(bucket, pd.Series(0, index=pivot.index)).to_numpy()
        ax.barh(y, vals, left=left, color=colors[bucket], height=0.55, label=bucket.replace("-", " "))
        left += vals
    ax.set_yticks(y, pivot.index)
    ax.set_xlabel("number of high-frequency structure groups")
    ax.set_xticks(range(0, int(max(left)) + 2, 2))
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.45)
    ax.legend(frameon=False, loc="lower right", fontsize=5.8)
    style_axis(ax)
    counts.to_csv(OUT_SUMMARY, index=False)
    return counts


def main() -> None:
    setup_style()
    clusters = load_cluster_table()
    groups = selected_structure_groups(clusters)

    fig = plt.figure(figsize=(10.8, 8.4), constrained_layout=False)
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.05, 1.15, 1.45],
        width_ratios=[1.05, 1.15],
        hspace=0.68,
        wspace=0.82,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0:2, 1])
    ax_c = fig.add_subplot(gs[2, :])
    ax_d = fig.add_subplot(gs[1, 0])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b, groups)
    draw_panel_d(ax_d, clusters)
    draw_panel_c(ax_c, groups)

    fig.savefig(OUT_PNG, dpi=320, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_TABLE}")
    print(f"Wrote {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
