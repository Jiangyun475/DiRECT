#!/usr/bin/env python3
"""Draw an NMI-style Figure 6 explanation audit panel.

This figure treats external evidence as an audit layer for DIRECT explanations,
not as an external accuracy benchmark.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"

SUMMARY = OUT / "figure6_external_explainability_nonoverlap_random_v1_summary_by_event_v2_traceable_B100_cpu.csv"
DETAIL = OUT / "figure6_external_explainability_nonoverlap_random_v1_detail_v2_traceable_B100_cpu.csv"
ROBUST = OUT / "figure6_external_explainability_nonoverlap_random_v1_robust_strong_cases_v2_traceable_B100_cpu.csv"
DROPPED = OUT / "figure6_external_explainability_nonoverlap_random_v1_dropped_missing_sequence_v2_traceable_B100_cpu.csv"

BASE_OUT = OUT / "figure6_external_explanation_audit_nmi_style"
REP_GENE = "GABPB1"

COLORS = {
    "text": "#263447",
    "axis": "#6B7280",
    "grid": "#E7EAF0",
    "random": "#C9D0DA",
    "random_dark": "#8E99A8",
    "traceable": "#AEB7C2",
    "effect": "#7F9DB9",
    "robust": "#2C8C84",
    "boundary": "#D45A5A",
    "not_robust": "#D5DAE2",
    "dropped": "#ECEFF3",
}


def setup_style() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    mpl.rcParams.update(
        {
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.75,
            "axes.edgecolor": COLORS["text"],
            "xtick.color": COLORS["axis"],
            "ytick.color": COLORS["axis"],
            "text.color": COLORS["text"],
            "axes.labelcolor": COLORS["text"],
            "figure.dpi": 180,
            "savefig.dpi": 600,
        }
    )


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.05) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=COLORS["text"],
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.grid(axis="x", color=COLORS["grid"], lw=0.55, zorder=0)
    ax.tick_params(length=2.4, width=0.7)


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    vals.sort()
    y = np.arange(1, len(vals) + 1) / len(vals)
    return vals, y


def plot_panel_a(ax: plt.Axes, summary: pd.DataFrame, dropped: pd.DataFrame) -> None:
    counts = summary["robust_explainability_tier"].value_counts().to_dict()
    robust_n = int(counts.get("robust_strong", 0))
    effect_n = int(counts.get("effect_size_only", 0))
    not_n = int(counts.get("not_robust", 0))
    traceable_n = int(len(summary))
    dropped_n = int(len(dropped))
    original_n = traceable_n + dropped_n

    ax.set_title("Audit cohort", loc="left", pad=7, fontweight="bold")
    add_panel_label(ax, "a")

    left = 0
    y = 0.52
    pieces = [
        ("robust strong", robust_n, COLORS["robust"]),
        ("effect-size only", effect_n, COLORS["effect"]),
        ("not robust", not_n, COLORS["not_robust"]),
    ]
    for label, value, color in pieces:
        ax.barh(y, value, left=left, height=0.25, color=color, edgecolor="white", lw=0.8)
        if value >= 4:
            ax.text(left + value / 2, y, str(value), ha="center", va="center", color="white" if label != "not robust" else COLORS["text"], fontsize=6.7, fontweight="bold")
        left += value

    ax.barh(0.14, dropped_n, left=traceable_n, height=0.16, color=COLORS["dropped"], edgecolor=COLORS["random_dark"], lw=0.7, hatch="////")
    ax.plot([0, original_n], [0.86, 0.86], color=COLORS["axis"], lw=0.8)
    ax.plot([0, 0], [0.82, 0.9], color=COLORS["axis"], lw=0.8)
    ax.plot([original_n, original_n], [0.82, 0.9], color=COLORS["axis"], lw=0.8)
    ax.text(original_n / 2, 0.94, f"{original_n} external audit candidates", ha="center", va="bottom", fontsize=6.8)

    ax.text(0, 0.71, f"{traceable_n} sequence-traceable", ha="left", va="bottom", fontsize=6.9)
    ax.text(traceable_n + dropped_n / 2, 0.31, f"{dropped_n} missing\nsequence", ha="center", va="bottom", fontsize=6.3, color=COLORS["axis"])
    ax.text(0, -0.08, "4 robust; 7 effect-size only; 6 not robust", ha="left", va="top", fontsize=6.2, color=COLORS["axis"])

    ax.set_xlim(0, original_n + 1.5)
    ax.set_ylim(-0.22, 1.05)
    ax.set_yticks([])
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("candidate events")
    clean_axis(ax)
    for spine in ("left", "right", "top"):
        ax.spines[spine].set_visible(False)


def plot_panel_b(fig: plt.Figure, gs_cell, summary: pd.DataFrame, detail: pd.DataFrame) -> None:
    sub = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_cell, wspace=0.28)
    rep_detail = detail.loc[detail["GeneSymbol"].eq(REP_GENE)].copy()
    rep_summary = summary.loc[summary["GeneSymbol"].eq(REP_GENE)].iloc[0]
    masks = [
        ("transcript window", "gene", "gene_random_p95"),
        ("chemical fragment", "fragment", "fragment_random_p95"),
        ("joint mask", "joint", "joint_random_p95"),
    ]
    axes = []
    for i, (title, prefix, p95_col) in enumerate(masks):
        ax = fig.add_subplot(sub[0, i])
        axes.append(ax)
        random_vals = rep_detail[f"{prefix}_random_abs_drop"].to_numpy()
        selected = float(np.nanmedian(rep_detail[f"{prefix}_selected_abs_drop"]))
        p95 = float(rep_summary[p95_col])
        xs, ys = ecdf(random_vals)
        ax.step(xs, ys, where="post", color=COLORS["random_dark"], lw=1.5)
        ax.fill_between(xs, 0, ys, step="post", color=COLORS["random"], alpha=0.28)
        ax.axvline(p95, color=COLORS["axis"], lw=1.0, ls=(0, (3, 2)))
        ax.axvline(selected, color=COLORS["robust"], lw=1.8)
        percentile = 100 * np.mean(random_vals <= selected)
        ax.text(
            0.98,
            0.08,
            f"selected > {percentile:.0f}%\nrandom masks",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.2,
            color=COLORS["robust"],
        )
        ax.set_title(title, pad=4)
        ax.set_ylim(0, 1.02)
        xmax = max(np.nanpercentile(random_vals, 99.5), selected) * 1.18
        ax.set_xlim(0, xmax)
        ax.set_xlabel("absolute logit drop")
        if i == 0:
            ax.set_ylabel("ECDF of random controls")
            add_panel_label(ax, "b", x=-0.24, y=1.34)
            ax.text(
                0.0,
                1.30,
                "Selected masks against matched non-overlap controls",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
            ax.text(
                0.0,
                1.16,
                "BPDE / A549 / GABPB1; B=100 random masks per fold",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=6.7,
                color=COLORS["axis"],
            )
        else:
            ax.set_yticklabels([])
        ax.grid(axis="y", color=COLORS["grid"], lw=0.55)
        ax.tick_params(length=2.4, width=0.7)
    return axes


def plot_panel_c(ax: plt.Axes, summary: pd.DataFrame) -> None:
    ax.set_title("Explanation robustness screen", loc="left", pad=7, fontweight="bold")
    add_panel_label(ax, "c")

    order = ["not_robust", "effect_size_only", "robust_strong"]
    color_map = {
        "not_robust": COLORS["not_robust"],
        "effect_size_only": COLORS["effect"],
        "robust_strong": COLORS["robust"],
    }
    edge_map = {
        "not_robust": "white",
        "effect_size_only": "white",
        "robust_strong": COLORS["text"],
    }

    norm = Normalize(vmin=summary["joint_ratio"].min(), vmax=summary["joint_ratio"].max())
    for tier in order:
        part = summary.loc[summary["robust_explainability_tier"].eq(tier)]
        sizes = 36 if tier != "robust_strong" else 58
        ax.scatter(
            part["gene_ratio"],
            part["fragment_ratio"],
            s=sizes,
            c=part["joint_ratio"],
            cmap="viridis",
            norm=norm,
            alpha=0.35 if tier == "not_robust" else 0.82,
            edgecolor=edge_map[tier],
            linewidth=0.6 if tier != "robust_strong" else 1.0,
            zorder=2 if tier != "robust_strong" else 4,
        )
        if tier == "robust_strong":
            ax.scatter(
                part["gene_ratio"],
                part["fragment_ratio"],
                s=112,
                facecolor="none",
                edgecolor=COLORS["robust"],
                linewidth=1.35,
                zorder=5,
            )

    ax.axvline(2.0, color=COLORS["axis"], lw=1.0, ls=(0, (3, 2)))
    ax.axhline(1.5, color=COLORS["axis"], lw=1.0, ls=(0, (3, 2)))
    ax.text(2.05, 1.05, "transcript >= 2", fontsize=6.0, color=COLORS["axis"], rotation=90, va="bottom")
    ax.text(0.75, 1.55, "fragment >= 1.5", fontsize=6.0, color=COLORS["axis"], va="bottom")

    offsets = {
        "GABPB1": (0.08, 0.08),
        "BLCAP": (0.16, -0.13),
        "SOX4": (-0.18, -0.20),
        "BHLHE40": (0.08, 0.13),
    }
    robust = summary.loc[summary["robust_explainability_tier"].eq("robust_strong")]
    for _, row in robust.iterrows():
        dx, dy = offsets.get(str(row["GeneSymbol"]), (0.06, 0.05))
        ax.text(
            row["gene_ratio"] + dx,
            row["fragment_ratio"] + dy,
            str(row["GeneSymbol"]),
            fontsize=6.6,
            fontweight="bold",
            color=COLORS["text"],
            zorder=6,
        )

    ax.set_xlim(0.6, 8.9)
    ax.set_ylim(1.0, 3.28)
    ax.set_xlabel("transcript-window selectivity ratio")
    ax.set_ylabel("chemical-fragment selectivity ratio")
    clean_axis(ax)
    ax.grid(axis="y", color=COLORS["grid"], lw=0.55)

    sm = mpl.cm.ScalarMappable(norm=norm, cmap="viridis")
    cbar = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("joint ratio", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6.0, length=2)

    handles = [
        mpl.lines.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["robust"], markeredgecolor=COLORS["text"], markersize=5.2, label="robust strong"),
        mpl.lines.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["effect"], markeredgecolor="white", markersize=5.2, label="effect-size only"),
        mpl.lines.Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["not_robust"], markeredgecolor="white", markersize=5.2, label="not robust"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.98), frameon=False, handletextpad=0.3)


def molecule_image(smiles: str, atom_text: str):
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        atoms = [int(x) for x in str(atom_text).split(",") if str(x).strip().isdigit()]
        return Draw.MolToImage(mol, size=(520, 310), highlightAtoms=atoms, kekulize=True)
    except Exception:
        return None


def plot_panel_d(ax: plt.Axes, robust: pd.DataFrame, detail: pd.DataFrame) -> None:
    ax.set_title("Representative readout", loc="left", pad=7, fontweight="bold")
    add_panel_label(ax, "d")
    ax.set_axis_off()

    row = robust.loc[robust["GeneSymbol"].eq(REP_GENE)].iloc[0]
    d = detail.loc[detail["GeneSymbol"].eq(REP_GENE)].copy()
    atom_text = d["selected_fragment_atoms"].mode().iloc[0]
    img = molecule_image(str(row["smiles"]), atom_text)

    ax.text(0.02, 0.96, "BPDE / A549 / GABPB1", transform=ax.transAxes, fontsize=7.1, fontweight="bold", va="top")
    ax.text(0.02, 0.89, "external DE down; DIRECT down", transform=ax.transAxes, fontsize=6.3, color=COLORS["axis"], va="top")

    if img is not None:
        ax.imshow(img, extent=(0.08, 0.92, 0.60, 0.82), aspect="auto")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    else:
        ax.text(0.5, 0.71, "BPDE structure\nselected fragment", transform=ax.transAxes, ha="center", va="center", fontsize=6.5)

    start = int(d["selected_gene_start"].median())
    end = int(d["selected_gene_end"].median())
    min_start = int(d["selected_gene_start"].min())
    max_end = int(d["selected_gene_end"].max())
    track_y = 0.36
    ax.plot([0.08, 0.95], [track_y, track_y], transform=ax.transAxes, color=COLORS["random_dark"], lw=2.0, solid_capstyle="round")
    x0 = 0.08 + 0.87 * (min_start / 2000)
    x1 = 0.08 + 0.87 * (max_end / 2000)
    xm0 = 0.08 + 0.87 * (start / 2000)
    xm1 = 0.08 + 0.87 * (end / 2000)
    ax.plot([x0, x1], [track_y, track_y], transform=ax.transAxes, color=COLORS["robust"], lw=5.2, solid_capstyle="butt", alpha=0.22)
    ax.plot([xm0, xm1], [track_y, track_y], transform=ax.transAxes, color=COLORS["robust"], lw=3.0, solid_capstyle="butt")
    ax.text(0.08, 0.405, "transcript input", transform=ax.transAxes, fontsize=6.0, color=COLORS["axis"], ha="left")
    ax.text(0.95, 0.405, "2 kb", transform=ax.transAxes, fontsize=6.0, color=COLORS["axis"], ha="right")
    ax.text(0.08, 0.292, f"selected window approx. {start}-{end} nt", transform=ax.transAxes, fontsize=6.2)

    ratios = [
        ("transcript", float(row["gene_ratio"])),
        ("fragment", float(row["fragment_ratio"])),
        ("joint", float(row["joint_ratio"])),
    ]
    y_positions = [0.20, 0.135, 0.07]
    max_ratio = 6.2
    for (label, value), yy in zip(ratios, y_positions):
        ax.text(0.08, yy, label, transform=ax.transAxes, ha="left", va="center", fontsize=6.2)
        ax.plot([0.38, 0.9], [yy, yy], transform=ax.transAxes, color=COLORS["grid"], lw=2.0, solid_capstyle="round")
        x_val = 0.38 + 0.52 * min(value, max_ratio) / max_ratio
        ax.plot([0.38, x_val], [yy, yy], transform=ax.transAxes, color=COLORS["robust"], lw=2.8, solid_capstyle="round")
        ax.scatter([x_val], [yy], transform=ax.transAxes, s=19, color=COLORS["robust"], zorder=4)
        ax.text(0.93, yy, f"{value:.1f}x", transform=ax.transAxes, ha="left", va="center", fontsize=6.2)

    ax.text(
        0.08,
        -0.045,
        "Boundary: input-level transcript region; not promoter or regulatory DNA.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.9,
        color=COLORS["boundary"],
    )


def main() -> None:
    setup_style()
    summary = pd.read_csv(SUMMARY)
    detail = pd.read_csv(DETAIL)
    robust = pd.read_csv(ROBUST)
    dropped = pd.read_csv(DROPPED)

    fig = plt.figure(figsize=(7.3, 4.9))
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[0.95, 1.26, 1.16],
        height_ratios=[1.0, 1.16],
        wspace=0.46,
        hspace=0.64,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    plot_panel_a(ax_a, summary, dropped)
    plot_panel_b(fig, gs[0, 1:3], summary, detail)
    ax_c = fig.add_subplot(gs[1, 0:2])
    plot_panel_c(ax_c, summary)
    ax_d = fig.add_subplot(gs[1, 2])
    plot_panel_d(ax_d, robust, detail)

    fig.text(
        0.015,
        0.012,
        "Ratio = mean absolute logit drop from the selected mask divided by matched non-overlap random masks; B=100 random controls.",
        fontsize=5.8,
        color=COLORS["axis"],
    )

    fig.savefig(f"{BASE_OUT}.svg", bbox_inches="tight")
    fig.savefig(f"{BASE_OUT}.pdf", bbox_inches="tight")
    fig.savefig(f"{BASE_OUT}.png", bbox_inches="tight", dpi=600)
    print(f"saved: {BASE_OUT}.svg")
    print(f"saved: {BASE_OUT}.pdf")
    print(f"saved: {BASE_OUT}.png")


if __name__ == "__main__":
    main()
