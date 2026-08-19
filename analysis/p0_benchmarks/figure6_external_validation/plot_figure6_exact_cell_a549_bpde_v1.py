#!/usr/bin/env python3
"""Plot a Figure 6 prototype for the GSE235681 exact-cell external audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
QC = OUT / "figure6_external_de_gse235681_a549_bpde_qc.json"
SUPPORT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_support_summary.csv"
THRESHOLD = OUT / "figure6_external_de_gse235681_a549_bpde_direct_threshold_sensitivity.csv"
MASK = OUT / "figure6_external_de_gse235681_a549_bpde_masking_annotated_summary.csv"

PNG_OUT = OUT / "figure6_exact_cell_external_audit_gse235681_v1.png"
PDF_OUT = OUT / "figure6_exact_cell_external_audit_gse235681_v1.pdf"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )


def panel_label(ax, label: str) -> None:
    ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")


def plot_funnel(ax, qc: dict, mask: pd.DataFrame) -> None:
    dual = mask[
        (mask["gene_selectivity_ratio"] >= 2.0)
        & (mask["fragment_selectivity_ratio"] >= 1.5)
        & (mask["joint_selectivity_ratio"] >= 2.0)
    ]
    labels = [
        "Measured genes",
        "External strong DE",
        "DIRECT input genes",
        "DIRECT strong DE",
        "Direction-matched cases",
        "Explanation-qualified",
    ]
    values = [
        qc["n_gene_rows_after_count_filter"],
        qc["n_fdr_lt_0_05_abs_logfc_ge_0_5"],
        qc["n_direct_predictable_events"],
        qc["n_direct_fdr_lt_0_05_abs_logfc_ge_0_5"],
        int(mask.shape[0]),
        int(dual.shape[0]),
    ]
    y = np.arange(len(labels))
    colors = ["#4C78A8", "#72B7B2", "#54A24B", "#F58518", "#B279A2", "#E45756"]
    ax.barh(y, values, color=colors, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Event count, log scale")
    ax.set_title("Exact-cell external audit funnel")
    for yi, value in enumerate(values):
        ax.text(value * 1.08, yi, f"{value:,}", va="center", ha="left", fontsize=7.5)
    ax.set_xlim(1, max(values) * 2.4)
    panel_label(ax, "A")


def plot_support(ax, support: pd.DataFrame) -> None:
    wanted = [
        ("all_direct_predictable", "All"),
        ("fdr_lt_0_05", "FDR<0.05"),
        ("strong_de_fdr_lt_0_05_abs_logfc_ge_0_5", "Strong DE"),
        ("strong_de_high_conf_ge_0_75", "Strong + conf>=0.75"),
        ("strong_de_high_conf_ge_0_90", "Strong + conf>=0.90"),
    ]
    rows = []
    for key, label in wanted:
        row = support[support["subset"].eq(key)].iloc[0]
        rows.append((label, float(row["balanced_support_rate"]), int(row["n"])))
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    ns = [r[2] for r in rows]
    x = np.arange(len(rows))
    colors = ["#4C78A8", "#72B7B2", "#54A24B", "#F58518", "#E45756"]
    ax.bar(x, vals, color=colors, width=0.68)
    ax.axhline(0.5, color="#333333", lw=1, ls="--", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.42, 0.68)
    ax.set_ylabel("Balanced direction support")
    ax.set_title("DIRECT direction support")
    for xi, val, n in zip(x, vals, ns):
        ax.text(xi, val + 0.008, f"{val:.2f}\nn={n}", ha="center", va="bottom", fontsize=7.2)
    panel_label(ax, "B")


def plot_threshold(ax, thresholds: pd.DataFrame) -> None:
    strong = thresholds[thresholds["subset"].str.startswith("strong_de")].copy()
    strong = strong.sort_values("confidence_threshold")
    ax.plot(
        strong["confidence_threshold"],
        strong["balanced_support_rate"],
        marker="o",
        color="#F58518",
        lw=1.8,
        label="Balanced support",
    )
    ax2 = ax.twinx()
    ax2.bar(
        strong["confidence_threshold"],
        strong["n"],
        width=0.028,
        color="#BAB0AC",
        alpha=0.45,
        label="n",
    )
    ax.axhline(0.5, color="#333333", lw=1, ls="--", alpha=0.75)
    ax.set_ylim(0.42, 0.70)
    ax2.set_ylim(0, max(strong["n"]) * 1.25)
    ax.set_xlabel("Mean confidence threshold")
    ax.set_ylabel("Balanced support")
    ax2.set_ylabel("Strong DE events")
    ax.set_title("Confidence threshold sensitivity")
    ax.grid(axis="y", color="#DDDDDD", lw=0.5, alpha=0.7)
    panel_label(ax, "C")


def plot_explanation(ax, mask: pd.DataFrame) -> None:
    relaxed = mask[
        (mask["gene_selectivity_ratio"] >= 2.0)
        & (mask["fragment_selectivity_ratio"] >= 1.5)
        & (mask["joint_selectivity_ratio"] >= 2.0)
    ].copy()
    sizes = 35 + 120 * (mask["mean_confidence"] - mask["mean_confidence"].min()) / (
        mask["mean_confidence"].max() - mask["mean_confidence"].min()
    )
    sc = ax.scatter(
        mask["gene_selectivity_ratio"],
        mask["fragment_selectivity_ratio"],
        c=mask["joint_selectivity_ratio"],
        s=sizes,
        cmap="viridis",
        alpha=0.78,
        edgecolor="white",
        linewidth=0.55,
    )
    ax.axvline(2.0, color="#333333", lw=1, ls="--", alpha=0.65)
    ax.axhline(1.5, color="#333333", lw=1, ls="--", alpha=0.65)
    ax.scatter(
        relaxed["gene_selectivity_ratio"],
        relaxed["fragment_selectivity_ratio"],
        facecolor="none",
        edgecolor="#E45756",
        s=185,
        linewidth=1.4,
    )
    for _, row in relaxed.iterrows():
        ax.text(
            row["gene_selectivity_ratio"] + 0.06,
            row["fragment_selectivity_ratio"] + 0.04,
            str(row["GeneSymbol"]),
            fontsize=7.5,
            weight="bold",
        )
    ax.set_xlabel("Transcript-region selectivity ratio")
    ax.set_ylabel("Chemical-fragment selectivity ratio")
    ax.set_title("Explanation-qualified case screen")
    ax.set_xlim(0.6, max(4.6, mask["gene_selectivity_ratio"].max() + 0.4))
    ax.set_ylim(0.45, max(3.2, mask["fragment_selectivity_ratio"].max() + 0.35))
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Joint selectivity ratio")
    panel_label(ax, "D")


def main() -> None:
    setup_style()
    qc = json.loads(QC.read_text())
    support = pd.read_csv(SUPPORT)
    thresholds = pd.read_csv(THRESHOLD)
    mask = pd.read_csv(MASK)

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2), constrained_layout=True)
    plot_funnel(axes[0, 0], qc, mask)
    plot_support(axes[0, 1], support)
    plot_threshold(axes[1, 0], thresholds)
    plot_explanation(axes[1, 1], mask)
    fig.suptitle("Figure 6 prototype: exact-cell A549 BPDE external audit", fontsize=12, fontweight="bold")
    fig.savefig(PNG_OUT, bbox_inches="tight")
    fig.savefig(PDF_OUT, bbox_inches="tight")
    print(json.dumps({"png": str(PNG_OUT), "pdf": str(PDF_OUT)}, indent=2))


if __name__ == "__main__":
    main()
