#!/usr/bin/env python3
"""Paper-facing Figure 6 candidate: external evidence audit.

This figure is intentionally framed as an external evidence audit and
support/enrichment display, not as a broad external binary benchmark.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"

CTD_AGG = OUT / "figure6_environmental_direct_prediction_aggregates_stringent_external_new.csv"
BPDE_SUPPORT = OUT / "figure6_external_de_gse235681_a549_bpde_direct_support_summary.csv"
BPDE_THRESH = OUT / "figure6_external_de_gse235681_a549_bpde_direct_threshold_sensitivity.csv"
BPDE_MASK = OUT / "figure6_external_de_gse235681_a549_bpde_masking_annotated_summary.csv"
BALANCED_PANEL = OUT / "figure6_external_key_chemical_panel_v3_balanced_explainable.csv"

PNG = OUT / "figure6_external_evidence_audit_v6.png"
PDF = OUT / "figure6_external_evidence_audit_v6.pdf"
LEGEND_CN = OUT / "FIGURE6_EXTERNAL_EVIDENCE_AUDIT_V6_LEGEND_CN.md"

INK = "#223044"
MUTED = "#647084"
GRID = "#e6ebf2"
GREEN = "#2f9c67"
RED = "#c94d45"
BLUE = "#3f6fa9"
ORANGE = "#f58518"
PURPLE = "#7b61a8"
TEAL = "#1b9e77"
DOWN = "#386cb0"
UP = "#c83b3b"


DISPLAY_CHEMICALS = [
    "Formaldehyde",
    "mercuric bromide",
    "Aflatoxin B1",
    "bisphenol S",
    "Paraquat",
    "Hydrogen Peroxide",
    "3,4,5,3',4'-pentachlorobiphenyl",
    "Dibutyl Phthalate",
    "Diethylhexyl Phthalate",
    "Atrazine",
    "Benzene",
    "deoxynivalenol",
    "Zearalenone",
    "tributyltin",
]


def short_name(name: str) -> str:
    mapping = {
        "3,4,5,3',4'-pentachlorobiphenyl": "PCB126",
        "Diethylhexyl Phthalate": "DEHP",
        "Dibutyl Phthalate": "DBP",
        "Hydrogen Peroxide": "H2O2",
        "mercuric bromide": "HgBr2",
        "deoxynivalenol": "DON",
    }
    return mapping.get(str(name), str(name))


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 220,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.03,
        1.075,
        letter,
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        color=INK,
        va="bottom",
    )
    ax.text(
        0.055,
        1.075,
        title,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=INK,
        va="bottom",
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def pmid_count(series: pd.Series) -> int:
    pmids: set[str] = set()
    for value in series.dropna().astype(str):
        for part in value.replace(";", "|").split("|"):
            part = part.strip()
            if part and part.lower() != "nan":
                pmids.add(part)
    return len(pmids)


def card(ax: plt.Axes, x: float, y: float, w: float, h: float, value: str, label: str, color: str, face: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=ax.transAxes,
        fc=face,
        ec="none",
    )
    ax.add_patch(patch)
    ax.text(x + 0.035, y + h * 0.61, value, transform=ax.transAxes, fontsize=21, fontweight="bold", color=color, va="center")
    ax.text(
        x + 0.035,
        y + h * 0.27,
        label,
        transform=ax.transAxes,
        fontsize=7.7,
        color=MUTED,
        va="center",
        linespacing=1.05,
    )


def draw_evidence_frame(ax: plt.Axes, ctd: pd.DataFrame, bpde_support: pd.DataFrame, balanced: pd.DataFrame) -> None:
    ax.set_axis_off()
    panel_label(ax, "a", "External evidence frame")

    matched = int(ctd["aggregate_match_status"].eq("direction_matched").sum())
    total = int(len(ctd))
    high = bpde_support[bpde_support["subset"].eq("strong_de_high_conf_ge_0_75")].iloc[0]
    up_down = balanced["external_direction"].value_counts().reindex(["up", "down"]).fillna(0).astype(int)

    ax.text(
        0.015,
        0.78,
        "DIRECT external audit is shown as support enrichment and evidence coverage",
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.015,
        0.64,
        "Panels use aligned evidence sets: CTD/PubMed direct mRNA records, exact-cell RNA-seq, and balanced exact-cell literature cases.",
        transform=ax.transAxes,
        fontsize=9.2,
        color=MUTED,
    )

    card(
        ax,
        0.015,
        0.16,
        0.18,
        0.30,
        f"{matched}/{total}",
        "direct CTD mRNA\nconsistent records",
        GREEN,
        "#dcefe6",
    )
    card(
        ax,
        0.215,
        0.16,
        0.18,
        0.30,
        f"{float(high['balanced_support_rate']):.2f}",
        f"BPDE strong DE\nconfidence >=0.75, n={int(high['n'])}",
        ORANGE,
        "#f5e5d2",
    )
    card(
        ax,
        0.415,
        0.16,
        0.18,
        0.30,
        str(len(balanced)),
        f"exact-cell cases\n{up_down['up']} up / {up_down['down']} down",
        BLUE,
        "#dce8f6",
    )
    card(
        ax,
        0.615,
        0.16,
        0.18,
        0.30,
        str(balanced["ChemicalName"].nunique()),
        "compounds in\nbalanced panel",
        TEAL,
        "#d9eee8",
    )
    card(
        ax,
        0.815,
        0.16,
        0.17,
        0.30,
        str(pmid_count(balanced["direct_exact_cell_pmids"])),
        "PubMed records\nsupporting cases",
        PURPLE,
        "#e9e1f3",
    )


def plot_ctd_support_by_chemical(ax: plt.Axes, ctd: pd.DataFrame) -> None:
    tmp = ctd.copy()
    tmp["matched_flag"] = tmp["aggregate_match_status"].eq("direction_matched")
    summary = (
        tmp.groupby("ChemicalName", as_index=False)
        .agg(events=("GeneSymbol", "size"), matched=("matched_flag", "sum"))
    )
    summary["opposite"] = summary["events"] - summary["matched"]
    summary["support"] = summary["matched"] / summary["events"]
    keep = [c for c in DISPLAY_CHEMICALS if c in set(summary["ChemicalName"])]
    summary = summary[summary["ChemicalName"].isin(keep)].copy()
    summary["order"] = summary["ChemicalName"].map({c: i for i, c in enumerate(keep)})
    summary = summary.sort_values("order", ascending=False)

    y = np.arange(len(summary))
    ax.barh(y, summary["matched"], color=GREEN, height=0.68)
    ax.barh(y, summary["opposite"], left=summary["matched"], color=RED, height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels([short_name(v) for v in summary["ChemicalName"]], fontsize=7.4)
    ax.set_xlabel("direct CTD mRNA expression records")
    ax.set_xlim(0, float(summary["events"].max()) * 1.18)
    for i, row in enumerate(summary.itertuples(index=False)):
        ax.text(row.events + 0.42, i, f"{int(row.matched)}/{int(row.events)}", va="center", fontsize=6.9, color=MUTED)
    ax.tick_params(axis="y", length=0)
    clean_axis(ax)
    ax.grid(axis="y", visible=False)
    total_matched = int(tmp["matched_flag"].sum())
    total = int(len(tmp))
    ax.text(
        0.01,
        1.018,
        f"overall support {total_matched}/{total} ({total_matched / total:.1%}); green: consistent, red: opposite",
        transform=ax.transAxes,
        fontsize=7.5,
        color=MUTED,
        va="bottom",
    )
    panel_label(ax, "b", "CTD/PubMed external audit by chemical")


def plot_bpde_operating_window(ax: plt.Axes, support: pd.DataFrame, thresholds: pd.DataFrame) -> None:
    rows = support[
        support["subset"].isin(
            [
                "strong_de_fdr_lt_0_05_abs_logfc_ge_0_5",
                "strong_de_high_conf_ge_0_75",
            ]
        )
    ].copy()
    rows["label"] = rows["subset"].map(
        {
            "strong_de_fdr_lt_0_05_abs_logfc_ge_0_5": "strong exact-cell DE",
            "strong_de_high_conf_ge_0_75": "strong DE + confidence >=0.75",
        }
    )
    rows = rows.set_index("label").loc[["strong exact-cell DE", "strong DE + confidence >=0.75"]].reset_index()

    x = np.arange(len(rows))
    colors = [TEAL, ORANGE]
    vals = pd.to_numeric(rows["balanced_support_rate"], errors="coerce").to_numpy(float)
    ax.bar(x, vals, color=colors, width=0.62)
    ax.axhline(0.50, color="#4c5566", lw=1.1, ls="--", alpha=0.75)
    for i, row in enumerate(rows.itertuples(index=False)):
        ax.text(
            i,
            float(row.balanced_support_rate) + 0.010,
            f"{float(row.balanced_support_rate):.2f}\nn={int(row.n)}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=INK,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(rows["label"], rotation=12, ha="right")
    ax.set_ylabel("balanced direction support")
    ax.set_ylim(0.42, 0.68)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    clean_axis(ax)

    strong = thresholds[thresholds["subset"].str.startswith("strong_de")].copy()
    strong = strong[strong["confidence_threshold"].between(0.50, 0.85)].sort_values("confidence_threshold")
    inset = ax.inset_axes([0.56, 0.51, 0.38, 0.35])
    inset.plot(
        strong["confidence_threshold"],
        strong["balanced_support_rate"],
        marker="o",
        color=ORANGE,
        lw=1.4,
        ms=4.0,
    )
    inset.axhline(0.50, color="#4c5566", lw=0.8, ls="--", alpha=0.55)
    inset.set_ylim(0.50, 0.64)
    inset.set_xticks([0.50, 0.65, 0.80])
    inset.set_yticks([0.52, 0.58, 0.62])
    inset.tick_params(labelsize=6.2, length=2)
    inset.set_title("strong DE confidence window", fontsize=6.8, color=MUTED)
    inset.spines[["top", "right"]].set_visible(False)
    inset.grid(color=GRID, lw=0.5)

    panel_label(ax, "c", "Exact-cell A549/BPDE support screen")


def plot_balanced_panel_coverage(ax: plt.Axes, balanced: pd.DataFrame) -> None:
    order = ["MCF7", "A549", "HT29", "A375"]
    tab = pd.crosstab(balanced["cell"], balanced["external_direction"]).reindex(order).fillna(0)
    bottom = np.zeros(len(order))
    for direction, color in [("up", UP), ("down", DOWN)]:
        values = tab.get(direction, pd.Series(0, index=order)).to_numpy(float)
        ax.bar(order, values, bottom=bottom, color=color, width=0.64, label=direction)
        bottom += values
    for i, total in enumerate(bottom):
        ax.text(i, total + 1.7, str(int(total)), ha="center", fontsize=8, color=INK)
    ax.set_ylabel("supported cases")
    ax.set_ylim(0, max(bottom) * 1.24)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
    clean_axis(ax)
    ax.grid(axis="x", visible=False)

    ax2 = ax.inset_axes([0.50, 0.46, 0.44, 0.35])
    counts = balanced["ChemicalName"].value_counts().head(8).sort_values()
    yy = np.arange(len(counts))
    ax2.barh(yy, counts.values, color="#7fa8d6", height=0.62)
    ax2.set_yticks(yy)
    ax2.set_yticklabels([short_name(v) for v in counts.index])
    ax2.tick_params(labelsize=5.7, length=0, colors=MUTED)
    ax2.set_title("top represented compounds", fontsize=6.8, color=MUTED)
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.grid(axis="x", color=GRID, lw=0.5)

    median_conf = float(pd.to_numeric(balanced["mean_confidence"], errors="coerce").median())
    ax.text(
        0.01,
        1.018,
        f"{len(balanced)} cases; median confidence {median_conf:.3f}; exact-cell literature support",
        transform=ax.transAxes,
        fontsize=7.5,
        color=MUTED,
        va="bottom",
    )
    panel_label(ax, "d", "Balanced exact-cell supported panel")


def plot_bpde_explanation_screen(ax: plt.Axes, mask: pd.DataFrame) -> None:
    work = mask.copy()
    for col in ["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio", "mean_confidence"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio", "mean_confidence"])

    conf = work["mean_confidence"]
    denom = max(1e-6, float(conf.max() - conf.min()))
    sizes = 42 + 130 * (conf - conf.min()) / denom
    sc = ax.scatter(
        work["gene_selectivity_ratio"],
        work["fragment_selectivity_ratio"],
        c=work["joint_selectivity_ratio"],
        s=sizes,
        cmap="viridis",
        alpha=0.80,
        edgecolors="white",
        linewidth=0.6,
        zorder=3,
    )
    ax.axvline(2.0, color="#4c5566", lw=1, ls="--", alpha=0.72)
    ax.axhline(1.5, color="#4c5566", lw=1, ls="--", alpha=0.72)

    qualified = work[
        (work["gene_selectivity_ratio"] >= 2.0)
        & (work["fragment_selectivity_ratio"] >= 1.5)
        & (work["joint_selectivity_ratio"] >= 2.0)
    ].copy()
    ax.scatter(
        qualified["gene_selectivity_ratio"],
        qualified["fragment_selectivity_ratio"],
        facecolors="none",
        edgecolors="#e45756",
        s=220,
        linewidth=1.6,
        zorder=4,
    )
    label_offsets = {
        "BLCAP": (0.08, 0.055),
        "GABPB1": (0.08, 0.045),
        "TIPARP": (0.08, 0.035),
        "BHLHE40": (0.08, 0.040),
    }
    for _, row in qualified.sort_values("joint_selectivity_ratio", ascending=False).iterrows():
        dx, dy = label_offsets.get(str(row["GeneSymbol"]), (0.08, 0.04))
        ax.text(
            row["gene_selectivity_ratio"] + dx,
            row["fragment_selectivity_ratio"] + dy,
            str(row["GeneSymbol"]),
            fontsize=7.7,
            fontweight="bold",
            color=INK,
            zorder=5,
        )
    ax.set_xlabel("transcript-region selectivity ratio")
    ax.set_ylabel("chemical-fragment selectivity ratio")
    ax.set_xlim(0.6, max(4.6, float(work["gene_selectivity_ratio"].max()) + 0.35))
    ax.set_ylim(0.45, max(3.15, float(work["fragment_selectivity_ratio"].max()) + 0.28))
    clean_axis(ax)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.044, pad=0.025)
    cbar.set_label("joint selectivity ratio", color=MUTED)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)
    ax.text(
        0.02,
        0.965,
        f"red outline: explanation-qualified exact-cell BPDE cases, n={len(qualified)}",
        transform=ax.transAxes,
        fontsize=7.4,
        color=MUTED,
        va="top",
    )
    panel_label(ax, "e", "Exact-cell explanation-qualified screen")


def write_legend(ctd: pd.DataFrame, balanced: pd.DataFrame) -> None:
    matched = int(ctd["aggregate_match_status"].eq("direction_matched").sum())
    total = int(len(ctd))
    up_down = balanced["external_direction"].value_counts().reindex(["up", "down"]).fillna(0).astype(int)
    text = f"""# Figure 6 v6 legend draft

**Figure 6. External evidence audit of DIRECT compound-gene response predictions.**

**a**, Evidence frame used for the main external audit. The figure emphasizes aligned evidence sets rather than broad all-gene external binary scoring.
**b**, CTD/PubMed direct mRNA expression audit across environmental chemicals. Green indicates agreement between DIRECT direction and external expression direction; red indicates opposite direction. Overall support is {matched}/{total}.
**c**, Exact-cell A549/BPDE RNA-seq support screen. The highlighted operating point uses strong external DE and DIRECT confidence >=0.75.
**d**, Balanced exact-cell supported panel used to avoid a down-heavy case display. The panel contains {len(balanced)} cases, {up_down['up']} up and {up_down['down']} down, spanning {balanced['ChemicalName'].nunique()} compounds.
**e**, BPDE exact-cell explanation-qualified screen. Points show perturbation-tested input selectivity; red outlines mark cases passing transcript-region, chemical-fragment, and joint-input selectivity criteria.

Suggested boundary: present this as an external evidence audit and support-enrichment figure, not as an unbiased external accuracy benchmark.
"""
    LEGEND_CN.write_text(text, encoding="utf-8")


def main() -> None:
    setup_style()
    ctd = pd.read_csv(CTD_AGG)
    support = pd.read_csv(BPDE_SUPPORT)
    thresholds = pd.read_csv(BPDE_THRESH)
    mask = pd.read_csv(BPDE_MASK, low_memory=False)
    balanced = pd.read_csv(BALANCED_PANEL, low_memory=False)

    fig = plt.figure(figsize=(13.8, 10.8), facecolor="white")
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[0.82, 1.25, 1.35],
        width_ratios=[1.08, 1.0],
        hspace=0.64,
        wspace=0.33,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])

    draw_evidence_frame(ax_a, ctd, support, balanced)
    plot_ctd_support_by_chemical(ax_b, ctd)
    plot_bpde_operating_window(ax_c, support, thresholds)
    plot_balanced_panel_coverage(ax_d, balanced)
    plot_bpde_explanation_screen(ax_e, mask)

    fig.suptitle(
        "DIRECT external evidence audit and exact-cell support screen",
        fontsize=16,
        fontweight="bold",
        color=INK,
        y=0.987,
    )
    fig.text(
        0.5,
        0.961,
        "External transcriptomic and CTD/PubMed mRNA evidence are used to audit high-confidence chemical cold-start predictions and input-level explanations.",
        ha="center",
        fontsize=8.8,
        color=MUTED,
    )
    fig.savefig(PNG, bbox_inches="tight")
    fig.savefig(PDF, bbox_inches="tight")
    write_legend(ctd, balanced)
    print(PNG)
    print(PDF)
    print(LEGEND_CN)


if __name__ == "__main__":
    main()
