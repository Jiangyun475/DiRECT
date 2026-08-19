#!/usr/bin/env python3
"""Figure 6 redesign: case-level explanation reading and claim boundary."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
SELECTED = OUT / "figure6_dpanel_explainability_balanced8_auc075_candidate_v2.csv"
SCREEN = OUT / "figure6_external_explainability_first_v2_panel.csv"
OUT_BASE = OUT / "figure6_case_reading_boundary_baseline_style"

BLUE = "#253494"
BLUE2 = "#225aa6"
TEAL = "#1f82b9"
CYAN = "#37acc3"
CYAN2 = "#48b9c3"
GREEN = "#2f9c67"
PALE = "#e6f5b2"
SOFT = "#e8edf2"
GRID = "#e5e5e5"
TEXT = "#2f3437"
MUTED = "#667085"
EDGE = "#40464a"
BOX_EDGE = "#cfd5db"
OPPOSITE = "#c94d45"
GOLD = "#d79a2b"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.4,
            "axes.linewidth": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=11.5, fontweight="bold", pad=7, color=TEXT)


def style_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5, colors=MUTED)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def short_chemical(name: object) -> str:
    text = str(name)
    mapping = {
        "Benzo(a)pyrene diolepoxide I (BPDE)": "BPDE",
        "Benzo(a)pyrene": "Benzo(a)pyrene",
        "Fluorouracil": "Fluorouracil",
    }
    return mapping.get(text, text)


def direction_word(direction: object) -> str:
    return "up" if str(direction).lower() == "up" else "down"


def status_text(row: pd.Series) -> tuple[str, str]:
    matched = bool(row["direction_matched_resolved"])
    return ("consistent", GREEN) if matched else ("opposite", OPPOSITE)


def molecule_image(smiles: object, size: tuple[int, int] = (260, 185)):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=size, kekulize=True)


def add_molecule(ax: plt.Axes, smiles: object, xy: tuple[float, float], zoom: float = 0.23) -> None:
    img = molecule_image(smiles)
    if img is None:
        return
    ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(img), zoom=zoom), xy, xycoords=ax.transAxes, frameon=False))


def wrap(text: object, width: int) -> str:
    return "\n".join(textwrap.wrap(str(text), width=width, break_long_words=False))


def pmid_count(row: pd.Series) -> int:
    for col in ["source_pmid", "PubMedIDs", "direct_exact_cell_pmids", "exact_cell_pmids"]:
        if col not in row.index or pd.isna(row[col]):
            continue
        tokens = []
        for token in str(row[col]).replace(";", "|").replace(",", "|").split("|"):
            token = token.strip()
            if not token or token.lower() == "nan":
                continue
            try:
                token = str(int(float(token)))
            except Exception:
                pass
            if token.isdigit():
                tokens.append(token)
        if tokens:
            return len(set(tokens))
    return 1


def draw_ratio_bar(ax: plt.Axes, x: float, y: float, value: float, color: str, label: str, max_value: float = 5.0) -> None:
    ax.text(x, y, f"{label} {value:.1f}x", transform=ax.transAxes, ha="left", va="center", fontsize=7.0, color=MUTED)
    x0 = x + 0.18
    x1 = x + 0.39
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#dfe4eb", lw=3.0, solid_capstyle="round")
    frac = min(max(value, 0.0), max_value) / max_value
    ax.plot([x0, x0 + (x1 - x0) * frac], [y, y], transform=ax.transAxes, color=color, lw=3.0, solid_capstyle="round")


def plot_reading_grammar(ax: plt.Axes, df: pd.DataFrame) -> None:
    ax.axis("off")
    panel_title(ax, "a", "How to read one DIRECT case")
    case = df[df["dpanel_case_no"].eq(3)].iloc[0]
    status, status_color = status_text(case)

    ax.text(0.02, 0.88, f"{short_chemical(case['ChemicalName'])} -> {case['GeneSymbol']}", transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=TEXT)
    ax.text(0.02, 0.805, f"Prediction: {direction_word(case['predicted_direction_resolved'])}  |  external: {direction_word(case['external_direction'])}", transform=ax.transAxes, fontsize=9.5, color=status_color, fontweight="bold")
    ax.text(0.02, 0.745, f"{status}; confidence {case['mean_confidence']:.2f}; n_models={int(case['n_models'])}", transform=ax.transAxes, fontsize=8.3, color=MUTED)

    ax.text(0.04, 0.62, "chemical input", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=MUTED)
    add_molecule(ax, case["smiles"], (0.19, 0.50), zoom=0.21)
    ax.text(0.39, 0.53, "+", transform=ax.transAxes, fontsize=18, color=BOX_EDGE, ha="center", va="center")

    ax.text(0.47, 0.62, "transcript input", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=MUTED)
    x0, x1, y = 0.47, 0.92, 0.50
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#cfd8e3", lw=7.5, solid_capstyle="round")
    start = float(case["selected_gene_start_mean"])
    end = float(case["selected_gene_end_mean"])
    sx = x0 + (x1 - x0) * np.clip(start / 2000.0, 0, 1)
    ex = x0 + (x1 - x0) * np.clip(end / 2000.0, 0, 1)
    ax.plot([sx, ex], [y, y], transform=ax.transAxes, color=TEAL, lw=7.5, solid_capstyle="round")
    ax.text(sx, y - 0.075, f"{int(start)}-{int(end)} nt", transform=ax.transAxes, fontsize=7.2, color=TEAL, ha="left")

    ax.annotate(
        "",
        xy=(0.50, 0.34),
        xytext=(0.50, 0.435),
        xycoords=ax.transAxes,
        arrowprops=dict(arrowstyle="-|>", lw=1.2, color=BOX_EDGE),
    )
    ax.text(0.02, 0.315, "Perturbation check", transform=ax.transAxes, fontsize=9.0, fontweight="bold", color=TEXT)
    draw_ratio_bar(ax, 0.04, 0.245, float(case["gene_selectivity_ratio"]), BLUE2, "Transcript")
    draw_ratio_bar(ax, 0.04, 0.180, float(case["fragment_selectivity_ratio"]), GOLD, "Fragment")
    draw_ratio_bar(ax, 0.04, 0.115, float(case["joint_selectivity_ratio"]), GREEN, "Joint")
    ax.text(
        0.52,
        0.22,
        "Interpret as model-faithful\ninput evidence, not as a\ncausal molecular mechanism.",
        transform=ax.transAxes,
        fontsize=8.8,
        color=TEXT,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f9fb", edgecolor=BOX_EDGE, linewidth=0.9),
    )


def plot_screen(ax: plt.Axes, screen: pd.DataFrame, selected: pd.DataFrame, fig: plt.Figure) -> None:
    panel_title(ax, "b", "Explanation-qualified screen")
    work = screen.copy()
    for col in ["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio", "mean_confidence"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio", "mean_confidence"])
    sizes = 34 + 110 * (work["mean_confidence"] - work["mean_confidence"].min()) / max(float(work["mean_confidence"].max() - work["mean_confidence"].min()), 1e-6)
    sc = ax.scatter(
        work["gene_selectivity_ratio"],
        work["fragment_selectivity_ratio"],
        c=work["joint_selectivity_ratio"],
        s=sizes,
        cmap="YlGnBu",
        alpha=0.76,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(2.0, color=EDGE, lw=1.0, ls="--", alpha=0.55)
    ax.axhline(1.5, color=EDGE, lw=1.0, ls="--", alpha=0.55)

    selected = selected.copy()
    selected["aggregate_match_status"] = np.where(selected["direction_matched_resolved"].astype(bool), "direction_matched", "opposite_direction")
    for matched, color in [(True, GREEN), (False, OPPOSITE)]:
        sub = selected[selected["direction_matched_resolved"].astype(bool).eq(matched)]
        ax.scatter(
            sub["gene_selectivity_ratio"],
            sub["fragment_selectivity_ratio"],
            facecolor="none",
            edgecolor=color,
            s=210,
            linewidth=1.6,
            zorder=5,
        )
    label_cases = selected[selected["dpanel_case_no"].isin([1, 3, 4, 7])].copy()
    for _, row in label_cases.iterrows():
        ax.text(
            row["gene_selectivity_ratio"] + 0.07,
            row["fragment_selectivity_ratio"] + 0.04,
            str(row["GeneSymbol"]),
            fontsize=7.3,
            fontweight="bold",
            color=TEXT,
            clip_on=True,
        )
    ax.set_xlabel("Transcript-region selectivity ratio")
    ax.set_ylabel("Chemical-fragment selectivity ratio")
    ax.set_xlim(0.55, max(5.8, selected["gene_selectivity_ratio"].max() + 0.45))
    ax.set_ylim(0.45, max(3.25, selected["fragment_selectivity_ratio"].max() + 0.35))
    style_axes(ax, grid_axis="both")
    ax.text(0.02, 0.96, "dashed thresholds: 2.0x transcript, 1.5x fragment", transform=ax.transAxes, fontsize=6.8, color=MUTED, va="top")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("Joint selectivity ratio", fontsize=8.5, color=TEXT)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_visible(False)


def plot_case_reads(ax: plt.Axes, selected: pd.DataFrame) -> None:
    ax.axis("off")
    panel_title(ax, "c", "Representative case reads")
    cases = selected[selected["dpanel_case_no"].isin([1, 3, 4, 7])].copy()
    cases = cases.sort_values("dpanel_case_no").reset_index(drop=True)
    y_positions = [0.80, 0.56, 0.32, 0.08]
    for y, (_, row) in zip(y_positions, cases.iterrows()):
        status, color = status_text(row)
        ax.add_patch(plt.Rectangle((0.02, y - 0.075), 0.95, 0.17, transform=ax.transAxes, facecolor="#fbfcfe", edgecolor=BOX_EDGE, linewidth=0.8))
        ax.text(0.04, y + 0.045, f"{int(row['dpanel_case_no'])}. {short_chemical(row['ChemicalName'])} - {row['GeneSymbol']}", transform=ax.transAxes, fontsize=9.1, fontweight="bold", color=TEXT)
        ax.text(0.04, y - 0.008, f"{status}: pred {direction_word(row['predicted_direction_resolved'])} / ext {direction_word(row['external_direction'])}", transform=ax.transAxes, fontsize=7.5, color=color, fontweight="bold")
        evidence = "RNA-seq DE" if str(row["evidence_class"]) == "exact_external_de" else "exact-cell CTD/PubMed"
        if pd.notna(row.get("logFC", np.nan)):
            extra = f"logFC {row['logFC']:.2f}; FDR {row['FDR']:.3g}"
        else:
            extra = f"PMIDs {pmid_count(row)}"
        ax.text(0.04, y - 0.052, f"{evidence}; conf. {row['mean_confidence']:.2f}; {extra}", transform=ax.transAxes, fontsize=7.0, color=MUTED)
        draw_ratio_bar(ax, 0.55, y + 0.040, float(row["gene_selectivity_ratio"]), BLUE2, "Tx")
        draw_ratio_bar(ax, 0.55, y - 0.010, float(row["fragment_selectivity_ratio"]), GOLD, "Frag")
        draw_ratio_bar(ax, 0.55, y - 0.060, float(row["joint_selectivity_ratio"]), GREEN, "Joint")


def plot_boundary(ax: plt.Axes) -> None:
    ax.axis("off")
    panel_title(ax, "d", "Interpretation boundary")
    left = [
        "Selected transcript windows and chemical fragments are in the forward path.",
        "Masking selected inputs changes logits more than matched random controls.",
        "External expression evidence audits whether the predicted direction agrees.",
    ]
    right = [
        "Not promoter, enhancer, TF-binding, or causal regulatory-element evidence.",
        "Not proof of a direct compound-gene biochemical mechanism.",
        "Opposite cases are informative failure/context cases, not hidden successes.",
    ]
    ax.text(0.04, 0.82, "Supports", transform=ax.transAxes, fontsize=10.0, fontweight="bold", color=GREEN)
    ax.text(0.54, 0.82, "Does not support", transform=ax.transAxes, fontsize=10.0, fontweight="bold", color=OPPOSITE)
    for i, text in enumerate(left):
        y = 0.67 - i * 0.18
        ax.text(0.04, y, "+", transform=ax.transAxes, fontsize=12, fontweight="bold", color=GREEN, va="top")
        ax.text(0.085, y, wrap(text, 34), transform=ax.transAxes, fontsize=8.0, color=TEXT, va="top", linespacing=1.25)
    for i, text in enumerate(right):
        y = 0.67 - i * 0.18
        ax.text(0.54, y, "-", transform=ax.transAxes, fontsize=12, fontweight="bold", color=OPPOSITE, va="top")
        ax.text(0.585, y, wrap(text, 34), transform=ax.transAxes, fontsize=8.0, color=TEXT, va="top", linespacing=1.25)
    ax.text(
        0.04,
        0.05,
        "Safe wording: perturbation-tested input-level explanations\nfor compound-gene response prediction.",
        transform=ax.transAxes,
        fontsize=8.4,
        color=TEXT,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SOFT, edgecolor=BOX_EDGE, linewidth=0.8),
    )


def main() -> None:
    apply_style()
    selected = pd.read_csv(SELECTED)
    screen = pd.read_csv(SCREEN)

    fig = plt.figure(figsize=(13.2, 9.6))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.02, 1.08],
        height_ratios=[1.0, 1.0],
        left=0.055,
        right=0.975,
        top=0.865,
        bottom=0.070,
        wspace=0.28,
        hspace=0.42,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_reading_grammar(ax_a, selected)
    plot_screen(ax_b, screen, selected, fig)
    plot_case_reads(ax_c, selected)
    plot_boundary(ax_d)

    fig.text(0.055, 0.975, "Figure 6. Reading DIRECT explanations in concrete cases", fontsize=15.0, fontweight="bold", color=TEXT, va="top")
    fig.text(
        0.055,
        0.943,
        "Case-level examples show how compound-conditioned transcript-region and fragment evidence should be read, and where the biological claim boundary stops.",
        fontsize=9.3,
        color=MUTED,
        va="top",
    )
    for ext in ["svg", "png", "pdf"]:
        path = OUT_BASE.with_suffix(f".{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(path)


if __name__ == "__main__":
    main()
