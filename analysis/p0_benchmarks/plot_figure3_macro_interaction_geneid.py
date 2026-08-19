#!/usr/bin/env python3
"""Render the manuscript Figure 3 interaction/representation ablation.

The main figure keeps the established three-panel quantitative layout:
  a. macro-level architecture controls;
  b. Gene-ID control ladder;
  c. fold-matched interaction comparisons.

The former auxiliary-control panel is exported separately as a supplementary
figure. All displayed values are derived from locked cell-line/fold source
tables; no values are hard-coded into the plotting functions.
"""

from __future__ import annotations

import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"

INTERACTION_SOURCE = FIG_DIR / "figure3_interaction_ladder_v2_source.csv"
CORE_SOURCE = FIG_DIR / "figure3_macro_geneid_ablation_source.csv"
GENE_ID_SOURCE = FIG_DIR / "figure3_macro_geneid_operator_pairing.csv"
AUXILIARY_SOURCE = FIG_DIR / "figure3_secondary_ablation_checks.csv"

OUT_STEM = FIG_DIR / "figure3_macro_interaction_geneid_v1"
OUT_SOURCE = FIG_DIR / "figure3_macro_interaction_geneid_v1_source.csv"
OUT_MACRO = FIG_DIR / "figure3_macro_interaction_geneid_v1_macro_summary.csv"
OUT_DELTAS = FIG_DIR / "figure3_macro_interaction_geneid_v1_paired_deltas.csv"
OUT_DELTA_SUMMARY = FIG_DIR / "figure3_macro_interaction_geneid_v1_paired_summary.csv"
SUPP_STEM = FIG_DIR / "supplementary_figure_auxiliary_controls_v1"

CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]
CELL_COLORS = {
    "A375": "#4E79A7",
    "A549": "#59A14F",
    "HT29": "#A9709E",
    "MCF7": "#D9963B",
}
CELL_MARKERS = {"A375": "o", "A549": "s", "HT29": "^", "MCF7": "v"}

INK = "#34383D"
MUTED = "#70767D"
AXIS = "#4A4E53"
GRID = "#E7E9EC"

DIRECT = "#C44E2D"
DIRECT_SOFT = "#E6B19F"
BILINEAR = "#7E62A3"
MATCHED_CONCAT = "#C7BED4"
NO_OPERATOR = "#D4D6DA"
MORGAN = "#8DA8BC"
GENE_ID_OPERATOR = "#5E9B91"
GENE_ID_CONCAT = "#C9D9D5"

METHOD_ORDER = [
    "DIRECT",
    "Bilinear interaction",
    "Matched concat",
    "No operator",
    "Morgan fingerprint encoder",
    "Gene-ID operator",
    "Gene-ID concat",
]
METHOD_COLUMNS = {
    "DIRECT": "direct",
    "Bilinear interaction": "bilinear",
    "Matched concat": "matched_concat",
    "No operator": "no_operator",
    "Morgan fingerprint encoder": "morgan_fingerprint",
    "Gene-ID operator": "gene_id_operator",
    "Gene-ID concat": "gene_id_concat",
}
METHOD_GROUPS = {
    "DIRECT": "Interaction structure",
    "Bilinear interaction": "Interaction structure",
    "Matched concat": "Interaction structure",
    "No operator": "Interaction structure",
    "Morgan fingerprint encoder": "Input representation",
    "Gene-ID operator": "Input representation",
    "Gene-ID concat": "Input representation",
}
METHOD_COLORS = {
    "DIRECT": DIRECT,
    "Bilinear interaction": BILINEAR,
    "Matched concat": MATCHED_CONCAT,
    "No operator": NO_OPERATOR,
    "Morgan fingerprint encoder": MORGAN,
    "Gene-ID operator": GENE_ID_OPERATOR,
    "Gene-ID concat": GENE_ID_CONCAT,
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_heading(ax: plt.Axes, letter: str, title: str, *, x: float = -0.10) -> None:
    ax.text(
        x,
        1.055,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
    )


def format_one_decimal(value: float) -> str:
    """Use conventional half-away-from-zero rounding for displayed deltas."""
    rounded = Decimal(f"{value:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{rounded:.1f}"
    ax.text(
        0.0,
        1.055,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=INK,
    )


def style_axis(ax: plt.Axes, *, grid_axis: str | None = "x", left_spine: bool = True) -> None:
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.spines["left"].set_visible(left_spine)
    if left_spine:
        ax.spines["left"].set_color(AXIS)
        ax.spines["left"].set_linewidth(0.65)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)
    ax.tick_params(axis="x", width=0.6, length=2.6, color=AXIS)
    ax.tick_params(axis="y", width=0.6 if left_spine else 0, length=2.6 if left_spine else 0, color=AXIS)


def load_locked_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    interaction = pd.read_csv(INTERACTION_SOURCE)
    core = pd.read_csv(CORE_SOURCE)
    gene_id = pd.read_csv(GENE_ID_SOURCE)

    concat = core.loc[
        core["method"].eq("MinimalConcat_all"), ["cell", "fold", "auroc"]
    ].rename(columns={"auroc": "matched_concat"})
    data = interaction.merge(concat, on=["cell", "fold"], validate="one_to_one")
    data["cell"] = pd.Categorical(data["cell"], CELL_ORDER, ordered=True)
    data = data.sort_values(["cell", "fold"]).reset_index(drop=True)

    required = {"cell", "fold", *METHOD_COLUMNS.values()}
    missing = required.difference(data.columns)
    if missing:
        raise RuntimeError(f"Missing Figure 3 source columns: {sorted(missing)}")
    if len(data) != 20 or data[list(required)].isna().any().any():
        raise RuntimeError("Figure 3 requires 20 complete matched cell-line/fold rows")
    if data.duplicated(["cell", "fold"]).any():
        raise RuntimeError("Duplicate cell-line/fold rows detected")

    gene_id["cell"] = pd.Categorical(gene_id["cell"], CELL_ORDER, ordered=True)
    gene_id = gene_id.sort_values(["cell", "fold"]).reset_index(drop=True)
    if len(gene_id) != 20 or gene_id.isna().any().any():
        raise RuntimeError("Gene-ID ladder requires 20 complete matched rows")

    auxiliary = pd.read_csv(AUXILIARY_SOURCE)
    return data, gene_id, auxiliary


def hierarchical_bootstrap_ci(
    rows: pd.DataFrame, *, seed: int, n_boot: int = 20_000
) -> tuple[float, float]:
    """Bootstrap cell lines, then folds within sampled cell lines."""
    rng = np.random.default_rng(seed)
    by_cell = {
        cell: rows.loc[rows["cell"].astype(str).eq(cell), "delta_auroc"].to_numpy(dtype=float)
        for cell in CELL_ORDER
    }
    if any(len(values) != 5 for values in by_cell.values()):
        raise RuntimeError("Hierarchical bootstrap expects five folds per cell line")
    boot = np.empty(n_boot, dtype=float)
    for idx in range(n_boot):
        sampled_cells = rng.choice(CELL_ORDER, size=len(CELL_ORDER), replace=True)
        sampled_values: list[float] = []
        for cell in sampled_cells:
            values = by_cell[str(cell)]
            sampled_values.extend(rng.choice(values, size=len(values), replace=True).tolist())
        boot[idx] = float(np.mean(sampled_values))
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(low), float(high)


def build_output_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    macro_rows = []
    direct_mean = float(data["direct"].mean())
    for method in METHOD_ORDER:
        column = METHOD_COLUMNS[method]
        values = data[column].astype(float)
        macro_rows.append(
            {
                "group": METHOD_GROUPS[method],
                "method": method,
                "n_cell_folds": len(values),
                "mean_auroc": float(values.mean()),
                "std_auroc": float(values.std(ddof=1)),
                "sem_auroc": float(values.sem()),
                "delta_vs_direct": float(values.mean() - direct_mean),
            }
        )
    macro = pd.DataFrame(macro_rows)

    definitions = [
        ("Bilinear interaction − Matched concat", "bilinear", "matched_concat"),
        ("DIRECT − Bilinear interaction", "direct", "bilinear"),
    ]
    delta_parts = []
    summary_rows = []
    for idx, (comparison, higher, lower) in enumerate(definitions):
        part = data[["cell", "fold"]].copy()
        part["comparison"] = comparison
        part["higher_method"] = higher
        part["lower_method"] = lower
        part["delta_auroc"] = data[higher].astype(float) - data[lower].astype(float)
        delta_parts.append(part)

        low, high = hierarchical_bootstrap_ci(part, seed=20260715 + idx)
        values = part["delta_auroc"].to_numpy(dtype=float)
        p_value = float(wilcoxon(values, alternative="two-sided", method="exact").pvalue)
        min_idx = int(np.argmin(values))
        summary_rows.append(
            {
                "comparison": comparison,
                "n_cell_folds": len(values),
                "mean_delta_auroc": float(values.mean()),
                "std_delta_auroc": float(values.std(ddof=1)),
                "sem_delta_auroc": float(values.std(ddof=1) / np.sqrt(len(values))),
                "hierarchical_bootstrap_ci95_low": low,
                "hierarchical_bootstrap_ci95_high": high,
                "positive_cell_folds": int((values > 0).sum()),
                "negative_cell_folds": int((values < 0).sum()),
                "minimum_delta_auroc": float(values.min()),
                "minimum_cell": str(part.iloc[min_idx]["cell"]),
                "minimum_fold": int(part.iloc[min_idx]["fold"]),
                "wilcoxon_two_sided_exact_p": p_value,
            }
        )

    deltas = pd.concat(delta_parts, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    return macro, deltas, summary


def draw_panel_a(ax: plt.Axes, macro: pd.DataFrame) -> None:
    panel_heading(ax, "a", "Macro-level architecture controls", x=-0.075)
    ax.text(
        1.0,
        1.065,
        "n = 20 matched cell-line–fold units",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=MUTED,
    )

    positions = {
        "DIRECT": 6.7,
        "Bilinear interaction": 5.7,
        "Matched concat": 4.7,
        "No operator": 3.7,
        "Morgan fingerprint encoder": 2.1,
        "Gene-ID operator": 1.1,
        "Gene-ID concat": 0.1,
    }
    baseline = 0.865
    macro_idx = macro.set_index("method")

    for method in METHOD_ORDER:
        rec = macro_idx.loc[method]
        mean = float(rec["mean_auroc"])
        y = positions[method]
        ax.barh(
            y,
            mean - baseline,
            left=baseline,
            height=0.58,
            color=METHOD_COLORS[method],
            edgecolor=INK if method == "DIRECT" else "#777C82",
            linewidth=0.48,
            zorder=3,
        )
        ax.text(
            mean + 0.00035,
            y,
            f"{mean:.4f}",
            ha="left",
            va="center",
            fontsize=6.25,
            color=DIRECT if method == "DIRECT" else INK,
            fontweight="bold" if method == "DIRECT" else "normal",
            zorder=5,
        )
        delta = float(rec["delta_vs_direct"]) * 1000
        delta_text = "reference" if method == "DIRECT" else format_one_decimal(delta)
        ax.text(
            0.9033,
            y,
            delta_text,
            ha="right",
            va="center",
            fontsize=6.25,
            color=DIRECT if method == "DIRECT" else INK,
            fontweight="bold" if method == "DIRECT" else "normal",
            zorder=5,
        )

    ax.text(
        -0.132,
        7.35,
        "Interaction structure",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color=MUTED,
    )
    ax.text(
        -0.132,
        2.85,
        "Input representation",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color=MUTED,
    )
    ax.text(
        0.9033,
        7.35,
        r"$\Delta$ vs DIRECT ($\times 10^{-3}$)",
        ha="right",
        va="center",
        fontsize=6.2,
        color=MUTED,
    )

    labels = [m.replace("Morgan fingerprint encoder", "Morgan fingerprint encoder") for m in METHOD_ORDER]
    ax.set_yticks([positions[m] for m in METHOD_ORDER])
    ax.set_yticklabels(labels)
    for tick, method in zip(ax.get_yticklabels(), METHOD_ORDER, strict=True):
        if method == "DIRECT":
            tick.set_fontweight("bold")
            tick.set_color(DIRECT)
    ax.set_ylim(-0.35, 7.75)
    ax.set_xlim(baseline, 0.904)
    ax.set_xticks([0.87, 0.88, 0.89, 0.90])
    ax.set_xlabel("Mean AUROC (higher is better)")
    ax.axhline(3.0, color="#ECEDEF", linewidth=0.65, zorder=0)
    style_axis(ax, grid_axis="x", left_spine=True)


def draw_panel_b(ax: plt.Axes, gene_id: pd.DataFrame) -> None:
    panel_heading(ax, "b", "Gene-ID control ladder", x=-0.11)
    y_base = np.arange(len(CELL_ORDER))[::-1]
    y_map = dict(zip(CELL_ORDER, y_base, strict=True))
    columns = ["Gene ID + concat", "Gene ID + operator", "Full"]
    labels = ["Gene-ID concat", "Gene-ID operator", "DIRECT"]
    colors = [GENE_ID_CONCAT, GENE_ID_OPERATOR, DIRECT]

    for cell in CELL_ORDER:
        part = gene_id.loc[gene_id["cell"].astype(str).eq(cell)]
        y = y_map[cell]
        means = [float(part[column].mean()) for column in columns]
        sems = [float(part[column].sem()) for column in columns]

        ax.plot(means, [y] * 3, color="#D9DDDF", linewidth=2.25, zorder=1)
        ax.plot(means[1:], [y, y], color=DIRECT_SOFT, linewidth=2.25, zorder=2)
        for idx, (mean, sem, color) in enumerate(zip(means, sems, colors, strict=True)):
            ax.errorbar(
                mean,
                y,
                xerr=sem,
                marker="o",
                markersize=6.5 if idx == 2 else 5.5,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.55,
                ecolor=color,
                elinewidth=0.9,
                capsize=2.0,
                linestyle="",
                zorder=4 if idx == 2 else 3,
            )

        gain_operator = (means[1] - means[0]) * 1000
        gain_sequence = (means[2] - means[1]) * 1000
        ax.text(
            (means[0] + means[1]) / 2,
            y + 0.16,
            f"+{gain_operator:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold",
            color=GENE_ID_OPERATOR,
        )
        ax.text(
            (means[1] + means[2]) / 2,
            y - 0.16,
            f"+{gain_sequence:.1f}",
            ha="center",
            va="top",
            fontsize=6.0,
            fontweight="bold",
            color=DIRECT,
        )

    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=5.4,
            label=label,
        )
        for label, color in zip(labels, colors, strict=True)
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, -0.17),
        ncol=3,
        handletextpad=0.35,
        columnspacing=0.75,
        borderpad=0.1,
    )
    ax.text(
        0.99,
        1.015,
        r"segment labels: mean AUROC increase ($\times 10^{-3}$)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        color=MUTED,
    )
    ax.set_yticks(y_base)
    ax.set_yticklabels(CELL_ORDER)
    ax.set_ylim(-0.55, len(CELL_ORDER) - 0.45)
    ax.set_xlim(0.826, 0.935)
    ax.set_xticks([0.84, 0.88, 0.92])
    ax.set_xlabel("Mean AUROC (higher is better)")
    style_axis(ax, grid_axis="x", left_spine=True)


def point_y(cell: str, fold: int, y0: float) -> float:
    cell_offsets = {"A375": 0.135, "A549": 0.045, "HT29": -0.045, "MCF7": -0.135}
    fold_offsets = np.linspace(-0.017, 0.017, 5)
    return y0 + cell_offsets[cell] + float(fold_offsets[fold])


def draw_panel_c(ax: plt.Axes, deltas: pd.DataFrame, summary: pd.DataFrame) -> None:
    panel_heading(ax, "c", "Fold-matched interaction comparisons", x=-0.11)
    comparisons = [
        "Bilinear interaction − Matched concat",
        "DIRECT − Bilinear interaction",
    ]
    display = {
        "Bilinear interaction − Matched concat": "Bilinear interaction −\nMatched concat",
        "DIRECT − Bilinear interaction": "DIRECT −\nBilinear interaction",
    }
    mean_colors = {
        "Bilinear interaction − Matched concat": BILINEAR,
        "DIRECT − Bilinear interaction": DIRECT,
    }
    y_map = {comparisons[0]: 1, comparisons[1]: 0}
    summary_idx = summary.set_index("comparison")

    for comparison in comparisons:
        y0 = y_map[comparison]
        part = deltas.loc[deltas["comparison"].eq(comparison)]
        for rec in part.itertuples(index=False):
            cell = str(rec.cell)
            ax.scatter(
                float(rec.delta_auroc) * 1000,
                point_y(cell, int(rec.fold), y0),
                s=21,
                marker=CELL_MARKERS[cell],
                facecolor=CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.45,
                alpha=0.88,
                zorder=3,
            )

        rec = summary_idx.loc[comparison]
        mean = float(rec["mean_delta_auroc"]) * 1000
        low = float(rec["hierarchical_bootstrap_ci95_low"]) * 1000
        high = float(rec["hierarchical_bootstrap_ci95_high"]) * 1000
        ax.errorbar(
            mean,
            y0,
            xerr=np.array([[mean - low], [high - mean]]),
            fmt="D",
            markersize=7.0,
            markerfacecolor=mean_colors[comparison],
            markeredgecolor="white",
            markeredgewidth=0.7,
            ecolor=INK,
            elinewidth=1.15,
            capsize=2.8,
            capthick=1.0,
            zorder=5,
        )
        ax.text(
            14.35,
            y0,
            f"mean {float(rec['mean_delta_auroc']):+.6f}; "
            f"{int(rec['positive_cell_folds'])}/20 positive",
            ha="right",
            va="center",
            fontsize=6.15,
            fontweight="bold",
            color=mean_colors[comparison],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 0.4},
            zorder=6,
        )

    ax.axvline(0, color="#92989E", linewidth=0.85, linestyle=(0, (3, 2.5)), zorder=1)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([display[c] for c in comparisons])
    ax.set_ylim(-0.48, 1.48)
    ax.set_xlim(-1.2, 14.6)
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.set_xlabel(r"Paired AUROC difference ($\times 10^{-3}$)")
    style_axis(ax, grid_axis="x", left_spine=False)

    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker=CELL_MARKERS[cell],
            linestyle="",
            markerfacecolor=CELL_COLORS[cell],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=5.0,
            label=cell,
        )
        for cell in CELL_ORDER
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, -0.17),
        ncol=4,
        handletextpad=0.30,
        columnspacing=0.65,
        borderpad=0.1,
    )
    ax.text(
        0.99,
        1.015,
        "diamonds and whiskers: mean and hierarchical bootstrap 95% CI",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        color=MUTED,
    )


def auxiliary_gain_table(auxiliary: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "No augmentation": "Augmentation",
        "Top-1 proposal": "Multi-proposal",
        "No drug router": "Compound router",
        "No graph dropedge": "DropEdge",
        "CNN global": "Local readout",
        "k-mer frequency": "Sequence encoder",
        "No gene span mask": "Span mask",
        "GIN global, no slots": "Slots",
    }
    rows = auxiliary.copy()
    rows["design"] = rows["label"].map(rename)
    rows["gain"] = rows["mean_gain"] * 1000
    rows["sem"] = rows["sem_gain"] * 1000
    return rows.sort_values("gain", ascending=True).reset_index(drop=True)


def draw_supplementary_auxiliary(auxiliary: pd.DataFrame) -> plt.Figure:
    rows = auxiliary_gain_table(auxiliary)
    fig, ax = plt.subplots(figsize=(4.9, 3.5), facecolor="white")
    y = np.arange(len(rows))
    ax.axvspan(0, 1.5, color="#F4F5F6", zorder=0)
    ax.text(0.08, len(rows) - 0.15, "near-neutral range", ha="left", va="top", fontsize=6.0, color=MUTED)
    ax.barh(
        y,
        rows["gain"],
        xerr=rows["sem"],
        height=0.56,
        color="#BEC8CF",
        edgecolor="#77858F",
        linewidth=0.5,
        capsize=2.2,
        error_kw={"elinewidth": 1.0, "ecolor": INK, "capthick": 1.0},
        zorder=3,
    )
    for yi, rec in enumerate(rows.itertuples(index=False)):
        ax.text(float(rec.gain + rec.sem + 0.12), yi, f"{float(rec.gain):.1f}", ha="left", va="center", fontsize=6.3, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(rows["design"])
    ax.set_xlim(0, 4.8)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"DIRECT AUROC advantage over control ($\times 10^{-3}$)")
    ax.set_title("Auxiliary design controls", loc="left", fontsize=8.8, fontweight="bold", color=INK, pad=8)
    style_axis(ax, grid_axis="x", left_spine=True)
    fig.subplots_adjust(left=0.28, right=0.97, top=0.90, bottom=0.18)
    return fig


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.045)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.045,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    apply_style()
    data, gene_id, auxiliary = load_locked_data()
    macro, deltas, summary = build_output_tables(data)

    data.to_csv(OUT_SOURCE, index=False, float_format="%.10f")
    macro.to_csv(OUT_MACRO, index=False, float_format="%.10f")
    deltas.to_csv(OUT_DELTAS, index=False, float_format="%.10f")
    summary.to_csv(OUT_DELTA_SUMMARY, index=False, float_format="%.10g")

    fig = plt.figure(figsize=(9.4, 6.45), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.86, 1.14], width_ratios=[1.02, 0.98])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.175, right=0.985, top=0.91, bottom=0.14, hspace=0.49, wspace=0.48)

    draw_panel_a(ax_a, macro)
    draw_panel_b(ax_b, gene_id)
    draw_panel_c(ax_c, deltas, summary)
    save_figure(fig, OUT_STEM)
    plt.close(fig)

    supplementary = draw_supplementary_auxiliary(auxiliary)
    save_figure(supplementary, SUPP_STEM)
    plt.close(supplementary)

    print(OUT_STEM.with_suffix(".png"))
    print(OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".svg"))
    print(OUT_DELTA_SUMMARY)
    print(SUPP_STEM.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
