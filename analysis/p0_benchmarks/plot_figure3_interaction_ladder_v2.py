#!/usr/bin/env python3
"""Render the interaction-centred Figure 3 and export locked source data."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"
CORE_SOURCE = FIG_DIR / "figure3_macro_geneid_ablation_source.csv"
DIRECT_SOURCE = ROOT / "P0_SOTA_RESULTS_LONG.csv"
BILINEAR_DIR = ROOT / "bilinear_interaction_baseline" / "artifacts"

OUT_STEM = FIG_DIR / "figure3_interaction_ladder_v2"
OUT_SOURCE = FIG_DIR / "figure3_interaction_ladder_v2_source.csv"
OUT_DELTAS = FIG_DIR / "figure3_interaction_ladder_v2_deltas.csv"
OUT_SUMMARY = FIG_DIR / "figure3_interaction_ladder_v2_summary.csv"

CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]
CELL_COLORS = {
    "A375": "#4E79A7",
    "A549": "#59A14F",
    "HT29": "#B07AA1",
    "MCF7": "#E19D45",
}

INK = "#252525"
MUTED = "#687078"
GRID = "#E8EAED"
NOOP = "#7C8793"
BILINEAR = "#2F718E"
DIRECT = "#B55232"
NOOP_FILL = "#F1F3F5"
BILINEAR_FILL = "#EAF2F6"
DIRECT_FILL = "#F8ECE7"


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.size"] = 7.5
plt.rcParams["axes.labelsize"] = 7.5
plt.rcParams["xtick.labelsize"] = 7.0
plt.rcParams["ytick.labelsize"] = 7.0
plt.rcParams["legend.fontsize"] = 6.8
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["legend.frameon"] = False


def load_locked_data() -> pd.DataFrame:
    direct = pd.read_csv(DIRECT_SOURCE)
    direct = direct.loc[direct["method"].eq("DIRECT"), ["cell", "fold", "auroc"]]
    direct = direct.rename(columns={"auroc": "direct"})

    bilinear_files = sorted(BILINEAR_DIR.glob("gpu*/MACRO_ABLATION_RESULTS_APPEND.csv"))
    if len(bilinear_files) != 2:
        raise RuntimeError(f"Expected two Bilinear result files, found {len(bilinear_files)}")
    bilinear = pd.concat([pd.read_csv(path) for path in bilinear_files], ignore_index=True)
    bilinear = bilinear[["cell", "fold", "auroc"]].rename(columns={"auroc": "bilinear"})

    core = pd.read_csv(CORE_SOURCE)
    wanted = {
        "interaction_concat": "no_operator",
        "chem_morgan_proj": "morgan_fingerprint",
        "gene_id_emb_operator": "gene_id_operator",
        "gene_id_emb_concat": "gene_id_concat",
    }
    core = core.loc[core["method"].isin(wanted), ["cell", "fold", "method", "auroc"]].copy()
    core["method"] = core["method"].map(wanted)
    core = core.pivot(index=["cell", "fold"], columns="method", values="auroc").reset_index()
    core.columns.name = None

    data = direct.merge(bilinear, on=["cell", "fold"], validate="one_to_one")
    data = data.merge(core, on=["cell", "fold"], validate="one_to_one")
    data["cell"] = pd.Categorical(data["cell"], CELL_ORDER, ordered=True)
    data = data.sort_values(["cell", "fold"]).reset_index(drop=True)

    expected = {
        "cell",
        "fold",
        "direct",
        "bilinear",
        "no_operator",
        "morgan_fingerprint",
        "gene_id_operator",
        "gene_id_concat",
    }
    if set(data.columns) != expected:
        raise RuntimeError(f"Unexpected source columns: {data.columns.tolist()}")
    if len(data) != 20 or data.isna().any().any():
        raise RuntimeError("Figure 3 requires 20 complete matched cell-fold rows")
    if data.duplicated(["cell", "fold"]).any():
        raise RuntimeError("Duplicate cell-fold rows detected")
    return data


def make_deltas(data: pd.DataFrame) -> pd.DataFrame:
    definitions = [
        ("interaction", "Bilinear − No operator", "bilinear", "no_operator", BILINEAR),
        ("interaction", "DIRECT − Bilinear", "direct", "bilinear", DIRECT),
        (
            "representation_operator",
            "DIRECT − Morgan fingerprint encoder",
            "direct",
            "morgan_fingerprint",
            DIRECT,
        ),
        (
            "representation_operator",
            "DIRECT − Gene-ID operator",
            "direct",
            "gene_id_operator",
            DIRECT,
        ),
        (
            "representation_operator",
            "Gene-ID operator − Gene-ID concat",
            "gene_id_operator",
            "gene_id_concat",
            BILINEAR,
        ),
    ]
    parts = []
    for panel, comparison, high, low, mean_color in definitions:
        part = data[["cell", "fold"]].copy()
        part["panel"] = panel
        part["comparison"] = comparison
        part["higher_method"] = high
        part["lower_method"] = low
        part["delta_auroc"] = data[high] - data[low]
        part["mean_color"] = mean_color
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def hierarchical_bootstrap_ci(
    rows: pd.DataFrame,
    *,
    seed: int,
    n_boot: int = 20_000,
) -> tuple[float, float]:
    """Bootstrap cells, then folds within each sampled cell."""
    rng = np.random.default_rng(seed)
    by_cell = {
        cell: rows.loc[rows["cell"].astype(str).eq(cell), "delta_auroc"].to_numpy(dtype=float)
        for cell in CELL_ORDER
    }
    if any(len(values) != 5 for values in by_cell.values()):
        raise RuntimeError("Hierarchical bootstrap expects five folds per cell line")
    boot_means = np.empty(n_boot, dtype=float)
    for idx in range(n_boot):
        sampled_cells = rng.choice(CELL_ORDER, size=len(CELL_ORDER), replace=True)
        sampled_values = []
        for cell in sampled_cells:
            values = by_cell[str(cell)]
            sampled_values.extend(rng.choice(values, size=len(values), replace=True))
        boot_means[idx] = float(np.mean(sampled_values))
    return tuple(np.quantile(boot_means, [0.025, 0.975]).tolist())


def summarize_deltas(deltas: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx, (comparison, part) in enumerate(deltas.groupby("comparison", sort=False)):
        low, high = hierarchical_bootstrap_ci(part, seed=20260715 + idx)
        rows.append(
            {
                "panel": str(part["panel"].iloc[0]),
                "comparison": comparison,
                "n_cell_folds": len(part),
                "mean_delta_auroc": float(part["delta_auroc"].mean()),
                "ci95_low": low,
                "ci95_high": high,
                "positive_cell_folds": int((part["delta_auroc"] > 0).sum()),
                "negative_cell_folds": int((part["delta_auroc"] < 0).sum()),
                "zero_cell_folds": int((part["delta_auroc"] == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def add_panel_label(ax: plt.Axes, label: str, title: str) -> None:
    ax.text(-0.075, 1.045, label, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom")
    ax.text(0.0, 1.045, title, transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="bottom")


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    facecolor: str,
    edgecolor: str,
    radius: float = 0.018,
    linewidth: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.010,rounding_size={radius}",
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        clip_on=False,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = MUTED) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops={"arrowstyle": "-|>", "lw": 0.85, "color": color, "shrinkA": 2, "shrinkB": 2},
    )


def draw_global_card(
    ax: plt.Axes,
    *,
    x: float,
    title: str,
    subtitle: str,
    edge: str,
    fill: str,
    interaction_text: str,
    output_text: str,
    auroc: float,
) -> None:
    width, y, height = 0.285, 0.10, 0.76
    rounded_box(ax, x, y, width, height, facecolor=fill, edgecolor=edge, linewidth=1.15)
    cx = x + width / 2
    ax.text(cx, 0.805, title, transform=ax.transAxes, ha="center", va="center", fontsize=9.2, fontweight="bold", color=edge)
    ax.text(cx, 0.755, subtitle, transform=ax.transAxes, ha="center", va="center", fontsize=6.3, color=MUTED)

    node_w, node_h = 0.112, 0.112
    left_x, right_x = x + 0.018, x + width - node_w - 0.018
    for nx, text in [
        (left_x, "Global compound\nrepresentation  $h_c$"),
        (right_x, "Global transcript\nrepresentation  $h_g$"),
    ]:
        rounded_box(ax, nx, 0.565, node_w, node_h, facecolor="white", edgecolor="#C9CED3", radius=0.010, linewidth=0.7)
        ax.text(nx + node_w / 2, 0.621, text, transform=ax.transAxes, ha="center", va="center", fontsize=5.8, color=INK)

    rounded_box(ax, cx - 0.080, 0.395, 0.160, 0.094, facecolor="white", edgecolor=edge, radius=0.011, linewidth=0.85)
    ax.text(cx, 0.442, interaction_text, transform=ax.transAxes, ha="center", va="center", fontsize=6.2, fontweight="bold", color=edge)
    arrow(ax, (left_x + node_w / 2, 0.565), (cx - 0.033, 0.489))
    arrow(ax, (right_x + node_w / 2, 0.565), (cx + 0.033, 0.489))

    rounded_box(ax, cx - 0.063, 0.250, 0.126, 0.075, facecolor=edge, edgecolor=edge, radius=0.010, linewidth=0.8)
    ax.text(cx, 0.288, output_text, transform=ax.transAxes, ha="center", va="center", fontsize=6.1, color="white", fontweight="bold")
    arrow(ax, (cx, 0.395), (cx, 0.325))
    ax.text(cx, 0.164, f"Mean AUROC  {auroc:.4f}", transform=ax.transAxes, ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)


def draw_direct_card(ax: plt.Axes, *, x: float, auroc: float) -> None:
    width, y, height = 0.285, 0.10, 0.76
    rounded_box(ax, x, y, width, height, facecolor=DIRECT_FILL, edgecolor=DIRECT, linewidth=1.3)
    cx = x + width / 2
    ax.text(cx, 0.805, "DIRECT", transform=ax.transAxes, ha="center", va="center", fontsize=9.5, fontweight="bold", color=DIRECT)
    ax.text(cx, 0.755, "conditioned localized response modelling", transform=ax.transAxes, ha="center", va="center", fontsize=6.2, color=MUTED)

    nodes = [
        (0.603, "Molecular slots  $D$", 0.145),
        (0.445, "Localized transcript readouts  $G$", 0.190),
        (0.280, "Low-rank response operator", 0.175),
    ]
    for cy, text, width_node in nodes:
        rounded_box(
            ax,
            cx - width_node / 2,
            cy - 0.043,
            width_node,
            0.086,
            facecolor="white" if cy > 0.3 else DIRECT,
            edgecolor=DIRECT,
            radius=0.011,
            linewidth=0.85,
        )
        ax.text(
            cx,
            cy,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=6.2,
            color=INK if cy > 0.3 else "white",
            fontweight="bold" if cy < 0.3 else "normal",
        )
    arrow(ax, (cx, 0.560), (cx, 0.488), DIRECT)
    ax.text(cx + 0.084, 0.524, "conditions", transform=ax.transAxes, ha="center", va="center", fontsize=5.4, color=DIRECT)
    arrow(ax, (cx, 0.402), (cx, 0.323), DIRECT)
    ax.text(cx, 0.164, f"Mean AUROC  {auroc:.4f}", transform=ax.transAxes, ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)


def draw_panel_a(ax: plt.Axes, data: pd.DataFrame) -> None:
    ax.set_axis_off()
    add_panel_label(ax, "a", "Alternative compound–gene interaction architectures")
    ax.text(
        0.995,
        1.055,
        "20 matched chemical-cold cell-folds",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.6,
        color=MUTED,
    )
    means = data.mean(numeric_only=True)
    draw_global_card(
        ax,
        x=0.012,
        title="No operator",
        subtitle="global concatenation",
        edge=NOOP,
        fill=NOOP_FILL,
        interaction_text="$h_c \\oplus h_g$",
        output_text="Concatenation readout",
        auroc=float(means["no_operator"]),
    )
    draw_global_card(
        ax,
        x=0.357,
        title="Bilinear interaction",
        subtitle="generic multiplicative interaction",
        edge=BILINEAR,
        fill=BILINEAR_FILL,
        interaction_text="$h_c \\oplus h_g \\oplus B(h_c,h_g)$",
        output_text="Bilinear readout",
        auroc=float(means["bilinear"]),
    )
    draw_direct_card(ax, x=0.702, auroc=float(means["direct"]))

    for x, text in [(0.327, "explicit pair\nfeature"), (0.672, "conditioned local\nresponse")]:
        ax.annotate(
            "",
            xy=(x + 0.017, 0.465),
            xytext=(x - 0.017, 0.465),
            xycoords=ax.transAxes,
            textcoords=ax.transAxes,
            arrowprops={"arrowstyle": "-|>", "lw": 0.9, "color": "#A6ABB0"},
        )
        ax.text(x, 0.505, text, transform=ax.transAxes, ha="center", va="bottom", fontsize=5.5, color=MUTED)


def style_delta_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=2.8, width=0.7, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax.axvline(0, color="#94999E", linewidth=0.9, linestyle=(0, (3, 2.5)), zorder=1)
    ax.set_axisbelow(True)


def draw_delta_panel(
    ax: plt.Axes,
    *,
    deltas: pd.DataFrame,
    summary: pd.DataFrame,
    panel_name: str,
    panel_label: str,
    title: str,
    comparisons: list[str],
    display_labels: dict[str, str],
    xlim: tuple[float, float],
    xticks: list[float],
    summary_x: float,
) -> None:
    add_panel_label(ax, panel_label, title)
    panel_rows = deltas.loc[deltas["panel"].eq(panel_name)].copy()
    summary_rows = summary.set_index("comparison")
    y_positions = {comparison: len(comparisons) - 1 - idx for idx, comparison in enumerate(comparisons)}
    cell_offsets = {"A375": 0.105, "A549": 0.035, "HT29": -0.035, "MCF7": -0.105}
    fold_offsets = np.linspace(-0.018, 0.018, 5)

    for comparison in comparisons:
        part = panel_rows.loc[panel_rows["comparison"].eq(comparison)].copy()
        y0 = y_positions[comparison]
        for row in part.itertuples(index=False):
            cell = str(row.cell)
            y = y0 + cell_offsets[cell] + fold_offsets[int(row.fold)]
            ax.scatter(
                float(row.delta_auroc) * 1000,
                y,
                s=18,
                color=CELL_COLORS[cell],
                edgecolor="white",
                linewidth=0.35,
                alpha=0.86,
                zorder=3,
            )

        rec = summary_rows.loc[comparison]
        mean = float(rec["mean_delta_auroc"]) * 1000
        low = float(rec["ci95_low"]) * 1000
        high = float(rec["ci95_high"]) * 1000
        mean_color = str(part["mean_color"].iloc[0])
        ax.plot([low, high], [y0, y0], color=INK, linewidth=1.55, zorder=4)
        ax.plot([low, low], [y0 - 0.055, y0 + 0.055], color=INK, linewidth=1.0, zorder=4)
        ax.plot([high, high], [y0 - 0.055, y0 + 0.055], color=INK, linewidth=1.0, zorder=4)
        ax.scatter(mean, y0, marker="D", s=56, color=mean_color, edgecolor="white", linewidth=0.75, zorder=5)
        positives = int(rec["positive_cell_folds"])
        ax.text(
            summary_x,
            y0 + 0.255,
            f"{mean:+.2f}  ·  {positives}/20 > 0",
            ha="right",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color=mean_color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 0.6},
        )

    ax.set_yticks([y_positions[c] for c in comparisons])
    ax.set_yticklabels([display_labels[c] for c in comparisons], fontsize=7.1)
    ax.set_ylim(-0.52, len(comparisons) - 0.48)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_xlabel(r"Paired AUROC difference ($\times 10^{-3}$)")
    style_delta_axis(ax)


def save_outputs(fig: plt.Figure) -> None:
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(OUT_STEM.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})


def main() -> None:
    data = load_locked_data()
    deltas = make_deltas(data)
    summary = summarize_deltas(deltas)

    data.to_csv(OUT_SOURCE, index=False, float_format="%.10f")
    deltas.drop(columns=["mean_color"]).to_csv(OUT_DELTAS, index=False, float_format="%.10f")
    summary.to_csv(OUT_SUMMARY, index=False, float_format="%.10f")

    fig = plt.figure(figsize=(7.2, 5.75), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.02, 1.0],
        width_ratios=[1.16, 0.84],
        left=0.105,
        right=0.985,
        top=0.925,
        bottom=0.125,
        hspace=0.43,
        wspace=0.48,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_a, data)
    draw_delta_panel(
        ax_b,
        deltas=deltas,
        summary=summary,
        panel_name="interaction",
        panel_label="b",
        title="Paired interaction gains",
        comparisons=["Bilinear − No operator", "DIRECT − Bilinear"],
        display_labels={
            "Bilinear − No operator": "Bilinear −\nNo operator",
            "DIRECT − Bilinear": "DIRECT −\nBilinear",
        },
        xlim=(-2.0, 15.8),
        xticks=[0, 4, 8, 12],
        summary_x=15.55,
    )
    draw_delta_panel(
        ax_c,
        deltas=deltas,
        summary=summary,
        panel_name="representation_operator",
        panel_label="c",
        title="Representation and operator controls",
        comparisons=[
            "DIRECT − Morgan fingerprint encoder",
            "DIRECT − Gene-ID operator",
            "Gene-ID operator − Gene-ID concat",
        ],
        display_labels={
            "DIRECT − Morgan fingerprint encoder": "DIRECT − Morgan\nfingerprint encoder",
            "DIRECT − Gene-ID operator": "DIRECT −\nGene-ID operator",
            "Gene-ID operator − Gene-ID concat": "Gene-ID operator −\nGene-ID concat",
        },
        xlim=(-4.0, 30.0),
        xticks=[0, 10, 20],
        summary_x=29.5,
    )

    legend_handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=CELL_COLORS[cell],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=5.2,
            label=cell,
        )
        for cell in CELL_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.036),
        ncol=4,
        handletextpad=0.35,
        columnspacing=1.25,
    )
    fig.text(
        0.50,
        0.015,
        "Points: matched cell-folds; diamonds: means; horizontal lines: hierarchical-bootstrap 95% CIs.",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=MUTED,
    )

    save_outputs(fig)
    plt.close(fig)

    print(OUT_STEM.with_suffix(".png"))
    print(OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".svg"))
    print(OUT_STEM.with_suffix(".tiff"))
    print(OUT_SOURCE)
    print(OUT_DELTAS)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
