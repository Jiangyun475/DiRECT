#!/usr/bin/env python3
"""Draw Figure 3 as a unified horizontal ablation figure."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"

SOURCE = FIG_DIR / "figure3_macro_geneid_ablation_source.csv"
PAIRING = FIG_DIR / "figure3_macro_geneid_operator_pairing.csv"
SECONDARY = FIG_DIR / "figure3_secondary_ablation_checks.csv"

OUT_PNG = FIG_DIR / "figure3_ablation.png"
OUT_PDF = FIG_DIR / "figure3_ablation.pdf"

INK = "#202020"
GRID = "#ECECEC"
TEXT_GREY = "#666666"

COLORS = {
    "DIRECT": "#B74A2A",
    "Matched concat reference": "#9CA3AF",
    "Morgan fingerprint encoder": "#4E79A7",
    "Gene-ID operator": "#3A9D8F",
    "No operator": "#8E6C8A",
    "Gene-ID concat": "#B8B8B8",
}

AUXILIARY_COLORS = {
    "training": ("#C9B79B", "#8A7A61"),
    "routing": ("#A8BED2", "#6D8295"),
    "readout": ("#A8D0C4", "#6C9588"),
    "localization": ("#C5B7CC", "#857391"),
}

AUXILIARY_LABELS = {
    "training": "Regularization",
    "routing": "Region selection",
    "readout": "Encoder/readout",
    "localization": "Input localization",
}

CORE_ABLATION_ORDER = [
    "Gene-ID concat",
    "No operator",
    "Gene-ID operator",
    "Morgan fingerprint encoder",
    "Matched concat reference",
]

CORE_LABELS = {
    "MinimalConcat ref.": "Matched concat reference",
    "Morgan fingerprint": "Morgan fingerprint encoder",
    "Gene ID + operator": "Gene-ID operator",
    "Concat MLP": "No operator",
    "Gene ID + concat": "Gene-ID concat",
}

CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]

CELL_MARKER_OFFSETS = {
    "A375": -0.18,
    "A549": -0.06,
    "HT29": 0.06,
    "MCF7": 0.18,
}


def sem(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr.std(ddof=1) / np.sqrt(len(arr)))


def style_axis(ax: plt.Axes, grid_axis: str | None = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.65)
        ax.spines[side].set_color(INK)
    ax.tick_params(length=2.6, width=0.65, color=INK, pad=2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.50, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, label: str, title: str, x: float = -0.09) -> None:
    ax.text(x, 1.05, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5, fontweight="bold")
    ax.text(0.0, 1.05, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.4, fontweight="bold")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(SOURCE), pd.read_csv(PAIRING), pd.read_csv(SECONDARY)


def core_ablation_stats(source: pd.DataFrame) -> pd.DataFrame:
    controls = source.loc[source["panel"].eq("A_matched_structural_controls")].copy()
    control_rows = controls[["label", "cell", "fold", "auroc", "full_auroc", "gain_full_minus_control"]].copy()
    control_rows["label"] = control_rows["label"].replace(CORE_LABELS)
    control_stats = (
        control_rows.groupby("label", observed=True)
        .agg(
            mean=("auroc", "mean"),
            se=("auroc", sem),
            loss_mean=("gain_full_minus_control", "mean"),
            loss_se=("gain_full_minus_control", sem),
        )
        .reset_index()
    )
    control_stats["delta_x1000"] = -control_stats["loss_mean"] * 1000
    control_stats["delta_se_x1000"] = control_stats["loss_se"] * 1000
    control_stats["label"] = pd.Categorical(control_stats["label"], CORE_ABLATION_ORDER, ordered=True)
    control_stats = control_stats.sort_values("label").reset_index(drop=True)

    full_rows = control_rows[["cell", "fold", "full_auroc"]].drop_duplicates()
    full_stats = pd.DataFrame(
        [
            {
                "label": "DIRECT",
                "mean": float(full_rows["full_auroc"].mean()),
                "se": sem(full_rows["full_auroc"]),
                "loss_mean": 0.0,
                "loss_se": 0.0,
                "delta_x1000": 0.0,
                "delta_se_x1000": 0.0,
            }
        ]
    )
    return pd.concat([full_stats, control_stats], ignore_index=True)


def core_ablation_cell_stats(source: pd.DataFrame) -> pd.DataFrame:
    controls = source.loc[source["panel"].eq("A_matched_structural_controls")].copy()
    control_rows = controls[["label", "cell", "fold", "auroc", "full_auroc", "gain_full_minus_control"]].copy()
    control_rows["label"] = control_rows["label"].replace(CORE_LABELS)
    rows = (
        control_rows.groupby(["label", "cell"], observed=True)
        .agg(mean=("auroc", "mean"), delta_x1000=("gain_full_minus_control", lambda s: -float(np.mean(s)) * 1000))
        .reset_index()
    )
    rows["label"] = pd.Categorical(rows["label"], CORE_ABLATION_ORDER, ordered=True)
    rows = rows.sort_values(["label", "cell"]).reset_index(drop=True)

    full_rows = (
        control_rows[["cell", "fold", "full_auroc"]]
        .drop_duplicates()
        .groupby("cell", observed=True)
        .agg(mean=("full_auroc", "mean"))
        .reset_index()
    )
    full_rows["label"] = "DIRECT"
    full_rows["delta_x1000"] = 0.0
    return pd.concat([full_rows[["label", "cell", "mean", "delta_x1000"]], rows[["label", "cell", "mean", "delta_x1000"]]], ignore_index=True)


def draw_panel_a(fig: plt.Figure, spec: mpl.gridspec.SubplotSpec, source: pd.DataFrame) -> list[plt.Axes]:
    subgs = spec.subgridspec(1, 4, wspace=0.12)
    cell_stats = core_ablation_cell_stats(source)
    labels = ["DIRECT", *CORE_ABLATION_ORDER]
    y_pos = {label: len(labels) - 1 - idx for idx, label in enumerate(labels)}
    axes: list[plt.Axes] = []

    for idx, cell in enumerate(CELL_ORDER):
        ax = fig.add_subplot(subgs[0, idx])
        axes.append(ax)
        sub = cell_stats.loc[cell_stats["cell"].eq(cell)].copy()
        full_mean = float(sub.loc[sub["label"].eq("DIRECT"), "mean"].iloc[0])
        xmin = float(sub["mean"].min()) - 0.004
        xmax = float(sub["mean"].max()) + 0.004
        ax.axvline(full_mean, color=COLORS["DIRECT"], linewidth=0.70, linestyle=(0, (2.2, 2.2)), alpha=0.70, zorder=0)

        for label in labels:
            rec = sub.loc[sub["label"].eq(label)]
            if rec.empty:
                continue
            mean = float(rec["mean"].iloc[0])
            yi = y_pos[label]
            is_full = label == "DIRECT"
            if not is_full:
                ax.plot([mean, full_mean], [yi, yi], color="#D9D9D9", linewidth=1.1, zorder=1)
            ax.scatter(
                mean,
                yi,
                s=32 if is_full else 24,
                color=COLORS[label],
                edgecolor="white",
                linewidth=0.45,
                alpha=0.96 if is_full else 0.88,
                zorder=4 if is_full else 3,
            )

        ax.set_title(cell, loc="center", fontsize=8.0, fontweight="bold", pad=2, y=1.01)
        ax.set_ylim(-0.55, len(labels) - 0.45)
        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=6.4)
        style_axis(ax, "x")
        ax.tick_params(axis="y", length=0, pad=3)
        ax.spines["left"].set_visible(idx == 0)
        if idx == 0:
            ax.set_yticks([y_pos[label] for label in labels])
            ax.set_yticklabels(labels, fontsize=7.0)
            for tick, label in zip(ax.get_yticklabels(), labels):
                if label == "DIRECT":
                    tick.set_fontweight("bold")
                    tick.set_color(COLORS["DIRECT"])
            ax.text(-0.36, 1.13, "a", transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5, fontweight="bold")
            ax.text(0.0, 1.13, "Core controls by cell line", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.4, fontweight="bold")
        else:
            ax.set_yticks([y_pos[label] for label in labels])
            ax.set_yticklabels([])
        if idx == 1:
            ax.set_xlabel("Mean AUROC", fontsize=7.2)
    return axes


def direct_control_stats(pair: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cell in CELL_ORDER:
        sub = pair.loc[pair["cell"].eq(cell)].copy()
        for source_col, label in [
            ("Gene ID + concat", "Gene-ID concat"),
            ("Gene ID + operator", "Gene-ID operator"),
            ("Full", "DIRECT"),
        ]:
            vals = sub[source_col].to_numpy(dtype=float)
            rows.append({"cell": cell, "label": label, "mean": vals.mean(), "se": sem(vals)})
    return pd.DataFrame(rows)


def draw_panel_b(ax: plt.Axes, pair: pd.DataFrame) -> None:
    panel_label(ax, "b", "Gene-ID control ladder", x=-0.11)
    stats = direct_control_stats(pair)
    y_base = np.arange(len(CELL_ORDER))[::-1]
    y_pos = {cell: y for cell, y in zip(CELL_ORDER, y_base, strict=True)}
    ladder_order = ["Gene-ID concat", "Gene-ID operator", "DIRECT"]

    for cell in CELL_ORDER:
        cell_stats = stats.loc[stats["cell"].eq(cell)].set_index("label")
        y = y_pos[cell]
        xs = [cell_stats.loc[label, "mean"] for label in ladder_order]
        ax.plot(xs[:2], [y, y], color=COLORS["Gene-ID operator"], linewidth=2.0, alpha=0.42, zorder=1)
        ax.plot(xs[1:], [y, y], color=COLORS["DIRECT"], linewidth=2.0, alpha=0.50, zorder=1)
        deltas = [
            (xs[0], xs[1], COLORS["Gene-ID operator"], 0.15),
            (xs[1], xs[2], COLORS["DIRECT"], -0.15),
        ]
        for x0, x1, color, y_offset in deltas:
            ax.text(
                (x0 + x1) / 2,
                y + y_offset,
                f"+{(x1 - x0) * 1000:.1f}",
                ha="center",
                va="center",
                fontsize=5.8,
                fontweight="bold",
                color=color,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.55},
                zorder=6,
            )
        for label in ladder_order:
            rec = cell_stats.loc[label]
            is_full = label == "DIRECT"
            ax.errorbar(
                rec["mean"],
                y,
                xerr=rec["se"],
                marker="o",
                markersize=6.4 if is_full else 5.0,
                color=COLORS[label],
                ecolor=COLORS[label],
                elinewidth=1.0 if is_full else 0.85,
                capsize=2.0,
                markeredgecolor="white",
                markeredgewidth=0.45,
                linestyle="",
                zorder=4 if is_full else 3,
            )
    ax.text(
        0.928,
        y_base[0] + 0.43,
        r"segment labels: AUROC increase ($\times 10^{-3}$)",
        ha="right",
        va="bottom",
        fontsize=5.1,
        color=TEXT_GREY,
    )
    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["Gene-ID concat"],
            markeredgecolor="white",
            markersize=5.0,
            label="Gene-ID concat",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["Gene-ID operator"],
            markeredgecolor="white",
            markersize=5.0,
            label="Gene-ID operator",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS["DIRECT"],
            markeredgecolor="white",
            markersize=5.8,
            label="DIRECT",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, -0.18),
        ncol=3,
        frameon=False,
        fontsize=6.0,
        handletextpad=0.35,
        columnspacing=0.80,
        borderpad=0.1,
    )
    ax.set_yticks(y_base)
    ax.set_yticklabels(CELL_ORDER, fontsize=7.2)
    ax.set_ylim(-0.55, len(CELL_ORDER) - 0.45)
    ax.set_xlim(0.826, 0.929)
    ax.set_xticks([0.84, 0.88, 0.92])
    ax.set_xlabel("Mean AUROC (higher is better)", fontsize=7.4)
    style_axis(ax, "x")


def secondary_gain_table(secondary: pd.DataFrame) -> pd.DataFrame:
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
    rows = secondary.copy()
    rows["design"] = rows["label"].map(rename)
    rows["gain"] = rows["mean_gain"] * 1000
    rows["sem"] = rows["sem_gain"] * 1000
    rows["auxiliary_class"] = rows["design"].map(
        {
            "Augmentation": "training",
            "DropEdge": "training",
            "Multi-proposal": "routing",
            "Compound router": "routing",
            "Local readout": "readout",
            "Sequence encoder": "readout",
            "Span mask": "localization",
            "Slots": "localization",
        }
    )
    return rows.sort_values("gain", ascending=True).reset_index(drop=True)


def draw_panel_c(ax: plt.Axes, secondary: pd.DataFrame) -> None:
    panel_label(ax, "c", "Auxiliary controls", x=-0.11)
    rows = secondary_gain_table(secondary)
    y = np.arange(len(rows))
    ax.axvspan(0, 1.5, color="#F6F6F6", zorder=0)
    ax.text(0.08, len(rows) - 0.18, "near-neutral range", ha="left", va="top", fontsize=5.6, color=TEXT_GREY)

    for yi, row in enumerate(rows.itertuples(index=False)):
        fill, edge = AUXILIARY_COLORS[str(row.auxiliary_class)]
        ax.barh(
            yi,
            row.gain,
            xerr=row.sem,
            height=0.56,
            color=fill,
            edgecolor=edge,
            linewidth=0.34,
            capsize=2.0,
            error_kw={"elinewidth": 1.0, "ecolor": INK, "capthick": 1.0},
            alpha=0.82,
            zorder=3,
        )
        ax.text(row.gain + row.sem + 0.13, yi, f"{row.gain:.1f}", ha="left", va="center", fontsize=6.0, color=INK)

    legend_handles = [
        mpl.patches.Patch(
            facecolor=AUXILIARY_COLORS["training"][0],
            edgecolor=AUXILIARY_COLORS["training"][1],
            label=AUXILIARY_LABELS["training"],
        ),
        mpl.patches.Patch(
            facecolor=AUXILIARY_COLORS["routing"][0],
            edgecolor=AUXILIARY_COLORS["routing"][1],
            label=AUXILIARY_LABELS["routing"],
        ),
        mpl.patches.Patch(
            facecolor=AUXILIARY_COLORS["readout"][0],
            edgecolor=AUXILIARY_COLORS["readout"][1],
            label=AUXILIARY_LABELS["readout"],
        ),
        mpl.patches.Patch(
            facecolor=AUXILIARY_COLORS["localization"][0],
            edgecolor=AUXILIARY_COLORS["localization"][1],
            label=AUXILIARY_LABELS["localization"],
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.16),
        ncol=2,
        frameon=False,
        fontsize=5.0,
        handlelength=0.9,
        handletextpad=0.32,
        columnspacing=0.70,
        borderpad=0.1,
    )

    ax.axvline(0, color=INK, linewidth=0.70)
    ax.set_yticks(y)
    ax.set_yticklabels(rows["design"], fontsize=7.0)
    ax.set_xlim(0, 4.75)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"Full DIRECT AUROC advantage over control ($\times 10^{-3}$)", fontsize=7.4)
    style_axis(ax, "x")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.titlesize": 9,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
        }
    )
    source, pair, secondary = load_data()
    fig = plt.figure(figsize=(9.2, 6.1), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.0], width_ratios=[1.02, 0.98])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.16, right=0.98, top=0.91, bottom=0.13, hspace=0.55, wspace=0.48)

    draw_panel_a(fig, gs[0, :], source)
    draw_panel_b(ax_b, pair)
    draw_panel_c(ax_c, secondary)

    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(OUT_PNG)
    print(OUT_PDF)


if __name__ == "__main__":
    main()
