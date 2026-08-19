#!/usr/bin/env python3
"""Build Figure 6 main operating-domain validation panel for DIRECT.

This version follows the older Figure 6 story-chain logic:
prediction landscape -> correct/opposite support -> cell-line breakdown ->
fold stability. It intentionally does not show a cohort-construction card.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_final_operating_domain_v1/main_figure"
SUMMARY_CSV = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/"
    / "l1000_like_literature_screen/synchronous_execution/"
    / "queueA_distribution_matched_24h_20fold_metric_summary_v1.csv"
)

FIG_PNG = OUT / "figure6_operating_domain_main.png"
FIG_PDF = OUT / "figure6_operating_domain_main.pdf"
SUPPORT_CSV = OUT / "figure6_operating_domain_supporting_metrics.csv"
README_CN = OUT / "README_CN.md"

CELLS = ["A375", "A549", "HT29", "MCF7"]
FOLDS = [0, 1, 2, 3, 4]
RULES = ["all", "conf_ge_0.85", "conf_ge_0.90", "conf_ge_0.95"]
RULE_LABELS = {
    "all": "all",
    "conf_ge_0.85": "conf >=0.85",
    "conf_ge_0.90": "conf >=0.90",
    "conf_ge_0.95": "conf >=0.95",
}
CELL_COLORS = {
    "A375": "#3f6f9f",
    "A549": "#5ca0a5",
    "HT29": "#3f9176",
    "MCF7": "#c89434",
}

COL_TEXT = "#253044"
COL_MUTED = "#687386"
COL_GRID = "#e8ecf2"
COL_GREEN = "#2f9b5f"
COL_RED = "#c94f4a"
COL_BLUE = "#3f6f9f"
COL_HEAT_LOW = "#edf3f6"
COL_HEAT_HIGH = "#2f6f73"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 10.4,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.edgecolor": "#d7dee8",
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.04,
        1.05,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color=COL_TEXT,
    )
    ax.text(
        0.035,
        1.055,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.6,
        fontweight="bold",
        color=COL_TEXT,
    )


def read_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV)
    df = df[df["queue"].eq("A_same_source_24h")].copy()
    df["correct"] = np.rint(df["accuracy"] * df["n"]).astype(int)
    df["incorrect"] = df["n"].astype(int) - df["correct"]
    return df


def build_support_table(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    out = out.rename(columns={"auc": "auroc"})
    out["correct"] = np.rint(out["accuracy"] * out["n"]).astype(int)
    out["incorrect"] = out["n"].astype(int) - out["correct"]
    out["retained_fraction"] = np.nan
    for (level, cell, fold), idx in out.groupby(["level", "cell", "fold"], dropna=False).groups.items():
        sub = out.loc[idx]
        base = float(sub.loc[sub["rule"].eq("all"), "n"].iloc[0]) if sub["rule"].eq("all").any() else float(sub["n"].max())
        out.loc[idx, "retained_fraction"] = out.loc[idx, "n"] / base
    keep = [
        "level",
        "source_label",
        "cell",
        "fold",
        "rule",
        "n",
        "n_up",
        "n_down",
        "correct",
        "incorrect",
        "retained_fraction",
        "accuracy",
        "balanced_accuracy",
        "auroc",
        "auprc",
        "mean_confidence",
        "note",
    ]
    out[keep].to_csv(SUPPORT_CSV, index=False)
    return out[keep]


def plot_landscape(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "A", "Operating-domain prediction landscape")
    rows = summary.query("level == 'cell_fold'").copy()
    rows["fold"] = rows["fold"].astype(int)
    rows["retained_fraction"] = rows.groupby(["cell", "fold"])["n"].transform(lambda s: s / s.max())
    rule_marker = {"all": "o", "conf_ge_0.85": "s", "conf_ge_0.90": "^", "conf_ge_0.95": "D"}
    rule_alpha = {"all": 0.45, "conf_ge_0.85": 0.60, "conf_ge_0.90": 0.78, "conf_ge_0.95": 0.95}

    for cell in CELLS:
        sub_cell = rows[rows["cell"].eq(cell)]
        for rule in RULES:
            sub = sub_cell[sub_cell["rule"].eq(rule)]
            ax.scatter(
                sub["retained_fraction"],
                sub["accuracy"],
                s=np.clip(sub["n"] / 42, 24, 120),
                marker=rule_marker[rule],
                color=CELL_COLORS[cell],
                alpha=rule_alpha[rule],
                edgecolor="white",
                linewidth=0.7,
                label=cell if rule == "all" else None,
            )

    ax.axhline(0.90, color="#8894a6", lw=1.0, ls="--")
    ax.axhline(0.75, color="#c8cfd8", lw=0.9, ls=":")
    ax.text(0.315, 0.905, "accuracy 0.90", color=COL_MUTED, fontsize=7.3, va="bottom")
    ax.text(0.315, 0.755, "accuracy 0.75", color=COL_MUTED, fontsize=7.3, va="bottom")
    ax.set_xlim(0.30, 1.04)
    ax.set_ylim(0.72, 0.99)
    ax.set_xlabel("retained fraction within each fold")
    ax.set_ylabel("accuracy")
    ax.set_xticks([0.35, 0.50, 0.65, 0.80, 1.00], ["35%", "50%", "65%", "80%", "100%"])
    ax.grid(True, color=COL_GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    leg1 = ax.legend(frameon=False, title="cell line", loc="lower left", fontsize=7.5, title_fontsize=7.5)
    ax.add_artist(leg1)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#6d7888", markersize=5.5, label="all"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#6d7888", markersize=5.5, label=">=0.85"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#6d7888", markersize=5.5, label=">=0.90"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#6d7888", markersize=5.0, label=">=0.95"),
    ]
    ax.legend(handles=handles, frameon=False, title="confidence", loc="lower right", fontsize=7.2, title_fontsize=7.2)


def plot_threshold_support(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "B", "Correct-direction support by confidence threshold")
    rows = summary.query("level == 'all_cells_20fold_concat'").set_index("rule").loc[RULES].copy()
    y = np.arange(len(rows))[::-1]
    correct_frac = rows["correct"] / rows["n"]
    incorrect_frac = rows["incorrect"] / rows["n"]
    ax.barh(y, correct_frac, color=COL_GREEN, height=0.58, label="correct")
    ax.barh(y, incorrect_frac, left=correct_frac, color=COL_RED, height=0.58, label="incorrect")
    ax.set_yticks(y, [RULE_LABELS[r] for r in rows.index])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("fraction of evaluated events")
    ax.grid(axis="x", color=COL_GRID, lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.01))
    for pos, (_, row) in zip(y, rows.iterrows()):
        ax.text(0.50, pos, f"{int(row['correct']):,}", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        ax.text(0.995, pos, f"n={int(row['n']):,}  acc={row['accuracy']:.3f}", ha="right", va="center", color=COL_TEXT, fontsize=7.7)


def plot_cell_support(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "C", "Cell-line support at all and high-confidence operating points")
    rows = summary.query("level == 'cell_5fold_concat' and rule in ['all', 'conf_ge_0.90']").copy()
    rows["rule_label"] = rows["rule"].map({"all": "all", "conf_ge_0.90": "conf >=0.90"})
    y_positions = []
    labels = []
    correct_fracs = []
    incorrect_fracs = []
    colors = []
    for i, cell in enumerate(CELLS):
        for j, rule in enumerate(["all", "conf_ge_0.90"]):
            row = rows[(rows["cell"].eq(cell)) & (rows["rule"].eq(rule))].iloc[0]
            y_positions.append((len(CELLS) - 1 - i) * 2.3 + (0.35 if j == 0 else -0.35))
            labels.append(f"{cell}  {rows[(rows['cell'].eq(cell)) & (rows['rule'].eq(rule))]['rule_label'].iloc[0]}")
            correct_fracs.append(row["correct"] / row["n"])
            incorrect_fracs.append(row["incorrect"] / row["n"])
            colors.append(CELL_COLORS[cell])
    y = np.array(y_positions)
    correct_fracs = np.array(correct_fracs)
    incorrect_fracs = np.array(incorrect_fracs)
    ax.barh(y, correct_fracs, color=COL_GREEN, height=0.46)
    ax.barh(y, incorrect_fracs, left=correct_fracs, color=COL_RED, height=0.46)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("fraction correct / incorrect")
    ax.grid(axis="x", color=COL_GRID, lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for yy, cf in zip(y, correct_fracs):
        ax.text(cf + 0.012, yy, f"{cf:.3f}", va="center", ha="left", fontsize=7.5, color=COL_TEXT)


def plot_fold_heatmap(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "D", "Twenty-fold AUROC stability")
    rows = summary.query("level == 'cell_fold' and rule == 'all'").copy()
    rows["fold"] = rows["fold"].astype(int)
    heat = rows.pivot(index="cell", columns="fold", values="auc").reindex(CELLS)[FOLDS]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("operating_heat", [COL_HEAT_LOW, "#a9d0d0", COL_HEAT_HIGH])
    im = ax.imshow(heat.to_numpy(), vmin=0.84, vmax=0.93, cmap=cmap, aspect="auto")
    for i, cell in enumerate(CELLS):
        for j, fold in enumerate(FOLDS):
            val = heat.loc[cell, fold]
            text_color = "white" if val >= 0.905 else COL_TEXT
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.2, color=text_color, fontweight="bold" if val >= 0.905 else "normal")
    ax.set_xticks(np.arange(len(FOLDS)), [f"F{f}" for f in FOLDS])
    ax.set_yticks(np.arange(len(CELLS)), CELLS)
    ax.set_xlabel("chemical-cold fold")
    ax.set_ylabel("cell line")
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, len(FOLDS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CELLS), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("AUROC", color=COL_MUTED)
    cbar.ax.tick_params(labelsize=7, length=2, colors=COL_MUTED)


def write_readme(summary: pd.DataFrame) -> None:
    all_row = summary.query("level == 'all_cells_20fold_concat' and rule == 'all'").iloc[0]
    conf90 = summary.query("level == 'all_cells_20fold_concat' and rule == 'conf_ge_0.90'").iloc[0]
    text = f"""# Figure 6 主图：source-compatible operating-domain validation

新版主图去掉了 cohort-card/funnel 子图，改成与旧 Figure 6 更接近的 story-chain：

1. Operating-domain prediction landscape。
2. Correct vs incorrect direction support by confidence threshold。
3. Cell-line support at all/high-confidence operating points。
4. Twenty-fold AUROC stability heatmap。

核心数字：

- All events：n={int(all_row['n']):,}，accuracy={all_row['accuracy']:.3f}，AUROC={all_row['auc']:.3f}，AUPRC={all_row['auprc']:.3f}。
- Confidence >=0.90：n={int(conf90['n']):,}，accuracy={conf90['accuracy']:.3f}，AUROC={conf90['auc']:.3f}。

该图只展示 source-compatible CMap2020 L1000 24 h chemical-cold operating-domain 结果。
"""
    README_CN.write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    summary = read_summary()
    build_support_table(summary)

    fig = plt.figure(figsize=(12.8, 8.25), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.975, top=0.86, bottom=0.085, wspace=0.24, hspace=0.38)
    fig.suptitle(
        "DIRECT source-compatible operating-domain validation",
        x=0.065,
        y=0.965,
        ha="left",
        fontsize=16,
        fontweight="bold",
        color=COL_TEXT,
    )
    fig.text(
        0.065,
        0.925,
        "CMap2020 L1000 24 h chemical-cold folds; green denotes correct direction and red denotes opposite direction",
        ha="left",
        va="top",
        fontsize=9.1,
        color=COL_MUTED,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_landscape(ax_a, summary)
    plot_threshold_support(ax_b, summary)
    plot_cell_support(ax_c, summary)
    plot_fold_heatmap(ax_d, summary)

    fig.savefig(FIG_PNG, bbox_inches="tight")
    fig.savefig(FIG_PDF, bbox_inches="tight")
    plt.close(fig)
    write_readme(summary)


if __name__ == "__main__":
    main()
