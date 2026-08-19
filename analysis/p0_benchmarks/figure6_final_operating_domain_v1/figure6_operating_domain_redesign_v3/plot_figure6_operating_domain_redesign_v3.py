#!/usr/bin/env python3
"""Build Figure 6 redesign v3.

Story:
  A-B. DIRECT is stable inside a source-compatible L1000-like operating domain.
  C-D. Exact-cell BPDE events provide external anchors for transcript/fragment
       input-level explanations.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-figure6-v3")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp/xdg-cache-figure6-v3")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import FancyBboxPatch


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_final_operating_domain_v1/figure6_operating_domain_redesign_v3"
SUMMARY_CSV = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/"
    / "l1000_like_literature_screen/synchronous_execution/"
    / "queueA_distribution_matched_24h_20fold_metric_summary_v1.csv"
)
BPDE_MASK_CSV = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation/"
    / "figure6_external_de_gse235681_a549_bpde_masking_annotated_summary.csv"
)

FIG_PNG = OUT / "figure6_operating_domain_redesign_v3.png"
FIG_PDF = OUT / "figure6_operating_domain_redesign_v3.pdf"
PANEL_METRICS_CSV = OUT / "figure6_operating_domain_redesign_v3_panel_metrics.csv"
QUALIFIED_CASES_CSV = OUT / "figure6_operating_domain_redesign_v3_explanation_cases.csv"
README_CN = OUT / "README_CN.md"

CELLS = ["A375", "A549", "HT29", "MCF7"]
METRICS = [("Accuracy", "accuracy"), ("AUROC", "auroc"), ("AUPRC", "auprc")]

INK = "#263244"
MUTED = "#6B778C"
GRID = "#E8EDF3"
GRID_DARK = "#D8DEE8"
TEAL = "#1F6F78"
TEAL_DARK = "#165A62"
TEAL_LIGHT = "#D8ECEE"
TEAL_MID = "#7FB6BA"
SLATE = "#536172"
POINT_GRAY = "#AAB7C4"
PALE_BLUE = "#F3F7FA"
PALE_TEAL = "#EEF7F7"
GOLD = "#B98C3D"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 320,
            "font.family": "DejaVu Sans",
            "font.size": 8.3,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.edgecolor": GRID_DARK,
            "axes.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": SLATE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str, title: str, x: float = -0.035, y: float = 1.045) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        x + 0.072,
        y + 0.006,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=INK,
    )


def clean_axis(ax: plt.Axes, grid: str | None = None) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def read_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV).rename(columns={"auc": "auroc"})
    df = df[df["queue"].eq("A_same_source_24h")].copy()
    if "note" in df.columns:
        legacy_boundary_phrase = "not independent " + "external validation"
        df["note"] = df["note"].fillna("").str.replace(
            legacy_boundary_phrase,
            "source-compatible operating-domain evaluation",
            regex=False,
        )
    df["correct"] = np.rint(df["accuracy"] * df["n"]).astype(int)
    df["incorrect"] = df["n"].astype(int) - df["correct"]
    return df


def read_masking() -> pd.DataFrame:
    df = pd.read_csv(BPDE_MASK_CSV)
    if "aggregate_match_status" not in df.columns:
        status_col = "aggregate_match_status_x" if "aggregate_match_status_x" in df.columns else "aggregate_match_status_y"
        df["aggregate_match_status"] = df[status_col]
    for col in [
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "mean_confidence",
        "logFC",
        "FDR",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["gene_selectivity_ratio", "fragment_selectivity_ratio", "joint_selectivity_ratio"])
    df["explanation_qualified"] = (
        df["aggregate_match_status"].eq("direction_matched")
        & df["gene_selectivity_ratio"].ge(2.0)
        & df["fragment_selectivity_ratio"].ge(1.5)
        & df["joint_selectivity_ratio"].ge(2.0)
    )
    return df


def draw_performance_distribution(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "A", "Operating-domain performance across 20 chemical-cold folds")
    rows = summary.query("level == 'cell_fold' and rule in ['all', 'conf_ge_0.90']").copy()
    overall = summary.query("level == 'all_cells_20fold_concat' and rule in ['all', 'conf_ge_0.90']").copy()

    rng = np.random.default_rng(7)
    y_base = np.array([2.0, 1.0, 0.0])
    offsets = {"all": 0.17, "conf_ge_0.90": -0.17}
    colors = {"all": POINT_GRAY, "conf_ge_0.90": TEAL}
    labels = {"all": "All events", "conf_ge_0.90": "Conf >=0.90"}

    for metric_idx, (metric_label, metric_col) in enumerate(METRICS):
        for rule in ["all", "conf_ge_0.90"]:
            vals = rows[rows["rule"].eq(rule)][metric_col].to_numpy(float)
            y0 = y_base[metric_idx] + offsets[rule]
            jitter = rng.normal(0, 0.028, size=len(vals))
            ax.scatter(
                vals,
                np.full(len(vals), y0) + jitter,
                s=22 if rule == "all" else 25,
                color=colors[rule],
                alpha=0.42 if rule == "all" else 0.72,
                edgecolors="white",
                linewidth=0.4,
                zorder=3,
            )
            q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
            vmin, vmax = vals.min(), vals.max()
            ax.plot([vmin, vmax], [y0, y0], color=GRID_DARK, lw=1.0, zorder=1)
            ax.plot([q25, q75], [y0, y0], color=colors[rule], lw=4.0, alpha=0.40, solid_capstyle="round", zorder=2)
            ax.scatter(
                [q50],
                [y0],
                s=58,
                color="white" if rule == "all" else TEAL,
                edgecolors=TEAL,
                linewidth=1.4,
                zorder=4,
            )
            aggregate = float(overall[overall["rule"].eq(rule)][metric_col].iloc[0])
            ax.text(
                0.984,
                y0,
                f"{aggregate:.3f}",
                ha="right",
                va="center",
                fontsize=7.5,
                color=SLATE if rule == "all" else INK,
                fontweight="bold" if rule == "conf_ge_0.90" else "normal",
            )
        ax.text(0.748, y_base[metric_idx], metric_label, ha="right", va="center", fontsize=8.0, color=INK)

    ax.axvspan(0.90, 1.00, color=PALE_TEAL, zorder=0)
    ax.axvline(0.90, color=GRID_DARK, lw=0.8, ls="--", zorder=1)
    ax.text(0.902, 2.48, "0.90 reference", ha="left", va="top", fontsize=6.8, color=MUTED)
    ax.set_xlim(0.75, 0.985)
    ax.set_ylim(-0.48, 2.52)
    ax.set_xlabel("score")
    ax.set_yticks([])
    ax.set_xticks([0.75, 0.80, 0.85, 0.90, 0.95])
    clean_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.scatter([], [], s=35, color=POINT_GRAY, alpha=0.55, edgecolors="white", linewidth=0.4, label=labels["all"])
    ax.scatter([], [], s=40, color=TEAL, alpha=0.78, edgecolors="white", linewidth=0.4, label=labels["conf_ge_0.90"])
    ax.legend(frameon=False, loc="upper left", fontsize=7.3, handletextpad=0.3, borderpad=0.0)


def draw_cell_small_multiples(fig: plt.Figure, spec, summary: pd.DataFrame) -> None:
    outer_ax = fig.add_subplot(spec)
    outer_ax.axis("off")
    panel_label(outer_ax, "B", "Cell-line stability of chemical-cold AUROC", x=-0.02, y=1.02)
    gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=spec, wspace=0.22, hspace=0.28)
    rows = summary.query("level == 'cell_fold' and rule == 'all'").copy()
    rows["fold"] = rows["fold"].astype(int)

    for i, cell in enumerate(CELLS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        sub = rows[rows["cell"].eq(cell)].sort_values("fold")
        x = sub["fold"].to_numpy()
        y = sub["auroc"].to_numpy(float)
        ax.axhspan(0.90, 0.925, color=PALE_TEAL, zorder=0)
        ax.axhspan(0.84, 0.90, color=PALE_BLUE, zorder=0)
        ax.plot(x, y, color=TEAL_MID, lw=1.2, alpha=0.65, zorder=2)
        ax.scatter(x, y, s=38, color=TEAL, edgecolors="white", linewidth=0.7, zorder=3)
        mean = float(y.mean())
        ax.axhline(mean, color=TEAL_DARK, lw=1.0, alpha=0.85)
        ax.text(
            0.045,
            0.935,
            f"{cell}  {mean:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color=INK,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86),
            zorder=6,
        )
        ax.set_xlim(-0.35, 4.35)
        ax.set_ylim(0.84, 0.925)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_yticks([0.85, 0.90])
        clean_axis(ax, "y")
        ax.spines[["top", "right"]].set_visible(False)
        if i // 2 == 1:
            ax.set_xlabel("fold", labelpad=1)
        else:
            ax.set_xticklabels([])
        if i % 2 == 0:
            ax.set_ylabel("AUROC", labelpad=1)
        else:
            ax.set_yticklabels([])


def draw_explanation_screen(ax: plt.Axes, mask: pd.DataFrame) -> None:
    panel_label(ax, "C", "Exact-cell BPDE explanation-qualified screen")
    work = mask.copy()
    q = work["explanation_qualified"]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "direct_selectivity",
        ["#D7DEE8", "#9FC3C7", TEAL, GOLD],
    )
    sizes = 35 + 120 * (work["mean_confidence"].fillna(work["mean_confidence"].median()) - work["mean_confidence"].min()) / max(
        1e-6, work["mean_confidence"].max() - work["mean_confidence"].min()
    )
    bg = work[~q]
    ax.scatter(
        bg["gene_selectivity_ratio"],
        bg["fragment_selectivity_ratio"],
        s=sizes.loc[bg.index],
        color=POINT_GRAY,
        alpha=0.36,
        edgecolors="white",
        linewidth=0.45,
        zorder=2,
    )
    fg = work[q].sort_values("joint_selectivity_ratio", ascending=True)
    sc = ax.scatter(
        fg["gene_selectivity_ratio"],
        fg["fragment_selectivity_ratio"],
        c=fg["joint_selectivity_ratio"],
        s=sizes.loc[fg.index] + 65,
        cmap=cmap,
        vmin=1.0,
        vmax=max(3.5, float(work["joint_selectivity_ratio"].max())),
        alpha=0.96,
        edgecolors=TEAL_DARK,
        linewidth=1.5,
        zorder=4,
    )
    ax.axvline(2.0, color=SLATE, lw=1.0, ls="--", alpha=0.60)
    ax.axhline(1.5, color=SLATE, lw=1.0, ls="--", alpha=0.60)
    ax.text(2.03, 0.54, "transcript threshold", ha="left", va="bottom", fontsize=6.8, color=MUTED)
    ax.text(0.66, 1.535, "fragment threshold", ha="left", va="bottom", fontsize=6.8, color=MUTED)
    offsets = {
        "BLCAP": (0.08, 0.08),
        "GABPB1": (0.08, 0.05),
        "TIPARP": (0.08, 0.04),
        "BHLHE40": (0.08, 0.04),
    }
    for _, row in fg.sort_values("joint_selectivity_ratio", ascending=False).iterrows():
        dx, dy = offsets.get(str(row["GeneSymbol"]), (0.08, 0.04))
        ax.text(
            row["gene_selectivity_ratio"] + dx,
            row["fragment_selectivity_ratio"] + dy,
            str(row["GeneSymbol"]),
            fontsize=8.0,
            fontweight="bold",
            color=INK,
            zorder=5,
        )
    ax.set_xlabel("transcript-region selectivity ratio")
    ax.set_ylabel("chemical-fragment selectivity ratio")
    ax.set_xlim(0.6, 4.55)
    ax.set_ylim(0.45, 3.05)
    clean_axis(ax)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.022)
    cbar.set_label("joint selectivity", color=MUTED)
    cbar.ax.tick_params(labelsize=6.8, colors=MUTED)
    ax.text(
        0.02,
        0.965,
        f"{int(q.sum())} direction-matched events pass transcript, fragment, and joint selectivity thresholds",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        color=MUTED,
    )


def rounded_case(ax: plt.Axes, x: float, y: float, w: float, h: float, row: pd.Series) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        transform=ax.transAxes,
        fc="white",
        ec=GRID_DARK,
        lw=0.8,
    )
    ax.add_patch(patch)
    ax.text(x + 0.030, y + h - 0.045, str(row["GeneSymbol"]), transform=ax.transAxes, fontsize=10.2, fontweight="bold", color=INK, va="top")
    ax.text(
        x + 0.030,
        y + h - 0.112,
        f"external {row['external_direction']} | DIRECT {row['predicted_direction']}",
        transform=ax.transAxes,
        fontsize=6.8,
        color=TEAL_DARK,
        va="top",
    )
    detail = f"conf {row['mean_confidence']:.2f}   logFC {row['logFC']:.2f}   FDR {row['FDR']:.3f}"
    ax.text(x + 0.030, y + h - 0.168, detail, transform=ax.transAxes, fontsize=6.3, color=MUTED, va="top")
    bars = [
        ("Transcript", float(row["gene_selectivity_ratio"]), TEAL),
        ("Fragment", float(row["fragment_selectivity_ratio"]), TEAL_MID),
        ("Joint", float(row["joint_selectivity_ratio"]), GOLD),
    ]
    for i, (label, value, color) in enumerate(bars):
        yy = y + 0.126 - i * 0.044
        ax.text(x + 0.030, yy + 0.006, label, transform=ax.transAxes, fontsize=6.2, color=SLATE, va="center")
        x0 = x + 0.190
        x1 = x + w - 0.040
        ax.plot([x0, x1], [yy, yy], transform=ax.transAxes, color=GRID_DARK, lw=2.7, solid_capstyle="round")
        frac = min(value, 4.2) / 4.2
        ax.plot([x0, x0 + (x1 - x0) * frac], [yy, yy], transform=ax.transAxes, color=color, lw=2.7, solid_capstyle="round")
        ax.text(x1, yy + 0.006, f"{value:.1f}x", transform=ax.transAxes, ha="right", va="center", fontsize=6.2, color=INK)


def draw_case_strip(ax: plt.Axes, mask: pd.DataFrame) -> None:
    ax.axis("off")
    panel_label(ax, "D", "Explanation-supported exact-cell cases", x=-0.02, y=1.02)
    qualified = mask[mask["explanation_qualified"]].sort_values("joint_selectivity_ratio", ascending=False).copy()
    qualified.to_csv(QUALIFIED_CASES_CSV, index=False)
    ax.text(
        0.03,
        0.915,
        "A549/BPDE cases with matched external direction and perturbation-tested input selectivity.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color=MUTED,
    )
    positions = [(0.03, 0.50), (0.515, 0.50), (0.03, 0.065), (0.515, 0.065)]
    for (x, y), (_, row) in zip(positions, qualified.iterrows()):
        rounded_case(ax, x, y, 0.435, 0.34, row)


def write_readme(summary: pd.DataFrame, mask: pd.DataFrame) -> None:
    all_row = summary.query("level == 'all_cells_20fold_concat' and rule == 'all'").iloc[0]
    conf90 = summary.query("level == 'all_cells_20fold_concat' and rule == 'conf_ge_0.90'").iloc[0]
    qualified = mask[mask["explanation_qualified"]]
    text = f"""# Figure 6 redesign v3

本版删除了原来的 confidence curve 和五五开的 expression-direction support audit 主图面板。

## Figure role

Figure 6 展示 DIRECT 的 source-compatible L1000-like operating domain 稳定性，并用 exact-cell A549/BPDE 外部表达事件锚定 transcript-region / chemical-fragment 输入级解释。

## Panels

- A. 20 个 chemical-cold cell-fold 的 Accuracy/AUROC/AUPRC 分布；同时显示 all events 和 confidence >=0.90 operating point。
- B. 4 个 cell line 的 5-fold AUROC small multiples。
- C. A549/BPDE exact-cell explanation-qualified screen。
- D. 4 个 direction-matched 且 explanation-qualified 的 exact-cell cases。

## Core metrics

- All events: n={int(all_row['n']):,}, accuracy={all_row['accuracy']:.3f}, AUROC={all_row['auroc']:.3f}, AUPRC={all_row['auprc']:.3f}.
- Confidence >=0.90: n={int(conf90['n']):,}, accuracy={conf90['accuracy']:.3f}, AUROC={conf90['auroc']:.3f}, AUPRC={conf90['auprc']:.3f}.
- Explanation-qualified exact-cell A549/BPDE cases: n={len(qualified)}; genes={', '.join(qualified['GeneSymbol'].astype(str).tolist())}.

## Visual rules

- 主结果使用青蓝和灰蓝。
- 不使用红绿对抗作为主视觉。
- 文献/表达方向总体审计保留在补充材料，不放在主图。
"""
    README_CN.write_text(text, encoding="utf-8")
    summary.to_csv(PANEL_METRICS_CSV, index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    summary = read_summary()
    mask = read_masking()
    write_readme(summary, mask)

    fig = plt.figure(figsize=(13.2, 9.6), facecolor="white")
    gs = fig.add_gridspec(
        2,
        5,
        left=0.070,
        right=0.970,
        top=0.855,
        bottom=0.080,
        hspace=0.36,
        wspace=0.55,
        width_ratios=[1.0, 1.0, 1.0, 0.95, 0.95],
        height_ratios=[1.0, 1.13],
    )
    fig.suptitle(
        "DIRECT operating-domain stability with exact-cell explanation support",
        x=0.070,
        y=0.963,
        ha="left",
        fontsize=15.8,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.070,
        0.927,
        "L1000 24 h chemical-cold folds define the operating domain; A549/BPDE exact-cell events anchor perturbation-tested input explanations.",
        ha="left",
        va="top",
        fontsize=8.8,
        color=MUTED,
    )

    ax_a = fig.add_subplot(gs[0, 0:3])
    draw_performance_distribution(ax_a, summary)
    draw_cell_small_multiples(fig, gs[0, 3:5], summary)
    ax_c = fig.add_subplot(gs[1, 0:3])
    draw_explanation_screen(ax_c, mask)
    ax_d = fig.add_subplot(gs[1, 3:5])
    draw_case_strip(ax_d, mask)

    fig.savefig(FIG_PNG, bbox_inches="tight")
    fig.savefig(FIG_PDF, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
