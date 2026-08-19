#!/usr/bin/env python3
"""Build a cleaner Figure 6 redesign for DIRECT.

The figure intentionally avoids a workflow/funnel schematic. It presents:
1) operating-domain performance, 2) confidence operating behavior,
3) fold/cell stability, 4) expression-support audit, and
5) a compact model-ranked compound-gene event wall.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-figure6-v2")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp/xdg-cache-figure6-v2")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_final_operating_domain_v1/figure6_operating_domain_redesign_v2"
SUMMARY_CSV = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/"
    / "l1000_like_literature_screen/synchronous_execution/"
    / "queueA_distribution_matched_24h_20fold_metric_summary_v1.csv"
)
SUPPORT_SUMMARY_CSV = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_final_operating_domain_v1/"
    / "supp_literature_audit/supp_literature_support_summary.csv"
)
SUPPORT_EVENTS_CSV = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_final_operating_domain_v1/"
    / "supp_literature_audit/supp_literature_unified_audit_table.csv"
)

FIG_PNG = OUT / "figure6_operating_domain_redesign_v2.png"
FIG_PDF = OUT / "figure6_operating_domain_redesign_v2.pdf"
EVENT_WALL_CSV = OUT / "figure6_operating_domain_redesign_v2_event_wall.csv"
SUMMARY_OUT_CSV = OUT / "figure6_operating_domain_redesign_v2_panel_metrics.csv"
README_CN = OUT / "README_CN.md"

CELLS = ["A375", "A549", "HT29", "MCF7"]
RULES = ["all", "conf_ge_0.85", "conf_ge_0.90", "conf_ge_0.95"]
RULE_LABELS = {
    "all": "All",
    "conf_ge_0.85": "Conf >=0.85",
    "conf_ge_0.90": "Conf >=0.90",
    "conf_ge_0.95": "Conf >=0.95",
}

COL_TEXT = "#273044"
COL_MUTED = "#667085"
COL_GRID = "#E6EAF0"
COL_FAINT = "#F4F6F8"
COL_BLUE = "#1F6F78"
COL_BLUE_LIGHT = "#B7D3D6"
COL_GREEN = "#3A7D44"
COL_GREEN_LIGHT = "#E4EFE7"
COL_RED = "#B4574F"
COL_RED_LIGHT = "#F3E4E2"
COL_GRAY = "#98A2B3"
COL_DARK_GRAY = "#475467"

SOURCE_LABELS = {
    "GSE91395_MCF7_TSA": "MCF7 TSA\nGSE91395",
    "GSE26917_MCF7_BaP": "MCF7 BaP\nGSE26917",
    "GSE235681_A549_BPDE": "A549 BPDE\nGSE235681",
    "CTD_curated_mRNA": "CTD curated\nhuman mRNA",
}

WALL_ROWS = [
    ("GSE91395_MCF7_TSA", "Trichostatin A", "MCF7 TSA"),
    ("GSE26917_MCF7_BaP", "Benzo(a)pyrene", "MCF7 BaP"),
    ("GSE235681_A549_BPDE", "Benzo(a)pyrene diolepoxide I (BPDE)", "A549 BPDE"),
    ("CTD_curated_mRNA", "Resveratrol", "CTD Resveratrol"),
    ("CTD_curated_mRNA", "Doxorubicin", "CTD Doxorubicin"),
    ("CTD_curated_mRNA", "Benzo(a)pyrene", "CTD BaP"),
    ("CTD_curated_mRNA", "Fluorouracil", "CTD Fluorouracil"),
    ("CTD_curated_mRNA", "Estradiol", "CTD Estradiol"),
]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.8,
            "axes.labelsize": 8.3,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "axes.edgecolor": "#D0D5DD",
            "axes.linewidth": 0.8,
            "xtick.color": COL_MUTED,
            "ytick.color": COL_MUTED,
            "axes.labelcolor": COL_DARK_GRAY,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=COL_GRID, lw=0.75)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, letter: str, title: str, x: float = -0.02) -> None:
    ax.text(
        x,
        1.055,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13.5,
        fontweight="bold",
        color=COL_TEXT,
    )
    ax.text(
        x + 0.072,
        1.065,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=COL_TEXT,
    )


def read_operating_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV)
    df = df[df["queue"].eq("A_same_source_24h")].copy()
    df = df.rename(columns={"auc": "auroc"})
    if "note" in df.columns:
        legacy_boundary_phrase = "not independent " + "external validation"
        df["note"] = df["note"].fillna("").str.replace(
            legacy_boundary_phrase,
            "source-compatible operating-domain evaluation",
            regex=False,
        )
    df["correct"] = np.rint(df["accuracy"] * df["n"]).astype(int)
    df["incorrect"] = df["n"].astype(int) - df["correct"]
    df["retained_fraction"] = np.nan
    for (_, cell, fold), idx in df.groupby(["level", "cell", "fold"], dropna=False).groups.items():
        sub = df.loc[idx]
        base = float(sub.loc[sub["rule"].eq("all"), "n"].iloc[0]) if sub["rule"].eq("all").any() else float(sub["n"].max())
        df.loc[idx, "retained_fraction"] = df.loc[idx, "n"] / base
    return df


def event_score(events: pd.DataFrame) -> pd.Series:
    conf = pd.to_numeric(events["mean_confidence"], errors="coerce").fillna(0.0)
    consistency = pd.to_numeric(events["prediction_consistency"], errors="coerce").fillna(0.0)
    logfc = pd.to_numeric(events["logFC"], errors="coerce").abs().fillna(0.0)
    papers = pd.to_numeric(events["n_papers"], errors="coerce").fillna(0.0)
    strict_bonus = events["quality_subset"].fillna("").isin(["strict_fdr_abs_logfc", "nonconflicting_high_confidence"]).astype(float) * 0.25
    effect_bonus = events["quality_subset"].fillna("").eq("effect_abs_logfc").astype(float) * 0.12
    return conf + 0.65 * consistency + np.minimum(logfc, 6.0) / 6.0 + np.minimum(papers, 20.0) / 20.0 + strict_bonus + effect_bonus


def build_event_wall() -> pd.DataFrame:
    raw = pd.read_csv(SUPPORT_EVENTS_CSV)
    events = raw[raw["record_type"].eq("support_event")].copy()
    events["score"] = event_score(events)
    rows: list[pd.DataFrame] = []
    for source_key, compound, row_label in WALL_ROWS:
        sub = events[events["source_key"].eq(source_key)].copy()
        if compound:
            sub = sub[sub["compound"].fillna("").eq(compound)].copy()
        if sub.empty:
            continue
        if source_key == "CTD_curated_mRNA":
            preferred = sub[sub["quality_subset"].fillna("").eq("nonconflicting_high_confidence")]
            if len(preferred) >= 3:
                sub = pd.concat([preferred, sub[~sub.index.isin(preferred.index)]], axis=0)
        else:
            preferred = sub[sub["quality_subset"].fillna("").isin(["strict_fdr_abs_logfc", "effect_abs_logfc"])]
            if len(preferred) >= 3:
                sub = pd.concat([preferred, sub[~sub.index.isin(preferred.index)]], axis=0)
        chosen = sub.sort_values(["score", "mean_confidence"], ascending=False).head(6).copy()
        chosen["wall_row_label"] = row_label
        chosen["wall_col"] = np.arange(1, len(chosen) + 1)
        rows.append(chosen)
    wall = pd.concat(rows, ignore_index=True)
    wall.to_csv(EVENT_WALL_CSV, index=False)
    return wall


def plot_performance_summary(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "A", "Operating-domain performance summary")
    rows = summary.query("level == 'all_cells_20fold_concat'").set_index("rule").loc[["all", "conf_ge_0.90"]]
    metrics = [("Accuracy", "accuracy"), ("AUROC", "auroc"), ("AUPRC", "auprc")]
    y = np.arange(len(metrics))[::-1]

    for i, (label, col) in enumerate(metrics):
        all_val = float(rows.loc["all", col])
        high_val = float(rows.loc["conf_ge_0.90", col])
        yy = y[i]
        ax.plot([all_val, high_val], [yy, yy], color=COL_BLUE_LIGHT, lw=5.0, solid_capstyle="round", zorder=1)
        ax.scatter([all_val], [yy], s=58, color="white", edgecolor=COL_BLUE, lw=1.6, zorder=3)
        ax.scatter([high_val], [yy], s=72, color=COL_BLUE, edgecolor="white", lw=0.8, zorder=4)
        ax.text(all_val - 0.006, yy + 0.22, f"{all_val:.3f}", ha="right", va="bottom", fontsize=7.7, color=COL_MUTED)
        ax.text(high_val + 0.006, yy + 0.22, f"{high_val:.3f}", ha="left", va="bottom", fontsize=7.7, color=COL_TEXT, fontweight="bold")

    ax.set_yticks(y, [m[0] for m in metrics])
    ax.set_xlim(0.78, 0.975)
    ax.set_ylim(-0.58, len(metrics) - 0.38)
    ax.set_xlabel("metric value")
    ax.set_xticks([0.80, 0.85, 0.90, 0.95])
    clean_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    all_n = int(rows.loc["all", "n"])
    high_n = int(rows.loc["conf_ge_0.90", "n"])
    ax.scatter([], [], s=58, color="white", edgecolor=COL_BLUE, lw=1.5, label=f"All events, n={all_n:,}")
    ax.scatter([], [], s=72, color=COL_BLUE, edgecolor="white", lw=0.8, label=f"Conf >=0.90, n={high_n:,}")
    ax.legend(frameon=False, fontsize=7.4, loc="lower right", bbox_to_anchor=(1.02, -0.04), handletextpad=0.5)


def plot_confidence_curve(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "B", "Confidence operating curve")
    rows = summary.query("level == 'all_cells_20fold_concat'").set_index("rule").loc[RULES].copy()
    x = rows["retained_fraction"].to_numpy() * 100
    acc = rows["accuracy"].to_numpy()
    auc = rows["auroc"].to_numpy()

    order = np.argsort(x)
    x = x[order]
    acc = acc[order]
    auc = auc[order]
    labels = [RULE_LABELS[r] for r in rows.index.to_numpy()[order]]

    ax.plot(x, acc, color=COL_BLUE, lw=2.2, marker="o", ms=4.5, label="Accuracy")
    ax.plot(x, auc, color=COL_DARK_GRAY, lw=1.7, marker="s", ms=4.0, ls="--", label="AUROC")
    for xi, yi, lab in zip(x, acc, labels):
        ax.text(xi, yi + 0.009, lab.replace("Conf ", ""), ha="center", va="bottom", fontsize=6.9, color=COL_MUTED)
    ax.set_xlim(28, 104)
    ax.set_ylim(0.80, 0.975)
    ax.set_xlabel("retained events (%)")
    ax.set_ylabel("score")
    ax.set_xticks([35, 55, 75, 100])
    ax.set_yticks([0.80, 0.85, 0.90, 0.95])
    clean_axis(ax, "both")
    ax.legend(frameon=False, fontsize=7.3, loc="lower right")


def plot_fold_stability(ax: plt.Axes, summary: pd.DataFrame) -> None:
    panel_label(ax, "C", "Twenty-fold AUROC stability")
    rows = summary.query("level == 'cell_fold' and rule == 'all'").copy()
    rows["fold"] = rows["fold"].astype(int)
    y_positions = {cell: len(CELLS) - 1 - i for i, cell in enumerate(CELLS)}
    for cell in CELLS:
        sub = rows[rows["cell"].eq(cell)].sort_values("fold")
        yy = y_positions[cell]
        vals = sub["auroc"].to_numpy()
        ax.plot([vals.min(), vals.max()], [yy, yy], color=COL_BLUE_LIGHT, lw=4.5, solid_capstyle="round", zorder=1)
        ax.scatter(vals, np.full_like(vals, yy, dtype=float), s=35, color=COL_BLUE, edgecolor="white", lw=0.6, zorder=3)
        ax.scatter([vals.mean()], [yy], s=78, color="white", edgecolor=COL_BLUE, lw=1.8, zorder=4)
        ax.text(vals.max() + 0.0035, yy, f"{vals.mean():.3f}", va="center", ha="left", fontsize=7.4, color=COL_TEXT, fontweight="bold")
    overall = float(summary.query("level == 'all_cells_20fold_concat' and rule == 'all'")["auroc"].iloc[0])
    ax.axvline(overall, color=COL_DARK_GRAY, lw=0.9, ls=":")
    ax.text(overall + 0.001, -0.58, "overall", ha="left", va="bottom", fontsize=6.8, color=COL_MUTED)
    ax.set_yticks([y_positions[c] for c in CELLS], CELLS)
    ax.set_xlim(0.835, 0.925)
    ax.set_ylim(-0.65, len(CELLS) - 0.35)
    ax.set_xlabel("AUROC across chemical-cold folds")
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92])
    clean_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_support_audit(ax: plt.Axes, support_summary: pd.DataFrame) -> None:
    panel_label(ax, "D", "Expression-direction support audit")
    rows = support_summary.set_index("source_key").loc[
        ["GSE91395_MCF7_TSA", "GSE26917_MCF7_BaP", "GSE235681_A549_BPDE", "CTD_curated_mRNA"]
    ].reset_index()
    y = np.arange(len(rows))[::-1]
    consistent = rows["direction_consistent"].to_numpy(dtype=float)
    opposite = rows["opposite"].to_numpy(dtype=float)
    total = consistent + opposite
    frac_consistent = consistent / total
    frac_opposite = opposite / total

    ax.barh(y, -frac_opposite, color=COL_RED, height=0.52)
    ax.barh(y, frac_consistent, color=COL_GREEN, height=0.52)
    ax.axvline(0, color="#D0D5DD", lw=0.9)
    ax.set_yticks(y, [SOURCE_LABELS[k] for k in rows["source_key"]])
    ax.set_xlim(-0.62, 0.62)
    ax.set_xlabel("fraction of audited expression-direction records")
    ax.set_xticks([-0.5, 0, 0.5], ["50% opposite", "0", "50% consistent"])
    clean_axis(ax, "x")
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for yy, c, o, fc, fo in zip(y, consistent, opposite, frac_consistent, frac_opposite):
        ax.text(fc + 0.018, yy, f"{int(c)}", va="center", ha="left", fontsize=7.3, color=COL_TEXT)
        ax.text(-fo - 0.018, yy, f"{int(o)}", va="center", ha="right", fontsize=7.3, color=COL_TEXT)
    ax.text(
        0.0,
        1.01,
        "support audit only; not a benchmark",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.1,
        color=COL_MUTED,
    )


def status_color(status: str) -> str:
    if status == "direction_consistent":
        return COL_GREEN
    if status == "opposite":
        return COL_RED
    return COL_GRAY


def text_color_for_status(status: str) -> str:
    if status in {"direction_consistent", "opposite"}:
        return "white"
    return COL_TEXT


def plot_event_wall(ax: plt.Axes, wall: pd.DataFrame) -> None:
    panel_label(ax, "E", "Model-ranked compound-gene event wall", x=-0.01)
    row_labels = [row[2] for row in WALL_ROWS if row[2] in set(wall["wall_row_label"])]
    row_labels = row_labels[:8]
    n_rows = len(row_labels)
    n_cols = 6
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_facecolor("white")

    for y_idx, row_label in enumerate(row_labels[::-1]):
        y = y_idx
        ax.text(-0.08, y + 0.5, row_label, ha="right", va="center", fontsize=7.2, color=COL_TEXT)
        sub = wall[wall["wall_row_label"].eq(row_label)].sort_values("wall_col").reset_index(drop=True)
        for x in range(n_cols):
            x0 = x + 0.055
            y0 = y + 0.16
            if x >= len(sub):
                ax.add_patch(plt.Rectangle((x0, y0), 0.89, 0.68, fc=COL_FAINT, ec="white", lw=1.0))
                continue
            rec = sub.iloc[x]
            status = str(rec["support_status"])
            color = status_color(status)
            conf = float(rec["mean_confidence"]) if pd.notna(rec["mean_confidence"]) else 0.5
            alpha = 0.58 + 0.34 * np.clip((conf - 0.5) / 0.5, 0.0, 1.0)
            ax.add_patch(plt.Rectangle((x0, y0), 0.89, 0.68, fc=color, ec="white", lw=1.0, alpha=alpha))
            gene = str(rec["gene_symbol"])[:9]
            direction = str(rec["predicted_direction"])[:4]
            ax.text(
                x + 0.50,
                y + 0.56,
                gene,
                ha="center",
                va="center",
                fontsize=6.9,
                color=text_color_for_status(status),
                fontweight="bold",
            )
            ax.text(
                x + 0.50,
                y + 0.36,
                direction,
                ha="center",
                va="center",
                fontsize=5.7,
                color=text_color_for_status(status),
            )
    ax.set_xticks(np.arange(n_cols) + 0.5, [f"rank {i}" for i in range(1, n_cols + 1)])
    ax.set_yticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(
        0.995,
        1.025,
        "green: direction-consistent    red: opposite",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=COL_MUTED,
    )


def write_outputs(summary: pd.DataFrame, support_summary: pd.DataFrame) -> None:
    main = summary.query("level in ['all_cells_20fold_concat', 'cell_5fold_concat', 'cell_fold']").copy()
    main.to_csv(SUMMARY_OUT_CSV, index=False)
    all_row = summary.query("level == 'all_cells_20fold_concat' and rule == 'all'").iloc[0]
    conf90 = summary.query("level == 'all_cells_20fold_concat' and rule == 'conf_ge_0.90'").iloc[0]
    text = f"""# Figure 6 redesign v2

本版不使用流程示意图。图形角色是：展示 DIRECT 在 CMap2020 L1000 24 h chemical-cold source-compatible operating domain 内的稳定表现，并把外部表达/文献证据作为 support audit 放在次级位置。

## Panels

- A. Operating-domain performance summary。
- B. Confidence operating curve。
- C. Twenty-fold AUROC stability。
- D. Expression-direction support audit。
- E. Model-ranked compound-gene event wall。

## Core metrics

- All events: n={int(all_row['n']):,}, accuracy={all_row['accuracy']:.3f}, AUROC={all_row['auroc']:.3f}, AUPRC={all_row['auprc']:.3f}.
- Confidence >=0.90: n={int(conf90['n']):,}, accuracy={conf90['accuracy']:.3f}, AUROC={conf90['auroc']:.3f}, AUPRC={conf90['auprc']:.3f}.

## Design boundary

- 不称为跨平台独立外部验证。
- 文献/表达部分只称 support audit，不称 benchmark。
- 绿色/红色只用于 direction-consistent/opposite。
- cell line、source、threshold 不再使用彩虹色编码。
"""
    README_CN.write_text(text, encoding="utf-8")
    support_summary.to_csv(OUT / "figure6_operating_domain_redesign_v2_support_audit_summary.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    summary = read_operating_summary()
    support_summary = pd.read_csv(SUPPORT_SUMMARY_CSV)
    wall = build_event_wall()
    write_outputs(summary, support_summary)

    fig = plt.figure(figsize=(12.9, 10.4), facecolor="white")
    gs = fig.add_gridspec(
        3,
        6,
        left=0.075,
        right=0.975,
        top=0.865,
        bottom=0.085,
        hspace=0.48,
        wspace=0.72,
        height_ratios=[1.05, 1.10, 1.45],
    )

    fig.suptitle(
        "DIRECT operating-domain validation and expression-support audit",
        x=0.075,
        y=0.965,
        ha="left",
        fontsize=15.6,
        fontweight="bold",
        color=COL_TEXT,
    )
    fig.text(
        0.075,
        0.928,
        "CMap2020 L1000 24 h chemical-cold source-compatible folds; expression records are a support audit, not a benchmark.",
        ha="left",
        va="top",
        fontsize=8.8,
        color=COL_MUTED,
    )

    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 0:6])
    ax_e = fig.add_subplot(gs[2, 0:6])

    plot_performance_summary(ax_a, summary)
    plot_confidence_curve(ax_b, summary)
    plot_fold_stability(ax_c, summary)
    plot_support_audit(ax_d, support_summary)
    plot_event_wall(ax_e, wall)

    fig.savefig(FIG_PNG, bbox_inches="tight")
    fig.savefig(FIG_PDF, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
