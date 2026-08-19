#!/usr/bin/env python3
"""Draw Figure 6 v4 from the frozen 90-event literature concordance set."""
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
FOLDER = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_literature_concordance"
INPUT = FOLDER / "outputs/scored_events_candidate_90_global_extra_strict_plus_down_supp_exploratory.csv"
FIG_DIR = FOLDER / "figures"
DRAFT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/manuscript_initial_draft_figures"
OUT_BASENAME = "figure6_literature_concordance_v4"


PAL = {
    "ink": "#1A1A1A",
    "muted": "#6A6A6A",
    "line": "#D6D6D6",
    "line_dark": "#9B9B9B",
    "pale": "#F4F4F2",
    "pale2": "#EDECEA",
    "gray": "#595959",
    "orange": "#D94A1F",
    "orange_dark": "#A73518",
    "blue": "#0B6FAE",
    "blue_dark": "#064E7E",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT, dtype=str).fillna("")
    df["match_i"] = pd.to_numeric(df["match"], errors="coerce").fillna(0).astype(int)
    df["conf"] = pd.to_numeric(df["direct_confidence"], errors="coerce")
    return df


def summarize(df: pd.DataFrame, label: str, mask: pd.Series) -> dict[str, float | int | str]:
    sub = df.loc[mask].copy()
    n = len(sub)
    hits = int(sub["match_i"].sum())
    lo, hi = wilson_ci(hits, n)
    return {
        "label": label,
        "n": n,
        "hits": hits,
        "rate": hits / n,
        "lo": lo,
        "hi": hi,
    }


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%"


def add_panel_label(fig: plt.Figure, x: float, y: float, label: str) -> None:
    fig.text(x, y, label, fontsize=12, fontweight="bold", ha="left", va="top", color=PAL["ink"])


def draw_flow_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    *,
    fontsize: float = 7.8,
) -> None:
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.016,rounding_size=0.015",
        linewidth=0.85,
        edgecolor=PAL["ink"],
        facecolor="#FBFBFA",
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.18,
        color=PAL["ink"],
    )


def draw_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=0.85,
            color=PAL["ink"],
            shrinkA=4,
            shrinkB=4,
        )
    )


def draw_mini_bar(
    ax: plt.Axes,
    x: float,
    y: float,
    label: str,
    value: int,
    max_value: int,
    *,
    width: float = 0.15,
    color: str = PAL["gray"],
    label_w: float = 0.12,
) -> None:
    ax.text(x, y + 0.018, label, fontsize=7.5, ha="left", va="center", color=PAL["ink"])
    bar_x = x + label_w
    bar_w = width * value / max_value
    ax.add_patch(Rectangle((bar_x, y), bar_w, 0.034, facecolor=color, edgecolor="none"))
    ax.text(bar_x + bar_w + 0.008, y + 0.017, f"{value}", fontsize=7.5, ha="left", va="center", color=PAL["ink"])


def draw_panel_a(fig: plt.Figure, df: pd.DataFrame) -> None:
    add_panel_label(fig, 0.028, 0.872, "a")
    fig.text(
        0.068,
        0.865,
        "Evidence-filtered literature mRNA direction events",
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
        color=PAL["ink"],
    )
    ax = fig.add_axes([0.050, 0.535, 0.470, 0.310])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_flow_box(ax, (0.01, 0.61), (0.215, 0.245), "Local CTD/PubMed\nexact-cell candidates\n+ manual review\nfragments")
    draw_flow_box(
        ax,
        (0.325, 0.58),
        (0.285, 0.305),
        "Strict evidence criteria\nexact cell line\nsingle compound\nmRNA-level gene-specific up/down\nvalid structure\npredictable gene",
        fontsize=7.2,
    )
    draw_flow_box(ax, (0.730, 0.61), (0.245, 0.245), "High-confidence\nexploratory\nconcordance set")
    draw_arrow(ax, (0.232, 0.735), (0.322, 0.735))
    draw_arrow(ax, (0.616, 0.735), (0.728, 0.735))
    ax.text(
        0.50,
        0.515,
        "Exclude multi-cell or multi-compound ambiguity, protein-only or mixed readouts,\ncondition models, and unclear structure mapping.",
        ha="center",
        va="top",
        fontsize=7.2,
        color=PAL["muted"],
        linespacing=1.15,
    )

    n = len(df)
    pmids = df["pmid"].nunique()
    directions = df["lit_direction"].value_counts().to_dict()
    cells = df["cell_line"].value_counts().reindex(["A375", "A549", "HT29", "MCF7"]).fillna(0).astype(int)
    compound_status = df["compound_in_training"].value_counts().to_dict()

    ax.text(0.01, 0.340, "Set composition", fontsize=8.6, fontweight="bold", ha="left", color=PAL["ink"])
    ax.text(0.01, 0.255, f"Total: {n} events", fontsize=7.8, fontweight="bold", ha="left", color=PAL["ink"])
    ax.add_patch(Rectangle((0.01, 0.178), 0.205, 0.038, facecolor=PAL["gray"], edgecolor="none"))
    ax.text(0.225, 0.197, f"{n}", fontsize=7.6, va="center", color=PAL["ink"])
    ax.text(0.01, 0.095, f"Sources: {pmids} PMIDs", fontsize=7.8, ha="left", color=PAL["ink"])
    ax.add_patch(Rectangle((0.01, 0.020), 0.145, 0.038, facecolor=PAL["gray"], edgecolor="none"))
    ax.text(0.165, 0.039, f"{pmids}", fontsize=7.6, va="center", color=PAL["ink"])

    for x in [0.270, 0.500, 0.705]:
        ax.plot([x, x], [0.015, 0.295], color=PAL["line"], lw=0.8)

    ax.text(0.310, 0.255, "Direction", fontsize=8.0, fontweight="bold", color=PAL["ink"])
    draw_mini_bar(ax, 0.310, 0.170, "Up", int(directions.get("up", 0)), n, color=PAL["orange"], width=0.100, label_w=0.090)
    draw_mini_bar(ax, 0.310, 0.075, "Down", int(directions.get("down", 0)), n, color=PAL["blue"], width=0.100, label_w=0.090)

    ax.text(0.535, 0.255, "Cell lines", fontsize=8.0, fontweight="bold", color=PAL["ink"])
    for cell, y in zip(["A375", "A549", "HT29", "MCF7"], [0.192, 0.132, 0.072, 0.012]):
        draw_mini_bar(ax, 0.535, y, cell, int(cells.get(cell, 0)), n, color=PAL["gray"], width=0.085, label_w=0.075)

    ax.text(0.740, 0.255, "Compound status", fontsize=8.0, fontweight="bold", color=PAL["ink"])
    draw_mini_bar(ax, 0.740, 0.170, "Unseen", int(compound_status.get("N", 0)), n, color=PAL["gray"], width=0.140, label_w=0.112)
    draw_mini_bar(
        ax,
        0.740,
        0.075,
        "Training-overlap",
        int(compound_status.get("Y", 0)),
        n,
        color=PAL["gray"],
        width=0.140,
        label_w=0.170,
    )


def draw_panel_b(fig: plt.Figure, df: pd.DataFrame) -> None:
    add_panel_label(fig, 0.548, 0.872, "b")
    fig.text(
        0.585,
        0.865,
        "Direction-level agreement between literature and DIRECT",
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
        color=PAL["ink"],
    )
    ax = fig.add_axes([0.570, 0.535, 0.395, 0.315])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ct = pd.crosstab(df["lit_direction"], df["direct_pred_direction"])
    up_up = int(ct.loc["up", "up"])
    up_down = int(ct.loc["up", "down"])
    down_up = int(ct.loc["down", "up"])
    down_down = int(ct.loc["down", "down"])
    n_up = up_up + up_down
    n_down = down_up + down_down
    n = len(df)
    hits = up_up + down_down

    ax.text(0.48, 0.940, "DIRECT prediction", fontsize=8.7, fontweight="bold", ha="center", va="center", color=PAL["ink"])
    ax.text(0.355, 0.840, "DIRECT up", fontsize=7.8, ha="center", va="center", color=PAL["ink"])
    ax.text(0.585, 0.840, "DIRECT down", fontsize=7.8, ha="center", va="center", color=PAL["ink"])
    ax.text(0.158, 0.620, f"Literature up\n(n = {n_up})", fontsize=7.8, ha="right", va="center", color=PAL["ink"], linespacing=1.15)
    ax.text(0.158, 0.322, f"Literature down\n(n = {n_down})", fontsize=7.8, ha="right", va="center", color=PAL["ink"], linespacing=1.15)

    x0, y0, w, h = 0.225, 0.095, 0.470, 0.650
    cw, ch = w / 2, h / 2
    cells = [
        (x0, y0 + ch, PAL["orange"], up_up, "match", "white"),
        (x0 + cw, y0 + ch, PAL["pale2"], up_down, "mismatch", PAL["ink"]),
        (x0, y0, PAL["pale2"], down_up, "mismatch", PAL["ink"]),
        (x0 + cw, y0, PAL["blue"], down_down, "match", "white"),
    ]
    for x, y, color, value, label, tcolor in cells:
        ax.add_patch(Rectangle((x, y), cw, ch, facecolor=color, edgecolor="white", lw=1.0))
        ax.text(x + cw / 2, y + ch / 2 + 0.045, f"{value}", fontsize=15, fontweight="bold", ha="center", va="center", color=tcolor)
        ax.text(x + cw / 2, y + ch / 2 - 0.058, f"({label})", fontsize=7.8, ha="center", va="center", color=tcolor)
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor=PAL["line"], lw=0.85))

    ax.plot([0.752, 0.752], [0.105, 0.745], color=PAL["line_dark"], lw=0.85)
    metric_x = 0.805
    metric_y = [0.660, 0.440, 0.222]
    metric_text = [
        ("Overall", f"{hits}/{n} = {pct(hits, n)}"),
        ("Up concordance", f"{up_up}/{n_up} = {pct(up_up, n_up)}"),
        ("Down concordance", f"{down_down}/{n_down} = {pct(down_down, n_down)}"),
    ]
    for (title, value), y in zip(metric_text, metric_y):
        ax.text(metric_x, y, title, fontsize=8.0, fontweight="bold", ha="left", va="top", color=PAL["ink"])
        ax.text(metric_x, y - 0.075, value, fontsize=8.0, ha="left", va="top", color=PAL["ink"])


def forest_rows(df: pd.DataFrame) -> list[dict[str, float | int | str]]:
    rows = [
        summarize(df, "Overall", df.index == df.index),
        summarize(df, "Up events", df["lit_direction"].eq("up")),
        summarize(df, "Down events", df["lit_direction"].eq("down")),
    ]
    for cell in ["A375", "A549", "HT29", "MCF7"]:
        rows.append(summarize(df, cell, df["cell_line"].eq(cell)))
    return rows


def draw_panel_c(fig: plt.Figure, df: pd.DataFrame) -> None:
    add_panel_label(fig, 0.028, 0.485, "c")
    fig.text(
        0.068,
        0.478,
        "Concordance estimates across directions and cell lines",
        fontsize=11,
        fontweight="bold",
        ha="left",
        va="top",
        color=PAL["ink"],
    )

    rows = forest_rows(df)
    y = np.array([6.5, 5.7, 4.9, 3.55, 2.75, 1.95, 1.15])
    row_colors = [PAL["gray"], PAL["orange"], PAL["blue"], PAL["gray"], PAL["gray"], PAL["gray"], PAL["gray"]]

    ax_l = fig.add_axes([0.050, 0.135, 0.185, 0.305])
    ax = fig.add_axes([0.250, 0.135, 0.555, 0.305])
    ax_r = fig.add_axes([0.820, 0.135, 0.145, 0.305])

    for table_ax in [ax_l, ax_r]:
        table_ax.set_xlim(0, 1)
        table_ax.set_ylim(0.45, 7.05)
        table_ax.axis("off")

    ax_l.text(0.00, 6.95, "Group", fontsize=7.9, ha="left", va="bottom", color=PAL["ink"])
    ax_l.text(0.64, 6.95, "n/N", fontsize=7.9, ha="left", va="bottom", color=PAL["ink"])
    ax_r.text(0.00, 6.95, "Concordance % (95% CI)", fontsize=7.9, ha="left", va="bottom", color=PAL["ink"])

    for separator_y in [4.45]:
        ax_l.hlines(separator_y, 0, 1, color=PAL["line"], lw=0.8)
        ax.hlines(separator_y, 35, 100, color=PAL["line"], lw=0.8)
        ax_r.hlines(separator_y, 0, 1, color=PAL["line"], lw=0.8)

    ax.set_xlim(35, 100)
    ax.set_ylim(0.45, 7.05)
    ax.axvline(50, color=PAL["line_dark"], lw=0.85, ls=(0, (4, 3)), zorder=1)
    ax.text(50, 6.95, "random direction (50%)", fontsize=7.3, color=PAL["muted"], ha="center", va="bottom")
    ax.set_yticks([])
    ax.set_xlabel("Concordance (%)", fontsize=8.8, labelpad=8, color=PAL["ink"])
    ax.set_xticks([35, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xticklabels([f"{v}%" for v in [35, 40, 50, 60, 70, 80, 90, 100]], fontsize=7.8)
    ax.tick_params(axis="x", length=3.5, width=0.8, pad=5, colors=PAL["ink"])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.85)

    for i, (row, yy, color) in enumerate(zip(rows, y, row_colors)):
        rate = 100 * float(row["rate"])
        lo = 100 * float(row["lo"])
        hi = 100 * float(row["hi"])
        is_key = i in [0, 1, 2]
        ax.errorbar(
            rate,
            yy,
            xerr=[[rate - lo], [hi - rate]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.05 if is_key else 0.95,
            capsize=3.0,
            capthick=0.9,
            markersize=5.3 if is_key else 4.8,
            zorder=3,
        )
        label_color = color if i in [1, 2] else PAL["ink"]
        weight = "bold" if is_key else "normal"
        ax_l.text(0.00, yy, str(row["label"]), fontsize=8.2, ha="left", va="center", color=label_color, fontweight=weight)
        ax_l.text(0.64, yy, f"{int(row['hits'])}/{int(row['n'])}", fontsize=8.2, ha="left", va="center", color=label_color if i in [1, 2] else PAL["ink"])
        ax_r.text(
            0.00,
            yy,
            f"{rate:.1f}% ({lo:.1f}-{hi:.1f})",
            fontsize=8.2,
            ha="left",
            va="center",
            color=label_color if i in [1, 2] else PAL["ink"],
        )


def write_source_data(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    event_cols = [
        "event_id",
        "cell_line",
        "pmid",
        "compound_name",
        "gene_symbol",
        "readout_type",
        "lit_direction",
        "direct_pred_direction",
        "direct_confidence",
        "match",
        "compound_in_training",
        "fig_table_ref",
    ]
    df[event_cols].to_csv(FIG_DIR / f"{OUT_BASENAME}_source_data.csv", index=False)

    rows = forest_rows(df)
    summary = pd.DataFrame(
        {
            "label": [r["label"] for r in rows],
            "n": [r["n"] for r in rows],
            "hits": [r["hits"] for r in rows],
            "rate_pct": [round(100 * float(r["rate"]), 1) for r in rows],
            "ci95_low_pct": [round(100 * float(r["lo"]), 1) for r in rows],
            "ci95_high_pct": [round(100 * float(r["hi"]), 1) for r in rows],
        }
    )
    summary.to_csv(FIG_DIR / f"{OUT_BASENAME}_summary_source_data.csv", index=False)


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "figure.dpi": 150,
        }
    )

    df = load_data()
    write_source_data(df)

    fig = plt.figure(figsize=(11.1, 7.85), facecolor="white")
    fig.text(
        0.5,
        0.965,
        "Figure 6. Exploratory literature-concordance analysis of DIRECT-predicted response directions",
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="top",
        color=PAL["ink"],
    )
    draw_panel_a(fig, df)
    draw_panel_b(fig, df)
    draw_panel_c(fig, df)
    fig.text(
        0.5,
        0.040,
        "High-confidence, evidence-filtered exploratory concordance set; intended as an external biological consistency check rather than an exhaustive benchmark.",
        fontsize=8.8,
        color=PAL["muted"],
        ha="center",
        va="center",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    for out_dir in [FIG_DIR, DRAFT_DIR]:
        stem = out_dir / OUT_BASENAME
        fig.savefig(f"{stem}.png", dpi=300)
        fig.savefig(f"{stem}.svg")
        fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    print(f"wrote {FIG_DIR / (OUT_BASENAME + '.png')}")
    print(f"wrote {DRAFT_DIR / (OUT_BASENAME + '.png')}")


if __name__ == "__main__":
    main()
