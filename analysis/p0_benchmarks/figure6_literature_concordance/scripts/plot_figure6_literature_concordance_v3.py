#!/usr/bin/env python3
"""Draw Figure 6 from the evidence-filtered external literature set.

The figure is computed directly from the 90-event scored table. It recreates
the provided GPT mock-up as a reproducible Matplotlib figure.
"""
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
OUT_BASENAME = "figure6_literature_concordance_v3"


COL = {
    "black": "#111111",
    "gray": "#5b5b5b",
    "light": "#eeeeee",
    "mid": "#bdbdbd",
    "orange": "#d84315",
    "blue": "#0067b1",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def fmt_pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT, dtype=str).fillna("")
    df["match_i"] = pd.to_numeric(df["match"], errors="coerce").fillna(0).astype(int)
    df["conf"] = pd.to_numeric(df["direct_confidence"], errors="coerce")
    return df


def summarize(df: pd.DataFrame, label: str, mask: pd.Series) -> dict:
    sub = df[mask].copy()
    n = len(sub)
    k = int(sub["match_i"].sum())
    lo, hi = wilson_ci(k, n)
    return {
        "label": label,
        "n": n,
        "hits": k,
        "rate": k / n,
        "lo": lo,
        "hi": hi,
    }


def add_panel_label(fig, x, y, label):
    fig.text(x, y, label, fontsize=15, fontweight="bold", ha="left", va="top")


def box(ax, xy, wh, text, fontsize=8.6):
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.018,rounding_size=0.015",
        linewidth=0.8,
        edgecolor=COL["black"],
        facecolor="#fbfbfb",
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.25,
    )


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=0.9,
            color=COL["black"],
            shrinkA=4,
            shrinkB=4,
        )
    )


def mini_bar(ax, x, y, width, label, value, color=COL["gray"], max_value=90):
    ax.text(x, y + 0.018, label, fontsize=8, ha="left", va="center")
    ax.add_patch(Rectangle((x + 0.13, y), width * value / max_value, 0.035, color=color, lw=0))
    ax.text(x + 0.13 + width * value / max_value + 0.008, y + 0.017, f"{value}", fontsize=8, ha="left", va="center")


def draw_panel_a(fig, df: pd.DataFrame):
    ax = fig.add_axes([0.055, 0.56, 0.47, 0.34])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    add_panel_label(fig, 0.02, 0.875, "a")
    ax.text(0.0, 1.02, "Evidence-filtered literature mRNA direction events", fontsize=12, fontweight="bold", ha="left")

    box(ax, (0.02, 0.63), (0.22, 0.24), "Local CTD/PubMed\nexact-cell candidates\n+ manual review\nfragments")
    box(
        ax,
        (0.34, 0.60),
        (0.28, 0.30),
        "Strict evidence criteria\nexact cell line\nsingle compound\nmRNA-level gene-specific up/down\nvalid structure\npredictable gene",
        fontsize=8.0,
    )
    box(ax, (0.72, 0.63), (0.25, 0.24), "High-confidence exploratory\nconcordance set")
    arrow(ax, (0.25, 0.75), (0.33, 0.75))
    arrow(ax, (0.63, 0.75), (0.72, 0.75))
    ax.text(
        0.50,
        0.54,
        "Exclude multi-cell or multi-compound ambiguity, protein-only\nor mixed readouts, condition models, and unclear structure mapping.",
        ha="center",
        va="top",
        fontsize=7.6,
        color="#6d6d6d",
    )

    n = len(df)
    pmids = df["pmid"].nunique()
    directions = df["lit_direction"].value_counts().to_dict()
    cells = df["cell_line"].value_counts().reindex(["A375", "A549", "HT29", "MCF7"]).to_dict()
    comp_status = df["compound_in_training"].value_counts().to_dict()

    ax.text(0.02, 0.35, "Set composition", fontsize=9.3, fontweight="bold", ha="left")
    ax.text(0.02, 0.27, f"Total: {n} events", fontsize=8.4, fontweight="bold", ha="left")
    ax.add_patch(Rectangle((0.02, 0.18), 0.17, 0.04, color=COL["gray"]))
    ax.text(0.20, 0.20, f"{n}", fontsize=8, va="center")
    ax.text(0.02, 0.09, f"Sources: {pmids} PMIDs", fontsize=8, ha="left")
    ax.add_patch(Rectangle((0.02, 0.015), 0.115, 0.04, color=COL["gray"]))
    ax.text(0.145, 0.035, f"{pmids}", fontsize=8, va="center")

    for x in [0.255, 0.50, 0.715]:
        ax.plot([x, x], [0.01, 0.31], color="#c7c7c7", lw=0.8)

    ax.text(0.29, 0.27, "Direction", fontsize=8.4, fontweight="bold")
    mini_bar(ax, 0.29, 0.18, 0.09, "Up", directions.get("up", 0), COL["orange"], max_value=n)
    mini_bar(ax, 0.29, 0.085, 0.09, "Down", directions.get("down", 0), COL["blue"], max_value=n)

    ax.text(0.535, 0.27, "Cell lines", fontsize=8.4, fontweight="bold")
    yy = 0.20
    for cell in ["A375", "A549", "HT29", "MCF7"]:
        mini_bar(ax, 0.535, yy, 0.085, cell, int(cells.get(cell, 0)), COL["gray"], max_value=n)
        yy -= 0.06

    ax.text(0.745, 0.27, "Compound status", fontsize=8.4, fontweight="bold")
    mini_bar(ax, 0.745, 0.18, 0.12, "Unseen", int(comp_status.get("N", 0)), COL["gray"], max_value=n)
    mini_bar(ax, 0.745, 0.085, 0.12, "Training-overlap", int(comp_status.get("Y", 0)), COL["gray"], max_value=n)


def draw_panel_b(fig, df: pd.DataFrame):
    ax = fig.add_axes([0.58, 0.54, 0.36, 0.34])
    ax.axis("off")
    add_panel_label(fig, 0.535, 0.875, "b")
    fig.text(0.565, 0.86, "Direction-level agreement between literature and DIRECT", fontsize=12, fontweight="bold")

    ct = pd.crosstab(df["lit_direction"], df["direct_pred_direction"])
    up_up = int(ct.loc["up", "up"])
    up_down = int(ct.loc["up", "down"])
    down_up = int(ct.loc["down", "up"])
    down_down = int(ct.loc["down", "down"])
    n_up = up_up + up_down
    n_down = down_up + down_down
    n = len(df)
    hits = up_up + down_down

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.49, 0.89, "DIRECT prediction", fontsize=9.2, fontweight="bold", ha="center")
    ax.text(0.34, 0.805, "DIRECT up", fontsize=8.2, ha="center")
    ax.text(0.61, 0.805, "DIRECT down", fontsize=8.2, ha="center")
    ax.text(0.06, 0.60, f"Literature up\n(n = {n_up})", fontsize=8.5, ha="right", va="center")
    ax.text(0.06, 0.30, f"Literature down\n(n = {n_down})", fontsize=8.5, ha="right", va="center")
    ax.text(-0.10, 0.45, "Literature direction", rotation=90, fontsize=9.2, ha="center", va="center")

    x0, y0, w, h = 0.17, 0.14, 0.54, 0.60
    cell_w, cell_h = w / 2, h / 2
    cells = [
        (x0, y0 + cell_h, COL["orange"], f"{up_up}\n(match)", "white"),
        (x0 + cell_w, y0 + cell_h, "#eeeeee", f"{up_down}\n(mismatch)", COL["black"]),
        (x0, y0, "#eeeeee", f"{down_up}\n(mismatch)", COL["black"]),
        (x0 + cell_w, y0, COL["blue"], f"{down_down}\n(match)", "white"),
    ]
    for x, y, color, text, tcol in cells:
        ax.add_patch(Rectangle((x, y), cell_w, cell_h, facecolor=color, edgecolor="white", lw=0.8))
        first, second = text.split("\n")
        ax.text(x + cell_w / 2, y + cell_h / 2 + 0.035, first, fontsize=15, fontweight="bold", ha="center", va="center", color=tcol)
        ax.text(x + cell_w / 2, y + cell_h / 2 - 0.055, second, fontsize=8.5, ha="center", va="center", color=tcol)
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor="#d0d0d0", lw=0.8))
    ax.plot([0.765, 0.765], [0.13, 0.77], color="#7a7a7a", lw=0.8)
    ax.text(0.82, 0.66, f"Overall:\n{hits}/{n} = {fmt_pct(hits, n)}", fontsize=9.0, ha="left", va="top")
    ax.text(0.82, 0.45, f"Up concordance:\n{up_up}/{n_up} = {fmt_pct(up_up, n_up)}", fontsize=9.0, ha="left", va="top")
    ax.text(0.82, 0.25, f"Down concordance:\n{down_down}/{n_down} = {fmt_pct(down_down, n_down)}", fontsize=9.0, ha="left", va="top")


def draw_panel_c(fig, df: pd.DataFrame):
    add_panel_label(fig, 0.02, 0.485, "c")
    fig.text(0.06, 0.472, "Concordance estimates across directions and cell lines", fontsize=12, fontweight="bold")
    ax = fig.add_axes([0.13, 0.13, 0.68, 0.32])

    rows = [
        summarize(df, "Overall", df.index == df.index),
        summarize(df, "Up events", df["lit_direction"].eq("up")),
        summarize(df, "Down events", df["lit_direction"].eq("down")),
    ]
    for cell in ["A375", "A549", "HT29", "MCF7"]:
        rows.append(summarize(df, cell, df["cell_line"].eq(cell)))

    y = np.array([6.5, 5.7, 4.9, 3.6, 2.8, 2.0, 1.2])
    colors = [COL["gray"], COL["orange"], COL["blue"], COL["gray"], COL["gray"], COL["gray"], COL["gray"]]
    labels = [r["label"] for r in rows]

    ax.set_xlim(35, 100)
    ax.set_ylim(0.4, 7.1)
    ax.axvline(50, color="#9a9a9a", lw=0.8, ls=(0, (4, 3)))
    ax.text(50, 7.0, "random direction (50%)", fontsize=7.8, color="#777777", ha="center", va="bottom")
    ax.hlines(4.45, 35, 100, color="#d1d1d1", lw=0.8)
    ax.set_yticks([])
    ax.set_xlabel("Concordance (%)", fontsize=9.5, labelpad=8)
    ax.set_xticks([35, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xticklabels([f"{v}%" for v in [35, 40, 50, 60, 70, 80, 90, 100]], fontsize=8)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(axis="x", length=4, width=0.8, pad=6)

    # left table headers
    ax.text(-0.16, 1.03, "Group", transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")
    ax.text(0.035, 1.03, "n/N", transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")
    ax.text(1.02, 1.03, "Concordance % (95% CI)", transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")

    for i, (r, yy, c, lab) in enumerate(zip(rows, y, colors, labels)):
        pct = 100 * r["rate"]
        lo = 100 * r["lo"]
        hi = 100 * r["hi"]
        ax.errorbar(
            pct,
            yy,
            xerr=[[pct - lo], [hi - pct]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=1.0,
            capsize=3.0,
            markersize=5.2,
            zorder=3,
        )
        fontweight = "bold" if i == 0 else "bold" if i in [1, 2] else "normal"
        ax.text(-0.16, yy, lab, transform=ax.get_yaxis_transform(), fontsize=8.8, color=c if i in [1, 2] else COL["black"], ha="left", va="center", fontweight=fontweight)
        ax.text(0.035, yy, f"{r['hits']}/{r['n']}", transform=ax.get_yaxis_transform(), fontsize=8.8, color=c if i in [1, 2] else COL["black"], ha="left", va="center")
        ax.text(1.02, yy, f"{pct:.1f}% ({lo:.1f}-{hi:.1f})", transform=ax.get_yaxis_transform(), fontsize=8.8, color=c if i in [1, 2] else COL["black"], ha="left", va="center")


def write_source_data(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{OUT_BASENAME}_source_data.csv"
    cols = [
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
    df[cols].to_csv(out, index=False)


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
        }
    )
    df = load_data()
    write_source_data(df)

    fig = plt.figure(figsize=(14.91, 10.55), facecolor="white")
    fig.text(
        0.5,
        0.962,
        "Figure 6. Exploratory literature-concordance analysis of DIRECT-predicted response directions",
        fontsize=17,
        fontweight="bold",
        ha="center",
        va="top",
    )
    draw_panel_a(fig, df)
    draw_panel_b(fig, df)
    draw_panel_c(fig, df)
    fig.text(
        0.5,
        0.035,
        "High-confidence, evidence-filtered exploratory concordance set; intended as an external biological consistency check rather than an exhaustive benchmark.",
        fontsize=9.0,
        color="#666666",
        ha="center",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)
    for out_dir in [FIG_DIR, DRAFT_DIR]:
        stem = out_dir / OUT_BASENAME
        fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{stem}.svg", bbox_inches="tight")
        fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG_DIR / (OUT_BASENAME + '.png')}")
    print(f"wrote {DRAFT_DIR / (OUT_BASENAME + '.png')}")


if __name__ == "__main__":
    main()
