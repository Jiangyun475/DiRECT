#!/usr/bin/env python3
"""Audit transcript selected-vs-random masking controls.

This is a table/figure audit only. It does not re-run the model. The goal is to
quantify how often the existing matched-random transcript window overlaps the
model-selected transcript window, so the Figure 4 faithfulness claim can state
the control boundary precisely.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG = ROOT / ".mplconfig"
MPL_CONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib.pyplot as plt


SOURCE = ROOT / "gene_fragment_external_validation/outputs/events_all_qc_universe.csv"
OUT_DIR = ROOT / "figures" / "figure4_faithfulness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUT = OUT_DIR / "table12_transcript_random_control_overlap_audit.csv"
MD_OUT = OUT_DIR / "table12_transcript_random_control_overlap_audit.md"
JSON_OUT = OUT_DIR / "table12_transcript_random_control_overlap_audit_summary.json"
FIG_PNG = OUT_DIR / "figS_transcript_random_control_overlap_audit.png"
FIG_PDF = OUT_DIR / "figS_transcript_random_control_overlap_audit.pdf"

COLORS = {
    "ink": "#1E2633",
    "muted": "#667085",
    "grid": "#E5E9EF",
    "transcript": "#74834B",
    "random": "#AEB8C2",
    "risk": "#B8734D",
    "paper": "#FFFFFF",
}

CELLS = ["A375", "A549", "HT29", "MCF7"]
USECOLS = [
    "cell",
    "fold",
    "gene_selected_abs_drop",
    "gene_random_abs_drop",
    "selected_gene_start",
    "selected_gene_end",
    "random_gene_start",
    "random_gene_end",
    "correct_bool",
    "high_faithfulness",
    "correct_high_faithfulness",
]


def overlap_fraction(df: pd.DataFrame) -> pd.Series:
    selected_len = (df["selected_gene_end"] - df["selected_gene_start"]).clip(lower=1)
    overlap = (
        pd.concat([df["selected_gene_end"], df["random_gene_end"]], axis=1).min(axis=1)
        - pd.concat([df["selected_gene_start"], df["random_gene_start"]], axis=1).max(axis=1)
    ).clip(lower=0)
    return overlap / selected_len


def summarize(df: pd.DataFrame, scope: str) -> dict[str, float | int | str]:
    ov = overlap_fraction(df)
    margin = df["gene_selected_abs_drop"] - df["gene_random_abs_drop"]
    return {
        "scope": scope,
        "n_events": int(len(df)),
        "exact_same": int((ov >= 0.999999).sum()),
        "exact_same_frac": float((ov >= 0.999999).mean()),
        "overlap_gt0": int((ov > 0).sum()),
        "overlap_gt0_frac": float((ov > 0).mean()),
        "overlap_gt25_frac": float((ov > 0.25).mean()),
        "overlap_gt50_frac": float((ov > 0.50).mean()),
        "overlap_gt75_frac": float((ov > 0.75).mean()),
        "mean_overlap_frac": float(ov.mean()),
        "median_overlap_frac": float(ov.median()),
        "selected_logit_drop": float(df["gene_selected_abs_drop"].mean()),
        "random_logit_drop": float(df["gene_random_abs_drop"].mean()),
        "selected_minus_random": float(margin.mean()),
        "selected_gt_random_frac": float((margin > 0).mean()),
    }


def build_summaries(df: pd.DataFrame) -> pd.DataFrame:
    rows = [summarize(df, "all_events")]
    for cell in CELLS:
        rows.append(summarize(df[df["cell"].eq(cell)], cell))
    filters = [
        ("correct_events", df["correct_bool"].astype(bool)),
        ("high_faithfulness", df["high_faithfulness"].astype(bool)),
        ("correct_high_faithfulness", df["correct_high_faithfulness"].astype(bool)),
    ]
    for label, mask in filters:
        sub = df[mask].copy()
        if not sub.empty:
            rows.append(summarize(sub, label))
    ov = overlap_fraction(df)
    bins = [
        ("overlap_0", ov.eq(0)),
        ("overlap_0_to_25", ov.gt(0) & ov.le(0.25)),
        ("overlap_25_to_50", ov.gt(0.25) & ov.le(0.50)),
        ("overlap_50_to_75", ov.gt(0.50) & ov.le(0.75)),
        ("overlap_75_to_100", ov.gt(0.75) & ov.lt(0.999999)),
        ("exact_same", ov.ge(0.999999)),
    ]
    for label, mask in bins:
        sub = df[mask].copy()
        if not sub.empty:
            rows.append(summarize(sub, label))
    return pd.DataFrame(rows)


def write_markdown(summary: pd.DataFrame) -> None:
    cols = [
        "scope",
        "n_events",
        "exact_same_frac",
        "overlap_gt0_frac",
        "overlap_gt50_frac",
        "mean_overlap_frac",
        "selected_logit_drop",
        "random_logit_drop",
        "selected_minus_random",
        "selected_gt_random_frac",
    ]
    lines = [
        "# Table 12. Transcript random-control overlap audit",
        "",
        "This audit quantifies overlap between model-selected transcript windows and the existing same-length random transcript windows used in Figure 4.",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |",
    ]
    for _, row in summary[cols].iterrows():
        values = [str(row["scope"]), str(int(row["n_events"]))]
        values.extend(f"{float(row[col]):.6f}" for col in cols[2:])
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Exact selected-random self-match is rare for transcript windows, unlike the original fragment random control.",
            "- Partial overlap is common because windows are long relative to the 2-kb model-visible transcript input.",
            "- Overlap makes the existing random control conservative for selected-vs-random masking because the random mask can remove part of the selected signal.",
            "- A stricter overlap-excluded transcript logit-drop rerun is a useful sensitivity analysis, but the current audit does not change the Figure 4 necessity claim.",
            "",
            f"Source: `{SOURCE}`",
        ]
    )
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(summary: pd.DataFrame, df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    ov = overlap_fraction(df)
    margin = df["gene_selected_abs_drop"] - df["gene_random_abs_drop"]
    bins = np.array([0, 0.25, 0.50, 0.75, 0.999999, 1.000001])
    labels = ["0-0.25", "0.25-0.50", "0.50-0.75", "0.75-<1", "exact"]
    binned = pd.cut(ov, bins=bins, labels=labels, include_lowest=True)
    by_bin = pd.DataFrame({"bin": binned, "margin": margin}).groupby("bin", observed=True).agg(
        n=("margin", "size"),
        mean_margin=("margin", "mean"),
    )

    fig = plt.figure(figsize=(7.0, 3.9), facecolor="white")
    gs = fig.add_gridspec(1, 3, left=0.10, right=0.985, top=0.80, bottom=0.24, wspace=0.45)
    fig.suptitle(
        "Transcript random-control overlap audit",
        x=0.10,
        y=0.93,
        ha="left",
        fontsize=10.0,
        fontweight="bold",
        color=COLORS["ink"],
    )

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.hist(ov, bins=np.linspace(0, 1, 21), color=COLORS["transcript"], alpha=0.82, edgecolor="white")
    ax0.set_xlabel("Overlap fraction")
    ax0.set_ylabel("Events")
    ax0.set_title("A  Original random overlap", loc="left", fontsize=7.5, fontweight="bold")

    ax1 = fig.add_subplot(gs[0, 1])
    cell_rows = summary[summary["scope"].isin(CELLS)].set_index("scope").loc[CELLS]
    y = np.arange(len(CELLS))
    ax1.barh(y, cell_rows["overlap_gt50_frac"], color=COLORS["risk"], alpha=0.78)
    ax1.set_yticks(y)
    ax1.set_yticklabels(CELLS)
    ax1.set_xlim(0, 0.55)
    ax1.set_xlabel("Fraction overlap > 0.5")
    ax1.set_title("B  By cell line", loc="left", fontsize=7.5, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 2])
    x = np.arange(len(by_bin))
    ax2.bar(x, by_bin["mean_margin"], color=COLORS["transcript"], alpha=0.82)
    ax2.set_xticks(x)
    ax2.set_xticklabels(by_bin.index.astype(str), rotation=35, ha="right")
    ax2.set_ylabel("Selected - random logit drop")
    ax2.set_title("C  Margin by overlap", loc="left", fontsize=7.5, fontweight="bold")

    for ax in (ax0, ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#AEB8C2")
        ax.tick_params(colors=COLORS["muted"], width=0.6, length=2.5)
        ax.grid(axis="y", color=COLORS["grid"], lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    fig.text(
        0.10,
        0.075,
        "Exact self-match is rare; partial overlap is common and makes the original transcript random mask a conservative control.",
        fontsize=6.3,
        color=COLORS["muted"],
    )
    fig.savefig(FIG_PNG, dpi=450)
    fig.savefig(FIG_PDF)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(SOURCE, usecols=USECOLS)
    for col in ["correct_bool", "high_faithfulness", "correct_high_faithfulness"]:
        if df[col].dtype != bool:
            df[col] = df[col].astype(str).str.lower().eq("true")
    summary = build_summaries(df)
    summary.to_csv(CSV_OUT, index=False)
    write_markdown(summary)
    plot(summary, df)
    payload = {
        "source": str(SOURCE),
        "outputs": {
            "csv": str(CSV_OUT),
            "md": str(MD_OUT),
            "figure_png": str(FIG_PNG),
            "figure_pdf": str(FIG_PDF),
        },
        "rows": summary.to_dict(orient="records"),
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(CSV_OUT)
    print(MD_OUT)
    print(FIG_PNG)


if __name__ == "__main__":
    main()
