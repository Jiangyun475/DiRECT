#!/usr/bin/env python3
"""Draw a reduced archetype-based candidate for Figure 5.

This is the cleanest visual concept tested so far:
panel a maps all audited cases, while panels b-d expand only three archetypes
that carry the narrative: exact transcript-led, dual-handle hypothesis and
boundary failure. The complete six-case audit remains in Table 5.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG = ROOT / ".mplconfig"
MPL_CONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_figure5_nmi_case_audit_candidate import (
    CASE_SHORT,
    COLORS,
    Case,
    clean_axis,
    draw_code,
    draw_drop_pair,
    draw_window,
    load_cases,
    mol_image,
    panel_label,
)

OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_overview_clean(ax, cases: list[Case]) -> None:
    panel_label(ax, "a", "Audited cases in external-evidence and attribution space")
    clean_axis(ax)
    ax.set_xlim(-0.14, 2.85)
    ax.set_ylim(-0.16, 2.50)
    ax.set_xlabel("Transcript selectivity (selected/random)", fontsize=6.4, color=COLORS["muted"])
    ax.set_ylabel("Fragment selectivity (selected/random)", fontsize=6.4, color=COLORS["muted"])
    ticks = [0, 0.30103, 1, 2]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["1x", "2x", "10x", "100x"])
    ax.set_yticklabels(["1x", "2x", "10x", "100x"])
    ax.axvline(0.30103, color="#AAB5C1", lw=0.75, ls="--")
    ax.axhline(0.30103, color="#AAB5C1", lw=0.75, ls="--")
    ax.text(2.73, 2.32, "dual", fontsize=5.4, color=COLORS["pathway"], ha="right")
    ax.text(2.73, -0.05, "transcript-led", fontsize=5.4, color=COLORS["transcript"], ha="right", va="bottom")
    ax.text(-0.06, 2.32, "fragment-led", fontsize=5.4, color=COLORS["context"], ha="left")
    ax.text(-0.06, -0.05, "weak", fontsize=5.4, color=COLORS["boundary"], ha="left", va="bottom")
    for case in cases:
        draw_code(ax, case.transcript_log_ratio, case.fragment_log_ratio, case, size=105)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["exact"], markeredgecolor="white", markersize=4.8, label="exact"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["class"], markeredgecolor="white", markersize=4.8, label="class"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["pathway"], markeredgecolor="white", markersize=4.8, label="pathway"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["context"], markeredgecolor="white", markersize=4.8, label="context"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["boundary"], markersize=4.8, label="boundary"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=5.3, ncol=1, handletextpad=0.25)


def draw_case_strip(ax, case: Case, letter: str, subtitle: str) -> None:
    panel_label(ax, letter, f"{CASE_SHORT[case.code]}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0, 1], [0.93, 0.93], transform=ax.transAxes, color=case.color, lw=1.0)
    ax.text(
        0.0,
        0.84,
        f"{case.cell}; {case.direction}; logit {case.logit:.2f} | {subtitle}",
        transform=ax.transAxes,
        fontsize=5.7,
        color=COLORS["muted"],
        ha="left",
        va="top",
    )

    mol_ax = ax.inset_axes([0.00, 0.06, 0.24, 0.64])
    mol_ax.imshow(mol_image(case, size=(520, 330)))
    mol_ax.axis("off")
    mol_ax.text(0.5, -0.05, "selected fragment", transform=mol_ax.transAxes, fontsize=4.8, color=COLORS["fragment"], ha="center", va="top", style="italic")

    ax.text(0.30, 0.60, "Transcript", transform=ax.transAxes, fontsize=5.5, color=COLORS["muted"], ha="right", va="center")
    ax.text(0.30, 0.36, "Fragment", transform=ax.transAxes, fontsize=5.5, color=COLORS["muted"], ha="right", va="center")
    ax.text(0.43, 0.76, "|Δlogit| after masking", transform=ax.transAxes, fontsize=5.0, color=COLORS["muted"], ha="center")
    draw_drop_pair(ax, 0.60, case.transcript_random, case.transcript_selected, 4.8, 0.34, 0.53, COLORS["transcript"])
    draw_drop_pair(ax, 0.36, case.fragment_random, case.fragment_selected, 9.2, 0.34, 0.53, COLORS["fragment"])

    draw_window(ax, 0.43, case, 0.64, 0.97)
    annotation = case.annotation if len(case.annotation) < 54 else case.annotation[:51] + "..."
    ax.text(0.64, 0.17, annotation, transform=ax.transAxes, fontsize=4.8, color=COLORS["muted"], ha="left", va="top")


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7})
    cases = load_cases()
    by_code = {case.code: case for case in cases}

    fig = plt.figure(figsize=(7.15, 6.05), facecolor="white")
    gs = fig.add_gridspec(
        4,
        1,
        left=0.08,
        right=0.985,
        top=0.94,
        bottom=0.08,
        height_ratios=[1.18, 0.88, 0.88, 0.88],
        hspace=0.55,
    )
    plot_overview_clean(fig.add_subplot(gs[0, 0]), cases)
    draw_case_strip(fig.add_subplot(gs[1, 0]), by_code["B"], "b", "Exact literature; transcript-led attribution")
    draw_case_strip(fig.add_subplot(gs[2, 0]), by_code["C"], "c", "Pathway-context dual-handle hypothesis")
    draw_case_strip(fig.add_subplot(gs[3, 0]), by_code["Excluded"], "d", "External biology strong; model handles weak")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["transcript"], markeredgecolor="white", markersize=5.2, label="selected transcript"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["fragment"], markeredgecolor="white", markersize=5.2, label="selected fragment"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["random"], markeredgecolor="white", markersize=5.2, label="matched random"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["boundary"], markersize=5.2, label="boundary case"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=4, frameon=False, fontsize=5.8, handletextpad=0.35, columnspacing=1.0)

    out_png = OUT_DIR / "figure5_nmi_archetype_candidate.png"
    out_pdf = OUT_DIR / "figure5_nmi_archetype_candidate.pdf"
    fig.savefig(out_png, dpi=540)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()
