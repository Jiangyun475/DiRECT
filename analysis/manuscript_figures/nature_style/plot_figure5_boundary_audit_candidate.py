#!/usr/bin/env python3
"""Draw Figure 5 as boundary analysis and case-level attribution audit.

This candidate follows the NMI-oriented framing:
external biological anchoring is reported as a boundary analysis rather than a
population-level validation claim. The systematic manual validation result is
shown first, and selected case archetypes are used only as auditable examples.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG = ROOT / ".mplconfig"
MPL_CONFIG.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


TABLE = ROOT / "tables" / "table5_six_case_summary.csv"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#20252E",
    "muted": "#626D7D",
    "grid": "#E3E8EE",
    "soft_grid": "#EEF2F6",
    "transcript": "#147A72",
    "fragment": "#C85A3A",
    "random": "#B9C3CF",
    "exact": "#147A72",
    "class": "#2E8F83",
    "pathway": "#4B7DB8",
    "context": "#7A66AE",
    "boundary": "#B85B5B",
}

DISPLAY_CODE = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "Excluded": "F"}
CASE_COLOR = {
    "A": COLORS["class"],
    "B": COLORS["exact"],
    "C": COLORS["pathway"],
    "D": "#6F8FC7",
    "E": COLORS["context"],
    "Excluded": COLORS["boundary"],
}
CASE_SHORT = {
    "A": "Hydrocortisone-P -> TSC22D3",
    "B": "NVP-AUY922 -> HSPB1",
    "C": "TG-101209 -> PSME1",
    "D": "JNJ-26481585 -> HSPA1A",
    "E": "Thapsigargin -> COG2",
    "Excluded": "JNJ-26481585 -> CDKN1A",
}
CASE_CONTEXT = {
    "B": "exact literature; transcript-led",
    "C": "pathway context; dual handle",
    "Excluded": "boundary: strong biology; weak handles",
}
TIER_INFO = {
    "exact compound-cell-gene-direction literature": ("Exact", COLORS["exact"]),
    "active-parent / GR-class literature": ("Class", COLORS["class"]),
    "database pathway context": ("Pathway", COLORS["pathway"]),
    "pathway context only": ("Context", COLORS["context"]),
    "strong external biology but weak model attribution": ("Boundary", COLORS["boundary"]),
}


@dataclass(frozen=True)
class Case:
    code: str
    cell: str
    compound: str
    gene: str
    direction: str
    logit: float
    transcript_selected: float
    transcript_random: float
    transcript_ratio: float
    fragment_selected: float
    fragment_random: float
    fragment_ratio: float
    transcript_region: str
    evidence_tier: str
    annotation: str

    @property
    def display_code(self) -> str:
        return DISPLAY_CODE[self.code]

    @property
    def color(self) -> str:
        return CASE_COLOR[self.code]

    @property
    def tier_label(self) -> str:
        return TIER_INFO[self.evidence_tier][0]

    @property
    def tier_color(self) -> str:
        return TIER_INFO[self.evidence_tier][1]

    @property
    def transcript_log_ratio(self) -> float:
        return math.log10(max(self.transcript_ratio, 1e-3))

    @property
    def fragment_log_ratio(self) -> float:
        return math.log10(max(self.fragment_ratio, 1e-3))

    @property
    def region_tuple(self) -> tuple[int, int]:
        left, right = self.transcript_region.split("-")
        return int(left), int(right)


def load_cases() -> list[Case]:
    with TABLE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        Case(
            code=row["figure_code"],
            cell=row["cell"],
            compound=row["compound"],
            gene=row["gene"],
            direction=row["direction"],
            logit=float(row["base_logit"]),
            transcript_selected=float(row["transcript_selected_drop"]),
            transcript_random=float(row["transcript_random_drop"]),
            transcript_ratio=float(row["transcript_ratio"]),
            fragment_selected=float(row["fragment_selected_drop"]),
            fragment_random=float(row["fragment_random_drop"]),
            fragment_ratio=float(row["fragment_ratio"]),
            transcript_region=row["selected_transcript_region"],
            evidence_tier=row["evidence_tier"],
            annotation=row["transcript_annotation"],
        )
        for row in rows
    ]


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(-0.050, 1.11, letter, transform=ax.transAxes, fontsize=9.0, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(0.055, 1.09, title, transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=COLORS["ink"], va="top")


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A5AFBA")
    ax.spines[["left", "bottom"]].set_linewidth(0.5)
    ax.tick_params(colors=COLORS["muted"], labelsize=6.4, length=2.5, width=0.5)
    ax.grid(color=COLORS["grid"], lw=0.45, alpha=0.75, zorder=0)


def draw_code(ax, x: float, y: float, case: Case, size: float = 90) -> None:
    if case.code == "Excluded":
        face, edge, text = "white", case.color, case.color
    else:
        face, edge, text = "#1F4E79", "white", "white"
    ax.scatter([x], [y], s=size, facecolor=face, edgecolor=edge, linewidth=0.8, zorder=5)
    ax.text(x, y, case.display_code, fontsize=5.5, fontweight="bold", color=text, ha="center", va="center", zorder=6)


def plot_external_boundary(ax) -> None:
    panel_label(ax, "a", "External-support boundary")
    groups = ["model-selected", "matched random"]
    means = [1.5000, 1.3929]
    n = [28, 28]
    colors = [COLORS["ink"], "#9AA6B2"]
    y = [1, 0]
    ax.set_xlim(1.30, 1.57)
    ax.set_ylim(-0.45, 1.45)
    clean_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.set_yticks(y, groups)
    ax.set_xlabel("Mean manual support score", fontsize=6.4, color=COLORS["muted"])
    for yi, m, nn, col in zip(y, means, n, colors):
        ax.hlines(yi, 1.30, m, color=col, lw=2.2, alpha=0.95, zorder=2)
        ax.scatter(m, yi, s=64, color=col, edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(m + 0.008, yi, f"{m:.3f}", fontsize=6.0, fontweight="bold", color=COLORS["ink"], va="center")
        ax.text(1.305, yi - 0.23, f"n={nn}", fontsize=5.2, color=COLORS["muted"], va="center")
    ax.text(0.97, 0.92, "one-sided permutation p=0.351", transform=ax.transAxes, fontsize=5.7, color=COLORS["boundary"], ha="right", va="top")


def plot_case_map(ax, cases: list[Case]) -> None:
    panel_label(ax, "b", "Curated audit cases")
    clean_axis(ax)
    xmin, xmax = -0.10, 2.62
    ymin, ymax = -0.12, 2.60
    threshold = math.log10(2)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.add_patch(Rectangle((threshold, threshold), xmax - threshold, ymax - threshold, facecolor="#F3F7FB", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((threshold, ymin), xmax - threshold, threshold - ymin, facecolor="#F7FAF9", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((xmin, ymin), threshold - xmin, threshold - ymin, facecolor="#FBF7F7", edgecolor="none", zorder=0))
    ax.set_xlabel("Transcript selectivity (selected/random)", fontsize=7.0, color=COLORS["muted"])
    ax.set_ylabel("Fragment selectivity (selected/random)", fontsize=7.0, color=COLORS["muted"])
    ticks = [0, threshold, 1, 2]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["1x", "2x", "10x", "100x"])
    ax.set_yticklabels(["1x", "2x", "10x", "100x"])
    ax.axvline(threshold, color="#AAB5C1", lw=0.75, ls="--")
    ax.axhline(threshold, color="#AAB5C1", lw=0.75, ls="--")
    ax.text(0.61, 0.90, "dual-handle", transform=ax.transAxes, fontsize=5.8, color=COLORS["muted"], ha="left", va="top")
    ax.text(0.73, 0.15, "transcript-led", transform=ax.transAxes, fontsize=5.8, color=COLORS["muted"], ha="left", va="bottom")
    ax.text(0.04, 0.25, "weak / boundary", transform=ax.transAxes, fontsize=5.8, color=COLORS["muted"], ha="left", va="bottom")
    for case in cases:
        draw_code(ax, case.transcript_log_ratio, case.fragment_log_ratio, case, size=94)


def value_to_x(value: float, vmax: float, x0: float, x1: float) -> float:
    return x0 + (x1 - x0) * min(max(value, 0.0), vmax) / vmax


def draw_drop_pair(ax, y: float, random: float, selected: float, vmax: float, x0: float, x1: float, color: str) -> None:
    xr = value_to_x(random, vmax, x0, x1)
    xs = value_to_x(selected, vmax, x0, x1)
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#E6EBF0", lw=1.3, solid_capstyle="round", zorder=1)
    ax.plot([xr, xs], [y, y], transform=ax.transAxes, color=color if selected >= random else COLORS["boundary"], lw=1.55, solid_capstyle="round", zorder=2)
    ax.scatter([xr], [y], transform=ax.transAxes, s=22, color=COLORS["random"], edgecolor="white", linewidth=0.55, zorder=4)
    ax.scatter([xs], [y], transform=ax.transAxes, s=29, facecolor=color if selected >= random else "white", edgecolor=color, linewidth=0.8, zorder=5)
    ax.text(xr, y - 0.12, f"{random:.2f}", transform=ax.transAxes, fontsize=4.7, color=COLORS["muted"], ha="center", va="top")
    ax.text(xs, y + 0.07, f"{selected:.2f}", transform=ax.transAxes, fontsize=4.7, color=COLORS["ink"], ha="center", va="bottom")


def draw_window(ax, y: float, case: Case, x0: float, x1: float) -> None:
    start, end = case.region_tuple
    xs = x0 + (x1 - x0) * start / 2000
    xe = x0 + (x1 - x0) * end / 2000
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#CCD4DD", lw=2.6, solid_capstyle="butt")
    for frac, label in [(0, "0"), (0.5, "1 kb"), (1, "2 kb")]:
        xt = x0 + (x1 - x0) * frac
        ax.plot([xt, xt], [y - 0.04, y + 0.04], transform=ax.transAxes, color="#AAB5C1", lw=0.5)
        ax.text(xt, y - 0.11, label, transform=ax.transAxes, fontsize=4.7, color=COLORS["muted"], ha="center", va="top")
    ax.plot([xs, xe], [y, y], transform=ax.transAxes, color=case.color, lw=5.0, solid_capstyle="butt")
    ax.text((xs + xe) / 2, y + 0.08, f"{start}-{end}", transform=ax.transAxes, fontsize=4.8, color=case.color, ha="center")


def draw_case_row(ax, case: Case, letter: str) -> None:
    panel_label(ax, letter, CASE_SHORT[case.code])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.0, 1.0], [0.88, 0.88], transform=ax.transAxes, color=case.color, lw=1.0)
    ax.text(
        0.0,
        0.75,
        f"{case.cell}; {case.direction}; logit {case.logit:.2f} | {CASE_CONTEXT[case.code]}",
        transform=ax.transAxes,
        fontsize=5.7,
        color=COLORS["muted"],
        ha="left",
    )
    ax.text(0.12, 0.48, "Transcript", transform=ax.transAxes, fontsize=5.5, color=COLORS["muted"], ha="right", va="center")
    ax.text(0.12, 0.26, "Fragment", transform=ax.transAxes, fontsize=5.5, color=COLORS["muted"], ha="right", va="center")
    ax.text(0.30, 0.63, "|Δlogit| after masking", transform=ax.transAxes, fontsize=5.1, color=COLORS["muted"], ha="center")
    draw_drop_pair(ax, 0.48, case.transcript_random, case.transcript_selected, 4.8, 0.18, 0.43, COLORS["transcript"])
    draw_drop_pair(ax, 0.26, case.fragment_random, case.fragment_selected, 9.2, 0.18, 0.43, COLORS["fragment"])
    draw_window(ax, 0.39, case, 0.58, 0.96)
    annotation = case.annotation if len(case.annotation) < 54 else case.annotation[:51] + "..."
    ax.text(0.58, 0.13, annotation, transform=ax.transAxes, fontsize=4.8, color=COLORS["muted"], ha="left", va="top")


def draw_case_tile(ax, case: Case, letter: str) -> None:
    panel_label(ax, letter, CASE_SHORT[case.code])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.0, 1.0], [0.87, 0.87], transform=ax.transAxes, color=case.color, lw=1.0)
    ax.text(
        0.0,
        0.76,
        f"{case.cell}; {case.direction}; logit {case.logit:.2f}",
        transform=ax.transAxes,
        fontsize=5.9,
        color=COLORS["muted"],
        ha="left",
    )
    ax.text(0.0, 0.66, CASE_CONTEXT[case.code], transform=ax.transAxes, fontsize=5.7, color=COLORS["muted"], ha="left")

    x0, x1, vmax = 0.25, 0.78, 9.2
    ax.text(0.96, 0.58, "sel / rand", transform=ax.transAxes, fontsize=5.1, color=COLORS["muted"], ha="right", va="bottom")
    for y, label, random, selected, color in [
        (0.49, "Transcript", case.transcript_random, case.transcript_selected, COLORS["transcript"]),
        (0.34, "Fragment", case.fragment_random, case.fragment_selected, COLORS["fragment"]),
    ]:
        xr = value_to_x(random, vmax, x0, x1)
        xs = value_to_x(selected, vmax, x0, x1)
        ax.text(0.0, y, label, transform=ax.transAxes, fontsize=5.7, color=COLORS["muted"], ha="left", va="center")
        ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#E3E9EF", lw=1.25, solid_capstyle="round")
        ax.plot([xr, xs], [y, y], transform=ax.transAxes, color=color if selected >= random else COLORS["boundary"], lw=1.35, solid_capstyle="round")
        ax.scatter([xr], [y], transform=ax.transAxes, s=21, color=COLORS["random"], edgecolor="white", linewidth=0.6, zorder=4)
        ax.scatter([xs], [y], transform=ax.transAxes, s=27, facecolor=color if selected >= random else "white", edgecolor=color, linewidth=0.85, zorder=5)
        ax.text(0.96, y, f"{selected:.2f} / {random:.2f}", transform=ax.transAxes, fontsize=5.45, color=COLORS["ink"], ha="right", va="center")

    start, end = case.region_tuple
    track_y = 0.115
    tx0, tx1 = 0.10, 0.90
    xs = tx0 + (tx1 - tx0) * start / 2000
    xe = tx0 + (tx1 - tx0) * end / 2000
    ax.plot([tx0, tx1], [track_y, track_y], transform=ax.transAxes, color="#CBD4DE", lw=2.1, solid_capstyle="butt")
    ax.plot([xs, xe], [track_y, track_y], transform=ax.transAxes, color=case.color, lw=5.2, solid_capstyle="butt")
    ax.text((xs + xe) / 2, track_y + 0.055, f"{start}-{end}", transform=ax.transAxes, fontsize=5.0, color=case.color, ha="center", va="bottom")
    ax.text(tx0, track_y - 0.080, "0", transform=ax.transAxes, fontsize=4.8, color=COLORS["muted"], ha="center")
    ax.text((tx0 + tx1) / 2, track_y - 0.080, "1 kb", transform=ax.transAxes, fontsize=4.8, color=COLORS["muted"], ha="center")
    ax.text(tx1, track_y - 0.080, "2 kb", transform=ax.transAxes, fontsize=4.8, color=COLORS["muted"], ha="center")


def main() -> None:
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5})
    cases = load_cases()
    by_code = {case.code: case for case in cases}

    fig = plt.figure(figsize=(7.20, 4.70), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.09,
        right=0.985,
        top=0.94,
        bottom=0.13,
        height_ratios=[1.05, 1.35],
        width_ratios=[0.72, 1.28],
        hspace=0.55,
        wspace=0.34,
    )
    plot_external_boundary(fig.add_subplot(gs[0, 0]))
    plot_case_map(fig.add_subplot(gs[0, 1]), cases)
    case_gs = gs[1, :].subgridspec(1, 3, wspace=0.26)
    draw_case_tile(fig.add_subplot(case_gs[0, 0]), by_code["B"], "c")
    draw_case_tile(fig.add_subplot(case_gs[0, 1]), by_code["C"], "d")
    draw_case_tile(fig.add_subplot(case_gs[0, 2]), by_code["Excluded"], "e")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["transcript"], markeredgecolor="white", markersize=5.1, label="selected transcript"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["fragment"], markeredgecolor="white", markersize=5.1, label="selected fragment"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["random"], markeredgecolor="white", markersize=5.1, label="matched random"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["boundary"], markersize=5.1, label="boundary case"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=4, frameon=False, fontsize=5.8, handletextpad=0.35, columnspacing=1.0)

    out_png = OUT_DIR / "figure5_boundary_audit_candidate.png"
    out_pdf = OUT_DIR / "figure5_boundary_audit_candidate.pdf"
    fig.savefig(out_png, dpi=540, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print(out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()
