#!/usr/bin/env python3
"""Draw a cleaner NMI-style candidate for Figure 5.

The goal is to keep the same scientific content as the existing Figure 5 while
removing the card/dashboard look. The output is intentionally named as a
candidate and does not overwrite the current manuscript figure.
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


TABLE = ROOT / "tables" / "table5_six_case_summary.csv"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#202734",
    "muted": "#667085",
    "grid": "#DCE3EA",
    "soft_grid": "#EDF1F5",
    "selected": "#157A72",
    "fragment": "#C85A3A",
    "random": "#B9C3CF",
    "boundary": "#B45B5B",
    "exact": "#157A72",
    "class": "#2F8E84",
    "pathway": "#4D78B6",
    "context": "#7A66AE",
}

TIER_LABEL = {
    "exact compound-cell-gene-direction literature": ("Exact", 4, COLORS["exact"]),
    "active-parent / GR-class literature": ("Class", 3, COLORS["class"]),
    "database pathway context": ("Pathway", 2, COLORS["pathway"]),
    "pathway context only": ("Context", 1, COLORS["context"]),
    "strong external biology but weak model attribution": ("Boundary", 0, COLORS["boundary"]),
}

DISPLAY_CODE = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "Excluded": "F"}
CASE_ORDER = ["B", "A", "C", "D", "E", "Excluded"]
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
CONTEXT_SHORT = {
    "A": "GR response",
    "B": "HSP90-HSPB1",
    "C": "JAK/IFN-PSME1",
    "D": "HDAC-HSP70",
    "E": "ER stress-Golgi",
    "Excluded": "HDAC-p21 boundary",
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
    interpretation: str
    boundary: str

    @property
    def display_code(self) -> str:
        return DISPLAY_CODE[self.code]

    @property
    def color(self) -> str:
        return CASE_COLOR[self.code]

    @property
    def tier(self) -> tuple[str, int, str]:
        return TIER_LABEL[self.evidence_tier]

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
    cases = [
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
            interpretation=row["interpretation"],
            boundary=row["boundary"],
        )
        for row in rows
    ]
    by_code = {case.code: case for case in cases}
    return [by_code[code] for code in CASE_ORDER]


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(
        -0.08,
        1.12,
        letter,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        color=COLORS["ink"],
        ha="left",
        va="top",
    )
    ax.text(
        0.0,
        1.105,
        title,
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["ink"],
        ha="left",
        va="top",
    )


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A5AFBA")
    ax.tick_params(colors=COLORS["muted"], labelsize=6.5, length=2.5)
    ax.grid(color=COLORS["grid"], lw=0.45, alpha=0.9, zorder=0)


def draw_code(ax, x: float, y: float, case: Case, size: float = 86) -> None:
    if case.code == "Excluded":
        ax.scatter([x], [y], s=size, facecolor="white", edgecolor=case.color, linewidth=0.9, zorder=5)
        text_color = case.color
    else:
        ax.scatter([x], [y], s=size, facecolor=case.color, edgecolor="white", linewidth=0.7, zorder=5)
        text_color = "white"
    ax.text(
        x,
        y,
        case.display_code,
        fontsize=5.7,
        fontweight="bold",
        color=text_color,
        ha="center",
        va="center",
        zorder=6,
    )


def plot_evidence_tiers(ax, cases: list[Case]) -> None:
    panel_label(ax, "a", "External evidence before model audit")
    ax.set_xlim(-0.15, 4.25)
    ax.set_ylim(-0.8, len(cases) - 0.2)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["Boundary", "Context", "Pathway", "Class", "Exact"], rotation=0)
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels([case.display_code for case in cases], fontweight="bold")
    ax.invert_yaxis()
    clean_axis(ax)
    ax.grid(axis="y", visible=False)
    for x in [0, 1, 2, 3, 4]:
        ax.axvline(x, color=COLORS["soft_grid"], lw=0.7, zorder=0)

    for y, case in enumerate(cases):
        label, tier, color = case.tier
        ax.plot([0, tier], [y, y], color="#CAD3DD", lw=0.9, zorder=1)
        draw_code(ax, tier, y, case, size=95)
        ax.text(3.95, y, label, fontsize=5.6, color=color, ha="right", va="center")

    ax.set_xlabel("Evidence tier", fontsize=6.7, color=COLORS["muted"], labelpad=3)


def plot_selectivity(ax, cases: list[Case]) -> None:
    panel_label(ax, "b", "Recovered input-handle selectivity")
    ax.set_xlim(-0.12, 2.85)
    ax.set_ylim(-0.16, 2.48)
    clean_axis(ax)
    ax.set_xlabel("Transcript selected/random", fontsize=6.8, color=COLORS["muted"])
    ax.set_ylabel("Fragment selected/random", fontsize=6.8, color=COLORS["muted"])
    ticks = [0, math.log10(2), 1, 2]
    labels = ["1x", "2x", "10x", "100x"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.axvline(math.log10(2), color="#9AA6B2", lw=0.8, ls="--", zorder=1)
    ax.axhline(math.log10(2), color="#9AA6B2", lw=0.8, ls="--", zorder=1)
    ax.text(2.72, 2.33, "dual", fontsize=5.6, color=COLORS["pathway"], ha="right")
    ax.text(2.72, -0.05, "transcript-led", fontsize=5.6, color=COLORS["selected"], ha="right", va="bottom")
    ax.text(-0.04, 2.33, "fragment-led", fontsize=5.6, color=COLORS["context"], ha="left")
    ax.text(-0.04, -0.05, "weak", fontsize=5.6, color=COLORS["boundary"], ha="left", va="bottom")
    for case in cases:
        draw_code(ax, case.transcript_log_ratio, case.fragment_log_ratio, case, size=115)


def map_value(value: float, vmax: float, x0: float, x1: float) -> float:
    value = min(max(value, 0.0), vmax)
    return x0 + (x1 - x0) * value / vmax


def plot_lollipop(ax, y: float, random: float, selected: float, vmax: float, x0: float, x1: float, color: str) -> None:
    xr = map_value(random, vmax, x0, x1)
    xs = map_value(selected, vmax, x0, x1)
    line_color = color if selected >= random else COLORS["boundary"]
    ax.plot([x0, x1], [y, y], color="#E7ECF1", lw=1.3, solid_capstyle="round", zorder=1)
    ax.plot([xr, xs], [y, y], color=line_color, lw=1.6, solid_capstyle="round", zorder=2)
    ax.scatter([xr], [y], s=24, color=COLORS["random"], edgecolor="white", linewidth=0.55, zorder=4)
    ax.scatter([xs], [y], s=30, color=color if selected >= random else "white", edgecolor=color, linewidth=0.8, zorder=5)
    random_y = y - 0.22 if y < 0.7 else y - 0.30
    ax.text(xr, random_y, f"{random:.2f}", fontsize=4.7, color=COLORS["muted"], ha="center", va="top")
    ax.text(xs, y + 0.22, f"{selected:.2f}", fontsize=4.7, color=COLORS["ink"], ha="center", va="bottom")


def plot_window(ax, y: float, region: tuple[int, int], x0: float, x1: float, color: str) -> None:
    start, end = region
    xs = x0 + (x1 - x0) * start / 2000
    xe = x0 + (x1 - x0) * end / 2000
    ax.plot([x0, x1], [y, y], color="#CBD3DC", lw=2.8, solid_capstyle="butt", zorder=1)
    ax.plot([xs, xe], [y, y], color=color, lw=5.0, solid_capstyle="butt", zorder=3, alpha=0.92)
    for frac in [0.0, 0.5, 1.0]:
        xt = x0 + (x1 - x0) * frac
        ax.plot([xt, xt], [y - 0.12, y + 0.12], color="#AEB8C3", lw=0.55, zorder=2)
    ax.text((xs + xe) / 2, y + 0.26, f"{start}-{end}", fontsize=4.8, color=color, ha="center", va="bottom")


def plot_case_audit(ax, cases: list[Case]) -> None:
    panel_label(ax, "c", "Case-level attribution audit")
    n = len(cases)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.55, n + 0.8)
    ax.axis("off")

    x_case = 0.03
    x_name = 0.065
    x_evidence = 0.31
    x_t0, x_t1 = 0.405, 0.545
    x_f0, x_f1 = 0.610, 0.750
    x_w0, x_w1 = 0.820, 0.980

    y_header = n + 0.35
    ax.text(x_name, y_header, "Case", fontsize=6.3, color=COLORS["muted"], ha="left", va="center")
    ax.text(x_evidence, y_header, "External tier", fontsize=6.3, color=COLORS["muted"], ha="center", va="center")
    ax.text((x_t0 + x_t1) / 2, y_header, "Transcript drop", fontsize=6.3, color=COLORS["muted"], ha="center", va="center")
    ax.text((x_f0 + x_f1) / 2, y_header, "Fragment drop", fontsize=6.3, color=COLORS["muted"], ha="center", va="center")
    ax.text((x_w0 + x_w1) / 2, y_header, "Selected transcript window", fontsize=6.3, color=COLORS["muted"], ha="center", va="center")
    ax.plot([0.02, 0.985], [n + 0.08, n + 0.08], color=COLORS["grid"], lw=0.75)

    for i, case in enumerate(cases):
        y = n - 1 - i + 0.35
        if i > 0:
            ax.plot([0.02, 0.985], [y + 0.45, y + 0.45], color=COLORS["soft_grid"], lw=0.6)
        draw_code(ax, x_case, y, case, size=94)
        ax.text(x_name, y + 0.12, CASE_SHORT[case.code], fontsize=6.3, color=COLORS["ink"], ha="left", va="center")
        ax.text(
            x_name,
            y - 0.18,
            f"{case.cell}; {case.direction}; logit {case.logit:.2f}; {CONTEXT_SHORT[case.code]}",
            fontsize=5.2,
            color=COLORS["muted"],
            ha="left",
            va="center",
        )
        label, _, tier_color = case.tier
        ax.text(x_evidence, y, label, fontsize=5.6, color=tier_color, ha="center", va="center")
        plot_lollipop(ax, y, case.transcript_random, case.transcript_selected, 4.6, x_t0, x_t1, COLORS["selected"])
        plot_lollipop(ax, y, case.fragment_random, case.fragment_selected, 9.2, x_f0, x_f1, COLORS["fragment"])
        plot_window(ax, y, case.region_tuple, x_w0, x_w1, case.color)

    for x0, x1, vmax in [(x_t0, x_t1, 4.5), (x_f0, x_f1, 9.0)]:
        for value in [0, vmax / 2, vmax]:
            xt = map_value(value, vmax, x0, x1)
            ax.plot([xt, xt], [0.16, n + 0.02], color="#F2F5F8", lw=0.45, zorder=0)
            ax.text(xt, -0.18, f"{value:.1f}", fontsize=4.8, color=COLORS["muted"], ha="center", va="top")
    ax.text(x_w0, -0.18, "0", fontsize=4.8, color=COLORS["muted"], ha="center", va="top")
    ax.text((x_w0 + x_w1) / 2, -0.18, "1 kb", fontsize=4.8, color=COLORS["muted"], ha="center", va="top")
    ax.text(x_w1, -0.18, "2 kb", fontsize=4.8, color=COLORS["muted"], ha="center", va="top")


def main() -> None:
    cases = load_cases()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )
    fig = plt.figure(figsize=(7.15, 6.25), facecolor="white")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.08,
        right=0.985,
        top=0.945,
        bottom=0.08,
        height_ratios=[0.92, 1.58],
        width_ratios=[1.02, 0.98],
        hspace=0.52,
        wspace=0.34,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    plot_evidence_tiers(ax_a, cases)
    plot_selectivity(ax_b, cases)
    plot_case_audit(ax_c, cases)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["selected"], markeredgecolor="white", markersize=5.5, label="selected transcript"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["fragment"], markeredgecolor="white", markersize=5.5, label="selected fragment"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["random"], markeredgecolor="white", markersize=5.5, label="matched random"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["boundary"], markersize=5.5, label="boundary case"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=4,
        frameon=False,
        fontsize=6.2,
        handletextpad=0.35,
        columnspacing=1.0,
    )

    out_png = OUT_DIR / "figure5_nmi_redesign_candidate.png"
    out_pdf = OUT_DIR / "figure5_nmi_redesign_candidate.pdf"
    fig.savefig(out_png, dpi=500)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()
