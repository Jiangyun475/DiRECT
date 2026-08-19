#!/usr/bin/env python3
"""Draw Figure 5 from the unified literature/database-anchored case pool."""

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
from matplotlib.patches import FancyBboxPatch, Rectangle


TABLE = ROOT / "tables" / "table5_six_case_summary.csv"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#172033",
    "muted": "#667085",
    "grid": "#D9E1EA",
    "light_grid": "#EEF2F6",
    "paper": "#F7F9FC",
    "exact": "#147A72",
    "class": "#2E8F83",
    "pathway": "#4B7DB8",
    "context": "#7A66AE",
    "boundary": "#A95656",
    "boundary_fill": "#F7EEEE",
    "random": "#C9D3DF",
    "amber": "#C98A2C",
    "blue_soft": "#EDF3FA",
    "green_soft": "#EAF5F2",
    "purple_soft": "#F1EEF8",
}

CASE_COLORS = {
    "A": COLORS["class"],
    "B": COLORS["exact"],
    "C": COLORS["pathway"],
    "D": "#6F8FC7",
    "E": COLORS["context"],
    "Excluded": COLORS["boundary"],
}

SHORT_LABELS = {
    "A": "Hydro-P / TSC22D3",
    "B": "AUY922 / HSPB1",
    "C": "TG-101209 / PSME1",
    "D": "JNJ-26481585 / HSPA1A",
    "E": "Thapsigargin / COG2",
    "Excluded": "JNJ / CDKN1A",
}

DISPLAY_CODES = {
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "E": "E",
    "Excluded": "F",
}

EVIDENCE_TIERS = {
    "exact compound-cell-gene-direction literature": ("Exact", 4),
    "active-parent / GR-class literature": ("Class", 3),
    "database pathway context": ("Pathway", 2),
    "pathway context only": ("Context", 1),
    "strong external biology but weak model attribution": ("Excluded", 0),
}


@dataclass(frozen=True)
class Case:
    code: str
    case_id: str
    role: str
    in_main: bool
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
    evidence_tier: str
    interpretation: str
    boundary: str

    @property
    def color(self) -> str:
        return CASE_COLORS[self.code]

    @property
    def short_label(self) -> str:
        return SHORT_LABELS[self.code]

    @property
    def transcript_log_ratio(self) -> float:
        return math.log10(max(self.transcript_ratio, 1e-3))

    @property
    def fragment_log_ratio(self) -> float:
        return math.log10(max(self.fragment_ratio, 1e-3))

    @property
    def tier_y(self) -> int:
        return EVIDENCE_TIERS[self.evidence_tier][1]


def load_cases() -> list[Case]:
    with TABLE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        Case(
            code=row["figure_code"],
            case_id=row["case_id"],
            role=row["main_text_role"],
            in_main=row["include_in_main_figure"] == "yes",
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
            evidence_tier=row["evidence_tier"],
            interpretation=row["interpretation"],
            boundary=row["boundary"],
        )
        for row in rows
    ]


def panel_label(ax, letter: str, title: str):
    ax.text(-0.06, 1.08, letter, transform=ax.transAxes, fontsize=14.5, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(0.03, 1.055, title, transform=ax.transAxes, fontsize=9.8, fontweight="bold", color=COLORS["ink"], va="top")


def panel_label_card(ax, letter: str, title: str):
    ax.text(-0.06, 1.08, letter, transform=ax.transAxes, fontsize=12.8, fontweight="bold", color=COLORS["ink"], va="top")
    ax.text(0.10, 1.055, title, transform=ax.transAxes, fontsize=7.9, fontweight="bold", color=COLORS["ink"], va="top")


def draw_case_marker(ax, x, y, case: Case, size=230):
    if case.code == "Excluded":
        ax.scatter(x, y, s=size * 0.88, marker="o", facecolor=COLORS["boundary_fill"], edgecolor=case.color, linewidth=1.15, zorder=5)
        ax.text(x, y, DISPLAY_CODES[case.code], ha="center", va="center", fontsize=7.4, color=case.color, fontweight="bold", zorder=6)
    else:
        ax.scatter(x, y, s=size, marker="o", color=case.color, edgecolor="white", linewidth=1.0, zorder=5)
        ax.text(x, y, DISPLAY_CODES[case.code], ha="center", va="center", fontsize=7.4, color="white", fontweight="bold", zorder=6)


def style_axis(ax):
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9AA6B2")
    ax.tick_params(colors=COLORS["muted"], labelsize=7.4, length=3)
    ax.grid(color=COLORS["grid"], lw=0.7, alpha=0.8, zorder=0)


def rounded_box(ax, xy, width, height, facecolor, edgecolor="none", lw=0.8, radius=0.025, zorder=1, alpha=1.0):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        transform=ax.transAxes,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def plot_evidence_tiers(ax, cases: list[Case]):
    panel_label(ax, "A", "External evidence tier")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.55, 4.55)
    ax.set_xticks([])
    ax.set_yticks([4, 3, 2, 1, 0])
    ax.set_yticklabels(["Exact", "Class", "Pathway", "Context", "Excluded"], fontsize=8.0, color=COLORS["muted"])
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tier_fills = {
        4: "#E7F3F1",
        3: "#EDF7F4",
        2: "#EEF4FB",
        1: "#F2EFF8",
        0: "#F7EEEE",
    }
    tier_edges = {
        4: COLORS["exact"],
        3: COLORS["class"],
        2: COLORS["pathway"],
        1: COLORS["context"],
        0: COLORS["boundary"],
    }
    for y in [0, 1, 2, 3, 4]:
        ax.add_patch(Rectangle((0.08, y - 0.30), 0.84, 0.60, facecolor=tier_fills[y], edgecolor="none", zorder=0))
        ax.plot([0.10, 0.91], [y, y], color=tier_edges[y], lw=1.15, alpha=0.38, zorder=1)

    x_positions = {"B": 0.36, "A": 0.55, "C": 0.41, "D": 0.61, "E": 0.55, "Excluded": 0.55}
    for case in cases:
        draw_case_marker(ax, x_positions[case.code], case.tier_y, case)
        if case.code in {"A", "B", "C", "D", "E"}:
            ax.text(x_positions[case.code] + 0.045, case.tier_y, case.short_label.split(" / ")[1], fontsize=5.4, color=COLORS["muted"], va="center")
    ax.text(0.10, -0.40, "External support is tiered before model-attribution audit.", fontsize=5.9, color=COLORS["muted"])


def plot_handle_recovery(ax, cases: list[Case]):
    panel_label(ax, "B", "Recovered input handles")
    style_axis(ax)
    ax.set_xlim(-0.18, 2.85)
    ax.set_ylim(-0.18, 2.55)
    ax.set_xlabel("Transcript selectivity (selected / random)", fontsize=8.0, color=COLORS["muted"])
    ax.set_ylabel("Fragment selectivity (selected / random)", fontsize=8.0, color=COLORS["muted"])
    ax.set_xticks([0, 0.3, 1, 2])
    ax.set_xticklabels(["1x", "2x", "10x", "100x"])
    ax.set_yticks([0, 0.3, 1, 2])
    ax.set_yticklabels(["1x", "2x", "10x", "100x"])
    ax.add_patch(Rectangle((math.log10(2), math.log10(2)), 2.85 - math.log10(2), 2.55 - math.log10(2), facecolor="#EEF4FB", edgecolor="none", zorder=-2))
    ax.add_patch(Rectangle((math.log10(2), -0.18), 2.85 - math.log10(2), math.log10(2) + 0.18, facecolor="#F0F7F5", edgecolor="none", zorder=-2))
    ax.add_patch(Rectangle((-0.18, math.log10(2)), math.log10(2) + 0.18, 2.55 - math.log10(2), facecolor="#F4F1FA", edgecolor="none", zorder=-2))
    ax.add_patch(Rectangle((-0.18, -0.18), math.log10(2) + 0.18, math.log10(2) + 0.18, facecolor="#F7F1F1", edgecolor="none", zorder=-2))
    ax.axvline(math.log10(2), color="#9AA6B2", lw=0.8, ls="--", zorder=1)
    ax.axhline(math.log10(2), color="#9AA6B2", lw=0.8, ls="--", zorder=1)
    ax.axvline(1, color="#C6D0DB", lw=0.7, ls=":", zorder=1)
    ax.axhline(1, color="#C6D0DB", lw=0.7, ls=":", zorder=1)
    ax.text(2.66, 2.38, "dual", fontsize=5.5, color=COLORS["pathway"], ha="right", va="top")
    ax.text(2.66, 0.02, "RNA-led", fontsize=5.5, color=COLORS["class"], ha="right", va="bottom")
    ax.text(-0.08, 2.38, "frag-led", fontsize=5.5, color=COLORS["context"], ha="left", va="top")
    ax.text(-0.08, 0.02, "weak", fontsize=5.5, color=COLORS["boundary"], ha="left", va="bottom")
    for case in cases:
        draw_case_marker(ax, case.transcript_log_ratio, case.fragment_log_ratio, case, size=220 if case.code != "Excluded" else 185)


def plot_case_card(ax, case: Case, letter: str, title: str, note: str, path_nodes: tuple[str, str, str]):
    panel_label_card(ax, letter, title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    face = "#FFFFFF" if case.code != "Excluded" else COLORS["boundary_fill"]
    edge = "#D7E0EA" if case.code != "Excluded" else "#E1C6C6"
    rounded_box(ax, (0.02, 0.03), 0.96, 0.90, face, edge, lw=0.85, radius=0.018, zorder=-3)
    ax.add_patch(Rectangle((0.02, 0.03), 0.015, 0.90, transform=ax.transAxes, facecolor=case.color, edgecolor="none", zorder=-1, alpha=0.92))
    rounded_box(ax, (0.72, 0.815), 0.19, 0.055, "#FFFFFF", case.color, lw=0.75, radius=0.016, zorder=1, alpha=0.96)
    ax.text(0.815, 0.842, title.replace(" event", "").replace(" case", ""), transform=ax.transAxes, fontsize=4.85, fontweight="bold", color=case.color, ha="center", va="center")

    ax.text(0.07, 0.86, case.compound, transform=ax.transAxes, fontsize=6.2, fontweight="bold", color=COLORS["ink"], ha="left", va="top")
    ax.text(0.07, 0.77, f"{case.gene} | {case.cell} | {case.direction}", transform=ax.transAxes, fontsize=5.05, color=COLORS["muted"], ha="left", va="top")
    ax.text(0.07, 0.70, f"logit {case.logit:.2f}", transform=ax.transAxes, fontsize=4.85, color=COLORS["muted"], ha="left", va="top")
    ax.text(0.935, 0.76, DISPLAY_CODES[case.code], transform=ax.transAxes, fontsize=9.0, fontweight="bold", color=case.color, ha="center", va="center")

    # Compact compound-to-gene biology bridge. The words are intentionally terse;
    # full mechanistic wording belongs in the figure caption and Table 5.
    node_x = [0.18, 0.50, 0.82]
    node_y = 0.58
    for x_left, x_right in [(node_x[0], node_x[1]), (node_x[1], node_x[2])]:
        ax.plot([x_left + 0.05, x_right - 0.05], [node_y, node_y], transform=ax.transAxes, color=case.color, lw=1.05, alpha=0.72, zorder=1)
    for idx, (x, label) in enumerate(zip(node_x, path_nodes)):
        fc = case.color if idx != 1 else "white"
        ec = case.color
        ax.scatter([x], [node_y], transform=ax.transAxes, s=120 if idx == 1 else 105, facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=3)
        ax.text(x, node_y - 0.065, label, transform=ax.transAxes, fontsize=4.45, fontweight="bold", color=case.color, ha="center", va="top", zorder=4)

    x0, x1 = 0.34, 0.88
    max_drop = 9.0

    def xpos(value: float) -> float:
        return x0 + (x1 - x0) * min(max(value, 0), max_drop) / max_drop

    pairs = [
        ("RNA", case.transcript_selected, case.transcript_random, 0.36),
        ("Frag", case.fragment_selected, case.fragment_random, 0.21),
    ]
    for label, selected, random, y in pairs:
        xr = xpos(random)
        xs = xpos(selected)
        ax.text(0.07, y, label, transform=ax.transAxes, fontsize=5.3, color=COLORS["muted"], ha="left", va="center")
        ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#E9EEF4", lw=1.6, zorder=1)
        ax.plot([xr, xs], [y, y], transform=ax.transAxes, color=case.color, lw=1.55, alpha=0.86, zorder=2)
        ax.scatter([xr], [y], transform=ax.transAxes, s=28, color=COLORS["random"], edgecolor="white", linewidth=0.65, zorder=4)
        if case.code == "Excluded":
            ax.scatter([xs], [y], transform=ax.transAxes, s=35, facecolor=COLORS["boundary_fill"], edgecolor=case.color, linewidth=0.95, zorder=5)
        else:
            ax.scatter([xs], [y], transform=ax.transAxes, s=38, color=case.color, edgecolor="white", linewidth=0.65, zorder=5)
        ax.text(x0 - 0.02, y - 0.045, f"{random:.2f}", transform=ax.transAxes, fontsize=4.55, color=COLORS["muted"], ha="right", va="center")
        ax.text(x1 + 0.02, y - 0.045, f"{selected:.2f}", transform=ax.transAxes, fontsize=4.55, color=COLORS["ink"], ha="left", va="center")

    ax.text(0.07, 0.085, note, transform=ax.transAxes, fontsize=4.9, color=COLORS["muted"], ha="left", va="bottom")


def add_legend(fig):
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["exact"], markeredgecolor="white", markersize=7, label="Exact literature"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["class"], markeredgecolor="white", markersize=7, label="Active-parent/class"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["pathway"], markeredgecolor="white", markersize=7, label="Pathway context"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["context"], markeredgecolor="white", markersize=7, label="Biological context"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["boundary_fill"], markeredgecolor=COLORS["boundary"], markersize=6.5, label="Boundary case"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.985), ncol=5, frameon=False, fontsize=7.0, handletextpad=0.35, columnspacing=0.95)


def main():
    cases = load_cases()
    case_by_code = {case.code: case for case in cases}
    fig = plt.figure(figsize=(11.2, 7.25), facecolor="white")
    gs = fig.add_gridspec(
        2,
        4,
        left=0.095,
        right=0.975,
        top=0.885,
        bottom=0.082,
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        height_ratios=[0.84, 1.06],
        wspace=0.34,
        hspace=0.47,
    )

    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[1, 2])
    ax_f = fig.add_subplot(gs[1, 3])

    plot_evidence_tiers(ax_a, cases)
    plot_handle_recovery(ax_b, cases)
    plot_case_card(ax_c, case_by_code["B"], "C", "Exact event", "HSP90 heat-shock; transcript-led", ("Drug", "HSP", "Gene"))
    plot_case_card(ax_d, case_by_code["C"], "D", "Dual handles", "JAK / IFN-immunoproteasome", ("JAK", "IFN", "PSME"))
    plot_case_card(ax_e, case_by_code["E"], "E", "Context case", "SERCA / ER stress-Golgi", ("SERCA", "ER", "Golgi"))
    plot_case_card(ax_f, case_by_code["Excluded"], "F", "Boundary case", "External biology strong; model handle weak", ("HDAC", "p21", "CDKN"))
    add_legend(fig)

    for stem in [
        "figure5_six_panel_cases",
        "figure5_case_attribution_landscape",
        "figure5_evidence_chain",
        "figure5_evidence_matrix",
        "figure5_nmi_english",
    ]:
        fig.savefig(OUT_DIR / f"{stem}.png", dpi=420)
        fig.savefig(OUT_DIR / f"{stem}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
