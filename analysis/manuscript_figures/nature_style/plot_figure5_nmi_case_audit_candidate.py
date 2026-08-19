#!/usr/bin/env python3
"""Draw a molecule-aware NMI-style candidate for Figure 5.

This version is meant to test a different figure concept:
one compact evidence-attribution map plus four representative case audits that
show the actual selected chemical substructures, selected-vs-random drops and
selected transcript windows. It does not overwrite the current Figure 5.
"""

from __future__ import annotations

import csv
import io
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
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw


TABLE = ROOT / "tables" / "table5_six_case_summary.csv"
ENRICHED = ROOT / "literature_anchored_validation" / "literature_anchored_validation_enriched.csv"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#202734",
    "muted": "#667085",
    "grid": "#DCE3EA",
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
DETAIL_CODES = ["B", "C", "E", "Excluded"]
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
    "A": "GR response",
    "B": "exact HSP90-HSPB1",
    "C": "JAK/IFN-PSME1 hypothesis",
    "D": "HDAC-HSP70 context",
    "E": "ER stress-Golgi context",
    "Excluded": "HDAC-p21 boundary",
}
TIER_INFO = {
    "exact compound-cell-gene-direction literature": ("Exact literature", COLORS["exact"]),
    "active-parent / GR-class literature": ("Active-parent/class", COLORS["class"]),
    "database pathway context": ("Pathway context", COLORS["pathway"]),
    "pathway context only": ("Biological context", COLORS["context"]),
    "strong external biology but weak model attribution": ("Boundary case", COLORS["boundary"]),
}


@dataclass(frozen=True)
class Case:
    code: str
    case_id: str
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
    smiles: str
    atoms: tuple[int, ...]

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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_cases() -> list[Case]:
    enriched = {row["case_id"]: row for row in read_csv(ENRICHED)}
    cases: list[Case] = []
    for row in read_csv(TABLE):
        extra = enriched.get(row["case_id"], {})
        atoms = tuple(int(x) for x in row["selected_fragment_atoms"].split(",") if x.strip())
        cases.append(
            Case(
                code=row["figure_code"],
                case_id=row["case_id"],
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
                smiles=extra.get("canonical_smiles", ""),
                atoms=atoms,
            )
        )
    return cases


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(
        -0.055,
        1.09,
        letter,
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        color=COLORS["ink"],
        ha="left",
        va="top",
    )
    ax.text(
        0.0,
        1.075,
        title,
        transform=ax.transAxes,
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["ink"],
        ha="left",
        va="top",
    )


def clean_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A5AFBA")
    ax.tick_params(colors=COLORS["muted"], labelsize=6.0, length=2.5)
    ax.grid(color=COLORS["grid"], lw=0.45, alpha=0.85, zorder=0)


def draw_code(ax, x: float, y: float, case: Case, size: float = 88, transform=None) -> None:
    transform = ax.transData if transform is None else transform
    if case.code == "Excluded":
        face = "white"
        edge = case.color
        text_color = case.color
    else:
        face = case.color
        edge = "white"
        text_color = "white"
    ax.scatter([x], [y], s=size, facecolor=face, edgecolor=edge, linewidth=0.8, zorder=5, transform=transform)
    ax.text(
        x,
        y,
        case.display_code,
        fontsize=5.4,
        fontweight="bold",
        color=text_color,
        ha="center",
        va="center",
        zorder=6,
        transform=transform,
    )


def mol_image(case: Case, size: tuple[int, int] = (500, 330)) -> Image.Image:
    mol = Chem.MolFromSmiles(case.smiles)
    if mol is None:
        return Image.new("RGB", size, "white")
    Chem.rdDepictor.Compute2DCoords(mol)
    atom_colors = {idx: (0.80, 0.26, 0.17) for idx in case.atoms if idx < mol.GetNumAtoms()}
    bond_ids = []
    for bond in mol.GetBonds():
        if bond.GetBeginAtomIdx() in case.atoms and bond.GetEndAtomIdx() in case.atoms:
            bond_ids.append(bond.GetIdx())
    drawer = Draw.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.08
    opts.highlightBondWidthMultiplier = 8
    Draw.rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=[idx for idx in case.atoms if idx < mol.GetNumAtoms()],
        highlightAtomColors=atom_colors,
        highlightBonds=bond_ids,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def plot_overview(ax, cases: list[Case]) -> None:
    panel_label(ax, "a", "External evidence and recovered input handles")
    clean_axis(ax)
    ax.set_xlim(-0.14, 2.82)
    ax.set_ylim(-0.16, 2.50)
    ax.set_xlabel("Transcript selectivity (selected/random)", fontsize=6.4, color=COLORS["muted"])
    ax.set_ylabel("Fragment selectivity (selected/random)", fontsize=6.4, color=COLORS["muted"])
    ticks = [0, math.log10(2), 1, 2]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(["1x", "2x", "10x", "100x"])
    ax.set_yticklabels(["1x", "2x", "10x", "100x"])
    ax.axvline(math.log10(2), color="#9AA6B2", lw=0.75, ls="--", zorder=1)
    ax.axhline(math.log10(2), color="#9AA6B2", lw=0.75, ls="--", zorder=1)
    ax.text(2.70, 2.33, "dual", fontsize=5.2, color=COLORS["pathway"], ha="right")
    ax.text(2.70, -0.05, "transcript-led", fontsize=5.2, color=COLORS["transcript"], ha="right", va="bottom")
    ax.text(-0.06, 2.33, "fragment-led", fontsize=5.2, color=COLORS["context"], ha="left")
    ax.text(-0.06, -0.05, "weak", fontsize=5.2, color=COLORS["boundary"], ha="left", va="bottom")
    for case in cases:
        draw_code(ax, case.transcript_log_ratio, case.fragment_log_ratio, case, size=105)
    handles = []
    seen = set()
    for case in cases:
        if case.tier_label in seen:
            continue
        seen.add(case.tier_label)
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white" if case.code == "Excluded" else case.tier_color,
                markeredgecolor=case.tier_color,
                markersize=4.8,
                label=case.tier_label,
            )
        )
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        fontsize=5.1,
        handletextpad=0.3,
        borderaxespad=0.2,
        labelspacing=0.35,
    )


def draw_drop_pair(ax, y: float, random: float, selected: float, vmax: float, x0: float, x1: float, color: str) -> None:
    def map_x(value: float) -> float:
        return x0 + (x1 - x0) * min(max(value, 0.0), vmax) / vmax

    xr = map_x(random)
    xs = map_x(selected)
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#E6EBF0", lw=1.3, solid_capstyle="round", zorder=1)
    ax.plot([xr, xs], [y, y], transform=ax.transAxes, color=color, lw=1.55, solid_capstyle="round", zorder=2)
    ax.scatter([xr], [y], transform=ax.transAxes, s=21, color=COLORS["random"], edgecolor="white", linewidth=0.5, zorder=4)
    ax.scatter([xs], [y], transform=ax.transAxes, s=27, facecolor=color, edgecolor="white", linewidth=0.5, zorder=5)
    ax.text(xr, y - 0.09, f"{random:.2f}", transform=ax.transAxes, fontsize=4.55, color=COLORS["muted"], ha="center")
    ax.text(xs, y + 0.055, f"{selected:.2f}", transform=ax.transAxes, fontsize=4.55, color=COLORS["ink"], ha="center", va="bottom")


def draw_window(ax, y: float, case: Case, x0: float, x1: float) -> None:
    start, end = case.region_tuple
    xs = x0 + (x1 - x0) * start / 2000
    xe = x0 + (x1 - x0) * end / 2000
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="#CCD4DD", lw=2.7, solid_capstyle="butt", zorder=1)
    for frac in [0, 0.5, 1]:
        xt = x0 + (x1 - x0) * frac
        ax.plot([xt, xt], [y - 0.045, y + 0.045], transform=ax.transAxes, color="#AAB5C1", lw=0.5, zorder=2)
    ax.plot([xs, xe], [y, y], transform=ax.transAxes, color=case.color, lw=5.1, solid_capstyle="butt", zorder=3)
    ax.text((xs + xe) / 2, y + 0.07, f"{start}-{end}", transform=ax.transAxes, fontsize=4.7, color=case.color, ha="center")
    ax.text(x0, y - 0.10, "0", transform=ax.transAxes, fontsize=4.5, color=COLORS["muted"], ha="center", va="top")
    ax.text((x0 + x1) / 2, y - 0.10, "1 kb", transform=ax.transAxes, fontsize=4.5, color=COLORS["muted"], ha="center", va="top")
    ax.text(x1, y - 0.10, "2 kb", transform=ax.transAxes, fontsize=4.5, color=COLORS["muted"], ha="center", va="top")


def draw_case_panel(ax, case: Case, letter: str) -> None:
    panel_label(ax, letter, f"{CASE_SHORT[case.code]}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.0, 1.0], [0.975, 0.975], transform=ax.transAxes, color=case.color, lw=1.0)
    ax.text(
        0.0,
        0.90,
        f"{case.cell}; {case.direction}; logit {case.logit:.2f} | {case.tier_label}",
        transform=ax.transAxes,
        fontsize=5.6,
        color=COLORS["muted"],
        ha="left",
        va="top",
    )
    mol_ax = ax.inset_axes([0.00, 0.18, 0.34, 0.58])
    mol_ax.imshow(mol_image(case))
    mol_ax.axis("off")
    mol_ax.text(
        0.5,
        -0.08,
        "selected fragment",
        transform=mol_ax.transAxes,
        fontsize=4.8,
        color=COLORS["fragment"],
        ha="center",
        va="top",
        style="italic",
    )

    ax.text(0.39, 0.67, "Transcript", transform=ax.transAxes, fontsize=5.4, color=COLORS["muted"], ha="right", va="center")
    ax.text(0.39, 0.47, "Fragment", transform=ax.transAxes, fontsize=5.4, color=COLORS["muted"], ha="right", va="center")
    draw_drop_pair(ax, 0.67, case.transcript_random, case.transcript_selected, 4.8, 0.43, 0.68, COLORS["transcript"])
    draw_drop_pair(ax, 0.47, case.fragment_random, case.fragment_selected, 9.2, 0.43, 0.68, COLORS["fragment"])
    ax.text(0.555, 0.775, "|Δlogit| after masking", transform=ax.transAxes, fontsize=5.0, color=COLORS["muted"], ha="center")
    draw_window(ax, 0.21, case, 0.43, 0.95)
    annotation = case.annotation
    if len(annotation) > 46:
        annotation = annotation[:43] + "..."
    ax.text(0.43, 0.065, annotation, transform=ax.transAxes, fontsize=4.65, color=COLORS["muted"], ha="left", va="top")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )
    cases = load_cases()
    by_code = {case.code: case for case in cases}

    fig = plt.figure(figsize=(7.15, 6.45), facecolor="white")
    gs = fig.add_gridspec(
        3,
        2,
        left=0.075,
        right=0.985,
        top=0.94,
        bottom=0.065,
        height_ratios=[0.95, 1.05, 1.05],
        hspace=0.48,
        wspace=0.28,
    )
    ax_overview = fig.add_subplot(gs[0, :])
    plot_overview(ax_overview, cases)

    detail_axes = [
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[2, 0]),
        fig.add_subplot(gs[2, 1]),
    ]
    for ax, code, letter in zip(detail_axes, DETAIL_CODES, ["b", "c", "d", "e"]):
        draw_case_panel(ax, by_code[code], letter)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["transcript"], markeredgecolor="white", markersize=5.2, label="selected transcript"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["fragment"], markeredgecolor="white", markersize=5.2, label="selected fragment"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["random"], markeredgecolor="white", markersize=5.2, label="matched random"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["boundary"], markersize=5.2, label="boundary case"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=4,
        frameon=False,
        fontsize=5.8,
        handletextpad=0.35,
        columnspacing=1.0,
    )

    out_png = OUT_DIR / "figure5_nmi_case_audit_candidate.png"
    out_pdf = OUT_DIR / "figure5_nmi_case_audit_candidate.pdf"
    fig.savefig(out_png, dpi=520)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()
