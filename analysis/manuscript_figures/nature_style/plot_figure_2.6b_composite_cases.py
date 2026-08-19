#!/usr/bin/env python3
"""
Composite three-case attribution figure (3 rows × 3 columns).

Row A: Zimelidine → MACF1 (HT29)  — chemical-dominant (frag 90×, gene 106× in 5'UTR)
Row B: EI-273 → HIF1A (MCF7)      — gene-dominant (gene 983×, bHLH domain)
Row C: Gelsemine → CSRP1 (A549)   — both channels (gene 268×, frag 9.5×, LIM domains)

Columns: [molecule] [bar chart] [gene track]
"""

import os
from pathlib import Path
import io

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# ── palette ────────────────────────────────────────────────────────────────
INK      = "#20262D"
MUTED    = "#6A7480"
GRID     = "#E5DED3"
SEL_RED  = "#C94030"
RND_GREY = "#A9B1BA"
GENE_CLR = "#2E7D6E"
FRAG_CLR = "#C7781A"
UTR_CLR  = "#D9C9A0"
CDS_CLR  = "#B0C9D9"
DOM_COLORS = ["#4D8A6C", "#5B8FB8", "#8B6BAE", "#C78040"]
BG       = "#FBFAF7"
AXIS_CLR = "#9B938A"

# ── case definitions ────────────────────────────────────────────────────────
CASES = [
    dict(
        label="A",
        title="Zimelidine  →  MACF1  (HT29, chemical-dominant)",
        subtitle="SSRI / SERT inhibitor (SLC6A4); frag 90×, gene 106×",
        smiles="CN(C)C/C=C(c1ccc(Br)cc1)/c2cccnc2",
        highlight_atoms=[0, 1, 2, 3, 4, 5],
        mol_caption="N,N-dimethylaminoethylene\n(SERT pharmacophore, atoms 0–5)",
        gene_sel=4.564453, gene_rnd=0.042969,
        frag_sel=6.710938, frag_rnd=0.074219,
        gene_region=(0, 646),
        seq_len=2005,
        cds_start=1193,
        cds_len=None,   # MACF1 CDS extends far beyond model window
        domains=[],
        region_label="5′UTR\n(nt 0–646)",
        region_color=UTR_CLR,
    ),
    dict(
        label="B",
        title="EI-273  →  HIF1A  (MCF7, gene-dominant)",
        subtitle="PKCα/γ inhibitor (BRD-K56064827); gene 983×, frag 1.0×",
        smiles="COCc1cc(O)c(O)c(O)c1c2c(O)c(O)c(O)cc2COC",
        highlight_atoms=[3, 4, 5, 6, 7, 8, 9, 10, 11],
        mol_caption="Polyphenol aromatic ring\n(atoms 3–11; chemical attribution weak)",
        gene_sel=1.920166, gene_rnd=0.001953,
        frag_sel=0.142578, frag_rnd=0.142578,
        gene_region=(301, 614),
        seq_len=2800,   # stored length clipped to ~2800 in model window display
        cds_start=292,
        cds_len=826 * 3,
        domains=[
            dict(name="bHLH", aa_start=17, aa_end=70,   color=DOM_COLORS[0]),
            dict(name="PAS-A", aa_start=85, aa_end=107,  color=DOM_COLORS[1]),
            dict(name="PAS-B", aa_start=240, aa_end=350, color=DOM_COLORS[2]),
        ],
        region_label="CDS\n(nt 301–614,\naa 3–107)",
        region_color=CDS_CLR,
    ),
    dict(
        label="C",
        title="Gelsemine  →  CSRP1  (A549, both channels)",
        subtitle="Glycine receptor antagonist (GLRA3); gene 268×, frag 9.5×",
        smiles="CN1C[C@@]2(C=C)C3CC4OC[C@@H]3[C@@H]1[C@H]2[C@@]45C(=O)Nc6ccccc65",
        highlight_atoms=[0, 1, 2, 3, 4, 6, 12, 13],
        mol_caption="N-methyl + ring-nitrogen core\n(glycine-receptor pharmacophore, atoms 0–4,6,12,13)",
        gene_sel=1.571777, gene_rnd=0.005859,
        frag_sel=1.731445, frag_rnd=0.181641,
        gene_region=(172, 725),
        seq_len=1918,
        cds_start=153,
        cds_len=193 * 3,
        domains=[
            dict(name="LIM1", aa_start=1,  aa_end=55,  color=DOM_COLORS[0]),
            dict(name="LIM2", aa_start=75, aa_end=130, color=DOM_COLORS[1]),
        ],
        region_label="CDS\n(nt 172–725,\naa 6–190)",
        region_color=CDS_CLR,
    ),
]


# ── molecule image (returns numpy array) ───────────────────────────────────
def mol_image_array(smiles, highlight_atoms, size=(600, 420)):
    mol = Chem.MolFromSmiles(smiles)
    Draw.rdDepictor.Compute2DCoords(mol)
    drawer = Draw.MolDraw2DCairo(*size)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 2.2
    opts.minFontSize = 16
    opts.maxFontSize = 22
    atom_set = set(highlight_atoms)
    hi_bonds, hi_bond_col = [], {}
    for b in mol.GetBonds():
        a, bb = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a in atom_set and bb in atom_set:
            hi_bonds.append(b.GetIdx())
            hi_bond_col[b.GetIdx()] = (0.79, 0.25, 0.19)
    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlight_atoms,
        highlightBonds=hi_bonds,
        highlightAtomColors={i: (0.79, 0.25, 0.19) for i in highlight_atoms},
        highlightBondColors=hi_bond_col,
        highlightAtomRadii={i: 0.44 for i in highlight_atoms},
    )
    drawer.FinishDrawing()
    from PIL import Image
    img = Image.open(io.BytesIO(drawer.GetDrawingText()))
    return np.array(img)


# ── draw bars ──────────────────────────────────────────────────────────────
def draw_bars(ax, case):
    gene_sel, gene_rnd = case["gene_sel"], case["gene_rnd"]
    frag_sel, frag_rnd = case["frag_sel"], case["frag_rnd"]
    x = np.array([0, 1])
    w = 0.32

    bars_sel = ax.bar(x - w / 2, [gene_sel, frag_sel], w,
                      color=[GENE_CLR, FRAG_CLR],
                      edgecolor=INK, linewidth=0.5, zorder=3)
    bars_rnd = ax.bar(x + w / 2, [gene_rnd, frag_rnd], w,
                      color=RND_GREY,
                      edgecolor=INK, linewidth=0.5, zorder=3)

    ymax = max(gene_sel, frag_sel, gene_rnd, frag_rnd) * 1.35
    ymax = max(ymax, 0.5)
    ax.set_ylim(0, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(["mRNA\nsegment", "chem.\nfragment"], fontsize=7.5)
    ax.set_ylabel("|Δlogit|", fontsize=8)
    ax.tick_params(axis="y", labelsize=8, length=2)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(AXIS_CLR)
    ax.spines["bottom"].set_color(AXIS_CLR)

    # value labels
    for i, val in enumerate([gene_sel, frag_sel]):
        ax.text(i - w / 2, val + ymax * 0.025, f"{val:.3f}",
                ha="center", fontsize=6.8, fontweight="bold", color=INK)
    for i, val in enumerate([gene_rnd, frag_rnd]):
        ax.text(i + w / 2, val + ymax * 0.025, f"{val:.3f}",
                ha="center", fontsize=6.5, color=MUTED)

    # ratio annotations
    for i, (sel, rnd) in enumerate([(gene_sel, gene_rnd), (frag_sel, frag_rnd)]):
        ratio = sel / rnd if rnd > 0 else float("inf")
        if ratio < 20:
            ratio_str = f"{ratio:.1f}×"
        else:
            ratio_str = f"{ratio:.0f}×"
        ax.text(i, ymax * 0.97, ratio_str,
                ha="center", va="top", fontsize=7,
                color=[GENE_CLR, FRAG_CLR][i], fontweight="bold")

    # legend only on first row
    if case["label"] == "A":
        ax.legend(
            handles=[
                mpatches.Patch(color=INK, label="selected"),
                mpatches.Patch(color=RND_GREY, label="random"),
            ],
            fontsize=7, frameon=False, loc="upper right",
            bbox_to_anchor=(1.02, 1.18), ncol=2,
        )


# ── draw gene track ────────────────────────────────────────────────────────
def draw_gene_track(ax, case):
    seq_len = case["seq_len"]
    cds_start = case["cds_start"]
    cds_len = case["cds_len"]
    domains = case["domains"]
    sel_start, sel_end = case["gene_region"]

    MODEL_WIN = 2005
    x_max = min(seq_len + 50, max(MODEL_WIN + 50, sel_end + 200))

    ax.set_xlim(-60, x_max)
    ax.set_ylim(-0.15, 1.0)
    ax.axis("off")

    y_backbone = 0.62
    track_h = 0.10

    # backbone (full sequence)
    ax.fill_between([0, min(seq_len, x_max)], y_backbone - track_h / 2,
                    y_backbone + track_h / 2, color="#DEDAD4", zorder=1)

    # model window boundary
    win_end = min(MODEL_WIN, x_max)
    ax.axvline(win_end, color="#C0B8A8", lw=0.8, ls="--", zorder=2)
    if win_end < x_max - 80:
        ax.text(win_end + 15, y_backbone + track_h / 2 + 0.06,
                "model\nwindow", fontsize=6, color=MUTED, va="bottom")

    # CDS block
    if cds_start is not None:
        cds_end = (cds_start + cds_len) if cds_len else x_max
        cds_end = min(cds_end, x_max)
        ax.fill_between([cds_start, cds_end], y_backbone - track_h / 2,
                        y_backbone + track_h / 2, color=CDS_CLR, alpha=0.5, zorder=2)
        ax.text(cds_start + 2, y_backbone - track_h / 2 - 0.07,
                "CDS", fontsize=6, color="#4A7A90", va="top")

    # domain blocks
    if domains:
        dom_y = y_backbone - 0.28
        for d in domains:
            d_start = cds_start + (d["aa_start"] - 1) * 3
            d_end   = cds_start + d["aa_end"] * 3
            ax.fill_between([d_start, d_end], dom_y - 0.06, dom_y + 0.06,
                             color=d["color"], alpha=0.85, zorder=3)
            mid = (d_start + d_end) / 2
            ax.text(mid, dom_y - 0.09, d["name"],
                    ha="center", va="top", fontsize=6.5,
                    color=d["color"], fontweight="bold")
        ax.text(-55, dom_y, "Domains", fontsize=6.5, color=MUTED,
                va="center", ha="left")

    # selected region
    ax.fill_between([sel_start, sel_end],
                    y_backbone - track_h / 2 - 0.03,
                    y_backbone + track_h / 2 + 0.03,
                    color=SEL_RED, alpha=0.88, zorder=4)

    # annotation label for selected region
    mid_sel = (sel_start + sel_end) / 2
    label_y = y_backbone + track_h / 2 + 0.20
    ax.annotate(
        case["region_label"],
        xy=(mid_sel, y_backbone + track_h / 2 + 0.03),
        xytext=(mid_sel, label_y),
        ha="center", va="bottom", fontsize=7,
        color=SEL_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=SEL_RED, lw=0.8),
    )

    # x-axis ticks
    tick_step = 500 if x_max > 1500 else 250
    ticks = list(range(0, int(x_max) + 1, tick_step))
    for t in ticks:
        ax.plot([t, t], [y_backbone - track_h / 2 - 0.02,
                         y_backbone - track_h / 2 + 0.02],
                color=AXIS_CLR, lw=0.7, zorder=5)
        ax.text(t, y_backbone - track_h / 2 - 0.05,
                str(t), ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.text(x_max * 0.98, y_backbone - track_h / 2 - 0.05,
            "nt", ha="right", va="top", fontsize=6.5, color=MUTED)


# ── main figure ────────────────────────────────────────────────────────────
def make_figure(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # pre-render molecule images
    mol_imgs = []
    for case in CASES:
        arr = mol_image_array(case["smiles"], case["highlight_atoms"])
        mol_imgs.append(arr)

    fig = plt.figure(figsize=(14.0, 9.6), facecolor=BG)

    # outer grid: 3 rows, 1 col with spacing
    outer_gs = fig.add_gridspec(3, 1, hspace=0.38,
                                left=0.04, right=0.98,
                                top=0.97, bottom=0.04)

    for row_i, (case, mol_arr) in enumerate(zip(CASES, mol_imgs)):
        inner = outer_gs[row_i].subgridspec(
            1, 3,
            width_ratios=[1.10, 0.72, 1.18],
            wspace=0.22,
        )

        # ── row label ──
        ax_lbl = fig.add_subplot(outer_gs[row_i])
        ax_lbl.axis("off")
        ax_lbl.text(-0.028, 0.88, case["label"],
                    transform=ax_lbl.transAxes,
                    fontsize=15, fontweight="bold", color=INK, va="top")
        ax_lbl.text(0.0, 0.99, case["title"],
                    transform=ax_lbl.transAxes,
                    fontsize=9.5, fontweight="bold", color=INK, va="top")
        ax_lbl.text(0.0, 0.88, case["subtitle"],
                    transform=ax_lbl.transAxes,
                    fontsize=8, color=MUTED, va="top")

        # ── Panel 1: molecule ──
        ax_mol = fig.add_subplot(inner[0, 0])
        ax_mol.imshow(mol_arr, aspect="auto")
        ax_mol.axis("off")
        ax_mol.text(0.5, -0.04, case["mol_caption"],
                    transform=ax_mol.transAxes,
                    ha="center", va="top", fontsize=7, color=SEL_RED,
                    style="italic")

        # ── Panel 2: bars ──
        ax_bar = fig.add_subplot(inner[0, 1])
        draw_bars(ax_bar, case)

        # ── Panel 3: gene track ──
        ax_gene = fig.add_subplot(inner[0, 2])
        draw_gene_track(ax_gene, case)

    # shared legend for track colors (bottom of figure)
    handles = [
        mpatches.Patch(color="#DEDAD4", label="full mRNA"),
        mpatches.Patch(color=CDS_CLR, alpha=0.5, label="CDS"),
        mpatches.Patch(color=SEL_RED, alpha=0.88, label="selected region"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               fontsize=8, frameon=False,
               bbox_to_anchor=(0.72, 0.005))

    for fmt in ("png", "pdf"):
        out = out_dir / f"fig5_composite_cases.{fmt}"
        fig.savefig(out, dpi=300, bbox_inches="tight",
                    facecolor=BG)
        print(f"Wrote: {out}")
    plt.close(fig)


if __name__ == "__main__":
    out_dir = Path(
        "/home/data/jiangyun/cgi_data_pipeline6"
        "/main_model_exp15_01/cv5_explain/four_quadrant_figures"
    )
    make_figure(out_dir)
