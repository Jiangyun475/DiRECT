#!/usr/bin/env python3
"""Create Figure 1 schematic for the NMIv3 Results rewrite."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, xy, width, height, text, fc="#f7f7f7", ec="#222222", fontsize=9):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#111111",
        wrap=True,
    )
    return patch


def arrow(ax, start, end, color="#333333", lw=1.4, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(12.8, 6.6))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(0.25, 6.25, "Figure 1 | Compound-conditioned transcript reading for response-direction prediction", fontsize=13, weight="bold")

    # Panel labels.
    ax.text(0.35, 5.65, "A  Task", fontsize=11, weight="bold")
    ax.text(3.25, 5.65, "B  DIRECT forward path", fontsize=11, weight="bold")
    ax.text(9.45, 5.65, "C  Perturbation-tested explanation", fontsize=11, weight="bold")

    # Panel A.
    box(ax, (0.35, 4.75), 1.85, 0.58, "SMILES\ncompound", "#e9f2ff", "#2f5f9f")
    box(ax, (0.35, 3.88), 1.85, 0.58, "Transcript\nsequence", "#eef8ee", "#3a7d44")
    box(ax, (0.35, 3.01), 1.85, 0.58, "Cell line", "#fff4df", "#9a6a1f")
    box(ax, (0.35, 1.92), 1.85, 0.68, "Response direction\nup or down", "#f3e8ff", "#6b3fa0")
    arrow(ax, (2.22, 5.04), (3.05, 4.92))
    arrow(ax, (2.22, 4.17), (3.05, 4.32))
    arrow(ax, (2.22, 3.30), (3.05, 3.70))

    # Panel B compound branch.
    box(ax, (3.2, 4.65), 1.6, 0.58, "Molecular\ngraph", "#e9f2ff", "#2f5f9f")
    box(ax, (5.05, 4.65), 1.65, 0.58, "Graph\nencoder", "#e9f2ff", "#2f5f9f")
    box(ax, (6.95, 4.65), 1.65, 0.58, "Compound slots\nR = 8", "#e9f2ff", "#2f5f9f")
    arrow(ax, (4.80, 4.94), (5.05, 4.94))
    arrow(ax, (6.70, 4.94), (6.95, 4.94))

    # Panel B gene branch.
    box(ax, (3.2, 3.45), 1.6, 0.58, "2,000 nt\ntranscript", "#eef8ee", "#3a7d44")
    box(ax, (5.05, 3.45), 1.65, 0.58, "6-mer tokens\nCNN backbone", "#eef8ee", "#3a7d44")
    box(ax, (6.95, 3.45), 1.65, 0.58, "Token-level\nfeatures", "#eef8ee", "#3a7d44")
    arrow(ax, (4.80, 3.74), (5.05, 3.74))
    arrow(ax, (6.70, 3.74), (6.95, 3.74))

    # Router and prediction.
    box(ax, (4.45, 2.28), 2.15, 0.68, "Compound-conditioned\nproposal router", "#fff4df", "#9a6a1f")
    box(ax, (6.95, 2.28), 1.65, 0.68, "Selected\nwindows", "#fff4df", "#9a6a1f")
    box(ax, (5.85, 1.15), 2.25, 0.70, "Low-rank\nperturbation operator", "#f3e8ff", "#6b3fa0")
    box(ax, (8.55, 1.15), 1.25, 0.70, "Logit", "#f3e8ff", "#6b3fa0")
    arrow(ax, (7.78, 4.65), (5.60, 2.96), rad=0.06)
    arrow(ax, (7.78, 3.45), (5.70, 2.96), rad=-0.04)
    arrow(ax, (6.60, 2.62), (6.95, 2.62))
    arrow(ax, (7.78, 2.28), (6.98, 1.85))
    arrow(ax, (7.78, 4.65), (7.15, 1.85), rad=-0.10)
    arrow(ax, (8.10, 1.50), (8.55, 1.50))

    # Panel C masking.
    box(ax, (9.55, 4.55), 2.25, 0.64, "Selected transcript\nwindow mask", "#fff4df", "#9a6a1f")
    box(ax, (9.55, 3.60), 2.25, 0.64, "Selected atom or\nfragment mask", "#e9f2ff", "#2f5f9f")
    box(ax, (9.55, 2.40), 2.25, 0.64, "Matched random\nmask", "#f2f2f2", "#555555")
    box(ax, (9.55, 1.18), 2.25, 0.72, "Compare logit drop\nselected vs random", "#f3e8ff", "#6b3fa0")
    arrow(ax, (10.68, 4.55), (10.68, 4.24))
    arrow(ax, (10.68, 3.60), (10.68, 3.04))
    arrow(ax, (10.68, 2.40), (10.68, 1.90))

    ax.text(
        3.25,
        0.35,
        "The model exposes transcript regions and chemical substructures in the forward path; faithfulness is tested by input masking, not by treating attention weights as mechanism.",
        fontsize=9,
        color="#333333",
    )

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"figure1_model_overview.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
