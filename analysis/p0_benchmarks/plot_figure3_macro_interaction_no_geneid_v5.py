#!/usr/bin/env python3
"""Two-panel derivative of the refined Figure 3 with Gene-ID controls removed."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib.pyplot as plt

import plot_figure3_macro_interaction_geneid as source
import plot_figure3_macro_interaction_geneid_v2_refined as refined


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figure3_ablation"
OUT_STEM = FIG_DIR / "figure3_macro_interaction_no_geneid_v5"
OUT_A = FIG_DIR / "figure3_macro_interaction_no_geneid_v5_panel_a_source.csv"
OUT_B = FIG_DIR / "figure3_macro_interaction_no_geneid_v5_panel_b_source.csv"
OUT_SUMMARY = FIG_DIR / "figure3_macro_interaction_no_geneid_v5_paired_summary.csv"


def draw_panel_a(ax: plt.Axes, macro) -> None:
    refined.panel_heading(ax, "a", "Macro-level architecture controls", x=-0.96)
    macro_idx = macro.set_index("method")
    methods = [
        "DIRECT",
        "Bilinear interaction",
        "Matched concat",
        "No operator",
        "Morgan fingerprint encoder",
    ]
    positions = {
        "DIRECT": 4.6,
        "Bilinear interaction": 3.6,
        "Matched concat": 2.6,
        "No operator": 1.6,
        "Morgan fingerprint encoder": 0.15,
    }
    labels = {"Morgan fingerprint encoder": "Morgan fingerprint"}

    for method in methods:
        rec = macro_idx.loc[method]
        mean = float(rec["mean_auroc"])
        delta = float(rec["delta_vs_direct"])
        y = positions[method]
        ax.scatter(
            mean,
            y,
            s=66 if method == "DIRECT" else 57,
            marker="o",
            facecolor=refined.METHOD_COLORS[method],
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
        delta_text = "reference" if method == "DIRECT" else refined.format_four_decimals(delta)
        ax.text(
            1.12,
            y,
            delta_text,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6.2,
            color=refined.INK,
            clip_on=False,
        )

    ax.text(
        1.05,
        5.12,
        r"$\Delta$ vs DIRECT",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color=refined.INK,
        clip_on=False,
    )
    ax.set_yticks([positions[m] for m in methods])
    ax.set_yticklabels([labels.get(m, m) for m in methods])
    ax.tick_params(axis="y", length=0, pad=6)
    for tick, method in zip(ax.get_yticklabels(), methods, strict=True):
        tick.set_color(refined.METHOD_COLORS[method])
        tick.set_fontweight("bold")

    refined.draw_group_bracket(ax, y_top=4.88, y_bottom=1.32, label="Interaction\nstructure")
    refined.draw_group_bracket(ax, y_top=0.48, y_bottom=-0.18, label="Input\nrepresentation")
    ax.axhline(0.88, color="#A7A7A7", linewidth=0.55, linestyle=(0, (2.5, 2.5)), xmin=-1.10, xmax=1.30, clip_on=False)

    ax.set_xlim(0.84, 0.92)
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92])
    ax.set_ylim(-0.48, 5.40)
    ax.set_xlabel("Mean AUROC", fontweight="bold")
    refined.clean_axis(ax, grid_axis="x")


def save_all(fig: plt.Figure) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_STEM.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.045)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.045)
    fig.savefig(
        OUT_STEM.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.045,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    refined.apply_style()
    data, _gene_id, _auxiliary = source.load_locked_data()
    macro, _deltas, summary = source.build_output_tables(data)

    fig = plt.figure(figsize=(7.35, 3.80), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[0.48, 0.52])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.265, right=0.965, top=0.88, bottom=0.15, wspace=0.82)

    draw_panel_a(ax_a, macro)
    trajectories = refined.draw_panel_b(ax_b, data, summary)
    save_all(fig)
    plt.close(fig)

    keep = ["DIRECT", "Bilinear interaction", "Matched concat", "No operator", "Morgan fingerprint encoder"]
    macro.loc[macro["method"].isin(keep)].to_csv(OUT_A, index=False)
    trajectories.to_csv(OUT_B, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print(OUT_STEM.with_suffix(".png"))
    print(OUT_STEM.with_suffix(".pdf"))
    print(OUT_STEM.with_suffix(".svg"))
    print(OUT_A)
    print(OUT_B)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
