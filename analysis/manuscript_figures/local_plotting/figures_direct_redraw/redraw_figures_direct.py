#!/usr/bin/env python3
"""Redraw the draft's Figures 3 and 6 with DiRECT as the display name.

The frozen source data and internal method/column identifiers are intentionally
left unchanged.  Only reader-visible text is renamed from DIRECT to DiRECT.
The legacy disk is read-only; all outputs are written beside this script.

The selected Figure 2 is the later 46-cell option-10 figure and is rebuilt by
``figure2_46cell/plot_figure2_option10_expanded_nmi_direct.py``.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_direct_redraw")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg_cache_direct_redraw")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import pandas as pd


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs"
OLD_P0 = Path(
    "/mnt/old_disk/jiangyun/cgi_data_pipeline7/05_BASELINES_ABLATIONS/p0_sota"
)
OLD_FIG6 = OLD_P0 / "figure6_literature_concordance"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def save_figure(fig: plt.Figure, stem: Path, *, dpi: int = 600, tight: bool = True) -> None:
    kwargs = {"bbox_inches": "tight", "pad_inches": 0.02} if tight else {}
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, **kwargs)
    fig.savefig(stem.with_suffix(".pdf"), **kwargs)
    fig.savefig(stem.with_suffix(".svg"), **kwargs)


def redraw_figure2() -> None:
    legacy = load_module("legacy_figure2", OLD_P0 / "plot_figure2_model_comparison.py")
    legacy.DATA_DIR = OLD_P0 / "figure2_model_comparison"
    legacy.LABELS["DIRECT"] = "DiRECT"

    # The legacy legend and one cell-line annotation use literal text rather
    # than LABELS, so replace visible text while artists are being created.
    original_set_text = Text.set_text

    def direct_set_text(self: Text, text) -> None:
        if isinstance(text, str):
            text = text.replace("DIRECT", "DiRECT")
        original_set_text(self, text)

    Text.set_text = direct_set_text
    try:
        long, delta_summary = legacy.load_tables()
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
                "font.size": 7.0,
                "axes.titlesize": 8.0,
                "axes.labelsize": 7.4,
                "xtick.labelsize": 6.8,
                "ytick.labelsize": 6.8,
                "legend.fontsize": 7.2,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
                "axes.linewidth": 0.70,
            }
        )
        fig = plt.figure(figsize=(7.20, 5.25), constrained_layout=False)
        gs_top = fig.add_gridspec(1, 1, left=0.170, right=0.982, top=0.815, bottom=0.585)
        gs_bottom = fig.add_gridspec(
            1, 2, width_ratios=[1.52, 0.90], left=0.064, right=0.978,
            top=0.440, bottom=0.105, wspace=0.28
        )
        legacy.plot_overall_multimetric(fig, gs_top[0, 0], long)
        legacy.plot_cell_line_landscapes(fig, gs_bottom[0, 0], long)
        ax_c = fig.add_subplot(gs_bottom[0, 1])
        legacy.plot_consistency_cards(ax_c, delta_summary)
        legacy.add_marker_legend(fig)
        legacy.add_panel_header(fig, 0.016, 0.875, "a", "Overall multi-metric benchmark")
        legacy.add_panel_header(fig, 0.016, 0.505, "b", "Cell-line performance landscape")
        legacy.add_panel_header(fig, ax_c.get_position().x0 - 0.035, 0.505, "c", "Paired consistency")
        save_figure(fig, OUTPUT / "Figure2_DiRECT")
        plt.close(fig)
    finally:
        Text.set_text = original_set_text


def redraw_figure3() -> None:
    sys.path.insert(0, str(OLD_P0))
    try:
        legacy = load_module(
            "legacy_figure3",
            OLD_P0 / "plot_figure3_gpt_template_real_data_v7.py",
        )
    finally:
        sys.path.remove(str(OLD_P0))

    original_set_text = Text.set_text

    def direct_set_text(self: Text, text) -> None:
        if isinstance(text, str):
            text = text.replace("DIRECT", "DiRECT")
        original_set_text(self, text)

    Text.set_text = direct_set_text
    try:
        legacy.apply_style()
        data, _gene_id, _auxiliary = legacy.source.load_locked_data()
        macro, deltas, summary = legacy.source.build_output_tables(data)

        fig = plt.figure(figsize=(7.55, 4.23), facecolor="white")
        outer = fig.add_gridspec(1, 2, width_ratios=[0.47, 0.53])
        left = outer[0, 0].subgridspec(1, 2, width_ratios=[0.76, 0.24], wspace=0.12)
        right = outer[0, 1].subgridspec(1, 2, wspace=0.36)
        ax_a = fig.add_subplot(left[0, 0])
        ax_delta = fig.add_subplot(left[0, 1], sharey=ax_a)
        ax_b1 = fig.add_subplot(right[0, 0])
        ax_b2 = fig.add_subplot(right[0, 1])
        fig.subplots_adjust(left=0.13, right=0.975, top=0.79, bottom=0.19, wspace=0.40)
        for panel_a_axis in (ax_a, ax_delta):
            pos = panel_a_axis.get_position()
            panel_a_axis.set_position([pos.x0, pos.y0, pos.width, 0.855 - pos.y0])

        fig.text(0.018, 0.945, "a", ha="left", va="top", fontsize=9.5, fontweight="bold", color=legacy.INK)
        fig.text(0.055, 0.945, "Interaction-structure controls", ha="left", va="top", fontsize=8.2, fontweight="bold", color=legacy.INK)
        fig.text(0.525, 0.945, "b", ha="left", va="top", fontsize=9.5, fontweight="bold", color=legacy.INK)
        fig.text(0.582, 0.945, "Fold-matched AUROC differences", ha="left", va="top", fontsize=8.2, fontweight="bold", color=legacy.INK)

        interaction_macro = macro.loc[macro["method"].isin(legacy.METHODS)].copy()
        legacy.draw_panel_a(ax_a, ax_delta, interaction_macro)
        legacy.draw_gain_axis(
            ax_b1, deltas, summary,
            comparison="Bilinear interaction − Matched concat",
            title_color=legacy.BILINEAR, show_ylabel=True,
        )
        legacy.draw_gain_axis(
            ax_b2, deltas, summary,
            comparison="DIRECT − Bilinear interaction",
            title_color=legacy.DIRECT, show_ylabel=False,
        )
        fold_handle = Line2D(
            [0], [0], marker="o", linestyle="", markerfacecolor=legacy.RAW_FACE,
            markeredgecolor=legacy.RAW_EDGE, markeredgewidth=0.45, markersize=4.6,
            label="Fold (compound-disjoint; n = 5)",
        )
        mean_handle = Line2D(
            [0], [0], marker="D", linestyle="", markerfacecolor="#777777",
            markeredgecolor="white", markeredgewidth=0.55, markersize=5.8,
            label="Mean across folds",
        )
        fig.legend(
            handles=[fold_handle, mean_handle], loc="lower center",
            bbox_to_anchor=(0.735, 0.055), ncol=2, fontsize=6.1,
            handletextpad=0.45, columnspacing=1.8,
        )
        save_figure(fig, OUTPUT / "Figure3_DiRECT")
        plt.close(fig)
    finally:
        Text.set_text = original_set_text


def redraw_figure6() -> None:
    script_dir = OLD_FIG6 / "scripts"
    sys.path.insert(0, str(script_dir))
    try:
        v4 = load_module(
            "plot_figure6_literature_concordance_v4",
            script_dir / "plot_figure6_literature_concordance_v4.py",
        )
    finally:
        sys.path.remove(str(script_dir))

    v4.INPUT = (
        OLD_P0.parent / "paper_me/SI_literature_validation_90"
        / "rebuild_20260723/filtered_original90_78/original90_filtered_78_scored.csv"
    )
    v4.FIG_DIR = OUTPUT
    v4.DRAFT_DIR = OUTPUT
    v4.OUT_BASENAME = "Figure6_DiRECT"

    # Retain the readability adjustment used by the draft, but do not inherit
    # its oversized 8--11 pt substitutions: those clip panel b at the right
    # edge.  Only genuinely small labels are lifted to a readable minimum.
    original_set_fontsize = Text.set_fontsize
    original_set_text = Text.set_text

    def readable_fontsize(self: Text, fontsize) -> None:
        if isinstance(fontsize, (int, float)):
            size = float(fontsize)
            if size <= 7.3:
                fontsize = 7.8
            elif size <= 7.8:
                fontsize = 8.0
        original_set_fontsize(self, fontsize)

    def direct_set_text(self: Text, text) -> None:
        if isinstance(text, str):
            text = text.replace("DIRECT", "DiRECT")
            text = text.replace(
                "mRNA-level gene-specific up/down", "gene-specific mRNA up/down"
            )
        original_set_text(self, text)

    Text.set_fontsize = readable_fontsize
    Text.set_text = direct_set_text
    try:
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
                "figure.dpi": 150,
            }
        )
        df = v4.load_data()
        v4.write_source_data(df)
        fig = plt.figure(figsize=(11.1, 7.85), facecolor="white")
        fig.text(
            0.5, 0.965,
            "Figure 6. Exploratory literature-concordance analysis of "
            "DiRECT-predicted response directions",
            fontsize=13.5, fontweight="bold", ha="center", va="top",
            color=v4.PAL["ink"],
        )
        v4.draw_panel_a(fig, df)
        v4.draw_panel_b(fig, df)
        v4.draw_panel_c(fig, df)
        for artist in fig.texts:
            if artist.get_text().startswith("Direction-level agreement between"):
                artist.set_x(0.775)
                artist.set_ha("center")
                artist.set_fontsize(9.2)
        fig.text(
            0.5, 0.040,
            "High-confidence, evidence-filtered exploratory concordance set; "
            "intended as an external biological consistency check rather than "
            "an exhaustive benchmark.",
            fontsize=8.2, color=v4.PAL["muted"], ha="center", va="center",
        )
        save_figure(fig, OUTPUT / "Figure6_DiRECT", dpi=300, tight=False)
        plt.close(fig)
    finally:
        Text.set_fontsize = original_set_fontsize
        Text.set_text = original_set_text


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    redraw_figure3()
    redraw_figure6()
    for stem in ["Figure3_DiRECT", "Figure6_DiRECT"]:
        print(OUTPUT / f"{stem}.pdf")
        print(OUTPUT / f"{stem}.svg")
        print(OUTPUT / f"{stem}.png")


if __name__ == "__main__":
    main()
