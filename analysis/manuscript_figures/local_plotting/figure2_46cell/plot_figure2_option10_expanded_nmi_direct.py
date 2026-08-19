#!/usr/bin/env python3
"""Redraw the selected 46-cell Figure 2 with DiRECT as the display name.

This keeps the option-10 data, geometry, colors and internal frozen identifiers
unchanged.  It writes a new PDF/SVG pair and never overwrites the DIRECT-named
source figure.
"""
from __future__ import annotations

from matplotlib.text import Text
import matplotlib.pyplot as plt
import pandas as pd

import plot_figure2_option10_expanded_nmi as source


OUT_STEM = "figure2_46cell_option10_expanded_nmi_DiRECT"


def main() -> None:
    original_set_text = Text.set_text

    def direct_set_text(self: Text, text) -> None:
        if isinstance(text, str):
            text = text.replace("DIRECT", "DiRECT")
        original_set_text(self, text)

    Text.set_text = direct_set_text
    try:
        source.style()
        benchmark = pd.read_csv(source.HERE / "data" / "core4_method_benchmark.csv")
        fold = pd.read_csv(source.HERE / "data" / "direct_46cell_fold_metrics.csv")
        summary = pd.read_csv(source.HERE / "data" / "direct_46cell_summary.csv")
        source.OUTPUT.mkdir(exist_ok=True)

        fig = plt.figure(figsize=(13.6, 13.1), facecolor="white")
        outer = fig.add_gridspec(
            4, 1, height_ratios=[1.0, 1.0, 2.6, 1.05],
            left=0.105, right=0.985, top=0.925, bottom=0.055, hspace=0.37,
        )
        axes_a = source.base.overall_benchmark(fig, outer[0], benchmark)
        axes_b = source.representative_landscapes(fig, outer[1], benchmark)
        axes_c = source.complete_cell_profiles(fig, outer[2], fold)
        lower = outer[3].subgridspec(
            1, 3, width_ratios=[0.82, 1.12, 1.22], wspace=0.35
        )
        ax_d = fig.add_subplot(lower[0])
        source.coverage_ecdf(ax_d, fold)
        axes_e = source.scale_dependence(fig, lower[1], summary)
        axes_f = source.stability_views(fig, lower[2], fold)

        source.base.category_legend(fig)
        source.header(fig, axes_a[0], "a", "Overall multi-metric benchmark", dy=0.024)
        source.header(fig, axes_b[0], "b", "Representative cell-line landscapes", dy=0.020)
        source.header(fig, axes_c[0], "c", "Complete 46-cell performance atlas")
        source.header(fig, ax_d, "d", "Performance coverage")
        source.header(fig, axes_e[0], "e", "Dependence on evaluation scale")
        source.header(fig, axes_f[0], "f", "Fold and training stability")

        for ext in ("pdf", "svg"):
            path = source.OUTPUT / f"{OUT_STEM}.{ext}"
            fig.savefig(path, facecolor="white")
            print(f"Wrote {path}")
        plt.close(fig)
    finally:
        Text.set_text = original_set_text


if __name__ == "__main__":
    main()
