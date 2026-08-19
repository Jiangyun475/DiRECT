#!/usr/bin/env python3
"""Draw the audited 78-event literature-concordance figure for publication.

The audited data and visual encodings are inherited from the frozen v4 version.
This wrapper removes the redundant whole-figure title, standardizes panel-title
typography, uses the paper-facing DIRECT name, and exports high-resolution files.
"""
from __future__ import annotations

from matplotlib.text import Text

import plot_figure6_literature_concordance_v4_filtered78_dataonly as dataonly


v4 = dataonly.v4
v4.OUT_BASENAME = "figure6_literature_concordance_v4_filtered78_readable"

PANEL_TITLES = {
    "Evidence-filtered literature mRNA direction events",
    "Direction-level agreement between literature and DIRECT",
    "Concordance estimates across directions and cell lines",
}

# Figure-coordinate anchors for a consistent panel-header grid.  Each panel
# letter and its descriptive title share one baseline, and every pair uses the
# same 0.040-wide horizontal interval.
PANEL_HEADER_LAYOUT = {
    "a": {
        "label": (0.028, 0.865),
        "title": (0.068, 0.865),
        "text": "Evidence-filtered literature mRNA direction events",
    },
    "b": {
        "label": (0.548, 0.865),
        "title": (0.588, 0.865),
        "text": "Direction-level agreement between literature and DIRECT",
    },
    "c": {
        "label": (0.028, 0.478),
        "title": (0.068, 0.478),
        "text": "Concordance estimates across directions and cell lines",
    },
}


def readable_size(size: float) -> float:
    if size <= 7.3:
        return 8.2
    if size <= 7.8:
        return 8.5
    if size <= 8.2:
        return 8.8
    if size <= 8.8:
        return 9.2
    return size


def normalize_text(fig) -> None:
    """Apply one deterministic type scale after every text object exists."""
    for item in fig.findobj(match=Text):
        text = item.get_text().replace("DIRECT", "DIRECT").replace("DiRECT", "DIRECT")
        if text == (
            "Strict evidence criteria\n"
            "exact cell line\n"
            "single compound\n"
            "mRNA-level gene-specific up/down\n"
            "valid structure\n"
            "predictable gene"
        ):
            text = (
                "Strict evidence criteria\n"
                "exact cell line\n"
                "single compound\n"
                "gene-specific mRNA up/down\n"
                "valid structure\n"
                "predictable gene"
            )
        item.set_text(text)
        item.set_fontsize(readable_size(float(item.get_fontsize())))
        if text in PANEL_TITLES:
            item.set_fontsize(11.5)
            item.set_fontweight("bold")
        elif text in {"a", "b", "c"}:
            item.set_fontsize(12.5)
            item.set_fontweight("bold")


def align_panel_headers(fig) -> None:
    """Place all panel letters and titles on a shared baseline grid."""
    text_items = fig.findobj(match=Text)
    by_text = {item.get_text(): item for item in text_items}
    for label, layout in PANEL_HEADER_LAYOUT.items():
        panel_label = by_text[label]
        panel_title = by_text[layout["text"]]
        panel_label.set_position(layout["label"])
        panel_title.set_position(layout["title"])
        for item in (panel_label, panel_title):
            item.set_verticalalignment("baseline")
            item.set_horizontalalignment("left")


def main() -> None:
    dataonly.validate_audited_data()
    v4.mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "figure.dpi": 180,
            "savefig.dpi": 600,
        }
    )

    df = v4.load_data()
    v4.write_source_data(df)
    fig = v4.plt.figure(figsize=(11.1, 7.85), facecolor="white")
    v4.draw_panel_a(fig, df)
    v4.draw_panel_b(fig, df)
    v4.draw_panel_c(fig, df)
    fig.text(
        0.5,
        0.040,
        "High-confidence, evidence-filtered exploratory concordance set; intended as an external biological consistency check rather than an exhaustive benchmark.",
        fontsize=8.8,
        color=v4.PAL["muted"],
        ha="center",
        va="center",
    )
    normalize_text(fig)
    align_panel_headers(fig)

    for out_dir in [v4.FIG_DIR, v4.DRAFT_DIR]:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = out_dir / v4.OUT_BASENAME
        common = {"bbox_inches": "tight", "pad_inches": 0.055, "facecolor": "white"}
        fig.savefig(stem.with_suffix(".png"), dpi=600, **common)
        fig.savefig(stem.with_suffix(".tiff"), dpi=600, **common)
        fig.savefig(stem.with_suffix(".svg"), **common)
        fig.savefig(stem.with_suffix(".pdf"), **common)
    v4.plt.close(fig)
    print(f"wrote {v4.FIG_DIR / (v4.OUT_BASENAME + '.png')}")
    print(f"wrote {v4.DRAFT_DIR / (v4.OUT_BASENAME + '.png')}")


if __name__ == "__main__":
    main()
