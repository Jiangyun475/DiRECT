#!/usr/bin/env python3
"""Render NMI-style polished manuscript figures from source tables.

The script keeps the original scientific panel logic but applies one restrained
Nature Machine Intelligence-style visual system across Figures 2-5.
"""

from __future__ import annotations

import importlib
import os
import sys
import base64
import colorsys
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-cache")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
P0 = ROOT / "05_BASELINES_ABLATIONS/p0_sota"
DRAFT = P0 / "manuscript_initial_draft_figures"
OUT = DRAFT / "polished_semantic_v6_min3"
OUT.mkdir(parents=True, exist_ok=True)

FIG5 = (
    P0
    / "figure5_redesign_storyboard"
    / "figure5_v7_fragment_explanation_external_audit"
)
FIG5_SCRIPTS = FIG5 / "scripts"

for path in [str(P0), str(FIG5_SCRIPTS)]:
    if path not in sys.path:
        sys.path.insert(0, path)


PRIMARY = "#0072B2"
SELECTED = "#D55E00"
CONTROL = "#7A7A7A"
SECONDARY = "#E69F00"
SECONDARY_SOFT = "#C8B58A"
LIGHT_CONTROL = "#BDBDBD"
VERY_LIGHT_CONTROL = "#D9D9D9"
GREEN_ANNOTATION = "#009E73"
PURPLE_ANNOTATION = "#CC79A7"
SKY_BLUE = "#56B4E9"
STRUCTURAL_REF = "#999999"


NMI = {
    "ink": "#222831",
    "muted": "#5B6472",
    "axis": "#6B7280",
    "grid": "#E7ECF2",
    "baseline_dark": CONTROL,
    "baseline_mid": LIGHT_CONTROL,
    "baseline_soft": "#DADADA",
    "ours_soft": "#B7D8EC",
    "ours": PRIMARY,
    "ours_dark": "#005D91",
    "aqua": "#DCEFF0",
    "teal": GREEN_ANNOTATION,
    "peach": "#EDE5DA",
    "violet": PURPLE_ANNOTATION,
    "neutral_light": LIGHT_CONTROL,
    "neutral_mid": CONTROL,
    "neutral_dark": "#4B4B4B",
    "up": SELECTED,
    "down": PRIMARY,
    "positive": "#2E8B57",
}


def apply_nmi_style(font_size: float = 7.0) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": font_size,
            "axes.titlesize": font_size + 1.0,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size - 0.5,
            "ytick.labelsize": font_size - 0.3,
            "legend.fontsize": font_size - 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.62,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "legend.frameon": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NMI["axis"])
        ax.spines[side].set_linewidth(0.62)
    ax.tick_params(colors=NMI["ink"], width=0.55, length=2.4)
    ax.xaxis.label.set_color(NMI["ink"])
    ax.yaxis.label.set_color(NMI["ink"])
    if grid_axis:
        ax.grid(axis=grid_axis, color=NMI["grid"], linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, letter: str, title: str | None = None, x: float = -0.10, y: float = 1.05) -> None:
    ax.text(
        x,
        y,
        letter.lower(),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=NMI["ink"],
    )
    if title:
        ax.text(
            0.0,
            y,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=NMI["ink"],
        )


def save_all(fig: plt.Figure, stem: str, dpi: int = 600) -> None:
    for ext in ("png", "pdf", "svg"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.045}
        if ext == "png":
            kwargs["dpi"] = dpi
        fig.savefig(OUT / f"{stem}.{ext}", **kwargs)


def parse_mean_err(text: str) -> tuple[float, float]:
    left, right = str(text).split("+/-")
    return float(left.strip()), float(right.strip())


def override_figure2_palette(module) -> None:
    module.COLORS.update(
        {
            "DrugOnly": LIGHT_CONTROL,
            "GeneOnly": LIGHT_CONTROL,
            "RF_ECFP_GeneKmer": LIGHT_CONTROL,
            "XGBoostLight_ECFP_GeneKmer": LIGHT_CONTROL,
            "CIGER_NeuralFP_direction": LIGHT_CONTROL,
            "DeepCE_direction_strictP0": LIGHT_CONTROL,
            "GNN_CNN_Concat": STRUCTURAL_REF,
            "PRNet_direction": CONTROL,
            "DIRECT": PRIMARY,
        }
    )


def set_figure2_panel_b_palette(module) -> None:
    module.COLORS.update(
        {
            "CIGER_NeuralFP_direction": LIGHT_CONTROL,
            "DeepCE_direction_strictP0": LIGHT_CONTROL,
            "GNN_CNN_Concat": LIGHT_CONTROL,
            "PRNet_direction": LIGHT_CONTROL,
            "DIRECT": PRIMARY,
        }
    )


def plot_semantic_consistency_cards(ax: plt.Axes, f2, delta_summary: pd.DataFrame) -> None:
    panel = delta_summary[delta_summary["competitor"].isin(f2.PAIRED_ORDER)].copy()
    panel["competitor"] = pd.Categorical(panel["competitor"], f2.PAIRED_ORDER, ordered=True)
    panel = panel.sort_values("competitor")
    colors = {
        "CIGER_NeuralFP_direction": CONTROL,
        "DeepCE_direction_strictP0": PRIMARY,
        "PRNet_direction": CONTROL,
    }
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.02, 0.98, "c", ha="left", va="top", fontsize=11, fontweight="bold")
    ax.text(0.13, 0.98, "Paired consistency", ha="left", va="top", fontsize=9.2, fontweight="bold")
    ax.text(0.13, 0.86, "Fold-matched AUROC gain", ha="left", va="top", fontsize=7.2, color="#555555")
    y_positions = [0.62, 0.40, 0.18]
    max_gain = 0.020
    for y, method in zip(y_positions, f2.PAIRED_ORDER):
        row = panel[panel["competitor"].astype(str).eq(method)]
        if row.empty:
            continue
        rec = row.iloc[0]
        mean = float(rec["mean_delta_auroc"])
        label = f2.LABELS[method].replace("-NeuralFP", "")
        color = colors[method]
        ax.text(0.13, y, f"vs {label}", ha="left", va="center", fontsize=7.5, color="#333333")
        x0 = 0.36
        width = 0.36 * min(mean / max_gain, 1.0)
        ax.hlines(y, x0, x0 + 0.36, color="#E6E6E6", linewidth=4.0, zorder=1)
        ax.hlines(y, x0, x0 + width, color=color, linewidth=4.0, zorder=2)
        ax.vlines(x0 + width, y - 0.035, y + 0.035, color=color, linewidth=0.9, zorder=3)
        ax.text(
            0.80,
            y,
            f"+{mean:.3f}",
            ha="right",
            va="center",
            fontsize=7.6,
            color="#202020",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        )
        ax.text(0.93, y, "20/20", ha="left", va="center", fontsize=6.8, color="#333333", fontweight="bold")


def render_figure2() -> None:
    f2 = importlib.import_module("plot_figure2_model_comparison")
    override_figure2_palette(f2)
    apply_nmi_style(7.0)

    long, delta_summary = f2.load_tables()
    fig = plt.figure(figsize=(10.8, 7.2), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.30, 0.70],
        height_ratios=[0.82, 1.04],
        left=0.125,
        right=0.975,
        top=0.875,
        bottom=0.10,
        hspace=0.38,
        wspace=0.28,
    )

    f2.plot_overall_multimetric(fig, gs[0, :], long)
    set_figure2_panel_b_palette(f2)
    f2.plot_cell_line_landscapes(fig, gs[1, 0], long)
    ax_c = fig.add_subplot(gs[1, 1])
    plot_semantic_consistency_cards(ax_c, f2, delta_summary)
    fig.suptitle(
        "Figure 2. Chemical cold-start classification performance landscape",
        x=0.105,
        y=0.965,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color=NMI["ink"],
    )
    override_figure2_palette(f2)
    f2.add_marker_legend(fig)
    save_all(fig, "Figure2_model_comparison_NMI_polished", dpi=600)
    plt.close(fig)


def override_figure3_palette(f3, f3v) -> None:
    method_colors = {
        "DIRECT": PRIMARY,
        "Matched concat reference": LIGHT_CONTROL,
        "Morgan fingerprint encoder": LIGHT_CONTROL,
        "Gene-ID operator": LIGHT_CONTROL,
        "No operator": LIGHT_CONTROL,
        "Gene-ID concat": VERY_LIGHT_CONTROL,
    }
    f3.COLORS.update(method_colors)
    f3v.COLORS.update(method_colors)
    aux = {
        "training": (PRIMARY, PRIMARY),
        "routing": (LIGHT_CONTROL, CONTROL),
        "readout": (PRIMARY, PRIMARY),
        "localization": (LIGHT_CONTROL, CONTROL),
    }
    f3.AUXILIARY_COLORS.update(aux)


def set_figure3_panel_b_palette(f3) -> None:
    f3.COLORS.update(
        {
            "DIRECT": PRIMARY,
            "Gene-ID operator": LIGHT_CONTROL,
            "Gene-ID concat": LIGHT_CONTROL,
        }
    )


def render_figure3() -> None:
    f3 = importlib.import_module("plot_figure3_ablation")
    f3v = importlib.import_module("plot_figure3_design_variants")
    override_figure3_palette(f3, f3v)
    apply_nmi_style(7.0)

    source, pair, secondary = f3.load_data()
    fig = plt.figure(figsize=(9.2, 6.1), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.0], width_ratios=[1.02, 0.98])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    fig.subplots_adjust(left=0.16, right=0.98, top=0.91, bottom=0.13, hspace=0.55, wspace=0.48)

    f3v.draw_overall_bar_panel(ax_a, source, title="Core model and controls", show_note=True)
    set_figure3_panel_b_palette(f3)
    f3.draw_panel_b(ax_b, pair)
    f3.draw_panel_c(ax_c, secondary)
    save_all(fig, "Figure3_ablation_NMI_polished", dpi=600)
    plt.close(fig)


def cool_pastelize_image(image: Image.Image) -> Image.Image:
    """Keep the original raster layout; recolor only data elements by panel."""
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba).astype(np.float32) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3:4]
    out = rgb.copy()

    def hex_rgb(hex_color: str) -> np.ndarray:
        h = hex_color.lstrip("#")
        return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)

    selected_rgb = hex_rgb(SELECTED)
    control_rgb = hex_rgb(CONTROL)
    light_control_rgb = hex_rgb(LIGHT_CONTROL)
    primary_rgb = hex_rgb(PRIMARY)
    secondary_rgb = hex_rgb(SECONDARY_SOFT)
    green_rgb = hex_rgb(GREEN_ANNOTATION)
    purple_rgb = hex_rgb(PURPLE_ANNOTATION)

    height, width, _ = rgb.shape
    for y in range(height):
        for x in range(width):
            r, g, b = rgb[y, x]
            h, l, s = colorsys.rgb_to_hls(float(r), float(g), float(b))
            # Leave background, black text, grey axes/gridlines, and anti-aliased text unchanged.
            if s < 0.18 or l > 0.94 or l < 0.10:
                continue
            # Panel a: selected vs matched random.
            if x < width * 0.35:
                if h < 0.13 or h > 0.92:
                    out[y, x] = selected_rgb
                elif 0.48 <= h <= 0.68:
                    out[y, x] = control_rgb
            # Panel b: perturbation type is color; cell line is position only.
            elif x < width * 0.70:
                if 0.18 <= h <= 0.34:
                    out[y, x] = primary_rgb
                elif 0.04 <= h < 0.10:
                    out[y, x] = green_rgb
                elif 0.10 <= h < 0.18:
                    out[y, x] = secondary_rgb
                elif 0.65 <= h <= 0.84:
                    out[y, x] = purple_rgb
            # Panel c: selected plus random gray hierarchy.
            else:
                if h < 0.13 or h > 0.92:
                    out[y, x] = selected_rgb
                elif 0.48 <= h <= 0.68:
                    out[y, x] = control_rgb
                elif 0.18 <= h <= 0.40:
                    out[y, x] = light_control_rgb

    out_rgba = np.concatenate([out, alpha], axis=2)
    return Image.fromarray(np.clip(out_rgba * 255, 0, 255).astype(np.uint8), mode="RGBA")


def save_raster_triplet(image: Image.Image, stem: str) -> None:
    png_path = OUT / f"{stem}.png"
    pdf_path = OUT / f"{stem}.pdf"
    svg_path = OUT / f"{stem}.svg"
    image.save(png_path)
    image.convert("RGB").save(pdf_path, "PDF", resolution=600.0)
    encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
    width, height = image.size
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'  <image href="data:image/png;base64,{encoded}" width="{width}" height="{height}"/>\n'
        f"</svg>\n"
    )
    svg_path.write_text(svg, encoding="utf-8")


def render_figure4() -> None:
    source = P0 / "figure4_perturbation_faithfulness" / "figure4_perturbation_faithfulness.png"
    image = Image.open(source)
    polished = cool_pastelize_image(image)
    save_raster_triplet(polished, "Figure4_perturbation_faithfulness_NMI_polished")


def override_figure5_palette(old_plot, cd_plot) -> None:
    old_plot.COLORS.update(
        {
            "ink": NMI["ink"],
            "muted": NMI["muted"],
            "axis": NMI["axis"],
            "grid": NMI["grid"],
            "up": SELECTED,
            "up_light": SELECTED,
            "down": PRIMARY,
            "same": SELECTED,
            "different": "#C8B58A",
            "random": CONTROL,
            "chembl": NMI["teal"],
            "chembl_light": "#BFE0DD",
            "track": "#EEEEEE",
            "null": LIGHT_CONTROL,
            "ci": "#D7D7D7",
        }
    )
    cd_plot.COLORS.update(
        {
            "ink": NMI["ink"],
            "muted": NMI["muted"],
            "axis": NMI["axis"],
            "grid": NMI["grid"],
            "up": SELECTED,
            "up_light": SELECTED,
            "down": PRIMARY,
            "down_light": "#B7D8EC",
            "track": "#EEEEEE",
        }
    )


def set_figure5_panel_b_palette(old_plot) -> None:
    old_plot.COLORS.update(
        {
            "up_light": SELECTED,
            "same": PRIMARY,
            "track": "#EEEEEE",
        }
    )


def draw_panel_e_semantic(parent: plt.Axes, rows: pd.DataFrame, cd_plot) -> None:
    parent.axis("off")
    cd_plot.panel_title(parent, "E", "External evidence for selected-fragment direction")

    def compact_n(value: float | int) -> str:
        value = int(value)
        if value >= 1000:
            return f"{value / 1000:.1f}k"
        return str(value)

    ax = parent.inset_axes([0.10, 0.33, 0.61, 0.44])
    cd_plot.style_axis(ax)
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=cd_plot.COLORS["axis"], linewidth=0.75, zorder=1)
    ax.axvline(-np.log10(0.05), color=LIGHT_CONTROL, linewidth=0.65, linestyle="--", zorder=1)
    ax.grid(axis="x", color=cd_plot.COLORS["grid"], linewidth=0.55)
    ax.set_axisbelow(True)

    for yy, row in zip(y, rows.itertuples(index=False)):
        matched = float(row.aligned_evidence_score) > 0
        significant = float(row.bh_q) < 0.10
        if matched and significant:
            color = PRIMARY
            face = PRIMARY
            marker = "o"
        elif matched:
            color = SKY_BLUE
            face = "white"
            marker = "o"
        else:
            color = CONTROL
            face = "white"
            marker = "X"
        x = float(row.display_evidence_score)
        if bool(row.evidence_score_capped):
            marker = ">" if x > 0 else "<"
        ax.plot([0, x], [yy, yy], color=color, linewidth=1.8, solid_capstyle="round", alpha=0.88, zorder=2)
        ax.scatter([x], [yy], marker=marker, s=40 if bool(row.evidence_score_capped) else 32, facecolor=face, edgecolor=color, linewidth=0.95, zorder=3)
        if bool(row.evidence_score_capped):
            ax.text(
                x - 0.18 if x > 0 else x + 0.18,
                yy + 0.30,
                f"actual {float(row.aligned_evidence_score):.1f}",
                va="center",
                ha="right" if x > 0 else "left",
                fontsize=5.1,
                color=cd_plot.COLORS["muted"],
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92),
                clip_on=False,
            )

    labels = [f"{row.group} ({row.internal_direction})" for row in rows.itertuples(index=False)]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-1.05, 5.35)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xticks([-1, 0, -np.log10(0.05), 2, 5])
    ax.set_xticklabels(["-1", "0", "1.3\nFDR=0.05", "2", "5"])
    ax.set_xlabel("Direction-aligned evidence (signed -log10 FDR, cap 5)", labelpad=5)
    ax.xaxis.label.set_size(6.6)

    table_ax = parent.inset_axes([0.75, 0.33, 0.23, 0.44], sharey=ax)
    table_ax.axis("off")
    table_ax.set_ylim(ax.get_ylim())
    table_ax.text(0.00, len(rows) - 0.20, "coverage", fontsize=5.8, color=cd_plot.COLORS["muted"], ha="left", clip_on=False)
    table_ax.text(0.93, len(rows) - 0.20, "Delta up", fontsize=5.8, color=cd_plot.COLORS["muted"], ha="right", clip_on=False)
    for yy, row in zip(y, rows.itertuples(index=False)):
        table_ax.text(0.00, yy, f"{compact_n(row.hit_compounds)} cmpd; {compact_n(row.exposed_events)} rows", va="center", ha="left", fontsize=5.75, color=cd_plot.COLORS["ink"])
        sign = "+" if float(row.delta_up_pp) >= 0 else ""
        table_ax.text(0.93, yy, f"{sign}{float(row.delta_up_pp):.1f} pp", va="center", ha="right", fontsize=5.75, color=cd_plot.COLORS["muted"])

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PRIMARY, markeredgecolor=PRIMARY, markersize=4.6, label="aligned strong"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=SKY_BLUE, markersize=4.6, label="aligned weak"),
        plt.Line2D([0], [0], marker="X", color="none", markerfacecolor="white", markeredgecolor=CONTROL, markersize=4.6, label="opposite trend"),
    ]
    parent.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.10, 0.815), frameon=False, ncol=3, columnspacing=1.25, handletextpad=0.45, borderaxespad=0, fontsize=5.8)
    parent.text(0.10, 0.074, "Positive scores support the C-panel direction; capped markers report actual scores.", transform=parent.transAxes, fontsize=5.7, color=cd_plot.COLORS["muted"], ha="left")
    parent.text(0.10, 0.035, "Delta up reports the external up-response fraction change; corrected atom-SMARTS matching excludes overlap rows.", transform=parent.transAxes, fontsize=5.7, color=cd_plot.COLORS["muted"], ha="left")


def render_figure5() -> None:
    old_plot = importlib.import_module("plot_figure5_v7")
    cd_plot = importlib.import_module("plot_figure5_cd_expanded_v2")
    f5_full = importlib.import_module("plot_figure5_full_abcde_external_response_consistency_v3")
    override_figure5_palette(old_plot, cd_plot)
    cd_plot.setup_style()
    apply_nmi_style(6.8)

    panel_c, panel_d, _scores = cd_plot.load_and_stage_tables()
    e_rows = f5_full.load_corrected_e_rows()

    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 328 * mm), constrained_layout=False)
    gs = fig.add_gridspec(
        5,
        1,
        left=0.045,
        right=0.965,
        top=0.986,
        bottom=0.032,
        hspace=0.20,
        height_ratios=[0.92, 0.82, 1.18, 1.00, 1.13],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[2, 0])
    ax_d = fig.add_subplot(gs[3, 0])
    ax_e = fig.add_subplot(gs[4, 0])

    old_plot.draw_panel_a(ax_a)
    set_figure5_panel_b_palette(old_plot)
    old_plot.draw_panel_b(ax_b)
    cd_plot.draw_panel_c(ax_c, panel_c)
    cd_plot.draw_panel_d(ax_d, panel_d)
    draw_panel_e_semantic(ax_e, e_rows, cd_plot)

    save_all(fig, "Figure5_external_evidence_audit_NMI_polished", dpi=500)
    plt.close(fig)


def write_readme(stems: Iterable[str]) -> None:
    lines = [
        "# Polished Minimal Semantic Figure Set",
        "",
        "These files use the locked semantic palette while keeping each panel to no more than three dominant data colors whenever possible.",
        "",
        "- Primary model / DIRECT: `#0072B2`",
        "- Selected / enriched: `#D55E00`",
        "- Random / control: `#7A7A7A`",
        "- Secondary comparison: `#E69F00` only when needed; large areas use grey or low-saturation variants.",
        "",
        "| Figure | Output stem | Source logic |",
        "| --- | --- | --- |",
        "| Benchmark / model performance | `Figure2_model_comparison_NMI_polished` | DIRECT blue; other methods grey to keep the panel quiet |",
        "| Core model / ablation | `Figure3_ablation_NMI_polished` | DIRECT blue; controls and auxiliary ablations grey |",
        "| Perturbation fidelity | `Figure4_perturbation_faithfulness_NMI_polished` | original layout preserved; selected red, random grey, type annotations restrained |",
        "| MOA / gene-fragment organization | `Figure5_external_evidence_audit_NMI_polished` | selected red, random grey, signed enrichment red/blue, external evidence blue/grey |",
        "",
        "Exports are written as PNG for inspection and PDF/SVG for manuscript editing.",
        "",
        "Generated stems:",
    ]
    lines.extend([f"- `{stem}`" for stem in stems])
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    stems = [
        "Figure2_model_comparison_NMI_polished",
        "Figure3_ablation_NMI_polished",
        "Figure4_perturbation_faithfulness_NMI_polished",
        "Figure5_external_evidence_audit_NMI_polished",
    ]
    render_figure2()
    render_figure3()
    render_figure4()
    render_figure5()
    write_readme(stems)
    print(OUT)


if __name__ == "__main__":
    main()
