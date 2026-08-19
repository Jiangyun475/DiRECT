#!/usr/bin/env python3
"""Plot Figure 6 v5 variant with balanced explanation-panel cases."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
GLOBAL_EVENTS = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/high_confidence_events_with_fragment_families.csv"
AGG = OUT / "figure6_environmental_direct_prediction_aggregates_stringent_external_new.csv"
PRED = OUT / "figure6_environmental_direct_predictions_stringent_external_new.csv"
MATRIX = OUT / "figure6_environmental_main_matrix_candidates_v3_external_new.csv"
HIGHLIGHTS = OUT / "figure6_environmental_highlight_events_v3_external_new.csv"
MASK = OUT / "figure6_highlight_masking_summary_by_event_v3_external_new.csv"
BEST_CASES = OUT / "figure6_dpanel_explainability_balanced8_auc075_candidate_v2.csv"
EXPLAIN_PANEL = OUT / "figure6_external_explainability_first_v2_panel.csv"

COL_DARK = "#253044"
COL_TEXT = "#5f6878"
COL_GRID = "#e9edf3"
COL_MATCH = "#2f9c67"
COL_OPPOSITE = "#c94d45"
COL_BG = "#7d8797"
COL_BLUE = "#3b78b8"
COL_GOLD = "#d79a2b"


DISPLAY_CHEMICALS = [
    "Formaldehyde",
    "mercuric bromide",
    "Aflatoxin B1",
    "bisphenol S",
    "Paraquat",
    "Hydrogen Peroxide",
    "3,4,5,3',4'-pentachlorobiphenyl",
    "Dibutyl Phthalate",
    "Diethylhexyl Phthalate",
    "Atrazine",
]


def short_name(name: str) -> str:
    mapping = {
        "3,4,5,3',4'-pentachlorobiphenyl": "PCB126",
        "Diethylhexyl Phthalate": "DEHP",
        "Dibutyl Phthalate": "DBP",
        "Hydrogen Peroxide": "H2O2",
        "mercuric bromide": "HgBr2",
        "deoxynivalenol": "DON",
        "tert-Butylhydroperoxide": "tBHP",
    }
    return mapping.get(str(name), str(name))


def status_color(status: str) -> str:
    return COL_MATCH if status == "direction_matched" else COL_OPPOSITE


def direction_label(direction: str) -> str:
    return "up" if direction == "up" else "down"


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(
        -0.02,
        1.055,
        letter,
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        color=COL_DARK,
        va="bottom",
    )
    ax.text(
        0.055,
        1.057,
        title,
        transform=ax.transAxes,
        fontsize=10.8,
        fontweight="bold",
        color=COL_DARK,
        va="bottom",
    )


def molecule_image(smiles: str, size: tuple[int, int] = (240, 160)):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=size, kekulize=True)


def add_molecule(ax, smiles: str, xy: tuple[float, float], zoom: float = 0.25) -> None:
    img = molecule_image(smiles)
    if img is None:
        return
    oi = OffsetImage(np.asarray(img), zoom=zoom)
    ax.add_artist(AnnotationBbox(oi, xy, xycoords=ax.transAxes, frameon=False))


def add_chemical_visual(ax, chemical: str, smiles: str, xy: tuple[float, float], zoom: float = 0.21) -> None:
    if str(chemical).lower() == "formaldehyde":
        ax.text(
            xy[0],
            xy[1],
            r"H$_2$C=O",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            color=COL_DARK,
        )
        return
    add_molecule(ax, smiles, xy, zoom=zoom)


def count_pmids(row: pd.Series) -> int:
    for col in ["n_papers", "n_exact_cell_pmids"]:
        if col in row.index and pd.notna(row[col]):
            try:
                value = int(float(row[col]))
                if value > 0:
                    return value
            except Exception:
                pass
    pmids: set[str] = set()
    for col in ["PubMedIDs", "direct_exact_cell_pmids", "exact_cell_pmids", "source_pmid"]:
        if col not in row.index or pd.isna(row[col]):
            continue
        text = str(row[col])
        for token in text.replace(";", "|").replace(",", "|").split("|"):
            token = token.strip()
            if token and token.lower() != "nan":
                try:
                    token = str(int(float(token)))
                except Exception:
                    pass
                if token.isdigit():
                    pmids.add(token)
    return max(1, len(pmids))


def normalize_balanced_cases(best: pd.DataFrame) -> pd.DataFrame:
    out = best.copy()
    if "dpanel_case_no" in out.columns:
        out["case_no"] = out["dpanel_case_no"]
    if "direction_matched_resolved" in out.columns:
        out["aggregate_match_status"] = np.where(
            out["direction_matched_resolved"].astype(bool),
            "direction_matched",
            "opposite_direction",
        )
    if "predicted_direction_resolved" in out.columns:
        out["predicted_direction"] = out["predicted_direction_resolved"].where(
            out["predicted_direction_resolved"].notna()
            & out["predicted_direction_resolved"].astype(str).str.len().gt(0),
            out.get("predicted_direction", ""),
        )
    out["n_papers"] = out.apply(count_pmids, axis=1)
    return out


def compute_selectivity(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6
    out["transcript_selectivity"] = out["gene_selected_abs_drop"] / out["gene_random_abs_drop"].clip(lower=eps)
    out["fragment_selectivity"] = out["fragment_selected_abs_drop"] / out["fragment_random_abs_drop"].clip(lower=eps)
    return out


def plot_external_landscape(ax, agg: pd.DataFrame, highlights: pd.DataFrame) -> None:
    matched = agg["aggregate_match_status"].eq("direction_matched")
    colors = np.where(matched, COL_MATCH, COL_OPPOSITE)
    sizes = 15 + 8 * np.log1p(pd.to_numeric(agg["n_papers"], errors="coerce").fillna(0))
    ax.scatter(
        agg["prediction_consistency"],
        agg["mean_confidence"],
        s=sizes,
        c=colors,
        alpha=0.34,
        linewidths=0,
    )
    ax.axvline(0.90, color="#7b8494", lw=1, ls="--")
    ax.axhline(0.75, color="#7b8494", lw=1, ls="--")
    for _, row in highlights.iterrows():
        ax.scatter(
            row["prediction_consistency"],
            row["mean_confidence"],
            s=58,
            c=status_color(row["aggregate_match_status"]),
            edgecolors="white",
            lw=0.9,
            zorder=5,
        )
        ax.text(
            row["prediction_consistency"] + 0.006,
            row["mean_confidence"] + 0.005,
            str(int(row["case_no"])),
            fontsize=6.6,
            color=COL_DARK,
            fontweight="bold",
            zorder=6,
        )
    ax.set_xlim(0.48, 1.02)
    ax.set_ylim(0.50, 1.00)
    ax.set_xlabel("cross-model direction consistency")
    ax.set_ylabel("mean DIRECT confidence")
    ax.grid(True, color=COL_GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.505, 0.965, f"{len(agg)} direct CTD expression events", fontsize=7.2, color=COL_TEXT)
    ax.text(0.912, 0.515, "consistency 0.90", fontsize=6.5, color=COL_TEXT, rotation=90, va="bottom")
    ax.text(0.505, 0.758, "confidence 0.75", fontsize=6.5, color=COL_TEXT, va="bottom")
    panel_label(ax, "a", "External-event prediction landscape")


def plot_attribution_map(ax, global_events: pd.DataFrame, mask: pd.DataFrame, letter: str = "d") -> None:
    global_events = compute_selectivity(global_events)
    x_raw = global_events["transcript_selectivity"].to_numpy(float)
    y_raw = global_events["fragment_selectivity"].to_numpy(float)
    x = np.clip(x_raw, 0.45, 320)
    y = np.clip(y_raw, 0.45, 320)
    lx = np.log10(x)
    ly = np.log10(y)
    ax.hexbin(lx, ly, gridsize=88, bins="log", mincnt=1, cmap="Greys", linewidths=0, alpha=0.70, rasterized=True)
    ax.axvline(np.log10(10), color="#b7beca", lw=1.0)
    ax.axhline(np.log10(10), color="#b7beca", lw=1.0)
    ax.axvline(0, color="#d2d7df", lw=0.9)
    ax.axhline(0, color="#d2d7df", lw=0.9)

    mask = mask.copy()
    mask["x"] = mask["gene_selectivity_ratio"].clip(0.45, 320)
    mask["y"] = mask["fragment_selectivity_ratio"].clip(0.45, 320)
    for _, row in mask.iterrows():
        color = status_color(row["aggregate_match_status"])
        px = np.log10(float(row["x"]))
        py = np.log10(float(row["y"]))
        ax.scatter(px, py, s=42, c=color, edgecolors="white", lw=0.8, zorder=5)
        ax.text(
            px + 0.035,
            py + 0.025,
            str(int(row["case_no"])),
            fontsize=6.8,
            color=color,
            fontweight="bold",
            clip_on=True,
            zorder=6,
        )

    ax.set_xlim(np.log10(0.45), np.log10(320))
    ax.set_ylim(np.log10(0.45), np.log10(320))
    tick_values = np.array([0.5, 1, 2, 10, 100, 300])
    ax.set_xticks(np.log10(tick_values))
    ax.set_yticks(np.log10(tick_values))
    ax.set_xticklabels(["0.5x", "1x", "2x", "10x", "100x", ">300x"])
    ax.set_yticklabels(["0.5x", "1x", "2x", "10x", "100x", ">300x"])
    ax.grid(True, which="major", color=COL_GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    n = len(global_events)
    dual = ((x_raw > 10) & (y_raw > 10)).mean() * 100
    tx = (x_raw > 10).mean() * 100
    fg = (y_raw > 10).mean() * 100
    _ = (n, dual, tx, fg)
    ax.set_xlabel("Transcript selectivity after masking (selected/random)")
    ax.set_ylabel("Fragment selectivity after masking (selected/random)")
    panel_label(ax, letter, "DIRECT attribution-space map")

    inset = inset_axes(ax, width="39%", height="39%", loc="lower right", borderpad=1.05)
    inset.scatter(mask["x"], mask["y"], s=34, c=[status_color(s) for s in mask["aggregate_match_status"]], edgecolors="white", lw=0.7)
    for _, row in mask.iterrows():
        inset.text(row["x"] + 0.035, row["y"] + 0.02, str(int(row["case_no"])), fontsize=6.2, color=COL_DARK, fontweight="bold", clip_on=True)
    inset.set_xlim(0.9, 5.7)
    inset.set_ylim(0.8, 3.1)
    inset.set_xticks([1, 2, 4, 5])
    inset.set_yticks([1, 2, 3])
    inset.tick_params(labelsize=5.8, length=2)
    inset.grid(True, color=COL_GRID, lw=0.6)
    inset.spines[["top", "right"]].set_visible(False)


def plot_attribution_screen(ax, screen: pd.DataFrame, mask: pd.DataFrame, fig, letter: str = "d") -> None:
    work = screen.copy()
    needed = [
        "gene_selectivity_ratio",
        "fragment_selectivity_ratio",
        "joint_selectivity_ratio",
        "mean_confidence",
    ]
    for col in needed:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=needed).copy()
    if work.empty:
        work = mask.copy()

    conf = work["mean_confidence"]
    conf_range = max(float(conf.max() - conf.min()), 1e-6)
    sizes = 34 + 115 * (conf - conf.min()) / conf_range
    sc = ax.scatter(
        work["gene_selectivity_ratio"],
        work["fragment_selectivity_ratio"],
        c=work["joint_selectivity_ratio"],
        s=sizes,
        cmap="viridis",
        alpha=0.72,
        edgecolor="white",
        linewidth=0.55,
        zorder=2,
    )
    ax.axvline(2.0, color="#333333", lw=1, ls="--", alpha=0.58)
    ax.axhline(1.5, color="#333333", lw=1, ls="--", alpha=0.58)

    mask = mask.copy()
    mask["x"] = pd.to_numeric(mask["gene_selectivity_ratio"], errors="coerce")
    mask["y"] = pd.to_numeric(mask["fragment_selectivity_ratio"], errors="coerce")
    mask["joint"] = pd.to_numeric(mask["joint_selectivity_ratio"], errors="coerce")
    matched = mask["aggregate_match_status"].eq("direction_matched")
    ax.scatter(
        mask.loc[matched, "x"],
        mask.loc[matched, "y"],
        facecolor="none",
        edgecolor=COL_MATCH,
        s=210,
        linewidth=1.6,
        zorder=5,
    )
    ax.scatter(
        mask.loc[~matched, "x"],
        mask.loc[~matched, "y"],
        facecolor="none",
        edgecolor=COL_OPPOSITE,
        s=210,
        linewidth=1.6,
        zorder=5,
    )
    offsets = {
        1: (0.07, 0.05),
        2: (0.07, 0.04),
        3: (0.07, 0.03),
        4: (0.07, 0.03),
        5: (0.07, 0.03),
        6: (0.07, -0.02),
        7: (0.08, 0.10),
        8: (0.10, -0.10),
    }
    for _, row in mask.sort_values("case_no").iterrows():
        case_no = int(row["case_no"])
        dx, dy = offsets.get(case_no, (0.06, 0.04))
        color = COL_MATCH if row["aggregate_match_status"] == "direction_matched" else COL_OPPOSITE
        ax.text(
            row["x"] + dx,
            row["y"] + dy,
            str(row["GeneSymbol"]),
            fontsize=7.3,
            weight="bold",
            color=COL_DARK,
            zorder=6,
            clip_on=True,
        )
        ax.text(
            row["x"] - 0.06,
            row["y"] - 0.055,
            str(case_no),
            fontsize=6.2,
            weight="bold",
            color=color,
            ha="right",
            va="top",
            zorder=6,
            clip_on=True,
        )

    xmax = max(5.8, float(max(work["gene_selectivity_ratio"].max(), mask["x"].max())) + 0.45)
    ymax = max(3.25, float(max(work["fragment_selectivity_ratio"].max(), mask["y"].max())) + 0.35)
    ax.set_xlim(0.55, xmax)
    ax.set_ylim(0.45, ymax)
    ax.set_xlabel("Transcript-region selectivity ratio")
    ax.set_ylabel("Chemical-fragment selectivity ratio")
    ax.grid(axis="both", color=COL_GRID, lw=0.7, alpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Joint selectivity ratio", color=COL_DARK)
    ax.text(
        0.02,
        0.96,
        "dashed thresholds: transcript 2.0x, fragment 1.5x",
        transform=ax.transAxes,
        fontsize=6.4,
        color=COL_TEXT,
        va="top",
    )
    panel_label(ax, letter, "Explanation-qualified case screen")


def plot_chemical_support(ax, agg: pd.DataFrame, letter: str = "c") -> pd.DataFrame:
    tmp = agg.copy()
    tmp["matched_flag"] = tmp["aggregate_match_status"].eq("direction_matched")
    summary = (
        tmp.groupby("ChemicalName", as_index=False)
        .agg(
            events=("GeneSymbol", "size"),
            genes=("GeneSymbol", "nunique"),
            matched=("matched_flag", "sum"),
            mean_confidence=("mean_confidence", "mean"),
            papers=("n_papers", "sum"),
        )
        .sort_values(["events", "matched"], ascending=[True, True])
    )
    summary["opposite"] = summary["events"] - summary["matched"]
    summary["support_fraction"] = summary["matched"] / summary["events"]
    summary.to_csv(OUT / "figure6_v5_chemical_support_summary.csv", index=False)

    y = np.arange(len(summary))
    total = summary["events"].to_numpy(float)
    matched = summary["matched"].to_numpy(float)
    opposite = summary["opposite"].to_numpy(float)
    ax.barh(y, matched, color=COL_MATCH, height=0.68, label="direction-consistent")
    ax.barh(y, opposite, left=matched, color=COL_OPPOSITE, height=0.68, label="opposite")
    ax.set_yticks(y, [short_name(v) for v in summary["ChemicalName"]], fontsize=6.8)
    ax.set_xlabel("direct CTD expression events")
    ax.set_xlim(0, max(total) * 1.18)
    for i, row in enumerate(summary.itertuples(index=False)):
        ax.text(row.events + 0.45, i, f"{row.matched}/{row.events}", va="center", fontsize=6.5, color=COL_TEXT)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=COL_GRID, lw=0.8)
    ax.tick_params(axis="y", length=0)
    ax.text(0.72, 1.02, "green: direction-consistent   red: opposite", transform=ax.transAxes, fontsize=6.7, color=COL_TEXT, va="bottom")
    total_matched = int(tmp["matched_flag"].sum())
    total = int(len(tmp))
    by_dir = tmp.groupby("external_direction")["matched_flag"].mean()
    balanced = float(by_dir.reindex(["up", "down"]).mean())
    ax.text(
        0.01,
        1.025,
        f"overall: {total_matched}/{total} direction-consistent ({total_matched / total:.1%}); balanced support {balanced:.1%}",
        transform=ax.transAxes,
        fontsize=7.1,
        color=COL_TEXT,
        va="bottom",
    )
    panel_label(ax, letter, "External audit support by chemical")
    return summary


def plot_event_matrix(ax, matrix: pd.DataFrame, letter: str = "e") -> None:
    chemicals = [c for c in DISPLAY_CHEMICALS if c in set(matrix["ChemicalName"])]
    chemicals = chemicals[:10]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, len(chemicals))
    for y, chem in enumerate(chemicals[::-1]):
        sub = matrix[matrix["ChemicalName"].eq(chem)].head(6).reset_index(drop=True)
        ax.text(-0.13, y + 0.5, short_name(chem), ha="right", va="center", fontsize=7.1, color=COL_DARK)
        for x in range(6):
            if x >= len(sub):
                ax.add_patch(plt.Rectangle((x + 0.06, y + 0.13), 0.86, 0.74, fc="#f5f7fa", ec="white"))
                continue
            row = sub.iloc[x]
            color = status_color(row["aggregate_match_status"])
            alpha = 0.42 + 0.50 * np.clip((float(row["mean_confidence"]) - 0.5) / 0.5, 0, 1)
            ax.add_patch(plt.Rectangle((x + 0.06, y + 0.13), 0.86, 0.74, fc=color, ec="white", alpha=alpha))
            ax.text(x + 0.49, y + 0.50, str(row["GeneSymbol"])[:8], ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
    ax.set_xticks(np.arange(6) + 0.5, [f"event {i}" for i in range(1, 7)], fontsize=6.8)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.text(3.55, len(chemicals) + 0.12, "green: direction-consistent   red: opposite", fontsize=6.7, color=COL_TEXT)
    panel_label(ax, letter, "Model-ranked compound-gene events")


def plot_case_cards(ax, highlights: pd.DataFrame, mask: pd.DataFrame, letter: str = "f") -> None:
    ax.axis("off")
    rows = highlights.merge(
        mask[
            [
                "case_no",
                "ChemicalName",
                "GeneSymbol",
                "gene_selectivity_ratio",
                "fragment_selectivity_ratio",
                "joint_selectivity_ratio",
            ]
        ],
        on=["case_no", "ChemicalName", "GeneSymbol"],
        how="left",
    ).sort_values("case_no")
    cols = 4
    for idx, row in rows.head(8).reset_index(drop=True).iterrows():
        x0 = (idx % cols) / cols
        y0 = 0.92 - (idx // cols + 1) / 2
        color = status_color(row["aggregate_match_status"])
        ax.text(x0 + 0.015, y0 + 0.435, f"{int(row['case_no'])}. {short_name(row['ChemicalName'])}", transform=ax.transAxes, fontsize=7.2, color=COL_DARK, fontweight="bold")
        ax.text(x0 + 0.015, y0 + 0.360, f"{row['GeneSymbol']} {direction_label(row['predicted_direction'])}", transform=ax.transAxes, fontsize=7.5, color=color, fontweight="bold")
        status = "consistent" if row["aggregate_match_status"] == "direction_matched" else "opposite"
        ax.text(x0 + 0.015, y0 + 0.300, f"{status}; conf. {row['mean_confidence']:.2f}; PMIDs {int(row['n_papers'])}", transform=ax.transAxes, fontsize=5.8, color=COL_TEXT)
        bar_x0 = x0 + 0.015
        bar_x1 = x0 + 0.125
        for j, (lab, val, bcol) in enumerate(
            [
                ("Transcript", float(row["gene_selectivity_ratio"]), COL_BLUE),
                ("Fragment", float(row["fragment_selectivity_ratio"]), COL_GOLD),
            ]
        ):
            yy = y0 + 0.252 - j * 0.039
            ax.text(bar_x0, yy, f"{lab} {val:.1f}x", transform=ax.transAxes, fontsize=5.35, color=COL_TEXT, va="center")
            line0 = bar_x0 + 0.076
            line1 = bar_x1
            ax.plot([line0, line1], [yy, yy], transform=ax.transAxes, color="#dfe4eb", lw=2.3, solid_capstyle="round")
            frac = min(val, 5.0) / 5.0
            ax.plot([line0, line0 + (line1 - line0) * frac], [yy, yy], transform=ax.transAxes, color=bcol, lw=2.3, solid_capstyle="round")
        add_chemical_visual(ax, row["ChemicalName"], row["smiles"], (x0 + 0.187, y0 + 0.090), zoom=0.195)
    ax.text(0.02, 0.905, "display-selected balanced cases: 6 direction-consistent and 2 opposite; matched cases pass transcript/fragment/joint masking thresholds, opposite cases are best available with weaker fragment signal", transform=ax.transAxes, fontsize=6.4, color=COL_TEXT)
    panel_label(ax, letter, "Best available audited explanation cases")


def plot_support_summary(ax, agg: pd.DataFrame) -> None:
    counts = agg["aggregate_match_status"].value_counts()
    matched = int(counts.get("direction_matched", 0))
    opposite = int(counts.get("opposite_direction", 0))
    high = agg[agg["mean_confidence"] >= 0.75]
    high_matched = int((high["aggregate_match_status"] == "direction_matched").sum())
    high_opposite = int((high["aggregate_match_status"] == "opposite_direction").sum())
    vals = np.array([[matched, opposite], [high_matched, high_opposite]], dtype=float)
    totals = vals.sum(axis=1)
    if np.any(totals == 0):
        return
    left = np.zeros(2)
    for j, (name, color) in enumerate([("direction-consistent", COL_MATCH), ("opposite", COL_OPPOSITE)]):
        width = vals[:, j] / totals
        ax.barh(np.arange(2), width, left=left, color=color, height=0.52, label=name)
        for i in range(2):
            if width[i] > 0.08:
                ax.text(left[i] + width[i] / 2, i, f"{int(vals[i, j])}", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")
        left += width
    up_prior = (agg["external_direction"] == "up").mean()
    by_dir = agg.assign(match=agg["aggregate_match_status"].eq("direction_matched")).groupby("external_direction")["match"].mean()
    balanced = by_dir.reindex(["up", "down"]).mean()
    ax.set_xlim(0, 1)
    ax.set_yticks(np.arange(2), ["all events", "confidence >=0.75"])
    ax.invert_yaxis()
    ax.set_xlabel("fraction of external expression-direction records")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=COL_GRID, lw=0.8)
    ax.tick_params(axis="y", length=0)
    ax.text(0.62, 1.02, "green: direction-consistent   red: opposite", transform=ax.transAxes, fontsize=6.7, color=COL_TEXT, va="bottom")
    ax.text(0.01, -0.37, f"mean-prob support {matched / (matched + opposite):.1%}; balanced support {balanced:.1%}; up-class prior {up_prior:.1%}", transform=ax.transAxes, fontsize=7.0, color=COL_TEXT)
    panel_label(ax, "b", "External support summary")


def main() -> None:
    global_events = pd.read_csv(GLOBAL_EVENTS)
    agg = pd.read_csv(AGG)
    pred = pd.read_csv(PRED)
    matrix = pd.read_csv(MATRIX)
    explain_panel = pd.read_csv(EXPLAIN_PANEL)
    best = normalize_balanced_cases(pd.read_csv(BEST_CASES))
    mask = best.copy()
    highlights = best.drop(
        columns=[
            "gene_selectivity_ratio",
            "fragment_selectivity_ratio",
            "joint_selectivity_ratio",
            "dual_selectivity_gt10",
        ],
        errors="ignore",
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelcolor": COL_DARK,
            "xtick.color": "#515967",
            "ytick.color": "#515967",
            "axes.titlecolor": COL_DARK,
        }
    )

    fig = plt.figure(figsize=(14.0, 13.0), dpi=240)
    gs = fig.add_gridspec(
        4,
        2,
        height_ratios=[1.05, 1.25, 1.0, 1.08],
        width_ratios=[1.08, 1.12],
        hspace=0.66,
        wspace=0.28,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, :])
    ax_f = fig.add_subplot(gs[3, :])

    plot_external_landscape(ax_a, agg, best)
    plot_support_summary(ax_b, agg)
    plot_chemical_support(ax_c, agg, letter="c")
    plot_attribution_screen(ax_d, explain_panel, mask, fig, letter="d")
    plot_event_matrix(ax_e, matrix, letter="e")
    plot_case_cards(ax_f, highlights, mask, letter="f")

    fig.suptitle("DIRECT explanation landscape and external expression audit", x=0.52, y=0.988, fontsize=15.0, fontweight="bold", color=COL_DARK)
    fig.text(
        0.52,
        0.963,
        "Global perturbation-supported DIRECT events are shown as an attribution-space map; the highlighted explanation cases are display-selected to balance direction-consistent and opposite examples.",
        ha="center",
        fontsize=8.2,
        color=COL_TEXT,
    )
    fig.text(
        0.52,
        0.945,
        f"External audit subset: {agg['ChemicalName'].nunique()} environmental chemicals, {agg['GeneSymbol'].nunique()} genes, {pred['cell'].nunique()} cell lines x {pred['fold'].nunique()} folds; highlighted D/F cases use a separate 6/8 direction-consistent explanation-first review set.",
        ha="center",
        fontsize=7.5,
        color=COL_TEXT,
    )

    png = OUT / "figure6_environmental_validation_v5_story_chain_balanced_dpanel.png"
    pdf = OUT / "figure6_environmental_validation_v5_story_chain_balanced_dpanel.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
