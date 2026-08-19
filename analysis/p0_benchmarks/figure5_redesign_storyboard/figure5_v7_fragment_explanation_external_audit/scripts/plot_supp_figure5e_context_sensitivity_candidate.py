#!/usr/bin/env python3
"""Supplementary Figure 5E context and strong-response sensitivity analyses."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
    / "figure5_v7_fragment_explanation_external_audit"
)
SCRIPT_DIR = HERE / "scripts"
DATA = HERE / "data"
FIG = HERE / "figures"
DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCRIPT_DIR))

import audit_figure5e_atom_smarts_corrected_matching_candidate as corr  # noqa: E402


COLORS = {
    "ink": "#222222",
    "muted": "#666666",
    "axis": "#555555",
    "grid": "#E8E8E8",
    "up": "#C45A3B",
    "down": "#3F6FA6",
    "weak": "#9A9A9A",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(colors=COLORS["ink"], width=0.5)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(COLORS["axis"])
        ax.spines[side].set_linewidth(0.55)


def bh_qvalues(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce").fillna(1.0).clip(lower=0, upper=1).to_numpy(float)
    order = p.argsort()
    ranked = p[order]
    n = len(p)
    q = ranked * n / np.arange(1, n + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = pd.Series(index=pvals.index, dtype=float)
    out.iloc[order] = np.clip(q, 0, 1)
    return out


def build_query_manifest() -> pd.DataFrame:
    panel, fragments, high = corr.load_inputs()
    _, queries = corr.build_fragment_query_manifest(panel, fragments, high)
    return queries[queries["strategy"].eq("quality_filtered_union_atom_smarts")].copy()


def hitsets_for_queries(rows: pd.DataFrame, queries: pd.DataFrame) -> dict[str, set[str]]:
    compounds = rows[["ChemicalID_std", "smiles"]].dropna().drop_duplicates("ChemicalID_std").copy()
    compounds["mol_obj"] = compounds["smiles"].map(corr.mol_from_smiles)
    hitsets: dict[str, set[str]] = {}
    for qrow in queries.itertuples(index=False):
        hitsets[str(qrow.group)] = corr.hit_compounds(compounds, list(qrow.queries), "ChemicalID_std", "smiles")
    return hitsets


def build_u1_cell(rows: pd.DataFrame, hitsets: dict[str, set[str]]) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    hits = hitsets["U1"]
    for cell, sub in rows.groupby("cell_line"):
        exposed = sub[sub["ChemicalID_std"].astype(str).isin(hits)]
        background = sub[~sub["ChemicalID_std"].astype(str).isin(hits)]
        up_in = int(exposed["external_is_up"].sum())
        down_in = int((~exposed["external_is_up"]).sum())
        up_out = int(background["external_is_up"].sum())
        down_out = int((~background["external_is_up"]).sum())
        log_or, low, high, p = corr.ci_log_or(up_in, down_in, up_out, down_out)
        records.append(
            {
                "cell_line": cell,
                "hit_compounds": exposed["ChemicalID_std"].nunique(),
                "events": len(exposed),
                "up": up_in,
                "down": down_in,
                "up_fraction": up_in / max(up_in + down_in, 1),
                "background_up_fraction": up_out / max(up_out + down_out, 1),
                "log_or_up": log_or,
                "log_or_low": low,
                "log_or_high": high,
                "p": p,
            }
        )
    out = pd.DataFrame(records)
    out["bh_q"] = bh_qvalues(out["p"])
    return out


def build_threshold_sensitivity(
    rows: pd.DataFrame, queries: pd.DataFrame, hitsets: dict[str, set[str]]
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    thresholds = [0.0, 2.5, 3.0]
    directions = dict(zip(queries["group"], queries["internal_direction"]))
    for threshold in thresholds:
        sub = rows[rows["logFC"].abs().ge(threshold)].copy()
        for group in ["D1", "D2", "D3", "U1", "U2", "U3"]:
            hits = hitsets[group]
            exposed = sub[sub["ChemicalID_std"].astype(str).isin(hits)]
            background = sub[~sub["ChemicalID_std"].astype(str).isin(hits)]
            up_in = int(exposed["external_is_up"].sum())
            down_in = int((~exposed["external_is_up"]).sum())
            up_out = int(background["external_is_up"].sum())
            down_out = int((~background["external_is_up"]).sum())
            log_or, low, high, p = corr.ci_log_or(up_in, down_in, up_out, down_out)
            expected = 1 if directions[group] == "up" else -1
            records.append(
                {
                    "group": group,
                    "internal_direction": directions[group],
                    "abs_logfc_min": threshold,
                    "hit_compounds": exposed["ChemicalID_std"].nunique(),
                    "events": len(exposed),
                    "up": up_in,
                    "down": down_in,
                    "up_fraction": up_in / max(up_in + down_in, 1),
                    "background_up_fraction": up_out / max(up_out + down_out, 1),
                    "log_or_up": log_or,
                    "log_or_low": low,
                    "log_or_high": high,
                    "p": p,
                    "direction_match": bool(math.isfinite(log_or) and math.copysign(1, log_or) == expected),
                }
            )
    out = pd.DataFrame(records)
    out["bh_q_within_threshold"] = out.groupby("abs_logfc_min", group_keys=False)["p"].apply(bh_qvalues)
    return out


def draw_u1_cell(ax: plt.Axes, data: pd.DataFrame) -> None:
    order = ["A549", "HT29", "MCF7", "A375"]
    data = data.set_index("cell_line").loc[order].reset_index()
    y = np.arange(len(data))[::-1]
    ax.axvline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55)
    ax.set_axisbelow(True)
    for yy, row in zip(y, data.itertuples(index=False)):
        color = COLORS["up"] if row.log_or_up > 0 else COLORS["down"]
        face = color if row.bh_q < 0.10 else "white"
        ax.errorbar(
            row.log_or_up,
            yy,
            xerr=[[row.log_or_up - row.log_or_low], [row.log_or_high - row.log_or_up]],
            fmt="o",
            markersize=4.8,
            markerfacecolor=face,
            markeredgecolor=color,
            markeredgewidth=0.95,
            ecolor=color,
            elinewidth=1.0,
            capsize=2.0,
            zorder=3,
        )
        q_text = f"q={row.bh_q:.2g}" if row.bh_q >= 0.001 else f"q={row.bh_q:.1e}"
        ax.text(0.70, yy, f"{row.up_fraction:.2f} vs {row.background_up_fraction:.2f}; {q_text}", va="center", ha="left", fontsize=5.7, color=COLORS["muted"])
    ax.set_yticks(y, data["cell_line"])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(-0.45, 0.92)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6])
    ax.set_xlabel("U1 external log odds toward up response")
    ax.set_title("U1 is cell-context dependent", loc="left", fontweight="bold", pad=5)
    style_axis(ax)


def draw_threshold(ax: plt.Axes, data: pd.DataFrame) -> None:
    subset = data[data["group"].isin(["D2", "D3"])].copy()
    x = np.arange(3)
    offsets = {"D2": -0.08, "D3": 0.08}
    colors = {"D2": COLORS["down"], "D3": "#7898BF"}
    labels = ["all", "|logFC|>=2.5", "|logFC|>=3.0"]
    ax.axhline(0, color=COLORS["axis"], linewidth=0.75, zorder=1)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55)
    ax.set_axisbelow(True)
    for group in ["D2", "D3"]:
        g = subset[subset["group"].eq(group)].sort_values("abs_logfc_min")
        xs = x + offsets[group]
        ax.plot(xs, g["log_or_up"], color=colors[group], linewidth=1.2, zorder=2, label=group)
        for xi, row in zip(xs, g.itertuples(index=False)):
            filled = row.p < 0.05
            ax.scatter(
                [xi],
                [row.log_or_up],
                s=28,
                facecolor=colors[group] if filled else "white",
                edgecolor=colors[group],
                linewidth=0.9,
                zorder=3,
            )
    ax.set_xticks(x, labels)
    ax.set_ylim(-0.25, 0.05)
    ax.set_ylabel("external logOR toward up")
    ax.set_title("D2/D3 down bias strengthens in strong-response rows", loc="left", fontweight="bold", pad=5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.03), frameon=False, ncol=2)
    ax.text(
        0.98,
        0.05,
        "filled: nominal P<0.05",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.6,
        color=COLORS["muted"],
    )
    style_axis(ax)


def main() -> None:
    setup_style()
    rows = corr.load_cmap24()
    queries = build_query_manifest()
    hitsets = hitsets_for_queries(rows, queries)

    u1_cell = build_u1_cell(rows, hitsets)
    threshold = build_threshold_sensitivity(rows, queries, hitsets)
    u1_cell.to_csv(DATA / "supp_figure5e_u1_cell_context_sensitivity_candidate.csv", index=False)
    threshold.to_csv(DATA / "supp_figure5e_strong_response_threshold_sensitivity_candidate.csv", index=False)

    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 70 * mm), constrained_layout=False)
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.97, top=0.78, bottom=0.24, wspace=0.50)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    draw_u1_cell(ax1, u1_cell)
    draw_threshold(ax2, threshold)
    fig.text(
        0.075,
        0.965,
        "Supplementary audit: context dependence and strong-response sensitivity",
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["ink"],
    )
    fig.text(
        0.075,
        0.070,
        "These analyses are exploratory diagnostics. The main Figure 5E keeps the all-row corrected atom-SMARTS audit.",
        ha="left",
        va="bottom",
        fontsize=5.9,
        color=COLORS["muted"],
    )
    out = FIG / "supp_figure5e_context_and_strong_response_sensitivity_candidate"
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
        if ext == "png":
            kwargs["dpi"] = 450
        fig.savefig(out.with_suffix(f".{ext}"), **kwargs)
    plt.close(fig)
    print(out.with_suffix(".png"))
    print(DATA / "supp_figure5e_u1_cell_context_sensitivity_candidate.csv")
    print(DATA / "supp_figure5e_strong_response_threshold_sensitivity_candidate.csv")


if __name__ == "__main__":
    main()
