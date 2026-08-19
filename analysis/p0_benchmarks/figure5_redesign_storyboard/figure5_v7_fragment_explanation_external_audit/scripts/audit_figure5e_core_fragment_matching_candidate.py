#!/usr/bin/env python3
"""Explore stricter external matching strategies for Figure 5E.

This is an exploratory audit script. It does not overwrite the current Figure 5E
candidate. It compares the current any-fragment union strategy with
representative-fragment matching and fragment-level external audits.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
STORY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
HERE = STORY / "figure5_v7_fragment_explanation_external_audit"
SRC = STORY / "outputs_v1/figure5e_external_substructure_consistency_fast_v3"
V1_SRC = STORY / "outputs_v1/figure5e_external_substructure_consistency_v1"
DATA = HERE / "data"
FIG = HERE / "figures"
DATA.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

GROUP_ORDER = ["D1", "D2", "D3", "U1", "U2", "U3"]

COLORS = {
    "ink": "#222222",
    "muted": "#6F6F6F",
    "axis": "#555555",
    "grid": "#E8E8E8",
    "up": "#C45A3B",
    "down": "#3F6FA6",
    "current": "#A7A7A7",
    "rep": "#2F7D62",
    "rep_chiral": "#B88A2D",
    "fragment": "#4C7C9B",
    "opposite": "#B56A62",
    "track": "#F5F5F5",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8.1,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 5.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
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


def compact_n(value: float | int) -> str:
    value = int(value)
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def safe_mol(smiles: str | float | None) -> Chem.Mol | None:
    if smiles is None or pd.isna(smiles):
        return None
    text = str(smiles)
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        try:
            mol = Chem.MolFromSmiles(text, sanitize=False)
        except Exception:
            mol = None
    if mol is None:
        try:
            mol = Chem.MolFromSmarts(text)
        except Exception:
            mol = None
    return mol


def ci_log_or(up_in: int, down_in: int, up_out: int, down_out: int) -> tuple[float, float, float, float, float]:
    if up_in + down_in == 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    log_or = math.log(((up_in + 0.5) * (down_out + 0.5)) / ((down_in + 0.5) * (up_out + 0.5)))
    se = math.sqrt(
        1 / (up_in + 0.5)
        + 1 / (down_in + 0.5)
        + 1 / (up_out + 0.5)
        + 1 / (down_out + 0.5)
    )
    odds, p = fisher_exact([[up_in, down_in], [up_out, down_out]])
    return float(log_or), float(log_or - 1.96 * se), float(log_or + 1.96 * se), float(odds), float(p)


def bh_qvalues(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce").fillna(1.0).to_numpy(dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    n = len(p)
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = q
    return pd.Series(out, index=pvals.index)


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
        if ext == "png":
            kwargs["dpi"] = 450
        fig.savefig(FIG / f"{stem}.{ext}", **kwargs)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(SRC / "figure5e_panel_c_groups_used.csv")
    fragments = pd.read_csv(SRC / "figure5e_panel_c_group_fragments_used.csv")
    rows = pd.read_csv(V1_SRC / "figure5e_cmap24_external_response_rows_used.csv")
    rows = rows[rows["external_direction"].isin(["up", "down"])].copy()
    rows["external_is_up"] = rows["external_direction"].eq("up")
    if "direct_explanation_overlap" in rows.columns:
        rows = rows[~rows["direct_explanation_overlap"].astype(bool)].copy()
    compounds = rows[["ChemicalID_std", "ChemicalName", "smiles", "standard_inchikey"]].drop_duplicates(
        "ChemicalID_std"
    )
    panel["proposed_group_label"] = pd.Categorical(
        panel["proposed_group_label"], GROUP_ORDER, ordered=True
    )
    return panel.sort_values("proposed_group_label"), fragments, rows, compounds


def query_hitset(
    compounds: pd.DataFrame,
    query_smiles: str,
    *,
    use_chirality: bool = False,
) -> set[str]:
    query = safe_mol(query_smiles)
    if query is None:
        return set()
    hits: set[str] = set()
    for compound in compounds.itertuples(index=False):
        mol = safe_mol(compound.smiles)
        if mol is None:
            continue
        try:
            if mol.HasSubstructMatch(query, useChirality=use_chirality):
                hits.add(str(compound.ChemicalID_std))
        except Exception:
            pass
    return hits


def summarize_hitsets(
    rows: pd.DataFrame,
    panel: pd.DataFrame,
    hitsets: dict[str, set[str]],
    strategy: str,
) -> pd.DataFrame:
    ids = rows["ChemicalID_std"].astype(str)
    records = []
    for group in GROUP_ORDER:
        meta = panel[panel["proposed_group_label"].eq(group)].iloc[0]
        hitset = hitsets.get(group, set())
        contains = ids.isin(hitset)
        exposed = rows[contains]
        background = rows[~contains]
        up_in = int(exposed["external_is_up"].sum())
        down_in = int((~exposed["external_is_up"]).sum())
        up_out = int(background["external_is_up"].sum())
        down_out = int((~background["external_is_up"]).sum())
        log_or, low, high, odds, p = ci_log_or(up_in, down_in, up_out, down_out)
        expected_sign = 1 if meta.direction == "up" else -1
        records.append(
            {
                "strategy": strategy,
                "group": group,
                "cluster_rank": int(meta.cluster_rank),
                "internal_direction": meta.direction,
                "internal_log_or_up": float(meta.log_odds_ratio_up),
                "representative_item": meta.representative_item,
                "external_hit_compounds": len(hitset),
                "external_exposed_events": len(exposed),
                "external_up_in": up_in,
                "external_down_in": down_in,
                "external_up_fraction_exposed": up_in / max(up_in + down_in, 1),
                "external_up_fraction_background": up_out / max(up_out + down_out, 1),
                "external_log_or_up": log_or,
                "external_log_or_low": low,
                "external_log_or_high": high,
                "external_odds_ratio_up": odds,
                "external_fisher_p": p,
                "external_direction_matches_internal": bool(np.sign(log_or) == expected_sign)
                if not pd.isna(log_or)
                else False,
            }
        )
    out = pd.DataFrame(records)
    out["external_bh_q"] = bh_qvalues(out["external_fisher_p"])
    return out


def summarize_gene_conditioned(
    rows: pd.DataFrame,
    panel: pd.DataFrame,
    hitsets: dict[str, set[str]],
    strategy: str,
    *,
    min_exposed_events: int = 20,
    min_background_events: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = rows["ChemicalID_std"].astype(str).reset_index(drop=True)
    rows_reset = rows.reset_index(drop=True)
    tests: list[dict[str, object]] = []
    for group in GROUP_ORDER:
        meta = panel[panel["proposed_group_label"].eq(group)].iloc[0]
        contains_all = ids.isin(hitsets.get(group, set())).to_numpy(dtype=bool)
        expected_sign = 1 if meta.direction == "up" else -1
        for (gene_id, gene_symbol), sub in rows_reset.groupby(["GeneID_std", "GeneSymbol"], dropna=False):
            idx = sub.index.to_numpy()
            contains = contains_all[idx]
            n_in = int(contains.sum())
            n_out = int((~contains).sum())
            if n_in < min_exposed_events or n_out < min_background_events:
                continue
            is_up = sub["external_is_up"].to_numpy(dtype=bool)
            up_in = int(is_up[contains].sum())
            down_in = n_in - up_in
            up_out = int(is_up[~contains].sum())
            down_out = n_out - up_out
            log_or, low, high, odds, p = ci_log_or(up_in, down_in, up_out, down_out)
            tests.append(
                {
                    "strategy": strategy,
                    "group": group,
                    "internal_direction": meta.direction,
                    "GeneID_std": gene_id,
                    "GeneSymbol": gene_symbol,
                    "external_exposed_events": n_in,
                    "external_background_events": n_out,
                    "external_up_in": up_in,
                    "external_down_in": down_in,
                    "external_up_out": up_out,
                    "external_down_out": down_out,
                    "external_log_or_up": log_or,
                    "external_log_or_low": low,
                    "external_log_or_high": high,
                    "external_odds_ratio_up": odds,
                    "external_fisher_p": p,
                    "external_direction_matches_internal": bool(np.sign(log_or) == expected_sign),
                }
            )
    test_df = pd.DataFrame(tests)
    if len(test_df):
        test_df["external_bh_q"] = bh_qvalues(test_df["external_fisher_p"])
        test_df["significant_q10_abs050"] = (test_df["external_bh_q"] <= 0.10) & (
            test_df["external_log_or_up"].abs() >= 0.50
        )

    counts: list[dict[str, object]] = []
    for group in GROUP_ORDER:
        meta = panel[panel["proposed_group_label"].eq(group)].iloc[0]
        sub = test_df[test_df["group"].eq(group)] if len(test_df) else pd.DataFrame()
        sig = sub[sub["significant_q10_abs050"]] if len(sub) else pd.DataFrame()
        expected_sign = 1 if meta.direction == "up" else -1
        counts.append(
            {
                "strategy": strategy,
                "group": group,
                "internal_direction": meta.direction,
                "n_tested_genes": int(sub["GeneID_std"].nunique()) if len(sub) else 0,
                "n_significant_genes": int(len(sig)),
                "n_direction_consistent_genes": int(
                    (np.sign(sig["external_log_or_up"]) == expected_sign).sum()
                )
                if len(sig)
                else 0,
                "n_direction_opposite_genes": int(
                    (np.sign(sig["external_log_or_up"]) == -expected_sign).sum()
                )
                if len(sig)
                else 0,
            }
        )
    return test_df, pd.DataFrame(counts)


def build_current_hitsets() -> dict[str, set[str]]:
    hits = pd.read_csv(SRC / "figure5e_cmap24_compound_substructure_hits_by_group.csv")
    return {g: set(sub["ChemicalID_std"].dropna().astype(str)) for g, sub in hits.groupby("group")}


def build_representative_hitsets(
    panel: pd.DataFrame,
    compounds: pd.DataFrame,
    *,
    use_chirality: bool = False,
) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for row in panel.itertuples(index=False):
        out[row.proposed_group_label] = query_hitset(
            compounds, row.representative_item, use_chirality=use_chirality
        )
    return out


def build_fragment_level_audit(
    fragments: pd.DataFrame,
    rows: pd.DataFrame,
    compounds: pd.DataFrame,
) -> pd.DataFrame:
    ids = rows["ChemicalID_std"].astype(str)
    records: list[dict[str, object]] = []
    for frag in fragments.sort_values(["proposed_group_label", "n_events"], ascending=[True, False]).itertuples(
        index=False
    ):
        hitset = query_hitset(compounds, frag.fragment_smiles, use_chirality=False)
        contains = ids.isin(hitset)
        exposed = rows[contains]
        background = rows[~contains]
        up_in = int(exposed["external_is_up"].sum())
        down_in = int((~exposed["external_is_up"]).sum())
        up_out = int(background["external_is_up"].sum())
        down_out = int((~background["external_is_up"]).sum())
        log_or, low, high, odds, p = ci_log_or(up_in, down_in, up_out, down_out)
        records.append(
            {
                "group": frag.proposed_group_label,
                "fragment_smiles": frag.fragment_smiles,
                "internal_fragment_events": int(frag.n_events),
                "internal_fragment_up_fraction": float(frag.up_fraction),
                "internal_direction": frag.direction,
                "external_hit_compounds": len(hitset),
                "external_exposed_events": len(exposed),
                "external_up_fraction_exposed": up_in / max(up_in + down_in, 1),
                "external_log_or_up": log_or,
                "external_log_or_low": low,
                "external_log_or_high": high,
                "external_fisher_p": p,
            }
        )
    out = pd.DataFrame(records)
    out["external_bh_q"] = bh_qvalues(out["external_fisher_p"])
    return out


def draw_strategy_comparison(summary: pd.DataFrame) -> None:
    setup_style()
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 86 * mm), constrained_layout=False)
    gs = fig.add_gridspec(1, 2, left=0.08, right=0.97, top=0.86, bottom=0.22, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    fig.text(
        0.03,
        0.94,
        "External matching sensitivity for selected-fragment groups",
        fontsize=9.0,
        fontweight="bold",
        color=COLORS["ink"],
    )

    plot = summary[
        summary["strategy"].isin(["current_any_fragment_union", "representative_fragment"])
    ].copy()
    covered_groups = [
        g
        for g in GROUP_ORDER
        if plot[plot["group"].eq(g)]["external_hit_compounds"].fillna(0).max() > 0
    ]
    y_pos = {g: i for i, g in enumerate(covered_groups[::-1])}
    ax.axvline(0, color=COLORS["axis"], lw=0.7)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.55)
    for group in covered_groups:
        sub = plot[plot["group"].eq(group)]
        y = y_pos[group]
        current = sub[sub["strategy"].eq("current_any_fragment_union")]
        rep = sub[sub["strategy"].eq("representative_fragment")]
        if len(current) and len(rep):
            ax.plot(
                [float(current.iloc[0].external_log_or_up), float(rep.iloc[0].external_log_or_up)],
                [y, y],
                color="#D0D0D0",
                lw=1.1,
                zorder=1,
            )
        for strategy, color, marker, face in [
            ("current_any_fragment_union", COLORS["current"], "o", "white"),
            ("representative_fragment", COLORS["rep"], "o", COLORS["rep"]),
        ]:
            row = sub[sub["strategy"].eq(strategy)]
            if row.empty or pd.isna(row.iloc[0].external_log_or_up):
                continue
            x = float(row.iloc[0].external_log_or_up)
            ax.scatter(x, y, s=30, marker=marker, facecolor=face, edgecolor=color, lw=1.0, zorder=3)
    labels = []
    for group in covered_groups[::-1]:
        direction = summary[summary["group"].eq(group)].iloc[0].internal_direction
        labels.append(f"{group}  {direction}")
    ax.set_yticks(list(y_pos.values()), labels)
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")
        tick.set_color(COLORS["up"] if "up" in tick.get_text() else COLORS["down"])
    ax.set_xlim(-0.34, 0.16)
    ax.set_xlabel("External global logOR toward up response")
    ax.set_title("Current union vs representative fragment", loc="left", fontweight="bold", pad=5)
    ax.legend(
        [
            plt.Line2D([0], [0], marker="o", color=COLORS["current"], markerfacecolor="white", lw=0),
            plt.Line2D([0], [0], marker="o", color=COLORS["rep"], markerfacecolor=COLORS["rep"], lw=0),
        ],
        ["any-fragment union", "representative"],
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.00, -0.27),
        ncol=2,
        columnspacing=1.1,
    )
    style_axis(ax)

    rep = summary[
        summary["strategy"].eq("representative_fragment")
        & summary["external_hit_compounds"].gt(0)
    ].copy()
    y = np.arange(len(rep))[::-1]
    ax2.axvline(0, color=COLORS["axis"], lw=0.7)
    ax2.grid(axis="x", color=COLORS["grid"], lw=0.55)
    for yi, row in zip(y, rep.itertuples(index=False), strict=True):
        x = row.external_log_or_up
        color = COLORS["up"] if row.internal_direction == "up" else COLORS["down"]
        ax2.hlines(yi, row.external_log_or_low, row.external_log_or_high, color=color, lw=1.1, alpha=0.75)
        ax2.scatter(x, yi, s=28, color=color, edgecolor="white", lw=0.55, zorder=3)
        ax2.text(
            0.145,
            yi,
            f"{compact_n(row.external_hit_compounds)} cmpd",
            va="center",
            fontsize=5.5,
            color=COLORS["muted"],
        )
    ax2.set_yticks(y, [f"{r.group}  {r.internal_direction}" for r in rep.itertuples(index=False)])
    for tick in ax2.get_yticklabels():
        tick.set_fontweight("bold")
        tick.set_color(COLORS["up"] if "up" in tick.get_text() else COLORS["down"])
    ax2.set_xlim(-0.34, 0.16)
    ax2.set_xlabel("Representative-fragment external logOR")
    ax2.set_title("Representative-fragment matching", loc="left", fontweight="bold", pad=5)
    style_axis(ax2)

    fig.text(
        0.08,
        0.055,
        "CMap2020 24 h audit; overlap rows excluded. D3/U1 had no matched compounds and are omitted from the plotted external-audit rows.",
        fontsize=5.7,
        color=COLORS["muted"],
    )
    save_figure(fig, "figure5e_matching_strategy_comparison_candidate")
    plt.close(fig)


def draw_representative_e(summary: pd.DataFrame, gene_counts: pd.DataFrame) -> None:
    setup_style()
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 78 * mm), constrained_layout=False)
    fig.text(
        0.03,
        0.94,
        "External audit with representative-fragment matching",
        fontsize=9.0,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax1 = fig.add_axes([0.09, 0.30, 0.50, 0.52])
    ax2 = fig.add_axes([0.68, 0.30, 0.25, 0.52])
    data = summary[
        summary["strategy"].eq("representative_fragment")
        & summary["external_hit_compounds"].gt(0)
    ].copy()
    counts = gene_counts.set_index("group")
    y = np.arange(len(data))[::-1]

    ax1.axvline(0, color=COLORS["axis"], lw=0.7)
    ax1.axvspan(-0.34, 0, color=COLORS["down"], alpha=0.045, lw=0)
    ax1.axvspan(0, 0.16, color=COLORS["up"], alpha=0.045, lw=0)
    ax1.grid(axis="x", color=COLORS["grid"], lw=0.55)
    for yi, row in zip(y, data.itertuples(index=False), strict=True):
        color = COLORS["up"] if row.internal_direction == "up" else COLORS["down"]
        ax1.hlines(yi, row.external_log_or_low, row.external_log_or_high, color=color, lw=1.2, alpha=0.78)
        ax1.scatter(row.external_log_or_up, yi, s=30, color=color, edgecolor="white", lw=0.55, zorder=3)
        ax1.text(0.145, yi, f"{compact_n(row.external_hit_compounds)} cmpd", va="center", fontsize=5.5, color=COLORS["muted"])
    ax1.set_yticks(y, [f"{r.group}  {r.internal_direction}" for r in data.itertuples(index=False)])
    for tick in ax1.get_yticklabels():
        tick.set_fontweight("bold")
        tick.set_color(COLORS["up"] if "up" in tick.get_text() else COLORS["down"])
    ax1.set_xlim(-0.34, 0.16)
    ax1.set_xlabel("CMap2020 logOR toward up response")
    ax1.set_title("Global external direction", loc="left", fontweight="bold", pad=5)
    style_axis(ax1)

    ax2.axvline(0, color=COLORS["axis"], lw=0.7)
    ax2.grid(axis="x", color=COLORS["grid"], lw=0.55)
    for yi, row in zip(y, data.itertuples(index=False), strict=True):
        c = counts.loc[row.group] if row.group in counts.index else None
        consistent = int(c.n_direction_consistent_genes) if c is not None else 0
        opposite = int(c.n_direction_opposite_genes) if c is not None else 0
        if consistent + opposite == 0:
            ax2.scatter(0, yi, s=18, facecolor="#F3F3F3", edgecolor="#C8C8C8", lw=0.8, zorder=3)
            continue
        if opposite:
            ax2.barh(yi, -opposite, height=0.42, color=COLORS["opposite"], alpha=0.58, edgecolor="none")
            ax2.text(-opposite - 2.0, yi, str(opposite), ha="right", va="center", fontsize=5.7, color=COLORS["muted"])
        if consistent:
            ax2.barh(yi, consistent, height=0.42, color=COLORS["rep"], alpha=0.86, edgecolor="none")
            ax2.text(consistent + 2.0, yi, str(consistent), ha="left", va="center", fontsize=5.7, color=COLORS["muted"])
    ax2.set_yticks(y, [])
    ax2.set_xlim(-65, 65)
    ax2.set_xlabel("Significant genes")
    ax2.set_title("Gene-conditioned support", loc="left", fontweight="bold", pad=5)
    ax2.text(-38, len(data) - 0.58, "opposite", fontsize=5.5, color=COLORS["opposite"], ha="center")
    ax2.text(37, len(data) - 0.58, "consistent", fontsize=5.5, color=COLORS["rep"], ha="center")
    style_axis(ax2)

    fig.text(
        0.09,
        0.075,
        "CMap2020 24 h audit; overlap rows excluded. D3/U1 had no matched compounds and are reported as coverage limitations, not plotted rows.",
        fontsize=5.6,
        color=COLORS["muted"],
    )
    save_figure(fig, "panel_e_representative_fragment_matching_candidate")
    plt.close(fig)


def draw_fragment_level(fragment_audit: pd.DataFrame) -> None:
    setup_style()
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 88 * mm), constrained_layout=False)
    ax = fig.add_axes([0.09, 0.23, 0.78, 0.62])
    fig.text(
        0.03,
        0.94,
        "Fragment-level external audit of selected-fragment groups",
        fontsize=9.0,
        fontweight="bold",
        color=COLORS["ink"],
    )
    y_pos = {g: i for i, g in enumerate(GROUP_ORDER[::-1])}
    ax.axvline(0, color=COLORS["axis"], lw=0.7)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.55)
    rng = np.random.default_rng(7)
    for group in GROUP_ORDER:
        sub = fragment_audit[fragment_audit["group"].eq(group)].copy()
        y0 = y_pos[group]
        for _, row in sub.iterrows():
            if pd.isna(row.external_log_or_up):
                continue
            direction_color = COLORS["up"] if row.internal_direction == "up" else COLORS["down"]
            jitter = rng.uniform(-0.12, 0.12)
            size = 13 + min(float(row.external_exposed_events), 30000) / 1200
            ax.hlines(
                y0 + jitter,
                row.external_log_or_low,
                row.external_log_or_high,
                color=direction_color,
                lw=0.75,
                alpha=0.35,
                zorder=1,
            )
            ax.scatter(
                row.external_log_or_up,
                y0 + jitter,
                s=size,
                facecolor=direction_color,
                edgecolor="white",
                lw=0.45,
                alpha=0.82,
                zorder=2,
            )
        rep = sub.sort_values("internal_fragment_events", ascending=False).head(1)
        if len(rep):
            row = rep.iloc[0]
            ax.text(
                0.165,
                y0,
                f"{len(sub)} fragments; top {compact_n(row.external_hit_compounds)} cmpd",
                va="center",
                fontsize=5.6,
                color=COLORS["muted"],
            )
    ax.set_yticks(list(y_pos.values()), [g for g in GROUP_ORDER[::-1]])
    for tick in ax.get_yticklabels():
        group = tick.get_text()
        direction = fragment_audit[fragment_audit["group"].eq(group)].iloc[0].internal_direction
        tick.set_fontweight("bold")
        tick.set_color(COLORS["up"] if direction == "up" else COLORS["down"])
    ax.set_xlim(-0.36, 0.22)
    ax.set_xlabel("External logOR toward up response per selected fragment")
    ax.set_title("Each dot is one selected_fragment_smiles; size scales with external rows", loc="left", fontweight="bold", pad=5)
    style_axis(ax)
    fig.text(
        0.09,
        0.075,
        "This view tests whether a group-level signal is driven by a consistent core fragment or by heterogeneous fragments. It is better suited for SI than the main panel.",
        fontsize=5.7,
        color=COLORS["muted"],
    )
    save_figure(fig, "supp_figure5e_fragment_level_external_audit_candidate")
    plt.close(fig)


def main() -> None:
    panel, fragments, rows, compounds = load_inputs()
    current_hitsets = build_current_hitsets()
    rep_hitsets = build_representative_hitsets(panel, compounds, use_chirality=False)
    rep_chiral_hitsets = build_representative_hitsets(panel, compounds, use_chirality=True)

    summary = pd.concat(
        [
            summarize_hitsets(rows, panel, current_hitsets, "current_any_fragment_union"),
            summarize_hitsets(rows, panel, rep_hitsets, "representative_fragment"),
            summarize_hitsets(rows, panel, rep_chiral_hitsets, "representative_fragment_chiral"),
        ],
        ignore_index=True,
    )
    gene_tests, gene_counts = summarize_gene_conditioned(rows, panel, rep_hitsets, "representative_fragment")
    fragment_audit = build_fragment_level_audit(fragments, rows, compounds)

    summary.to_csv(DATA / "figure5e_matching_strategy_global_summary_candidate.csv", index=False)
    gene_tests.to_csv(DATA / "figure5e_representative_gene_conditioned_tests_candidate.csv", index=False)
    gene_counts.to_csv(DATA / "figure5e_representative_gene_conditioned_counts_candidate.csv", index=False)
    fragment_audit.to_csv(DATA / "figure5e_fragment_level_external_audit_candidate.csv", index=False)

    draw_strategy_comparison(summary)
    draw_representative_e(summary, gene_counts)
    draw_fragment_level(fragment_audit)

    print(DATA / "figure5e_matching_strategy_global_summary_candidate.csv")
    print(DATA / "figure5e_representative_gene_conditioned_counts_candidate.csv")
    print(DATA / "figure5e_fragment_level_external_audit_candidate.csv")
    print(FIG / "figure5e_matching_strategy_comparison_candidate.png")
    print(FIG / "panel_e_representative_fragment_matching_candidate.png")
    print(FIG / "supp_figure5e_fragment_level_external_audit_candidate.png")


if __name__ == "__main__":
    main()
