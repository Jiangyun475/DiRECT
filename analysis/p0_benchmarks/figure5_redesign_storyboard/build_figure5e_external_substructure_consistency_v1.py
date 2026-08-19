#!/usr/bin/env python3
"""Build Figure 5E external selected-substructure consistency analysis.

The main external layer uses local CMap2020 24h chemical-cold response rows.
This is an operating-domain/time-shift consistency check, not an independent
GEO-style external accuracy benchmark.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
sys.path.insert(0, str(HERE))

from search_cluster_strategies_v1 import Strategy, load_events, make_item_table, relabel_clusters  # noqa: E402


OUT = HERE / "outputs_v1" / "figure5e_external_substructure_consistency_v1"
EXPANDED = HERE / "outputs_v1" / "cluster_strategy_search_expanded_v2"
CMAP_MANIFEST = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/l1000_like_literature_screen/"
    "lincs_cmap_queue/distribution_matched_24h_inputs_v1/"
    "cmap2020_24h_chemical_cold_runner_input_manifest_v1.csv"
)
GEO_PANEL = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/"
    "clean_balanced_external_de_panel/figure6_clean_balanced_external_de_panel_l1000_strict_v1.csv"
)
HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/"
    "high_confidence_events_with_fragment_families.csv"
)


def safe_mol(smiles: str | float | None) -> Chem.Mol | None:
    if smiles is None or pd.isna(smiles):
        return None
    try:
        return Chem.MolFromSmiles(str(smiles))
    except Exception:
        return None


def safe_query_mol(pattern: str | float | None) -> Chem.Mol | None:
    if pattern is None or pd.isna(pattern):
        return None
    text = str(pattern)
    mol = Chem.MolFromSmiles(text)
    if mol is not None:
        return mol
    mol = Chem.MolFromSmiles(text, sanitize=False)
    if mol is not None:
        return mol
    try:
        return Chem.MolFromSmarts(text)
    except Exception:
        return None


def ci_log_or(up_in: int, down_in: int, up_out: int, down_out: int) -> tuple[float, float, float, float, float]:
    log_or = math.log(((up_in + 0.5) * (down_out + 0.5)) / ((down_in + 0.5) * (up_out + 0.5)))
    se = math.sqrt(
        1 / (up_in + 0.5)
        + 1 / (down_in + 0.5)
        + 1 / (up_out + 0.5)
        + 1 / (down_out + 0.5)
    )
    low = log_or - 1.96 * se
    high = log_or + 1.96 * se
    odds, p = fisher_exact([[up_in, down_in], [up_out, down_out]])
    return log_or, low, high, float(odds), float(p)


def bh_qvalues(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce").fillna(1.0).to_numpy(dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = q
    return pd.Series(out, index=pvals.index)


def load_panel_groups() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(EXPANDED / "recommended_panel_c_selected_fragment_groups_expanded_v2.csv")
    spec = Strategy(
        "frag_butina_r2_cut050_min020",
        "selected_fragment",
        "butina",
        "selected_fragment_smiles",
        20,
        0.50,
        2,
        1024,
    )
    events = load_events()
    items = relabel_clusters(make_item_table(events, spec))
    panel_ranks = set(panel["cluster_rank"].astype(int))
    fragments = items[items["cluster_rank"].isin(panel_ranks)].copy()
    fragments = fragments.merge(
        panel[
            [
                "proposed_group_label",
                "cluster_rank",
                "direction",
                "log_odds_ratio_up",
                "representative_item",
            ]
        ],
        on="cluster_rank",
        how="left",
    )
    fragments = fragments.rename(columns={"item": "fragment_smiles"})
    fragments["query_parse_ok"] = fragments["fragment_smiles"].map(lambda s: safe_query_mol(s) is not None)
    panel.to_csv(OUT / "figure5e_panel_c_groups_used.csv", index=False)
    fragments.to_csv(OUT / "figure5e_panel_c_group_fragments_used.csv", index=False)
    return panel, fragments


def load_cmap24_rows() -> pd.DataFrame:
    manifest = pd.read_csv(CMAP_MANIFEST)
    frames: list[pd.DataFrame] = []
    usecols = [
        "event_id",
        "dataset_id",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std",
        "logFC",
        "external_direction",
        "smiles",
        "standard_inchikey",
        "ChemicalID_std",
        "split_cell",
        "split_fold",
        "zscore",
    ]
    for row in manifest.itertuples(index=False):
        df = pd.read_csv(row.input_csv, usecols=usecols)
        df["manifest_cell"] = row.cell
        df["manifest_fold"] = row.fold
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data = data.dropna(subset=["smiles", "external_direction"]).copy()
    data = data[data["external_direction"].isin(["up", "down"])].copy()
    data["external_is_up"] = data["external_direction"].eq("up")
    data["event_key"] = (
        data["cell_line"].astype(str)
        + "|"
        + data["ChemicalID_std"].astype(str)
        + "|"
        + data["GeneID_std"].astype(str)
        + "|"
        + data["zscore"].round(6).astype(str)
    )
    before = len(data)
    data = data.drop_duplicates("event_key").copy()
    data["dedup_removed_rows"] = before - len(data)
    if HIGH_CONF.exists():
        high = pd.read_csv(HIGH_CONF, usecols=["cell", "fold", "dataset_index"])
        high["overlap_key"] = (
            high["cell"].astype(str)
            + "|"
            + high["fold"].astype(int).astype(str)
            + "|"
            + high["dataset_index"].astype(int).astype(str)
        )
        overlap_keys = set(high["overlap_key"])
        data["explanation_overlap_key"] = (
            data["split_cell"].astype(str)
            + "|"
            + data["split_fold"].astype(int).astype(str)
            + "|"
            + data["event_id"].astype(int).astype(str)
        )
        data["direct_explanation_overlap"] = data["explanation_overlap_key"].isin(overlap_keys)
    else:
        data["explanation_overlap_key"] = ""
        data["direct_explanation_overlap"] = False
    data.to_csv(OUT / "figure5e_cmap24_external_response_rows_used.csv", index=False)
    return data


def build_containment_matrix(rows: pd.DataFrame, fragments: pd.DataFrame) -> pd.DataFrame:
    unique_compounds = (
        rows[["ChemicalID_std", "smiles", "standard_inchikey"]]
        .drop_duplicates("ChemicalID_std")
        .copy()
    )
    unique_compounds["mol"] = unique_compounds["smiles"].map(safe_mol)

    fragment_records = []
    for r in fragments.itertuples(index=False):
        mol = safe_query_mol(r.fragment_smiles)
        if mol is not None:
            fragment_records.append(
                {
                    "group": r.proposed_group_label,
                    "cluster_rank": int(r.cluster_rank),
                    "direction": r.direction,
                    "internal_log_or_up": float(r.log_odds_ratio_up),
                    "fragment_smiles": r.fragment_smiles,
                    "query_mol": mol,
                }
            )

    rows_out = []
    for c in unique_compounds.itertuples(index=False):
        if c.mol is None:
            continue
        for fr in fragment_records:
            try:
                hit = bool(c.mol.HasSubstructMatch(fr["query_mol"]))
            except Exception:
                hit = False
            if hit:
                rows_out.append(
                    {
                        "ChemicalID_std": c.ChemicalID_std,
                        "standard_inchikey": c.standard_inchikey,
                        "smiles": c.smiles,
                        "group": fr["group"],
                        "cluster_rank": fr["cluster_rank"],
                        "direction": fr["direction"],
                        "internal_log_or_up": fr["internal_log_or_up"],
                        "fragment_smiles": fr["fragment_smiles"],
                    }
                )

    hits = pd.DataFrame(rows_out)
    if hits.empty:
        hits = pd.DataFrame(
            columns=[
                "ChemicalID_std",
                "standard_inchikey",
                "smiles",
                "group",
                "cluster_rank",
                "direction",
                "internal_log_or_up",
                "fragment_smiles",
            ]
        )
    hits.to_csv(OUT / "figure5e_cmap24_compound_substructure_hits_long.csv", index=False)
    return hits


def summarize_external(
    rows: pd.DataFrame,
    hits: pd.DataFrame,
    panel: pd.DataFrame,
    subset_label: str,
) -> pd.DataFrame:
    summaries = []
    total_up = int(rows["external_is_up"].sum())
    total_down = int((~rows["external_is_up"]).sum())

    for g in panel.itertuples(index=False):
        group_hits = hits[hits["group"].eq(g.proposed_group_label)]
        hit_compounds = set(group_hits["ChemicalID_std"].dropna().astype(str))
        contains = rows["ChemicalID_std"].astype(str).isin(hit_compounds)
        exposed = rows[contains]
        background = rows[~contains]
        up_in = int(exposed["external_is_up"].sum())
        down_in = int((~exposed["external_is_up"]).sum())
        up_out = int(background["external_is_up"].sum())
        down_out = int((~background["external_is_up"]).sum())
        log_or, low, high, odds, p = ci_log_or(up_in, down_in, up_out, down_out)
        expected_sign = 1 if g.direction == "up" else -1
        summaries.append(
            {
                "group": g.proposed_group_label,
                "analysis_subset": subset_label,
                "cluster_rank": int(g.cluster_rank),
                "internal_direction": g.direction,
                "internal_log_or_up": float(g.log_odds_ratio_up),
                "internal_abs_log_or": abs(float(g.log_odds_ratio_up)),
                "representative_item": g.representative_item,
                "n_query_fragments": int(
                    hits[hits["group"].eq(g.proposed_group_label)]["fragment_smiles"].nunique()
                ),
                "external_hit_compounds": len(hit_compounds),
                "external_exposed_events": len(exposed),
                "external_background_events": len(background),
                "external_up_in": up_in,
                "external_down_in": down_in,
                "external_up_out": up_out,
                "external_down_out": down_out,
                "external_up_fraction_exposed": up_in / max(up_in + down_in, 1),
                "external_up_fraction_background": up_out / max(up_out + down_out, 1),
                "external_log_or_up": log_or,
                "external_log_or_low": low,
                "external_log_or_high": high,
                "external_odds_ratio_up": odds,
                "external_fisher_p": p,
                "external_direction_matches_internal": bool(np.sign(log_or) == expected_sign),
                "all_external_events_up": total_up,
                "all_external_events_down": total_down,
            }
        )

    out = pd.DataFrame(summaries)
    out["external_bh_q"] = bh_qvalues(out["external_fisher_p"])
    return out


def label_shuffle_null(
    rows: pd.DataFrame,
    hits: pd.DataFrame,
    panel: pd.DataFrame,
    subset_label: str,
    n_iter: int = 5000,
    seed: int = 20260623,
) -> pd.DataFrame:
    """Shuffle external response labels while preserving substructure hit sets."""
    rng = np.random.default_rng(seed)
    is_up = rows["external_is_up"].to_numpy(dtype=bool)
    compound_ids = rows["ChemicalID_std"].astype(str)
    records = []
    for g in panel.itertuples(index=False):
        hit_compounds = set(hits[hits["group"].eq(g.proposed_group_label)]["ChemicalID_std"].dropna().astype(str))
        contains = compound_ids.isin(hit_compounds).to_numpy(dtype=bool)
        n_in = int(contains.sum())
        n_out = int((~contains).sum())
        expected_sign = 1 if g.direction == "up" else -1
        for i in range(n_iter):
            shuffled = rng.permutation(is_up)
            if n_in == 0 or n_out == 0:
                log_or = np.nan
                matches = False
            else:
                up_in = int(shuffled[contains].sum())
                down_in = n_in - up_in
                up_out = int(shuffled[~contains].sum())
                down_out = n_out - up_out
                log_or, *_ = ci_log_or(up_in, down_in, up_out, down_out)
                matches = bool(np.sign(log_or) == expected_sign)
            records.append(
                {
                    "group": g.proposed_group_label,
                    "analysis_subset": subset_label,
                    "iteration": i,
                    "hit_compounds": len(hit_compounds),
                    "exposed_events": n_in,
                    "null_log_or_up": log_or,
                    "null_abs_log_or": abs(log_or) if pd.notna(log_or) else np.nan,
                    "null_direction_matches_internal": matches,
                }
            )
    null = pd.DataFrame(records)
    return null


def summarize_geo_support(panel: pd.DataFrame, fragments: pd.DataFrame) -> pd.DataFrame:
    if not GEO_PANEL.exists():
        return pd.DataFrame()
    geo = pd.read_csv(GEO_PANEL)
    geo = geo.dropna(subset=["smiles", "external_direction"]).copy()
    records = []
    for g in panel.itertuples(index=False):
        frag_sub = fragments[fragments["proposed_group_label"].eq(g.proposed_group_label)]
        queries = [(s, safe_mol(s)) for s in frag_sub["fragment_smiles"].dropna().astype(str).unique()]
        queries = [(s, m) for s, m in queries if m is not None]
        hit_rows = []
        for idx, r in geo.iterrows():
            mol = safe_mol(r["smiles"])
            if mol is None:
                continue
            matched = []
            for s, q in queries:
                try:
                    if mol.HasSubstructMatch(q):
                        matched.append(s)
                except Exception:
                    pass
            if matched:
                hit_rows.append((idx, ";".join(matched)))
        if hit_rows:
            idxs = [x[0] for x in hit_rows]
            sub = geo.loc[idxs].copy()
            up = int(sub["external_direction"].eq("up").sum())
            down = int(sub["external_direction"].eq("down").sum())
            n_chem = int(sub["ChemicalName"].nunique())
            n_source = int(sub["source_label"].nunique())
        else:
            up = down = n_chem = n_source = 0
        records.append(
            {
                "group": g.proposed_group_label,
                "internal_direction": g.direction,
                "geo_external_hit_rows": up + down,
                "geo_external_up_rows": up,
                "geo_external_down_rows": down,
                "geo_external_hit_chemicals": n_chem,
                "geo_external_hit_sources": n_source,
            }
        )
    out = pd.DataFrame(records)
    out.to_csv(OUT / "figure5e_geo_external_de_support_qc.csv", index=False)
    return out


def write_report(summary: pd.DataFrame, null: pd.DataFrame, geo: pd.DataFrame, rows: pd.DataFrame) -> None:
    lines = []
    lines.append("# Figure 5E External Substructure Consistency V1")
    lines.append("")
    lines.append("Main data source: CMap2020 L1000 24h chemical-cold response rows.")
    lines.append("Interpretation: operating-domain/time-shift external consistency, not broad independent external accuracy.")
    lines.append("")
    lines.append(f"External rows used: {len(rows):,}")
    lines.append(f"External unique compounds: {rows['ChemicalID_std'].nunique():,}")
    lines.append(f"External unique genes: {rows['GeneID_std'].nunique():,}")
    lines.append(f"Direct explanation-overlap rows: {int(rows['direct_explanation_overlap'].sum()):,}")
    lines.append("")
    lines.append("## Group consistency")
    lines.append("")
    for r in summary.itertuples(index=False):
        lines.append(
            f"- {r.analysis_subset} / {r.group} ({r.internal_direction}): hit compounds={r.external_hit_compounds}, "
            f"events={r.external_exposed_events}, external logOR={r.external_log_or_up:.3f} "
            f"[{r.external_log_or_low:.3f}, {r.external_log_or_high:.3f}], "
            f"match={r.external_direction_matches_internal}, q={r.external_bh_q:.3g}."
        )
    lines.append("")
    if len(null):
        lines.append("## External-direction shuffle null")
        lines.append("")
        for (subset, group), sub in null.groupby(["analysis_subset", "group"]):
            obs = summary[
                summary["analysis_subset"].eq(subset) & summary["group"].eq(group)
            ].iloc[0]
            empirical = (1 + (sub["null_abs_log_or"].fillna(-np.inf) >= abs(obs["external_log_or_up"])).sum()) / (
                len(sub) + 1
            )
            match_rate = sub["null_direction_matches_internal"].mean()
            lines.append(
                f"- {subset} / {group}: empirical p(abs logOR)={empirical:.3g}; "
                f"null direction-match rate={match_rate:.3f}."
            )
    lines.append("")
    if len(geo):
        lines.append("## GEO external DE support QC")
        lines.append("")
        lines.append(
            "The strict GEO external DE panel is sparse and is retained as QC/SI rather than main Figure 5E evidence."
        )
    (OUT / "FIGURE5E_EXTERNAL_SUBSTRUCTURE_CONSISTENCY_V1_CN.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, fragments = load_panel_groups()
    rows = load_cmap24_rows()
    hits = build_containment_matrix(rows, fragments)
    rows_no_overlap = rows[~rows["direct_explanation_overlap"]].copy()
    summary = pd.concat(
        [
            summarize_external(rows, hits, panel, "all_cmap24"),
            summarize_external(rows_no_overlap, hits, panel, "exclude_explanation_overlap"),
        ],
        ignore_index=True,
    )
    summary.to_csv(OUT / "figure5e_cmap24_group_external_consistency_summary.csv", index=False)
    null = pd.concat(
        [
            label_shuffle_null(rows, hits, panel, "all_cmap24", n_iter=5000),
            label_shuffle_null(
                rows_no_overlap,
                hits,
                panel,
                "exclude_explanation_overlap",
                n_iter=5000,
            ),
        ],
        ignore_index=True,
    )
    null.to_csv(OUT / "figure5e_cmap24_external_direction_shuffle_null.csv", index=False)
    geo = summarize_geo_support(panel, fragments)
    write_report(summary, null, geo, rows)
    metadata = {
        "out_dir": str(OUT),
        "main_external_source": str(CMAP_MANIFEST),
        "interpretation": "CMap2020 24h chemical-cold operating-domain/time-shift consistency; not broad independent external accuracy",
        "n_external_rows": int(len(rows)),
        "n_external_rows_excluding_explanation_overlap": int(len(rows_no_overlap)),
        "n_direct_explanation_overlap_rows": int(rows["direct_explanation_overlap"].sum()),
        "n_unique_external_compounds": int(rows["ChemicalID_std"].nunique()),
        "n_unique_external_genes": int(rows["GeneID_std"].nunique()),
        "n_groups": int(len(panel)),
    }
    (OUT / "figure5e_external_substructure_consistency_v1_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote Figure 5E data to {OUT}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
