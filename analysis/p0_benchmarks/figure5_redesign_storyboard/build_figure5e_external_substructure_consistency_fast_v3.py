#!/usr/bin/env python3
"""Fast Figure 5E external selected-substructure response consistency V3.

This version keeps the Figure 5C unsupervised selected-fragment groups fixed and
asks two external CMap2020 24h questions:

1. Global audit: do compounds containing a selected structure group show a
   modest overall up/down response bias?
2. Gene-conditioned audit: for individual genes, are compounds containing the
   structure group more likely to up-regulate or down-regulate that gene than
   compounds not containing the group?

The analysis is an operating-domain/time-shift consistency audit. It is not an
independent causal validation of the selected fragments.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1" / "figure5e_external_substructure_consistency_fast_v3"
V1_OUT = HERE / "outputs_v1" / "figure5e_external_substructure_consistency_v1"
EXPANDED = HERE / "outputs_v1" / "cluster_strategy_search_expanded_v2"
CMAP_MANIFEST = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/l1000_like_literature_screen/"
    "lincs_cmap_queue/distribution_matched_24h_inputs_v1/"
    "cmap2020_24h_chemical_cold_runner_input_manifest_v1.csv"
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
    return float(log_or), float(low), float(high), float(odds), float(p)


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


def load_panel_and_fragments() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(EXPANDED / "recommended_panel_c_selected_fragment_groups_expanded_v2.csv")
    fragments_path = V1_OUT / "figure5e_panel_c_group_fragments_used.csv"
    if not fragments_path.exists():
        raise FileNotFoundError(
            f"Missing {fragments_path}. Run the v1 builder once to stage the C-panel fragments."
        )
    fragments = pd.read_csv(fragments_path)
    fragments = fragments[fragments["proposed_group_label"].isin(panel["proposed_group_label"])].copy()
    fragments["query_parse_ok"] = fragments["fragment_smiles"].map(lambda s: safe_query_mol(s) is not None)
    panel.to_csv(OUT / "figure5e_panel_c_groups_used.csv", index=False)
    fragments.to_csv(OUT / "figure5e_panel_c_group_fragments_used.csv", index=False)
    return panel, fragments


def load_cmap24_rows() -> pd.DataFrame:
    staged = V1_OUT / "figure5e_cmap24_external_response_rows_used.csv"
    if staged.exists():
        data = pd.read_csv(staged)
        data["external_is_up"] = data["external_direction"].eq("up")
        return data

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
    return data


def build_group_compound_hits(rows: pd.DataFrame, fragments: pd.DataFrame) -> pd.DataFrame:
    queries: dict[str, list[tuple[str, Chem.Mol]]] = {}
    for group, sub in fragments.groupby("proposed_group_label"):
        records = []
        for smiles in sorted(sub["fragment_smiles"].dropna().astype(str).unique()):
            mol = safe_query_mol(smiles)
            if mol is not None:
                records.append((smiles, mol))
        queries[group] = records

    compounds = rows[["ChemicalID_std", "ChemicalName", "smiles", "standard_inchikey"]].drop_duplicates(
        "ChemicalID_std"
    )
    out_rows = []
    for compound in compounds.itertuples(index=False):
        mol = safe_mol(compound.smiles)
        if mol is None:
            continue
        for group, group_queries in queries.items():
            matched = []
            for fragment_smiles, query in group_queries:
                try:
                    if mol.HasSubstructMatch(query):
                        matched.append(fragment_smiles)
                except Exception:
                    pass
            if matched:
                out_rows.append(
                    {
                        "ChemicalID_std": compound.ChemicalID_std,
                        "ChemicalName": compound.ChemicalName,
                        "standard_inchikey": compound.standard_inchikey,
                        "smiles": compound.smiles,
                        "group": group,
                        "matched_fragment_count": len(matched),
                        "matched_fragments": ";".join(matched[:8]),
                    }
                )
    hits = pd.DataFrame(out_rows)
    if hits.empty:
        hits = pd.DataFrame(
            columns=[
                "ChemicalID_std",
                "ChemicalName",
                "standard_inchikey",
                "smiles",
                "group",
                "matched_fragment_count",
                "matched_fragments",
            ]
        )
    hits.to_csv(OUT / "figure5e_cmap24_compound_substructure_hits_by_group.csv", index=False)
    return hits


def summarize_global(rows: pd.DataFrame, hits: pd.DataFrame, panel: pd.DataFrame, subset_label: str) -> pd.DataFrame:
    records = []
    compound_ids = rows["ChemicalID_std"].astype(str)
    for g in panel.itertuples(index=False):
        group_hits = set(hits[hits["group"].eq(g.proposed_group_label)]["ChemicalID_std"].dropna().astype(str))
        contains = compound_ids.isin(group_hits)
        exposed = rows[contains]
        background = rows[~contains]
        up_in = int(exposed["external_is_up"].sum())
        down_in = int((~exposed["external_is_up"]).sum())
        up_out = int(background["external_is_up"].sum())
        down_out = int((~background["external_is_up"]).sum())
        log_or, low, high, odds, p = ci_log_or(up_in, down_in, up_out, down_out)
        expected_sign = 1 if g.direction == "up" else -1
        records.append(
            {
                "group": g.proposed_group_label,
                "analysis_subset": subset_label,
                "cluster_rank": int(g.cluster_rank),
                "internal_direction": g.direction,
                "internal_log_or_up": float(g.log_odds_ratio_up),
                "representative_item": g.representative_item,
                "external_hit_compounds": len(group_hits),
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
            }
        )
    out = pd.DataFrame(records)
    out["external_bh_q"] = bh_qvalues(out["external_fisher_p"])
    return out


def summarize_gene_conditioned(
    rows: pd.DataFrame,
    hits: pd.DataFrame,
    panel: pd.DataFrame,
    subset_label: str,
    min_exposed_events: int = 20,
    min_background_events: int = 40,
) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    records = []
    compound_ids = rows["ChemicalID_std"].astype(str)
    for g in panel.itertuples(index=False):
        group_hits = set(hits[hits["group"].eq(g.proposed_group_label)]["ChemicalID_std"].dropna().astype(str))
        contains = compound_ids.isin(group_hits).to_numpy(dtype=bool)
        expected_sign = 1 if g.direction == "up" else -1
        for (gene_id, gene_symbol), sub in rows.groupby(["GeneID_std", "GeneSymbol"], dropna=False):
            idx = sub.index.to_numpy()
            sub_contains = contains[idx]
            n_in = int(sub_contains.sum())
            n_out = int((~sub_contains).sum())
            if n_in < min_exposed_events or n_out < min_background_events:
                continue
            is_up = sub["external_is_up"].to_numpy(dtype=bool)
            up_in = int(is_up[sub_contains].sum())
            down_in = n_in - up_in
            up_out = int(is_up[~sub_contains].sum())
            down_out = n_out - up_out
            log_or, low, high, odds, p = ci_log_or(up_in, down_in, up_out, down_out)
            records.append(
                {
                    "group": g.proposed_group_label,
                    "analysis_subset": subset_label,
                    "cluster_rank": int(g.cluster_rank),
                    "internal_direction": g.direction,
                    "internal_log_or_up": float(g.log_odds_ratio_up),
                    "GeneID_std": gene_id,
                    "GeneSymbol": gene_symbol,
                    "external_exposed_events": n_in,
                    "external_background_events": n_out,
                    "external_up_in": up_in,
                    "external_down_in": down_in,
                    "external_up_out": up_out,
                    "external_down_out": down_out,
                    "external_up_fraction_exposed": up_in / max(n_in, 1),
                    "external_up_fraction_background": up_out / max(n_out, 1),
                    "external_log_or_up": log_or,
                    "external_log_or_low": low,
                    "external_log_or_high": high,
                    "external_odds_ratio_up": odds,
                    "external_fisher_p": p,
                    "external_direction_matches_internal": bool(np.sign(log_or) == expected_sign),
                    "external_signed_internal_aligned_log_or": expected_sign * log_or,
                }
            )
    out = pd.DataFrame(records)
    if len(out):
        out["external_bh_q"] = bh_qvalues(out["external_fisher_p"])
        out["significant_q10_abs025"] = (out["external_bh_q"] <= 0.10) & (
            out["external_log_or_up"].abs() >= 0.25
        )
        out["significant_q10_abs050"] = (out["external_bh_q"] <= 0.10) & (
            out["external_log_or_up"].abs() >= 0.50
        )
    return out


def summarize_gene_counts(gene: pd.DataFrame, panel: pd.DataFrame, subset_label: str) -> pd.DataFrame:
    records = []
    for g in panel.itertuples(index=False):
        sub = gene[gene["group"].eq(g.proposed_group_label)].copy()
        for threshold_col, threshold_label in [
            ("significant_q10_abs025", "q<=0.10 & |logOR|>=0.25"),
            ("significant_q10_abs050", "q<=0.10 & |logOR|>=0.50"),
        ]:
            sig = sub[sub[threshold_col]].copy() if threshold_col in sub else pd.DataFrame()
            up_n = int((sig["external_log_or_up"] > 0).sum()) if len(sig) else 0
            down_n = int((sig["external_log_or_up"] < 0).sum()) if len(sig) else 0
            expected_sign = 1 if g.direction == "up" else -1
            consistent_n = int((np.sign(sig["external_log_or_up"]) == expected_sign).sum()) if len(sig) else 0
            opposite_n = int((np.sign(sig["external_log_or_up"]) == -expected_sign).sum()) if len(sig) else 0
            records.append(
                {
                    "group": g.proposed_group_label,
                    "analysis_subset": subset_label,
                    "internal_direction": g.direction,
                    "internal_log_or_up": float(g.log_odds_ratio_up),
                    "threshold": threshold_label,
                    "n_tested_genes": int(sub["GeneID_std"].nunique()) if len(sub) else 0,
                    "n_significant_genes": int(len(sig)),
                    "n_external_up_biased_genes": up_n,
                    "n_external_down_biased_genes": down_n,
                    "n_direction_consistent_genes": consistent_n,
                    "n_direction_opposite_genes": opposite_n,
                    "direction_consistent_fraction": consistent_n / max(consistent_n + opposite_n, 1),
                }
            )
    return pd.DataFrame(records)


def top_gene_examples(gene: pd.DataFrame, panel: pd.DataFrame, n_per_group: int = 4) -> pd.DataFrame:
    records = []
    for g in panel.itertuples(index=False):
        sub = gene[gene["group"].eq(g.proposed_group_label)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(
            ["external_direction_matches_internal", "external_signed_internal_aligned_log_or", "external_exposed_events"],
            ascending=[False, False, False],
        )
        records.append(sub.head(n_per_group))
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame()


def label_shuffle_null(
    rows: pd.DataFrame,
    hits: pd.DataFrame,
    panel: pd.DataFrame,
    subset_label: str,
    n_iter: int = 5000,
    seed: int = 20260623,
) -> pd.DataFrame:
    """Equivalent fast label-shuffle null.

    Shuffling labels while keeping a fixed hit set only changes how many "up"
    labels fall into the exposed set. That count follows a hypergeometric
    distribution, so we do not need to permute the full 100k-row label vector.
    """
    rng = np.random.default_rng(seed)
    is_up = rows["external_is_up"].to_numpy(dtype=bool)
    total_up = int(is_up.sum())
    total_down = int((~is_up).sum())
    compound_ids = rows["ChemicalID_std"].astype(str)
    records = []
    for g in panel.itertuples(index=False):
        hit_compounds = set(hits[hits["group"].eq(g.proposed_group_label)]["ChemicalID_std"].dropna().astype(str))
        contains = compound_ids.isin(hit_compounds).to_numpy(dtype=bool)
        n_in = int(contains.sum())
        n_out = int((~contains).sum())
        expected_sign = 1 if g.direction == "up" else -1
        up_in = rng.hypergeometric(total_up, total_down, n_in, size=n_iter)
        down_in = n_in - up_in
        up_out = total_up - up_in
        down_out = total_down - down_in
        log_or = np.log(((up_in + 0.5) * (down_out + 0.5)) / ((down_in + 0.5) * (up_out + 0.5)))
        for i, value in enumerate(log_or):
            records.append(
                {
                    "group": g.proposed_group_label,
                    "analysis_subset": subset_label,
                    "iteration": i,
                    "hit_compounds": len(hit_compounds),
                    "exposed_events": n_in,
                    "null_log_or_up": float(value),
                    "null_abs_log_or": float(abs(value)),
                    "null_direction_matches_internal": bool(np.sign(value) == expected_sign),
                }
            )
    return pd.DataFrame(records)


def write_report(
    global_summary: pd.DataFrame,
    gene_summary: pd.DataFrame,
    gene_counts: pd.DataFrame,
    top_genes: pd.DataFrame,
    null: pd.DataFrame,
    rows: pd.DataFrame,
) -> None:
    lines = [
        "# Figure 5E external selected-substructure response consistency fast v3",
        "",
        "主数据源：CMap2020 L1000 24h chemical-cold response rows。",
        "解释边界：这是 operating-domain/time-shift consistency audit，不是独立因果验证。",
        "",
        f"External rows used: {len(rows):,}",
        f"External unique compounds: {rows['ChemicalID_std'].nunique():,}",
        f"External unique genes: {rows['GeneID_std'].nunique():,}",
        f"Direct explanation-overlap rows: {int(rows['direct_explanation_overlap'].sum()):,}",
        "",
        "## Global group-level audit",
        "",
    ]
    for r in global_summary.itertuples(index=False):
        lines.append(
            f"- {r.analysis_subset} / {r.group} ({r.internal_direction}): compounds={r.external_hit_compounds}, "
            f"events={r.external_exposed_events}, logOR={r.external_log_or_up:.3f} "
            f"[{r.external_log_or_low:.3f}, {r.external_log_or_high:.3f}], "
            f"match={r.external_direction_matches_internal}, q={r.external_bh_q:.3g}."
        )
    lines.extend(["", "## Gene-conditioned audit", ""])
    for r in gene_counts.itertuples(index=False):
        lines.append(
            f"- {r.analysis_subset} / {r.group} ({r.internal_direction}; {r.threshold}): "
            f"tested genes={r.n_tested_genes}, significant genes={r.n_significant_genes}, "
            f"consistent={r.n_direction_consistent_genes}, opposite={r.n_direction_opposite_genes}."
        )
    if len(top_genes):
        lines.extend(["", "## Top external gene examples", ""])
        keep = top_genes.sort_values(
            ["group", "external_signed_internal_aligned_log_or"], ascending=[True, False]
        )
        for r in keep.itertuples(index=False):
            lines.append(
                f"- {r.analysis_subset} / {r.group} -> {r.GeneSymbol}: logOR={r.external_log_or_up:.2f}, "
                f"q={r.external_bh_q:.3g}, exposed={r.external_exposed_events}, "
                f"up/down in exposed={r.external_up_in}/{r.external_down_in}."
            )
    if len(null):
        lines.extend(["", "## Label-shuffle null for global audit", ""])
        for (subset, group), sub in null.groupby(["analysis_subset", "group"]):
            obs = global_summary[
                global_summary["analysis_subset"].eq(subset) & global_summary["group"].eq(group)
            ].iloc[0]
            empirical = (1 + (sub["null_abs_log_or"] >= abs(obs["external_log_or_up"])).sum()) / (len(sub) + 1)
            lines.append(f"- {subset} / {group}: empirical p(abs logOR)={empirical:.3g}.")
    (OUT / "FIGURE5E_EXTERNAL_SUBSTRUCTURE_RESPONSE_CONSISTENCY_FAST_V3_CN.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel, fragments = load_panel_and_fragments()
    rows = load_cmap24_rows()
    rows = rows.dropna(subset=["ChemicalID_std", "GeneID_std", "external_direction", "smiles"]).copy()
    rows = rows[rows["external_direction"].isin(["up", "down"])].copy()
    rows["external_is_up"] = rows["external_direction"].eq("up")
    hits = build_group_compound_hits(rows, fragments)

    rows_no_overlap = rows[~rows["direct_explanation_overlap"]].copy()
    global_summary = pd.concat(
        [
            summarize_global(rows, hits, panel, "all_cmap24"),
            summarize_global(rows_no_overlap, hits, panel, "exclude_explanation_overlap"),
        ],
        ignore_index=True,
    )
    gene_summary = pd.concat(
        [
            summarize_gene_conditioned(rows, hits, panel, "all_cmap24"),
            summarize_gene_conditioned(rows_no_overlap, hits, panel, "exclude_explanation_overlap"),
        ],
        ignore_index=True,
    )
    gene_counts = pd.concat(
        [
            summarize_gene_counts(gene_summary[gene_summary["analysis_subset"].eq("all_cmap24")], panel, "all_cmap24"),
            summarize_gene_counts(
                gene_summary[gene_summary["analysis_subset"].eq("exclude_explanation_overlap")],
                panel,
                "exclude_explanation_overlap",
            ),
        ],
        ignore_index=True,
    )
    top_genes = top_gene_examples(
        gene_summary[
            gene_summary["analysis_subset"].eq("exclude_explanation_overlap")
            & gene_summary["significant_q10_abs025"]
        ],
        panel,
        n_per_group=4,
    )
    null = pd.concat(
        [
            label_shuffle_null(rows, hits, panel, "all_cmap24", n_iter=5000),
            label_shuffle_null(rows_no_overlap, hits, panel, "exclude_explanation_overlap", n_iter=5000),
        ],
        ignore_index=True,
    )

    global_summary.to_csv(OUT / "figure5e_cmap24_global_group_consistency_summary.csv", index=False)
    gene_summary.to_csv(OUT / "figure5e_cmap24_gene_conditioned_group_consistency_all_tests.csv", index=False)
    gene_counts.to_csv(OUT / "figure5e_cmap24_gene_conditioned_consistency_counts.csv", index=False)
    top_genes.to_csv(OUT / "figure5e_cmap24_gene_conditioned_top_examples.csv", index=False)
    null.to_csv(OUT / "figure5e_cmap24_global_label_shuffle_null.csv", index=False)
    write_report(global_summary, gene_summary, gene_counts, top_genes, null, rows)
    metadata = {
        "out_dir": str(OUT),
        "source": str(CMAP_MANIFEST),
        "interpretation": "CMap2020 24h chemical-cold operating-domain/time-shift consistency audit",
        "n_external_rows": int(len(rows)),
        "n_external_rows_excluding_explanation_overlap": int(len(rows_no_overlap)),
        "n_direct_explanation_overlap_rows": int(rows["direct_explanation_overlap"].sum()),
        "n_unique_external_compounds": int(rows["ChemicalID_std"].nunique()),
        "n_unique_external_genes": int(rows["GeneID_std"].nunique()),
        "n_groups": int(len(panel)),
        "n_group_compound_hits": int(len(hits)),
        "n_gene_conditioned_tests": int(len(gene_summary)),
    }
    (OUT / "figure5e_external_substructure_response_consistency_fast_v3_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote Figure 5E fast v3 data to {OUT}")
    print(global_summary.to_string(index=False))
    print(gene_counts.to_string(index=False))


if __name__ == "__main__":
    main()
