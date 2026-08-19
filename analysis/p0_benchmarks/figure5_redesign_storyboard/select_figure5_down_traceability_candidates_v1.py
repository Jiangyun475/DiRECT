#!/usr/bin/env python3
"""Optimize Figure 5 down-biased chemical-fragment candidates.

The previous two-denominator audit showed that down-biased examples are often
penalized by broad family denominators such as cyclic amine/down. This script
keeps the family denominator, but adds scaffold-local denominators so we can
distinguish three cases:

* weak direction signal,
* broad family denominator,
* genuinely poor full-compound traceability.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
QC = OUT / "selected_fragment_source_traceability_qc_v1"
DOWN = OUT / "figure5_down_traceability_candidates_v1"
DOWN.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from build_chembl_conditioned_audit_v1 import prepare_assignments, structure_count  # noqa: E402


PRIMARY_STRATEGY = "frag_butina_cut050_min20"
UP_LOCK = ["C37", "C48"]


def dump_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def exact_structures(df: pd.DataFrame) -> int:
    return int(df[df["chembl_exact_mapped"]].drop_duplicates(["compound_id", "standard_inchikey"]).shape[0])


def unique_structures(df: pd.DataFrame) -> int:
    return int(df.drop_duplicates(["compound_id", "standard_inchikey"]).shape[0])


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def dominant_value(df: pd.DataFrame, col: str) -> str:
    vals = df[col].dropna().astype(str)
    if vals.empty:
        return ""
    return str(vals.value_counts().idxmax())


def scaffold_local_metrics(
    exact: pd.DataFrame,
    group: pd.DataFrame,
    family: str,
    direction_label: int,
    top_k: int = 3,
) -> dict:
    same = group[
        group["chembl_exact_mapped"]
        & group["selected_family_primary"].eq(family)
        & group["label"].eq(direction_label)
        & group["murcko_scaffold"].notna()
    ].copy()
    universe = exact[
        exact["selected_family_primary"].eq(family)
        & exact["label"].eq(direction_label)
        & exact["murcko_scaffold"].notna()
    ].copy()
    if same.empty or universe.empty:
        return {
            "dominant_scaffold": "",
            "dominant_scaffold_cluster_structures": 0,
            "dominant_scaffold_denominator_structures": 0,
            "dominant_scaffold_capture_rate": 0.0,
            "top3_scaffolds": "",
            "top3_scaffold_cluster_structures": 0,
            "top3_scaffold_denominator_structures": 0,
            "top3_scaffold_capture_rate": 0.0,
            "n_cluster_scaffolds_same_family_direction": 0,
            "n_universe_scaffolds_same_family_direction": int(universe["murcko_scaffold"].nunique()),
        }

    scaffold_counts = (
        same.drop_duplicates(["compound_id", "standard_inchikey"])
        .groupby("murcko_scaffold")
        .size()
        .sort_values(ascending=False)
    )
    dominant_scaffold = str(scaffold_counts.index[0])
    dom_cluster = same[same["murcko_scaffold"].eq(dominant_scaffold)]
    dom_universe = universe[universe["murcko_scaffold"].eq(dominant_scaffold)]

    top_scaffolds = [str(x) for x in scaffold_counts.head(top_k).index]
    top_cluster = same[same["murcko_scaffold"].isin(top_scaffolds)]
    top_universe = universe[universe["murcko_scaffold"].isin(top_scaffolds)]

    dom_num = unique_structures(dom_cluster)
    dom_den = unique_structures(dom_universe)
    top_num = unique_structures(top_cluster)
    top_den = unique_structures(top_universe)
    return {
        "dominant_scaffold": dominant_scaffold,
        "dominant_scaffold_cluster_structures": dom_num,
        "dominant_scaffold_denominator_structures": dom_den,
        "dominant_scaffold_capture_rate": dom_num / max(dom_den, 1),
        "top3_scaffolds": " || ".join(top_scaffolds),
        "top3_scaffold_cluster_structures": top_num,
        "top3_scaffold_denominator_structures": top_den,
        "top3_scaffold_capture_rate": top_num / max(top_den, 1),
        "n_cluster_scaffolds_same_family_direction": int(same["murcko_scaffold"].nunique()),
        "n_universe_scaffolds_same_family_direction": int(universe["murcko_scaffold"].nunique()),
    }


def build_cluster_down_candidates(mapped: pd.DataFrame) -> pd.DataFrame:
    cluster_qc = pd.read_csv(QC / "selected_fragment_source_traceability_qc_v1_cluster_table.csv")
    exact = mapped[mapped["chembl_exact_mapped"]].copy()

    rows = []
    for row in cluster_qc.itertuples(index=False):
        if clean_text(row.dominant_direction) != "down":
            continue
        cluster_label = clean_text(row.cluster_label)
        group = mapped[mapped["cluster_label"].eq(cluster_label)]
        direction_label = 0
        family = clean_text(row.dominant_family)
        scaffold = scaffold_local_metrics(exact, group, family, direction_label)
        reason_bits = []
        if bool(row.cluster_main_traceability_eligible):
            reason_bits.append("main_traceability_eligible")
        if bool(row.cluster_conditioned_capture_only):
            reason_bits.append("conditioned_capture_only")
        if bool(row.cluster_overbroad_flag):
            reason_bits.append("overbroad_handle")
        if bool(row.cluster_generic_simple_handle_flag):
            reason_bits.append("generic_simple_handle")
        if float(row.direct_to_chembl_structure_rate) < 0.20:
            reason_bits.append("low_full_traceability")
        if float(row.chembl_family_direction_structure_capture_rate) < 0.20:
            reason_bits.append("low_family_direction_capture")
        if scaffold["dominant_scaffold_capture_rate"] >= 0.50 and scaffold["dominant_scaffold_denominator_structures"] >= 10:
            reason_bits.append("strong_scaffold_local_capture")

        score = (
            0.28 * float(row.direct_to_chembl_structure_rate)
            + 0.22 * float(row.chembl_family_direction_structure_capture_rate)
            + 0.22 * float(scaffold["dominant_scaffold_capture_rate"])
            + 0.12 * min(float(row.n_events) / 300.0, 1.0)
            + 0.12 * min(abs(float(row.log_odds_ratio_up)) / 1.5, 1.0)
            + 0.04 * min(float(row.chembl_exact_structures) / 100.0, 1.0)
        )
        if bool(row.cluster_overbroad_flag):
            score -= 0.20
        if bool(row.cluster_generic_simple_handle_flag):
            score -= 0.10
        rows.append(
            {
                "strategy": PRIMARY_STRATEGY,
                "unit": "cluster",
                "cluster_label": cluster_label,
                "dominant_family": family,
                "dominant_direction": "down",
                "n_events": int(row.n_events),
                "n_selected_fragments": int(row.n_selected_fragments),
                "n_main_traceability_fragments": int(row.n_main_traceability_fragments),
                "n_overbroad_fragments": int(row.n_overbroad_fragments),
                "n_generic_simple_fragments": int(row.n_generic_simple_fragments),
                "direct_to_chembl_structure_rate": float(row.direct_to_chembl_structure_rate),
                "chembl_exact_structures": int(row.chembl_exact_structures),
                "family_direction_numerator": int(row.chembl_exact_structures_in_cluster_same_family_same_direction),
                "family_direction_denominator": int(row.chembl_exact_structures_in_family_same_direction),
                "family_direction_capture_rate": float(row.chembl_family_direction_structure_capture_rate),
                "log_odds_ratio_up": float(row.log_odds_ratio_up),
                "bh_q": float(row.bh_q),
                "representative_item": clean_text(row.representative_item),
                "main_traceability_eligible": bool(row.cluster_main_traceability_eligible),
                "conditioned_capture_only": bool(row.cluster_conditioned_capture_only),
                "down_candidate_score": float(score),
                "qc_reason": "; ".join(reason_bits) if reason_bits else "review",
                **scaffold,
            }
        )
    return pd.DataFrame(rows).sort_values("down_candidate_score", ascending=False)


def build_fragment_down_candidates(mapped: pd.DataFrame) -> pd.DataFrame:
    frag_qc = pd.read_csv(QC / "selected_fragment_source_traceability_qc_v1_fragment_table.csv")
    exact = mapped[mapped["chembl_exact_mapped"]].copy()
    rows = []
    for row in frag_qc.itertuples(index=False):
        if clean_text(row.dominant_direction) != "down":
            continue
        fragment = clean_text(row.selected_fragment_smiles)
        group = mapped[mapped["selected_fragment_smiles"].eq(fragment)]
        family = clean_text(row.dominant_family)
        scaffold = scaffold_local_metrics(exact, group, family, 0)
        score = (
            0.30 * float(row.direct_to_chembl_structure_rate)
            + 0.25 * float(row.fragment_family_direction_capture_rate)
            + 0.25 * float(scaffold["dominant_scaffold_capture_rate"])
            + 0.10 * min(float(row.n_events) / 200.0, 1.0)
            + 0.10 * min(abs(float(row.all_log_odds_ratio_up)) / 1.5, 1.0)
        )
        if bool(row.overbroad_handle_flag):
            score -= 0.20
        if bool(row.generic_simple_handle_flag):
            score -= 0.10
        rows.append(
            {
                "strategy": PRIMARY_STRATEGY,
                "unit": "selected_fragment",
                "selected_fragment_smiles": fragment,
                "cluster_label": clean_text(row.cluster_label),
                "dominant_family": family,
                "dominant_direction": "down",
                "n_events": int(row.n_events),
                "n_unique_structures": int(row.n_unique_structures),
                "n_unique_scaffolds": int(row.n_unique_scaffolds),
                "direct_to_chembl_structure_rate": float(row.direct_to_chembl_structure_rate),
                "chembl_exact_structures": int(row.chembl_exact_structures),
                "family_direction_numerator": int(row.chembl_exact_structures_in_fragment_same_family_same_direction),
                "family_direction_denominator": int(row.chembl_exact_structures_in_family_same_direction),
                "family_direction_capture_rate": float(row.fragment_family_direction_capture_rate),
                "log_odds_ratio_up": float(row.all_log_odds_ratio_up),
                "bh_q": float(row.all_bh_q),
                "main_traceability_eligible": bool(row.main_traceability_eligible),
                "overbroad_handle_flag": bool(row.overbroad_handle_flag),
                "generic_simple_handle_flag": bool(row.generic_simple_handle_flag),
                "down_candidate_score": float(score),
                "qc_reason": clean_text(row.qc_reason),
                **scaffold,
            }
        )
    return pd.DataFrame(rows).sort_values("down_candidate_score", ascending=False)


def choose_recommendations(cluster_down: pd.DataFrame) -> pd.DataFrame:
    cluster_qc = pd.read_csv(QC / "selected_fragment_source_traceability_qc_v1_cluster_table.csv")
    up = cluster_qc[cluster_qc["cluster_label"].isin(UP_LOCK)].copy()
    up["recommended_role"] = "main_up_locked"
    up["selection_note"] = "high traceability and high ChEMBL-conditioned capture"

    down_pool = cluster_down[
        cluster_down["main_traceability_eligible"]
        & (cluster_down["n_main_traceability_fragments"] >= 1)
        & (cluster_down["bh_q"] < 0.05)
    ].copy()
    # Keep at most one broad cyclic-amine high-n example and one more traceable
    # smaller example, so the final display is not two versions of the same
    # denominator problem.
    selected = []
    high_n = down_pool.sort_values(["n_events", "down_candidate_score"], ascending=False).head(1)
    if not high_n.empty:
        selected.append(high_n.iloc[0])
    remaining = down_pool[~down_pool["cluster_label"].isin([r["cluster_label"] for r in selected])]
    traceable = remaining.sort_values(
        ["direct_to_chembl_structure_rate", "down_candidate_score"], ascending=False
    ).head(1)
    if not traceable.empty:
        selected.append(traceable.iloc[0])
    down = pd.DataFrame(selected)
    down["recommended_role"] = "main_down_candidate"
    down["selection_note"] = np.where(
        down["cluster_label"].eq("C13"),
        "large stable down-biased cyclic-amine example; family denominator remains broad",
        "more traceable down-biased example; smaller n",
    )

    up_keep = up[
        [
            "cluster_label",
            "dominant_direction",
            "dominant_family",
            "n_events",
            "direct_to_chembl_structure_rate",
            "chembl_family_direction_structure_capture_rate",
            "representative_item",
            "recommended_role",
            "selection_note",
        ]
    ].rename(columns={"chembl_family_direction_structure_capture_rate": "family_direction_capture_rate"})
    down_keep = down[
        [
            "cluster_label",
            "dominant_direction",
            "dominant_family",
            "n_events",
            "direct_to_chembl_structure_rate",
            "family_direction_capture_rate",
            "dominant_scaffold_capture_rate",
            "representative_item",
            "recommended_role",
            "selection_note",
        ]
    ]
    return pd.concat([up_keep, down_keep], ignore_index=True, sort=False)


def write_report(cluster_down: pd.DataFrame, fragment_down: pd.DataFrame, rec: pd.DataFrame, summary: dict) -> None:
    eligible_cols = [
        "cluster_label",
        "dominant_family",
        "n_events",
        "direct_to_chembl_structure_rate",
        "family_direction_numerator",
        "family_direction_denominator",
        "family_direction_capture_rate",
        "dominant_scaffold_cluster_structures",
        "dominant_scaffold_denominator_structures",
        "dominant_scaffold_capture_rate",
        "log_odds_ratio_up",
        "bh_q",
        "down_candidate_score",
        "qc_reason",
        "representative_item",
    ]
    eligible_down = cluster_down[cluster_down["main_traceability_eligible"]][eligible_cols].copy()
    lines = [
        "# Figure 5 down traceability candidate optimization v1",
        "",
        "## 目的",
        "",
        "专门优化 Figure 5 的 down-biased chemical-fragment examples。核心不是只找漂亮数字，而是判断下调命中率低到底来自 broad family denominator、full-compound traceability 低，还是方向信号弱。",
        "",
        "## 主要发现",
        "",
        f"- down cluster candidates: {summary['n_down_cluster_candidates']}",
        f"- main-traceability-eligible down clusters: {summary['n_main_traceability_down_clusters']}",
        f"- conditioned-capture-only down clusters: {summary['n_conditioned_capture_only_down_clusters']}",
        "",
        "## 关键结论",
        "",
        "1. `cyclic amine/down` 的 family denominator 很大，因此 C13/C20 在 family-level capture 上天然吃亏。",
        "2. scaffold-local denominator 经常出现 100% capture，因为许多 Murcko scaffolds 在当前 ChEMBL exact-match explanation subset 中只落在一个 cluster；它能说明 family denominator 太宽，但不能单独作为正文命中率。",
        "3. 真正可用于正文的 down 候选只有 3 个：C13、C20、C80。C13 样本量稳；C80 traceability 更好但 n 小；C20 介于二者之间但 family capture 最低。",
        "",
        "## 推荐 Figure 5 C/D 候选",
        "",
        rec.to_csv(index=False),
        "",
        "## 可用于正文的下调候选",
        "",
        eligible_down.to_csv(index=False),
        "",
        "## 下调 selected-fragment top candidates",
        "",
        fragment_down.head(12).to_csv(index=False),
        "",
        "## 解释",
        "",
        "- C13/C20 的低 capture 主要来自 cyclic amine/down denominator 太大。",
        "- C80 的 full-compound traceability 更好，但 n 小。",
        "- C1 的 ChEMBL-conditioned capture 强，但 full-compound traceability 太低且 overbroad，不建议放正文主图。",
        "- 因此正文建议保留两个强 up example，并在 down 中使用一个大样本稳健例子加一个更 traceable 的小样本例子。",
    ]
    (DOWN / "FIGURE5_DOWN_TRACEABILITY_CANDIDATES_V1_CN.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _, mapped = prepare_assignments(PRIMARY_STRATEGY)
    cluster_down = build_cluster_down_candidates(mapped)
    fragment_down = build_fragment_down_candidates(mapped)
    rec = choose_recommendations(cluster_down)

    summary = {
        "strategy": PRIMARY_STRATEGY,
        "n_down_cluster_candidates": int(len(cluster_down)),
        "n_main_traceability_down_clusters": int(cluster_down["main_traceability_eligible"].sum()),
        "n_conditioned_capture_only_down_clusters": int(cluster_down["conditioned_capture_only"].sum()),
        "recommended_clusters": rec["cluster_label"].tolist(),
    }

    family_cols = [
        "strategy",
        "unit",
        "cluster_label",
        "dominant_family",
        "dominant_direction",
        "n_events",
        "direct_to_chembl_structure_rate",
        "chembl_exact_structures",
        "family_direction_numerator",
        "family_direction_denominator",
        "family_direction_capture_rate",
        "log_odds_ratio_up",
        "bh_q",
        "main_traceability_eligible",
        "conditioned_capture_only",
        "qc_reason",
        "representative_item",
    ]
    scaffold_cols = family_cols + [
        "dominant_scaffold",
        "dominant_scaffold_cluster_structures",
        "dominant_scaffold_denominator_structures",
        "dominant_scaffold_capture_rate",
        "top3_scaffolds",
        "top3_scaffold_cluster_structures",
        "top3_scaffold_denominator_structures",
        "top3_scaffold_capture_rate",
        "n_cluster_scaffolds_same_family_direction",
        "n_universe_scaffolds_same_family_direction",
        "down_candidate_score",
    ]
    cluster_down.to_csv(DOWN / "down_candidate_by_family_and_scaffold_denominator.csv", index=False)
    cluster_down[family_cols].to_csv(DOWN / "down_candidate_by_family_denominator.csv", index=False)
    cluster_down[scaffold_cols].to_csv(DOWN / "down_candidate_by_scaffold_denominator.csv", index=False)
    fragment_down.to_csv(DOWN / "down_candidate_by_selected_fragment_denominator.csv", index=False)
    rec.to_csv(DOWN / "figure5_CD_recommended_candidates_v2.csv", index=False)
    dump_json(DOWN / "figure5_down_traceability_candidates_v1_summary.json", summary)
    write_report(cluster_down, fragment_down, rec, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote down candidate optimization to {DOWN}")


if __name__ == "__main__":
    main()
