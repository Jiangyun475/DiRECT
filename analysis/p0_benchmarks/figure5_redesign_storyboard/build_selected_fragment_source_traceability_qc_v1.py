#!/usr/bin/env python3
"""Selected-fragment source and traceability QC for Figure 5.

This audit treats the selected fragment as the primary unit before deciding
which fragment clusters are suitable for Figure 5 C/D. It separates two
denominators:

1. DIRECT-selected denominator: how often full compounds containing a selected
   fragment exact-match ChEMBL.
2. ChEMBL-conditioned denominator: inside the ChEMBL exact-matched DIRECT
   explanation universe, how much same-family/same-direction structure space is
   captured by the fragment or cluster.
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
OUT = HERE / "outputs_v1"
QC = OUT / "selected_fragment_source_traceability_qc_v1"
CHEMBL_CONDITIONED = OUT / "chembl_conditioned_audit_v1"
QC.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from build_chembl_conditioned_audit_v1 import prepare_assignments, structure_count  # noqa: E402
from search_cluster_strategies_v1 import INTERPRETABLE_FAMILIES  # noqa: E402


PRIMARY_STRATEGY = "frag_butina_cut050_min20"


def dump_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_mol(smiles: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is not None:
        return mol
    mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def response_log_or(up: int, down: int, total_up: int, total_down: int, prefix: str = "") -> dict:
    other_up = total_up - up
    other_down = total_down - down
    _, p = fisher_exact([[up, down], [other_up, other_down]])
    log_or = math.log(((up + 0.5) / (down + 0.5)) / ((other_up + 0.5) / (other_down + 0.5)))
    se = math.sqrt(1 / (up + 0.5) + 1 / (down + 0.5) + 1 / (other_up + 0.5) + 1 / (other_down + 0.5))
    return {
        f"{prefix}log_odds_ratio_up": float(log_or),
        f"{prefix}log_or_low": float(log_or - 1.96 * se),
        f"{prefix}log_or_high": float(log_or + 1.96 * se),
        f"{prefix}fisher_p": float(p),
    }


def bh_q(values: pd.Series) -> pd.Series:
    vals = values.fillna(1.0).to_numpy()
    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return pd.Series(out, index=values.index)


def exact_structure_count(df: pd.DataFrame) -> int:
    return int(df[df["chembl_exact_mapped"]].drop_duplicates(["compound_id", "standard_inchikey"]).shape[0])


def build_fragment_qc(mapped: pd.DataFrame) -> pd.DataFrame:
    total_up = int((mapped["label"] == 1).sum())
    total_down = int((mapped["label"] == 0).sum())
    exact = mapped[mapped["chembl_exact_mapped"]].copy()
    exact_total_up = int((exact["label"] == 1).sum())
    exact_total_down = int((exact["label"] == 0).sum())

    family_direction_den = (
        exact.drop_duplicates(["selected_family_primary", "label", "compound_id", "standard_inchikey"])
        .groupby(["selected_family_primary", "label"])
        .size()
        .rename("chembl_exact_structures_in_family_direction")
        .reset_index()
    )
    family_den = (
        exact.drop_duplicates(["selected_family_primary", "compound_id", "standard_inchikey"])
        .groupby("selected_family_primary")
        .size()
        .rename("chembl_exact_structures_in_family")
        .reset_index()
    )

    rows = []
    for fragment, group in mapped.groupby("selected_fragment_smiles"):
        unique_structures = group.drop_duplicates(["compound_id", "standard_inchikey"])
        exact_group = group[group["chembl_exact_mapped"]]
        exact_unique = exact_group.drop_duplicates(["compound_id", "standard_inchikey"])
        up = int((group["label"] == 1).sum())
        down = int((group["label"] == 0).sum())
        exact_up = int((exact_group["label"] == 1).sum())
        exact_down = int((exact_group["label"] == 0).sum())
        family = str(group["selected_family_primary"].value_counts().idxmax())
        direction_label = 1 if up >= down else 0
        direction = "up" if direction_label == 1 else "down"
        family_dir_den = family_direction_den.loc[
            family_direction_den["selected_family_primary"].eq(family)
            & family_direction_den["label"].eq(direction_label),
            "chembl_exact_structures_in_family_direction",
        ]
        family_all_den = family_den.loc[
            family_den["selected_family_primary"].eq(family),
            "chembl_exact_structures_in_family",
        ]
        same_family_same_direction = exact_group[
            exact_group["selected_family_primary"].eq(family) & exact_group["label"].eq(direction_label)
        ]
        same_family = exact_group[exact_group["selected_family_primary"].eq(family)]
        mol = safe_mol(fragment)
        row = {
            "selected_fragment_smiles": fragment,
            "fragment_valid_rdkit": bool(mol is not None),
            "fragment_atoms": int(mol.GetNumAtoms()) if mol is not None else 0,
            "fragment_heavy_atoms": int(mol.GetNumHeavyAtoms()) if mol is not None else 0,
            "dominant_family": family,
            "interpretable_family": family in INTERPRETABLE_FAMILIES,
            "dominant_direction": direction,
            "n_events": int(len(group)),
            "n_up": up,
            "n_down": down,
            "up_fraction": up / max(len(group), 1),
            "n_compounds": int(group["compound_id"].nunique()),
            "n_genes": int(group["gene_id"].nunique()),
            "n_cells": int(group["cell"].nunique()),
            "n_unique_structures": int(len(unique_structures)),
            "n_unique_full_smiles": int(group["smiles"].nunique()),
            "n_unique_scaffolds": int(group["murcko_scaffold"].nunique()),
            "n_cluster_labels": int(group["cluster_label"].nunique()),
            "cluster_label": str(group["cluster_label"].value_counts().idxmax()),
            "cmap_name_missing_rate": float(unique_structures["cmap_name"].isna().mean()),
            "chembl_exact_structures": int(len(exact_unique)),
            "chembl_exact_event_rows": int(len(exact_group)),
            "direct_to_chembl_structure_rate": int(len(exact_unique)) / max(len(unique_structures), 1),
            "chembl_exact_structures_in_family": int(family_all_den.iloc[0]) if len(family_all_den) else 0,
            "chembl_exact_structures_in_fragment_family": structure_count(same_family),
            "chembl_exact_structures_in_family_same_direction": int(family_dir_den.iloc[0]) if len(family_dir_den) else 0,
            "chembl_exact_structures_in_fragment_same_family_same_direction": structure_count(
                same_family_same_direction
            ),
        }
        row["fragment_family_capture_rate"] = row["chembl_exact_structures_in_fragment_family"] / max(
            row["chembl_exact_structures_in_family"], 1
        )
        row["fragment_family_direction_capture_rate"] = row[
            "chembl_exact_structures_in_fragment_same_family_same_direction"
        ] / max(row["chembl_exact_structures_in_family_same_direction"], 1)
        row["scaffolds_per_100_structures"] = row["n_unique_scaffolds"] / max(row["n_unique_structures"], 1) * 100
        row["full_smiles_per_selected_fragment"] = row["n_unique_full_smiles"]
        row.update(response_log_or(up, down, total_up, total_down, prefix="all_"))
        if len(exact_group) > 0:
            row.update(response_log_or(exact_up, exact_down, exact_total_up, exact_total_down, prefix="chembl_subset_"))
        else:
            row.update(
                {
                    "chembl_subset_log_odds_ratio_up": np.nan,
                    "chembl_subset_log_or_low": np.nan,
                    "chembl_subset_log_or_high": np.nan,
                    "chembl_subset_fisher_p": 1.0,
                }
            )
        rows.append(row)

    qc = pd.DataFrame(rows)
    qc["all_bh_q"] = bh_q(qc["all_fisher_p"])
    qc["chembl_subset_bh_q"] = bh_q(qc["chembl_subset_fisher_p"])
    qc["overbroad_handle_flag"] = (
        (qc["n_unique_structures"] >= 1000)
        & (qc["n_unique_scaffolds"] >= 200)
        & (qc["direct_to_chembl_structure_rate"] < 0.10)
    )
    qc["generic_simple_handle_flag"] = (
        qc["selected_fragment_smiles"].isin({"c1ccccc1", "ccccc", "c1ccncc1"})
        | (
            qc["dominant_family"].isin({"aromatic_ring"})
            & (qc["fragment_heavy_atoms"] <= 6)
            & (qc["n_unique_scaffolds"] >= 50)
        )
    )
    qc["low_full_compound_traceability_flag"] = qc["direct_to_chembl_structure_rate"] < 0.20
    qc["strong_conditioned_capture_flag"] = (
        (qc["fragment_family_direction_capture_rate"] >= 0.50)
        & (qc["chembl_exact_structures_in_fragment_same_family_same_direction"] >= 50)
    )
    qc["main_traceability_eligible"] = (
        qc["fragment_valid_rdkit"]
        & qc["interpretable_family"]
        & (qc["n_events"] >= 50)
        & (qc["all_bh_q"] < 0.05)
        & (qc["chembl_exact_structures"] >= 20)
        & (qc["direct_to_chembl_structure_rate"] >= 0.20)
        & (qc["fragment_family_direction_capture_rate"] >= 0.10)
        & ~qc["overbroad_handle_flag"]
        & ~qc["generic_simple_handle_flag"]
    )
    qc["conditioned_capture_only"] = (
        qc["fragment_valid_rdkit"]
        & qc["interpretable_family"]
        & qc["strong_conditioned_capture_flag"]
        & qc["low_full_compound_traceability_flag"]
    )

    def reason(row: pd.Series) -> str:
        flags = []
        if row["main_traceability_eligible"]:
            flags.append("main_traceability_eligible")
        if row["conditioned_capture_only"]:
            flags.append("conditioned_capture_only")
        if row["overbroad_handle_flag"]:
            flags.append("overbroad_handle")
        if row["generic_simple_handle_flag"]:
            flags.append("generic_simple_handle")
        if row["low_full_compound_traceability_flag"]:
            flags.append("low_full_compound_traceability")
        if row["strong_conditioned_capture_flag"]:
            flags.append("strong_conditioned_capture")
        if not row["interpretable_family"]:
            flags.append("uninterpretable_family")
        if row["all_bh_q"] >= 0.05:
            flags.append("weak_direction_bias")
        return "; ".join(flags) if flags else "review"

    qc["qc_reason"] = qc.apply(reason, axis=1)
    return qc.sort_values(["main_traceability_eligible", "strong_conditioned_capture_flag", "n_events"], ascending=False)


def build_cluster_qc(fragment_qc: pd.DataFrame) -> pd.DataFrame:
    part1 = pd.read_csv(CHEMBL_CONDITIONED / f"{PRIMARY_STRATEGY}_part1_direct_to_chembl_by_cluster.csv")
    part2 = pd.read_csv(CHEMBL_CONDITIONED / f"{PRIMARY_STRATEGY}_part2_chembl_conditioned_by_cluster.csv")
    cluster = part1.merge(
        part2[
            [
                "cluster_label",
                "dominant_direction",
                "chembl_exact_structures_in_cluster",
                "chembl_exact_structures_in_dominant_family",
                "chembl_exact_structures_in_cluster_dominant_family",
                "chembl_family_structure_capture_rate",
                "chembl_exact_structures_in_family_same_direction",
                "chembl_exact_structures_in_cluster_same_family_same_direction",
                "chembl_family_direction_structure_capture_rate",
                "chembl_subset_log_or_up",
                "chembl_subset_log_or_low",
                "chembl_subset_log_or_high",
            ]
        ],
        on="cluster_label",
        how="left",
    )
    frag_summary = (
        fragment_qc.groupby("cluster_label")
        .agg(
            n_selected_fragments=("selected_fragment_smiles", "nunique"),
            n_main_traceability_fragments=("main_traceability_eligible", "sum"),
            n_conditioned_capture_only_fragments=("conditioned_capture_only", "sum"),
            n_overbroad_fragments=("overbroad_handle_flag", "sum"),
            n_generic_simple_fragments=("generic_simple_handle_flag", "sum"),
            median_fragment_chembl_rate=("direct_to_chembl_structure_rate", "median"),
            max_fragment_conditioned_capture=("fragment_family_direction_capture_rate", "max"),
            max_fragment_events=("n_events", "max"),
            representative_qc_reason=("qc_reason", lambda s: s.value_counts().idxmax()),
        )
        .reset_index()
    )
    cluster = cluster.merge(frag_summary, on="cluster_label", how="left")
    cluster["abs_log_or"] = cluster["log_odds_ratio_up"].abs()
    cluster["cluster_overbroad_flag"] = cluster["n_overbroad_fragments"].fillna(0).astype(int) > 0
    cluster["cluster_generic_simple_handle_flag"] = cluster["n_generic_simple_fragments"].fillna(0).astype(int) > 0
    cluster["cluster_main_traceability_eligible"] = (
        cluster["interpretable_family"]
        & (cluster["n_events"] >= 50)
        & (cluster["bh_q"] < 0.05)
        & (cluster["chembl_exact_structures"] >= 20)
        & (cluster["direct_to_chembl_structure_rate"] >= 0.20)
        & (cluster["chembl_family_direction_structure_capture_rate"] >= 0.10)
        & (cluster["n_main_traceability_fragments"].fillna(0) >= 1)
        & ~cluster["cluster_overbroad_flag"]
    )
    cluster["cluster_conditioned_capture_only"] = (
        (cluster["chembl_family_direction_structure_capture_rate"].fillna(0) >= 0.50)
        & (cluster["direct_to_chembl_structure_rate"] < 0.20)
        & (cluster["n_events"] >= 50)
        & (cluster["bh_q"] < 0.05)
    )
    cluster["cluster_panel_score"] = (
        0.35 * cluster["direct_to_chembl_structure_rate"].fillna(0)
        + 0.35 * cluster["chembl_family_direction_structure_capture_rate"].fillna(0)
        + 0.20 * np.minimum(cluster["n_events"].fillna(0) / 500, 1.0)
        + 0.10 * np.minimum(cluster["abs_log_or"].fillna(0), 1.5) / 1.5
        - 0.25 * cluster["cluster_overbroad_flag"].astype(float)
        - 0.08 * cluster["cluster_generic_simple_handle_flag"].astype(float)
    )
    return cluster.sort_values("cluster_panel_score", ascending=False)


def simple_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows passed this filter._"
    view = df.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    headers = list(view.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def write_report(fragment_qc: pd.DataFrame, cluster_qc: pd.DataFrame, summary: dict) -> None:
    path = QC / "SELECTED_FRAGMENT_SOURCE_TRACEABILITY_QC_V1_CN.md"
    top_main = cluster_qc[cluster_qc["cluster_main_traceability_eligible"]].head(12)
    top_conditioned = cluster_qc[cluster_qc["cluster_conditioned_capture_only"]].head(8)
    c1 = cluster_qc[cluster_qc["cluster_label"].eq("C1")]
    lines = [
        "# Selected-fragment source and traceability QC v1",
        "",
        "## 目的",
        "",
        "先把 selected fragment 本身作为审计单位，检查它是不是有效、可解释、是否过泛，以及它对应的 full compound 是否能追踪到 ChEMBL。这个 QC 用来决定 Figure 5 C/D 到底应该放哪些 cluster。",
        "",
        "## 两个分母",
        "",
        "1. DIRECT 分母：cluster 或 fragment 内所有 DIRECT high-confidence selected full structures 中，有多少 exact-match 到 ChEMBL。",
        "2. ChEMBL 条件分母：只在已经 exact-match 到 ChEMBL 的 DIRECT explanation universe 内，看 fragment/cluster 捕获多少同 family、同 direction 的 structures。",
        "",
        "## 总体结果",
        "",
        f"- selected fragments: {summary['n_selected_fragments']:,}",
        f"- valid RDKit fragments: {summary['n_valid_fragments']:,}",
        f"- interpretable-family fragments: {summary['n_interpretable_fragments']:,}",
        f"- main traceability eligible fragments: {summary['n_main_traceability_fragments']:,}",
        f"- conditioned-capture-only fragments: {summary['n_conditioned_capture_only_fragments']:,}",
        f"- overbroad handle fragments: {summary['n_overbroad_fragments']:,}",
        f"- generic simple handle fragments: {summary['n_generic_simple_fragments']:,}",
        "",
        "## C1 amino alcohol 为什么不能直接放正文 D",
        "",
    ]
    if not c1.empty:
        r = c1.iloc[0]
        lines += [
            f"- C1 events = {int(r['n_events']):,}; unique structures = {int(r['direct_unique_structures']):,}; ChEMBL exact structures = {int(r['chembl_exact_structures']):,}; DIRECT->ChEMBL = {r['direct_to_chembl_structure_rate'] * 100:.1f}%。",
            f"- C1 selected fragments = {int(r['n_selected_fragments'])}; overbroad fragments = {int(r['n_overbroad_fragments'])}; cluster-level ChEMBL-conditioned capture = {r['chembl_family_direction_structure_capture_rate'] * 100:.1f}%。",
            "- 解释：C1 是 4 个立体相关的小 amino-alcohol handle 共同覆盖大量 full compound analogs，不是一个窄的 full-compound chemical family；因此 cluster-level ChEMBL-conditioned capture 很强，但 full-compound exact-match traceability 很弱。",
            "",
        ]
    lines += [
        "## 正文 C/D 优先候选",
        "",
        simple_markdown_table(top_main[
            [
                "cluster_label",
                "dominant_direction",
                "dominant_family",
                "n_events",
                "direct_to_chembl_structure_rate",
                "chembl_family_direction_structure_capture_rate",
                "cluster_panel_score",
                "representative_item",
            ]
        ]),
        "",
        "## 只适合 SI 或解释性补充的 conditioned-capture 候选",
        "",
        simple_markdown_table(top_conditioned[
            [
                "cluster_label",
                "dominant_direction",
                "dominant_family",
                "n_events",
                "direct_to_chembl_structure_rate",
                "max_fragment_conditioned_capture",
                "chembl_family_direction_structure_capture_rate",
                "representative_qc_reason",
                "representative_item",
            ]
        ]),
        "",
        "## 推荐",
        "",
        "- Figure 5 D 若讲 ChEMBL traceability，优先用 `cluster_main_traceability_eligible=True` 的 cluster。",
        "- C1 可以在 SI 中作为“small selected handle captures ChEMBL-conditioned down amino-alcohol space, but full analog traceability is low”的例子，不建议作为正文 traceability 主例。",
        "- 下调方向可以在 C13/C20/C80 与 C1 之间按故事目标取舍：C13/C20 稳但捕获中等；C80 更 traceable 但 n 小；C1 conditioned capture 强但 full traceability 弱。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _, mapped = prepare_assignments(PRIMARY_STRATEGY)
    fragment_qc = build_fragment_qc(mapped)
    cluster_qc = build_cluster_qc(fragment_qc)

    summary = {
        "strategy": PRIMARY_STRATEGY,
        "n_selected_fragments": int(len(fragment_qc)),
        "n_valid_fragments": int(fragment_qc["fragment_valid_rdkit"].sum()),
        "n_interpretable_fragments": int(fragment_qc["interpretable_family"].sum()),
        "n_main_traceability_fragments": int(fragment_qc["main_traceability_eligible"].sum()),
        "n_conditioned_capture_only_fragments": int(fragment_qc["conditioned_capture_only"].sum()),
        "n_overbroad_fragments": int(fragment_qc["overbroad_handle_flag"].sum()),
        "n_generic_simple_fragments": int(fragment_qc["generic_simple_handle_flag"].sum()),
        "n_cluster_main_traceability_eligible": int(cluster_qc["cluster_main_traceability_eligible"].sum()),
        "n_cluster_conditioned_capture_only": int(cluster_qc["cluster_conditioned_capture_only"].sum()),
    }

    fragment_qc.to_csv(QC / "selected_fragment_source_traceability_qc_v1_fragment_table.csv", index=False)
    cluster_qc.to_csv(QC / "selected_fragment_source_traceability_qc_v1_cluster_table.csv", index=False)
    cluster_qc[cluster_qc["cluster_main_traceability_eligible"]].to_csv(
        QC / "selected_fragment_source_traceability_qc_v1_main_candidate_clusters.csv", index=False
    )
    cluster_qc[cluster_qc["cluster_conditioned_capture_only"]].to_csv(
        QC / "selected_fragment_source_traceability_qc_v1_conditioned_capture_only_clusters.csv", index=False
    )
    dump_json(QC / "selected_fragment_source_traceability_qc_v1_summary.json", summary)
    write_report(fragment_qc, cluster_qc, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote selected-fragment QC to {QC}")


if __name__ == "__main__":
    main()
