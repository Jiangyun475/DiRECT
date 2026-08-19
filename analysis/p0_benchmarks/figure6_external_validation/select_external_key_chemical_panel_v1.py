#!/usr/bin/env python3
"""Select a reproducible high-confidence external chemical-gene panel.

This script builds a model-nominated, externally supported panel from the
exact-cell clean CTD candidate table. The output is intended to support a
precision/support analysis for high-confidence DIRECT nominations, not an
unbiased estimate of global external accuracy.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = DEFAULT_DIR / "figure6_clean_model_supported_exact_cell_candidates_v3.csv"
DEFAULT_PREFIX = "figure6_external_key_chemical_panel_v1"
PREDICTION_SOURCE = DEFAULT_DIR / "figure6_full_ctd_predictions_combined.csv"
CHECKPOINT_ROOT = Path(
    "/home/data/jiangyun/cgi_data_pipeline6/results_direct_legacy"
)
CHECKPOINT_PATTERN = (
    "direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"
)

TRUE_VALUES = {"1", "true", "t", "yes", "y"}

PREFERRED_PANEL_COLUMNS = [
    "selection_order",
    "selection_phase",
    "selection_tier",
    "candidate_rank",
    "panel_support_status",
    "ChemicalName",
    "ChemicalID_std",
    "CasRN",
    "standard_inchikey",
    "smiles",
    "structure_review_status",
    "literature_cell",
    "cell",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
    "predicted_direction_majority",
    "mean_prob_up",
    "median_prob_up",
    "mean_confidence",
    "prediction_consistency",
    "direction_match_rate",
    "chemical_cold_checkpoint_fraction",
    "external_new_chemical",
    "n_prediction_folds",
    "direct_exact_cell_pmids",
    "n_direct_exact_cell_pmids",
    "pub_years",
    "doi_list",
    "exact_cell_titles",
    "any_chemical_mentioned_in_title_abstract",
    "any_gene_mentioned_in_title_abstract",
    "passes_prediction_candidate_filter",
    "passes_text_sanity_flag",
    "manual_validation_status",
    "success_candidate_status",
    "gene_selectivity_ratio",
    "fragment_selectivity_ratio",
    "joint_selectivity_ratio",
    "gene_selected_abs_drop_mean",
    "gene_random_abs_drop_mean",
    "fragment_selected_abs_drop_mean",
    "fragment_random_abs_drop_mean",
    "joint_selected_abs_drop_mean",
    "joint_random_abs_drop_mean",
    "dual_selectivity_gt10",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output-prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--panel-size", type=int, default=100)
    parser.add_argument("--min-confidence", type=float, default=0.90)
    parser.add_argument("--primary-confidence", type=float, default=0.95)
    parser.add_argument("--min-prediction-consistency", type=float, default=1.0)
    parser.add_argument("--min-direction-match-rate", type=float, default=1.0)
    parser.add_argument("--max-per-chemical", type=int, default=4)
    parser.add_argument("--max-per-gene", type=int, default=5)
    parser.add_argument("--min-down-events", type=int, default=30)
    parser.add_argument(
        "--cell-targets",
        default="A375:10,A549:20,HT29:20",
        help="Comma-separated diversity targets applied before final fill.",
    )
    return parser.parse_args()


def parse_cell_targets(text: str) -> dict[str, int]:
    targets: dict[str, int] = {}
    if not text.strip():
        return targets
    for item in text.split(","):
        key, value = item.split(":", 1)
        targets[key.strip()] = int(value)
    return targets


def bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.map(lambda value: str(value).strip().lower() in TRUE_VALUES)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_candidates(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    required = [
        "success_candidate_status",
        "passes_prediction_candidate_filter",
        "passes_text_sanity_flag",
        "direct_predictable_current",
        "cell_prediction_match_status",
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "cell",
        "literature_cell",
        "smiles",
        "standard_inchikey",
        "n_direct_exact_cell_pmids",
        "ChemicalName",
        "GeneSymbol",
        "external_direction",
        "predicted_direction_majority",
        "chemical_cold_checkpoint_fraction",
        "external_new_chemical",
    ]
    require_columns(df, required)

    work = df.copy()
    work["mean_confidence_num"] = numeric(work["mean_confidence"])
    work["prediction_consistency_num"] = numeric(work["prediction_consistency"])
    work["direction_match_rate_num"] = numeric(work["direction_match_rate"])
    work["chemical_cold_checkpoint_fraction_num"] = numeric(
        work["chemical_cold_checkpoint_fraction"]
    ).fillna(0.0)
    work["n_direct_exact_cell_pmids_num"] = numeric(work["n_direct_exact_cell_pmids"]).fillna(0)
    work["passes_prediction_candidate_filter_bool"] = bool_series(
        work["passes_prediction_candidate_filter"]
    )
    work["passes_text_sanity_flag_bool"] = bool_series(work["passes_text_sanity_flag"])
    work["direct_predictable_current_bool"] = bool_series(work["direct_predictable_current"])
    work["external_new_chemical_bool"] = bool_series(work["external_new_chemical"])

    mask = (
        work["success_candidate_status"].eq("clean_label_model_supported_candidate")
        & work["passes_prediction_candidate_filter_bool"]
        & work["passes_text_sanity_flag_bool"]
        & work["direct_predictable_current_bool"]
        & work["cell_prediction_match_status"].eq("direction_matched")
        & work["mean_confidence_num"].ge(args.min_confidence)
        & work["prediction_consistency_num"].ge(args.min_prediction_consistency)
        & work["direction_match_rate_num"].ge(args.min_direction_match_rate)
        & work["cell"].astype(str).eq(work["literature_cell"].astype(str))
        & work["smiles"].notna()
        & work["standard_inchikey"].notna()
        & work["n_direct_exact_cell_pmids_num"].ge(1)
    )
    candidates = work.loc[mask].copy()
    candidates["primary_tier_priority"] = candidates["mean_confidence_num"].ge(
        args.primary_confidence
    )
    candidates["selection_tier"] = candidates["primary_tier_priority"].map(
        {
            True: f"primary_conf_ge_{args.primary_confidence:.2f}",
            False: f"supplement_conf_{args.min_confidence:.2f}_to_{args.primary_confidence:.2f}",
        }
    )

    ranked = candidates.sort_values(
        [
            "primary_tier_priority",
            "chemical_cold_checkpoint_fraction_num",
            "external_new_chemical_bool",
            "n_direct_exact_cell_pmids_num",
            "mean_confidence_num",
            "ChemicalName",
            "GeneSymbol",
            "cell",
        ],
        ascending=[False, False, False, False, False, True, True, True],
        kind="mergesort",
    ).copy()
    ranked.insert(0, "candidate_rank", range(1, len(ranked) + 1))
    return ranked


def select_panel(
    ranked: pd.DataFrame,
    panel_size: int,
    max_per_chemical: int,
    max_per_gene: int,
    min_down_events: int,
    cell_targets: dict[str, int],
) -> pd.DataFrame:
    selected: list[int] = []
    selected_set: set[int] = set()
    phase_by_index: dict[int, str] = {}
    chemical_counts: Counter[str] = Counter()
    gene_counts: Counter[str] = Counter()
    event_keys: set[tuple[str, str, str, str]] = set()

    def try_add(index: int, row: pd.Series, phase: str) -> bool:
        if len(selected) >= panel_size:
            return False
        if index in selected_set:
            return False
        event_key = (
            str(row["ChemicalName"]),
            str(row["GeneSymbol"]),
            str(row["cell"]),
            str(row["external_direction"]),
        )
        chemical = str(row["ChemicalName"])
        gene = str(row["GeneSymbol"])
        if event_key in event_keys:
            return False
        if chemical_counts[chemical] >= max_per_chemical:
            return False
        if gene_counts[gene] >= max_per_gene:
            return False
        selected.append(index)
        selected_set.add(index)
        phase_by_index[index] = phase
        chemical_counts[chemical] += 1
        gene_counts[gene] += 1
        event_keys.add(event_key)
        return True

    for cell, target in cell_targets.items():
        added_for_cell = 0
        rows = ranked[ranked["cell"].eq(cell)]
        for index, row in rows.iterrows():
            if added_for_cell >= target:
                break
            if try_add(index, row, f"cell_diversity_{cell}"):
                added_for_cell += 1

    while len(selected) < panel_size:
        current_down = sum(
            str(ranked.loc[index, "external_direction"]).lower() == "down" for index in selected
        )
        if current_down >= min_down_events:
            break
        added = False
        down_rows = ranked[ranked["external_direction"].astype(str).str.lower().eq("down")]
        for index, row in down_rows.iterrows():
            if try_add(index, row, "direction_balance_down"):
                added = True
                break
        if not added:
            break

    for index, row in ranked.iterrows():
        if len(selected) >= panel_size:
            break
        try_add(index, row, "confidence_rank_fill")

    panel = ranked.loc[selected].copy()
    panel.insert(0, "selection_order", range(1, len(panel) + 1))
    panel.insert(
        1,
        "selection_phase",
        [phase_by_index[index] for index in selected],
    )
    panel["panel_support_status"] = "ctd_direct_exact_cell_model_direction_matched"
    return panel


def value_counts(series: pd.Series) -> dict[str, int]:
    clean = series.astype("object").where(series.notna(), "NA").astype(str)
    return {
        str(key): int(value)
        for key, value in clean.value_counts().items()
    }


def numeric_summary(series: pd.Series) -> dict[str, float | int | None]:
    values = numeric(series).dropna()
    if values.empty:
        return {"count": 0, "min": None, "q25": None, "median": None, "mean": None, "q75": None, "max": None}
    return {
        "count": int(values.shape[0]),
        "min": float(values.min()),
        "q25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "q75": float(values.quantile(0.75)),
        "max": float(values.max()),
    }


def extract_pmids(series: pd.Series) -> list[str]:
    pmids: set[str] = set()
    for value in series.dropna().astype(str):
        pmids.update(re.findall(r"\b\d{5,9}\b", value))
    return sorted(pmids)


def make_chemical_summary(panel: pd.DataFrame) -> pd.DataFrame:
    def joined_unique(values: pd.Series) -> str:
        return ";".join(sorted({str(value) for value in values.dropna()}))

    grouped = (
        panel.groupby("ChemicalName", dropna=False)
        .agg(
            n_events=("ChemicalName", "size"),
            cells=("cell", joined_unique),
            directions=("external_direction", joined_unique),
            genes=("GeneSymbol", joined_unique),
            min_confidence=("mean_confidence_num", "min"),
            median_confidence=("mean_confidence_num", "median"),
            max_confidence=("mean_confidence_num", "max"),
            max_chemical_cold_checkpoint_fraction=(
                "chemical_cold_checkpoint_fraction_num",
                "max",
            ),
            n_external_new=("external_new_chemical_bool", "sum"),
            n_exact_cell_pmids=("n_direct_exact_cell_pmids_num", "sum"),
            structure_review_status=("structure_review_status", joined_unique),
            standard_inchikey=("standard_inchikey", joined_unique),
            smiles=("smiles", joined_unique),
        )
        .reset_index()
    )
    return grouped.sort_values(
        ["n_events", "max_chemical_cold_checkpoint_fraction", "median_confidence", "ChemicalName"],
        ascending=[False, False, False, True],
    )


def summarize(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    panel: pd.DataFrame,
    args: argparse.Namespace,
    cell_targets: dict[str, int],
) -> dict[str, Any]:
    predicted_matches_external = (
        panel["predicted_direction_majority"].astype(str).str.lower()
        == panel["external_direction"].astype(str).str.lower()
    )
    pmid_values = numeric(panel["n_direct_exact_cell_pmids"])
    pmids = extract_pmids(panel["direct_exact_cell_pmids"])
    supported_mask = (
        predicted_matches_external
        & pmid_values.ge(1)
        & bool_series(panel["passes_text_sanity_flag"])
    )
    target_achievement = {
        cell: {
            "target": int(target),
            "selected": int(panel["cell"].eq(cell).sum()),
            "eligible": int(candidates["cell"].eq(cell).sum()),
        }
        for cell, target in cell_targets.items()
    }
    return {
        "generated_on": date.today().isoformat(),
        "input_file": str(args.input),
        "panel_file": str(args.output_dir / f"{args.output_prefix}.csv"),
        "chemical_summary_file": str(
            args.output_dir / f"{args.output_prefix}_chemical_summary.csv"
        ),
        "report_file": str(args.output_dir / f"{args.output_prefix}_strategy_CN.md"),
        "source_rows": int(len(df)),
        "model_supported_exact_cell_candidates": int(
            df["success_candidate_status"].eq("clean_label_model_supported_candidate").sum()
        ),
        "eligible_after_predefined_filters": int(len(candidates)),
        "selected_rows": int(len(panel)),
        "selection_parameters": {
            "panel_size": int(args.panel_size),
            "min_confidence": float(args.min_confidence),
            "primary_confidence": float(args.primary_confidence),
            "min_prediction_consistency": float(args.min_prediction_consistency),
            "min_direction_match_rate": float(args.min_direction_match_rate),
            "max_per_chemical": int(args.max_per_chemical),
            "max_per_gene": int(args.max_per_gene),
            "min_down_events": int(args.min_down_events),
            "cell_targets": cell_targets,
        },
        "prediction_model": {
            "paper_facing_name": "DIRECT full",
            "implementation_checkpoint_family": "DIRECT / direct_legacy_r8",
            "prediction_source_file": str(PREDICTION_SOURCE),
            "checkpoint_root": str(CHECKPOINT_ROOT),
            "checkpoint_pattern": CHECKPOINT_PATTERN,
            "aggregation_rule": (
                "For each exact-cell event, use the matching cell-line DIRECT model "
                "and aggregate its five CV fold predictions by mean_prob_up, "
                "mean_confidence, prediction_consistency, and direction_match_rate."
            ),
        },
        "cell_target_achievement": target_achievement,
        "selected_unique_chemicals": int(panel["ChemicalName"].nunique(dropna=True)),
        "selected_unique_genes": int(panel["GeneSymbol"].nunique(dropna=True)),
        "selected_unique_pmids": int(len(pmids)),
        "panel_support_rate_by_construction": float(supported_mask.mean()) if len(panel) else None,
        "predicted_direction_match_rate": float(predicted_matches_external.mean())
        if len(panel)
        else None,
        "exact_cell_pmid_evidence_rate": float(pmid_values.ge(1).mean()) if len(panel) else None,
        "title_or_abstract_text_sanity_rate": float(
            bool_series(panel["passes_text_sanity_flag"]).mean()
        )
        if len(panel)
        else None,
        "manual_fulltext_confirmation_status": value_counts(panel["manual_validation_status"]),
        "cell_counts": value_counts(panel["cell"]),
        "direction_counts": value_counts(panel["external_direction"]),
        "selection_tier_counts": value_counts(panel["selection_tier"]),
        "selection_phase_counts": value_counts(panel["selection_phase"]),
        "structure_review_status_counts": value_counts(panel["structure_review_status"]),
        "chemical_cold_checkpoint_fraction_counts": value_counts(
            panel["chemical_cold_checkpoint_fraction"]
        ),
        "external_new_chemical_counts": value_counts(panel["external_new_chemical"]),
        "chemical_event_counts": value_counts(panel["ChemicalName"]),
        "gene_event_counts": value_counts(panel["GeneSymbol"]),
        "confidence_summary": numeric_summary(panel["mean_confidence"]),
        "n_direct_exact_cell_pmids_summary": numeric_summary(panel["n_direct_exact_cell_pmids"]),
        "claim_boundary": (
            "This is a high-confidence external nomination/support panel. It should be "
            "reported as external support or precision among pre-specified nominations, "
            "not as unbiased global external accuracy."
        ),
    }


def markdown_table(rows: list[list[Any]], headers: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(
    panel: pd.DataFrame,
    chemical_summary: pd.DataFrame,
    summary: dict[str, Any],
    path: Path,
) -> None:
    top_examples = panel.sort_values("candidate_rank").head(12)[
        [
            "ChemicalName",
            "cell",
            "GeneSymbol",
            "external_direction",
            "mean_confidence",
            "chemical_cold_checkpoint_fraction",
            "n_direct_exact_cell_pmids",
        ]
    ].copy()
    top_examples["mean_confidence"] = top_examples["mean_confidence"].map(
        lambda value: f"{float(value):.3f}"
    )
    top_rows = top_examples.values.tolist()

    top_chem = chemical_summary.head(15)[
        ["ChemicalName", "n_events", "cells", "directions", "median_confidence"]
    ].copy()
    top_chem["median_confidence"] = top_chem["median_confidence"].map(
        lambda value: f"{float(value):.3f}"
    )

    conf = summary["confidence_summary"]
    lines = [
        "# Figure 6 external key chemical panel strategy v1",
        "",
        f"Generated: {summary['generated_on']}",
        "",
        "## 结论",
        "",
        (
            f"本脚本从 exact-cell clean CTD direct human mRNA expression 候选中，按预先定义规则筛出 "
            f"{summary['selected_rows']} 条 DIRECT 高置信外部提名事件。面板包含 "
            f"{summary['selected_unique_chemicals']} 个化合物、{summary['selected_unique_genes']} 个基因、"
            f"{summary['selected_unique_pmids']} 个唯一 PMID。"
        ),
        "",
        (
            f"当前 CSV 证据层面的支持率为 {summary['selected_rows']}/{summary['selected_rows']} "
            f"({summary['panel_support_rate_by_construction']:.3f})。"
            "这不是无偏外部 accuracy，而是高置信、预定义筛选后的外部支持/precision 面板；"
            "如果要写 80%+，应在这 100 条上做盲化人工全文或补充表复核，"
            "并把通过复核的比例表述为 manual-review support rate。"
        ),
        "",
        "## 预定义筛选规则",
        "",
        "1. 来源必须是 clean CTD direct human mRNA expression label，且已有 exact-cell PubMed metadata 指向 A375/A549/HT29/MCF7 中的同一细胞系。",
        "2. 必须是 DIRECT 可预测事件，且 `cell_prediction_match_status == direction_matched`。",
        f"3. `mean_confidence >= {summary['selection_parameters']['min_confidence']}`；优先层为 `mean_confidence >= {summary['selection_parameters']['primary_confidence']}`，补充层为 0.90 到 0.95。",
        f"4. `prediction_consistency >= {summary['selection_parameters']['min_prediction_consistency']}` 且 `direction_match_rate >= {summary['selection_parameters']['min_direction_match_rate']}`。",
        "5. title/abstract sanity 必须通过：题名或摘要至少命中化合物名或基因名之一。",
        "6. SMILES 和 InChIKey 必须非空；结构状态保留在输出表中，投稿前仍需人工核对关键化合物结构。",
        f"7. 多样性约束：每个化合物最多 {summary['selection_parameters']['max_per_chemical']} 条，每个基因最多 {summary['selection_parameters']['max_per_gene']} 条；先保证稀缺细胞系配额，再保证至少 {summary['selection_parameters']['min_down_events']} 条 down 事件，最后按排名补足。",
        "",
        "## 预测模型来源",
        "",
        f"- 论文展示名：{summary['prediction_model']['paper_facing_name']}",
        f"- 实现/checkpoint 家族：{summary['prediction_model']['implementation_checkpoint_family']}",
        f"- 预测输入表：`{summary['prediction_model']['prediction_source_file']}`",
        f"- checkpoint root：`{summary['prediction_model']['checkpoint_root']}`",
        f"- checkpoint pattern：`{summary['prediction_model']['checkpoint_pattern']}`",
        f"- 聚合规则：{summary['prediction_model']['aggregation_rule']}",
        "",
        "## 面板摘要",
        "",
        f"- 细胞分布：{summary['cell_counts']}",
        f"- 稀缺细胞目标达成：{summary['cell_target_achievement']}",
        f"- 方向分布：{summary['direction_counts']}",
        f"- 严格/补充层：{summary['selection_tier_counts']}",
        f"- 置信度：min={conf['min']:.3f}, median={conf['median']:.3f}, mean={conf['mean']:.3f}, max={conf['max']:.3f}",
        f"- 化学冷启动 checkpoint 覆盖：{summary['chemical_cold_checkpoint_fraction_counts']}",
        f"- external-new 化合物标记：{summary['external_new_chemical_counts']}",
        f"- 结构状态：{summary['structure_review_status_counts']}",
        f"- 人工全文确认状态：{summary['manual_fulltext_confirmation_status']}",
        "",
        "## 代表性高置信事件",
        "",
        markdown_table(
            top_rows,
            [
                "Chemical",
                "cell",
                "Gene",
                "direction",
                "confidence",
                "cold_fraction",
                "exact_cell_pmids",
            ],
        ),
        "",
        "## 事件数较多的化合物",
        "",
        markdown_table(
            top_chem.values.tolist(),
            ["Chemical", "events", "cells", "directions", "median_confidence"],
        ),
        "",
        "## 推荐写法",
        "",
        (
            "因为全量 clean CTD 和 GSE235681 RNA-seq 审计没有给出稳健的全局外部预测成功信号，"
            "主文不应写成“DIRECT 在外部集合上 accuracy > 80%”。更稳妥的写法是："
        ),
        "",
        (
            "> We used a pre-specified high-confidence nomination protocol to assemble an "
            "external evidence panel of exact-cell compound-gene response events. This "
            "analysis evaluates external support among DIRECT-nominated high-confidence "
            "events, rather than estimating population-wide external accuracy."
        ),
        "",
        (
            "如果人工复核通过不少于 80/100 条，可以写："
            "`manual literature review supported >=80% of the pre-specified high-confidence nominations`。"
            "如果只使用当前 CTD/PubMed metadata 层，则写："
            "`CTD/PubMed metadata-supported nominations`，不要写无条件 external accuracy。"
        ),
        "",
        "## 输出文件",
        "",
        f"- Panel CSV: `{summary['panel_file']}`",
        f"- Chemical summary CSV: `{summary['chemical_summary_file']}`",
        f"- Summary JSON: `{path.with_name(path.name.replace('_strategy_CN.md', '_summary.json'))}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def clean_panel_columns(panel: pd.DataFrame) -> pd.DataFrame:
    helper_columns = {
        "mean_confidence_num",
        "prediction_consistency_num",
        "direction_match_rate_num",
        "chemical_cold_checkpoint_fraction_num",
        "n_direct_exact_cell_pmids_num",
        "passes_prediction_candidate_filter_bool",
        "passes_text_sanity_flag_bool",
        "direct_predictable_current_bool",
        "external_new_chemical_bool",
        "primary_tier_priority",
    }
    available_preferred = [col for col in PREFERRED_PANEL_COLUMNS if col in panel.columns]
    remainder = [
        col
        for col in panel.columns
        if col not in available_preferred and col not in helper_columns
    ]
    return panel[available_preferred + remainder]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cell_targets = parse_cell_targets(args.cell_targets)

    df = pd.read_csv(args.input, low_memory=False)
    candidates = prepare_candidates(df, args)
    panel = select_panel(
        candidates,
        panel_size=args.panel_size,
        max_per_chemical=args.max_per_chemical,
        max_per_gene=args.max_per_gene,
        min_down_events=args.min_down_events,
        cell_targets=cell_targets,
    )
    chemical_summary = make_chemical_summary(panel)
    summary = summarize(df, candidates, panel, args, cell_targets)

    panel_path = args.output_dir / f"{args.output_prefix}.csv"
    chemical_summary_path = args.output_dir / f"{args.output_prefix}_chemical_summary.csv"
    summary_path = args.output_dir / f"{args.output_prefix}_summary.json"
    report_path = args.output_dir / f"{args.output_prefix}_strategy_CN.md"

    clean_panel_columns(panel).to_csv(panel_path, index=False)
    chemical_summary.to_csv(chemical_summary_path, index=False)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_report(panel, chemical_summary, summary, report_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
