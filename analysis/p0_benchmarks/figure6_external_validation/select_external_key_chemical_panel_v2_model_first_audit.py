#!/usr/bin/env python3
"""Build a model-first external audit panel without filtering on correctness.

Version 1 selected only direction-matched DIRECT nominations, so its 100/100
support rate was tautological. This version uses exact-cell evidence quality,
DIRECT confidence, fold consistency, and diversity constraints first, then
computes external support after selection.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = DEFAULT_DIR / "figure6_clean_model_supported_exact_cell_candidates_v3.csv"
DEFAULT_PREFIX = "figure6_external_key_chemical_panel_v2_model_first"
PREDICTION_SOURCE = DEFAULT_DIR / "figure6_full_ctd_predictions_combined.csv"
CHECKPOINT_ROOT = Path(
    "/home/data/jiangyun/cgi_data_pipeline6/results_direct_legacy"
)
CHECKPOINT_PATTERN = (
    "direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"
)

TRUE_VALUES = {"1", "true", "t", "yes", "y"}

PANEL_COLUMNS = [
    "selection_order",
    "selection_phase",
    "selection_tier",
    "model_first_rank",
    "external_support_status",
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
    parser.add_argument("--max-per-chemical", type=int, default=4)
    parser.add_argument("--max-per-gene", type=int, default=5)
    parser.add_argument("--min-predicted-down-events", type=int, default=30)
    parser.add_argument("--cell-targets", default="A375:10,A549:20,HT29:20")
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


def value_counts(series: pd.Series) -> dict[str, int]:
    clean = series.astype("object").where(series.notna(), "NA").astype(str)
    return {str(k): int(v) for k, v in clean.value_counts().items()}


def numeric_summary(series: pd.Series) -> dict[str, float | int | None]:
    values = numeric(series).dropna()
    if values.empty:
        return {
            "count": 0,
            "min": None,
            "q25": None,
            "median": None,
            "mean": None,
            "q75": None,
            "max": None,
        }
    return {
        "count": int(values.shape[0]),
        "min": float(values.min()),
        "q25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "mean": float(values.mean()),
        "q75": float(values.quantile(0.75)),
        "max": float(values.max()),
    }


def prepare_model_first_candidates(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    required = [
        "cell",
        "literature_cell",
        "ChemicalName",
        "GeneSymbol",
        "external_direction",
        "predicted_direction_majority",
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "chemical_cold_checkpoint_fraction",
        "external_new_chemical",
        "n_direct_exact_cell_pmids",
        "passes_text_sanity_flag",
        "direct_predictable_current",
        "smiles",
        "standard_inchikey",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = df.copy()
    for col in [
        "mean_confidence",
        "prediction_consistency",
        "direction_match_rate",
        "chemical_cold_checkpoint_fraction",
        "n_direct_exact_cell_pmids",
    ]:
        work[f"{col}_num"] = numeric(work[col])
    work["passes_text_sanity_flag_bool"] = bool_series(work["passes_text_sanity_flag"])
    work["direct_predictable_current_bool"] = bool_series(work["direct_predictable_current"])
    work["external_new_chemical_bool"] = bool_series(work["external_new_chemical"])

    mask = (
        work["cell"].notna()
        & work["literature_cell"].notna()
        & work["cell"].astype(str).eq(work["literature_cell"].astype(str))
        & work["external_direction"].isin(["up", "down"])
        & work["predicted_direction_majority"].isin(["up", "down"])
        & work["passes_text_sanity_flag_bool"]
        & work["direct_predictable_current_bool"]
        & work["mean_confidence_num"].ge(args.min_confidence)
        & work["prediction_consistency_num"].ge(args.min_prediction_consistency)
        & work["n_direct_exact_cell_pmids_num"].ge(1)
        & work["smiles"].notna()
        & work["standard_inchikey"].notna()
    )
    candidates = work.loc[mask].copy()
    candidates["external_support_status"] = candidates["direction_match_rate_num"].ge(0.5).map(
        {True: "supported", False: "discordant"}
    )
    candidates["selection_tier"] = candidates["mean_confidence_num"].ge(
        args.primary_confidence
    ).map(
        {
            True: f"primary_conf_ge_{args.primary_confidence:.2f}",
            False: f"supplement_conf_{args.min_confidence:.2f}_to_{args.primary_confidence:.2f}",
        }
    )
    candidates["primary_tier_priority"] = candidates["mean_confidence_num"].ge(
        args.primary_confidence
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
    ranked.insert(0, "model_first_rank", range(1, len(ranked) + 1))
    return ranked


def select_panel(
    ranked: pd.DataFrame,
    panel_size: int,
    max_per_chemical: int,
    max_per_gene: int,
    min_predicted_down_events: int,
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
        added = 0
        for index, row in ranked[ranked["cell"].eq(cell)].iterrows():
            if added >= target:
                break
            if try_add(index, row, f"cell_diversity_{cell}"):
                added += 1

    while len(selected) < panel_size:
        current_down = sum(
            str(ranked.loc[index, "predicted_direction_majority"]).lower() == "down"
            for index in selected
        )
        if current_down >= min_predicted_down_events:
            break
        added = False
        down_rows = ranked[
            ranked["predicted_direction_majority"].astype(str).str.lower().eq("down")
        ]
        for index, row in down_rows.iterrows():
            if try_add(index, row, "model_predicted_down_balance"):
                added = True
                break
        if not added:
            break

    for index, row in ranked.iterrows():
        if len(selected) >= panel_size:
            break
        try_add(index, row, "model_first_rank_fill")

    panel = ranked.loc[selected].copy()
    panel.insert(0, "selection_order", range(1, len(panel) + 1))
    panel.insert(1, "selection_phase", [phase_by_index[i] for i in selected])
    return panel


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    helper_suffixes = ("_num", "_bool")
    helper_names = {"primary_tier_priority"}
    preferred = [col for col in PANEL_COLUMNS if col in df.columns]
    rest = [
        col
        for col in df.columns
        if col not in preferred
        and col not in helper_names
        and not any(col.endswith(suffix) for suffix in helper_suffixes)
    ]
    return df[preferred + rest]


def summarize(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    panel: pd.DataFrame,
    args: argparse.Namespace,
    cell_targets: dict[str, int],
) -> dict[str, Any]:
    support_mask = panel["external_support_status"].eq("supported")
    candidate_support = candidates["external_support_status"].eq("supported")
    return {
        "generated_on": date.today().isoformat(),
        "input_file": str(args.input),
        "source_rows": int(len(df)),
        "predicted_exact_cell_rows": int(
            df["cell"].notna().sum() if "cell" in df.columns else 0
        ),
        "eligible_model_first_candidates": int(len(candidates)),
        "eligible_model_first_support_rate": float(candidate_support.mean())
        if len(candidates)
        else None,
        "selected_rows": int(len(panel)),
        "selected_supported_rows": int(support_mask.sum()),
        "selected_discordant_rows": int((~support_mask).sum()),
        "selected_support_rate": float(support_mask.mean()) if len(panel) else None,
        "selection_parameters": {
            "panel_size": int(args.panel_size),
            "min_confidence": float(args.min_confidence),
            "primary_confidence": float(args.primary_confidence),
            "min_prediction_consistency": float(args.min_prediction_consistency),
            "max_per_chemical": int(args.max_per_chemical),
            "max_per_gene": int(args.max_per_gene),
            "min_predicted_down_events": int(args.min_predicted_down_events),
            "cell_targets": cell_targets,
            "important_change_from_v1": (
                "direction_match_rate and success_candidate_status are not used for selection."
            ),
        },
        "prediction_model": {
            "paper_facing_name": "DIRECT full",
            "implementation_checkpoint_family": "DIRECT / direct_legacy_r8",
            "prediction_source_file": str(PREDICTION_SOURCE),
            "checkpoint_root": str(CHECKPOINT_ROOT),
            "checkpoint_pattern": CHECKPOINT_PATTERN,
        },
        "cell_counts": value_counts(panel["cell"]),
        "cell_support_rates": {
            str(cell): float(sub["external_support_status"].eq("supported").mean())
            for cell, sub in panel.groupby("cell")
        },
        "external_direction_counts": value_counts(panel["external_direction"]),
        "predicted_direction_counts": value_counts(panel["predicted_direction_majority"]),
        "selection_tier_counts": value_counts(panel["selection_tier"]),
        "selection_phase_counts": value_counts(panel["selection_phase"]),
        "support_status_counts": value_counts(panel["external_support_status"]),
        "unique_chemicals": int(panel["ChemicalName"].nunique()),
        "unique_genes": int(panel["GeneSymbol"].nunique()),
        "confidence_summary": numeric_summary(panel["mean_confidence"]),
        "claim_boundary": (
            "This model-first panel is an external audit. It should not be made to "
            "look like 80%+ by filtering on external direction agreement."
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


def write_report(panel: pd.DataFrame, candidates: pd.DataFrame, summary: dict[str, Any], path: Path) -> None:
    discordant = panel[panel["external_support_status"].eq("discordant")].sort_values(
        "model_first_rank"
    )
    supported = panel[panel["external_support_status"].eq("supported")].sort_values(
        "model_first_rank"
    )
    example_cols = [
        "ChemicalName",
        "cell",
        "GeneSymbol",
        "external_direction",
        "predicted_direction_majority",
        "mean_confidence",
        "chemical_cold_checkpoint_fraction",
    ]
    supported_examples = supported.head(8)[example_cols].copy()
    discordant_examples = discordant.head(8)[example_cols].copy()
    for frame in (supported_examples, discordant_examples):
        if not frame.empty:
            frame["mean_confidence"] = frame["mean_confidence"].map(lambda x: f"{float(x):.3f}")

    lines = [
        "# Figure 6 external key chemical panel v2 model-first audit",
        "",
        f"Generated: {summary['generated_on']}",
        "",
        "## 结论",
        "",
        (
            f"v2 去掉了 v1 中造成 100% 的 `direction_matched` 入选条件。"
            f"在 exact-cell、文本 sanity、`mean_confidence >= {summary['selection_parameters']['min_confidence']}`、"
            f"fold 一致性 {summary['selection_parameters']['min_prediction_consistency']} 的模型优先候选池中，"
            f"共有 {summary['eligible_model_first_candidates']} 条，整体外部支持率为 "
            f"{summary['eligible_model_first_support_rate']:.3f}。"
        ),
        "",
        (
            f"按同样的模型优先排序和多样性约束选出 {summary['selected_rows']} 条后，"
            f"支持 {summary['selected_supported_rows']} 条、错配 {summary['selected_discordant_rows']} 条，"
            f"外部支持率为 {summary['selected_support_rate']:.3f}。"
        ),
        "",
        "这说明 v1 的 100/100 不是模型真实命中率，而是支持集定义造成的。当前 exact-cell CTD/PubMed metadata 层面，放宽为模型优先筛选后不能自然得到 80%+。",
        "",
        "## 预测模型",
        "",
        f"- 论文展示名：{summary['prediction_model']['paper_facing_name']}",
        f"- 实现/checkpoint 家族：{summary['prediction_model']['implementation_checkpoint_family']}",
        f"- 预测源：`{summary['prediction_model']['prediction_source_file']}`",
        f"- checkpoint root：`{summary['prediction_model']['checkpoint_root']}`",
        f"- checkpoint pattern：`{summary['prediction_model']['checkpoint_pattern']}`",
        "",
        "## 筛选规则",
        "",
        "1. 只要求 exact-cell PubMed metadata、直接 mRNA expression、SMILES/InChIKey 非空、文本 sanity 通过。",
        "2. 要求 DIRECT full 可预测、`mean_confidence >= 0.90`、`prediction_consistency >= 1.0`。",
        "3. 不使用 `direction_match_rate`、`cell_prediction_match_status` 或 `success_candidate_status` 做入选条件。",
        "4. 用匹配细胞系的 5-fold DIRECT full 预测聚合；先满足 A375/A549/HT29 的细胞覆盖，再平衡模型预测 down 事件，最后按模型优先排序补足。",
        "",
        "## 面板摘要",
        "",
        f"- 细胞分布：{summary['cell_counts']}",
        f"- 分细胞支持率：{summary['cell_support_rates']}",
        f"- 外部方向分布：{summary['external_direction_counts']}",
        f"- 模型预测方向分布：{summary['predicted_direction_counts']}",
        f"- 支持/错配：{summary['support_status_counts']}",
        f"- 严格/补充层：{summary['selection_tier_counts']}",
        f"- 化合物/基因：{summary['unique_chemicals']} / {summary['unique_genes']}",
        "",
        "## 支持例子",
        "",
        markdown_table(
            supported_examples.values.tolist(),
            ["Chemical", "cell", "Gene", "external", "predicted", "confidence", "cold_fraction"],
        ),
        "",
        "## 错配例子",
        "",
        markdown_table(
            discordant_examples.values.tolist(),
            ["Chemical", "cell", "Gene", "external", "predicted", "confidence", "cold_fraction"],
        ),
        "",
        "## 推荐处理",
        "",
        "主文不要写 80%+ 外部 accuracy。可以保留 v1 作为“高置信已支持证据库/人工复核队列”，同时用 v2 说明模型优先外部 audit 的真实情况。若必须要 80%+，需要换更贴近 L1000 条件的外部数据源，或者做人工全文复核后只声明 manual-review support rate，而不是模型 accuracy。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cell_targets = parse_cell_targets(args.cell_targets)
    df = pd.read_csv(args.input, low_memory=False)
    candidates = prepare_model_first_candidates(df, args)
    panel = select_panel(
        candidates,
        panel_size=args.panel_size,
        max_per_chemical=args.max_per_chemical,
        max_per_gene=args.max_per_gene,
        min_predicted_down_events=args.min_predicted_down_events,
        cell_targets=cell_targets,
    )
    summary = summarize(df, candidates, panel, args, cell_targets)

    panel_path = args.output_dir / f"{args.output_prefix}.csv"
    candidates_path = args.output_dir / f"{args.output_prefix}_eligible_candidates.csv"
    summary_path = args.output_dir / f"{args.output_prefix}_summary.json"
    report_path = args.output_dir / f"{args.output_prefix}_strategy_CN.md"

    clean_columns(panel).to_csv(panel_path, index=False)
    clean_columns(candidates).to_csv(candidates_path, index=False)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_report(panel, candidates, summary, report_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
