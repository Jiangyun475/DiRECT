#!/usr/bin/env python3
"""Replicate-level QC for the Figure 6 reboot A549/BPDE high-confidence panel.

This script does not define new labels. It audits whether the pilot external
DE labels are visible in the original per-replicate counts/TPM tables.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "figure6_external_validation"

HIGHCONF = ROOT / "figure6_reboot_v2_bpde_a549_highconf_review_queue.csv"
STRICT_INPUT = (
    ROOT
    / "v2_runs/figure6_external_de_gse235681_a549_bpde_direct_v2_strict_cleaned_input_fdr0p05_abslogfc1p0.csv"
)
COUNTS = OLD / "figure6_external_de_gse235681_a549_bpde_gene_counts.csv"
TPM = OLD / "figure6_external_de_gse235681_a549_bpde_gene_tpm.csv"

OUT_QC = ROOT / "figure6_reboot_v2_bpde_highconf_replicate_qc.csv"
OUT_SUMMARY = ROOT / "figure6_reboot_v2_bpde_highconf_replicate_qc_summary.json"
OUT_MD = ROOT / "FIGURE6_REBOOT_V2_BPDE_REPLICATE_QC_CN.md"

TREATED_COLS = ["A549_BPDE_rep1", "A549_BPDE_rep2", "A549_BPDE_rep3"]
CONTROL_COLS = ["A549_control_rep1", "A549_control_rep2", "A549_control_rep3"]


def direction_from_delta(delta: float, eps: float = 1e-12) -> str:
    if delta > eps:
        return "up"
    if delta < -eps:
        return "down"
    return "flat"


def cv(values: np.ndarray) -> float:
    mean = float(np.mean(values))
    if abs(mean) < 1e-12:
        return float("nan")
    return float(np.std(values, ddof=1) / mean) if len(values) > 1 else float("nan")


def pairwise_support(treated: np.ndarray, control: np.ndarray, direction: str) -> float:
    signs = []
    for t in treated:
        for c in control:
            signs.append(direction_from_delta(float(t - c)))
    if not signs:
        return float("nan")
    return float(sum(s == direction for s in signs) / len(signs))


def row_metrics(prefix: str, values_row: pd.Series, external_direction: str) -> dict[str, object]:
    treated = values_row[TREATED_COLS].astype(float).to_numpy()
    control = values_row[CONTROL_COLS].astype(float).to_numpy()

    treated_mean = float(np.mean(treated))
    control_mean = float(np.mean(control))
    treated_median = float(np.median(treated))
    control_median = float(np.median(control))

    if prefix == "counts":
        pseudo = 1.0
    else:
        pseudo = 1e-6

    mean_log2_ratio = math.log2((treated_mean + pseudo) / (control_mean + pseudo))
    median_log2_ratio = math.log2((treated_median + pseudo) / (control_median + pseudo))
    mean_direction = direction_from_delta(mean_log2_ratio)
    median_direction = direction_from_delta(median_log2_ratio)
    pair_frac = pairwise_support(treated, control, external_direction)

    return {
        f"{prefix}_treated_reps": "|".join(f"{x:.6g}" for x in treated),
        f"{prefix}_control_reps": "|".join(f"{x:.6g}" for x in control),
        f"{prefix}_treated_mean": treated_mean,
        f"{prefix}_control_mean": control_mean,
        f"{prefix}_treated_median": treated_median,
        f"{prefix}_control_median": control_median,
        f"{prefix}_mean_log2_ratio": mean_log2_ratio,
        f"{prefix}_median_log2_ratio": median_log2_ratio,
        f"{prefix}_mean_direction": mean_direction,
        f"{prefix}_median_direction": median_direction,
        f"{prefix}_pairwise_external_direction_fraction": pair_frac,
        f"{prefix}_treated_cv": cv(treated),
        f"{prefix}_control_cv": cv(control),
        f"{prefix}_mean_direction_matches_external": mean_direction == external_direction,
        f"{prefix}_median_direction_matches_external": median_direction == external_direction,
    }


def robust_call(row: pd.Series) -> str:
    core_ok = (
        bool(row["counts_mean_direction_matches_external"])
        and bool(row["counts_median_direction_matches_external"])
        and bool(row["tpm_mean_direction_matches_external"])
        and bool(row["tpm_median_direction_matches_external"])
        and row["counts_pairwise_external_direction_fraction"] >= 0.8
        and row["tpm_pairwise_external_direction_fraction"] >= 0.8
    )
    low_signal = (
        row["counts_treated_mean"] < 20
        and row["counts_control_mean"] < 20
        and row["tpm_treated_mean"] < 1
        and row["tpm_control_mean"] < 1
    )
    high_cv = max(
        x
        for x in [
            row["counts_treated_cv"],
            row["counts_control_cv"],
            row["tpm_treated_cv"],
            row["tpm_control_cv"],
        ]
        if not pd.isna(x)
    ) > 0.6

    if core_ok and not low_signal and not high_cv:
        return "robust_raw_direction"
    if core_ok and low_signal:
        return "direction_ok_but_low_expression"
    if core_ok and high_cv:
        return "direction_ok_but_replicate_variable"
    return "raw_direction_not_robust"


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Small dependency-free markdown table writer."""
    def fmt(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[col]) for col in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    highconf = pd.read_csv(HIGHCONF)
    strict_input = pd.read_csv(STRICT_INPUT)
    counts = pd.read_csv(COUNTS).set_index("GeneSymbol")
    tpm = pd.read_csv(TPM).set_index("GeneSymbol")

    records = []
    for _, row in highconf.iterrows():
        gene = row["GeneSymbol"]
        rec = row.to_dict()
        event_match = strict_input.loc[
            strict_input["event_key_v2_sha256"].astype(str)
            == str(row["event_key_v2_sha256"])
        ]
        if len(event_match) == 1:
            for col in [
                "mean_control_norm_count",
                "mean_treated_norm_count",
                "mean_control_tpm",
                "mean_treated_tpm",
                "rank_score_abs_t",
                "rank_abs_t_within_contrast",
                "rank_pvalue_within_contrast",
                "de_method_note",
            ]:
                if col in event_match.columns:
                    rec[f"event_table_{col}"] = event_match.iloc[0][col]
        else:
            rec["strict_cleaned_input_match_count"] = len(event_match)

        if gene not in counts.index:
            rec["counts_missing"] = True
        else:
            rec.update(row_metrics("counts", counts.loc[gene], row["external_direction"]))

        if gene not in tpm.index:
            rec["tpm_missing"] = True
        else:
            rec.update(row_metrics("tpm", tpm.loc[gene], row["external_direction"]))

        records.append(rec)

    qc = pd.DataFrame(records)
    qc["external_raw_direction_qc"] = qc.apply(robust_call, axis=1)
    qc["direct_vs_external"] = np.where(
        qc["predicted_direction"] == qc["external_direction"], "match", "disagreement"
    )
    qc["raw_label_robust_and_direct_wrong"] = (
        qc["external_raw_direction_qc"].isin(
            ["robust_raw_direction", "direction_ok_but_replicate_variable"]
        )
        & (qc["direct_vs_external"] == "disagreement")
    )

    sort_cols = ["direct_vs_external", "mean_confidence", "GeneSymbol"]
    qc = qc.sort_values(sort_cols, ascending=[True, False, True])
    qc.to_csv(OUT_QC, index=False)

    summary = {
        "inputs": {
            "highconf": str(HIGHCONF.relative_to(ROOT.parent.parent.parent.parent)),
            "strict_cleaned_input": str(STRICT_INPUT.relative_to(ROOT.parent.parent.parent.parent)),
            "counts": str(COUNTS.relative_to(ROOT.parent.parent.parent.parent)),
            "tpm": str(TPM.relative_to(ROOT.parent.parent.parent.parent)),
        },
        "n_events": int(len(qc)),
        "direct_vs_external_counts": qc["direct_vs_external"].value_counts().to_dict(),
        "external_raw_direction_qc_counts": qc["external_raw_direction_qc"]
        .value_counts()
        .to_dict(),
        "n_raw_label_robust_and_direct_wrong": int(
            qc["raw_label_robust_and_direct_wrong"].sum()
        ),
        "wrong_genes": qc.loc[qc["direct_vs_external"] == "disagreement", "GeneSymbol"]
        .tolist(),
        "wrong_raw_qc": qc.loc[
            qc["direct_vs_external"] == "disagreement",
            ["GeneSymbol", "external_raw_direction_qc"],
        ].to_dict(orient="records"),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    display_cols = [
        "GeneSymbol",
        "external_direction",
        "predicted_direction",
        "mean_confidence",
        "logFC",
        "FDR",
        "counts_control_reps",
        "counts_treated_reps",
        "counts_mean_log2_ratio",
        "counts_pairwise_external_direction_fraction",
        "tpm_control_reps",
        "tpm_treated_reps",
        "tpm_mean_log2_ratio",
        "tpm_pairwise_external_direction_fraction",
        "external_raw_direction_qc",
        "direct_vs_external",
    ]
    md = [
        "# Figure 6 reboot: BPDE/A549 high-confidence replicate QC",
        "",
        "## 目的",
        "",
        "这一步只检查外部 GSE235681 A549/BPDE pilot DE 标签是否能在原始 per-replicate counts/TPM 中看见。",
        "它不把 13 条高置信事件重新定义成成功测试集，也不改变 DIRECT 预测。",
        "",
        "## 核心结论",
        "",
        f"- 高置信事件数：{summary['n_events']}",
        f"- DIRECT 与外部方向一致/不一致：{summary['direct_vs_external_counts']}",
        f"- 原始 replicate 方向 QC：{summary['external_raw_direction_qc_counts']}",
        f"- 外部原始方向稳、但 DIRECT 仍错的事件数：{summary['n_raw_label_robust_and_direct_wrong']}",
        "",
        "解释：如果一个事件被标成 `robust_raw_direction`，说明 counts 和 TPM 的 mean/median 方向都支持外部标签，且 3x3 treated-control pairwise 比较中至少 80% 支持该方向。因此这些错误不能再简单归因于 CSV 标签转错或 logFC 符号反了。",
        "",
        "## 13 条事件逐条 QC",
        "",
        dataframe_to_markdown(qc[display_cols]),
        "",
        "## 对 Figure 6 的含义",
        "",
        "1. 这批数据仍不能写成无偏外部 accuracy benchmark，因为 full panel 近随机，高置信样本数也很小。",
        "2. 高置信错例 BAMBI/YTHDF1/EDN1 如果也通过 raw replicate QC，说明问题更像是任务迁移/训练分布偏置/化学扰动差异，而不是简单预处理错误。",
        "3. 后续主图只能把它讲成 evidence-constrained audit：展示强 DE 后性能改善、高置信提名富集正确方向，同时明确报告稳定错例并解释其与 L1000 A549 gene-context 的冲突。",
        "",
    ]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
