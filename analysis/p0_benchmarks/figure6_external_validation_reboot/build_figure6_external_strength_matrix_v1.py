#!/usr/bin/env python3
"""Build a source-level strengthening matrix for Figure 6 external audit.

The goal is not to hide weak external performance. It is to separate:
1. local external sources that are ready for quantitative audit;
2. source-specific/selective operating domains that can be shown with caveats;
3. candidate datasets that should be recovered to make Figure 6 stronger.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OLD = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
REBOOT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"

OUT_SOURCE = REBOOT / "figure6_external_source_strength_matrix_v1.csv"
OUT_RULES = REBOOT / "figure6_external_selective_rule_matrix_v1.csv"
OUT_CANDIDATES = REBOOT / "figure6_external_dataset_recovery_priority_v1.csv"
OUT_JSON = REBOOT / "figure6_external_strength_matrix_v1_summary.json"
OUT_MD = REBOOT / "FIGURE6_EXTERNAL_STRENGTH_MATRIX_V1_CN.md"


def standardize(df: pd.DataFrame, source: str, cell: str, compound: str) -> pd.DataFrame:
    out = df.copy()
    out["source_label"] = source
    out["cell_line_std"] = cell
    out["compound_std"] = compound
    out["y_true"] = out["external_direction"].map({"down": 0, "up": 1})
    out["y_score"] = pd.to_numeric(out["mean_prob_up"], errors="coerce")
    out["y_pred"] = out.get("predicted_direction", pd.Series(index=out.index, dtype=object)).map({"down": 0, "up": 1})
    out.loc[out["y_pred"].isna(), "y_pred"] = (out.loc[out["y_pred"].isna(), "y_score"] >= 0.5).astype(int)
    out["y_pred"] = out["y_pred"].astype(int)
    out["confidence"] = pd.to_numeric(out.get("mean_confidence", np.maximum(out["y_score"], 1 - out["y_score"])), errors="coerce")
    out["prediction_consistency"] = pd.to_numeric(out.get("prediction_consistency", np.nan), errors="coerce")
    if "FDR" in out.columns:
        out["FDR_num"] = pd.to_numeric(out["FDR"], errors="coerce")
    else:
        out["FDR_num"] = np.nan
    if "logFC" in out.columns:
        out["abs_logFC"] = pd.to_numeric(out["logFC"], errors="coerce").abs()
    else:
        out["abs_logFC"] = np.nan
    out["strong_fdr05_abs05"] = (out["FDR_num"] <= 0.05) & (out["abs_logFC"] >= 0.5)
    out["very_strong_fdr05_abs10"] = (out["FDR_num"] <= 0.05) & (out["abs_logFC"] >= 1.0)
    for col in ["clean_label_relaxed", "clean_label_strict", "clean_label_very_strict", "robust_label_relaxed", "robust_label_strict"]:
        if col not in out.columns:
            out[col] = False
        out[col] = out[col].fillna(False).astype(bool)
    return out.dropna(subset=["y_true", "y_score"]).copy()


def metric(df: pd.DataFrame, source: str, subset: str, role_note: str) -> dict:
    if df.empty:
        return {
            "source_label": source,
            "subset": subset,
            "n": 0,
            "n_up": 0,
            "n_down": 0,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "auc": np.nan,
            "mcc": np.nan,
            "mean_confidence": np.nan,
            "role_note": role_note,
        }
    y = df["y_true"].astype(int).to_numpy()
    pred = df["y_pred"].astype(int).to_numpy()
    score = df["y_score"].astype(float).to_numpy()
    try:
        auc = roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan
    except ValueError:
        auc = np.nan
    return {
        "source_label": source,
        "cell_line": df["cell_line_std"].iloc[0],
        "compound": df["compound_std"].iloc[0],
        "subset": subset,
        "n": int(len(df)),
        "n_up": int(y.sum()),
        "n_down": int((1 - y).sum()),
        "pred_up_rate": float(pred.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else np.nan,
        "auc": float(auc) if np.isfinite(auc) else np.nan,
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(y)) == 2 and len(np.unique(pred)) == 2 else np.nan,
        "mean_confidence": float(df["confidence"].mean()),
        "role_note": role_note,
    }


def source_subsets(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame, str]]:
    return [
        ("all", df, "diagnostic full source universe"),
        ("strong_fdr05_abs05", df[df["strong_fdr05_abs05"]], "quality-only strong DE"),
        ("very_strong_fdr05_abs10", df[df["very_strong_fdr05_abs10"]], "quality-only very strong DE"),
        ("clean_label_relaxed", df[df["clean_label_relaxed"]], "BPDE raw-count/TPM clean label only"),
        ("clean_label_strict", df[df["clean_label_strict"]], "BPDE raw-count/TPM clean label only"),
        ("clean_label_very_strict", df[df["clean_label_very_strict"]], "BPDE raw-count/TPM clean label only"),
        ("python_robust_relaxed", df[df["robust_label_relaxed"]], "Python robust QC; not DESeq2 final"),
        ("python_robust_strict", df[df["robust_label_strict"]], "Python robust QC; not DESeq2 final"),
    ]


def selective_rules(df: pd.DataFrame, source: str) -> list[dict]:
    rows = []
    base_subsets = [
        ("all", df),
        ("strong_fdr05_abs05", df[df["strong_fdr05_abs05"]]),
        ("very_strong_fdr05_abs10", df[df["very_strong_fdr05_abs10"]]),
        ("clean_label_strict", df[df["clean_label_strict"]]),
        ("clean_label_very_strict", df[df["clean_label_very_strict"]]),
        ("python_robust_strict", df[df["robust_label_strict"]]),
    ]
    for subset, part in base_subsets:
        if part.empty:
            continue
        base_bal = metric(part, source, subset, "base")["balanced_accuracy"]
        for conf in [0.70, 0.80, 0.85, 0.90, 0.95]:
            kept = part[part["confidence"] >= conf]
            if len(kept) < 10:
                continue
            row = metric(kept, source, f"{subset}|confidence>={conf:.2f}", "predefined confidence-gated selective audit")
            row["base_subset"] = subset
            row["rule"] = f"confidence>={conf:.2f}"
            row["coverage_within_subset"] = float(len(kept) / len(part))
            row["base_balanced_accuracy"] = base_bal
            row["delta_balanced_accuracy"] = row["balanced_accuracy"] - base_bal if np.isfinite(row["balanced_accuracy"]) and np.isfinite(base_bal) else np.nan
            row["main_text_eligibility"] = classify_rule(row)
            rows.append(row)
    return rows


def classify_rule(row: dict) -> str:
    if row["n"] < 20:
        return "SI_or_case_only_small_n"
    if row["n_up"] < 3 or row["n_down"] < 3:
        return "SI_only_direction_imbalanced"
    if row["balanced_accuracy"] >= 0.75 and row["delta_balanced_accuracy"] >= 0.10:
        return "main_candidate_selective_audit_with_caveat"
    if row["balanced_accuracy"] >= 0.65:
        return "supporting_candidate_needs_more_sources"
    return "diagnostic_only"


def candidate_priority() -> pd.DataFrame:
    q = pd.read_csv(OLD / "figure6_external_precision_additional_dataset_queue_v1.csv")
    q = q.copy()
    for col in [
        "has_transcriptomic_signal_bool",
        "has_de_signal_bool",
        "has_control_signal_bool",
        "has_treatment_signal_bool",
        "single_compound_likely",
        "already_processed_local",
    ]:
        q[col] = q[col].fillna(False).astype(bool)
    q["has_accession"] = q["accession"].fillna("").astype(str).str.len() > 0
    q["compound_count"] = q["compound"].fillna("").astype(str).str.count(r"\|") + 1
    q["recovery_score"] = 0
    q["recovery_score"] += q["priority_n_events"].fillna(0).clip(upper=50)
    q["recovery_score"] += q["single_compound_likely"].astype(int) * 20
    q["recovery_score"] += q["has_control_signal_bool"].astype(int) * 15
    q["recovery_score"] += q["has_treatment_signal_bool"].astype(int) * 10
    q["recovery_score"] += q["has_de_signal_bool"].astype(int) * 10
    q["recovery_score"] += q["has_accession"].astype(int) * 25
    q["recovery_score"] -= (~q["single_compound_likely"]).astype(int) * 20
    q["recovery_score"] -= q["already_processed_local"].astype(int) * 15
    q["recovery_class"] = np.select(
        [
            q["already_processed_local"],
            q["has_accession"] & q["single_compound_likely"] & q["has_control_signal_bool"] & q["has_treatment_signal_bool"],
            q["single_compound_likely"] & q["has_control_signal_bool"] & q["has_treatment_signal_bool"],
            q["single_compound_likely"] & q["has_transcriptomic_signal_bool"],
        ],
        [
            "already_processed",
            "download_ready_high_priority",
            "manual_accession_search_high_priority",
            "manual_metadata_search",
        ],
        default="low_priority_or_context_only",
    )
    cols = [
        "dataset_id",
        "pubmed_id",
        "cell_line",
        "compound",
        "title",
        "priority_n_events",
        "single_compound_likely",
        "has_control_signal_bool",
        "has_treatment_signal_bool",
        "has_de_signal_bool",
        "accession",
        "recovery_score",
        "recovery_class",
        "recommended_action",
        "next_action",
        "notes",
    ]
    class_order = {
        "download_ready_high_priority": 0,
        "manual_accession_search_high_priority": 1,
        "manual_metadata_search": 2,
        "already_processed": 3,
        "low_priority_or_context_only": 4,
    }
    q["recovery_class_rank"] = q["recovery_class"].map(class_order).fillna(9).astype(int)
    return q.sort_values(["recovery_class_rank", "recovery_score"], ascending=[True, False])[cols]


def main() -> None:
    sources = []
    bpde_path = REBOOT / "final_de_inputs_gse235681_v1/gse235681_direct_events_with_python_robust_label_qc_v1.csv"
    if not bpde_path.exists():
        bpde_path = REBOOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_events.csv"
    sources.append(
        standardize(pd.read_csv(bpde_path), "GSE235681_A549_BPDE", "A549", "BPDE")
    )
    tsa_agg = pd.read_csv(OLD / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_prediction_aggregates.csv")
    tsa_events = pd.read_csv(OLD / "figure6_external_de_gse91395_mcf7_tsa_direct_predictable_pilot.csv")
    tsa_add = tsa_events[["event_id", "dataset_id", "cell_line", "logFC", "pvalue", "FDR", "contrast", "source_accession", "source_pmid", "assay_type", "de_method"]].copy()
    tsa = tsa_agg.merge(tsa_add, on="event_id", how="left", suffixes=("", "_event"))
    sources.append(standardize(tsa, "GSE91395_MCF7_TSA", "MCF7", "Trichostatin A"))
    sources.append(
        standardize(
            pd.read_csv(OLD / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_prediction_aggregates.csv"),
            "GSE26917_MCF7_BaP",
            "MCF7",
            "Benzo(a)pyrene",
        )
    )

    matrix_rows = []
    rule_rows = []
    for df in sources:
        source = df["source_label"].iloc[0]
        for subset, part, note in source_subsets(df):
            # avoid writing empty non-BPDE clean rows unless useful
            if part.empty and subset.startswith(("clean_label", "python_robust")):
                continue
            matrix_rows.append(metric(part, source, subset, note))
        rule_rows.extend(selective_rules(df, source))

    matrix = pd.DataFrame(matrix_rows)
    rules = pd.DataFrame(rule_rows)
    candidates = candidate_priority()

    matrix.to_csv(OUT_SOURCE, index=False)
    rules.to_csv(OUT_RULES, index=False)
    candidates.to_csv(OUT_CANDIDATES, index=False)

    main_candidates = rules[rules["main_text_eligibility"].eq("main_candidate_selective_audit_with_caveat")].copy()
    main_candidates = main_candidates.sort_values(["balanced_accuracy", "n"], ascending=[False, False]).head(10)
    top_recovery = candidates[~candidates["recovery_class"].eq("already_processed")].head(20)

    summary = {
        "source_matrix": str(OUT_SOURCE),
        "selective_rules": str(OUT_RULES),
        "dataset_recovery_priority": str(OUT_CANDIDATES),
        "n_sources": len(sources),
        "main_candidate_rules": main_candidates.to_dict(orient="records"),
        "top_recovery_candidates": top_recovery.to_dict(orient="records"),
        "interpretation": "Current main candidate is a source-specific selective audit, not broad external validation; Figure 6 needs recovered additional datasets for stronger generalization.",
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Figure 6 external strength matrix v1",
        "",
        "## 结论",
        "",
        "当前本地可定量处理的外部来源只有 BPDE/A549、TSA/MCF7、BaP/MCF7。三者合起来可以支撑一个“external domain audit”，但还不足以支撑 broad external benchmark success。",
        "",
        "最强的主文候选不是全量 AUC，而是 BPDE/A549 的 strong/clean label + 预定义 confidence gating selective audit。",
        "",
        "## Source Matrix",
        "",
        "| source | subset | n | up/down | acc | bal acc | AUC | role |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    show = matrix[matrix["subset"].isin(["all", "strong_fdr05_abs05", "very_strong_fdr05_abs10", "clean_label_strict", "python_robust_strict"])].copy()
    for _, r in show.iterrows():
        md.append(
            f"| {r['source_label']} | {r['subset']} | {int(r['n'])} | {int(r['n_up'])}/{int(r['n_down'])} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['auc']:.3f} | {r['role_note']} |"
        )
    md.extend(
        [
            "",
            "## Main-Candidate Selective Rules",
            "",
            "| source | base subset | rule | n | up/down | acc | bal acc | eligibility |",
            "| --- | --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for _, r in main_candidates.iterrows():
        md.append(
            f"| {r['source_label']} | {r['base_subset']} | {r['rule']} | {int(r['n'])} | {int(r['n_up'])}/{int(r['n_down'])} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | {r['main_text_eligibility']} |"
        )
    md.extend(
        [
            "",
            "## Dataset Recovery Priority",
            "",
            "这些是下一步最值得人工/联网恢复 accession 或 supplement matrix 的候选。恢复成功后，才能把 Figure 6 从单 source selective audit 升级为 multi-chemical external audit。",
            "",
            "| dataset | cell | compound | events | class | action |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for _, r in top_recovery.head(15).iterrows():
        action = str(r.get("next_action", "")) if str(r.get("next_action", "")) != "nan" else str(r.get("recommended_action", ""))
        md.append(
            f"| {r['dataset_id']} | {r['cell_line']} | {r['compound']} | {int(r['priority_n_events']) if pd.notna(r['priority_n_events']) else 0} | {r['recovery_class']} | {action} |"
        )
    md.extend(
        [
            "",
            "## Figure 6 implication",
            "",
            "新版 Figure 6 应先讲：跨平台外部数据不是统一金标准；不同 source 的 task alignment 不同。BPDE/A549 在严格标签和预定义高置信规则下有选择性支持；TSA/BaP/CTD 则作为 mismatch/low-power 审计进入 SI。下一步必须恢复更多 exact-cell 单化学品数据。",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
