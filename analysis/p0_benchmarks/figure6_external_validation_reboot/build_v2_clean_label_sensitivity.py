#!/usr/bin/env python3
"""Clean-label sensitivity analysis for A549/BPDE external audit.

This is not a new gold standard. It asks whether stricter external-label QC
and DIRECT confidence tiers make the external audit behave more reasonably.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "figure6_external_validation"
AGG = ROOT / "v2_runs/figure6_external_de_gse235681_a549_bpde_direct_v2_aggregates.csv"
COUNTS = OLD / "figure6_external_de_gse235681_a549_bpde_gene_counts.csv"
TPM = OLD / "figure6_external_de_gse235681_a549_bpde_gene_tpm.csv"

OUT_TABLE = ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_events.csv"
OUT_TIERS = ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_tiers.csv"
OUT_REVIEW = ROOT / "figure6_reboot_v2_bpde_clean_very_strict_conf90_manual_review.csv"
OUT_SUMMARY = ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_summary.json"
OUT_MD = ROOT / "FIGURE6_REBOOT_V2_CLEAN_LABEL_SENSITIVITY_CN.md"

TREATED_COLS = ["A549_BPDE_rep1", "A549_BPDE_rep2", "A549_BPDE_rep3"]
CONTROL_COLS = ["A549_control_rep1", "A549_control_rep2", "A549_control_rep3"]


def direction_from_delta(delta: float, eps: float = 1e-12) -> str:
    if delta > eps:
        return "up"
    if delta < -eps:
        return "down"
    return "flat"


def pairwise_support(treated: np.ndarray, control: np.ndarray, direction: str) -> float:
    labels = []
    for t in treated:
        for c in control:
            labels.append(direction_from_delta(float(t - c)))
    return float(sum(x == direction for x in labels) / len(labels))


def add_raw_metrics(df: pd.DataFrame, matrix: pd.DataFrame, prefix: str, pseudo: float) -> pd.DataFrame:
    rows = []
    matrix = matrix.set_index("GeneSymbol")
    for _, row in df.iterrows():
        gene = row["GeneSymbol"]
        rec = {}
        if gene not in matrix.index:
            rec[f"{prefix}_missing"] = True
            rows.append(rec)
            continue
        treated = matrix.loc[gene, TREATED_COLS].astype(float).to_numpy()
        control = matrix.loc[gene, CONTROL_COLS].astype(float).to_numpy()
        treated_mean = float(np.mean(treated))
        control_mean = float(np.mean(control))
        treated_median = float(np.median(treated))
        control_median = float(np.median(control))
        mean_l2 = math.log2((treated_mean + pseudo) / (control_mean + pseudo))
        median_l2 = math.log2((treated_median + pseudo) / (control_median + pseudo))
        ext = row["external_direction"]
        rec.update(
            {
                f"{prefix}_treated_mean": treated_mean,
                f"{prefix}_control_mean": control_mean,
                f"{prefix}_mean_log2_ratio": mean_l2,
                f"{prefix}_median_log2_ratio": median_l2,
                f"{prefix}_mean_direction": direction_from_delta(mean_l2),
                f"{prefix}_median_direction": direction_from_delta(median_l2),
                f"{prefix}_pairwise_external_direction_fraction": pairwise_support(treated, control, ext),
                f"{prefix}_mean_direction_matches_external": direction_from_delta(mean_l2) == ext,
                f"{prefix}_median_direction_matches_external": direction_from_delta(median_l2) == ext,
            }
        )
        rows.append(rec)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def compute_metrics(df: pd.DataFrame, name: str) -> dict[str, object]:
    y = (df["external_direction"] == "up").astype(int).to_numpy()
    p = df["mean_prob_up"].astype(float).to_numpy()
    pred = (df["predicted_direction"] == "up").astype(int).to_numpy()
    out: dict[str, object] = {
        "tier": name,
        "n": int(len(df)),
        "n_up": int(y.sum()),
        "n_down": int(len(y) - y.sum()),
        "correct": int((pred == y).sum()),
        "accuracy": float(accuracy_score(y, pred)) if len(df) else float("nan"),
        "mean_confidence": float(df["mean_confidence"].mean()) if len(df) else float("nan"),
        "median_abs_logFC": float(df["logFC"].abs().median()) if len(df) else float("nan"),
        "median_counts_abs_log2_ratio": float(df["counts_mean_log2_ratio"].abs().median()) if len(df) else float("nan"),
        "median_tpm_abs_log2_ratio": float(df["tpm_mean_log2_ratio"].abs().median()) if len(df) else float("nan"),
    }
    if len(set(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["average_precision"] = float(average_precision_score(y, p))
    else:
        out["roc_auc"] = float("nan")
        out["average_precision"] = float("nan")
    return out


def main() -> None:
    df = pd.read_csv(AGG)
    counts = pd.read_csv(COUNTS)
    tpm = pd.read_csv(TPM)

    df = add_raw_metrics(df, counts, "counts", 1.0)
    df = add_raw_metrics(df, tpm, "tpm", 1e-6)
    df["label_y"] = (df["external_direction"] == "up").astype(int)
    df["is_correct"] = df["external_direction"].eq(df["predicted_direction"])
    df["raw_direction_consistent"] = (
        df["counts_mean_direction_matches_external"]
        & df["counts_median_direction_matches_external"]
        & df["tpm_mean_direction_matches_external"]
        & df["tpm_median_direction_matches_external"]
    )
    df["raw_pairwise_80"] = (
        (df["counts_pairwise_external_direction_fraction"] >= 0.8)
        & (df["tpm_pairwise_external_direction_fraction"] >= 0.8)
    )
    df["raw_pairwise_100"] = (
        (df["counts_pairwise_external_direction_fraction"] >= 1.0)
        & (df["tpm_pairwise_external_direction_fraction"] >= 1.0)
    )
    df["raw_abs_effect_0p5"] = (
        (df["counts_mean_log2_ratio"].abs() >= 0.5)
        & (df["tpm_mean_log2_ratio"].abs() >= 0.5)
    )
    df["raw_abs_effect_1p0"] = (
        (df["counts_mean_log2_ratio"].abs() >= 1.0)
        & (df["tpm_mean_log2_ratio"].abs() >= 1.0)
    )
    df["clean_label_relaxed"] = (
        (pd.to_numeric(df["FDR"], errors="coerce") <= 0.05)
        & (pd.to_numeric(df["logFC"], errors="coerce").abs() >= 0.5)
        & df["raw_direction_consistent"]
        & df["raw_pairwise_80"]
        & df["raw_abs_effect_0p5"]
    )
    df["clean_label_strict"] = (
        (pd.to_numeric(df["FDR"], errors="coerce") <= 0.05)
        & (pd.to_numeric(df["logFC"], errors="coerce").abs() >= 1.0)
        & df["raw_direction_consistent"]
        & df["raw_pairwise_80"]
        & df["raw_abs_effect_0p5"]
    )
    df["clean_label_very_strict"] = (
        (pd.to_numeric(df["FDR"], errors="coerce") <= 0.05)
        & (pd.to_numeric(df["logFC"], errors="coerce").abs() >= 1.0)
        & df["raw_direction_consistent"]
        & df["raw_pairwise_100"]
        & df["raw_abs_effect_1p0"]
    )

    tiers = []
    masks = {
        "all_957": pd.Series(True, index=df.index),
        "FDR05_abslogFC05": (df["FDR"] <= 0.05) & (df["logFC"].abs() >= 0.5),
        "FDR05_abslogFC10": (df["FDR"] <= 0.05) & (df["logFC"].abs() >= 1.0),
        "clean_relaxed": df["clean_label_relaxed"],
        "clean_strict": df["clean_label_strict"],
        "clean_very_strict": df["clean_label_very_strict"],
        "clean_strict_conf90": df["clean_label_strict"] & (df["mean_confidence"] >= 0.90),
        "clean_very_strict_conf90": df["clean_label_very_strict"] & (df["mean_confidence"] >= 0.90),
        "clean_strict_conf95": df["clean_label_strict"] & (df["mean_confidence"] >= 0.95),
    }
    for name, mask in masks.items():
        sub = df.loc[mask].copy()
        if len(sub) >= 2:
            tiers.append(compute_metrics(sub, name))
        else:
            tiers.append({"tier": name, "n": int(len(sub))})

    tier_df = pd.DataFrame(tiers)
    df.to_csv(OUT_TABLE, index=False)
    tier_df.to_csv(OUT_TIERS, index=False)

    review_cols = [
        "manual_de_confirmed",
        "manual_structure_confirmed",
        "manual_literature_confirmed",
        "manual_notes",
        "source_event_id",
        "source_row_id",
        "event_key_v2_sha256",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction",
        "is_correct",
        "mean_prob_up",
        "mean_confidence",
        "logFC",
        "FDR",
        "counts_mean_log2_ratio",
        "counts_pairwise_external_direction_fraction",
        "tpm_mean_log2_ratio",
        "tpm_pairwise_external_direction_fraction",
        "ChemicalName",
        "ChemicalID_std",
        "standard_inchikey",
        "smiles",
        "contrast",
        "source_accession",
        "source_pmid",
        "de_method",
        "de_method_note",
        "compound_interpretation_note",
    ]
    review = df.loc[df["clean_label_very_strict"] & (df["mean_confidence"] >= 0.90)].copy()
    for col in ["manual_de_confirmed", "manual_structure_confirmed", "manual_literature_confirmed", "manual_notes"]:
        review[col] = ""
    review = review.sort_values(["is_correct", "mean_confidence"], ascending=[True, False])
    review[review_cols].to_csv(OUT_REVIEW, index=False)

    summary = {
        "input_aggregates": str(AGG),
        "n_input_events": int(len(df)),
        "manual_review_table": str(OUT_REVIEW),
        "tier_metrics": tier_df.to_dict(orient="records"),
        "interpretation": "Clean-label filters improve the audit tier but do not create a broad unbiased external success benchmark.",
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        "# Figure 6 reboot: clean-label sensitivity",
        "",
        "## 目的",
        "",
        "这一步不创建新的 gold standard，只检查：当外部标签经过更严格 raw replicate/效应量筛选后，DIRECT 外部审计指标是否合理改善。",
        "",
        "## 分层结果",
        "",
        "| tier | n | up | down | accuracy | AUC | mean confidence | median abs logFC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in tier_df.iterrows():
        md_lines.append(
            "| {tier} | {n} | {up} | {down} | {acc} | {auc} | {conf} | {lfc} |".format(
                tier=r.get("tier", ""),
                n=int(r.get("n", 0)) if not pd.isna(r.get("n", np.nan)) else "",
                up=int(r.get("n_up", 0)) if not pd.isna(r.get("n_up", np.nan)) else "",
                down=int(r.get("n_down", 0)) if not pd.isna(r.get("n_down", np.nan)) else "",
                acc=f"{r.get('accuracy', float('nan')):.3f}" if not pd.isna(r.get("accuracy", np.nan)) else "",
                auc=f"{r.get('roc_auc', float('nan')):.3f}" if not pd.isna(r.get("roc_auc", np.nan)) else "",
                conf=f"{r.get('mean_confidence', float('nan')):.3f}" if not pd.isna(r.get("mean_confidence", np.nan)) else "",
                lfc=f"{r.get('median_abs_logFC', float('nan')):.3f}" if not pd.isna(r.get("median_abs_logFC", np.nan)) else "",
            )
        )
    md_lines.extend(
        [
            "",
            "## 解释",
            "",
            "如果 clean tiers 明显高于 all_957，说明外部失败很大一部分来自标签/任务质量混杂；如果 clean tiers 仍低，说明模型迁移问题更强。",
            "即使 clean high-confidence 层较好，也不能写成无偏 external benchmark，因为筛选条件使用了标签质量和模型置信度。",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
