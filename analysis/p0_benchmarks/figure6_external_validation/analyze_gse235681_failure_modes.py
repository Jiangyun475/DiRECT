#!/usr/bin/env python3
"""Diagnose GSE235681 A549/BPDE external validation failure modes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
PIPELINE_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline")

DIRECT_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_merged.csv"
MINIMAL_IN = OUT / "figure6_external_de_gse235681_a549_bpde_minimal_concat_prediction_aggregates.csv"
FAIR_ML_SGD_IN = OUT / "figure6_external_de_gse235681_a549_bpde_fair_ml_prediction_aggregates.csv"
FAIR_ML_RF_SAMPLED_IN = OUT / "figure6_external_de_gse235681_a549_bpde_fair_ml_prediction_aggregates_trainmax50000.csv"
ABLATION_AGGREGATES = {
    "DIRECT_no_gene_span": OUT
    / "figure6_external_de_gse235681_a549_bpde_direct_ablation_no_gene_span_prediction_aggregates.csv",
    "DIRECT_top1": OUT / "figure6_external_de_gse235681_a549_bpde_direct_ablation_top1_prediction_aggregates.csv",
    "DIRECT_no_aug": OUT / "figure6_external_de_gse235681_a549_bpde_direct_ablation_no_aug_prediction_aggregates.csv",
    "DIRECT_no_consistency": OUT
    / "figure6_external_de_gse235681_a549_bpde_direct_ablation_no_consistency_prediction_aggregates.csv",
    "DIRECT_no_dropedge": OUT
    / "figure6_external_de_gse235681_a549_bpde_direct_ablation_no_dropedge_prediction_aggregates.csv",
    "DIRECT_gene_only_router": OUT
    / "figure6_external_de_gse235681_a549_bpde_direct_ablation_gene_only_router_prediction_aggregates.csv",
}
WRONG_AUDIT_IN = OUT / "figure6_external_de_gse235681_a549_bpde_all_strong_prediction_audit.csv"
TRAIN_A549_IN = PIPELINE_ROOT / "outputs/datasets_classification_test_recommended/A549/dataset.csv"
CTD_IN = ROOT / "03_DATA/CTD_chem_gene_ixns.csv"

MODEL_COMPARISON_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_model_comparison.csv"
PAIRWISE_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_model_pairwise_overlap.csv"
WIDE_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_strong_model_predictions_wide.csv"
SHARED_WRONG_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_shared_wrong_high_quality.csv"
SUMMARY_OUT = OUT / "figure6_external_de_gse235681_a549_bpde_failure_mode_summary.json"
MD_OUT = OUT / "FIGURE6_GSE235681_FAILURE_MODE_DIAGNOSIS_CN.md"


def safe_auc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    try:
        return float(roc_auc_score(y_true.astype(int), score.astype(float)))
    except ValueError:
        return None


def safe_auprc(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    try:
        return float(average_precision_score(y_true.astype(int), score.astype(float)))
    except ValueError:
        return None


def safe_mcc(y_true: pd.Series, y_pred: pd.Series) -> float | None:
    if y_true.nunique() < 2 or y_pred.nunique() < 2:
        return None
    return float(matthews_corrcoef(y_true.astype(int), y_pred.astype(int)))


def metric_row(
    model: str,
    subset: str,
    df: pd.DataFrame,
    score_col: str,
    pred_col: str,
    note: str,
    comparable_to_direct: bool = True,
) -> dict[str, object]:
    if df.empty:
        return {
            "model": model,
            "subset": subset,
            "n": 0,
            "note": note,
            "comparable_to_direct": comparable_to_direct,
        }
    y_up = df["external_direction"].eq("up").astype(int)
    pred_up = df[pred_col].eq("up").astype(int)
    correct = df[pred_col].eq(df["external_direction"])
    by_dir = correct.groupby(df["external_direction"]).mean()
    support = float(correct.mean())
    p_value = float(binomtest(int(correct.sum()), int(correct.shape[0]), p=0.5).pvalue)
    return {
        "model": model,
        "subset": subset,
        "n": int(df.shape[0]),
        "n_up": int(y_up.sum()),
        "n_down": int((1 - y_up).sum()),
        "pred_up_rate": float(pred_up.mean()),
        "support_rate": support,
        "balanced_support_rate": float(by_dir.mean()) if len(by_dir) else None,
        "support_up": float(by_dir.get("up", np.nan)) if "up" in by_dir else None,
        "support_down": float(by_dir.get("down", np.nan)) if "down" in by_dir else None,
        "mcc": safe_mcc(y_up, pred_up),
        "auroc_up": safe_auc(y_up, df[score_col]),
        "auprc_up": safe_auprc(y_up, df[score_col]),
        "mean_confidence": float(df["mean_confidence"].mean()) if "mean_confidence" in df else None,
        "binomial_p_vs_random_0_5": p_value,
        "note": note,
        "comparable_to_direct": comparable_to_direct,
    }


def add_constant_baseline(strong: pd.DataFrame, pred_direction: str, model_name: str) -> pd.DataFrame:
    out = strong.copy()
    out["predicted_direction"] = pred_direction
    out["mean_prob_up"] = 1.0 if pred_direction == "up" else 0.0
    out["mean_confidence"] = 1.0
    out["model"] = model_name
    return out


def build_gene_prior(strong: pd.DataFrame) -> pd.DataFrame:
    train = pd.read_csv(TRAIN_A549_IN)
    train["gene_id"] = train["gene_id"].astype(str)
    prior = (
        train.groupby("gene_id")
        .agg(
            train_gene_prior_n=("label", "size"),
            train_gene_prior_up_rate=("label", "mean"),
            train_gene_prior_z_mean=("zscore", "mean"),
            train_gene_prior_z_median=("zscore", "median"),
        )
        .reset_index()
        .rename(columns={"gene_id": "GeneID_std"})
    )
    out = strong.merge(prior, on="GeneID_std", how="left")
    out = out[out["train_gene_prior_up_rate"].notna()].copy()
    out["mean_prob_up"] = out["train_gene_prior_up_rate"].astype(float)
    out["predicted_direction"] = np.where(out["mean_prob_up"].ge(0.5), "up", "down")
    out["mean_confidence"] = np.maximum(out["mean_prob_up"], 1.0 - out["mean_prob_up"])
    return out


def read_ctd_expression_prior(gene_forms: set[str]) -> pd.DataFrame:
    fields = None
    with CTD_IN.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("# ChemicalName,"):
                fields = line[2:].strip().split(",")
                break
    if fields is None:
        raise ValueError("Could not find CTD # Fields header.")
    ctd = pd.read_csv(CTD_IN, comment="#", names=fields, low_memory=False)
    organism_id = pd.to_numeric(ctd["OrganismID"], errors="coerce")
    gene_forms_clean = ctd["GeneForms"].astype(str).str.strip()
    ctd = ctd[
        ctd["ChemicalID"].astype(str).eq("C072019")
        & organism_id.eq(9606)
        & gene_forms_clean.isin(gene_forms)
    ].copy()
    interaction = ctd["Interaction"].astype(str).str.lower()
    direct = interaction.str.startswith("benzo(a)pyrene diolepoxide i results in")
    actions = ctd["InteractionActions"].astype(str)
    expr = actions.str.contains("expression", case=False, na=False)
    ctd = ctd[direct & expr].copy()
    ctd["ctd_up_flag"] = actions.str.contains("increases\\^expression", case=False, na=False)
    ctd["ctd_down_flag"] = actions.str.contains("decreases\\^expression", case=False, na=False)
    rows = []
    for gene, sub in ctd.groupby("GeneSymbol"):
        up_n = int(sub["ctd_up_flag"].sum())
        down_n = int(sub["ctd_down_flag"].sum())
        if up_n > down_n:
            direction = "up"
        elif down_n > up_n:
            direction = "down"
        else:
            direction = "conflict"
        denom = up_n + down_n
        rows.append(
            {
                "GeneSymbol": gene,
                "ctd_prior_gene_forms": ",".join(sorted(gene_forms)),
                "ctd_prior_up_n": up_n,
                "ctd_prior_down_n": down_n,
                "ctd_prior_direction": direction,
                "ctd_prior_prob_up": float(up_n / denom) if denom else np.nan,
                "ctd_prior_n_rows": int(sub.shape[0]),
                "ctd_prior_pmids": ";".join(sorted({str(x) for x in sub["PubMedIDs"].dropna()})),
            }
        )
    return pd.DataFrame(rows)


def build_ctd_prior_predictions(strong: pd.DataFrame, gene_forms: set[str]) -> pd.DataFrame:
    prior = read_ctd_expression_prior(gene_forms)
    if prior.empty:
        return pd.DataFrame()
    out = strong.merge(prior, on="GeneSymbol", how="inner")
    out = out[out["ctd_prior_direction"].isin(["up", "down"])].copy()
    out["predicted_direction"] = out["ctd_prior_direction"]
    out["mean_prob_up"] = out["ctd_prior_prob_up"].astype(float)
    out["mean_confidence"] = np.maximum(out["mean_prob_up"], 1.0 - out["mean_prob_up"])
    return out


def add_aggregate_frame(
    frames: dict[str, pd.DataFrame],
    strong: pd.DataFrame,
    path: Path,
    model_name: str,
    method_filter: str | None = None,
) -> None:
    if not path.exists():
        return
    df = pd.read_csv(path)
    if method_filter is not None and "method" in df.columns:
        df = df[df["method"].eq(method_filter)].copy()
    if df.empty:
        return
    strong_cols = [
        "event_id",
        "external_strong_label_primary",
        "abs_logfc",
        "t_stat",
        "rank_abs_t_within_contrast",
        "mean_control_tpm",
        "mean_treated_tpm",
    ]
    df = df.merge(strong[strong_cols], on="event_id", how="inner", validate="many_to_one")
    df = df[df["external_strong_label_primary"]].copy()
    df["model"] = model_name
    frames[model_name] = df


def build_model_frames(direct: pd.DataFrame, minimal: pd.DataFrame) -> dict[str, pd.DataFrame]:
    strong = direct[direct["external_strong_label_primary"]].copy()
    strong["GeneID_std"] = strong["GeneID_std"].astype(str)

    frames: dict[str, pd.DataFrame] = {}
    direct_frame = strong.copy()
    direct_frame["model"] = "DIRECT"
    frames["DIRECT"] = direct_frame

    minimal = minimal.merge(
        strong[
            [
                "event_id",
                "external_strong_label_primary",
                "abs_logfc",
                "t_stat",
                "rank_abs_t_within_contrast",
                "mean_control_tpm",
                "mean_treated_tpm",
            ]
        ],
        on="event_id",
        how="inner",
        validate="many_to_one",
    )
    minimal = minimal[minimal["external_strong_label_primary"]].copy()
    for modality, label in [
        ("all", "MinimalConcat_all"),
        ("gene_only", "MinimalConcat_gene_only"),
        ("drug_only", "MinimalConcat_chemical_only"),
    ]:
        frame = minimal[minimal["modality"].eq(modality)].copy()
        frame["model"] = label
        frames[label] = frame

    for label, path in ABLATION_AGGREGATES.items():
        add_aggregate_frame(frames, strong, path, label)

    add_aggregate_frame(frames, strong, FAIR_ML_SGD_IN, "ML_sgd_logreg", method_filter="sgd_logreg")
    add_aggregate_frame(
        frames,
        strong,
        FAIR_ML_RF_SAMPLED_IN,
        "ML_rf_sampled_50k_150trees",
        method_filter="rf",
    )

    n_up = int(strong["external_direction"].eq("up").sum())
    n_down = int(strong["external_direction"].eq("down").sum())
    majority_dir = "up" if n_up >= n_down else "down"
    frames["Always_up"] = add_constant_baseline(strong, "up", "Always_up")
    frames["Always_down"] = add_constant_baseline(strong, "down", "Always_down")
    frames["External_majority_class"] = add_constant_baseline(strong, majority_dir, "External_majority_class")
    frames["A549_L1000_gene_prior"] = build_gene_prior(strong)
    frames["CTD_BPDE_mRNA_direct_expression_prior"] = build_ctd_prior_predictions(strong, {"mRNA"})
    frames["CTD_BPDE_mRNA_or_protein_direct_expression_prior"] = build_ctd_prior_predictions(strong, {"mRNA", "protein"})
    return frames


def build_comparison(frames: dict[str, pd.DataFrame], strong_n: int) -> pd.DataFrame:
    rows = []
    notes = {
        "DIRECT": "A549 DIRECT full; implementation checkpoint DIRECT; gene_max_len=2000.",
        "MinimalConcat_all": "A549 MinimalConcat baseline, chemical graph + gene CNN mean pool; trained gene_max_len=1000.",
        "MinimalConcat_gene_only": "A549 gene-only MinimalConcat baseline; trained gene_max_len=1000.",
        "MinimalConcat_chemical_only": "A549 chemical-only MinimalConcat baseline; one BPDE compound for all genes.",
        "DIRECT_no_gene_span": "A549 DIRECT ablation checkpoint without selected gene-span mechanism.",
        "DIRECT_top1": "A549 DIRECT ablation checkpoint using top-1 proposal.",
        "DIRECT_no_aug": "A549 DIRECT ablation checkpoint trained without augmentation.",
        "DIRECT_no_consistency": "A549 DIRECT ablation checkpoint trained without consistency regularization.",
        "DIRECT_no_dropedge": "A549 DIRECT ablation checkpoint trained without graph dropedge.",
        "DIRECT_gene_only_router": "A549 DIRECT router ablation using gene-only routing signal.",
        "ML_sgd_logreg": "Classical sparse Morgan+k-mer SGD logistic regression, retrained for external inference.",
        "ML_rf_sampled_50k_150trees": "Classical sparse Morgan+k-mer random forest retrained for external inference; sampled diagnostic, not the full published RF.",
        "Always_up": "Trivial constant baseline.",
        "Always_down": "Trivial constant baseline.",
        "External_majority_class": "Trivial majority-class baseline on the external strong labels.",
        "A549_L1000_gene_prior": "Training-set per-gene direction prior from all A549 L1000 strong labels.",
        "CTD_BPDE_mRNA_direct_expression_prior": "Direct CTD BPDE mRNA expression prior; low coverage, literature-context only.",
        "CTD_BPDE_mRNA_or_protein_direct_expression_prior": "Direct CTD BPDE mRNA/protein expression prior; low coverage, literature-context only.",
    }
    for model, frame in frames.items():
        comparable = int(frame.shape[0]) == strong_n
        rows.append(
            metric_row(
                model,
                "primary_strong_fdr_lt_0_05_abs_logfc_ge_0_5",
                frame,
                "mean_prob_up",
                "predicted_direction",
                notes.get(model, ""),
                comparable_to_direct=comparable,
            )
        )
        if model in {"DIRECT", "MinimalConcat_all", "MinimalConcat_gene_only", "MinimalConcat_chemical_only"}:
            high_conf = frame[frame["mean_confidence"].ge(0.75)].copy()
            rows.append(
                metric_row(
                    model,
                    "primary_strong_conf_ge_0_75",
                    high_conf,
                    "mean_prob_up",
                    "predicted_direction",
                    notes.get(model, ""),
                    comparable_to_direct=False,
                )
            )
    random_row = {
        "model": "Balanced_random_expectation",
        "subset": "primary_strong_fdr_lt_0_05_abs_logfc_ge_0_5",
        "n": strong_n,
        "n_up": None,
        "n_down": None,
        "pred_up_rate": 0.5,
        "support_rate": 0.5,
        "balanced_support_rate": 0.5,
        "support_up": 0.5,
        "support_down": 0.5,
        "mcc": 0.0,
        "auroc_up": 0.5,
        "auprc_up": None,
        "mean_confidence": 0.5,
        "binomial_p_vs_random_0_5": None,
        "note": "Expected value for random binary guessing with equal probability.",
        "comparable_to_direct": True,
    }
    rows.append(random_row)
    return pd.DataFrame(rows)


def build_wide_predictions(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    base = frames["DIRECT"][
        [
            "event_id",
            "GeneSymbol",
            "GeneID_std",
            "external_direction",
            "logFC",
            "FDR",
            "abs_logfc",
            "t_stat",
            "rank_abs_t_within_contrast",
            "mean_control_tpm",
            "mean_treated_tpm",
        ]
    ].copy()
    wide = base.copy()
    skip_prefixes = ("Always_", "External_majority", "Balanced_random", "CTD_")
    for model in frames:
        if model.startswith(skip_prefixes):
            continue
        if model not in frames or frames[model].empty or frames[model].shape[0] != base.shape[0]:
            continue
        if model not in frames or frames[model].empty:
            continue
        sub = frames[model][["event_id", "predicted_direction", "mean_prob_up", "mean_confidence"]].copy()
        sub = sub.rename(
            columns={
                "predicted_direction": f"{model}_pred",
                "mean_prob_up": f"{model}_prob_up",
                "mean_confidence": f"{model}_confidence",
            }
        )
        wide = wide.merge(sub, on="event_id", how="left", validate="one_to_one")
        wide[f"{model}_correct"] = wide[f"{model}_pred"].eq(wide["external_direction"])
    model_correct_cols = [c for c in wide.columns if c.endswith("_correct")]
    wide["n_available_models"] = wide[model_correct_cols].notna().sum(axis=1)
    wide["n_models_correct"] = wide[model_correct_cols].fillna(False).sum(axis=1)
    return wide


def build_pairwise(wide: pd.DataFrame) -> pd.DataFrame:
    model_cols = {}
    for col in wide.columns:
        if not col.endswith("_correct"):
            continue
        model = col[: -len("_correct")]
        if f"{model}_pred" in wide.columns:
            model_cols[model] = col
    rows = []
    models = list(model_cols)
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            sub = wide[[model_cols[a], model_cols[b], f"{a}_pred", f"{b}_pred"]].dropna()
            if sub.empty:
                continue
            ac = sub[model_cols[a]].astype(bool)
            bc = sub[model_cols[b]].astype(bool)
            rows.append(
                {
                    "model_a": a,
                    "model_b": b,
                    "n": int(sub.shape[0]),
                    "both_correct": int((ac & bc).sum()),
                    "a_only_correct": int((ac & ~bc).sum()),
                    "b_only_correct": int((~ac & bc).sum()),
                    "both_wrong": int((~ac & ~bc).sum()),
                    "prediction_agreement_rate": float(sub[f"{a}_pred"].eq(sub[f"{b}_pred"]).mean()),
                }
            )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if cols is not None:
        df = df[cols].copy()
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
        else:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(out.columns.astype(str)) + " |"
    sep = "| " + " | ".join(["---"] * len(out.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in out.to_numpy(dtype=str)]
    return "\n".join([header, sep] + rows)


def write_markdown(
    comparison: pd.DataFrame,
    pairwise: pd.DataFrame,
    wide: pd.DataFrame,
    wrong_audit: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    primary = comparison[comparison["subset"].eq("primary_strong_fdr_lt_0_05_abs_logfc_ge_0_5")].copy()
    primary = primary.sort_values(["comparable_to_direct", "support_rate"], ascending=[False, False])
    primary_preview = primary[
        [
            "model",
            "n",
            "n_up",
            "n_down",
            "pred_up_rate",
            "support_rate",
            "balanced_support_rate",
            "support_up",
            "support_down",
            "mcc",
            "auroc_up",
            "binomial_p_vs_random_0_5",
            "comparable_to_direct",
        ]
    ].copy()
    c_cols = [c for c in wide.columns if c.endswith("_correct")]
    all_core_wrong = wide[
        wide[["DIRECT_correct", "MinimalConcat_all_correct", "MinimalConcat_gene_only_correct"]].eq(False).all(axis=1)
    ].copy()
    high_quality_wrong = wrong_audit[
        wrong_audit["wrong_prediction"]
        & wrong_audit["replicate_strict_separation"]
        & wrong_audit["mean_tpm_min_group"].ge(1.0)
    ].copy()
    lines = [
        "# GSE235681 A549/BPDE 失败模式诊断",
        "",
        "Date: 2026-06-15",
        "",
        "## 结论先行",
        "",
        "- 这不是一个可以包装成外部验证成功的结果；DIRECT 在 primary strong external labels 上接近随机。",
        "- 扩展到 MinimalConcat、classical sparse Morgan+k-mer baseline、DIRECT 消融后，结论没有改变：没有模型给出稳健的外部方向预测成功信号。",
        "- 普通 accuracy 会被 strong set 的 down-heavy 结构误导；chemical-only、SGD 和 always-down 都能到 0.846 accuracy，但 balanced support 只有 0.5。",
        "- 最好的 DIRECT 消融是 `DIRECT_no_dropedge`，balanced support=0.583、MCC=0.121、AUROC=0.578，仍然只是弱趋势，不能当显著外部验证。",
        "- 目前证据不支持把主要原因归为样本方向弄反、SMILES 错、基因序列映射错，或低表达噪声；很多错误是高表达、replicate 严格分离的真实 RNA-seq 差异。",
        "- 更合理的解释是外部任务和训练任务不一致：L1000 强 z-score 二分类、A549 内部扰动矩阵、化合物冷启动训练，外推到 BPDE 5 uM 6 h RNA-seq gene-level DE 时存在明显平台/条件/响应强度分布偏移。",
        "- 预处理仍是 pilot：Salmon NumReads gene-level collapse + median-ratio + Welch t-test，只能支持诊断；最终若要进论文，必须用 tximport + DESeq2/edgeR 复算。",
        "",
        "## 同一 strong set 模型对照",
        "",
        markdown_table(primary_preview),
        "",
        "解释：`support_rate` 是普通准确率；`balanced_support_rate` 才更接近二分类方向支持的公平读数。随机二分类期望是 0.5；如果 binomial p 不显著，就不能说方向预测显著好于随机。",
        "",
        "## 错误重叠",
        "",
        markdown_table(pairwise),
        "",
        f"- strong labels: {summary['strong_n']}",
        f"- strong up/down: {summary['strong_n_up']} / {summary['strong_n_down']}",
        f"- DIRECT wrong: {summary['direct_wrong_n']}",
        f"- DIRECT high-confidence wrong (`mean_confidence >= 0.75`): {summary['direct_high_conf_wrong_n']}",
        f"- DIRECT wrong with strict replicate separation and min-group TPM >= 1: {int(high_quality_wrong.shape[0])}",
        f"- DIRECT + MinimalConcat_all + MinimalConcat_gene_only all wrong: {int(all_core_wrong.shape[0])}",
        "",
        "## 数据/预处理/模型归因",
        "",
        "| 假设 | 当前证据 | 判断 |",
        "| --- | --- | --- |",
        "| 样本方向反了 | 方向 sanity check 中 FOS/JUN/GADD45A 上调，MYC/TIPARP 等下调；不是全局反向。 | 不像主因 |",
        "| SMILES/化学品错 | BPDE 已修正为 CTD `C072019`，SMILES/InChIKey 已保留；chemical-only 基线也在同一 SMILES 上跑。 | 不像主因 |",
        "| 基因序列映射/输入错 | 只使用可映射 L1000 landmark genes，DIRECT 输入为 transcript-like sequence 前 2000 nt，MinimalConcat 为训练时前 1000 nt。 | 没看到主导性错误证据 |",
        "| DE 预处理造成假标签 | 预处理是 pilot，需要 DESeq2/edgeR 复核；但大量错例 replicate 严格分离，过滤低表达/边界标签并不能把支持率救回来。 | 可能贡献噪声，不像主因 |",
        "| 模型在外部 BPDE/RNA-seq 上泛化失败 | DIRECT、MinimalConcat、SGD、sampled RF 和多个 DIRECT 消融都在 balanced support 0.46-0.58 附近；DIRECT 还有高置信错误。 | 是核心问题之一 |",
        "| 任务定义不匹配 | 训练只看 L1000 `z>2`/`z<-2` 强响应，外部是 RNA-seq DE；BPDE 剂量/时间/平台和 LINCS 分布不同。 | 最可能主因 |",
        "",
        "## 不能删什么",
        "",
        "不能因为预测错就删。像 BAMBI、EDN1、MYC、GADD45A、PMAIP1 这类错例有清楚 TPM 分离，应该作为模型/外部条件不一致的证据，而不是当坏标签清理掉。",
        "",
        "## 建议",
        "",
        "1. 不把 GSE235681 A549/BPDE 写成主文 external validation success。",
        "2. 把它改成诊断/负例外部审计，或放补充材料说明平台和条件限制。",
        "3. 若必须保留外部 RNA-seq 验证，先用 DESeq2/edgeR 正式复算，再预注册 strong label 阈值，不按预测结果删点。",
        "4. 继续找更接近训练口径的外部 L1000/相同细胞系/相似 perturbation 条件；否则需要单独训练/校准 RNA-seq 外部域。",
        "",
        "## 输出文件",
        "",
        f"- model comparison: `{MODEL_COMPARISON_OUT}`",
        f"- strong prediction wide table: `{WIDE_OUT}`",
        f"- pairwise overlap: `{PAIRWISE_OUT}`",
        f"- high-quality shared/wrong candidates: `{SHARED_WRONG_OUT}`",
    ]
    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    direct = pd.read_csv(DIRECT_IN)
    minimal = pd.read_csv(MINIMAL_IN)
    wrong_audit = pd.read_csv(WRONG_AUDIT_IN)
    direct["GeneID_std"] = direct["GeneID_std"].astype(str)
    frames = build_model_frames(direct, minimal)
    strong = frames["DIRECT"]
    comparison = build_comparison(frames, int(strong.shape[0]))
    wide = build_wide_predictions(frames)
    pairwise = build_pairwise(wide)
    shared_wrong = wide[
        wide[["DIRECT_correct", "MinimalConcat_all_correct", "MinimalConcat_gene_only_correct"]].eq(False).all(axis=1)
    ].copy()
    shared_wrong = shared_wrong.sort_values(["FDR", "abs_logfc"], ascending=[True, False])

    comparison.to_csv(MODEL_COMPARISON_OUT, index=False)
    pairwise.to_csv(PAIRWISE_OUT, index=False)
    wide.to_csv(WIDE_OUT, index=False)
    shared_wrong.to_csv(SHARED_WRONG_OUT, index=False)

    direct_wrong = frames["DIRECT"][~frames["DIRECT"]["predicted_direction"].eq(frames["DIRECT"]["external_direction"])]
    summary = {
        "strong_n": int(strong.shape[0]),
        "strong_n_up": int(strong["external_direction"].eq("up").sum()),
        "strong_n_down": int(strong["external_direction"].eq("down").sum()),
        "training_a549_n": int(pd.read_csv(TRAIN_A549_IN, usecols=["label"]).shape[0]),
        "training_a549_up_rate": float(pd.read_csv(TRAIN_A549_IN, usecols=["label"])["label"].mean()),
        "direct_wrong_n": int(direct_wrong.shape[0]),
        "direct_high_conf_wrong_n": int(direct_wrong["mean_confidence"].ge(0.75).sum()),
        "all_core_models_wrong_n": int(shared_wrong.shape[0]),
        "outputs": {
            "model_comparison": str(MODEL_COMPARISON_OUT),
            "pairwise_overlap": str(PAIRWISE_OUT),
            "wide_predictions": str(WIDE_OUT),
            "shared_wrong": str(SHARED_WRONG_OUT),
            "markdown": str(MD_OUT),
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(comparison, pairwise, wide, wrong_audit, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
