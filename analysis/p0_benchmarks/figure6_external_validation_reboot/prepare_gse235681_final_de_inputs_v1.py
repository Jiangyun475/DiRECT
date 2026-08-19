#!/usr/bin/env python3
"""Prepare reproducible final-DE inputs for GSE235681 A549/BPDE.

The current machine does not expose Rscript, so this script writes all inputs
and an R script that can be run in an R/Bioconductor environment. It also writes
a Python-side robust label-QC table from the existing gene-level count/TPM
matrices so downstream calibration work can proceed without claiming these are
DESeq2-final labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import warnings


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OLD = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot/final_de_inputs_gse235681_v1"

COUNTS = OLD / "figure6_external_de_gse235681_a549_bpde_gene_counts.csv"
TPM = OLD / "figure6_external_de_gse235681_a549_bpde_gene_tpm.csv"
MANIFEST = OLD / "figure6_external_de_gse235681_a549_bpde_sample_manifest.csv"
PRED = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot/figure6_reboot_v2_bpde_clean_label_sensitivity_events.csv"


def log2_ratio(treated: np.ndarray, control: np.ndarray, pseudo: float = 1.0) -> float:
    return float(np.log2((np.mean(treated) + pseudo) / (np.mean(control) + pseudo)))


def pairwise_fraction(treated: np.ndarray, control: np.ndarray, direction: str) -> float:
    vals = []
    for t in treated:
        for c in control:
            if direction == "up":
                vals.append(t > c)
            else:
                vals.append(t < c)
    return float(np.mean(vals)) if vals else np.nan


def robust_qc(counts: pd.DataFrame, tpm: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    treated_cols = manifest.loc[manifest["condition"].eq("treated"), "sample_label"].tolist()
    control_cols = manifest.loc[manifest["condition"].eq("control"), "sample_label"].tolist()
    counts_idx = counts.set_index("GeneSymbol")
    tpm_idx = tpm.set_index("GeneSymbol").reindex(counts_idx.index)
    rows = []
    for gene, crow in counts_idx.iterrows():
        trow = tpm_idx.loc[gene]
        c_control = crow[control_cols].astype(float).to_numpy()
        c_treated = crow[treated_cols].astype(float).to_numpy()
        t_control = trow[control_cols].astype(float).to_numpy()
        t_treated = trow[treated_cols].astype(float).to_numpy()
        count_lr = log2_ratio(c_treated, c_control)
        tpm_lr = log2_ratio(t_treated, t_control, pseudo=0.1)
        direction = "up" if count_lr >= 0 else "down"
        tpm_direction = "up" if tpm_lr >= 0 else "down"
        if np.nanstd(np.r_[c_treated, c_control]) == 0:
            ttest_p = 1.0
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ttest_p = float(
                        stats.ttest_ind(np.log2(c_treated + 1.0), np.log2(c_control + 1.0), equal_var=False).pvalue
                    )
            except Exception:
                ttest_p = 1.0
        if not np.isfinite(ttest_p):
            ttest_p = 1.0
        rows.append(
            {
                "GeneSymbol": gene,
                "counts_log2_ratio": count_lr,
                "tpm_log2_ratio": tpm_lr,
                "counts_direction": direction,
                "tpm_direction": tpm_direction,
                "counts_ttest_p": ttest_p,
                "counts_pairwise_direction_fraction": pairwise_fraction(c_treated, c_control, direction),
                "tpm_pairwise_direction_fraction": pairwise_fraction(t_treated, t_control, tpm_direction),
                "counts_treated_mean": float(np.mean(c_treated)),
                "counts_control_mean": float(np.mean(c_control)),
                "tpm_treated_mean": float(np.mean(t_treated)),
                "tpm_control_mean": float(np.mean(t_control)),
                "counts_min_group_mean": float(min(np.mean(c_treated), np.mean(c_control))),
                "tpm_min_group_mean": float(min(np.mean(t_treated), np.mean(t_control))),
            }
        )
    out = pd.DataFrame(rows)
    out["counts_ttest_fdr"] = multipletests(out["counts_ttest_p"].to_numpy(), method="fdr_bh")[1]
    out["direction_consensus_counts_tpm"] = out["counts_direction"].eq(out["tpm_direction"])
    out["robust_effect_0p5"] = (out["counts_log2_ratio"].abs() >= 0.5) & (out["tpm_log2_ratio"].abs() >= 0.5)
    out["robust_effect_1p0"] = (out["counts_log2_ratio"].abs() >= 1.0) & (out["tpm_log2_ratio"].abs() >= 1.0)
    out["robust_pairwise_80"] = (out["counts_pairwise_direction_fraction"] >= 0.8) & (
        out["tpm_pairwise_direction_fraction"] >= 0.8
    )
    out["robust_label_relaxed"] = (
        (out["counts_ttest_fdr"] <= 0.05)
        & out["direction_consensus_counts_tpm"]
        & out["robust_effect_0p5"]
        & out["robust_pairwise_80"]
    )
    out["robust_label_strict"] = (
        (out["counts_ttest_fdr"] <= 0.05)
        & out["direction_consensus_counts_tpm"]
        & out["robust_effect_1p0"]
        & out["robust_pairwise_80"]
    )
    return out.sort_values(["counts_ttest_fdr", "counts_log2_ratio"], ascending=[True, False])


def write_r_script() -> None:
    script = r'''#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(DESeq2)
  library(edgeR)
  library(readr)
  library(dplyr)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- args[grep("^--file=", args)][1]
script_path <- sub("^--file=", "", file_arg)
base <- dirname(normalizePath(script_path))
counts <- read.csv(file.path(base, "gse235681_gene_counts_for_deseq2.csv"), check.names = FALSE)
manifest <- read.csv(file.path(base, "gse235681_sample_manifest_for_deseq2.csv"), check.names = FALSE)

rownames(counts) <- counts$GeneSymbol
counts$GeneSymbol <- NULL
counts <- counts[, manifest$sample_label]
count_mat <- round(as.matrix(counts))
mode(count_mat) <- "integer"

coldata <- manifest
rownames(coldata) <- coldata$sample_label
coldata$condition <- relevel(factor(coldata$condition), ref = "control")

dds <- DESeqDataSetFromMatrix(countData = count_mat, colData = coldata, design = ~ condition)
keep <- rowSums(counts(dds) >= 10) >= 2
dds <- dds[keep, ]
dds <- DESeq(dds)
res <- results(dds, contrast = c("condition", "treated", "control"), alpha = 0.05)
res_df <- as.data.frame(res)
res_df$GeneSymbol <- rownames(res_df)
res_df <- res_df %>%
  transmute(
    GeneSymbol,
    deseq2_baseMean = baseMean,
    deseq2_log2FoldChange = log2FoldChange,
    deseq2_lfcSE = lfcSE,
    deseq2_stat = stat,
    deseq2_pvalue = pvalue,
    deseq2_padj = padj,
    deseq2_direction = ifelse(log2FoldChange >= 0, "up", "down")
  )
write.csv(res_df, file.path(base, "gse235681_a549_bpde_deseq2_results.csv"), row.names = FALSE)

y <- DGEList(counts = count_mat, samples = coldata)
keep <- filterByExpr(y, group = coldata$condition)
y <- y[keep, , keep.lib.sizes = FALSE]
y <- calcNormFactors(y)
design <- model.matrix(~ condition, data = coldata)
y <- estimateDisp(y, design)
fit <- glmQLFit(y, design)
qlf <- glmQLFTest(fit, coef = "conditiontreated")
edge <- topTags(qlf, n = Inf)$table
edge$GeneSymbol <- rownames(edge)
edge_df <- edge %>%
  transmute(
    GeneSymbol,
    edger_logFC = logFC,
    edger_logCPM = logCPM,
    edger_F = F,
    edger_pvalue = PValue,
    edger_fdr = FDR,
    edger_direction = ifelse(logFC >= 0, "up", "down")
  )
write.csv(edge_df, file.path(base, "gse235681_a549_bpde_edger_results.csv"), row.names = FALSE)

merged <- full_join(res_df, edge_df, by = "GeneSymbol")
write.csv(merged, file.path(base, "gse235681_a549_bpde_final_de_merged_results.csv"), row.names = FALSE)
'''
    path = OUT / "run_gse235681_deseq2_edger.R"
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    counts = pd.read_csv(COUNTS)
    tpm = pd.read_csv(TPM)
    manifest = pd.read_csv(MANIFEST)

    sample_cols = manifest["sample_label"].tolist()
    counts[["GeneSymbol"] + sample_cols].to_csv(OUT / "gse235681_gene_counts_for_deseq2.csv", index=False)
    tpm[["GeneSymbol"] + sample_cols].to_csv(OUT / "gse235681_gene_tpm_for_qc.csv", index=False)
    manifest.to_csv(OUT / "gse235681_sample_manifest_for_deseq2.csv", index=False)

    qc = robust_qc(counts[["GeneSymbol"] + sample_cols], tpm[["GeneSymbol"] + sample_cols], manifest)
    qc.to_csv(OUT / "gse235681_python_robust_label_qc_v1.csv", index=False)

    if PRED.exists():
        pred = pd.read_csv(PRED)
        merged = pred.merge(qc, on="GeneSymbol", how="left", suffixes=("", "_robust_qc"))
        merged.to_csv(OUT / "gse235681_direct_events_with_python_robust_label_qc_v1.csv", index=False)

    write_r_script()
    summary = {
        "status": "prepared_inputs_and_R_script; Rscript_not_required_for_this_step",
        "counts_input": str(COUNTS),
        "tpm_input": str(TPM),
        "manifest_input": str(MANIFEST),
        "outputs": {
            "deseq2_counts": str(OUT / "gse235681_gene_counts_for_deseq2.csv"),
            "manifest": str(OUT / "gse235681_sample_manifest_for_deseq2.csv"),
            "r_script": str(OUT / "run_gse235681_deseq2_edger.R"),
            "python_robust_qc": str(OUT / "gse235681_python_robust_label_qc_v1.csv"),
            "direct_merged_qc": str(OUT / "gse235681_direct_events_with_python_robust_label_qc_v1.csv"),
        },
        "robust_qc_counts": {
            "n_genes": int(len(qc)),
            "relaxed": int(qc["robust_label_relaxed"].sum()),
            "strict": int(qc["robust_label_strict"].sum()),
            "direction_counts_relaxed": qc.loc[qc["robust_label_relaxed"], "counts_direction"].value_counts().to_dict(),
            "direction_counts_strict": qc.loc[qc["robust_label_strict"], "counts_direction"].value_counts().to_dict(),
        },
        "interpretation_boundary": "Python robust QC is a label-stability filter, not a DESeq2/edgeR replacement.",
    }
    (OUT / "gse235681_final_de_input_preparation_summary_v1.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
