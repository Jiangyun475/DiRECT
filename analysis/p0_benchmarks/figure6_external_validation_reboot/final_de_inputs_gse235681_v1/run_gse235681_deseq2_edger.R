#!/usr/bin/env Rscript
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
