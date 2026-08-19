#!/usr/bin/env python3
"""Summarize Figure 6 external-validation hypotheses into one audit table."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OLD_PANEL = ROOT.parent / "figure6_redesign_storyboard/clean_balanced_external_de_panel"

INTERNAL = OLD_PANEL / "figure6_internal_sanity_same_inference_path_v1.csv"
FLIP = OLD_PANEL / "figure6_external_auc_flip_diagnostic_v1.csv"
L1000 = OLD_PANEL / "figure6_external_l1000_overlap_filtered_training_v1.csv"
BALANCED_FAILURE = OLD_PANEL / "figure6_clean_balanced_failure_by_source_v1.csv"
OLD_SUMMARY = OLD_PANEL / "figure6_clean_balanced_external_de_panel_v1_summary.json"

BPDE_TIERS = ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_tiers.csv"
BPDE_LARGER = ROOT / "figure6_reboot_v2_bpde_recommended_larger_panels.csv"
BPDE_BALANCED = ROOT / "figure6_reboot_v2_bpde_balanced_panel_summary.csv"

OUT_TESTS = ROOT / "figure6_reboot_hypothesis_tests_v1.csv"
OUT_EVIDENCE = ROOT / "figure6_reboot_hypothesis_evidence_tables_v1.xlsx"
OUT_MD = ROOT / "FIGURE6_REBOOT_HYPOTHESIS_TESTS_V1_CN.md"
OUT_JSON = ROOT / "figure6_reboot_hypothesis_tests_v1_summary.json"


def safe_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def yes_no(flag: bool) -> str:
    return "supported" if flag else "not_supported"


def main() -> None:
    internal = safe_read_csv(INTERNAL)
    flip = safe_read_csv(FLIP)
    l1000 = safe_read_csv(L1000)
    balanced_failure = safe_read_csv(BALANCED_FAILURE)
    bpde_tiers = safe_read_csv(BPDE_TIERS)
    bpde_larger = safe_read_csv(BPDE_LARGER)
    bpde_balanced = safe_read_csv(BPDE_BALANCED)
    old_summary = json.loads(OLD_SUMMARY.read_text()) if OLD_SUMMARY.exists() else {}

    tests = []

    if len(internal):
        min_internal_auc = float(internal["auc"].min())
        tests.append(
            {
                "hypothesis_id": "H1",
                "hypothesis": "External low AUC is caused by a global inference/checkpoint/preprocessing bug.",
                "test": "Run the same model-loading, graph, k-mer and sigmoid path on sampled internal validation rows.",
                "key_result": f"Internal sampled validation AUC min={min_internal_auc:.3f}; A549={internal.loc[internal.cell_line.eq('A549'),'auc'].iloc[0]:.3f}, MCF7={internal.loc[internal.cell_line.eq('MCF7'),'auc'].iloc[0]:.3f}.",
                "interpretation": "A global inference-path bug is unlikely.",
                "status": "rejected",
            }
        )

    if len(flip):
        all_rows = flip[flip["tier"].eq("all")]
        mean_auc = float(all_rows["auc_up"].mean())
        mean_flip = float(all_rows["auc_if_flipped"].mean())
        tests.append(
            {
                "hypothesis_id": "H2",
                "hypothesis": "External labels are globally sign-flipped.",
                "test": "Compare external AUC with label-flipped AUC across BPDE, BaP and TSA.",
                "key_result": f"Mean all-tier AUC={mean_auc:.3f}; mean flipped AUC={mean_flip:.3f}. BPDE strong labels improve above random, while TSA tends to improve when flipped.",
                "interpretation": "No single global sign flip; disagreement is source/contrast-specific.",
                "status": "rejected_as_global_explanation",
            }
        )

    if len(l1000):
        tsa = l1000[l1000["source_label"].astype(str).str.contains("GSE91395", na=False)]
        if len(tsa):
            row = tsa.iloc[0]
            tests.append(
                {
                    "hypothesis_id": "H3",
                    "hypothesis": "External DE labels are not aligned with the L1000 response task.",
                    "test": "For direct same compound/cell/gene overlap, compare external direction vs L1000 direction and DIRECT vs L1000 direction.",
                    "key_result": (
                        f"TSA direct overlap n={int(row['direct_compound_gene_overlap_with_filtered_l1000'])}; "
                        f"external-vs-L1000 agreement={row['external_vs_l1000_direction_agreement']:.3f}; "
                        f"DIRECT-vs-L1000 agreement={row['direct_vs_l1000_direction_agreement']:.3f}; "
                        f"DIRECT-vs-external agreement={row['direct_vs_external_direction_agreement']:.3f}."
                    ),
                    "interpretation": "DIRECT follows the L1000 task much more than the external TSA labels; label/task mismatch is directly supported, though overlap is sparse.",
                    "status": "supported_with_sparse_overlap",
                }
            )

    if len(bpde_tiers):
        all_tier = bpde_tiers[bpde_tiers["tier"].eq("all_957")].iloc[0]
        strong = bpde_tiers[bpde_tiers["tier"].eq("FDR05_abslogFC10")].iloc[0]
        clean_conf = bpde_tiers[bpde_tiers["tier"].eq("clean_very_strict_conf90")].iloc[0]
        tests.append(
            {
                "hypothesis_id": "H4",
                "hypothesis": "External performance improves in a high-quality, strong-effect, high-confidence operating domain.",
                "test": "Compare BPDE all events, strong DE events, and clean-label high-confidence events.",
                "key_result": (
                    f"BPDE all: n={int(all_tier['n'])}, AUC={all_tier['roc_auc']:.3f}, acc={all_tier['accuracy']:.3f}; "
                    f"strong FDR05_abs10: n={int(strong['n'])}, AUC={strong['roc_auc']:.3f}, acc={strong['accuracy']:.3f}; "
                    f"clean_very_strict_conf90: n={int(clean_conf['n'])}, AUC={clean_conf['roc_auc']:.3f}, acc={clean_conf['accuracy']:.3f}."
                ),
                "interpretation": "Supported for BPDE as a precision audit, but not as an unbiased benchmark.",
                "status": "supported_as_precision_audit_only",
            }
        )

    if len(bpde_larger):
        top = bpde_larger.iloc[0]
        tests.append(
            {
                "hypothesis_id": "H5",
                "hypothesis": "The BPDE precision signal remains when the panel is expanded beyond 10 events.",
                "test": "Grid search pre-specified QC/confidence thresholds and inspect larger panels.",
                "key_result": (
                    f"Recommended larger BPDE panel: n={int(top['n'])}, correct={int(top['correct'])}, "
                    f"accuracy={top['accuracy']:.3f}, AUC={top['auc']:.3f}, up/down={int(top['n_up'])}/{int(top['n_down'])}."
                ),
                "interpretation": "The precision signal can be expanded to 18 events, but it is down-heavy.",
                "status": "supported_but_down_heavy",
            }
        )

    if len(bpde_balanced):
        strict = bpde_balanced[bpde_balanced["panel"].eq("strict_both_raw_conf85_balanced")].iloc[0]
        tpm = bpde_balanced[bpde_balanced["panel"].eq("tpm_primary_conf85_balanced")].iloc[0]
        tests.append(
            {
                "hypothesis_id": "H6",
                "hypothesis": "The BPDE precision signal survives an up/down-balanced audit.",
                "test": "Force up/down balance without selecting by correctness under strict and TPM-primary QC.",
                "key_result": (
                    f"Strict balanced: n={int(strict['n'])}, acc={strict['accuracy']:.3f}, AUC={strict['auc']:.3f}; "
                    f"TPM-primary balanced: n={int(tpm['n'])}, acc={tpm['accuracy']:.3f}, AUC={tpm['auc']:.3f}."
                ),
                "interpretation": "The balanced audit fails; the 18-event BPDE result cannot be claimed as balanced external generalization.",
                "status": "rejected",
            }
        )

    if old_summary:
        tests.append(
            {
                "hypothesis_id": "H7",
                "hypothesis": "A larger clean exact-cell external panel supports broad external validation.",
                "test": "Build a label-first balanced panel across local exact-cell datasets without selecting by correctness.",
                "key_result": (
                    f"Clean balanced panel: n={old_summary.get('panel_l1000_n')}, "
                    f"direction counts={old_summary.get('panel_l1000_direction_counts')}, "
                    "observed accuracy from failure diagnosis=47/100."
                ),
                "interpretation": "Broad exact-cell external validation is not supported with the current local datasets.",
                "status": "rejected_current_data",
            }
        )

    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(OUT_TESTS, index=False)
    with pd.ExcelWriter(OUT_EVIDENCE) as writer:
        tests_df.to_excel(writer, sheet_name="hypothesis_tests", index=False)
        internal.to_excel(writer, sheet_name="internal_sanity", index=False)
        flip.to_excel(writer, sheet_name="flip_diagnostic", index=False)
        l1000.to_excel(writer, sheet_name="l1000_overlap", index=False)
        bpde_tiers.to_excel(writer, sheet_name="bpde_tiers", index=False)
        bpde_larger.to_excel(writer, sheet_name="bpde_larger_panels", index=False)
        bpde_balanced.to_excel(writer, sheet_name="bpde_balanced", index=False)
        balanced_failure.to_excel(writer, sheet_name="balanced_by_source", index=False)

    md = [
        "# Figure 6 hypothesis-driven external audit v1",
        "",
        "## 核心结论",
        "",
        "当前 Figure 6 不应该讲成 external AUC 成功。更有意义的科研结论是：DIRECT 在 L1000 任务内表现正常，但外部 RNA/TempO-seq exact-cell DE 与 L1000 response task 存在显著 label/domain mismatch；BPDE/A549 中存在一个可扩展但 down-heavy 的 high-confidence precision operating domain；均衡外部 benchmark 当前不成立。",
        "",
        "## Hypothesis Tests",
        "",
        "| ID | hypothesis | key result | interpretation | status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, row in tests_df.iterrows():
        md.append(
            f"| {row['hypothesis_id']} | {row['hypothesis']} | {row['key_result']} | {row['interpretation']} | {row['status']} |"
        )
    md.extend(
        [
            "",
            "## Figure 6 implication",
            "",
            "建议新版 Figure 6 讲 hypothesis-driven audit，而不是硬讲外部准确率：",
            "",
            "A. Internal sanity vs external failure: same inference path 内部 AUC 高，外部 AUC 低，排除全局实现错误。",
            "B. Dataset-specific external behavior: BPDE 强标签有 modest signal，TSA/BaP 和 CTD 接近随机或相反。",
            "C. L1000-overlap task mismatch: 在 TSA overlap 中，DIRECT 更贴近 L1000 方向，而不是外部 DE 方向。",
            "D. BPDE operating domain: clean-label high-confidence precision panel 可达到 15/18，但必须标注 down-heavy。",
            "E. Balanced audit failure: 均衡后失败，证明不能声称 broad balanced external validation。",
            "",
            "正文主结论应是 generalization boundary / label-task mismatch，而不是 external benchmark success。",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(tests, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(tests, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
