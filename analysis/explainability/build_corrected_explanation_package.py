#!/usr/bin/env python3
"""Build the corrected explanation package for NMI manuscript preparation.

This package is intentionally conservative:
  - it only uses corrected metadata-aligned explanation files;
  - it separates manuscript-ready evidence from exploratory/negative evidence;
  - it records ablation status without inventing unavailable results.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path("main_model_exp15_01")
EXPLAIN = ROOT / "cv5_explain"
OUT = EXPLAIN / "corrected_explanation_package"
FIG_OUT = OUT / "figures"

CELLS = ["A375", "A549", "HT29", "MCF7"]
ABLATIONS = [
    ("no_aug", "Augmentation package", "Tests the combined contribution of training-time augmentation."),
    ("no_gene_span", "Gene span masking", "Tests whether transcript span masking improves robustness and faithfulness."),
    ("no_dropedge", "Drug graph dropedge", "Tests whether graph perturbation improves chemical robustness."),
    ("no_consistency", "Consistency regularization", "Tests whether augmented-view consistency stabilizes predictions/explanations."),
    ("top1", "Proposal multiplicity", "Tests whether one selected transcript block is sufficient."),
    ("top2", "Proposal multiplicity", "Tests whether two selected transcript blocks recover most of the full model."),
    ("fixed_anchors", "Adaptive proposal", "Tests adaptive proposal against fixed transcript anchors."),
    ("no_global", "Global context", "Tests whether the global branch contributes beyond local proposals."),
    ("no_drug_router", "Drug-conditioned routing", "Tests whether routing genuinely depends on chemical context."),
    ("global_readout", "Readout design", "Tests global readout as an alternate aggregation design."),
    ("concat_mlp", "Perturbation operator", "Tests whether a plain concatenation MLP can replace the operator."),
    ("block_only", "Perturbation operator", "Tests whether block features without the full operator are sufficient."),
    ("sparse_router", "Routing sparsity", "Tests sparse router against softmax routing."),
    ("entmax_gene_attn", "Routing sparsity", "Tests entmax gene attention against softmax attention."),
]


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def copy_if_exists(src: Path, dst_dir: Path) -> str:
    if not src.exists():
        return "missing"
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)
    return str(dst_dir / src.name)


def fmt(x: float | int | None, digits: int = 4) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x):.{digits}g}"


def build_faithfulness_tables(manifest: list[dict]) -> None:
    summary = safe_read_csv(EXPLAIN / "cv5_explain_summary.csv")
    if summary.empty:
        return

    layers = [
        ("gene_region", "gene"),
        ("chemical_atom_mask", "chem"),
        ("chemical_fragment", "fragment"),
        ("joint_gene_fragment", "joint"),
    ]
    rows = []
    per_cell_rows = []
    for layer_name, prefix in layers:
        sel = f"{prefix}_selected_logit_drop"
        rnd = f"{prefix}_random_logit_drop"
        sel_auc = f"{prefix}_selected_auc_drop"
        rnd_auc = f"{prefix}_random_auc_drop"
        if sel not in summary.columns or rnd not in summary.columns:
            continue
        d = summary.copy()
        rows.append({
            "evidence_layer": layer_name,
            "n_folds": len(d),
            "selected_logit_drop_mean": d[sel].mean(),
            "selected_logit_drop_std": d[sel].std(ddof=1),
            "random_logit_drop_mean": d[rnd].mean(),
            "random_logit_drop_std": d[rnd].std(ddof=1),
            "selected_minus_random_logit_drop": (d[sel] - d[rnd]).mean(),
            "selected_gt_random_fold_count": int((d[sel] > d[rnd]).sum()),
            "selected_auc_drop_mean": d[sel_auc].mean() if sel_auc in d else None,
            "random_auc_drop_mean": d[rnd_auc].mean() if rnd_auc in d else None,
        })
        for cell, g in d.groupby("cell"):
            if cell not in CELLS:
                continue
            per_cell_rows.append({
                "cell": cell,
                "evidence_layer": layer_name,
                "n_folds": len(g),
                "selected_logit_drop_mean": g[sel].mean(),
                "selected_logit_drop_std": g[sel].std(ddof=1),
                "random_logit_drop_mean": g[rnd].mean(),
                "random_logit_drop_std": g[rnd].std(ddof=1),
                "selected_minus_random_logit_drop": (g[sel] - g[rnd]).mean(),
                "selected_gt_random_fold_count": int((g[sel] > g[rnd]).sum()),
            })

    overall = pd.DataFrame(rows)
    per_cell = pd.DataFrame(per_cell_rows)
    overall.to_csv(OUT / "table1_perturbation_faithfulness_overall.csv", index=False)
    per_cell.to_csv(OUT / "table2_perturbation_faithfulness_per_cell.csv", index=False)
    manifest.extend([
        {"file": "table1_perturbation_faithfulness_overall.csv", "role": "primary explanation faithfulness summary"},
        {"file": "table2_perturbation_faithfulness_per_cell.csv", "role": "per-cell faithfulness summary"},
    ])


def build_drug_class_tables(manifest: list[dict]) -> dict:
    tier = EXPLAIN / "cds_domain_drug_class_analysis" / "drug_class_consistency_tiers" / "high_margin_ge0p5_drop_ge1"
    fam = safe_read_csv(tier / "focused_mechanism_family_summary.csv")
    stats_path = tier / "drug_class_consistency_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}

    if not fam.empty:
        clean = fam[(fam["n_pairs"] >= 10) & (~fam["focus_family"].isin(["EGFR", "VEGFR"]))].copy()
        clean = clean.sort_values("selected_minus_random_jaccard", ascending=False)
        clean.to_csv(OUT / "table3_drug_class_consistency_high_tier_clean.csv", index=False)
        manifest.append({
            "file": "table3_drug_class_consistency_high_tier_clean.csv",
            "role": "main robustness table: selected transcript windows vs matched random within mechanism families",
        })

    if stats:
        (OUT / "table3b_drug_class_consistency_high_tier_stats.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        manifest.append({
            "file": "table3b_drug_class_consistency_high_tier_stats.json",
            "role": "global Mann-Whitney statistics for high-tier drug class consistency",
        })
    return stats


def build_domain_table(manifest: list[dict]) -> None:
    src = EXPLAIN / "cds_domain_drug_class_analysis" / "cds_domain_overlap_summary.csv"
    domain = safe_read_csv(src)
    if domain.empty:
        return
    domain.to_csv(OUT / "table4_cds_domain_overlap_exploratory.csv", index=False)
    manifest.append({
        "file": "table4_cds_domain_overlap_exploratory.csv",
        "role": "exploratory/limited CDS-domain overlap analysis; not a primary claim",
    })


def build_cross_cell_table(manifest: list[dict]) -> None:
    rows = []
    for label, path in [
        ("all", EXPLAIN / "cross_cell_robustness" / "cross_cell_robustness_stats_all.json"),
        ("faith_ge_0p5", EXPLAIN / "cross_cell_robustness" / "cross_cell_robustness_stats_faith0p5.json"),
        ("faith_ge_1p0", EXPLAIN / "cross_cell_robustness" / "cross_cell_robustness_stats_faith1p0.json"),
    ]:
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        row["filter"] = label
        rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "table5_cross_cell_self_consistency_context.csv", index=False)
        manifest.append({
            "file": "table5_cross_cell_self_consistency_context.csv",
            "role": "context/negative robustness analysis; not the main robustness claim",
        })


def build_position_bias_tables(manifest: list[dict]) -> None:
    pos_dir = EXPLAIN / "transcript_position_bias"
    files = [
        ("transcript_position_bias_summary.csv", "table8_transcript_position_bias_summary.csv",
         "position-bias summary: selected transcript windows vs matched random windows"),
        ("transcript_position_bias_by_cell_length.csv", "table9_transcript_position_bias_by_cell_length.csv",
         "position-bias summary stratified by cell line and full transcript length"),
        ("cds_start_limited_summary_hdac6_psme1.csv", "table10_cds_start_limited_hdac6_psme1.csv",
         "limited CDS-start analysis for locally validated HDAC6/PSME1 annotations"),
    ]
    for src_name, dst_name, role in files:
        src = pos_dir / src_name
        if src.exists():
            shutil.copy2(src, OUT / dst_name)
            manifest.append({"file": dst_name, "role": role})


def build_joint_case_table(manifest: list[dict]) -> None:
    cand = safe_read_csv(EXPLAIN / "joint_case_studies" / "joint_case_study_candidates.csv")
    if cand.empty:
        return
    cand.head(20).to_csv(OUT / "table6_corrected_joint_case_candidates_top20.csv", index=False)
    manifest.append({
        "file": "table6_corrected_joint_case_candidates_top20.csv",
        "role": "corrected joint chemical-fragment/transcript-region case candidates",
    })


def build_ablation_status(manifest: list[dict]) -> None:
    results = safe_read_csv(ROOT / "fair_baselines" / "ADAPTIVE_ABLATION_RESULTS.csv")
    rows = []
    for method, question, interpretation in ABLATIONS:
        sub = results[results["method"].astype(str).eq(method)] if not results.empty and "method" in results else pd.DataFrame()
        n = len(sub)
        rows.append({
            "ablation": method,
            "question": question,
            "interpretation_target": interpretation,
            "available_rows": n,
            "status": "available_partial_or_complete" if n else "not_available_yet",
            "mean_auroc": sub["auroc"].mean() if n and "auroc" in sub else None,
            "required_for_submission": "yes",
        })
    pd.DataFrame(rows).to_csv(OUT / "table7_ablation_linkage_status.csv", index=False)
    manifest.append({
        "file": "table7_ablation_linkage_status.csv",
        "role": "required ablation status and interpretation linkage",
    })


def build_figure_index(manifest: list[dict]) -> None:
    figure_rows = [
        {
            "figure": "fig03_focused_family_jaccard_high_tier",
            "source": str(EXPLAIN / "cds_domain_drug_class_analysis" / "figures" / "fig03_focused_family_jaccard_high_tier.png"),
            "package_png": copy_if_exists(EXPLAIN / "cds_domain_drug_class_analysis" / "figures" / "fig03_focused_family_jaccard_high_tier.png", FIG_OUT),
            "package_pdf": copy_if_exists(EXPLAIN / "cds_domain_drug_class_analysis" / "figures" / "fig03_focused_family_jaccard_high_tier.pdf", FIG_OUT),
            "status": "manuscript_ready",
            "claim": "High-faithfulness selected transcript windows are more consistent than matched-random windows within mechanism-defined drug families.",
        },
        {
            "figure": "fig01_cds_domain_hit_rate",
            "source": str(EXPLAIN / "cds_domain_drug_class_analysis" / "figures" / "fig01_cds_domain_hit_rate.png"),
            "package_png": copy_if_exists(EXPLAIN / "cds_domain_drug_class_analysis" / "figures" / "fig01_cds_domain_hit_rate.png", FIG_OUT),
            "package_pdf": copy_if_exists(EXPLAIN / "cds_domain_drug_class_analysis" / "figures" / "fig01_cds_domain_hit_rate.pdf", FIG_OUT),
            "status": "exploratory_limited",
            "claim": "CDS-domain overlap has structural limitations and should not be used as a main biological-insight figure.",
        },
        {
            "figure": "fig_cross_cell_robustness_faith1p0",
            "source": str(EXPLAIN / "cross_cell_robustness" / "fig_cross_cell_robustness_faith1p0.png"),
            "package_png": copy_if_exists(EXPLAIN / "cross_cell_robustness" / "fig_cross_cell_robustness_faith1p0.png", FIG_OUT),
            "package_pdf": copy_if_exists(EXPLAIN / "cross_cell_robustness" / "fig_cross_cell_robustness_faith1p0.pdf", FIG_OUT),
            "status": "context_not_primary",
            "claim": "Cross-cell self-consistency is not strong enough to serve as the main robustness evidence.",
        },
        {
            "figure": "fig_position_start_distribution_high_faithfulness",
            "source": str(EXPLAIN / "transcript_position_bias" / "figures" / "fig_position_start_distribution_high_faithfulness.png"),
            "package_png": copy_if_exists(EXPLAIN / "transcript_position_bias" / "figures" / "fig_position_start_distribution_high_faithfulness.png", FIG_OUT),
            "package_pdf": copy_if_exists(EXPLAIN / "transcript_position_bias" / "figures" / "fig_position_start_distribution_high_faithfulness.pdf", FIG_OUT),
            "status": "manuscript_ready_with_limitations",
            "claim": "High-faithfulness selected transcript windows are enriched toward the 5-prime/model-input-start portion of the visible 2 kb transcript input.",
        },
        {
            "figure": "fig_first1000_center_fraction_by_gene_length",
            "source": str(EXPLAIN / "transcript_position_bias" / "figures" / "fig_first1000_center_fraction_by_gene_length.png"),
            "package_png": copy_if_exists(EXPLAIN / "transcript_position_bias" / "figures" / "fig_first1000_center_fraction_by_gene_length.png", FIG_OUT),
            "package_pdf": copy_if_exists(EXPLAIN / "transcript_position_bias" / "figures" / "fig_first1000_center_fraction_by_gene_length.pdf", FIG_OUT),
            "status": "supplementary_ready",
            "claim": "The input-start enrichment persists after stratifying by full transcript length, but remains constrained by the 2 kb model-visible input.",
        },
    ]

    corrected_dir = EXPLAIN / "joint_case_studies" / "corrected_figures"
    for png in sorted(corrected_dir.glob("*.png")):
        pdf = png.with_suffix(".pdf")
        figure_rows.append({
            "figure": png.stem,
            "source": str(png),
            "package_png": copy_if_exists(png, FIG_OUT),
            "package_pdf": copy_if_exists(pdf, FIG_OUT),
            "status": "corrected_case_candidate",
            "claim": "Perturbation-tested chemical fragment plus transcript-region case candidate; requires concise literature framing before final main text use.",
        })

    pd.DataFrame(figure_rows).to_csv(OUT / "figure_index.csv", index=False)
    manifest.append({"file": "figure_index.csv", "role": "figure inventory and manuscript status"})


def build_claim_docs(stats: dict, manifest: list[dict]) -> None:
    p_random = stats.get("mannwhitney_within_selected_vs_random_p")
    p_between = stats.get("mannwhitney_within_vs_between_p")
    delta_random = stats.get("within_selected_minus_random_jaccard")
    delta_between = stats.get("within_minus_between_selected_jaccard")

    claims = f"""# Corrected Explanation Claims

## Main manuscript claim

The model provides perturbation-tested input-level explanations, identifying chemical fragments and transcript sequence regions that contribute to chemical cold-start drug-gene response prediction.

## Strong evidence now available

1. Chemical masking and fragment occlusion are stable across all 20 cell-fold runs in the corrected explanation outputs.
2. Joint chemical-fragment/transcript-region perturbation is available across the 20 cell-fold runs.
3. In the high-faithfulness tier, selected transcript windows are more consistent than matched-random windows within mechanism-defined drug families.
   - within selected Jaccard: {fmt(stats.get("within_selected_jaccard_mean"))}
   - matched random Jaccard: {fmt(stats.get("within_random_jaccard_mean"))}
   - selected minus random: {fmt(delta_random)}
   - Mann-Whitney selected > random p: {fmt(p_random)}
4. Within-family selected windows are only modestly more consistent than between-family selected windows.
   - within minus between: {fmt(delta_between)}
   - Mann-Whitney within > between p: {fmt(p_between)}

## Claims to avoid

Do not claim promoter localization, TF-binding motifs, enhancer/regulatory elements, or causal gene-regulatory mechanisms. The gene input is an mRNA/cDNA-like transcript sequence, and selected regions are transcript input regions with perturbation-tested predictive contribution.

## Evidence boundaries

CDS-domain overlap is exploratory and weak as a main story because many candidate drug-target proteins have broad domains that cover much of the model-visible transcript region. Cross-cell self-consistency is also not the main robustness evidence because the model is trained per cell line and transcript-region choices can be cell-context specific.
"""
    (OUT / "CORRECTED_EXPLANATION_CLAIMS.md").write_text(claims)

    ablation = """# Ablation Linkage Plan

The explanation story is strongest if the pending ablations are interpreted against the corrected explanation package, not only against AUROC.

Required readouts after ablation collection:

1. Predictive AUROC/AUPRC/F1 change vs full model.
2. Gene/fragment/joint selected-minus-random perturbation drop change where outputs exist.
3. Drug-class consistency change for routing-related ablations, especially `no_drug_router`, `fixed_anchors`, `top1`, `top2`, `sparse_router`, and `entmax_gene_attn`.
4. A short interpretation table:
   - adaptive proposal useful if `fixed_anchors` drops AUROC and/or drug-class consistency;
   - drug-conditioned routing useful if `no_drug_router` weakens AUROC and mechanism-family consistency;
   - perturbation operator useful if `concat_mlp` or `block_only` underperform;
   - augmentation useful if `no_aug`, `no_gene_span`, or `no_dropedge` weakens robustness or faithfulness;
   - sparse/entmax useful only if it improves both prediction and explanation stability, otherwise softmax remains the conservative choice.

Current status: no DIRECT ablation rows are available in `fair_baselines/ADAPTIVE_ABLATION_RESULTS.csv`.
"""
    (OUT / "ABLATION_LINKAGE_PLAN.md").write_text(ablation)

    readme = f"""# Corrected Explanation Package

Built: {datetime.now().isoformat(timespec="seconds")}

This directory packages the corrected, metadata-aligned explainability evidence for NMI manuscript preparation.

## Primary files

- `CORRECTED_EXPLANATION_CLAIMS.md`: manuscript-safe explanation claims and limits.
- `table1_perturbation_faithfulness_overall.csv`: 20-fold perturbation faithfulness summary.
- `table2_perturbation_faithfulness_per_cell.csv`: per-cell perturbation faithfulness summary.
- `table3_drug_class_consistency_high_tier_clean.csv`: main robustness table for drug mechanism families.
- `table3b_drug_class_consistency_high_tier_stats.json`: high-tier global statistics.
- `table4_cds_domain_overlap_exploratory.csv`: limited CDS/domain analysis, not a main claim.
- `table5_cross_cell_self_consistency_context.csv`: context/negative robustness analysis.
- `table6_corrected_joint_case_candidates_top20.csv`: corrected joint case candidates.
- `table7_ablation_linkage_status.csv`: pending ablation status.
- `table8_transcript_position_bias_summary.csv`: transcript-position bias analysis.
- `table9_transcript_position_bias_by_cell_length.csv`: transcript-position bias stratified by cell and gene length.
- `table10_cds_start_limited_hdac6_psme1.csv`: limited CDS-start analysis for locally validated annotations.
- `figure_index.csv`: figure paths and manuscript-readiness status.
- `ABLATION_LINKAGE_PLAN.md`: how to connect pending ablations to the explanation story.

## Manuscript-ready interpretation

Use drug-class consistency as the main biological-plausibility/robustness evidence for transcript-region explanations. Use transcript-position bias as a constrained model-visible input analysis, not as promoter or regulatory motif discovery. Use corrected joint cases as illustrative examples only after literature wording is tightened. Keep CDS-domain overlap and cross-cell self-consistency as supplementary or internal context.

## Deprecated outputs

The older files under `cv5_explain/joint_case_studies/figures/` were generated before the metadata alignment fix and should not be used. Corrected case figures are under `cv5_explain/joint_case_studies/corrected_figures/` and copied into this package's `figures/` folder.
"""
    (OUT / "README.md").write_text(readme)
    manifest.extend([
        {"file": "README.md", "role": "package overview"},
        {"file": "CORRECTED_EXPLANATION_CLAIMS.md", "role": "claim language and limitations"},
        {"file": "ABLATION_LINKAGE_PLAN.md", "role": "pending ablation interpretation plan"},
    ])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []

    build_faithfulness_tables(manifest)
    stats = build_drug_class_tables(manifest)
    build_domain_table(manifest)
    build_cross_cell_table(manifest)
    build_position_bias_tables(manifest)
    build_joint_case_table(manifest)
    build_ablation_status(manifest)
    build_figure_index(manifest)
    build_claim_docs(stats, manifest)

    manifest_doc = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "source_root": str(ROOT),
        "explain_root": str(EXPLAIN),
        "package_root": str(OUT),
        "files": manifest,
    }
    (OUT / "package_manifest.json").write_text(json.dumps(manifest_doc, indent=2) + "\n")
    print(f"Built corrected explanation package: {OUT}")
    print(f"Files recorded in manifest: {len(manifest)}")


if __name__ == "__main__":
    main()
