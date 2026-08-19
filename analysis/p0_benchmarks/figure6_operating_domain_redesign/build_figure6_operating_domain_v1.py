#!/usr/bin/env python3
"""Build Figure 6 operating-domain audit tables and a draft figure.

This is a source-aware external audit figure, not an external-validation
success figure. It intentionally shows the low naive external metrics together
with label-space agreement diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
REBOOT = ROOT / "figure6_external_validation_reboot"
DATASET_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline/outputs/datasets_classification_test_recommended")
CELLS = ["A375", "A549", "HT29", "MCF7"]


def read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def save_csv(df: pd.DataFrame, name: str) -> Path:
    path = THIS_DIR / name
    df.to_csv(path, index=False)
    return path


def build_reference_label_space_summary() -> pd.DataFrame:
    rows = []
    for cell in CELLS:
        sampling = read_json(DATASET_ROOT / cell / "sampling_info.json")
        label_stats = read_json(DATASET_ROOT / cell / "label_stats.json")
        rows.append(
            {
                "cell": cell,
                "selected_rows": sampling["final_samples"],
                "selected_compounds": sampling["n_compounds"],
                "selected_genes": sampling["n_genes"],
                "n_up": sampling["n_up"],
                "n_down": sampling["n_down"],
                "up_ratio": label_stats["up_ratio"],
                "source_total_rows": sampling["original_samples"],
                "source_significant_rows": sampling["significant_samples"],
                "z_threshold": sampling["config"]["zscore_threshold"],
                "time_h": 24,
                "assay": "CMap2020 L1000",
                "label_definition": "z > 2 up; z < -2 down",
            }
        )
    return pd.DataFrame(rows)


def build_runner_sanity_summary() -> pd.DataFrame:
    path = REBOOT / "v2_runs" / "internal_mcf7_fold0_val_runner_sanity_v1_summary.json"
    summary = read_json(path)
    metrics = summary["metrics_by_tier"]["all"]
    return pd.DataFrame(
        [
            {
                "test_name": "Internal MCF7 fold0 validation via external runner",
                "cell": summary["cell"],
                "n": metrics["n"],
                "accuracy": metrics["accuracy"],
                "auc": metrics["auc"],
                "auprc": metrics["auprc"],
                "mean_confidence": metrics["mean_confidence"],
                "checkpoint_folds": ",".join(map(str, summary["folds"])),
                "interpretation": "runner recovers in-domain CMap2020 24h performance",
            }
        ]
    )


def build_source_eligibility_matrix(source_audit: pd.DataFrame, trial: pd.DataFrame) -> pd.DataFrame:
    inv = pd.read_csv(REBOOT / "figure6_l1000_like_source_inventory_v1.csv")
    rows = []

    # Main source classes for the figure.
    rows.append(
        {
            "source_group": "Reference",
            "source_id": "CMap2020 24h training label source",
            "same_cell": 1,
            "same_assay": 1,
            "same_time": 1,
            "same_release": 1,
            "feature_space_978": 1,
            "strong_label_available": 1,
            "structure_verified": 1,
            "source_vs_reference_agreement": np.nan,
            "benchmark_eligible": 0,
            "recommended_role": "reference label-space only",
        }
    )

    sixh = inv[(inv["source_family"] == "CMap2020_current_non24h_time_shift") & (inv["time_h"] == 6.0)]
    rows.append(
        {
            "source_group": "Same-assay time shift",
            "source_id": "CMap2020 6h random1k",
            "same_cell": 1,
            "same_assay": 1,
            "same_time": 0,
            "same_release": 1,
            "feature_space_978": 1,
            "strong_label_available": 1,
            "structure_verified": 1,
            "source_vs_reference_agreement": np.nan,
            "benchmark_eligible": 0,
            "recommended_role": f"time-shift audit; {int(sixh['n_signatures'].sum()):,} 6h signatures inventoried",
        }
    )

    phase = trial[trial["source"].str.contains("Phase1", na=False)]
    rows.append(
        {
            "source_group": "Same-assay legacy release",
            "source_id": "Phase I MCF7 24h decontaminated random1k",
            "same_cell": 1,
            "same_assay": 1,
            "same_time": 1,
            "same_release": 0,
            "feature_space_978": 1,
            "strong_label_available": 1,
            "structure_verified": 1,
            "source_vs_reference_agreement": 0.485,
            "benchmark_eligible": 0,
            "recommended_role": f"release-drift audit; n={int(phase['n'].iloc[0]) if len(phase) else 1000}",
        }
    )

    external_all = source_audit[source_audit["audit_layer"] == "external_predictable_all"].copy()
    for _, row in external_all.iterrows():
        strong = bool(row.get("n_fdr_0_05_abs_logfc_0_5", 0) > 0)
        rows.append(
            {
                "source_group": "Cross-platform expression",
                "source_id": row["source_id"],
                "same_cell": 1,
                "same_assay": 0,
                "same_time": 0,
                "same_release": 0,
                "feature_space_978": 1 if row["n_genes"] >= 900 else 0.5,
                "strong_label_available": 1 if strong else 0,
                "structure_verified": 0.5,
                "source_vs_reference_agreement": np.nan,
                "benchmark_eligible": 0,
                "recommended_role": "label-space audit, not benchmark",
            }
        )

    rows.append(
        {
            "source_group": "Literature relation",
            "source_id": "CTD/PubMed chemical-gene evidence",
            "same_cell": 0,
            "same_assay": 0,
            "same_time": 0,
            "same_release": 0,
            "feature_space_978": 0.5,
            "strong_label_available": 0,
            "structure_verified": 0.5,
            "source_vs_reference_agreement": np.nan,
            "benchmark_eligible": 0,
            "recommended_role": "case evidence or SI only",
        }
    )
    return pd.DataFrame(rows)


def build_label_space_agreement_summary(source_audit: pd.DataFrame) -> pd.DataFrame:
    rows = []

    overlap = source_audit[source_audit["audit_layer"] == "external_vs_internal_l1000_overlap"].copy()
    for _, row in overlap.iterrows():
        rows.append(
            {
                "source_id": row["source_id"],
                "source_class": "cross-platform expression",
                "cell": row["cell"],
                "n_overlap": row["n_overlap_ext_internal"],
                "source_vs_reference_agreement": row["external_vs_internal_l1000_agreement"],
                "direct_vs_reference_agreement": row["direct_vs_internal_l1000_agreement"],
                "median_abs_source_effect": row["median_abs_logFC"],
                "median_abs_reference_effect": row["median_abs_internal_z"],
                "interpretation": "external logFC direction is weakly aligned with CMap2020 24h labels",
            }
        )

    sixh = pd.read_csv(REBOOT / "figure6_l1000_like_6h_random1k_vs_full24h_diagnostic_v1.csv")
    rows.append(
        {
            "source_id": "CMap2020 6h random1k mean",
            "source_class": "same-assay time shift",
            "cell": "A375/A549/HT29/MCF7",
            "n_overlap": sixh["overlap_full24h_n"].sum(),
            "source_vs_reference_agreement": sixh["sixh_vs_full24h_sign_agreement_all"].mean(),
            "direct_vs_reference_agreement": sixh["direct_vs_full24h_sign_agreement_all"].mean(),
            "median_abs_source_effect": sixh["median_abs_6h_z"].median(),
            "median_abs_reference_effect": sixh["median_abs_24h_z_all"].median(),
            "interpretation": "6h labels drift from current 24h reference labels",
        }
    )

    rows.append(
        {
            "source_id": "CMap2020 6h random1k strong-24h subset mean",
            "source_class": "same-assay time shift",
            "cell": "A375/A549/HT29/MCF7",
            "n_overlap": sixh["strong24h_n"].sum(),
            "source_vs_reference_agreement": sixh["sixh_vs_full24h_sign_agreement_strong24h"].mean(),
            "direct_vs_reference_agreement": sixh["direct_vs_full24h_sign_agreement_strong24h"].mean(),
            "median_abs_source_effect": sixh["median_abs_6h_z"].median(),
            "median_abs_reference_effect": sixh["median_abs_24h_z_strong"].median(),
            "interpretation": "DIRECT remains closer to strong 24h labels than 6h labels do",
        }
    )

    # Values documented in FIGURE6_L1000_LIKE_TRIAL_RESULTS_V1_CN.md.
    rows.append(
        {
            "source_id": "Phase I MCF7 24h decontaminated random1k",
            "source_class": "same-assay legacy release",
            "cell": "MCF7",
            "n_overlap": 1000,
            "source_vs_reference_agreement": 0.485,
            "direct_vs_reference_agreement": 0.653,
            "median_abs_source_effect": 2.783,
            "median_abs_reference_effect": 0.287,
            "interpretation": "legacy strong labels are mostly not strong in current CMap2020 24h",
        }
    )
    return pd.DataFrame(rows)


def build_naive_external_performance_summary(source_audit: pd.DataFrame, trial: pd.DataFrame) -> pd.DataFrame:
    rows = []

    external_all = source_audit[source_audit["audit_layer"] == "external_predictable_all"].copy()
    for _, row in external_all.iterrows():
        rows.append(
            {
                "source_id": row["source_id"],
                "source_class": "cross-platform expression",
                "cell": row["cell"],
                "n": row["n_events"],
                "n_up": row["n_up"],
                "n_down": row["n_down"],
                "auc": row["direct_vs_external_auc"],
                "accuracy": row["direct_vs_external_accuracy_at_0_5"],
                "balanced_accuracy": row["direct_vs_external_balanced_accuracy_at_0_5"],
                "mean_confidence": row["median_confidence"],
                "benchmark_eligible": 0,
                "interpretation": "naive external metric; source compatibility not established",
            }
        )

    for _, row in trial.iterrows():
        source_class = "same-assay time shift" if "6h" in row["source"] else "same-assay legacy release"
        rows.append(
            {
                "source_id": f"{row['source']} {row['cell']}",
                "source_class": source_class,
                "cell": row["cell"],
                "n": row["n"],
                "n_up": row["n_up"],
                "n_down": row["n_down"],
                "auc": row["auc"],
                "accuracy": row["accuracy"],
                "balanced_accuracy": np.nan,
                "mean_confidence": row["mean_confidence"],
                "benchmark_eligible": 0,
                "interpretation": "L1000-like stress test, not current 24h benchmark",
            }
        )
    return pd.DataFrame(rows)


def build_selective_precision_summary() -> pd.DataFrame:
    support = pd.read_csv(REBOOT / "figure6_reboot_support_decision_v1.csv")
    bpde_tiers = pd.read_csv(REBOOT / "figure6_reboot_v2_bpde_a549_metric_tiers.csv")

    rows = []
    for _, row in bpde_tiers.iterrows():
        rows.append(
            {
                "route": f"BPDE/A549 {row['tier']}",
                "n": row["n"],
                "n_up": row["n_up"],
                "n_down": row["n_down"],
                "accuracy": row["accuracy"],
                "auc": row["auc"],
                "role": "label-strength sensitivity",
                "caveat": "single source; not broad external benchmark",
            }
        )

    main = support[support["route"].str.contains("clean-label high-confidence", na=False)]
    if len(main):
        rows.append(
            {
                "route": "BPDE/A549 clean-label high-confidence precision panel",
                "n": 18,
                "n_up": 2,
                "n_down": 16,
                "accuracy": 15 / 18,
                "auc": 0.906,
                "role": "selective precision audit",
                "caveat": str(main["caveat"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def draw_figure(
    reference: pd.DataFrame,
    sanity: pd.DataFrame,
    eligibility: pd.DataFrame,
    agreement: pd.DataFrame,
    naive: pd.DataFrame,
    selective: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.85)
    fig = plt.figure(figsize=(14, 12), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.25, 1.25])

    # A. Reference label space.
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(reference))
    ax.barh(y, reference["n_down"], color="#4E79A7", label="down")
    ax.barh(y, reference["n_up"], left=reference["n_down"], color="#B74A2A", label="up")
    ax.set_yticks(y)
    ax.set_yticklabels(reference["cell"])
    ax.set_xlabel("CMap2020 24h strong-response rows")
    ax.set_title("A  Reference label-space: 24h L1000, |z| > 2")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.invert_yaxis()

    # B. Runner sanity.
    ax = fig.add_subplot(gs[0, 1])
    sanity_vals = sanity.iloc[0][["auc", "accuracy"]].astype(float)
    ax.bar(["AUC", "accuracy"], sanity_vals, color=["#3A9D8F", "#8E6C8A"])
    ax.axhline(0.5, color="0.35", lw=1, ls="--")
    ax.set_ylim(0, 1)
    ax.set_ylabel("metric")
    ax.set_title("B  Same runner recovers in-domain performance")
    ax.text(
        0.96,
        0.12,
        f"MCF7 fold0 validation\nn={int(sanity.iloc[0]['n']):,}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.8", alpha=0.9),
    )

    # C. Eligibility heatmap.
    ax = fig.add_subplot(gs[1, 0])
    heat_cols = [
        "same_cell",
        "same_assay",
        "same_time",
        "same_release",
        "feature_space_978",
        "strong_label_available",
        "structure_verified",
        "benchmark_eligible",
    ]
    class_rows = eligibility.drop_duplicates("source_group", keep="first").set_index("source_group")
    sns.heatmap(
        class_rows[heat_cols].astype(float),
        ax=ax,
        cmap=sns.color_palette(["#D9D9D9", "#F2C879", "#3A9D8F"], as_cmap=True),
        vmin=0,
        vmax=1,
        cbar=False,
        linewidths=0.8,
        linecolor="white",
        annot=True,
        fmt=".1g",
    )
    ax.set_title("C  Source eligibility map")
    ax.set_xlabel("")
    ax.set_ylabel("")

    # D. Label-space agreement.
    ax = fig.add_subplot(gs[1, 1])
    agree_plot = agreement.copy()
    agree_plot["label"] = agree_plot["source_id"].replace(
        {
            "GSE25412_MCF7_RESVERATROL": "GSE25412\nresveratrol",
            "GSE310291_MCF7_ER_PERTURBATION": "GSE310291\nER perturb.",
            "GSE91395_GSE26917_MCF7_MORE_EXACT_CELL": "GSE91395/26917",
            "CMap2020 6h random1k mean": "CMap2020\n6h mean",
            "CMap2020 6h random1k strong-24h subset mean": "6h strong-24h\nsubset",
            "Phase I MCF7 24h decontaminated random1k": "Phase I\nMCF7 24h",
        }
    )
    x = np.arange(len(agree_plot))
    w = 0.36
    ax.bar(x - w / 2, agree_plot["source_vs_reference_agreement"], width=w, color="#9E9E9E", label="source vs 24h reference")
    ax.bar(x + w / 2, agree_plot["direct_vs_reference_agreement"], width=w, color="#B74A2A", label="DIRECT vs 24h reference")
    ax.axhline(0.5, color="0.25", lw=1, ls="--")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(agree_plot["label"], rotation=35, ha="right")
    ax.set_ylabel("direction agreement")
    ax.set_title("D  Label-space agreement before external metrics")
    ax.legend(frameon=False, fontsize=8)

    # E. Naive external AUC.
    ax = fig.add_subplot(gs[2, 0])
    naive_plot = naive.copy()
    short_map = {
        "GSE146982_A549_metformin": "GSE146982 A549 metformin",
        "GSE235681_A549_BPDE": "GSE235681 A549 BPDE",
        "GSE25412_MCF7_RESVERATROL": "GSE25412 MCF7 resveratrol",
        "GSE2584_MCF7_5FU": "GSE2584 MCF7 5-FU",
        "GSE310291_MCF7_ER_PERTURBATION": "GSE310291 MCF7 ER",
        "GSE9008_A549_Resveratrol": "GSE9008 A549 resveratrol",
        "GSE91395_GSE26917_MCF7_MORE_EXACT_CELL": "GSE91395/26917 MCF7",
        "additional_recovered_geo_mcf7": "additional GEO MCF7",
        "CMap2020_6h_random1k A375": "CMap2020 6h A375",
        "CMap2020_6h_random1k A549": "CMap2020 6h A549",
        "CMap2020_6h_random1k HT29": "CMap2020 6h HT29",
        "CMap2020_6h_random1k MCF7": "CMap2020 6h MCF7",
        "Phase1_MCF7_24h_decontam_random1k MCF7": "Phase I MCF7 24h",
    }
    naive_plot["short"] = naive_plot["source_id"].map(short_map).fillna(naive_plot["source_id"])
    naive_plot = naive_plot.sort_values(["source_class", "auc"])
    colors = {
        "cross-platform expression": "#4E79A7",
        "same-assay time shift": "#8E6C8A",
        "same-assay legacy release": "#3A9D8F",
    }
    y = np.arange(len(naive_plot))
    ax.scatter(naive_plot["auc"], y, s=50, c=[colors.get(c, "0.5") for c in naive_plot["source_class"]])
    ax.axvline(0.5, color="0.25", lw=1, ls="--")
    ax.set_xlim(0.42, 0.56)
    ax.set_yticks(y)
    ax.set_yticklabels(naive_plot["short"], fontsize=7)
    ax.set_xlabel("naive external AUC")
    ax.set_title("E  Naive external AUC is not benchmark-ready")

    # F. Operating domain and selective precision.
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    main_sel = selective[selective["route"].str.contains("clean-label high-confidence", na=False)]
    if len(main_sel):
        sel = main_sel.iloc[0]
        selective_text = f"Selective audit: {int(sel['n'] * sel['accuracy'])}/{int(sel['n'])} correct, AUC={sel['auc']:.3f}\nBPDE/A549; down-heavy {int(sel['n_up'])} up / {int(sel['n_down'])} down"
    else:
        selective_text = "Selective audit: BPDE/A549 high-confidence tier"

    domain_lines = [
        ("In-domain benchmark", "CMap2020 24h L1000 chemical-cold folds", "#B74A2A"),
        ("Stress-test/audit", "CMap2020 6h and Phase I release drift", "#8E6C8A"),
        ("Cross-platform audit", "GEO/RNA-seq/microarray label-space mismatch", "#4E79A7"),
        ("Case evidence", "CTD/PubMed and manually reviewed examples", "#7F7F7F"),
    ]
    y0 = 0.9
    for i, (head, body, color) in enumerate(domain_lines):
        yy = y0 - i * 0.16
        ax.add_patch(plt.Rectangle((0.02, yy - 0.05), 0.035, 0.035, color=color, transform=ax.transAxes, clip_on=False))
        ax.text(0.08, yy, head, transform=ax.transAxes, weight="bold", va="center")
        ax.text(0.08, yy - 0.055, body, transform=ax.transAxes, va="center", fontsize=9)
    ax.text(
        0.02,
        0.08,
        selective_text + "\nNot broad external validation.",
        transform=ax.transAxes,
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F7F7F7", edgecolor="0.75"),
    )
    ax.set_title("F  Operating-domain interpretation")

    fig.suptitle("Figure 6 v1. Source-aware external audits define the operating domain of DIRECT", fontsize=15, weight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(THIS_DIR / f"figure6_operating_domain_v1.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(paths: dict[str, Path]) -> None:
    report = THIS_DIR / "FIGURE6_OPERATING_DOMAIN_V1_REPORT_CN.md"
    report.write_text(
        "\n".join(
            [
                "# Figure 6 operating-domain v1 report",
                "",
                "## Generated outputs",
                "",
                *[f"- `{name}`: `{path.name}`" for name, path in paths.items()],
                "",
                "## Main interpretation",
                "",
                "This v1 figure reframes Figure 6 as a source-aware external audit rather than a broad external-validation success figure.",
                "It shows that the same inference runner recovers in-domain CMap2020 24h performance, while naive external sources and L1000-like stress tests are not benchmark-compatible without label-space auditing.",
                "",
                "## Claim boundary",
                "",
                "Use: source-aware audit, operating-domain boundary, selective high-confidence precision audit.",
                "",
                "Do not use: unbiased external validation, broad external accuracy success, CTD/GEO accuracy benchmark.",
                "",
                "## Next step",
                "",
                "Run DESeq2/edgeR for GSE235681 BPDE/A549 when an R/Bioconductor environment is available, then regenerate the BPDE selective-audit rows.",
                "",
            ]
        )
        + "\n"
    )
    paths["report"] = report


def main() -> None:
    source_audit = pd.read_csv(REBOOT / "figure6_source_level_label_space_audit_v1.csv")
    trial = pd.read_csv(REBOOT / "figure6_l1000_like_trial_metrics_v1.csv")

    reference = build_reference_label_space_summary()
    sanity = build_runner_sanity_summary()
    eligibility = build_source_eligibility_matrix(source_audit, trial)
    agreement = build_label_space_agreement_summary(source_audit)
    naive = build_naive_external_performance_summary(source_audit, trial)
    selective = build_selective_precision_summary()

    paths = {
        "reference_label_space": save_csv(reference, "figure6_reference_label_space_summary.csv"),
        "runner_sanity": save_csv(sanity, "figure6_runner_sanity_summary.csv"),
        "source_eligibility": save_csv(eligibility, "figure6_source_eligibility_matrix.csv"),
        "label_space_agreement": save_csv(agreement, "figure6_label_space_agreement_summary.csv"),
        "naive_external_performance": save_csv(naive, "figure6_naive_external_performance_summary.csv"),
        "selective_precision": save_csv(selective, "figure6_selective_precision_summary.csv"),
    }
    draw_figure(reference, sanity, eligibility, agreement, naive, selective)
    paths["figure_png"] = THIS_DIR / "figure6_operating_domain_v1.png"
    paths["figure_pdf"] = THIS_DIR / "figure6_operating_domain_v1.pdf"
    write_report(paths)
    print("Generated:")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
