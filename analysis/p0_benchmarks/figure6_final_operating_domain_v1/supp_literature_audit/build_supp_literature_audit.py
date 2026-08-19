#!/usr/bin/env python3
"""Build supplementary literature/expression support audit assets.

This script writes only inside its own directory. It treats the evidence as a
support audit for operating-domain context, not as an independent benchmark.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib-codex")
os.environ.setdefault("XDG_CACHE_HOME", "/home/data/jiangyun/tmp/xdg-cache-codex")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
SCREEN_DIR = ROOT / "figure6_redesign_storyboard" / "l1000_like_literature_screen"
OLD_SUPPORT_DIR = ROOT / "figure6_external_validation"
REBOOT_DIR = ROOT / "figure6_external_validation_reboot"

TOP100_PATH = SCREEN_DIR / "l1000_like_literature_screen_v1_top100.csv"
RESERVE_PATH = SCREEN_DIR / "l1000_like_literature_screen_v1_with_reserve.csv"
ACCESSION_PATH = SCREEN_DIR / "literature_accession_queue" / "top40_exact_cell_accession_audit_v1.csv"
EXEC_MATRIX_PATH = SCREEN_DIR / "synchronous_execution" / "figure6_external_data_execution_matrix_v1.csv"
GSE91395_V2_PATH = (
    SCREEN_DIR
    / "literature_accession_queue"
    / "v2_runs"
    / "queueB_gse91395_mcf7_tsa_direct_v2_aggregates.csv"
)
GSE235681_V2_PATH = (
    REBOOT_DIR
    / "v2_runs"
    / "figure6_external_de_gse235681_a549_bpde_direct_v2_aggregates.csv"
)
GSE26917_PATH = OLD_SUPPORT_DIR / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_prediction_aggregates.csv"
CTD_PATH = OLD_SUPPORT_DIR / "figure6_full_ctd_prediction_aggregates_annotated.csv"

OUT_UNIFIED = SCRIPT_DIR / "supp_literature_unified_audit_table.csv"
OUT_FUNNEL = SCRIPT_DIR / "supp_literature_screening_funnel.csv"
OUT_COMPAT = SCRIPT_DIR / "supp_literature_compatibility_matrix.csv"
OUT_PANEL = SCRIPT_DIR / "supp_literature_selected_case_panel.csv"
OUT_SUPPORT = SCRIPT_DIR / "supp_literature_support_summary.csv"
OUT_TOP = SCRIPT_DIR / "supp_literature_top_support_cases.csv"
OUT_FIG_PNG = SCRIPT_DIR / "supp_literature_audit_figure.png"
OUT_FIG_PDF = SCRIPT_DIR / "supp_literature_audit_figure.pdf"
OUT_README = SCRIPT_DIR / "README_CN.md"


PANEL_SOURCES = {
    "GSE91395_MCF7_TSA": {
        "figure_label": "MCF7 + trichostatin A\nGSE91395",
        "source_label": "Exact expression: MCF7 + trichostatin A",
        "cell_line": "MCF7",
        "compound": "trichostatin A",
        "accession": "GSE91395",
        "pmid": "28542535",
        "quality_subset": "effect_abs_logfc",
        "role": "exact-cell transcriptomic support audit; lightweight count-table effect-size subset",
    },
    "GSE26917_MCF7_BaP": {
        "figure_label": "MCF7 + Benzo(a)pyrene\nGSE26917",
        "source_label": "Exact expression: MCF7 + Benzo(a)pyrene",
        "cell_line": "MCF7",
        "compound": "Benzo(a)pyrene",
        "accession": "GSE26917",
        "pmid": "21714911",
        "quality_subset": "effect_abs_logfc",
        "role": "exact-cell transcriptomic support audit; processed-matrix effect-size subset",
    },
    "GSE235681_A549_BPDE": {
        "figure_label": "A549 + BPDE\nGSE235681",
        "source_label": "Exact expression: A549 + BPDE",
        "cell_line": "A549",
        "compound": "Benzo(a)pyrene diolepoxide I (BPDE)",
        "accession": "GSE235681",
        "pmid": "38167611",
        "quality_subset": "strict_fdr_abs_logfc",
        "role": "exact-cell transcriptomic support audit",
    },
    "CTD_curated_mRNA": {
        "figure_label": "CTD curated\nhuman mRNA",
        "source_label": "Curated human mRNA literature support",
        "cell_line": "mixed/unspecified",
        "compound": "multi-compound curated literature",
        "accession": "CTD",
        "pmid": "multiple",
        "quality_subset": "nonconflicting_high_confidence",
        "role": "curated literature support layer; not exact-cell expression",
    },
}


def boolish(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "yes_likely", "yes_from_processed_counts", "yes_from_series_matrix"})


def support_status(df: pd.DataFrame) -> pd.Series:
    status = df.get("aggregate_match_status", pd.Series("", index=df.index)).fillna("").astype(str)
    return np.where(status.eq("direction_matched"), "direction_consistent", np.where(status.eq("opposite_direction"), "opposite", "unknown"))


def prepare_support_events(path: Path, source_key: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    meta = PANEL_SOURCES[source_key]
    out = pd.DataFrame(
        {
            "record_type": "support_event",
            "source_key": source_key,
            "source_label": meta["source_label"],
            "source_dataset": df.get("dataset_id", source_key),
            "pmid": df.get("source_pmid", df.get("PubMedIDs", meta["pmid"])),
            "pubmed_url": "",
            "accession": df.get("source_accession", meta["accession"]),
            "cell_line": df.get("input_cell_line", meta["cell_line"]),
            "compound": df.get("ChemicalName", meta["compound"]),
            "gene_symbol": df.get("GeneSymbol", ""),
            "external_direction": df.get("external_direction", ""),
            "predicted_direction": df.get("predicted_direction", ""),
            "support_status": support_status(df),
            "mean_confidence": pd.to_numeric(df.get("mean_confidence", np.nan), errors="coerce"),
            "prediction_consistency": pd.to_numeric(df.get("prediction_consistency", np.nan), errors="coerce"),
            "logFC": pd.to_numeric(df.get("logFC", np.nan), errors="coerce"),
            "FDR": pd.to_numeric(df.get("FDR", np.nan), errors="coerce"),
            "n_papers": pd.to_numeric(df.get("n_papers", np.nan), errors="coerce"),
            "exact_cell": True if source_key != "CTD_curated_mRNA" else False,
            "single_compound": True if source_key != "CTD_curated_mRNA" else False,
            "treatment_control": True if source_key != "CTD_curated_mRNA" else False,
            "recomputable_label": True if source_key != "CTD_curated_mRNA" else False,
            "processed_support_available": True,
            "benchmark_eligible": False,
            "support_role": meta["role"],
        }
    )
    if "de_strong_fdr_0_05_abs_logfc_0_5" in df.columns:
        strict = boolish(df["de_strong_fdr_0_05_abs_logfc_0_5"])
    else:
        strict = out["FDR"].le(0.05) & out["logFC"].abs().ge(0.5)
    out["strict_fdr_abs_logfc"] = strict.fillna(False)
    out["effect_abs_logfc"] = out["logFC"].abs().ge(0.5).fillna(False)
    if source_key == "CTD_curated_mRNA":
        passes = boolish(df.get("passes_main_ctd_filter", pd.Series(False, index=df.index)))
        conflicts = boolish(df.get("has_conflicting_directions", pd.Series(False, index=df.index)))
        out["nonconflicting_high_confidence"] = passes & ~conflicts & out["mean_confidence"].ge(0.90)
    else:
        out["nonconflicting_high_confidence"] = False
    out["quality_subset"] = np.select(
        [
            out["strict_fdr_abs_logfc"],
            out["effect_abs_logfc"],
            out["nonconflicting_high_confidence"],
        ],
        ["strict_fdr_abs_logfc", "effect_abs_logfc", "nonconflicting_high_confidence"],
        default="all_mapped",
    )
    return out


def build_funnel(top100: pd.DataFrame, accession: pd.DataFrame) -> pd.DataFrame:
    cell_ok = top100["cell_line"].isin(["A375", "A549", "HT29", "MCF7"])
    transcriptomic = boolish(top100["has_transcriptomic_signal"])
    single = boolish(top100["single_compound_likely"])
    treatment_control = boolish(top100["has_treatment_signal"]) & boolish(top100["has_control_signal"])
    computable_or_local = boolish(top100["can_compute_logfc_fdr"]) | boolish(top100["already_processed_local"])
    processed_local = boolish(top100["already_processed_local"])
    rows = [
        ("Top-100 screened literature records", len(top100), "screened_records"),
        ("Transcriptomic expression evidence", int(transcriptomic.sum()), "transcriptomic_signal"),
        ("Exact DIRECT cell line", int((transcriptomic & cell_ok).sum()), "exact_cell"),
        ("Single-compound likely", int((transcriptomic & cell_ok & single).sum()), "single_compound"),
        ("Computable label or local support", int((transcriptomic & cell_ok & single & (treatment_control | computable_or_local)).sum()), "computable_or_local"),
        ("Treatment and control indicated", int((transcriptomic & cell_ok & single & treatment_control).sum()), "treatment_control"),
        ("Manual accession-audited subset", len(accession), "accession_audited"),
        ("Already processed in local support audit", int(processed_local.sum()), "processed_local"),
    ]
    return pd.DataFrame(rows, columns=["step_label", "count", "step_key"])


def build_screen_records(top100: pd.DataFrame, reserve: pd.DataFrame, accession: pd.DataFrame, matrix: pd.DataFrame) -> pd.DataFrame:
    screen = top100.copy()
    screen["record_type"] = "screened_literature_record"
    screen["source_key"] = "top100_literature_screen"
    screen["source_label"] = "Top-100 literature screen"
    screen["source_dataset"] = "top100_screen"
    screen["gene_symbol"] = ""
    screen["external_direction"] = ""
    screen["predicted_direction"] = ""
    screen["support_status"] = ""
    screen["mean_confidence"] = np.nan
    screen["prediction_consistency"] = np.nan
    screen["logFC"] = np.nan
    screen["FDR"] = np.nan
    screen["n_papers"] = np.nan
    screen["exact_cell"] = screen["cell_line"].isin(["A375", "A549", "HT29", "MCF7"])
    screen["single_compound"] = boolish(screen["single_compound_likely"])
    screen["treatment_control"] = boolish(screen["has_treatment_signal"]) & boolish(screen["has_control_signal"])
    screen["recomputable_label"] = boolish(screen["can_compute_logfc_fdr"])
    screen["processed_support_available"] = boolish(screen["already_processed_local"])
    screen["benchmark_eligible"] = False
    screen["quality_subset"] = ""
    screen["support_role"] = "screening funnel input; no gene panel"

    top_pmids = set(screen["pmid"].fillna("").astype(str))
    reserve_extra = reserve[~reserve["pmid"].fillna("").astype(str).isin(top_pmids)].copy()
    reserve_extra["rank"] = np.nan
    reserve_extra["record_type"] = "reserve_literature_record"
    reserve_extra["source_key"] = "reserve_literature_screen"
    reserve_extra["source_label"] = "Reserve literature screen"
    reserve_extra["source_dataset"] = "with_reserve_screen"
    reserve_extra["gene_symbol"] = ""
    reserve_extra["external_direction"] = ""
    reserve_extra["predicted_direction"] = ""
    reserve_extra["support_status"] = ""
    reserve_extra["mean_confidence"] = np.nan
    reserve_extra["prediction_consistency"] = np.nan
    reserve_extra["logFC"] = np.nan
    reserve_extra["FDR"] = np.nan
    reserve_extra["n_papers"] = np.nan
    reserve_extra["exact_cell"] = reserve_extra["cell_line"].isin(["A375", "A549", "HT29", "MCF7"])
    reserve_extra["single_compound"] = boolish(reserve_extra["single_compound_likely"])
    reserve_extra["treatment_control"] = boolish(reserve_extra["has_treatment_signal"]) & boolish(reserve_extra["has_control_signal"])
    reserve_extra["recomputable_label"] = boolish(reserve_extra["can_compute_logfc_fdr"])
    reserve_extra["processed_support_available"] = boolish(reserve_extra["already_processed_local"])
    reserve_extra["benchmark_eligible"] = False
    reserve_extra["quality_subset"] = ""
    reserve_extra["support_role"] = "reserve screening input; no gene panel"

    acc = accession.rename(
        columns={
            "cell_line_from_queue": "cell_line",
            "compound_from_queue": "compound",
            "accession_or_data_found": "accession",
        }
    ).copy()
    acc["record_type"] = "accession_audit_record"
    acc["source_key"] = "top40_accession_audit"
    acc["source_label"] = "Top-40 accession audit"
    acc["source_dataset"] = "accession_audit"
    acc["pubmed_url"] = ""
    acc["gene_symbol"] = ""
    acc["external_direction"] = ""
    acc["predicted_direction"] = ""
    acc["support_status"] = ""
    acc["mean_confidence"] = np.nan
    acc["prediction_consistency"] = np.nan
    acc["logFC"] = np.nan
    acc["FDR"] = np.nan
    acc["n_papers"] = np.nan
    acc["exact_cell"] = boolish(acc["exact_direct_cell"])
    acc["single_compound"] = boolish(acc["single_compound"])
    acc["treatment_control"] = boolish(acc["treatment_control"])
    acc["recomputable_label"] = ~acc["can_recompute_logfc_fdr"].fillna("").astype(str).str.contains("no_public|not_found|no_", case=False)
    acc["processed_support_available"] = acc["recommended_next_action"].fillna("").str.contains("recompute|processed|Use as", case=False)
    acc["benchmark_eligible"] = False
    acc["quality_subset"] = ""
    acc["support_role"] = "accession/data compatibility audit; no gene panel"

    mat = matrix.copy()
    mat["record_type"] = "compatibility_matrix_record"
    mat["source_key"] = mat["source_id"]
    mat["source_label"] = mat["source_id"]
    mat["source_dataset"] = mat["queue"]
    mat["pmid"] = ""
    mat["pubmed_url"] = ""
    mat["accession"] = mat["source_id"]
    mat["cell_line"] = mat["cell"]
    mat["compound"] = mat["compound_or_scope"]
    mat["gene_symbol"] = ""
    mat["external_direction"] = ""
    mat["predicted_direction"] = ""
    mat["support_status"] = ""
    mat["mean_confidence"] = np.nan
    mat["prediction_consistency"] = np.nan
    mat["logFC"] = np.nan
    mat["FDR"] = np.nan
    mat["n_papers"] = np.nan
    mat["exact_cell"] = boolish(mat["exact_cell"])
    mat["single_compound"] = boolish(mat["single_compound"])
    mat["treatment_control"] = boolish(mat["treatment_control_available"])
    mat["recomputable_label"] = boolish(mat["recomputable_label"])
    mat["processed_support_available"] = mat["current_metric_n"].notna()
    mat["benchmark_eligible"] = boolish(mat["benchmark_eligible"])
    mat["quality_subset"] = ""
    mat["support_role"] = mat["recommended_role"]

    cols = [
        "record_type",
        "source_key",
        "source_label",
        "source_dataset",
        "rank",
        "pmid",
        "pubmed_url",
        "accession",
        "cell_line",
        "compound",
        "gene_symbol",
        "external_direction",
        "predicted_direction",
        "support_status",
        "mean_confidence",
        "prediction_consistency",
        "logFC",
        "FDR",
        "n_papers",
        "exact_cell",
        "single_compound",
        "treatment_control",
        "recomputable_label",
        "processed_support_available",
        "benchmark_eligible",
        "quality_subset",
        "support_role",
        "title",
        "notes",
    ]
    return pd.concat([screen, reserve_extra, acc, mat], ignore_index=True, sort=False).reindex(columns=cols)


def source_subset(events: pd.DataFrame, source_key: str) -> pd.DataFrame:
    meta = PANEL_SOURCES[source_key]
    subset_col = meta["quality_subset"]
    return events[(events["source_key"].eq(source_key)) & (events[subset_col].fillna(False))]


def summarize_support(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, meta in PANEL_SOURCES.items():
        sub = source_subset(events, key)
        all_sub = events[events["source_key"].eq(key)]
        matched = int(sub["support_status"].eq("direction_consistent").sum())
        opposite = int(sub["support_status"].eq("opposite").sum())
        total = matched + opposite
        rows.append(
            {
                "source_key": key,
                "source_label": meta["source_label"],
                "figure_label": meta["figure_label"].replace("\n", " / "),
                "cell_line": meta["cell_line"],
                "compound": meta["compound"],
                "accession": meta["accession"],
                "pmid": meta["pmid"],
                "support_role": meta["role"],
                "selected_quality_subset": meta["quality_subset"],
                "all_support_events": int(len(all_sub)),
                "selected_support_events": total,
                "direction_consistent": matched,
                "opposite": opposite,
                "support_fraction": matched / total if total else np.nan,
                "mean_confidence": sub["mean_confidence"].mean(),
                "median_abs_logFC": sub["logFC"].abs().median() if sub["logFC"].notna().any() else np.nan,
                "benchmark_eligible": False,
            }
        )
    return pd.DataFrame(rows)


def build_case_panel(support_summary: pd.DataFrame) -> pd.DataFrame:
    compat_rows = []
    for _, row in support_summary.iterrows():
        key = row["source_key"]
        is_ctd = key == "CTD_curated_mRNA"
        compat_rows.append(
            {
                "source_key": key,
                "source_label": row["source_label"],
                "cell_line": row["cell_line"],
                "compound": row["compound"],
                "accession": row["accession"],
                "pmid": row["pmid"],
                "exact_cell": not is_ctd,
                "single_compound": not is_ctd,
                "treatment_control": not is_ctd,
                "recomputable_label": not is_ctd,
                "processed_support_available": True,
                "benchmark_eligible": False,
                "selected_quality_subset": row["selected_quality_subset"],
                "selection_basis": (
                    "compatible exact-cell transcriptomic expression source"
                    if not is_ctd
                    else "curated nonconflicting mRNA support layer; explicitly not exact-cell expression"
                ),
            }
        )
    return pd.DataFrame(compat_rows)


def build_compatibility_matrix(case_panel: pd.DataFrame) -> pd.DataFrame:
    cols = [
        ("Exact cell", "exact_cell"),
        ("Single compound", "single_compound"),
        ("Treatment/control", "treatment_control"),
        ("Recomputable label", "recomputable_label"),
        ("Processed support", "processed_support_available"),
        ("Benchmark-eligible", "benchmark_eligible"),
    ]
    rows = []
    for _, row in case_panel.iterrows():
        for display, col in cols:
            value = bool(row[col])
            rows.append(
                {
                    "source_key": row["source_key"],
                    "source_label": row["source_label"],
                    "criterion": display,
                    "status": "yes" if value else "no",
                    "score": 1 if value else 0,
                    "note": row["selection_basis"],
                }
            )
    return pd.DataFrame(rows)


def select_top_cases(events: pd.DataFrame) -> pd.DataFrame:
    picks = []
    for key, meta in PANEL_SOURCES.items():
        sub = source_subset(events, key)
        sub = sub[sub["support_status"].eq("direction_consistent")].copy()
        if sub.empty:
            continue
        sub["priority_score"] = (
            sub["mean_confidence"].fillna(0)
            + sub["prediction_consistency"].fillna(0)
            + sub["logFC"].abs().fillna(0).clip(upper=3) / 3
            + sub["n_papers"].fillna(0).clip(upper=10) / 20
            - sub["FDR"].fillna(1).clip(lower=0, upper=1) / 4
        )
        pick = sub.sort_values(["priority_score", "mean_confidence"], ascending=False).head(1).copy()
        pick["case_source_label"] = meta["source_label"]
        pick["case_quality_subset"] = meta["quality_subset"]
        picks.append(pick)
    top = pd.concat(picks, ignore_index=True, sort=False)
    return top[
        [
            "case_source_label",
            "source_key",
            "accession",
            "pmid",
            "cell_line",
            "compound",
            "gene_symbol",
            "external_direction",
            "predicted_direction",
            "support_status",
            "mean_confidence",
            "prediction_consistency",
            "logFC",
            "FDR",
            "n_papers",
            "case_quality_subset",
            "priority_score",
        ]
    ]


def draw_figure(funnel: pd.DataFrame, compat: pd.DataFrame, support: pd.DataFrame, top_cases: pd.DataFrame) -> None:
    navy = "#263246"
    slate = "#5F6B7A"
    grid = "#E7EBF1"
    green = "#2F9D68"
    red = "#CC4E47"
    blue = "#4C78A8"
    pale_blue = "#EEF4FA"
    pale_green = "#EAF6EF"
    pale_red = "#FCEBE8"
    line = "#CED6DF"

    def clean_source_label(source_key: str) -> str:
        labels = {
            "GSE91395_MCF7_TSA": "GSE91395\nMCF7 + trichostatin A",
            "GSE26917_MCF7_BaP": "GSE26917\nMCF7 + Benzo(a)pyrene",
            "GSE235681_A549_BPDE": "GSE235681\nA549 + BPDE",
            "CTD_curated_mRNA": "CTD curated\nhuman mRNA",
        }
        return labels.get(source_key, source_key)

    def direction_label(value: object) -> str:
        text = str(value).strip().lower()
        if text in {"up", "down"}:
            return text
        return text or "NA"

    def confidence_color(conf: float) -> str:
        if pd.isna(conf):
            return "#F5F7FA"
        if conf >= 0.95:
            return "#DDF1E5"
        if conf >= 0.90:
            return "#EAF6EF"
        return "#F5F7FA"

    def evidence_text(row: pd.Series) -> str:
        fdr = row["FDR"]
        fdr_text = "FDR NA" if pd.isna(fdr) else f"FDR {fdr:.2g}"
        logfc = row["logFC"]
        logfc_text = "logFC NA" if pd.isna(logfc) else f"logFC {logfc:+.2f}"
        papers = row["n_papers"]
        paper_text = "" if pd.isna(papers) else f"; papers {int(papers)}"
        accession = str(row["accession"])
        subset = str(row["case_quality_subset"]).replace("_", " ")
        return f"{accession}; {logfc_text}; {fdr_text}{paper_text}; {subset}"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 10.5,
            "axes.labelsize": 8.5,
            "axes.edgecolor": navy,
            "axes.labelcolor": navy,
            "xtick.color": slate,
            "ytick.color": slate,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )

    fig = plt.figure(figsize=(13.8, 9.2), constrained_layout=False, facecolor="white")
    gs = fig.add_gridspec(
        3,
        2,
        left=0.055,
        right=0.985,
        bottom=0.055,
        top=0.875,
        wspace=0.22,
        hspace=0.56,
        height_ratios=[0.78, 1.18, 1.27],
        width_ratios=[1.05, 1.25],
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, :])

    # Panel A
    ax_a.axis("off")
    main_funnel = funnel[
        funnel["step_key"].isin(
            [
                "screened_records",
                "transcriptomic_signal",
                "exact_cell",
                "single_compound",
                "computable_or_local",
                "treatment_control",
            ]
        )
    ].copy()
    accession_count = int(funnel.loc[funnel["step_key"].eq("accession_audited"), "count"].iloc[0])
    processed_count = int(funnel.loc[funnel["step_key"].eq("processed_local"), "count"].iloc[0])
    ax_a.set_title("A  Literature screening story chain", loc="left", fontweight="bold", color=navy, pad=8)
    stage_labels = [
        ("Top-100\nrecords", "screened_records"),
        ("Expression\nevidence", "transcriptomic_signal"),
        ("DIRECT\ncell line", "exact_cell"),
        ("Single\ncompound", "single_compound"),
        ("Auditable\nlabel", "computable_or_local"),
        ("Treatment /\ncontrol", "treatment_control"),
    ]
    counts = dict(zip(main_funnel["step_key"], main_funnel["count"]))
    xs = np.linspace(0.055, 0.73, len(stage_labels))
    box_w = 0.108
    box_h = 0.46
    y0 = 0.35
    for idx, (label, key) in enumerate(stage_labels):
        x = xs[idx]
        count = int(counts[key])
        fc = pale_blue if idx < 3 else ("#F7FAFD" if idx < 5 else pale_green)
        ec = blue if idx < 5 else green
        ax_a.add_patch(
            FancyBboxPatch(
                (x - box_w / 2, y0),
                box_w,
                box_h,
                boxstyle="round,pad=0.018,rounding_size=0.018",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.1,
                transform=ax_a.transAxes,
            )
        )
        ax_a.text(x, y0 + 0.30, f"{count}", ha="center", va="center", fontsize=17, fontweight="bold", color=navy, transform=ax_a.transAxes)
        ax_a.text(x, y0 + 0.115, label, ha="center", va="center", fontsize=8, color=slate, linespacing=1.1, transform=ax_a.transAxes)
        if idx < len(stage_labels) - 1:
            x1 = x + box_w / 2 + 0.008
            x2 = xs[idx + 1] - box_w / 2 - 0.008
            yc = y0 + box_h / 2
            ax_a.plot([x1, x2], [yc, yc], color=line, lw=1.2, transform=ax_a.transAxes, clip_on=False)
            ax_a.add_patch(
                Polygon(
                    [[x2, yc], [x2 - 0.012, yc + 0.028], [x2 - 0.012, yc - 0.028]],
                    closed=True,
                    facecolor=line,
                    edgecolor=line,
                    transform=ax_a.transAxes,
                )
            )
    for x, label, count, color in [
        (0.85, "Manual accession\naudit", accession_count, blue),
        (0.945, "Locally processed\nsources", processed_count, green),
    ]:
        ax_a.add_patch(
            FancyBboxPatch(
                (x - 0.055, y0 + 0.04),
                0.11,
                box_h - 0.08,
                boxstyle="round,pad=0.015,rounding_size=0.016",
                facecolor="#FBFCFE",
                edgecolor=color,
                linewidth=1.0,
                transform=ax_a.transAxes,
            )
        )
        ax_a.text(x, y0 + 0.275, f"{count}", ha="center", va="center", fontsize=15, fontweight="bold", color=color, transform=ax_a.transAxes)
        ax_a.text(x, y0 + 0.105, label, ha="center", va="center", fontsize=7.3, color=slate, linespacing=1.1, transform=ax_a.transAxes)
    ax_a.text(
        0.055,
        0.13,
        "Source selection follows data compatibility and label auditability; the fixed support panel is not a performance benchmark.",
        transform=ax_a.transAxes,
        color=slate,
        fontsize=8.2,
    )

    # Panel B
    pivot = compat.pivot(index="source_label", columns="criterion", values="score")
    source_order = [PANEL_SOURCES[k]["source_label"] for k in PANEL_SOURCES]
    criterion_order = ["Exact cell", "Single compound", "Treatment/control", "Recomputable label", "Processed support", "Benchmark-eligible"]
    pivot = pivot.reindex(index=source_order, columns=criterion_order)
    ax_b.set_title("B  Source compatibility status", loc="left", fontweight="bold", color=navy, pad=8)
    x = np.arange(len(criterion_order))
    y = np.arange(len(source_order))
    ax_b.set_facecolor("white")
    for yi in y:
        ax_b.axhspan(yi - 0.5, yi + 0.5, facecolor="#FAFBFC" if yi % 2 == 0 else "white", zorder=0)
    for j in x:
        ax_b.axvline(j, color=grid, lw=0.8, zorder=0)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iat[i, j]
            if val == 1:
                ax_b.scatter(j, i, s=170, marker="o", color=green, edgecolor="white", linewidth=0.8, zorder=3)
            else:
                ax_b.scatter(j, i, s=165, marker="o", color=pale_red, edgecolor=red, linewidth=1.0, zorder=3)
                ax_b.text(j, i, "x", ha="center", va="center", color=red, fontsize=8.5, fontweight="bold", zorder=4)
    short_cols = ["Exact\ncell", "Single\ncompound", "Treatment /\ncontrol", "Label\nrecomputable", "Processed\nsupport", "Benchmark\neligible"]
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_cols, fontsize=7.6)
    ax_b.xaxis.tick_top()
    ax_b.tick_params(axis="x", length=0, pad=6)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([clean_source_label(k) for k in PANEL_SOURCES], fontsize=8.0)
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_xlim(-0.65, len(criterion_order) - 0.35)
    ax_b.set_ylim(len(source_order) - 0.55, -0.55)
    ax_b.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax_b.text(
        0.0,
        -0.17,
        "Green dots indicate compatible/auditable support attributes; benchmark eligibility is intentionally false for every source.",
        transform=ax_b.transAxes,
        fontsize=7.6,
        color=slate,
        ha="left",
    )

    # Panel C
    support_plot = support.copy()
    labels = [clean_source_label(k) for k in support_plot["source_key"]]
    y = np.arange(len(support_plot))
    total = support_plot["selected_support_events"].replace(0, np.nan).astype(float)
    matched_frac = support_plot["direction_consistent"].astype(float) / total
    opposite_frac = support_plot["opposite"].astype(float) / total
    ax_c.set_title("C  Direction support summary", loc="left", fontweight="bold", color=navy, pad=8)
    ax_c.barh(y, matched_frac, color=green, label="Direction-consistent", height=0.52)
    ax_c.barh(y, opposite_frac, left=matched_frac, color=red, label="Opposite", height=0.52)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(labels, fontsize=8.0)
    ax_c.set_xlabel("fraction of selected support-audit events")
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.grid(axis="x", color=grid, linewidth=0.8)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.18), ncol=2, fontsize=8, handlelength=1.8)
    for pos, (_, row) in enumerate(support_plot.iterrows()):
        selected_n = int(row["selected_support_events"])
        match_n = int(row["direction_consistent"])
        opp_n = int(row["opposite"])
        if matched_frac.iloc[pos] > 0.16:
            ax_c.text(matched_frac.iloc[pos] / 2, pos, f"{match_n}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if opposite_frac.iloc[pos] > 0.16:
            ax_c.text(matched_frac.iloc[pos] + opposite_frac.iloc[pos] / 2, pos, f"{opp_n}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        txt = f"{match_n}/{selected_n} ({row['support_fraction']:.1%})"
        ax_c.text(1.018, pos, txt, va="center", fontsize=8.0, color=navy)
    ax_c.set_xlim(0, 1.22)
    ax_c.set_xticks(np.linspace(0, 1, 6))
    ax_c.invert_yaxis()

    # Panel D
    ax_d.axis("off")
    ax_d.set_title("D  Ranked support cases from fixed source panel", loc="left", fontweight="bold", color=navy, pad=8)
    columns = [
        ("source", 0.15),
        ("compound", 0.18),
        ("gene", 0.08),
        ("observed", 0.085),
        ("DIRECT", 0.085),
        ("confidence", 0.095),
        ("evidence", 0.325),
    ]
    x0 = 0.01
    y_top = 0.91
    header_h = 0.105
    row_h = 0.18
    xs = [x0]
    for _, w in columns:
        xs.append(xs[-1] + w)
    ax_d.add_patch(Rectangle((x0, y_top - header_h), xs[-1] - x0, header_h, facecolor=navy, edgecolor=navy, lw=0.8, transform=ax_d.transAxes))
    for (name, _), x_left, x_right in zip(columns, xs[:-1], xs[1:]):
        ax_d.text(x_left + 0.008, y_top - header_h / 2, name, color="white", fontsize=8.4, fontweight="bold", ha="left", va="center", transform=ax_d.transAxes)
        ax_d.plot([x_right, x_right], [y_top - header_h, y_top], color="white", alpha=0.28, lw=0.8, transform=ax_d.transAxes)
    for idx, (_, row) in enumerate(top_cases.iterrows()):
        y1 = y_top - header_h - idx * row_h
        y0 = y1 - row_h
        ax_d.add_patch(
            Rectangle(
                (x0, y0),
                xs[-1] - x0,
                row_h,
                facecolor="#FAFBFC" if idx % 2 == 0 else "white",
                edgecolor=line,
                lw=0.8,
                transform=ax_d.transAxes,
            )
        )
        for x_right in xs[1:-1]:
            ax_d.plot([x_right, x_right], [y0, y1], color=grid, lw=0.8, transform=ax_d.transAxes)
        source_text = f"{row['accession']}\n{row['cell_line']}"
        compound_text = str(row["compound"])
        if len(compound_text) > 34:
            compound_text = compound_text.replace(" diolepoxide I ", "\ndiolepoxide I ")
        gene_text = str(row["gene_symbol"])
        observed = direction_label(row["external_direction"])
        direct = direction_label(row["predicted_direction"])
        conf = row["mean_confidence"]
        row_text = [source_text, compound_text, gene_text, observed, direct, f"{conf:.2f}", evidence_text(row)]
        for col_idx, text in enumerate(row_text):
            x_left = xs[col_idx] + 0.008
            x_right = xs[col_idx + 1] - 0.008
            if col_idx == 5:
                ax_d.add_patch(
                    FancyBboxPatch(
                        (x_left - 0.002, y0 + 0.047),
                        (x_right - x_left) * 0.72,
                        0.075,
                        boxstyle="round,pad=0.005,rounding_size=0.012",
                        facecolor=confidence_color(conf),
                        edgecolor="#CFE3D7",
                        linewidth=0.7,
                        transform=ax_d.transAxes,
                    )
                )
            color = green if col_idx in {3, 4} and text == "up" else (red if col_idx in {3, 4} and text == "down" else navy)
            weight = "bold" if col_idx in {2, 3, 4, 5} else "normal"
            fs = 8.0 if col_idx != 6 else 7.5
            ax_d.text(x_left, y0 + row_h / 2, text, ha="left", va="center", fontsize=fs, color=color, fontweight=weight, linespacing=1.15, transform=ax_d.transAxes)
    ax_d.add_patch(Rectangle((x0, y_top - header_h - len(top_cases) * row_h), xs[-1] - x0, header_h + len(top_cases) * row_h, fill=False, edgecolor=line, lw=0.9, transform=ax_d.transAxes))
    ax_d.text(
        0.01,
        0.035,
        "Rows are ranked after source compatibility and label-quality filters; evidence is support context, not a benchmark row.",
        transform=ax_d.transAxes,
        fontsize=7.6,
        color=slate,
    )

    fig.suptitle("Supplementary literature/expression support audit for DIRECT", fontsize=15, fontweight="bold", color=navy, y=0.965)
    fig.text(
        0.5,
        0.927,
        "A fixed source panel summarizes literature and expression-direction support while preserving the manuscript boundary: support audit, not benchmark.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=slate,
    )
    fig.savefig(OUT_FIG_PNG, bbox_inches="tight")
    fig.savefig(OUT_FIG_PDF, bbox_inches="tight")
    plt.close(fig)


def write_readme(funnel: pd.DataFrame, support: pd.DataFrame, top_cases: pd.DataFrame) -> None:
    funnel_lines = "\n".join(f"- {r.step_label}: {int(r.count)}" for r in funnel.itertuples())
    support_lines = "\n".join(
        f"- {r.source_label}: {int(r.direction_consistent)}/{int(r.selected_support_events)} direction-consistent "
        f"({r.support_fraction:.1%}), subset={r.selected_quality_subset}"
        for r in support.itertuples()
    )
    case_lines = "\n".join(
        f"- {r.cell_line} / {r.compound} / {r.gene_symbol}: observed {r.external_direction}, DIRECT {r.predicted_direction}, "
        f"confidence={r.mean_confidence:.3f}, subset={r.case_quality_subset}"
        for r in top_cases.itertuples()
    )
    text = f"""# 补充文献/外部表达支持审计

本目录是 Figure 6 operating-domain 相关的 supplementary literature/expression support audit。它的用途是说明约 100 篇文献筛选、数据兼容性、以及已有外部表达/curated mRNA 证据如何支持 DIRECT 的适用域叙述。

## 重要边界

- 这是 literature support audit，不是外部性能验证。
- 这不是 performance benchmark；所有 case/source 的 `benchmark_eligible` 均固定为 `False`。
- 筛选优先级是数据质量与兼容性：exact DIRECT cell line、single compound、treatment/control、可重算或可审计表达方向、已处理 support rows。不是按 DIRECT 是否预测正确来筛选来源。
- CTD 层是 curated human mRNA literature support，不是 exact-cell transcriptomic expression source。

## 固定 case/source panel

后续 Panel B-D 使用同一组 case/source panel；Panel A 是文献筛选 funnel，不涉及基因。

- GSE91395 / MCF7 / trichostatin A：exact-cell transcriptomic support audit，v2 lightweight count-table 中使用 abs(logFC) effect-size 子集。
- GSE26917 / MCF7 / Benzo(a)pyrene：exact-cell transcriptomic support audit，processed-matrix 中使用 abs(logFC) effect-size 子集，并保留严格 FDR 数量作为审计背景。
- GSE235681 / A549 / BPDE：exact-cell transcriptomic support audit，使用 strict FDR + abs(logFC) 子集。
- CTD curated human mRNA：非 exact-cell support 层，使用 nonconflicting high-confidence 子集。

## 核心数字

文献筛选 funnel：

{funnel_lines}

Support summary：

{support_lines}

Top ranked support cases：

{case_lines}

## 产物

- `supp_literature_unified_audit_table.csv`：统一 screening / accession / compatibility / support event 表。
- `supp_literature_screening_funnel.csv`：Panel A 来源。
- `supp_literature_compatibility_matrix.csv`：Panel B 来源。
- `supp_literature_selected_case_panel.csv`：固定 case/source panel。
- `supp_literature_support_summary.csv`：Panel C 来源。
- `supp_literature_top_support_cases.csv`：Panel D ranked support case table 来源。
- `supp_literature_audit_figure.png` / `supp_literature_audit_figure.pdf`：补充图。
- `build_supp_literature_audit.py`：可重复生成脚本。
"""
    OUT_README.write_text(text, encoding="utf-8")


def main() -> None:
    top100 = pd.read_csv(TOP100_PATH)
    reserve = pd.read_csv(RESERVE_PATH)
    accession = pd.read_csv(ACCESSION_PATH)
    matrix = pd.read_csv(EXEC_MATRIX_PATH)

    support_events = pd.concat(
        [
            prepare_support_events(GSE91395_V2_PATH, "GSE91395_MCF7_TSA"),
            prepare_support_events(GSE26917_PATH, "GSE26917_MCF7_BaP"),
            prepare_support_events(GSE235681_V2_PATH, "GSE235681_A549_BPDE"),
            prepare_support_events(CTD_PATH, "CTD_curated_mRNA"),
        ],
        ignore_index=True,
        sort=False,
    )

    funnel = build_funnel(top100, accession)
    support_summary = summarize_support(support_events)
    case_panel = build_case_panel(support_summary)
    compatibility = build_compatibility_matrix(case_panel)
    top_cases = select_top_cases(support_events)
    screen_records = build_screen_records(top100, reserve, accession, matrix)
    unified = pd.concat([screen_records, support_events.reindex(columns=screen_records.columns)], ignore_index=True, sort=False)

    funnel.to_csv(OUT_FUNNEL, index=False)
    case_panel.to_csv(OUT_PANEL, index=False)
    compatibility.to_csv(OUT_COMPAT, index=False)
    support_summary.to_csv(OUT_SUPPORT, index=False)
    top_cases.to_csv(OUT_TOP, index=False)
    unified.to_csv(OUT_UNIFIED, index=False)
    draw_figure(funnel, compatibility, support_summary, top_cases)
    write_readme(funnel, support_summary, top_cases)

    print(f"Wrote {OUT_UNIFIED.relative_to(SCRIPT_DIR)} rows={len(unified)}")
    print(f"Wrote {OUT_FIG_PNG.relative_to(SCRIPT_DIR)}")
    print(f"Wrote {OUT_FIG_PDF.relative_to(SCRIPT_DIR)}")


if __name__ == "__main__":
    main()
