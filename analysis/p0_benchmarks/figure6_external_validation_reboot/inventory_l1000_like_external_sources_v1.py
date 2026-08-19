#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Inventory L1000-like candidate sources for Figure 6.

This script does not extract expression values from GCTX. It only audits
metadata, training-source overlap, and leakage risk so that the next extraction
step is designed against the correct source.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot"

CURRENT_DATA_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline/outputs")
TRAIN_ROOT = CURRENT_DATA_ROOT / "datasets_classification_test_recommended"
RAW_LINCS = Path("/home/data/jiangyun/data/lincs2020")
ALL_DATA = RAW_LINCS / "all_data"
PHASE1 = RAW_LINCS / "1Phase"
PHASE2 = RAW_LINCS / "2Phase"

TARGET_CELLS = ["A375", "A549", "HT29", "MCF7"]
BRD_CORE_RE = re.compile(r"^(BRD-[A-Z]\d{8})")


def read_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def numeric_time(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.extract(r"([-+]?\d*\.?\d+)", expand=False),
        errors="coerce",
    )


def pert_core(x: object) -> str:
    s = str(x)
    m = BRD_CORE_RE.match(s)
    return m.group(1) if m else s


def load_selected_training_sets() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for cell in TARGET_CELLS:
        dataset_path = TRAIN_ROOT / cell / "dataset.csv"
        sampling_info = read_json(TRAIN_ROOT / cell / "sampling_info.json")
        df = pd.read_csv(dataset_path, usecols=["compound_id", "gene_id", "label"])
        out[cell] = {
            "selected_compounds": set(df["compound_id"].astype(str)),
            "selected_compound_cores": set(df["compound_id"].map(pert_core)),
            "selected_genes": set(df["gene_id"].astype(str)),
            "selected_rows": int(len(df)),
            "selected_up": int((df["label"] == 1).sum()),
            "selected_down": int((df["label"] == 0).sum()),
            "selected_compounds_n": int(df["compound_id"].nunique()),
            "selected_genes_n": int(df["gene_id"].nunique()),
            "source_total_rows": int(sampling_info["original_samples"]),
            "source_significant_rows": int(sampling_info["significant_samples"]),
            "unselected_significant_rows": int(
                sampling_info["significant_samples"] - sampling_info["final_samples"]
            ),
        }
    return out


def load_current_24h_source_sets() -> dict[str, set[str]]:
    path = CURRENT_DATA_ROOT / "filtered" / "filtered_siginfo.csv"
    usecols = ["sig_id", "pert_id", "cell_iname", "pert_type", "pert_time"]
    df = pd.read_csv(path, usecols=usecols)
    out = {}
    for cell in TARGET_CELLS:
        sub = df[(df["cell_iname"] == cell) & (df["pert_type"] == "trt_cp")]
        out[cell] = set(sub["pert_id"].astype(str))
    return out


def core_set(values: set[str]) -> set[str]:
    return {pert_core(v) for v in values}


def add_row(rows: list[dict], **kwargs) -> None:
    rows.append(kwargs)


def classify_role(source_family: str, time_h: float | None, sig_id_overlap: int | None) -> tuple[str, str]:
    if source_family == "CMap2020_current_24h_training_source":
        return (
            "not_external_training_label_source",
            "当前训练标签的直接来源；只能用于内部 sanity 或未采样行审计，不能作为独立外部验证。",
        )
    if source_family == "CMap2020_current_non24h_time_shift":
        return (
            "l1000_like_time_shift_candidate",
            "同平台、同 978 landmark label-space，未用于当前 24h 标签构建；适合做 time-shift external / domain-shift audit。",
        )
    if source_family in {"Phase1_old_LINCS", "Phase2_old_LINCS"}:
        if sig_id_overlap and sig_id_overlap > 0:
            return (
                "versioned_release_overlap_audit",
                "旧版 LINCS release 与当前 CMap2020 有 signature 重叠；需排除重叠 sig_id 后才能作为半独立 L1000-like 源。",
            )
        return (
            "versioned_release_candidate",
            "旧版 LINCS release；可作为 L1000-like 版本外部源，但要检查 compound/signature 与当前训练来源重叠。",
        )
    return ("unknown", "")


def build_cmap2020_rows(rows: list[dict], selected: dict, current_24h_sets: dict) -> None:
    siginfo_path = ALL_DATA / "siginfo_beta.txt"
    cellinfo_path = ALL_DATA / "cellinfo_beta.txt"
    usecols = [
        "sig_id",
        "pert_id",
        "pert_type",
        "cell_iname",
        "pert_time",
        "pert_itime",
        "pert_idose",
        "qc_pass",
        "is_hiq",
        "is_null_sig",
        "cmap_name",
    ]
    sig = pd.read_csv(siginfo_path, sep="\t", usecols=usecols, low_memory=False)
    cellinfo = pd.read_csv(cellinfo_path, sep="\t", usecols=["cell_iname", "cell_type"])
    cell_type = cellinfo.set_index("cell_iname")["cell_type"].to_dict()
    sig["cell_type"] = sig["cell_iname"].map(cell_type)
    sig["time_h"] = numeric_time(sig["pert_time"])
    sig = sig[
        sig["cell_iname"].isin(TARGET_CELLS)
        & (sig["pert_type"] == "trt_cp")
        & (sig["cell_type"] != "pool")
        & (sig["pert_id"].notna())
        & (sig["pert_id"].astype(str) != "-666")
    ].copy()

    for cell in TARGET_CELLS:
        train_source_compounds = current_24h_sets[cell]
        train_source_cores = core_set(train_source_compounds)
        selected_compounds = selected[cell]["selected_compounds"]
        selected_cores = selected[cell]["selected_compound_cores"]

        add_row(
            rows,
            source_id=f"CMap2020_{cell}_24h_training_source",
            source_family="CMap2020_current_24h_training_source",
            cell=cell,
            time_h=24.0,
            n_signatures=int((sig["cell_iname"].eq(cell) & sig["time_h"].eq(24)).sum()),
            n_compounds=int(len(train_source_compounds)),
            n_qc_pass=int(
                sig[
                    sig["cell_iname"].eq(cell)
                    & sig["time_h"].eq(24)
                    & sig["qc_pass"].eq(1)
                ]["sig_id"].nunique()
            ),
            n_hiq=int(
                sig[
                    sig["cell_iname"].eq(cell)
                    & sig["time_h"].eq(24)
                    & sig["is_hiq"].eq(1)
                ]["sig_id"].nunique()
            ),
            overlap_selected_compounds=int(len(train_source_compounds & selected_compounds)),
            overlap_current_24h_source_compounds=int(len(train_source_compounds)),
            overlap_selected_compound_cores=int(len(train_source_cores & selected_cores)),
            strict_no_current_sig_no_same_cell_selected_compound_signatures=None,
            strict_no_current_sig_no_same_cell_selected_compound_cores=None,
            strict_no_current_sig_no_same_cell_24h_source_compound_cores=None,
            selected_rows=selected[cell]["selected_rows"],
            source_significant_rows=selected[cell]["source_significant_rows"],
            unselected_significant_rows=selected[cell]["unselected_significant_rows"],
            sig_id_overlap_with_current_24h=None,
            leakage_level="direct_label_source",
            recommended_role=classify_role("CMap2020_current_24h_training_source", 24, None)[0],
            note=classify_role("CMap2020_current_24h_training_source", 24, None)[1],
        )

        cell_sig = sig[sig["cell_iname"] == cell]
        for time_h, sub in sorted(cell_sig.groupby("time_h"), key=lambda x: (pd.isna(x[0]), x[0])):
            if pd.isna(time_h) or float(time_h) == 24.0:
                continue
            cpd = set(sub["pert_id"].astype(str))
            cpd_cores = core_set(cpd)
            qc = sub[sub["qc_pass"] == 1]
            hiq = sub[sub["is_hiq"] == 1]
            role, note = classify_role("CMap2020_current_non24h_time_shift", float(time_h), None)
            add_row(
                rows,
                source_id=f"CMap2020_{cell}_{float(time_h):g}h_time_shift",
                source_family="CMap2020_current_non24h_time_shift",
                cell=cell,
                time_h=float(time_h),
                n_signatures=int(len(sub)),
                n_compounds=int(len(cpd)),
                n_qc_pass=int(qc["sig_id"].nunique()),
                n_hiq=int(hiq["sig_id"].nunique()),
                overlap_selected_compounds=int(len(cpd & selected_compounds)),
                overlap_current_24h_source_compounds=int(len(cpd & train_source_compounds)),
                overlap_selected_compound_cores=int(len(cpd_cores & selected_cores)),
                strict_no_current_sig_no_same_cell_selected_compound_signatures=int(
                    (~sub["pert_id"].map(pert_core).isin(selected_cores)).sum()
                ),
                strict_no_current_sig_no_same_cell_selected_compound_cores=int(
                    len(cpd_cores - selected_cores)
                ),
                strict_no_current_sig_no_same_cell_24h_source_compound_cores=int(
                    len(cpd_cores - train_source_cores)
                ),
                selected_rows=None,
                source_significant_rows=None,
                unselected_significant_rows=None,
                sig_id_overlap_with_current_24h=0,
                leakage_level="same_platform_time_shift_no_24h_label_leakage",
                recommended_role=role,
                note=note,
            )


def build_phase_rows(rows: list[dict], selected: dict, current_24h_sets: dict) -> None:
    current_sig_ids = set(
        pd.read_csv(
            CURRENT_DATA_ROOT / "filtered" / "filtered_siginfo.csv",
            usecols=["sig_id"],
        )["sig_id"].astype(str)
    )

    phase_specs = [
        (
            "Phase1_old_LINCS",
            PHASE1 / "GSE92742_Broad_LINCS_sig_info.txt",
            "cell_id",
        ),
        (
            "Phase2_old_LINCS",
            PHASE2 / "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt",
            "cell_id",
        ),
    ]
    for family, path, cell_col in phase_specs:
        df = pd.read_csv(path, sep="\t", low_memory=False)
        df["time_h"] = numeric_time(df.get("pert_time", df.get("pert_itime")))
        df = df[
            df[cell_col].isin(TARGET_CELLS)
            & (df["pert_type"] == "trt_cp")
            & (df["pert_id"].notna())
            & (df["pert_id"].astype(str) != "-666")
        ].copy()
        df["sig_id_str"] = df["sig_id"].astype(str)
        df["pert_id_str"] = df["pert_id"].astype(str)

        for (cell, time_h), sub in sorted(df.groupby([cell_col, "time_h"]), key=lambda x: (x[0][0], x[0][1])):
            cpd = set(sub["pert_id_str"])
            cpd_cores = core_set(cpd)
            sig_overlap = int(sub["sig_id_str"].isin(current_sig_ids).sum())
            no_sig = sub[~sub["sig_id_str"].isin(current_sig_ids)].copy()
            no_sig["pert_core"] = no_sig["pert_id_str"].map(pert_core)
            selected_cores = selected[cell]["selected_compound_cores"]
            train_source_cores = core_set(current_24h_sets[cell])
            strict_same_cell_selected = no_sig[~no_sig["pert_core"].isin(selected_cores)]
            strict_same_cell_24h = no_sig[~no_sig["pert_core"].isin(train_source_cores)]
            role, note = classify_role(family, float(time_h) if not pd.isna(time_h) else None, sig_overlap)
            add_row(
                rows,
                source_id=f"{family}_{cell}_{float(time_h):g}h" if not pd.isna(time_h) else f"{family}_{cell}_unknown_time",
                source_family=family,
                cell=cell,
                time_h=float(time_h) if not pd.isna(time_h) else None,
                n_signatures=int(len(sub)),
                n_compounds=int(len(cpd)),
                n_qc_pass=None,
                n_hiq=None,
                overlap_selected_compounds=int(len(cpd & selected[cell]["selected_compounds"])),
                overlap_current_24h_source_compounds=int(len(cpd & current_24h_sets[cell])),
                overlap_selected_compound_cores=int(len(cpd_cores & selected_cores)),
                strict_no_current_sig_no_same_cell_selected_compound_signatures=int(len(strict_same_cell_selected)),
                strict_no_current_sig_no_same_cell_selected_compound_cores=int(
                    strict_same_cell_selected["pert_core"].nunique()
                ),
                strict_no_current_sig_no_same_cell_24h_source_compound_cores=int(
                    strict_same_cell_24h["pert_core"].nunique()
                ),
                selected_rows=None,
                source_significant_rows=None,
                unselected_significant_rows=None,
                sig_id_overlap_with_current_24h=sig_overlap,
                leakage_level="versioned_release_overlap_unknown_until_sig_id_exclusion"
                if sig_overlap
                else "versioned_release_no_sig_id_overlap_detected",
                recommended_role=role,
                note=note,
            )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = load_selected_training_sets()
    current_24h_sets = load_current_24h_source_sets()

    rows: list[dict] = []
    build_cmap2020_rows(rows, selected, current_24h_sets)
    build_phase_rows(rows, selected, current_24h_sets)

    inv = pd.DataFrame(rows)
    inv = inv.sort_values(["source_family", "cell", "time_h"], na_position="last")
    out_csv = OUT_DIR / "figure6_l1000_like_source_inventory_v1.csv"
    inv.to_csv(out_csv, index=False)

    summary = {
        "target_cells": TARGET_CELLS,
        "n_inventory_rows": int(len(inv)),
        "n_l1000_like_time_shift_rows": int((inv["recommended_role"] == "l1000_like_time_shift_candidate").sum()),
        "best_time_shift_by_cell": {},
        "files": {
            "inventory_csv": str(out_csv),
        },
        "interpretation": (
            "CMap2020 24h is the direct training label source. Non-24h CMap2020 "
            "rows are the strongest L1000-like external/domain-shift candidates, "
            "but chemical-cold claims require fold-aware exclusion or a retrained "
            "model with candidate compounds held out."
        ),
    }

    for cell in TARGET_CELLS:
        cand = inv[
            (inv["cell"] == cell)
            & (inv["recommended_role"] == "l1000_like_time_shift_candidate")
        ].copy()
        if len(cand):
            cand = cand.sort_values(["n_qc_pass", "n_compounds", "n_signatures"], ascending=False)
            top = cand.iloc[0].to_dict()
            summary["best_time_shift_by_cell"][cell] = {
                "source_id": top["source_id"],
                "time_h": top["time_h"],
                "n_signatures": int(top["n_signatures"]),
                "n_compounds": int(top["n_compounds"]),
                "n_qc_pass": int(top["n_qc_pass"]),
                "overlap_current_24h_source_compounds": int(top["overlap_current_24h_source_compounds"]),
            }

    out_json = OUT_DIR / "figure6_l1000_like_source_inventory_v1_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
