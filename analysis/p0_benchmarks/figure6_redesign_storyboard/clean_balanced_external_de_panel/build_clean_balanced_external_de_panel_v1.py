#!/usr/bin/env python3
"""Build a clean, label-first external DE candidate panel for Figure 6 redesign.

The script intentionally constructs the candidate pool from external DE labels
before using DIRECT prediction correctness. Prediction columns, when available,
are retained as annotations only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[4]
SOURCE_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
OUT_DIR = Path(__file__).resolve().parent
GENE_INFO_PATH = ROOT / "03_DATA/metadata/gene_info.csv"


EVENT_SOURCES = [
    {
        "source_label": "GSE235681_A549_BPDE",
        "event_file": "figure6_external_de_gse235681_a549_bpde_events.csv",
        "merged_file": "figure6_external_de_gse235681_a549_bpde_direct_merged.csv",
        "priority": 1,
    },
    {
        "source_label": "GSE26917_MCF7_BaP_four_contrasts",
        "event_file": "figure6_external_de_gse26917_mcf7_bap_four_contrasts_events.csv",
        "merged_file": "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv",
        "priority": 2,
    },
    {
        "source_label": "GSE26917_MCF7_BaP_unsync",
        "event_file": "figure6_external_de_gse26917_mcf7_bap_unsync_events_pilot.csv",
        "merged_file": "figure6_external_de_gse26917_mcf7_bap_unsync_direct_pilot_merged.csv",
        "priority": 3,
    },
    {
        "source_label": "GSE91395_MCF7_TSA",
        "event_file": "figure6_external_de_gse91395_mcf7_tsa_events_pilot.csv",
        "merged_file": "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_merged.csv",
        "priority": 4,
    },
]


TARGET_CELLS = {"A375", "A549", "HT29", "MCF7"}
TARGET_PANEL_SIZE = 120
MAX_PER_CHEMICAL = 60
MAX_PER_CHEMICAL_DIRECTION = 25
MAX_PER_GENE = 5
MAX_PER_DATASET_DIRECTION = 25
MIN_ABS_LOGFC = 0.5
MAX_FDR = 0.05


def clean_str(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def first_existing(row: pd.Series, names: list[str], default: object = np.nan) -> object:
    for name in names:
        if name in row.index and not pd.isna(row[name]) and clean_str(row[name]) != "":
            return row[name]
    return default


def norm_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "pass"}


def load_gene_info() -> dict[str, dict[str, object]]:
    if not GENE_INFO_PATH.exists():
        return {}
    df = pd.read_csv(GENE_INFO_PATH)
    df["gene_symbol_norm"] = df["gene_symbol"].astype(str).str.upper()
    return df.set_index("gene_symbol_norm").to_dict(orient="index")


def load_prediction_annotations(merged_file: str) -> pd.DataFrame:
    path = SOURCE_DIR / merged_file
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    keep = [
        "event_id",
        "ChemicalName",
        "GeneSymbol",
        "cell_line",
        "input_cell_line",
        "predicted_direction",
        "mean_prob_up",
        "median_prob_up",
        "mean_confidence",
        "direction_match_rate",
        "prediction_consistency",
        "direction_correct",
        "n_models",
        "n_cells",
        "mean_selected_gene_start",
        "mean_selected_gene_end",
        "rank_score",
    ]
    keep = [c for c in keep if c in df.columns]
    if "event_id" not in keep:
        return pd.DataFrame()
    ann = df[keep].copy()
    ann = ann.drop_duplicates("event_id", keep="first") if "event_id" in ann.columns else ann
    ann["direct_predictable_existing"] = True
    return ann


def normalize_event_rows(source: dict[str, object]) -> pd.DataFrame:
    path = SOURCE_DIR / str(source["event_file"])
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    pred = load_prediction_annotations(str(source["merged_file"]))
    if not pred.empty and "event_id" in df.columns:
        df = df.merge(pred, on="event_id", how="left", suffixes=("", "_pred"))
    else:
        df["direct_predictable_existing"] = False
    if not pred.empty:
        pred_key = pred.copy()
        if "input_cell_line" in pred_key.columns and "cell_line" not in pred_key.columns:
            pred_key["cell_line"] = pred_key["input_cell_line"]
        key_cols = ["cell_line", "ChemicalName", "GeneSymbol"]
        if all(c in pred_key.columns for c in key_cols) and all(c in df.columns for c in key_cols):
            annotation_cols = [
                c
                for c in pred_key.columns
                if c not in set(key_cols + ["event_id", "input_cell_line"])
            ]
            pred_key = pred_key[key_cols + annotation_cols].drop_duplicates(key_cols, keep="first")
            df = df.merge(pred_key, on=key_cols, how="left", suffixes=("", "_keypred"))

    gene_info = load_gene_info()
    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        logfc = pd.to_numeric(first_existing(row, ["logFC"]), errors="coerce")
        fdr = pd.to_numeric(first_existing(row, ["FDR"]), errors="coerce")
        pvalue = pd.to_numeric(first_existing(row, ["pvalue"]), errors="coerce")
        abs_logfc = abs(logfc) if pd.notna(logfc) else np.nan

        direction = clean_str(first_existing(row, ["external_direction"])).lower()
        if direction not in {"up", "down"} and pd.notna(logfc):
            direction = "up" if logfc > 0 else "down"

        cell = clean_str(first_existing(row, ["cell_line", "input_cell_line"]))
        chemical = clean_str(first_existing(row, ["ChemicalName"]))
        gene = clean_str(first_existing(row, ["GeneSymbol", "GeneSymbol_norm"]))
        gene_meta = gene_info.get(gene.upper(), {})
        event_id = clean_str(first_existing(row, ["event_id"]))
        if not event_id:
            event_id = "|".join(
                [
                    str(source["source_label"]),
                    cell,
                    chemical,
                    gene,
                    clean_str(first_existing(row, ["contrast", "contrast_id"])),
                ]
            )

        smiles = clean_str(first_existing(row, ["smiles"]))
        inchikey = clean_str(first_existing(row, ["standard_inchikey"]))
        has_structure = bool(smiles) and bool(inchikey)

        has_seq_raw = first_existing(
            row,
            ["has_sequence", "has_gene_sequence", "transcript_sequence_available"],
            default=np.nan,
        )
        has_sequence = norm_bool(has_seq_raw)
        gene_info_has_sequence = norm_bool(gene_meta.get("has_sequence", False))
        if gene_info_has_sequence:
            has_sequence = True
        direct_predictable = norm_bool(first_existing(row, ["direct_predictable_existing"], False)) or norm_bool(
            first_existing(row, ["direct_predictable_existing_keypred"], False)
        )
        if not has_sequence and direct_predictable:
            has_sequence = True

        de_sig_col = first_existing(row, ["de_significant_fdr_0_05", "de_significant"], default=np.nan)
        de_strong_col = first_existing(
            row,
            ["de_strong_fdr_0_05_abs_logfc_0_5", "de_strong"],
            default=np.nan,
        )
        de_significant = norm_bool(de_sig_col) or (pd.notna(fdr) and fdr <= MAX_FDR)
        de_strong = norm_bool(de_strong_col) or (
            pd.notna(fdr) and fdr <= MAX_FDR and pd.notna(abs_logfc) and abs_logfc >= MIN_ABS_LOGFC
        )

        exact_target_cell = cell in TARGET_CELLS
        valid_direction = direction in {"up", "down"}
        label_qc_pass = bool(
            exact_target_cell
            and valid_direction
            and de_strong
            and has_structure
            and has_sequence
        )

        predicted_direction = clean_str(first_existing(row, ["predicted_direction", "predicted_direction_keypred"]))
        direction_correct = first_existing(row, ["direction_correct"], default=np.nan)
        if pd.isna(direction_correct) and predicted_direction in {"up", "down"} and valid_direction:
            direction_correct = predicted_direction == direction

        rows.append(
            {
                "source_label": source["source_label"],
                "source_priority": source["priority"],
                "event_id": event_id,
                "dataset_id": clean_str(first_existing(row, ["dataset_id"])),
                "source_accession": clean_str(first_existing(row, ["source_accession"])),
                "source_pmid": clean_str(first_existing(row, ["source_pmid"])),
                "cell_line": cell,
                "ChemicalName": chemical,
                "GeneSymbol": gene,
                "GeneID_std": first_existing(row, ["GeneID_std"], default=gene_meta.get("gene_id", np.nan)),
                "contrast": clean_str(first_existing(row, ["contrast", "contrast_id"])),
                "assay_type": clean_str(first_existing(row, ["assay_type"])),
                "de_method": clean_str(first_existing(row, ["de_method"])),
                "logFC": logfc,
                "abs_logFC": abs_logfc,
                "pvalue": pvalue,
                "FDR": fdr,
                "external_direction": direction,
                "de_significant_fdr_0_05": de_significant,
                "de_strong_fdr_0_05_abs_logfc_0_5": de_strong,
                "rank_score_abs_effect": pd.to_numeric(
                    first_existing(row, ["rank_score_abs_t", "rank_score"], default=np.nan),
                    errors="coerce",
                ),
                "smiles": smiles,
                "standard_inchikey": inchikey,
                "has_structure": has_structure,
                "exact_target_cell": exact_target_cell,
                "has_transcript_sequence": has_sequence,
                "in_l1000_978": bool(gene_meta) or norm_bool(first_existing(row, ["in_l1000_978"], default=False)),
                "feature_space": clean_str(first_existing(row, ["feature_space"], default=gene_meta.get("feature_space", ""))),
                "gene_mapping_status": clean_str(
                    first_existing(
                        row,
                        ["gene_mapping_status"],
                        default="mapped_sequence" if gene_meta else "",
                    )
                ),
                "gene_info_has_sequence": gene_info_has_sequence,
                "direct_predictable_existing": direct_predictable,
                "predicted_direction": predicted_direction,
                "mean_prob_up": pd.to_numeric(first_existing(row, ["mean_prob_up", "mean_prob_up_keypred"], default=np.nan), errors="coerce"),
                "median_prob_up": pd.to_numeric(first_existing(row, ["median_prob_up", "median_prob_up_keypred"], default=np.nan), errors="coerce"),
                "mean_confidence": pd.to_numeric(first_existing(row, ["mean_confidence", "mean_confidence_keypred"], default=np.nan), errors="coerce"),
                "direction_match_rate": pd.to_numeric(first_existing(row, ["direction_match_rate", "direction_match_rate_keypred"], default=np.nan), errors="coerce"),
                "prediction_consistency": pd.to_numeric(first_existing(row, ["prediction_consistency", "prediction_consistency_keypred"], default=np.nan), errors="coerce"),
                "direction_correct": direction_correct,
                "n_models": pd.to_numeric(first_existing(row, ["n_models", "n_models_keypred"], default=np.nan), errors="coerce"),
                "label_qc_pass": label_qc_pass,
            }
        )

    out = pd.DataFrame(rows)
    out = out.drop_duplicates("event_id", keep="first")
    return out


def add_exclusion_reasons(df: pd.DataFrame) -> pd.DataFrame:
    reasons = []
    for _, row in df.iterrows():
        r = []
        if not row["exact_target_cell"]:
            r.append("not_target_cell")
        if row["external_direction"] not in {"up", "down"}:
            r.append("missing_direction")
        if not row["de_strong_fdr_0_05_abs_logfc_0_5"]:
            r.append("not_strong_de_fdr005_abslogfc05")
        if not row["has_structure"]:
            r.append("missing_structure")
        if not row["has_transcript_sequence"]:
            r.append("missing_transcript_sequence")
        if not r:
            r.append("pass")
        reasons.append(";".join(r))
    df = df.copy()
    df["label_qc_reason"] = reasons
    return df


def build_dataset_inventory(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["source_label", "source_accession", "cell_line", "ChemicalName"]
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        rows.append(
            {
                "source_label": keys[0],
                "source_accession": keys[1],
                "cell_line": keys[2],
                "ChemicalName": keys[3],
                "n_events_raw": len(g),
                "n_genes": g["GeneSymbol"].nunique(),
                "n_up_raw": int((g["external_direction"] == "up").sum()),
                "n_down_raw": int((g["external_direction"] == "down").sum()),
                "n_label_qc_pass": int(g["label_qc_pass"].sum()),
                "n_up_label_qc_pass": int(((g["external_direction"] == "up") & g["label_qc_pass"]).sum()),
                "n_down_label_qc_pass": int(((g["external_direction"] == "down") & g["label_qc_pass"]).sum()),
                "n_structure_missing": int((~g["has_structure"]).sum()),
                "n_sequence_missing": int((~g["has_transcript_sequence"]).sum()),
                "n_direct_predictable_existing": int(g["direct_predictable_existing"].sum()),
                "median_abs_logFC": float(g["abs_logFC"].median(skipna=True)) if g["abs_logFC"].notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["source_label", "cell_line", "ChemicalName"])


def select_balanced_panel(df: pd.DataFrame) -> pd.DataFrame:
    pool = df[df["label_qc_pass"]].copy()
    if pool.empty:
        return pool

    pool["sort_abs_logFC"] = pool["abs_logFC"].fillna(-1)
    pool["sort_FDR"] = pool["FDR"].fillna(1)
    pool["sort_predictable"] = pool["direct_predictable_existing"].astype(int)
    pool = pool.sort_values(
        [
            "external_direction",
            "source_priority",
            "sort_predictable",
            "sort_abs_logFC",
            "sort_FDR",
        ],
        ascending=[True, True, False, False, True],
    )

    selected_rows = []
    chemical_counts: dict[str, int] = {}
    chemical_direction_counts: dict[tuple[str, str], int] = {}
    gene_counts: dict[str, int] = {}
    dataset_direction_counts: dict[tuple[str, str], int] = {}
    per_direction_target = TARGET_PANEL_SIZE // 2

    for direction in ["up", "down"]:
        direction_pool = pool[pool["external_direction"] == direction].copy()
        for _, row in direction_pool.iterrows():
            if sum(1 for r in selected_rows if r["external_direction"] == direction) >= per_direction_target:
                break
            chem = row["ChemicalName"]
            gene = row["GeneSymbol"]
            ds_key = (row["source_label"], direction)
            chem_dir_key = (chem, direction)
            if chemical_counts.get(chem, 0) >= MAX_PER_CHEMICAL:
                continue
            if chemical_direction_counts.get(chem_dir_key, 0) >= MAX_PER_CHEMICAL_DIRECTION:
                continue
            if gene_counts.get(gene, 0) >= MAX_PER_GENE:
                continue
            if dataset_direction_counts.get(ds_key, 0) >= MAX_PER_DATASET_DIRECTION:
                continue
            selected_rows.append(row.to_dict())
            chemical_counts[chem] = chemical_counts.get(chem, 0) + 1
            chemical_direction_counts[chem_dir_key] = chemical_direction_counts.get(chem_dir_key, 0) + 1
            gene_counts[gene] = gene_counts.get(gene, 0) + 1
            dataset_direction_counts[ds_key] = dataset_direction_counts.get(ds_key, 0) + 1

    panel = pd.DataFrame(selected_rows)
    if panel.empty:
        return panel
    panel = panel.sort_values(
        ["external_direction", "source_priority", "ChemicalName", "abs_logFC"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)
    panel.insert(0, "panel_order", np.arange(1, len(panel) + 1))
    panel["selection_strategy"] = (
        "label_first_balanced_up_down_fdr005_abslogfc05_structure_sequence_caps"
    )
    return panel


def build_gap_report(df: pd.DataFrame, panel: pd.DataFrame, panel_l1000: pd.DataFrame) -> dict[str, object]:
    qc = df[df["label_qc_pass"]].copy()
    report: dict[str, object] = {
        "source_dir": str(SOURCE_DIR),
        "n_raw_events": int(len(df)),
        "n_label_qc_pass": int(len(qc)),
        "raw_direction_counts": df["external_direction"].value_counts(dropna=False).to_dict(),
        "qc_direction_counts": qc["external_direction"].value_counts(dropna=False).to_dict(),
        "panel_n": int(len(panel)),
        "panel_direction_counts": panel["external_direction"].value_counts(dropna=False).to_dict()
        if not panel.empty
        else {},
        "panel_n_chemicals": int(panel["ChemicalName"].nunique()) if not panel.empty else 0,
        "panel_n_genes": int(panel["GeneSymbol"].nunique()) if not panel.empty else 0,
        "panel_l1000_n": int(len(panel_l1000)),
        "panel_l1000_direction_counts": panel_l1000["external_direction"].value_counts(dropna=False).to_dict()
        if not panel_l1000.empty
        else {},
        "panel_l1000_n_chemicals": int(panel_l1000["ChemicalName"].nunique()) if not panel_l1000.empty else 0,
        "panel_l1000_n_genes": int(panel_l1000["GeneSymbol"].nunique()) if not panel_l1000.empty else 0,
        "target_panel_size": TARGET_PANEL_SIZE,
        "min_abs_logfc": MIN_ABS_LOGFC,
        "max_fdr": MAX_FDR,
        "max_per_chemical": MAX_PER_CHEMICAL,
        "max_per_chemical_direction": MAX_PER_CHEMICAL_DIRECTION,
        "max_per_gene": MAX_PER_GENE,
        "max_per_dataset_direction": MAX_PER_DATASET_DIRECTION,
    }
    reason_counts = (
        df["label_qc_reason"]
        .str.get_dummies(sep=";")
        .sum()
        .sort_values(ascending=False)
        .astype(int)
        .to_dict()
    )
    report["label_qc_reason_counts"] = reason_counts

    by_source = (
        qc.groupby(["source_label", "external_direction"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .to_dict(orient="records")
    )
    report["qc_pass_by_source_direction"] = by_source
    report["main_gap_assessment"] = []
    if report["panel_direction_counts"].get("up", 0) < 40:
        report["main_gap_assessment"].append(
            "Need more clean up-regulated exact-cell external DE events."
        )
    if report["panel_direction_counts"].get("down", 0) < 40:
        report["main_gap_assessment"].append(
            "Need more clean down-regulated exact-cell external DE events."
        )
    if report["panel_n_chemicals"] < 5:
        report["main_gap_assessment"].append(
            "Current panel has limited chemical diversity; add more exact-cell perturbation datasets."
        )
    if report["panel_n"] < 80:
        report["main_gap_assessment"].append(
            "Current local exact-DE panel is below 80 events; do not present as a 100-event external benchmark yet."
        )
    if report["panel_l1000_n"] < 80:
        report["main_gap_assessment"].append(
            "L1000-strict panel is below 80 events; use the broader DIRECT-predictable panel or add datasets."
        )
    return report


def write_strategy_doc(report: dict[str, object]) -> None:
    text = f"""# Clean balanced external DE panel v1 strategy

Date: 2026-06-18

## 1. Goal

Build a label-first external DE panel for Figure 6 redesign before drawing any final figure.

The panel is intended to test whether we can construct a cleaner, more balanced external DE data foundation than the old CTD/PubMed heterogeneous candidate pool.

## 2. Label-first rule

This panel is selected from external DE labels first. DIRECT prediction correctness is not used for inclusion.

Inclusion uses:

```text
exact target cell line among A375/A549/HT29/MCF7
external direction available
FDR <= {MAX_FDR}
abs(logFC) >= {MIN_ABS_LOGFC}
validated SMILES/InChIKey available
transcript sequence or existing DIRECT predictability available
```

Panel balancing uses:

```text
target panel size = {TARGET_PANEL_SIZE}
target up/down = approximately 1:1
max per chemical = {MAX_PER_CHEMICAL}
max per chemical-direction = {MAX_PER_CHEMICAL_DIRECTION}
max per gene = {MAX_PER_GENE}
max per dataset-direction = {MAX_PER_DATASET_DIRECTION}
```

## 3. Current result summary

```text
raw events = {report['n_raw_events']}
label-QC pass = {report['n_label_qc_pass']}
panel events = {report['panel_n']}
panel chemicals = {report['panel_n_chemicals']}
panel genes = {report['panel_n_genes']}
L1000-strict panel events = {report['panel_l1000_n']}
L1000-strict panel direction counts = {report['panel_l1000_direction_counts']}
raw direction counts = {report['raw_direction_counts']}
QC direction counts = {report['qc_direction_counts']}
panel direction counts = {report['panel_direction_counts']}
```

## 4. Current gap assessment

"""
    if report["main_gap_assessment"]:
        for item in report["main_gap_assessment"]:
            text += f"- {item}\n"
    else:
        text += "- Current local panel is large enough for the next DIRECT prediction audit.\n"

    text += """
## 5. Interpretation

If the panel remains dominated by a small number of compounds or lacks enough up-regulated events, we should not force it into a main-text external benchmark.

The correct next step is to add more exact-cell external DE datasets before final Figure 6 plotting.
"""
    (OUT_DIR / "figure6_clean_balanced_external_de_panel_v1_strategy_CN.md").write_text(text)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_frames = [normalize_event_rows(source) for source in EVENT_SOURCES]
    all_frames = [df for df in all_frames if not df.empty]
    if not all_frames:
        raise SystemExit("No event source files were found.")
    candidates = pd.concat(all_frames, ignore_index=True)
    candidates = candidates.drop_duplicates("event_id", keep="first")
    candidates = add_exclusion_reasons(candidates)

    inventory = build_dataset_inventory(candidates)
    panel = select_balanced_panel(candidates)
    l1000_candidates = candidates[candidates["label_qc_pass"] & candidates["in_l1000_978"]].copy()
    panel_l1000 = select_balanced_panel(l1000_candidates)
    if not panel_l1000.empty:
        panel_l1000["selection_strategy"] = "label_first_l1000_strict_balanced_up_down"
    report = build_gap_report(candidates, panel, panel_l1000)

    candidates.to_csv(OUT_DIR / "figure6_clean_balanced_external_de_candidates_v1.csv", index=False)
    inventory.to_csv(OUT_DIR / "figure6_clean_balanced_external_de_dataset_inventory_v1.csv", index=False)
    panel.to_csv(OUT_DIR / "figure6_clean_balanced_external_de_panel_v1.csv", index=False)
    panel_l1000.to_csv(OUT_DIR / "figure6_clean_balanced_external_de_panel_l1000_strict_v1.csv", index=False)
    with (OUT_DIR / "figure6_clean_balanced_external_de_panel_v1_summary.json").open("w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    write_strategy_doc(report)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
