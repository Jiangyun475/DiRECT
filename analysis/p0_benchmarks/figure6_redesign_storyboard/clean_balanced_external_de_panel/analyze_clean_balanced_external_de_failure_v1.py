#!/usr/bin/env python3
"""Failure diagnosis for the clean balanced external DE panel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT_DIR = Path(__file__).resolve().parent
PANEL_PATH = OUT_DIR / "figure6_clean_balanced_external_de_panel_l1000_strict_v1.csv"


def bin_confidence(x: float) -> str:
    if pd.isna(x):
        return "missing"
    if x >= 0.95:
        return ">=0.95"
    if x >= 0.90:
        return "0.90-0.95"
    if x >= 0.80:
        return "0.80-0.90"
    if x >= 0.70:
        return "0.70-0.80"
    return "<0.70"


def bin_abs_logfc(x: float) -> str:
    if pd.isna(x):
        return "missing"
    if x >= 2.0:
        return ">=2.0"
    if x >= 1.0:
        return "1.0-2.0"
    return "0.5-1.0"


def bin_fdr(x: float) -> str:
    if pd.isna(x):
        return "missing"
    if x <= 0.001:
        return "<=0.001"
    if x <= 0.01:
        return "0.001-0.01"
    return "0.01-0.05"


def summarize_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        correct = g["direction_correct_bool"]
        row = {col: value for col, value in zip(group_cols, keys)}
        row.update(
            {
                "n": int(len(g)),
                "n_correct": int(correct.sum()),
                "accuracy": float(correct.mean()) if len(g) else np.nan,
                "n_up": int((g["external_direction"] == "up").sum()),
                "n_down": int((g["external_direction"] == "down").sum()),
                "mean_confidence": float(g["mean_confidence"].mean(skipna=True)),
                "median_confidence": float(g["mean_confidence"].median(skipna=True)),
                "mean_abs_logFC": float(g["abs_logFC"].mean(skipna=True)),
                "median_abs_logFC": float(g["abs_logFC"].median(skipna=True)),
            }
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["n", "accuracy"], ascending=[False, False])
    return out


def main() -> None:
    df = pd.read_csv(PANEL_PATH)
    df["direction_correct_bool"] = df["direction_correct"].astype(str).str.lower().eq("true")
    df["confidence_bin"] = df["mean_confidence"].apply(bin_confidence)
    df["abs_logfc_bin"] = df["abs_logFC"].apply(bin_abs_logfc)
    df["fdr_bin"] = df["FDR"].apply(bin_fdr)
    df["predicted_external_pair"] = df["predicted_direction"].astype(str) + "->" + df["external_direction"].astype(str)

    summary = {
        "panel_path": str(PANEL_PATH),
        "n": int(len(df)),
        "overall_correct": int(df["direction_correct_bool"].sum()),
        "overall_accuracy": float(df["direction_correct_bool"].mean()),
        "direction_counts": df["external_direction"].value_counts(dropna=False).to_dict(),
        "correct_by_direction": summarize_group(df, ["external_direction"]).to_dict(orient="records"),
        "correct_by_source": summarize_group(df, ["source_label"]).to_dict(orient="records"),
        "correct_by_chemical": summarize_group(df, ["ChemicalName"]).to_dict(orient="records"),
        "correct_by_source_direction": summarize_group(df, ["source_label", "external_direction"]).to_dict(orient="records"),
        "correct_by_chemical_direction": summarize_group(df, ["ChemicalName", "external_direction"]).to_dict(orient="records"),
        "correct_by_confidence_bin": summarize_group(df, ["confidence_bin"]).to_dict(orient="records"),
        "correct_by_abs_logfc_bin": summarize_group(df, ["abs_logfc_bin"]).to_dict(orient="records"),
        "correct_by_fdr_bin": summarize_group(df, ["fdr_bin"]).to_dict(orient="records"),
        "prediction_pair_counts": df["predicted_external_pair"].value_counts(dropna=False).to_dict(),
    }

    tables = {
        "by_source": summarize_group(df, ["source_label"]),
        "by_chemical": summarize_group(df, ["ChemicalName"]),
        "by_direction": summarize_group(df, ["external_direction"]),
        "by_source_direction": summarize_group(df, ["source_label", "external_direction"]),
        "by_chemical_direction": summarize_group(df, ["ChemicalName", "external_direction"]),
        "by_confidence_bin": summarize_group(df, ["confidence_bin"]),
        "by_abs_logfc_bin": summarize_group(df, ["abs_logfc_bin"]),
        "by_fdr_bin": summarize_group(df, ["fdr_bin"]),
    }
    for name, table in tables.items():
        table.to_csv(OUT_DIR / f"figure6_clean_balanced_failure_{name}_v1.csv", index=False)

    display_cols = [
        "source_label",
        "cell_line",
        "ChemicalName",
        "GeneSymbol",
        "external_direction",
        "predicted_direction",
        "direction_correct",
        "mean_confidence",
        "logFC",
        "FDR",
        "contrast",
    ]
    df.sort_values(["direction_correct_bool", "mean_confidence", "abs_logFC"], ascending=[True, False, False])[
        display_cols
    ].to_csv(OUT_DIR / "figure6_clean_balanced_failure_event_queue_v1.csv", index=False)
    df[df["direction_correct_bool"]].sort_values(["mean_confidence", "abs_logFC"], ascending=[False, False])[
        display_cols
    ].to_csv(OUT_DIR / "figure6_clean_balanced_success_event_queue_v1.csv", index=False)
    df[~df["direction_correct_bool"]].sort_values(["mean_confidence", "abs_logFC"], ascending=[False, False])[
        display_cols
    ].to_csv(OUT_DIR / "figure6_clean_balanced_wrong_event_queue_v1.csv", index=False)

    with (OUT_DIR / "figure6_clean_balanced_failure_diagnosis_v1_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    write_report(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def write_report(summary: dict[str, object]) -> None:
    def table_block(records: list[dict[str, object]], cols: list[str]) -> str:
        if not records:
            return ""
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for row in records:
            vals = []
            for col in cols:
                val = row.get(col, "")
                if isinstance(val, float):
                    val = f"{val:.3f}"
                vals.append(str(val))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    text = f"""# Clean balanced external DE panel v1 failure diagnosis

Date: 2026-06-18

## 1. Overall result

```text
n = {summary['n']}
correct = {summary['overall_correct']}
accuracy = {summary['overall_accuracy']:.3f}
direction counts = {summary['direction_counts']}
```

This confirms that the clean balanced panel is useful as a diagnostic dataset, but it should not be shown as a successful external accuracy benchmark in the current state.

## 2. By external direction

{table_block(summary['correct_by_direction'], ['external_direction', 'n', 'n_correct', 'accuracy', 'mean_confidence', 'mean_abs_logFC'])}

## 3. By source

{table_block(summary['correct_by_source'], ['source_label', 'n', 'n_correct', 'accuracy', 'n_up', 'n_down', 'mean_confidence'])}

## 4. By source and direction

{table_block(summary['correct_by_source_direction'], ['source_label', 'external_direction', 'n', 'n_correct', 'accuracy', 'mean_confidence', 'mean_abs_logFC'])}

## 5. By confidence

{table_block(summary['correct_by_confidence_bin'], ['confidence_bin', 'n', 'n_correct', 'accuracy', 'mean_confidence'])}

## 6. Interpretation

The failure is not caused by up/down imbalance anymore. The L1000-strict panel is balanced, but prediction remains near random.

The next question is whether the external labels are aligned with the L1000 training task:

```text
same compound/cell but different dose/time/assay
RNA-seq/TempO-Seq vs L1000 platform differences
external DE gene universe and landmark gene selection
label direction agreement with L1000 for overlapping compound-gene events
```

Recommended next step:

```text
Compare external DE directions against L1000 directions for the same compound/cell/gene where available.
```
"""
    (OUT_DIR / "FIGURE6_CLEAN_BALANCED_EXTERNAL_DE_FAILURE_DIAGNOSIS_CN.md").write_text(text)


if __name__ == "__main__":
    main()
