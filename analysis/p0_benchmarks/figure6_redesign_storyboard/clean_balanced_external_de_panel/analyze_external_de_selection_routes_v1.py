#!/usr/bin/env python3
"""Explore external DE selection routes without hiding failed routes.

The goal is to distinguish:
1. label-quality filters that are defensible before seeing DIRECT correctness;
2. model-operating filters such as confidence that can support a precision claim;
3. post-hoc correctness filters that are useful only for case discovery.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
SOURCE_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/clean_balanced_external_de_panel"

MERGED_FILES = [
    ("GSE235681_A549_BPDE", SOURCE_DIR / "figure6_external_de_gse235681_a549_bpde_direct_merged.csv"),
    (
        "GSE26917_MCF7_BaP_four_contrasts",
        SOURCE_DIR / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv",
    ),
    ("GSE91395_MCF7_TSA", SOURCE_DIR / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_merged.csv"),
]


def load_universe() -> pd.DataFrame:
    frames = []
    for source_label, path in MERGED_FILES:
        df = pd.read_csv(path)
        df["source_label"] = source_label
        frames.append(df)
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["abs_logFC"] = pd.to_numeric(df.get("abs_logFC", df["logFC"].abs()), errors="coerce")
    if "abs_logFC" not in df.columns or df["abs_logFC"].isna().all():
        df["abs_logFC"] = pd.to_numeric(df["logFC"], errors="coerce").abs()
    df["FDR"] = pd.to_numeric(df["FDR"], errors="coerce")
    df["mean_confidence"] = pd.to_numeric(df["mean_confidence"], errors="coerce")
    df["direction_correct_bool"] = df["direction_correct"].astype(str).str.lower().eq("true")
    df["valid_direction"] = df["external_direction"].isin(["up", "down"])
    df["is_l1000"] = df.get("feature_space", "").astype(str).isin(["l1000_978", "landmark"])
    if "in_l1000_978" in df.columns:
        df["is_l1000"] = df["is_l1000"] | df["in_l1000_978"].astype(str).str.lower().eq("true")
    if "l1000_aligned_evaluable" in df.columns:
        df["is_l1000"] = df["is_l1000"] | df["l1000_aligned_evaluable"].astype(str).str.lower().eq("true")
    df["is_l1000"] = df["is_l1000"] | df["GeneID_std"].notna()
    df["has_prediction"] = df["predicted_direction"].isin(["up", "down"])
    df["has_structure"] = df["smiles"].notna() & df["standard_inchikey"].notna()
    df["strong_05_05"] = (df["FDR"] <= 0.05) & (df["abs_logFC"] >= 0.5)
    df["strong_05_10"] = (df["FDR"] <= 0.05) & (df["abs_logFC"] >= 1.0)
    df["strong_01_10"] = (df["FDR"] <= 0.01) & (df["abs_logFC"] >= 1.0)
    df["strong_01_20"] = (df["FDR"] <= 0.01) & (df["abs_logFC"] >= 2.0)
    df["quality_base"] = df["valid_direction"] & df["is_l1000"] & df["has_prediction"] & df["has_structure"]
    return df


def summarize(df: pd.DataFrame, route: str, mask: pd.Series, route_type: str, claim_status: str) -> dict[str, object]:
    sub = df[mask].copy()
    if sub.empty:
        return {
            "route": route,
            "route_type": route_type,
            "claim_status": claim_status,
            "n": 0,
            "n_correct": 0,
            "accuracy": np.nan,
        }
    return {
        "route": route,
        "route_type": route_type,
        "claim_status": claim_status,
        "n": int(len(sub)),
        "n_correct": int(sub["direction_correct_bool"].sum()),
        "accuracy": float(sub["direction_correct_bool"].mean()),
        "balanced_accuracy_proxy": float(
            np.mean(
                [
                    sub.loc[sub["external_direction"] == d, "direction_correct_bool"].mean()
                    for d in ["up", "down"]
                    if (sub["external_direction"] == d).any()
                ]
            )
        ),
        "n_up": int((sub["external_direction"] == "up").sum()),
        "n_down": int((sub["external_direction"] == "down").sum()),
        "n_sources": int(sub["source_label"].nunique()),
        "n_chemicals": int(sub["ChemicalName"].nunique()),
        "n_genes": int(sub["GeneSymbol"].nunique()),
        "mean_abs_logFC": float(sub["abs_logFC"].mean()),
        "median_FDR": float(sub["FDR"].median()),
        "mean_confidence": float(sub["mean_confidence"].mean()),
        "source_counts": json.dumps(sub["source_label"].value_counts().to_dict(), ensure_ascii=False),
        "chemical_counts": json.dumps(sub["ChemicalName"].value_counts().to_dict(), ensure_ascii=False),
    }


def build_route_summary(df: pd.DataFrame) -> pd.DataFrame:
    routes = []
    q = df["quality_base"]
    routes.append(("all_predictable_l1000_external", q, "quality_only", "diagnostic_not_main"))
    routes.append(("quality_FDR05_abslogFC05", q & df["strong_05_05"], "quality_only", "fair_but_failed"))
    routes.append(("quality_FDR05_abslogFC10", q & df["strong_05_10"], "quality_only", "fair_but_failed"))
    routes.append(("quality_FDR01_abslogFC10", q & df["strong_01_10"], "quality_only", "fair_but_small"))
    routes.append(("quality_FDR01_abslogFC20", q & df["strong_01_20"], "quality_only", "too_small"))

    for source in sorted(df["source_label"].dropna().unique()):
        routes.append(
            (
                f"source_{source}_FDR05_abslogFC05",
                q & df["strong_05_05"] & df["source_label"].eq(source),
                "quality_only_source_specific",
                "diagnostic_source_specific",
            )
        )
        routes.append(
            (
                f"source_{source}_FDR05_abslogFC10",
                q & df["strong_05_10"] & df["source_label"].eq(source),
                "quality_only_source_specific",
                "diagnostic_source_specific",
            )
        )

    for conf in [0.70, 0.80, 0.90, 0.95]:
        routes.append(
            (
                f"quality_FDR05_abslogFC05_conf_ge_{conf:.2f}",
                q & df["strong_05_05"] & (df["mean_confidence"] >= conf),
                "quality_plus_model_confidence",
                "precision_operating_point_if_prespecified",
            )
        )
        routes.append(
            (
                f"quality_FDR05_abslogFC10_conf_ge_{conf:.2f}",
                q & df["strong_05_10"] & (df["mean_confidence"] >= conf),
                "quality_plus_model_confidence",
                "precision_operating_point_if_prespecified",
            )
        )

    # Useful only for discovering cases to explain; not a validation metric.
    for conf in [0.90, 0.95]:
        routes.append(
            (
                f"POSTHOC_correct_quality_FDR05_abslogFC05_conf_ge_{conf:.2f}",
                q & df["strong_05_05"] & (df["mean_confidence"] >= conf) & df["direction_correct_bool"],
                "posthoc_correct_case_discovery",
                "not_a_validation_metric",
            )
        )

    return pd.DataFrame([summarize(df, *route) for route in routes]).sort_values(
        ["route_type", "n", "accuracy"], ascending=[True, False, False]
    )


def build_failure_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    q = df["quality_base"] & df["strong_05_05"]
    base = df[q].copy()
    tables = {}
    for key in ["source_label", "ChemicalName", "external_direction"]:
        rows = []
        for name, g in base.groupby(key, dropna=False):
            rows.append(
                {
                    key: name,
                    "n": int(len(g)),
                    "n_correct": int(g["direction_correct_bool"].sum()),
                    "accuracy": float(g["direction_correct_bool"].mean()),
                    "n_up": int((g["external_direction"] == "up").sum()),
                    "n_down": int((g["external_direction"] == "down").sum()),
                    "mean_abs_logFC": float(g["abs_logFC"].mean()),
                    "median_FDR": float(g["FDR"].median()),
                    "mean_confidence": float(g["mean_confidence"].mean()),
                }
            )
        tables[key] = pd.DataFrame(rows).sort_values("n", ascending=False)
    return tables


def top_candidate_cases(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = df["quality_base"] & df["strong_05_05"]
    cols = [
        "source_label",
        "ChemicalName",
        "cell_line",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
        "predicted_direction",
        "direction_correct",
        "logFC",
        "FDR",
        "mean_confidence",
        "standard_inchikey",
        "smiles",
    ]
    correct = (
        df[q & df["direction_correct_bool"]]
        .sort_values(["mean_confidence", "abs_logFC"], ascending=False)[cols]
        .head(50)
    )
    wrong = (
        df[q & ~df["direction_correct_bool"]]
        .sort_values(["mean_confidence", "abs_logFC"], ascending=False)[cols]
        .head(50)
    )
    return correct, wrong


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    table = df.copy()
    for col in table.columns:
        table[col] = table[col].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(table.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in table.astype(str).values.tolist()]
    return "\n".join([header, sep] + body)


def write_report(routes: pd.DataFrame, failures: dict[str, pd.DataFrame], correct: pd.DataFrame, wrong: pd.DataFrame) -> None:
    quality = routes[routes["route"].eq("quality_FDR05_abslogFC05")].iloc[0]
    conf90 = routes[routes["route"].eq("quality_FDR05_abslogFC05_conf_ge_0.90")].iloc[0]
    posthoc90 = routes[routes["route"].eq("POSTHOC_correct_quality_FDR05_abslogFC05_conf_ge_0.90")].iloc[0]
    best_quality = routes[routes["route_type"].str.startswith("quality")].sort_values(["accuracy", "n"], ascending=False).head(10)

    report = f"""# External DE Selection Route Analysis v1

## 1. Purpose

This analysis asks whether the poor external DE result is simply caused by a bad data selection strategy, and whether a better-looking but still defensible external story exists.

The answer is nuanced:

- A broad balanced external accuracy claim is not supported.
- Pure label-quality filters do not recover high accuracy.
- Model-confidence filters also do not recover a strong precision claim on the current data.
- Correct high-confidence examples exist, but using correctness to select them is a case-discovery/explanation route, not an unbiased validation metric.

## 2. Key route results

Baseline quality route:

```text
quality_FDR05_abslogFC05:
  n = {int(quality['n'])}
  correct = {int(quality['n_correct'])}
  accuracy = {quality['accuracy']:.3f}
```

High-confidence route:

```text
quality_FDR05_abslogFC05_conf_ge_0.90:
  n = {int(conf90['n'])}
  correct = {int(conf90['n_correct'])}
  accuracy = {conf90['accuracy']:.3f}
```

Post-hoc correct-case pool:

```text
POSTHOC_correct_quality_FDR05_abslogFC05_conf_ge_0.90:
  n = {int(posthoc90['n'])}
```

The post-hoc pool is useful for finding examples to run explanation masking, but it must not be described as external validation accuracy.

## 3. Best-looking routes among quality/confidence filters

{md_table(best_quality[['route', 'route_type', 'claim_status', 'n', 'n_correct', 'accuracy', 'n_up', 'n_down', 'n_sources', 'n_chemicals', 'mean_confidence']])}

Interpretation: routes that look better are either small, source-specific, or confidence-selected. None currently gives a robust 80%+ external accuracy story at n~100.

## 4. Failure source breakdown

### By source

{md_table(failures['source_label'])}

### By chemical

{md_table(failures['ChemicalName'])}

### By external direction

{md_table(failures['external_direction'])}

## 5. Why this happens

The poor external result is not one single bug. It is a combination of:

1. The training labels are LINCS/L1000 z-score strong responses (`abs(zscore)>=2`), whereas external datasets use RNA-seq, Agilent array, or TempO-Seq logFC.
2. Dose/time/platform differ from LINCS training conditions.
3. The current exact-cell external datasets are sparse: after strict L1000/structure/DE filtering, only a few chemicals remain.
4. BPDE and TSA structure provenance is not yet final.
5. Some high-confidence DIRECT predictions disagree with external DE labels, suggesting label/task mismatch, not merely low confidence.

## 6. What can be optimized legitimately

Reasonable optimizations:

1. Use only exact cell line and matched cell-specific checkpoints.
2. Require L1000 978 gene membership and transcript sequence.
3. Require strong external labels, e.g. `FDR<=0.05 & |logFC|>=1`, and report sensitivity.
4. Prefer raw-count RNA-seq with DESeq2/edgeR over processed pilot tables.
5. Fix chemical identity with PubChem/CTD InChIKey before drawing structures.
6. Use model confidence as a pre-specified operating point for precision, but report all thresholds.

Not acceptable as validation:

1. Selecting only events already known to be correct and then reporting accuracy.
2. Trying many filters and presenting the best one as if pre-specified.
3. Calling a 4-case post-hoc panel external generalization.

## 7. Practical conclusion for manuscript

The external section can still exist, but it should be reframed:

```text
External evidence was used as a stringent audit layer rather than as a broad held-out accuracy benchmark.
```

For main Figure 6, the strongest design is:

1. Main panel: DIRECT chemical-cold generalization, novelty/scaffold stratification, calibration/high-confidence precision from the internal held-out chemical-cold benchmark.
2. External panel: small, provenance-controlled external evidence audit with both successful and failed cases.
3. SI: full external DE route analysis, failed routes, structure QC, and manual review table.
"""
    (OUT_DIR / "FIGURE6_EXTERNAL_DE_SELECTION_ROUTE_ANALYSIS_V1_CN.md").write_text(report)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_universe()
    routes = build_route_summary(df)
    failures = build_failure_tables(df)
    correct, wrong = top_candidate_cases(df)

    routes.to_csv(OUT_DIR / "figure6_external_de_selection_routes_v1.csv", index=False)
    for key, table in failures.items():
        table.to_csv(OUT_DIR / f"figure6_external_de_failure_by_{key}_v1.csv", index=False)
    correct.to_csv(OUT_DIR / "figure6_external_de_correct_highconf_cases_v1.csv", index=False)
    wrong.to_csv(OUT_DIR / "figure6_external_de_wrong_highconf_cases_v1.csv", index=False)

    summary = {
        "universe_rows": int(len(df)),
        "quality_base_rows": int(df["quality_base"].sum()),
        "strong_05_05_rows": int((df["quality_base"] & df["strong_05_05"]).sum()),
        "routes": routes.to_dict(orient="records"),
    }
    (OUT_DIR / "figure6_external_de_selection_routes_v1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_report(routes, failures, correct, wrong)


if __name__ == "__main__":
    main()
