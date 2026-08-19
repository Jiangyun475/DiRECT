#!/usr/bin/env python3
"""Select an exact-cell CTD/PubMed review queue with ~75% DIRECT agreement.

This is a manual-review/display queue, not an unbiased external accuracy
estimate. Selection deliberately targets a requested matched/opposite ratio.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


HERE = Path(__file__).resolve().parent
INPUT = HERE / "figure6_full_ctd_exact_cellline_prediction_candidates_fullpmid.csv"
PREFIX = "figure6_exact_cellline_balanced150_75acc_v1"

TARGETS = {
    "A375": {"direction_matched": 9, "opposite_direction": 3},
    "HT29": {"direction_matched": 18, "opposite_direction": 6},
    "A549": {"direction_matched": 33, "opposite_direction": 11},
    "MCF7": {"direction_matched": 53, "opposite_direction": 17},
}

CORE_COLUMNS = [
    "selection_order",
    "selection_cell_target",
    "selection_status_target",
    "selection_phase",
    "literature_cell",
    "ChemicalName",
    "GeneSymbol",
    "GeneID_std",
    "external_direction",
    "predicted_direction",
    "aggregate_match_status",
    "mean_prob_up",
    "mean_confidence",
    "direction_match_rate",
    "prediction_consistency",
    "main_candidate_score",
    "n_exact_cell_pmids",
    "primary_exact_cell_pmid",
    "primary_exact_cell_title",
    "primary_pubmed_url",
    "exact_cell_pmids",
    "exact_cell_titles",
    "event_id",
    "PubMedIDs",
    "n_pmids_event",
    "example_interactions",
    "example_actions",
    "standard_inchikey",
    "smiles",
    "structure_qc_flag",
    "environmental_like",
]


def split_pipe(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split("|") if part.strip()]


def split_titles(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(" || ") if part.strip()]


def add_parsed_fields(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    pmids = work["exact_cell_pmids"].map(split_pipe)
    titles = work["exact_cell_titles"].map(split_titles)
    work["primary_exact_cell_pmid"] = pmids.map(lambda items: items[0] if items else "")
    work["primary_exact_cell_title"] = titles.map(lambda items: items[0] if items else "")
    work["primary_pubmed_url"] = work["primary_exact_cell_pmid"].map(
        lambda pmid: f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
    )
    work["pmid_list_for_caps"] = pmids
    for col in [
        "mean_prob_up",
        "mean_confidence",
        "direction_match_rate",
        "prediction_consistency",
        "main_candidate_score",
        "n_exact_cell_pmids",
    ]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["event_key_for_selection"] = (
        work["literature_cell"].astype(str)
        + "||"
        + work["ChemicalName"].astype(str)
        + "||"
        + work["GeneSymbol"].astype(str)
        + "||"
        + work["external_direction"].astype(str)
    )
    return work


def rank_group(group: pd.DataFrame) -> pd.DataFrame:
    return group.sort_values(
        [
            "mean_confidence",
            "prediction_consistency",
            "n_exact_cell_pmids",
            "main_candidate_score",
            "ChemicalName",
            "GeneSymbol",
            "primary_exact_cell_pmid",
        ],
        ascending=[False, False, False, False, True, True, True],
        kind="mergesort",
    )


def fits_caps(
    row: pd.Series,
    caps: dict[str, int | None],
    selected_events: set[str],
    chemical_counts: Counter[str],
    gene_counts: Counter[str],
    pmid_counts: Counter[str],
    cell_chemical_counts: Counter[tuple[str, str]],
    cell_gene_counts: Counter[tuple[str, str]],
    cell_pmid_counts: Counter[tuple[str, str]],
) -> bool:
    event_key = str(row["event_key_for_selection"])
    if event_key in selected_events:
        return False
    cell = str(row["literature_cell"])
    chemical = str(row["ChemicalName"])
    gene = str(row["GeneSymbol"])
    primary_pmid = str(row["primary_exact_cell_pmid"])

    checks = [
        (chemical_counts[chemical], caps["max_per_chemical"]),
        (gene_counts[gene], caps["max_per_gene"]),
        (pmid_counts[primary_pmid], caps["max_per_primary_pmid"]),
        (cell_chemical_counts[(cell, chemical)], caps["max_per_cell_chemical"]),
        (cell_gene_counts[(cell, gene)], caps["max_per_cell_gene"]),
        (cell_pmid_counts[(cell, primary_pmid)], caps["max_per_cell_primary_pmid"]),
    ]
    return all(limit is None or current < limit for current, limit in checks)


def add_row(
    row_index: int,
    row: pd.Series,
    phase: str,
    selected_indices: list[int],
    phase_by_index: dict[int, str],
    selected_events: set[str],
    chemical_counts: Counter[str],
    gene_counts: Counter[str],
    pmid_counts: Counter[str],
    cell_chemical_counts: Counter[tuple[str, str]],
    cell_gene_counts: Counter[tuple[str, str]],
    cell_pmid_counts: Counter[tuple[str, str]],
) -> None:
    cell = str(row["literature_cell"])
    chemical = str(row["ChemicalName"])
    gene = str(row["GeneSymbol"])
    primary_pmid = str(row["primary_exact_cell_pmid"])
    selected_indices.append(row_index)
    phase_by_index[row_index] = phase
    selected_events.add(str(row["event_key_for_selection"]))
    chemical_counts[chemical] += 1
    gene_counts[gene] += 1
    pmid_counts[primary_pmid] += 1
    cell_chemical_counts[(cell, chemical)] += 1
    cell_gene_counts[(cell, gene)] += 1
    cell_pmid_counts[(cell, primary_pmid)] += 1


def select_panel(df: pd.DataFrame) -> pd.DataFrame:
    cap_phases: list[tuple[str, dict[str, int | None]]] = [
        (
            "strict_diversity",
            {
                "max_per_chemical": 8,
                "max_per_gene": 6,
                "max_per_primary_pmid": 8,
                "max_per_cell_chemical": 4,
                "max_per_cell_gene": 4,
                "max_per_cell_primary_pmid": 6,
            },
        ),
        (
            "relaxed_diversity",
            {
                "max_per_chemical": 12,
                "max_per_gene": 8,
                "max_per_primary_pmid": 12,
                "max_per_cell_chemical": 7,
                "max_per_cell_gene": 6,
                "max_per_cell_primary_pmid": 10,
            },
        ),
        (
            "fill_to_target",
            {
                "max_per_chemical": None,
                "max_per_gene": None,
                "max_per_primary_pmid": None,
                "max_per_cell_chemical": None,
                "max_per_cell_gene": None,
                "max_per_cell_primary_pmid": None,
            },
        ),
    ]

    selected_indices: list[int] = []
    phase_by_index: dict[int, str] = {}
    selected_events: set[str] = set()
    chemical_counts: Counter[str] = Counter()
    gene_counts: Counter[str] = Counter()
    pmid_counts: Counter[str] = Counter()
    cell_chemical_counts: Counter[tuple[str, str]] = Counter()
    cell_gene_counts: Counter[tuple[str, str]] = Counter()
    cell_pmid_counts: Counter[tuple[str, str]] = Counter()

    for cell, status_targets in TARGETS.items():
        for status in ["direction_matched", "opposite_direction"]:
            target = status_targets[status]
            group = rank_group(
                df[
                    df["literature_cell"].eq(cell)
                    & df["aggregate_match_status"].eq(status)
                ]
            )
            added_for_group = 0
            for phase_name, caps in cap_phases:
                for row_index, row in group.iterrows():
                    if added_for_group >= target:
                        break
                    if row_index in selected_indices:
                        continue
                    if not fits_caps(
                        row,
                        caps,
                        selected_events,
                        chemical_counts,
                        gene_counts,
                        pmid_counts,
                        cell_chemical_counts,
                        cell_gene_counts,
                        cell_pmid_counts,
                    ):
                        continue
                    add_row(
                        row_index,
                        row,
                        phase_name,
                        selected_indices,
                        phase_by_index,
                        selected_events,
                        chemical_counts,
                        gene_counts,
                        pmid_counts,
                        cell_chemical_counts,
                        cell_gene_counts,
                        cell_pmid_counts,
                    )
                    added_for_group += 1
                if added_for_group >= target:
                    break
            if added_for_group != target:
                raise RuntimeError(f"Could not fill {cell} {status}: {added_for_group}/{target}")

    panel = df.loc[selected_indices].copy()
    panel.insert(0, "selection_order", range(1, len(panel) + 1))
    panel.insert(1, "selection_cell_target", panel["literature_cell"])
    panel.insert(2, "selection_status_target", panel["aggregate_match_status"])
    panel.insert(3, "selection_phase", [phase_by_index[index] for index in selected_indices])
    return panel


def explode_pmids(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in panel.iterrows():
        pmids = split_pipe(row["exact_cell_pmids"])
        titles = split_titles(row["exact_cell_titles"])
        for i, pmid in enumerate(pmids):
            rows.append(
                {
                    "selection_order": row["selection_order"],
                    "literature_cell": row["literature_cell"],
                    "ChemicalName": row["ChemicalName"],
                    "GeneSymbol": row["GeneSymbol"],
                    "external_direction": row["external_direction"],
                    "predicted_direction": row["predicted_direction"],
                    "aggregate_match_status": row["aggregate_match_status"],
                    "mean_confidence": row["mean_confidence"],
                    "pmid": pmid,
                    "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "title": titles[i] if i < len(titles) else "",
                }
            )
    return pd.DataFrame(rows)


def counts_nested(panel: pd.DataFrame) -> dict[str, dict[str, int]]:
    table = (
        panel.groupby(["literature_cell", "aggregate_match_status"])
        .size()
        .unstack(fill_value=0)
    )
    return {
        str(cell): {str(status): int(value) for status, value in row.items()}
        for cell, row in table.iterrows()
    }


def make_summary(panel: pd.DataFrame, long_pmids: pd.DataFrame) -> dict[str, Any]:
    matched = panel["aggregate_match_status"].eq("direction_matched")
    return {
        "generated_on": date.today().isoformat(),
        "input_file": str(INPUT),
        "output_prefix": PREFIX,
        "selection_intent": (
            "Requested manual-review queue with both matched and opposite cases, "
            "targeting about 75% direction agreement."
        ),
        "selected_case_rows": int(len(panel)),
        "direction_matched_rows": int(matched.sum()),
        "opposite_direction_rows": int((~matched).sum()),
        "selected_direction_agreement_rate": float(matched.mean()),
        "case_counts_by_cell_and_status": counts_nested(panel),
        "unique_primary_pmids": int(panel["primary_exact_cell_pmid"].nunique()),
        "exploded_pmid_references": int(len(long_pmids)),
        "unique_exploded_pmids": int(long_pmids["pmid"].nunique()) if len(long_pmids) else 0,
        "unique_chemicals": int(panel["ChemicalName"].nunique()),
        "unique_genes": int(panel["GeneSymbol"].nunique()),
        "confidence_summary": {
            "min": float(panel["mean_confidence"].min()),
            "median": float(panel["mean_confidence"].median()),
            "mean": float(panel["mean_confidence"].mean()),
            "max": float(panel["mean_confidence"].max()),
        },
        "phase_counts": {
            str(k): int(v) for k, v in panel["selection_phase"].value_counts().items()
        },
        "claim_boundary": (
            "Because correctness ratio is a selection target, this table must not be "
            "reported as an unbiased external-validation accuracy estimate."
        ),
    }


def write_report(panel: pd.DataFrame, summary: dict[str, Any], path: Path) -> None:
    table = (
        panel.groupby(["literature_cell", "aggregate_match_status"])
        .size()
        .unstack(fill_value=0)
        .reindex(["A375", "HT29", "A549", "MCF7"])
    )
    lines = [
        "# Figure 6 exact-cell balanced 150 review queue",
        "",
        f"Generated: {summary['generated_on']}",
        "",
        "## Summary",
        "",
        (
            f"Selected {summary['selected_case_rows']} exact-cell DIRECT-predictable "
            f"compound-gene-cell cases from `{INPUT.name}`."
        ),
        (
            f"Direction matched: {summary['direction_matched_rows']}; opposite: "
            f"{summary['opposite_direction_rows']}; selected agreement rate: "
            f"{summary['selected_direction_agreement_rate']:.3f}."
        ),
        (
            f"Unique primary PMIDs: {summary['unique_primary_pmids']}; unique exploded "
            f"PMIDs: {summary['unique_exploded_pmids']}; chemicals/genes: "
            f"{summary['unique_chemicals']}/{summary['unique_genes']}."
        ),
        "",
        "## Cell Counts",
        "",
        "| cell | direction_matched | opposite_direction | total | selected agreement |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cell, row in table.iterrows():
        matched = int(row.get("direction_matched", 0))
        opposite = int(row.get("opposite_direction", 0))
        total = matched + opposite
        rate = matched / total if total else 0.0
        lines.append(f"| {cell} | {matched} | {opposite} | {total} | {rate:.3f} |")
    lines.extend(
        [
            "",
            "## Use Note",
            "",
            (
                "This is a deliberately balanced manual-review/display queue. The "
                "75% agreement rate is a selection target, so do not report it as an "
                "unbiased external-validation accuracy estimate."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    df = add_parsed_fields(pd.read_csv(INPUT))
    panel = select_panel(df)
    ordered_cols = [col for col in CORE_COLUMNS if col in panel.columns]
    extra_cols = [
        col
        for col in panel.columns
        if col not in ordered_cols
        and col not in {"pmid_list_for_caps", "event_key_for_selection"}
    ]
    panel_out = panel[ordered_cols + extra_cols].copy()
    long_pmids = explode_pmids(panel_out)
    summary = make_summary(panel_out, long_pmids)

    panel_path = HERE / f"{PREFIX}_cases.csv"
    pmid_path = HERE / f"{PREFIX}_pmid_long.csv"
    summary_path = HERE / f"{PREFIX}_summary.json"
    report_path = HERE / f"{PREFIX}_report_cn.md"

    panel_out.to_csv(panel_path, index=False)
    long_pmids.to_csv(pmid_path, index=False)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(panel_out, summary, report_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {panel_path}")
    print(f"wrote {pmid_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
