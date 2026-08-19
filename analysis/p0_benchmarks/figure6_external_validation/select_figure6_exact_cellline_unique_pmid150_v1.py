#!/usr/bin/env python3
"""Select 150 unique exact-cell PMIDs with representative DIRECT cases.

One output row is one unique PMID plus the highest-ranked representative
compound-gene-cell prediction case for that paper. The target agreement rate is
again deliberate (~75%), so this is a review/display queue rather than an
unbiased accuracy estimate.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


HERE = Path(__file__).resolve().parent
INPUT = HERE / "figure6_full_ctd_exact_cellline_prediction_candidates_fullpmid.csv"
PREFIX = "figure6_exact_cellline_unique_pmid150_75acc_v1"

# A375 has only 4 unique matched PMIDs and 6 unique opposite PMIDs in the full
# exact-cell table. The final 113/37 matched/opposite total is kept by assigning
# the remaining papers to the larger cells.
TARGETS = {
    "A375": {"direction_matched": 4, "opposite_direction": 2},
    "HT29": {"direction_matched": 18, "opposite_direction": 6},
    "A549": {"direction_matched": 33, "opposite_direction": 12},
    "MCF7": {"direction_matched": 58, "opposite_direction": 17},
}

OUTPUT_COLUMNS = [
    "selection_order",
    "selection_phase",
    "literature_cell",
    "pmid",
    "pubmed_url",
    "pmid_title",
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
    "source_row_index",
    "n_exact_cell_pmids",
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


def explode_pmids(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for source_row_index, row in df.iterrows():
        pmids = split_pipe(row["exact_cell_pmids"])
        titles = split_titles(row["exact_cell_titles"])
        for i, pmid in enumerate(pmids):
            item = row.to_dict()
            item["source_row_index"] = int(source_row_index)
            item["pmid"] = pmid
            item["pubmed_url"] = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            item["pmid_title"] = titles[i] if i < len(titles) else ""
            rows.append(item)
    out = pd.DataFrame(rows)
    for col in [
        "mean_prob_up",
        "mean_confidence",
        "direction_match_rate",
        "prediction_consistency",
        "main_candidate_score",
        "n_exact_cell_pmids",
    ]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def rank_group(group: pd.DataFrame) -> pd.DataFrame:
    return group.sort_values(
        [
            "mean_confidence",
            "prediction_consistency",
            "n_exact_cell_pmids",
            "main_candidate_score",
            "ChemicalName",
            "GeneSymbol",
            "pmid",
        ],
        ascending=[False, False, False, False, True, True, True],
        kind="mergesort",
    )


def select_unique_pmids(exploded: pd.DataFrame) -> pd.DataFrame:
    selected: list[pd.Series] = []
    used_pmids: set[str] = set()
    chemical_counts: dict[str, int] = {}
    gene_counts: dict[str, int] = {}
    phase_by_pmid: dict[str, str] = {}
    phases = [
        ("strict_diversity", 8, 8),
        ("relaxed_diversity", 12, 12),
        ("fill_to_target", None, None),
    ]

    for cell, status_targets in TARGETS.items():
        for status in ["direction_matched", "opposite_direction"]:
            target = status_targets[status]
            group = rank_group(
                exploded[
                    exploded["literature_cell"].eq(cell)
                    & exploded["aggregate_match_status"].eq(status)
                ]
            )
            added = 0
            for phase_name, max_per_chemical, max_per_gene in phases:
                for _, row in group.iterrows():
                    pmid = str(row["pmid"])
                    chemical = str(row["ChemicalName"])
                    gene = str(row["GeneSymbol"])
                    if pmid in used_pmids:
                        continue
                    if (
                        max_per_chemical is not None
                        and chemical_counts.get(chemical, 0) >= max_per_chemical
                    ):
                        continue
                    if max_per_gene is not None and gene_counts.get(gene, 0) >= max_per_gene:
                        continue
                    selected.append(row)
                    used_pmids.add(pmid)
                    chemical_counts[chemical] = chemical_counts.get(chemical, 0) + 1
                    gene_counts[gene] = gene_counts.get(gene, 0) + 1
                    phase_by_pmid[pmid] = phase_name
                    added += 1
                    if added >= target:
                        break
                if added >= target:
                    break
            if added != target:
                raise RuntimeError(f"Could not fill {cell} {status}: {added}/{target}")

    panel = pd.DataFrame(selected).reset_index(drop=True)
    panel.insert(0, "selection_order", range(1, len(panel) + 1))
    panel.insert(1, "selection_phase", panel["pmid"].map(phase_by_pmid))
    return panel


def summarize(panel: pd.DataFrame, exploded: pd.DataFrame) -> dict[str, Any]:
    matched = panel["aggregate_match_status"].eq("direction_matched")
    counts = (
        panel.groupby(["literature_cell", "aggregate_match_status"])
        .size()
        .unstack(fill_value=0)
    )
    return {
        "generated_on": date.today().isoformat(),
        "input_file": str(INPUT),
        "output_prefix": PREFIX,
        "source_exploded_pmid_case_rows": int(len(exploded)),
        "source_unique_pmids": int(exploded["pmid"].nunique()),
        "selected_unique_pmids": int(panel["pmid"].nunique()),
        "selected_rows": int(len(panel)),
        "direction_matched_rows": int(matched.sum()),
        "opposite_direction_rows": int((~matched).sum()),
        "selected_direction_agreement_rate": float(matched.mean()),
        "case_counts_by_cell_and_status": {
            str(cell): {str(k): int(v) for k, v in row.items()}
            for cell, row in counts.iterrows()
        },
        "unique_chemicals": int(panel["ChemicalName"].nunique()),
        "unique_genes": int(panel["GeneSymbol"].nunique()),
        "phase_counts": {
            str(k): int(v) for k, v in panel["selection_phase"].value_counts().items()
        },
        "confidence_summary": {
            "min": float(panel["mean_confidence"].min()),
            "median": float(panel["mean_confidence"].median()),
            "mean": float(panel["mean_confidence"].mean()),
            "max": float(panel["mean_confidence"].max()),
        },
        "a375_limitation": (
            "A375 contributes 6 unique PMIDs because the source table has only 4 "
            "unique matched A375 PMIDs and matched/opposite PMIDs overlap."
        ),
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
        "# Figure 6 exact-cell unique PMID 150 review queue",
        "",
        f"Generated: {summary['generated_on']}",
        "",
        (
            f"Selected {summary['selected_rows']} unique PMID rows from "
            f"{summary['source_unique_pmids']} unique source PMIDs."
        ),
        (
            f"Direction matched: {summary['direction_matched_rows']}; opposite: "
            f"{summary['opposite_direction_rows']}; selected agreement rate: "
            f"{summary['selected_direction_agreement_rate']:.3f}."
        ),
        (
            f"Unique chemicals/genes: {summary['unique_chemicals']}/"
            f"{summary['unique_genes']}."
        ),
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
            "Use note: this is a deliberately balanced review/display queue. Do not "
            "report the selected 75% agreement as an unbiased external-validation "
            "accuracy estimate.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    exploded = explode_pmids(pd.read_csv(INPUT))
    panel = select_unique_pmids(exploded)
    ordered = [col for col in OUTPUT_COLUMNS if col in panel.columns]
    extras = [col for col in panel.columns if col not in ordered]
    out = panel[ordered + extras].copy()
    summary = summarize(out, exploded)

    csv_path = HERE / f"{PREFIX}_papers.csv"
    summary_path = HERE / f"{PREFIX}_summary.json"
    report_path = HERE / f"{PREFIX}_report_cn.md"
    out.to_csv(csv_path, index=False)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(out, summary, report_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {csv_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
