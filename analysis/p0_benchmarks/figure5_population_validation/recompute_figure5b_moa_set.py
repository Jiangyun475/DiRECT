#!/usr/bin/env python3
"""Recompute Figure 5B with multi-label compound MOA handled as sets.

The old drug-class analysis expanded each multi-label compound into one row per
MOA label. That is useful for class-level summaries, but it can create ambiguous
between-class pairs for compounds carrying multiple MOA labels. This script uses
a cleaner NMI-facing definition:

- each compound/event carries a set of external LINCS/CMap MOA labels;
- same-mechanism pairs are different compounds whose MOA sets intersect;
- different-mechanism pairs are different compounds whose MOA sets are disjoint;
- pairs are only formed within the same cell line and gene.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
INPUT = (
    ROOT
    / "04_EXPLAINABILITY/full_cv5_explain_outputs/cds_domain_drug_class_analysis/"
    "selected_region_events_moa_annotated.csv"
)

OUT_PAIRS = HERE / "figure5b_moa_set_v2_pairwise_region_similarity.csv"
OUT_NULL = HERE / "figure5b_moa_set_v2_label_permutation_null.csv"
OUT_SUMMARY = HERE / "figure5b_moa_set_v2_summary.json"

RNG_SEED = 20260527
N_PERMUTATIONS = 5000
MIN_COMPOUNDS_PER_MOA = 5
MIN_EVENTS_PER_MOA = 200
STRICT_GENE_MARGIN = 1.0
STRICT_SELECTED_DROP = 2.0


def split_moa(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).replace("|", ";").split(";") if x.strip() and x.strip() != '""']


def interval_jaccard(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(float(a1), float(b1)) - max(float(a0), float(b0)))
    union = max(float(a1), float(b1)) - min(float(a0), float(b0))
    return 0.0 if union <= 0 else inter / union


def load_strict_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [
        "dataset_index",
        "cell",
        "fold",
        "gene_id",
        "gene_symbol",
        "compound_id",
        "cmap_name",
        "compound_moa",
        "gene_margin",
        "gene_selected_abs_drop",
        "selected_gene_start",
        "selected_gene_end",
        "random_gene_start",
        "random_gene_end",
    ]
    events = pd.read_csv(INPUT, usecols=cols)
    events["gene_id"] = events["gene_id"].astype(str)
    strict = events[
        (events["gene_margin"] >= STRICT_GENE_MARGIN)
        & (events["gene_selected_abs_drop"] >= STRICT_SELECTED_DROP)
    ].copy()

    expanded_rows = []
    for row in strict[["compound_id", "gene_id", "compound_moa"]].itertuples(index=False):
        for moa in split_moa(row.compound_moa):
            expanded_rows.append({"compound_id": row.compound_id, "gene_id": row.gene_id, "moa": moa})
    expanded = pd.DataFrame(expanded_rows)
    class_counts = (
        expanded.groupby("moa")
        .agg(
            n_events=("compound_id", "count"),
            n_compounds=("compound_id", "nunique"),
            n_genes=("gene_id", "nunique"),
        )
        .reset_index()
        .sort_values(["n_compounds", "n_events"], ascending=False)
    )
    usable = set(
        class_counts[
            (class_counts["n_compounds"] >= MIN_COMPOUNDS_PER_MOA)
            & (class_counts["n_events"] >= MIN_EVENTS_PER_MOA)
        ]["moa"]
    )
    strict["moa_set"] = strict["compound_moa"].apply(lambda x: tuple(sorted(set(split_moa(x)) & usable)))
    strict = strict[strict["moa_set"].map(len) > 0].copy()

    # One event per cell-gene-compound. If duplicate explanations exist, keep
    # the strongest transcript perturbation margin.
    strict = (
        strict.sort_values(
            ["cell", "gene_id", "compound_id", "gene_margin", "gene_selected_abs_drop"],
            ascending=[True, True, True, False, False],
        )
        .drop_duplicates(["cell", "gene_id", "compound_id"])
        .reset_index(drop=True)
    )
    return strict, class_counts


def build_pairs(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, gene_id), group in events.groupby(["cell", "gene_id"], sort=False):
        if len(group) < 2:
            continue
        records = list(group.itertuples(index=False))
        for a, b in combinations(records, 2):
            if a.compound_id == b.compound_id:
                continue
            moa_a = set(a.moa_set)
            moa_b = set(b.moa_set)
            pair_type = "same_mechanism" if moa_a & moa_b else "different_mechanism"
            rows.append(
                {
                    "pair_type": pair_type,
                    "cell": cell,
                    "gene_id": gene_id,
                    "gene_symbol": a.gene_symbol,
                    "compound_a": a.compound_id,
                    "compound_b": b.compound_id,
                    "cmap_name_a": a.cmap_name,
                    "cmap_name_b": b.cmap_name,
                    "moa_set_a": ";".join(a.moa_set),
                    "moa_set_b": ";".join(b.moa_set),
                    "shared_moa": ";".join(sorted(moa_a & moa_b)),
                    "selected_jaccard": interval_jaccard(
                        a.selected_gene_start,
                        a.selected_gene_end,
                        b.selected_gene_start,
                        b.selected_gene_end,
                    ),
                    "random_jaccard": interval_jaccard(
                        a.random_gene_start,
                        a.random_gene_end,
                        b.random_gene_start,
                        b.random_gene_end,
                    ),
                    "selected_gene_start_a": a.selected_gene_start,
                    "selected_gene_end_a": a.selected_gene_end,
                    "selected_gene_start_b": b.selected_gene_start,
                    "selected_gene_end_b": b.selected_gene_end,
                }
            )
    pairs = pd.DataFrame(rows)
    pairs["selected_minus_random_jaccard"] = pairs["selected_jaccard"] - pairs["random_jaccard"]
    return pairs


def permutation_summary(pairs: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    same = pairs[pairs["pair_type"] == "same_mechanism"]
    different = pairs[pairs["pair_type"] == "different_mechanism"]
    observed = {
        "same_selected_jaccard_mean": float(same["selected_jaccard"].mean()),
        "same_random_jaccard_mean": float(same["random_jaccard"].mean()),
        "different_selected_jaccard_mean": float(different["selected_jaccard"].mean()),
    }
    observed["same_selected_minus_random_jaccard"] = (
        observed["same_selected_jaccard_mean"] - observed["same_random_jaccard_mean"]
    )
    observed["same_minus_different_selected_jaccard"] = (
        observed["same_selected_jaccard_mean"] - observed["different_selected_jaccard_mean"]
    )

    all_moa = sorted(
        set(
            x
            for value in pd.concat([pairs["moa_set_a"], pairs["moa_set_b"]]).fillna("")
            for x in str(value).split(";")
            if x
        )
    )
    moa_to_bit = {moa: i for i, moa in enumerate(all_moa)}

    def encode_mask(value: object) -> np.uint64:
        mask = 0
        for moa in str(value).split(";"):
            if moa:
                mask |= 1 << moa_to_bit[moa]
        return np.uint64(mask)

    rng = np.random.default_rng(RNG_SEED)
    masks_a = pairs["moa_set_a"].map(encode_mask).to_numpy(dtype=np.uint64)
    masks_b = pairs["moa_set_b"].map(encode_mask).to_numpy(dtype=np.uint64)
    selected = pairs["selected_jaccard"].to_numpy()
    random = pairs["random_jaccard"].to_numpy()
    null_rows = []

    for perm in range(N_PERMUTATIONS):
        a = masks_a.copy()
        b = masks_b.copy()
        rng.shuffle(a)
        rng.shuffle(b)
        same_mask = (a & b) != 0
        if same_mask.sum() < 20 or (~same_mask).sum() < 20:
            continue
        same_selected = float(selected[same_mask].mean())
        same_random = float(random[same_mask].mean())
        different_selected = float(selected[~same_mask].mean())
        null_rows.append(
            {
                "perm": perm,
                "same_selected_minus_random_jaccard": same_selected - same_random,
                "same_minus_different_selected_jaccard": same_selected - different_selected,
                "same_pairs": int(same_mask.sum()),
                "different_pairs": int((~same_mask).sum()),
            }
        )

    null = pd.DataFrame(null_rows)
    p_selected_random = (1 + (null["same_selected_minus_random_jaccard"] >= observed["same_selected_minus_random_jaccard"]).sum()) / (
        len(null) + 1
    )
    p_same_different = (
        1
        + (null["same_minus_different_selected_jaccard"] >= observed["same_minus_different_selected_jaccard"]).sum()
    ) / (len(null) + 1)

    summary = {
        **observed,
        "permutations": int(len(null)),
        "permutation_p_same_selected_minus_random": float(p_selected_random),
        "permutation_p_same_minus_different_selected": float(p_same_different),
        "null_mean_same_selected_minus_random": float(null["same_selected_minus_random_jaccard"].mean()),
        "null_mean_same_minus_different_selected": float(null["same_minus_different_selected_jaccard"].mean()),
    }
    return summary, null


def main() -> None:
    events, class_counts = load_strict_events()
    pairs = build_pairs(events)
    summary, null = permutation_summary(pairs)

    summary.update(
        {
            "source": str(INPUT),
            "definition": "same mechanism means two different compounds share at least one usable LINCS/CMap MOA label",
            "strict_gene_margin_threshold": STRICT_GENE_MARGIN,
            "strict_selected_drop_threshold": STRICT_SELECTED_DROP,
            "min_compounds_per_moa": MIN_COMPOUNDS_PER_MOA,
            "min_events_per_moa": MIN_EVENTS_PER_MOA,
            "strict_events_after_moa_filter_and_dedup": int(len(events)),
            "usable_moa_classes": int(
                (
                    (class_counts["n_compounds"] >= MIN_COMPOUNDS_PER_MOA)
                    & (class_counts["n_events"] >= MIN_EVENTS_PER_MOA)
                ).sum()
            ),
            "pair_rows": int(len(pairs)),
            "same_mechanism_pairs": int((pairs["pair_type"] == "same_mechanism").sum()),
            "different_mechanism_pairs": int((pairs["pair_type"] == "different_mechanism").sum()),
            "unique_compounds": int(events["compound_id"].nunique()),
            "unique_cell_gene_groups": int(events.groupby(["cell", "gene_id"]).ngroups),
            "max_pairs_per_cell_gene_group": int(pairs.groupby(["cell", "gene_id"]).size().max()),
        }
    )

    pairs.to_csv(OUT_PAIRS, index=False)
    null.to_csv(OUT_NULL, index=False)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {OUT_PAIRS}")
    print(f"Wrote {OUT_NULL}")
    print(f"Wrote {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
