#!/usr/bin/env python3
"""Two-denominator ChEMBL audit for Figure 5.

Part 1: DIRECT -> ChEMBL traceability.
    Denominator is all high-confidence DIRECT compound-structure rows assigned
    to a selected-fragment cluster.

Part 2: ChEMBL-conditioned DIRECT nomination audit.
    Denominator is the ChEMBL exact-matched subset within the DIRECT
    high-confidence explanation universe. This does not claim full ChEMBL
    recall because the available Figure 5 table is already filtered to
    high-confidence correct DIRECT explanations; it asks how DIRECT nominations
    distribute inside the ChEMBL-traceable chemical space.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
SEARCH = OUT / "cluster_strategy_search_v1"
AUDIT = OUT / "chembl_conditioned_audit_v1"
AUDIT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from search_cluster_strategies_v1 import assign_events, load_events, make_item_table, relabel_clusters, strategies  # noqa: E402


PRIMARY_STRATEGY = "frag_butina_cut050_min20"


def dump_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def response_log_or(up: int, down: int, total_up: int, total_down: int) -> dict:
    other_up = total_up - up
    other_down = total_down - down
    _, p = fisher_exact([[up, down], [other_up, other_down]])
    log_or = np.log(((up + 0.5) / (down + 0.5)) / ((other_up + 0.5) / (other_down + 0.5)))
    se = np.sqrt(1 / (up + 0.5) + 1 / (down + 0.5) + 1 / (other_up + 0.5) + 1 / (other_down + 0.5))
    return {
        "chembl_subset_log_or_up": float(log_or),
        "chembl_subset_log_or_low": float(log_or - 1.96 * se),
        "chembl_subset_log_or_high": float(log_or + 1.96 * se),
        "chembl_subset_fisher_p": float(p),
    }


def bh_q(values: pd.Series) -> pd.Series:
    order = np.argsort(values.to_numpy())
    ranked = values.to_numpy()[order]
    m = len(ranked)
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return pd.Series(out, index=values.index)


def structure_count(df: pd.DataFrame) -> int:
    return int(df.drop_duplicates(["compound_id", "standard_inchikey"]).shape[0])


def exact_structure_count(df: pd.DataFrame) -> int:
    return int(df[df["chembl_exact_mapped"]].drop_duplicates(["compound_id", "standard_inchikey"]).shape[0])


def prepare_assignments(strategy_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = {s.name: s for s in strategies()}[strategy_name]
    events = load_events()
    items = relabel_clusters(make_item_table(events, spec))
    mapped = assign_events(events, items, spec)
    return events, mapped


def build_tables(strategy_name: str = PRIMARY_STRATEGY) -> dict:
    events, mapped = prepare_assignments(strategy_name)
    clusters = pd.read_csv(SEARCH / f"{strategy_name}_clusters.csv")
    clusters["bh_q"] = bh_q(clusters["fisher_p"])
    strict = pd.read_csv(SEARCH / f"{strategy_name}_strict_interpretable_panel_candidates.csv")
    selected_cluster_labels = strict["cluster_label"].tolist()

    # Part 1: DIRECT-denominator traceability.
    part1_rows = []
    for cluster_label, group in mapped.groupby("cluster_label"):
        row = {
            "strategy": strategy_name,
            "cluster_label": cluster_label,
            "direct_event_rows": int(len(group)),
            "direct_unique_structures": structure_count(group),
            "chembl_exact_structures": exact_structure_count(group),
            "chembl_exact_event_rows": int(group["chembl_exact_mapped"].sum()),
        }
        row["direct_to_chembl_structure_rate"] = row["chembl_exact_structures"] / max(row["direct_unique_structures"], 1)
        row["direct_to_chembl_event_rate"] = row["chembl_exact_event_rows"] / max(row["direct_event_rows"], 1)
        part1_rows.append(row)
    part1 = pd.DataFrame(part1_rows)
    part1 = part1.merge(
        clusters[
            [
                "cluster_label",
                "n_events",
                "up_fraction",
                "log_odds_ratio_up",
                "log_or_low",
                "log_or_high",
                "fisher_p",
                "bh_q",
                "dominant_family",
                "dominant_family_fraction",
                "interpretable_family",
                "representative_item",
            ]
        ],
        on="cluster_label",
        how="left",
    )
    part1 = part1.sort_values("direct_event_rows", ascending=False)

    # Part 2: ChEMBL-conditioned audit.
    exact = mapped[mapped["chembl_exact_mapped"]].copy()
    exact_total_structures = structure_count(exact)
    exact_total_events = int(len(exact))
    exact_total_up = int((exact["label"] == 1).sum())
    exact_total_down = int((exact["label"] == 0).sum())
    all_total_up = int((mapped["label"] == 1).sum())
    all_total_down = int((mapped["label"] == 0).sum())

    family_exact_den = (
        exact.drop_duplicates(["selected_family_primary", "compound_id", "standard_inchikey"])
        .groupby("selected_family_primary")
        .size()
        .rename("chembl_exact_structures_in_family")
        .reset_index()
    )
    family_exact_event_den = (
        exact.groupby("selected_family_primary")
        .size()
        .rename("chembl_exact_events_in_family")
        .reset_index()
    )
    family_direction_den = (
        exact.drop_duplicates(["selected_family_primary", "label", "compound_id", "standard_inchikey"])
        .groupby(["selected_family_primary", "label"])
        .size()
        .rename("chembl_exact_structures_in_family_direction")
        .reset_index()
    )

    part2_rows = []
    for cluster_label, group in exact.groupby("cluster_label"):
        all_group = mapped[mapped["cluster_label"].eq(cluster_label)]
        up = int((group["label"] == 1).sum())
        down = int((group["label"] == 0).sum())
        dominant_family = str(all_group["selected_family_primary"].value_counts().index[0])
        dominant_direction_label = int(1 if clusters.loc[clusters["cluster_label"].eq(cluster_label), "log_odds_ratio_up"].iloc[0] > 0 else 0)
        row = {
            "strategy": strategy_name,
            "cluster_label": cluster_label,
            "dominant_family": dominant_family,
            "dominant_direction": "up" if dominant_direction_label == 1 else "down",
            "chembl_exact_event_rows_in_cluster": int(len(group)),
            "chembl_exact_structures_in_cluster": structure_count(group),
            "chembl_exact_up_events_in_cluster": up,
            "chembl_exact_down_events_in_cluster": down,
            "chembl_conditioned_event_share": int(len(group)) / max(exact_total_events, 1),
            "chembl_conditioned_structure_share": structure_count(group) / max(exact_total_structures, 1),
        }
        row.update(response_log_or(up, down, exact_total_up, exact_total_down))
        family_struct_den = family_exact_den.loc[
            family_exact_den["selected_family_primary"].eq(dominant_family),
            "chembl_exact_structures_in_family",
        ]
        family_event_den = family_exact_event_den.loc[
            family_exact_event_den["selected_family_primary"].eq(dominant_family),
            "chembl_exact_events_in_family",
        ]
        direction_den = family_direction_den.loc[
            family_direction_den["selected_family_primary"].eq(dominant_family)
            & family_direction_den["label"].eq(dominant_direction_label),
            "chembl_exact_structures_in_family_direction",
        ]
        cluster_dominant_family = group[group["selected_family_primary"].eq(dominant_family)]
        cluster_same_family_same_direction = cluster_dominant_family[
            cluster_dominant_family["label"].eq(dominant_direction_label)
        ]
        row["chembl_exact_structures_in_dominant_family"] = int(family_struct_den.iloc[0]) if len(family_struct_den) else 0
        row["chembl_exact_events_in_dominant_family"] = int(family_event_den.iloc[0]) if len(family_event_den) else 0
        row["chembl_exact_structures_in_cluster_dominant_family"] = structure_count(cluster_dominant_family)
        row["chembl_family_structure_capture_rate"] = row["chembl_exact_structures_in_cluster_dominant_family"] / max(
            row["chembl_exact_structures_in_dominant_family"], 1
        )
        row["chembl_family_event_capture_rate"] = row["chembl_exact_event_rows_in_cluster"] / max(
            row["chembl_exact_events_in_dominant_family"], 1
        )
        row["chembl_exact_structures_in_family_same_direction"] = int(direction_den.iloc[0]) if len(direction_den) else 0
        row["chembl_exact_structures_in_cluster_same_family_same_direction"] = structure_count(cluster_same_family_same_direction)
        row["chembl_family_direction_structure_capture_rate"] = row["chembl_exact_structures_in_cluster_same_family_same_direction"] / max(
            row["chembl_exact_structures_in_family_same_direction"], 1
        )
        part2_rows.append(row)

    part2 = pd.DataFrame(part2_rows).merge(
        clusters[
            [
                "cluster_label",
                "n_events",
                "up_fraction",
                "log_odds_ratio_up",
                "log_or_low",
                "log_or_high",
                "fisher_p",
                "bh_q",
                "dominant_family_fraction",
                "interpretable_family",
                "representative_item",
            ]
        ],
        on="cluster_label",
        how="left",
    )
    part2 = part2.sort_values("chembl_exact_event_rows_in_cluster", ascending=False)

    candidate_part1 = part1[part1["cluster_label"].isin(selected_cluster_labels)].copy()
    candidate_part2 = part2[part2["cluster_label"].isin(selected_cluster_labels)].copy()
    candidate_combined = candidate_part1.merge(
        candidate_part2[
            [
                "cluster_label",
                "dominant_direction",
                "chembl_exact_structures_in_cluster",
                "chembl_conditioned_structure_share",
                "chembl_exact_structures_in_dominant_family",
                "chembl_exact_structures_in_cluster_dominant_family",
                "chembl_family_structure_capture_rate",
                "chembl_exact_structures_in_family_same_direction",
                "chembl_exact_structures_in_cluster_same_family_same_direction",
                "chembl_family_direction_structure_capture_rate",
                "chembl_subset_log_or_up",
                "chembl_subset_log_or_low",
                "chembl_subset_log_or_high",
            ]
        ],
        on="cluster_label",
        how="left",
        suffixes=("_direct_denominator", "_chembl_conditioned"),
    )

    summary = {
        "strategy": strategy_name,
        "available_prediction_scope": "high-confidence correct DIRECT explanation events only; not full prediction recall",
        "part1_question": "Among all DIRECT high-confidence structures assigned to a cluster, how many exact-match ChEMBL?",
        "part2_question": "Within the ChEMBL exact-matched subset of the DIRECT explanation universe, how much of each family/direction is captured by the nominated cluster?",
        "mapped_events": int(len(mapped)),
        "mapped_unique_structures": structure_count(mapped),
        "mapped_chembl_exact_structures": exact_structure_count(mapped),
        "mapped_chembl_exact_event_rows": int(mapped["chembl_exact_mapped"].sum()),
        "direct_to_chembl_structure_rate": exact_structure_count(mapped) / max(structure_count(mapped), 1),
        "direct_to_chembl_event_rate": int(mapped["chembl_exact_mapped"].sum()) / max(len(mapped), 1),
        "chembl_conditioned_total_event_rows": exact_total_events,
        "chembl_conditioned_total_structures": exact_total_structures,
        "chembl_conditioned_up_events": exact_total_up,
        "chembl_conditioned_down_events": exact_total_down,
        "all_mapped_up_events": all_total_up,
        "all_mapped_down_events": all_total_down,
        "selected_panel_clusters": selected_cluster_labels,
    }

    part1.to_csv(AUDIT / f"{strategy_name}_part1_direct_to_chembl_by_cluster.csv", index=False)
    part2.to_csv(AUDIT / f"{strategy_name}_part2_chembl_conditioned_by_cluster.csv", index=False)
    candidate_combined.to_csv(AUDIT / f"{strategy_name}_two_denominator_panel_candidates.csv", index=False)
    family_exact_den.merge(family_exact_event_den, on="selected_family_primary", how="outer").to_csv(
        AUDIT / f"{strategy_name}_chembl_conditioned_family_denominators.csv", index=False
    )
    dump_json(AUDIT / f"{strategy_name}_two_denominator_summary.json", summary)
    return summary


def main() -> None:
    summary = build_tables(PRIMARY_STRATEGY)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote two-denominator audit to {AUDIT}")


if __name__ == "__main__":
    main()
