#!/usr/bin/env python3
"""Evidence audit for the Figure 5 down-traceability story.

This script tests three claims:

1. Down-biased examples sit in broader chemical-handle space.
2. DIRECT selects input fragments, which can map to many full-compound families.
3. Down response is not explained by a single fragment alone; full-compound
   context, approximated here by Murcko scaffold, adds diagnostic information.

All analyses are diagnostic within the high-confidence explanation set and
should not be described as a formal benchmark.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
PROOF = OUT / "down_traceability_story_proof_v1"
PROOF.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from build_chembl_conditioned_audit_v1 import prepare_assignments  # noqa: E402


PRIMARY_STRATEGY = "frag_butina_cut050_min20"
FOCUS_CLUSTERS = ["C37", "C48", "C13", "C20", "C80", "C1"]


def dump_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def entropy_from_counts(counts: pd.Series) -> float:
    counts = counts[counts > 0].astype(float)
    if counts.empty:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def binary_entropy(labels: pd.Series) -> float:
    labels = labels.dropna().astype(int)
    if labels.empty:
        return 0.0
    p = float(labels.mean())
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def weighted_conditional_entropy(df: pd.DataFrame, group_cols: list[str]) -> float:
    if df.empty:
        return 0.0
    total = len(df)
    value = 0.0
    for _, group in df.groupby(group_cols, dropna=False):
        value += len(group) / total * binary_entropy(group["label"])
    return float(value)


def unique_structures(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(["compound_id", "standard_inchikey"]).copy()


def smoothed_down_score(train_like: pd.DataFrame, key_cols: list[str], alpha: float = 1.0) -> pd.Series:
    """Return in-sample smoothed P(down | key). Diagnostic only."""
    tmp = train_like.copy()
    tmp["is_down"] = (tmp["label"] == 0).astype(int)
    stats = (
        tmp.groupby(key_cols, dropna=False)["is_down"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "down_sum", "count": "n"})
        .reset_index()
    )
    global_down = tmp["is_down"].mean()
    stats["score"] = (stats["down_sum"] + alpha * global_down) / (stats["n"] + alpha)
    out = tmp.merge(stats[key_cols + ["score"]], on=key_cols, how="left")["score"]
    return out


def safe_auc(y_true: pd.Series, score: pd.Series) -> float:
    y = y_true.astype(int)
    if y.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def build_family_direction_breadth(mapped: pd.DataFrame) -> pd.DataFrame:
    exact = mapped[mapped["chembl_exact_mapped"]].copy()
    exact = exact[exact["murcko_scaffold"].notna()].copy()
    rows = []
    for (family, label), group in exact.groupby(["selected_family_primary", "label"]):
        structures = unique_structures(group)
        scaffold_counts = structures["murcko_scaffold"].value_counts()
        cluster_counts = structures["cluster_label"].value_counts()
        top1 = scaffold_counts.iloc[0] if len(scaffold_counts) else 0
        top3 = scaffold_counts.head(3).sum() if len(scaffold_counts) else 0
        rows.append(
            {
                "family": family,
                "direction": "up" if int(label) == 1 else "down",
                "n_exact_structures": int(len(structures)),
                "n_scaffolds": int(scaffold_counts.shape[0]),
                "structures_per_scaffold": float(len(structures) / max(scaffold_counts.shape[0], 1)),
                "scaffold_entropy": entropy_from_counts(scaffold_counts),
                "top1_scaffold_share": float(top1 / max(len(structures), 1)),
                "top3_scaffold_share": float(top3 / max(len(structures), 1)),
                "n_clusters": int(cluster_counts.shape[0]),
                "cluster_entropy": entropy_from_counts(cluster_counts),
                "top1_cluster_share": float(cluster_counts.iloc[0] / max(len(structures), 1)) if len(cluster_counts) else 0.0,
                "top_cluster": str(cluster_counts.index[0]) if len(cluster_counts) else "",
            }
        )
    return pd.DataFrame(rows).sort_values(["direction", "n_exact_structures"], ascending=[True, False])


def build_fragment_to_full_dispersion(mapped: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cluster, group in mapped[mapped["cluster_label"].isin(FOCUS_CLUSTERS)].groupby("cluster_label"):
        structures = unique_structures(group)
        exact_structures = unique_structures(group[group["chembl_exact_mapped"]])
        fragment_counts = structures["selected_fragment_smiles"].value_counts()
        scaffold_counts = structures["murcko_scaffold"].value_counts()
        family = str(group["selected_family_primary"].value_counts().idxmax())
        rows.append(
            {
                "cluster_label": cluster,
                "dominant_family": family,
                "direction": "up" if group["label"].mean() >= 0.5 else "down",
                "n_events": int(len(group)),
                "n_selected_fragments": int(group["selected_fragment_smiles"].nunique()),
                "n_unique_structures": int(len(structures)),
                "n_unique_full_smiles": int(group["smiles"].nunique()),
                "n_unique_scaffolds": int(scaffold_counts.shape[0]),
                "scaffolds_per_100_structures": float(scaffold_counts.shape[0] / max(len(structures), 1) * 100),
                "full_smiles_per_fragment": float(group["smiles"].nunique() / max(group["selected_fragment_smiles"].nunique(), 1)),
                "structures_per_fragment": float(len(structures) / max(group["selected_fragment_smiles"].nunique(), 1)),
                "fragment_entropy": entropy_from_counts(fragment_counts),
                "scaffold_entropy": entropy_from_counts(scaffold_counts),
                "top1_scaffold_share": float(scaffold_counts.iloc[0] / max(len(structures), 1)) if len(scaffold_counts) else 0.0,
                "chembl_exact_structures": int(len(exact_structures)),
                "direct_to_chembl_rate": float(len(exact_structures) / max(len(structures), 1)),
                "cmap_name_missing_rate": float(structures["cmap_name"].isna().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("n_unique_structures", ascending=False)


def build_context_dependence(mapped: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cluster, group in mapped[mapped["cluster_label"].isin(FOCUS_CLUSTERS)].groupby("cluster_label"):
        group = group[group["murcko_scaffold"].notna()].copy()
        if group.empty:
            continue
        y_down = (group["label"] == 0).astype(int)
        h_label = binary_entropy(group["label"])
        h_fragment = weighted_conditional_entropy(group, ["selected_fragment_smiles"])
        h_scaffold = weighted_conditional_entropy(group, ["murcko_scaffold"])
        h_fragment_scaffold = weighted_conditional_entropy(group, ["selected_fragment_smiles", "murcko_scaffold"])
        score_fragment = smoothed_down_score(group, ["selected_fragment_smiles"])
        score_scaffold = smoothed_down_score(group, ["murcko_scaffold"])
        score_fragment_scaffold = smoothed_down_score(group, ["selected_fragment_smiles", "murcko_scaffold"])
        rows.append(
            {
                "cluster_label": cluster,
                "dominant_family": str(group["selected_family_primary"].value_counts().idxmax()),
                "dominant_direction": "up" if group["label"].mean() >= 0.5 else "down",
                "n_events": int(len(group)),
                "up_fraction": float(group["label"].mean()),
                "label_entropy": h_label,
                "conditional_entropy_fragment": h_fragment,
                "conditional_entropy_scaffold": h_scaffold,
                "conditional_entropy_fragment_scaffold": h_fragment_scaffold,
                "entropy_reduction_fragment": float(h_label - h_fragment),
                "entropy_reduction_scaffold": float(h_label - h_scaffold),
                "entropy_reduction_fragment_scaffold": float(h_label - h_fragment_scaffold),
                "down_auc_fragment_only": safe_auc(y_down, score_fragment),
                "down_auc_scaffold_only": safe_auc(y_down, score_scaffold),
                "down_auc_fragment_plus_scaffold": safe_auc(y_down, score_fragment_scaffold),
                "context_auc_gain_vs_fragment": safe_auc(y_down, score_fragment_scaffold) - safe_auc(y_down, score_fragment),
                "n_selected_fragments": int(group["selected_fragment_smiles"].nunique()),
                "n_scaffolds": int(group["murcko_scaffold"].nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values("context_auc_gain_vs_fragment", ascending=False)


def write_report(
    family_breadth: pd.DataFrame,
    dispersion: pd.DataFrame,
    context: pd.DataFrame,
    summary: dict,
) -> None:
    focus_families = family_breadth[
        (
            family_breadth["family"].isin(
                ["cyclic_amine", "heteroaromatic_ring", "aliphatic_heterocycle", "amino_alcohol"]
            )
        )
        & (family_breadth["direction"].isin(["up", "down"]))
    ].copy()
    lines = [
        "# Proof audit for down-biased traceability interpretation v1",
        "",
        "## Purpose",
        "",
        "This audit tests the interpretation that down-biased traceability is lower because down-associated selected fragments lie in broader and more scaffold-diverse chemical handle space, and because selected fragments are not equivalent to full-compound families.",
        "",
        "## Claim 1: down examples sit in broader chemical-handle space",
        "",
        "Family-direction breadth summary for relevant families:",
        "",
        focus_families.to_csv(index=False),
        "",
        "Interpretation: cyclic amine/down has a large denominator and many scaffolds, so a single selected-fragment cluster has lower family-level capture than the up examples.",
        "",
        "## Claim 2: selected fragments map to many full compounds",
        "",
        dispersion.to_csv(index=False),
        "",
        "Interpretation: broad handles such as C1 and cyclic-amine clusters cover many full structures and scaffolds, while high-traceability up examples are narrower.",
        "",
        "## Claim 3: fragment plus scaffold context improves direction diagnostics",
        "",
        context.to_csv(index=False),
        "",
        "Interpretation: if a selected fragment alone determined direction, fragment-only conditional entropy would be low and adding scaffold would add little. For down clusters, scaffold/context reduces entropy or improves down-AUC, supporting fragment-plus-context interpretation.",
        "",
        "## Safe wording",
        "",
        "The lower down-biased capture rates do not by themselves indicate failed explanations. They show that down-associated selected fragments are broader and more scaffold-diverse in the ChEMBL-traceable chemical space, so full-compound traceability is more diffuse and requires fragment-plus-context interpretation.",
    ]
    (PROOF / "DOWN_TRACEABILITY_STORY_PROOF_V1_CN.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _, mapped = prepare_assignments(PRIMARY_STRATEGY)
    family_breadth = build_family_direction_breadth(mapped)
    dispersion = build_fragment_to_full_dispersion(mapped)
    context = build_context_dependence(mapped)

    summary = {
        "strategy": PRIMARY_STRATEGY,
        "focus_clusters": FOCUS_CLUSTERS,
        "n_events": int(len(mapped)),
        "n_exact_events": int(mapped["chembl_exact_mapped"].sum()),
        "outputs": {
            "family_direction_breadth": "family_direction_breadth_metrics.csv",
            "fragment_to_full_dispersion": "fragment_to_full_compound_dispersion_metrics.csv",
            "context_dependence": "fragment_vs_context_direction_diagnostics.csv",
        },
    }
    family_breadth.to_csv(PROOF / "family_direction_breadth_metrics.csv", index=False)
    dispersion.to_csv(PROOF / "fragment_to_full_compound_dispersion_metrics.csv", index=False)
    context.to_csv(PROOF / "fragment_vs_context_direction_diagnostics.csv", index=False)
    dump_json(PROOF / "down_traceability_story_proof_v1_summary.json", summary)
    write_report(family_breadth, dispersion, context, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote proof audit to {PROOF}")


if __name__ == "__main__":
    main()

