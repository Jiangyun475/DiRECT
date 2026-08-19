#!/usr/bin/env python3
"""Build redesigned Figure 5 inputs and fragment-clustering audits.

This script intentionally writes into the redesign folder only. It leaves the
legacy Figure 5 v6 files untouched.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.ML.Cluster import Butina
from scipy.stats import fisher_exact
from sklearn.cluster import AgglomerativeClustering


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
LEGACY = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
OUT.mkdir(parents=True, exist_ok=True)

HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/"
    "high_confidence_events_with_fragment_families.csv"
)
MOA_PAIRWISE = LEGACY / "figure5b_moa_set_v2_pairwise_region_similarity.csv"
MOA_SUMMARY = LEGACY / "figure5b_moa_set_v2_summary.json"
MOA_NULL = LEGACY / "figure5b_moa_set_v2_label_permutation_null.csv"
KLHL9 = LEGACY / "figure5_klhl9_glucocorticoid_cases.csv"
CHEMBL = LEGACY / "external_support_v2/chembl_expanded"

MAIN_CLUSTER_METHOD = "butina"
MAIN_RADIUS = 2
MAIN_BITS = 1024
MAIN_MIN_EVENTS = 20
MAIN_CUTOFF = 0.60


@dataclass(frozen=True)
class ClusterSpec:
    method: str
    radius: int
    bits: int
    min_events: int
    cutoff: float

    @property
    def name(self) -> str:
        cut = str(self.cutoff).replace(".", "p")
        return f"{self.method}_r{self.radius}_b{self.bits}_min{self.min_events}_cut{cut}"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_mol(smiles: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is not None:
        return mol
    mol = Chem.MolFromSmiles(str(smiles), sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # Several selected fragment strings are fragment-level pseudo-SMILES
        # that RDKit can fingerprint after partial parsing. Keep the molecule
        # object to match the legacy Figure 5 unsupervised audit.
        pass
    return mol


def load_events() -> pd.DataFrame:
    cols = [
        "event_id",
        "cell",
        "compound_id",
        "gene_id",
        "gene_symbol",
        "smiles",
        "label",
        "confidence",
        "prob",
        "gene_margin",
        "fragment_margin",
        "selected_gene_start",
        "selected_gene_end",
        "random_gene_start",
        "random_gene_end",
        "selected_fragment_smiles",
        "selected_family_primary",
        "selected_family_memberships",
        "cmap_name",
        "compound_moa",
    ]
    events = pd.read_csv(HIGH_CONF, usecols=cols)
    events = events.dropna(subset=["selected_fragment_smiles"]).copy()
    events["event_id"] = events["event_id"].astype(int)
    events["label"] = events["label"].astype(int)
    events["selected_fragment_smiles"] = events["selected_fragment_smiles"].astype(str)
    events["selected_family_primary"] = events["selected_family_primary"].fillna("unassigned").astype(str)
    return events


def build_fragment_table(events: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        events.groupby("selected_fragment_smiles")
        .agg(
            n_events=("event_id", "count"),
            up_fraction=("label", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_fragment_margin=("fragment_margin", "mean"),
            dominant_manual_family=("selected_family_primary", lambda s: s.value_counts().idxmax()),
        )
        .reset_index()
        .sort_values("n_events", ascending=False)
    )
    grouped["mol"] = grouped["selected_fragment_smiles"].map(safe_mol)
    grouped = grouped[grouped["mol"].notna()].copy().reset_index(drop=True)
    grouped["fragment_rank"] = np.arange(1, len(grouped) + 1)
    return grouped


def split_moa(text: str) -> list[str]:
    raw = str(text or "").strip()
    if not raw or raw.lower() == "nan":
        return []
    labels: list[str] = []
    for chunk in raw.replace("|", ";").split(";"):
        label = " ".join(chunk.strip().split())
        if label:
            labels.append(label)
    return sorted(set(labels))


def interval_jaccard(a0: float, a1: float, b0: float, b1: float) -> float:
    left = max(float(a0), float(b0))
    right = min(float(a1), float(b1))
    inter = max(0.0, right - left)
    union = max(float(a1), float(b1)) - min(float(a0), float(b0))
    return float(inter / union) if union > 0 else 0.0


def recompute_highconf_moa_pairwise(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    annotated = events[events["compound_moa"].fillna("").astype(str).str.len().gt(0)].copy()
    annotated["moa_labels_all"] = annotated["compound_moa"].map(split_moa)
    annotated = annotated[annotated["moa_labels_all"].map(bool)].copy()
    exploded = annotated[["event_id", "compound_id", "moa_labels_all"]].explode("moa_labels_all")
    label_stats = (
        exploded.groupby("moa_labels_all")
        .agg(n_events=("event_id", "nunique"), n_compounds=("compound_id", "nunique"))
        .reset_index()
    )
    usable = set(
        label_stats[
            (label_stats["n_compounds"] >= 5)
            & (label_stats["n_events"] >= 50)
        ]["moa_labels_all"]
    )
    annotated["moa_set"] = annotated["moa_labels_all"].map(lambda xs: tuple(x for x in xs if x in usable))
    annotated = annotated[annotated["moa_set"].map(bool)].copy()
    annotated = annotated.sort_values(["confidence", "gene_margin", "fragment_margin"], ascending=False)
    annotated = annotated.drop_duplicates(["cell", "gene_id", "compound_id"])

    rows = []
    rng = np.random.default_rng(7)
    max_pairs_per_group = 1000
    for (_, _), group in annotated.groupby(["cell", "gene_id"], sort=False):
        if len(group) < 2 or group["compound_id"].nunique() < 2:
            continue
        recs = list(group.itertuples(index=False))
        pair_indices = [(i, j) for i in range(len(recs)) for j in range(i + 1, len(recs))]
        if len(pair_indices) > max_pairs_per_group:
            chosen = rng.choice(len(pair_indices), size=max_pairs_per_group, replace=False)
            pair_indices = [pair_indices[int(k)] for k in chosen]
        for i, j in pair_indices:
            a = recs[i]
            b = recs[j]
            if a.compound_id == b.compound_id:
                continue
            shared = sorted(set(a.moa_set).intersection(b.moa_set))
            pair_type = "same_mechanism" if shared else "different_mechanism"
            rows.append(
                {
                    "pair_type": pair_type,
                    "cell": a.cell,
                    "gene_id": a.gene_id,
                    "gene_symbol": a.gene_symbol,
                    "compound_a": a.compound_id,
                    "compound_b": b.compound_id,
                    "cmap_name_a": a.cmap_name,
                    "cmap_name_b": b.cmap_name,
                    "moa_set_a": "; ".join(a.moa_set),
                    "moa_set_b": "; ".join(b.moa_set),
                    "shared_moa": "; ".join(shared),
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
    pairwise = pd.DataFrame(rows)
    if pairwise.empty or not pairwise["pair_type"].eq("same_mechanism").any():
        raise RuntimeError("High-confidence MOA pairwise table has no same-mechanism pairs")

    same = pairwise[pairwise["pair_type"].eq("same_mechanism")]
    diff = pairwise[pairwise["pair_type"].eq("different_mechanism")]
    summary = {
        "source": str(HIGH_CONF),
        "definition": "same mechanism means two high-confidence events in the same cell-gene group have compounds sharing at least one usable LINCS/CMap MOA label",
        "min_compounds_per_moa": 5,
        "min_events_per_moa": 50,
        "highconf_events_with_nonempty_moa": int(events["compound_moa"].fillna("").astype(str).str.len().gt(0).sum()),
        "strict_events_after_moa_filter_and_dedup": int(len(annotated)),
        "usable_moa_classes": int(len(usable)),
        "pair_rows": int(len(pairwise)),
        "same_mechanism_pairs": int(len(same)),
        "different_mechanism_pairs": int(len(diff)),
        "unique_compounds": int(annotated["compound_id"].nunique()),
        "unique_cell_gene_groups": int(annotated.groupby(["cell", "gene_id"]).ngroups),
        "max_pairs_per_cell_gene_group": int(max_pairs_per_group),
        "same_selected_jaccard_mean": float(same["selected_jaccard"].mean()),
        "same_random_jaccard_mean": float(same["random_jaccard"].mean()),
        "different_selected_jaccard_mean": float(diff["selected_jaccard"].mean()),
    }
    summary["same_selected_minus_random_jaccard"] = (
        summary["same_selected_jaccard_mean"] - summary["same_random_jaccard_mean"]
    )
    summary["same_minus_different_selected_jaccard"] = (
        summary["same_selected_jaccard_mean"] - summary["different_selected_jaccard_mean"]
    )

    compound_sets = (
        annotated[["compound_id", "moa_set"]]
        .drop_duplicates("compound_id")
        .set_index("compound_id")["moa_set"]
        .to_dict()
    )
    compounds = np.array(list(compound_sets.keys()), dtype=object)
    sets = np.array([compound_sets[c] for c in compounds], dtype=object)
    pair_compounds = pairwise[["compound_a", "compound_b", "selected_jaccard", "random_jaccard"]].copy()
    permutations = 2000
    null_rows = []
    for perm_idx in range(permutations):
        shuffled = sets[rng.permutation(len(sets))]
        perm_map = dict(zip(compounds, shuffled))
        same_mask = [
            bool(set(perm_map[a]).intersection(perm_map[b]))
            for a, b in zip(pair_compounds["compound_a"], pair_compounds["compound_b"])
        ]
        same_mask_arr = np.asarray(same_mask, dtype=bool)
        if same_mask_arr.sum() == 0 or (~same_mask_arr).sum() == 0:
            continue
        same_sel = pair_compounds.loc[same_mask_arr, "selected_jaccard"].mean()
        same_rand = pair_compounds.loc[same_mask_arr, "random_jaccard"].mean()
        diff_sel = pair_compounds.loc[~same_mask_arr, "selected_jaccard"].mean()
        null_rows.append(
            {
                "permutation": perm_idx,
                "same_pairs": int(same_mask_arr.sum()),
                "same_selected_minus_random_jaccard": float(same_sel - same_rand),
                "same_minus_different_selected_jaccard": float(same_sel - diff_sel),
            }
        )
    null = pd.DataFrame(null_rows)
    summary["permutations"] = int(len(null))
    summary["permutation_p_same_selected_minus_random"] = float(
        (1 + (null["same_selected_minus_random_jaccard"] >= summary["same_selected_minus_random_jaccard"]).sum())
        / (1 + len(null))
    )
    summary["permutation_p_same_minus_different_selected"] = float(
        (1 + (null["same_minus_different_selected_jaccard"] >= summary["same_minus_different_selected_jaccard"]).sum())
        / (1 + len(null))
    )
    summary["null_mean_same_selected_minus_random"] = float(null["same_selected_minus_random_jaccard"].mean())
    summary["null_mean_same_minus_different_selected"] = float(null["same_minus_different_selected_jaccard"].mean())

    panel_rows = [
        {
            "comparison": "same_moa_selected",
            "n_pairs": int(len(same)),
            "mean_jaccard": float(same["selected_jaccard"].mean()),
            "median_jaccard": float(same["selected_jaccard"].median()),
            "q25_jaccard": float(same["selected_jaccard"].quantile(0.25)),
            "q75_jaccard": float(same["selected_jaccard"].quantile(0.75)),
        },
        {
            "comparison": "different_moa_selected",
            "n_pairs": int(len(diff)),
            "mean_jaccard": float(diff["selected_jaccard"].mean()),
            "median_jaccard": float(diff["selected_jaccard"].median()),
            "q25_jaccard": float(diff["selected_jaccard"].quantile(0.25)),
            "q75_jaccard": float(diff["selected_jaccard"].quantile(0.75)),
        },
        {
            "comparison": "same_moa_random",
            "n_pairs": int(len(same)),
            "mean_jaccard": float(same["random_jaccard"].mean()),
            "median_jaccard": float(same["random_jaccard"].median()),
            "q25_jaccard": float(same["random_jaccard"].quantile(0.25)),
            "q75_jaccard": float(same["random_jaccard"].quantile(0.75)),
        },
    ]
    return pairwise, pd.DataFrame(panel_rows), null, summary


def fingerprints(mols: list[Chem.Mol], radius: int, bits: int) -> list:
    generator = GetMorganGenerator(radius=radius, fpSize=bits, includeChirality=False)
    return [generator.GetFingerprint(mol) for mol in mols]


def condensed_tanimoto_distances(fps: list) -> list[float]:
    distances: list[float] = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        distances.extend([1.0 - x for x in sims])
    return distances


def square_tanimoto_similarity(fps: list) -> np.ndarray:
    n = len(fps)
    sim = np.eye(n, dtype=float)
    for i in range(1, n):
        vals = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        sim[i, :i] = vals
        sim[:i, i] = vals
    return sim


def assign_butina(fps: list, cutoff: float) -> np.ndarray:
    raw_clusters = Butina.ClusterData(
        condensed_tanimoto_distances(fps),
        len(fps),
        1.0 - cutoff,
        isDistData=True,
        reordering=True,
    )
    labels = np.empty(len(fps), dtype=int)
    for cluster_id, members in enumerate(raw_clusters):
        for idx in members:
            labels[idx] = cluster_id
    return labels


def assign_hierarchical(fps: list, cutoff: float) -> np.ndarray:
    sim = square_tanimoto_similarity(fps)
    dist = 1.0 - sim
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=1.0 - cutoff,
    )
    return model.fit_predict(dist)


def assign_graph_components(fps: list, cutoff: float) -> np.ndarray:
    sim = square_tanimoto_similarity(fps)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(fps)))
    rows, cols = np.where(np.triu(sim, k=1) >= cutoff)
    graph.add_edges_from((int(i), int(j)) for i, j in zip(rows, cols))
    labels = np.empty(len(fps), dtype=int)
    for cluster_id, members in enumerate(nx.connected_components(graph)):
        for idx in members:
            labels[idx] = cluster_id
    return labels


def assign_graph_louvain(fps: list, cutoff: float) -> np.ndarray:
    sim = square_tanimoto_similarity(fps)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(fps)))
    rows, cols = np.where(np.triu(sim, k=1) >= cutoff)
    graph.add_weighted_edges_from((int(i), int(j), float(sim[i, j])) for i, j in zip(rows, cols))
    communities = nx.algorithms.community.louvain_communities(graph, weight="weight", seed=7)
    labels = np.empty(len(fps), dtype=int)
    for cluster_id, members in enumerate(communities):
        for idx in members:
            labels[idx] = cluster_id
    return labels


def raw_assignments(focus: pd.DataFrame, spec: ClusterSpec) -> pd.DataFrame:
    fps = fingerprints(focus["mol"].tolist(), spec.radius, spec.bits)
    if spec.method == "butina":
        labels = assign_butina(fps, spec.cutoff)
    elif spec.method == "hierarchical":
        labels = assign_hierarchical(fps, spec.cutoff)
    elif spec.method == "graph_components":
        labels = assign_graph_components(fps, spec.cutoff)
    elif spec.method == "graph_louvain":
        labels = assign_graph_louvain(fps, spec.cutoff)
    else:
        raise ValueError(f"Unknown cluster method: {spec.method}")

    assigned = focus[
        [
            "selected_fragment_smiles",
            "n_events",
            "up_fraction",
            "mean_confidence",
            "mean_fragment_margin",
            "dominant_manual_family",
            "fragment_rank",
        ]
    ].copy()
    assigned["raw_cluster_id"] = labels
    return assigned


def relabel_by_event_size(assigned: pd.DataFrame) -> pd.DataFrame:
    cluster_sizes = (
        assigned.groupby("raw_cluster_id")["n_events"].sum().sort_values(ascending=False).reset_index()
    )
    rank_map = {cid: rank + 1 for rank, cid in enumerate(cluster_sizes["raw_cluster_id"])}
    out = assigned.copy()
    out["cluster_rank"] = out["raw_cluster_id"].map(rank_map).astype(int)
    out["cluster_label"] = out["cluster_rank"].map(lambda x: f"C{x}")
    return out.sort_values(["cluster_rank", "n_events"], ascending=[True, False]).reset_index(drop=True)


def response_stats(up: int, down: int, total_up: int, total_down: int) -> dict:
    other_up = total_up - up
    other_down = total_down - down
    odds_ratio, p = fisher_exact([[up, down], [other_up, other_down]])
    log_or = math.log(((up + 0.5) / (down + 0.5)) / ((other_up + 0.5) / (other_down + 0.5)))
    se = math.sqrt(
        1 / (up + 0.5)
        + 1 / (down + 0.5)
        + 1 / (other_up + 0.5)
        + 1 / (other_down + 0.5)
    )
    return {
        "odds_ratio_up": float(odds_ratio),
        "log_odds_ratio_up": float(log_or),
        "log_or_low": float(log_or - 1.96 * se),
        "log_or_high": float(log_or + 1.96 * se),
        "fisher_p": float(p),
    }


def summarize_assignment(
    events: pd.DataFrame,
    fragments: pd.DataFrame,
    assigned: pd.DataFrame,
    spec: ClusterSpec,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    assigned = relabel_by_event_size(assigned)
    frag_to_cluster = dict(zip(assigned["selected_fragment_smiles"], assigned["cluster_rank"]))
    mapped = events[events["selected_fragment_smiles"].isin(frag_to_cluster)].copy()
    mapped["cluster_rank"] = mapped["selected_fragment_smiles"].map(frag_to_cluster).astype(int)
    mapped["cluster_label"] = mapped["cluster_rank"].map(lambda x: f"C{x}")

    total_up = int((mapped["label"] == 1).sum())
    total_down = int((mapped["label"] == 0).sum())
    cluster_rows = []
    for cluster_rank, group in mapped.groupby("cluster_rank"):
        up = int((group["label"] == 1).sum())
        down = int((group["label"] == 0).sum())
        fam_counts = group["selected_family_primary"].value_counts()
        rep = assigned[assigned["cluster_rank"].eq(cluster_rank)].sort_values("n_events", ascending=False).iloc[0]
        row = {
            "cluster_rank": int(cluster_rank),
            "cluster_label": f"C{int(cluster_rank)}",
            "n_events": int(len(group)),
            "n_unique_fragments": int(group["selected_fragment_smiles"].nunique()),
            "n_compounds": int(group["compound_id"].nunique()),
            "n_genes": int(group["gene_id"].nunique()),
            "up_n": up,
            "down_n": down,
            "up_fraction": float(up / max(up + down, 1)),
            "mean_confidence": float(group["confidence"].mean()),
            "mean_fragment_margin": float(group["fragment_margin"].mean()),
            "dominant_manual_family": str(fam_counts.index[0]),
            "dominant_manual_family_events": int(fam_counts.iloc[0]),
            "dominant_manual_family_fraction": float(fam_counts.iloc[0] / len(group)),
            "representative_fragment_smiles": str(rep["selected_fragment_smiles"]),
            "representative_fragment_events": int(rep["n_events"]),
        }
        row.update(response_stats(up, down, total_up, total_down))
        cluster_rows.append(row)
    cluster_summary = pd.DataFrame(cluster_rows).sort_values("n_events", ascending=False).reset_index(drop=True)

    n_events_total = len(events)
    n_fragments_total = len(fragments)
    n_assigned_events = len(mapped)
    n_clusters = int(cluster_summary["cluster_rank"].nunique())
    singleton_clusters = int((cluster_summary["n_unique_fragments"] == 1).sum())
    top10_coverage = float(cluster_summary.head(10)["n_events"].sum() / n_events_total)
    top_cluster_fraction = float(cluster_summary["n_events"].max() / max(n_assigned_events, 1))
    purity_weighted = float(
        (cluster_summary["dominant_manual_family_fraction"] * cluster_summary["n_events"]).sum()
        / max(cluster_summary["n_events"].sum(), 1)
    )
    response_biased = int(
        (
            (cluster_summary["n_events"] >= 100)
            & (
                (cluster_summary["log_or_low"] > 0)
                | (cluster_summary["log_or_high"] < 0)
            )
        ).sum()
    )
    summary = {
        "spec_name": spec.name,
        "method": spec.method,
        "radius": spec.radius,
        "bits": spec.bits,
        "min_events": spec.min_events,
        "cutoff": spec.cutoff,
        "n_events_total": int(n_events_total),
        "n_unique_fragments_total": int(n_fragments_total),
        "n_focus_fragments": int(len(assigned)),
        "n_assigned_events": int(n_assigned_events),
        "event_coverage": float(n_assigned_events / n_events_total),
        "n_clusters": n_clusters,
        "singleton_cluster_fraction": float(singleton_clusters / max(n_clusters, 1)),
        "top_cluster_event_fraction_within_assigned": top_cluster_fraction,
        "top10_event_coverage_total": top10_coverage,
        "weighted_dominant_manual_family_fraction": purity_weighted,
        "response_biased_clusters_n100_ci_excludes_zero": response_biased,
    }
    return assigned, cluster_summary, summary


def add_chembl_traceability(cluster_summary: pd.DataFrame, events_with_clusters: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    focus = pd.read_csv(CHEMBL / "chembl_expanded_focus_compounds.csv", usecols=["event_id", "compound_id"])
    exact = pd.read_csv(CHEMBL / "chembl_expanded_exact_mapped_compounds.csv", usecols=["compound_id"]).drop_duplicates()
    targets = pd.read_csv(
        CHEMBL / "chembl_expanded_compound_target_family_long.csv",
        usecols=["compound_id", "target_family"],
    ).drop_duplicates()

    focus = focus.merge(
        events_with_clusters[["event_id", "compound_id", "cluster_rank", "cluster_label"]],
        on=["event_id", "compound_id"],
        how="inner",
    )
    compound_cluster = focus.drop_duplicates(["cluster_rank", "compound_id"]).copy()
    mapped_compounds = set(exact["compound_id"])
    compound_cluster["exact_chEMBL_match"] = compound_cluster["compound_id"].isin(mapped_compounds)

    trace = (
        compound_cluster.groupby(["cluster_rank", "cluster_label"])
        .agg(
            attempted_compound_cluster_rows=("compound_id", "count"),
            exact_mapped_compound_cluster_rows=("exact_chEMBL_match", "sum"),
        )
        .reset_index()
    )
    trace["mapping_rate"] = (
        trace["exact_mapped_compound_cluster_rows"] / trace["attempted_compound_cluster_rows"]
    )
    trace = cluster_summary[["cluster_rank", "n_events", "representative_fragment_smiles"]].merge(
        trace, on="cluster_rank", how="left"
    )
    trace["attempted_compound_cluster_rows"] = trace["attempted_compound_cluster_rows"].fillna(0).astype(int)
    trace["exact_mapped_compound_cluster_rows"] = trace["exact_mapped_compound_cluster_rows"].fillna(0).astype(int)
    trace["mapping_rate"] = trace["mapping_rate"].fillna(0.0)

    target_join = compound_cluster[compound_cluster["exact_chEMBL_match"]].merge(targets, on="compound_id", how="inner")
    target_counts = (
        target_join.groupby(["cluster_rank", "cluster_label", "target_family"])
        .size()
        .rename("n_target_rows")
        .reset_index()
    )
    if target_counts.empty:
        target_pct = target_counts.copy()
    else:
        totals = target_counts.groupby("cluster_rank")["n_target_rows"].transform("sum")
        target_counts["row_fraction"] = target_counts["n_target_rows"] / totals
        target_pct = target_counts.copy()
    return trace, target_counts, target_pct


def make_grid() -> list[ClusterSpec]:
    specs: list[ClusterSpec] = []
    for radius in [2, 3]:
        for bits in [1024, 2048]:
            for min_events in [10, 20, 50]:
                for cutoff in [0.50, 0.60, 0.70]:
                    specs.append(ClusterSpec("butina", radius, bits, min_events, cutoff))
    for radius in [2, 3]:
        for min_events in [20, 50]:
            for cutoff in [0.50, 0.60, 0.70]:
                specs.append(ClusterSpec("hierarchical", radius, 2048, min_events, cutoff))
    for cutoff in [0.50, 0.60, 0.70]:
        specs.append(ClusterSpec("graph_components", 2, 2048, 20, cutoff))
    for cutoff in [0.50, 0.60]:
        specs.append(ClusterSpec("graph_louvain", 2, 2048, 20, cutoff))
    return specs


def build_panel_a_summary(events: pd.DataFrame, fragments: pd.DataFrame, main_summary: dict) -> dict:
    moa_summary = read_json(MOA_SUMMARY)
    return {
        "high_confidence_explanation_events": int(len(events)),
        "cell_counts": {str(k): int(v) for k, v in events["cell"].value_counts().sort_index().items()},
        "response_counts": {
            "up": int((events["label"] == 1).sum()),
            "down": int((events["label"] == 0).sum()),
        },
        "unique_compounds": int(events["compound_id"].nunique()),
        "unique_genes": int(events["gene_id"].nunique()),
        "unique_selected_fragments": int(fragments["selected_fragment_smiles"].nunique()),
        "strict_moa_annotated_transcript_faithful_events": int(moa_summary["strict_events_after_moa_filter_and_dedup"]),
        "usable_moa_classes": int(moa_summary["usable_moa_classes"]),
        "main_fragment_cluster_method": main_summary["spec_name"],
        "main_fragment_cluster_event_coverage": float(main_summary["event_coverage"]),
        "main_fragment_cluster_events": int(main_summary["n_assigned_events"]),
        "main_fragment_clusters": int(main_summary["n_clusters"]),
    }


def main() -> None:
    events = load_events()
    fragments = build_fragment_table(events)
    fragments.drop(columns=["mol"]).to_csv(OUT / "fragment_level_event_summary.csv", index=False)
    moa_pairwise, moa_panel, moa_null, moa_summary = recompute_highconf_moa_pairwise(events)
    moa_pairwise.to_csv(OUT / "panel_b_highconf_moa_pairwise_region_similarity.csv", index=False)
    moa_panel.to_csv(OUT / "panel_b_moa_window_summary.csv", index=False)
    moa_null.to_csv(OUT / "panel_b_highconf_moa_label_permutation_null.csv", index=False)
    write_json(OUT / "panel_b_highconf_moa_summary.json", moa_summary)

    grid_rows = []
    main_assigned = None
    main_cluster_summary = None
    main_mapped_events = None
    main_summary = None

    for spec in make_grid():
        focus = fragments[fragments["n_events"] >= spec.min_events].copy().reset_index(drop=True)
        assigned = raw_assignments(focus, spec)
        assigned, cluster_summary, summary = summarize_assignment(events, fragments, assigned, spec)
        grid_rows.append(summary)
        if (
            spec.method == MAIN_CLUSTER_METHOD
            and spec.radius == MAIN_RADIUS
            and spec.bits == MAIN_BITS
            and spec.min_events == MAIN_MIN_EVENTS
            and abs(spec.cutoff - MAIN_CUTOFF) < 1e-9
        ):
            frag_to_cluster = dict(zip(assigned["selected_fragment_smiles"], assigned["cluster_rank"]))
            mapped_events = events[events["selected_fragment_smiles"].isin(frag_to_cluster)].copy()
            mapped_events["cluster_rank"] = mapped_events["selected_fragment_smiles"].map(frag_to_cluster).astype(int)
            mapped_events["cluster_label"] = mapped_events["cluster_rank"].map(lambda x: f"C{x}")
            main_assigned = assigned
            main_cluster_summary = cluster_summary
            main_mapped_events = mapped_events
            main_summary = summary

    grid = pd.DataFrame(grid_rows)
    grid["main_figure_choice"] = grid["spec_name"].eq(
        ClusterSpec(MAIN_CLUSTER_METHOD, MAIN_RADIUS, MAIN_BITS, MAIN_MIN_EVENTS, MAIN_CUTOFF).name
    )
    grid.to_csv(OUT / "fragment_clustering_grid_summary.csv", index=False)

    if main_assigned is None or main_cluster_summary is None or main_mapped_events is None or main_summary is None:
        raise RuntimeError("Main clustering specification was not generated")

    trace, target_counts, target_pct = add_chembl_traceability(main_cluster_summary, main_mapped_events)
    main_cluster_summary = main_cluster_summary.merge(
        trace[
            [
                "cluster_rank",
                "attempted_compound_cluster_rows",
                "exact_mapped_compound_cluster_rows",
                "mapping_rate",
            ]
        ],
        on="cluster_rank",
        how="left",
    )
    main_assigned.to_csv(OUT / "main_unsupervised_cluster_assignments.csv", index=False)
    main_cluster_summary.to_csv(OUT / "main_unsupervised_cluster_summary.csv", index=False)
    main_mapped_events.to_csv(OUT / "main_unsupervised_cluster_event_assignments.csv", index=False)
    trace.to_csv(OUT / "main_cluster_chembl_traceability.csv", index=False)
    target_counts.to_csv(OUT / "main_cluster_chembl_target_family_counts.csv", index=False)
    target_pct.to_csv(OUT / "main_cluster_chembl_target_family_row_fraction.csv", index=False)

    panel_a = build_panel_a_summary(events, fragments, main_summary)
    write_json(OUT / "panel_a_analysis_set_summary.json", panel_a)
    write_json(
        OUT / "figure5_redesign_build_summary.json",
        {
            "main_cluster_summary": main_summary,
            "panel_a": panel_a,
            "input_paths": {
                "high_confidence_events": str(HIGH_CONF),
                "legacy_moa_pairwise": str(MOA_PAIRWISE),
                "legacy_moa_summary": str(MOA_SUMMARY),
                "legacy_moa_null": str(MOA_NULL),
                "klhl9_cases": str(KLHL9),
                "chembl_expanded": str(CHEMBL),
            },
            "panel_b_highconf_moa_summary": moa_summary,
            "outputs_dir": str(OUT),
        },
    )
    print(f"Wrote redesign inputs to {OUT}")
    print(json.dumps({"main_cluster": main_summary, "panel_a": panel_a}, indent=2))


if __name__ == "__main__":
    main()
