#!/usr/bin/env python3
"""Search Figure 5 chemical-cluster strategies.

The goal is not to maximize one convenient number. We compare several
predefined, chemically reasonable grouping strategies under a shared scoring
framework:

* response-direction bias with CI not crossing zero
* enough events per cluster
* both up- and down-biased candidates
* ChEMBL exact-match traceability
* interpretable selected handle/family when possible

Outputs are tables only. Plotting should happen after reviewing these results.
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
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from scipy.stats import fisher_exact
from sklearn.cluster import AgglomerativeClustering


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard"
OUT = HERE / "outputs_v1"
STRATEGY_OUT = OUT / "cluster_strategy_search_v1"
STRATEGY_OUT.mkdir(parents=True, exist_ok=True)

HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/"
    "high_confidence_events_with_fragment_families.csv"
)
CHEMBL_ROWS = OUT / "full_chembl_sqlite_audit_v1/sqlite_selected_compound_exact_match_rows.csv"

INTERPRETABLE_FAMILIES = {
    "amino_alcohol",
    "amide",
    "aromatic_amine",
    "aromatic_ring",
    "halogenated_aromatic",
    "heteroaromatic_ring",
    "aliphatic_heterocycle",
    "ester_or_lactone",
    "tertiary_amine",
    "cyclic_amine",
    "urea_or_carbamate",
    "sulfonamide",
    "hydroxamate",
    "phenol_or_aryl_ether",
}


@dataclass(frozen=True)
class Strategy:
    name: str
    unit: str
    method: str
    source_col: str
    min_events_per_item: int = 20
    cutoff: float = 0.60
    radius: int = 2
    bits: int = 1024
    max_items: int | None = None


def dump_json(path: Path, payload) -> None:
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
        pass
    return mol


def safe_inchikey(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def safe_scaffold(smiles: str) -> str | None:
    mol = safe_mol(smiles)
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception:
        return None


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
        "fragment_margin",
        "selected_fragment_smiles",
        "selected_family_primary",
        "selected_family_memberships",
        "cmap_name",
    ]
    events = pd.read_csv(HIGH_CONF, usecols=cols)
    events = events.dropna(subset=["selected_fragment_smiles", "smiles"]).copy()
    events["event_id"] = events["event_id"].astype(int)
    events["label"] = events["label"].astype(int)
    events["selected_fragment_smiles"] = events["selected_fragment_smiles"].astype(str)
    events["selected_family_primary"] = events["selected_family_primary"].fillna("unassigned").astype(str)

    smiles_to_key = {s: safe_inchikey(s) for s in events["smiles"].dropna().astype(str).unique()}
    smiles_to_scaffold = {s: safe_scaffold(s) for s in events["smiles"].dropna().astype(str).unique()}
    events["standard_inchikey"] = events["smiles"].map(smiles_to_key)
    events["murcko_scaffold"] = events["smiles"].map(smiles_to_scaffold)

    chembl = pd.read_csv(CHEMBL_ROWS, usecols=["compound_id", "standard_inchikey", "chembl_exact_mapped"])
    chembl = chembl.drop_duplicates(["compound_id", "standard_inchikey"])
    events = events.merge(chembl, on=["compound_id", "standard_inchikey"], how="left")
    events["chembl_exact_mapped"] = events["chembl_exact_mapped"].fillna(False).astype(bool)
    return events


def get_fp(mol: Chem.Mol, radius: int, bits: int):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits, includeChirality=False)
    return gen.GetFingerprint(mol)


def condensed_distances(fps: list) -> list[float]:
    distances: list[float] = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        distances.extend([1.0 - x for x in sims])
    return distances


def square_similarity(fps: list) -> np.ndarray:
    n = len(fps)
    sim = np.eye(n, dtype=float)
    for i in range(1, n):
        vals = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        sim[i, :i] = vals
        sim[:i, i] = vals
    return sim


def assign_butina(fps: list, cutoff: float) -> np.ndarray:
    clusters = Butina.ClusterData(condensed_distances(fps), len(fps), 1.0 - cutoff, isDistData=True, reordering=True)
    labels = np.empty(len(fps), dtype=int)
    for cluster_id, members in enumerate(clusters):
        for idx in members:
            labels[idx] = cluster_id
    return labels


def assign_hierarchical(fps: list, cutoff: float) -> np.ndarray:
    dist = 1.0 - square_similarity(fps)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=1.0 - cutoff,
    )
    return model.fit_predict(dist)


def assign_graph_components(fps: list, cutoff: float) -> np.ndarray:
    sim = square_similarity(fps)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(fps)))
    rows, cols = np.where(np.triu(sim, k=1) >= cutoff)
    graph.add_edges_from((int(i), int(j)) for i, j in zip(rows, cols))
    labels = np.empty(len(fps), dtype=int)
    for cluster_id, members in enumerate(nx.connected_components(graph)):
        for idx in members:
            labels[idx] = cluster_id
    return labels


def response_stats(up: int, down: int, total_up: int, total_down: int) -> dict:
    other_up = total_up - up
    other_down = total_down - down
    odds_ratio, p = fisher_exact([[up, down], [other_up, other_down]])
    log_or = math.log(((up + 0.5) / (down + 0.5)) / ((other_up + 0.5) / (other_down + 0.5)))
    se = math.sqrt(1 / (up + 0.5) + 1 / (down + 0.5) + 1 / (other_up + 0.5) + 1 / (other_down + 0.5))
    return {
        "odds_ratio_up": float(odds_ratio),
        "log_odds_ratio_up": float(log_or),
        "log_or_low": float(log_or - 1.96 * se),
        "log_or_high": float(log_or + 1.96 * se),
        "fisher_p": float(p),
    }


def make_item_table(events: pd.DataFrame, spec: Strategy) -> pd.DataFrame:
    if spec.source_col == "selected_fragment_smiles":
        source = events.dropna(subset=["selected_fragment_smiles"]).copy()
        group_col = "selected_fragment_smiles"
    elif spec.source_col == "smiles":
        source = events.dropna(subset=["smiles"]).copy()
        group_col = "smiles"
    elif spec.source_col == "murcko_scaffold":
        source = events.dropna(subset=["murcko_scaffold"]).copy()
        group_col = "murcko_scaffold"
    else:
        raise ValueError(spec.source_col)

    grouped = (
        source.groupby(group_col)
        .agg(
            n_events=("event_id", "count"),
            up_fraction=("label", "mean"),
            mean_confidence=("confidence", "mean"),
            dominant_family=("selected_family_primary", lambda s: s.value_counts().idxmax()),
            representative_smiles=("smiles", lambda s: s.value_counts().idxmax()),
        )
        .reset_index()
        .rename(columns={group_col: "item"})
        .sort_values("n_events", ascending=False)
    )
    grouped = grouped[grouped["n_events"] >= spec.min_events_per_item].copy()
    if spec.max_items is not None:
        grouped = grouped.head(spec.max_items).copy()
    if spec.method in {"butina", "hierarchical", "graph_components"}:
        mol_source_col = "item" if spec.source_col != "murcko_scaffold" else "item"
        grouped["mol"] = grouped[mol_source_col].map(safe_mol)
        grouped = grouped[grouped["mol"].notna()].copy()
        fps = [get_fp(m, spec.radius, spec.bits) for m in grouped["mol"]]
        if spec.method == "butina":
            grouped["raw_cluster_id"] = assign_butina(fps, spec.cutoff)
        elif spec.method == "hierarchical":
            grouped["raw_cluster_id"] = assign_hierarchical(fps, spec.cutoff)
        else:
            grouped["raw_cluster_id"] = assign_graph_components(fps, spec.cutoff)
    elif spec.method == "identity":
        grouped["raw_cluster_id"] = np.arange(len(grouped), dtype=int)
    elif spec.method == "family":
        grouped["raw_cluster_id"] = grouped["dominant_family"].astype("category").cat.codes
    elif spec.method == "family_scaffold":
        if spec.source_col != "murcko_scaffold":
            raise ValueError("family_scaffold requires source_col=murcko_scaffold")
        scaffold_family = (
            events.dropna(subset=["murcko_scaffold"])
            .groupby("murcko_scaffold")["selected_family_primary"]
            .agg(lambda s: s.value_counts().idxmax())
            .to_dict()
        )
        grouped["family"] = grouped["item"].map(scaffold_family).fillna("unassigned")
        grouped["raw_key"] = grouped["family"] + "|" + grouped["item"]
        grouped["raw_cluster_id"] = grouped["raw_key"].astype("category").cat.codes
    else:
        raise ValueError(spec.method)
    return grouped


def relabel_clusters(items: pd.DataFrame) -> pd.DataFrame:
    sizes = items.groupby("raw_cluster_id")["n_events"].sum().sort_values(ascending=False)
    rank_map = {cid: rank + 1 for rank, cid in enumerate(sizes.index)}
    out = items.copy()
    out["cluster_rank"] = out["raw_cluster_id"].map(rank_map).astype(int)
    out["cluster_label"] = out["cluster_rank"].map(lambda x: f"C{x}")
    return out


def assign_events(events: pd.DataFrame, items: pd.DataFrame, spec: Strategy) -> pd.DataFrame:
    item_to_rank = dict(zip(items["item"], items["cluster_rank"]))
    mapped = events[events[spec.source_col].isin(item_to_rank)].copy()
    mapped["cluster_rank"] = mapped[spec.source_col].map(item_to_rank).astype(int)
    mapped["cluster_label"] = mapped["cluster_rank"].map(lambda x: f"C{x}")
    return mapped


def summarize_strategy(events: pd.DataFrame, spec: Strategy) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    items = relabel_clusters(make_item_table(events, spec))
    mapped = assign_events(events, items, spec)
    total_up = int((mapped["label"] == 1).sum())
    total_down = int((mapped["label"] == 0).sum())

    cluster_rows = []
    for cluster_rank, group in mapped.groupby("cluster_rank"):
        up = int((group["label"] == 1).sum())
        down = int((group["label"] == 0).sum())
        fam_counts = group["selected_family_primary"].value_counts()
        item_rows = items[items["cluster_rank"].eq(cluster_rank)].sort_values("n_events", ascending=False)
        rep = item_rows.iloc[0]
        unique_structures = group.drop_duplicates(["compound_id", "standard_inchikey"])
        row = {
            "strategy": spec.name,
            "unit": spec.unit,
            "method": spec.method,
            "source_col": spec.source_col,
            "cutoff": spec.cutoff,
            "min_events_per_item": spec.min_events_per_item,
            "cluster_rank": int(cluster_rank),
            "cluster_label": f"C{int(cluster_rank)}",
            "n_events": int(len(group)),
            "n_items": int(item_rows["item"].nunique()),
            "n_compounds": int(group["compound_id"].nunique()),
            "n_unique_structures": int(len(unique_structures)),
            "n_genes": int(group["gene_id"].nunique()),
            "up_n": up,
            "down_n": down,
            "up_fraction": float(up / max(up + down, 1)),
            "direction": "up" if up / max(up + down, 1) >= total_up / max(total_up + total_down, 1) else "down",
            "mean_confidence": float(group["confidence"].mean()),
            "dominant_family": str(fam_counts.index[0]),
            "dominant_family_fraction": float(fam_counts.iloc[0] / max(len(group), 1)),
            "interpretable_family": bool(fam_counts.index[0] in INTERPRETABLE_FAMILIES),
            "representative_item": str(rep["item"]),
            "representative_full_smiles": str(rep["representative_smiles"]),
            "chembl_exact_mapped_rows": int(unique_structures["chembl_exact_mapped"].sum()),
            "chembl_valid_rows": int(len(unique_structures)),
        }
        row["chembl_hit_rate"] = row["chembl_exact_mapped_rows"] / max(row["chembl_valid_rows"], 1)
        row.update(response_stats(up, down, total_up, total_down))
        row["significant_bias"] = bool((row["log_or_low"] > 0) or (row["log_or_high"] < 0))
        row["abs_log_or"] = abs(row["log_odds_ratio_up"])
        cluster_rows.append(row)

    clusters = pd.DataFrame(cluster_rows).sort_values("n_events", ascending=False).reset_index(drop=True)
    sig = clusters[(clusters["significant_bias"]) & (clusters["n_events"] >= 100)].copy()
    up = sig[sig["log_odds_ratio_up"] > 0].sort_values(["chembl_hit_rate", "interpretable_family", "n_events"], ascending=False)
    down = sig[sig["log_odds_ratio_up"] < 0].sort_values(["chembl_hit_rate", "interpretable_family", "n_events"], ascending=False)
    panel = pd.concat([up.head(2), down.head(2)], ignore_index=True)
    if not panel.empty:
        panel["panel_candidate_rank"] = np.arange(1, len(panel) + 1)

    balanced_pairs = min(len(up), len(down), 2)
    min_panel_hit = float(panel["chembl_hit_rate"].min()) if len(panel) == 4 else 0.0
    median_panel_hit = float(panel["chembl_hit_rate"].median()) if len(panel) else 0.0
    interp_frac = float(panel["interpretable_family"].mean()) if len(panel) else 0.0
    down_best = float(down["chembl_hit_rate"].iloc[0]) if len(down) else 0.0
    up_best = float(up["chembl_hit_rate"].iloc[0]) if len(up) else 0.0
    coverage = len(mapped) / max(len(events), 1)
    score = (
        30.0 * balanced_pairs / 2.0
        + 20.0 * min(min_panel_hit / 0.30, 1.0)
        + 15.0 * min(median_panel_hit / 0.50, 1.0)
        + 15.0 * interp_frac
        + 10.0 * min(len(sig) / 8.0, 1.0)
        + 10.0 * min(coverage / 0.70, 1.0)
    )
    summary = {
        "strategy": spec.name,
        "unit": spec.unit,
        "method": spec.method,
        "source_col": spec.source_col,
        "cutoff": spec.cutoff,
        "min_events_per_item": spec.min_events_per_item,
        "n_events_total": int(len(events)),
        "n_items": int(len(items)),
        "n_clusters": int(clusters["cluster_label"].nunique()) if len(clusters) else 0,
        "assigned_events": int(len(mapped)),
        "event_coverage": float(coverage),
        "sig_n100_clusters": int(len(sig)),
        "sig_n100_up_clusters": int(len(up)),
        "sig_n100_down_clusters": int(len(down)),
        "best_up_hit_rate": up_best,
        "best_down_hit_rate": down_best,
        "balanced_panel_rows": int(len(panel)),
        "balanced_pairs": int(balanced_pairs),
        "panel_min_hit_rate": min_panel_hit,
        "panel_median_hit_rate": median_panel_hit,
        "panel_interpretable_fraction": interp_frac,
        "composite_score": float(score),
    }
    return clusters, panel, summary


def strategies() -> list[Strategy]:
    return [
        Strategy("frag_butina_cut050_min20", "selected_fragment", "butina", "selected_fragment_smiles", 20, 0.50, 2, 1024),
        Strategy("frag_butina_cut060_min20", "selected_fragment", "butina", "selected_fragment_smiles", 20, 0.60, 2, 1024),
        Strategy("frag_butina_cut070_min20", "selected_fragment", "butina", "selected_fragment_smiles", 20, 0.70, 2, 1024),
        Strategy("frag_butina_cut080_min20", "selected_fragment", "butina", "selected_fragment_smiles", 20, 0.80, 2, 1024),
        Strategy("frag_butina_cut070_min50", "selected_fragment", "butina", "selected_fragment_smiles", 50, 0.70, 2, 1024),
        Strategy("frag_hier_cut070_min20", "selected_fragment", "hierarchical", "selected_fragment_smiles", 20, 0.70, 2, 1024),
        Strategy("frag_graph_cut070_min20", "selected_fragment", "graph_components", "selected_fragment_smiles", 20, 0.70, 2, 1024),
        Strategy("full_butina_cut040_min10", "full_compound", "butina", "smiles", 10, 0.40, 2, 1024),
        Strategy("full_butina_cut050_min10", "full_compound", "butina", "smiles", 10, 0.50, 2, 1024),
        Strategy("full_butina_cut060_min10", "full_compound", "butina", "smiles", 10, 0.60, 2, 1024),
        Strategy("scaffold_identity_min20", "murcko_scaffold", "identity", "murcko_scaffold", 20, 1.00, 2, 1024),
        Strategy("scaffold_butina_cut060_min20", "murcko_scaffold", "butina", "murcko_scaffold", 20, 0.60, 2, 1024),
        Strategy("scaffold_butina_cut070_min20", "murcko_scaffold", "butina", "murcko_scaffold", 20, 0.70, 2, 1024),
        Strategy("family_scaffold_identity_min20", "family_scaffold", "family_scaffold", "murcko_scaffold", 20, 1.00, 2, 1024),
        Strategy("selected_family_baseline", "selected_family", "family", "selected_fragment_smiles", 20, 1.00, 2, 1024),
    ]


def main() -> None:
    events = load_events()
    all_clusters = []
    all_panels = []
    summaries = []
    for spec in strategies():
        print(f"Running {spec.name}")
        clusters, panel, summary = summarize_strategy(events, spec)
        clusters.to_csv(STRATEGY_OUT / f"{spec.name}_clusters.csv", index=False)
        panel.to_csv(STRATEGY_OUT / f"{spec.name}_balanced_panel_candidates.csv", index=False)
        all_clusters.append(clusters)
        if not panel.empty:
            all_panels.append(panel)
        summaries.append(summary)

    all_clusters_df = pd.concat(all_clusters, ignore_index=True)
    all_panels_df = pd.concat(all_panels, ignore_index=True) if all_panels else pd.DataFrame()
    summary_df = pd.DataFrame(summaries).sort_values("composite_score", ascending=False)
    all_clusters_df.to_csv(STRATEGY_OUT / "all_strategy_cluster_summary.csv", index=False)
    all_panels_df.to_csv(STRATEGY_OUT / "all_strategy_balanced_panel_candidates.csv", index=False)
    summary_df.to_csv(STRATEGY_OUT / "strategy_comparison_summary.csv", index=False)
    dump_json(STRATEGY_OUT / "strategy_search_metadata.json", {"n_strategies": len(summaries), "strategies": [s.__dict__ for s in strategies()]})
    print(summary_df.to_string(index=False))
    print(f"Wrote strategy search outputs to {STRATEGY_OUT}")


if __name__ == "__main__":
    main()
