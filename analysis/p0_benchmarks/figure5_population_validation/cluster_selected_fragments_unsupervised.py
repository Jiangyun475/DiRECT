#!/usr/bin/env python3
"""Unsupervised clustering audit for DIRECT-selected chemical fragments.

This is a supplement/robustness analysis for Figure 5D/E. The main figure uses a
pre-specified SMARTS dictionary because those labels are directly interpretable.
Here we independently cluster frequent selected fragment SMILES by structural
fingerprint similarity, then compare clusters with the manual SMARTS families.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit import RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.ML.Cluster import Butina


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
HIGH_CONF = (
    ROOT
    / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/"
    "high_confidence_events_with_fragment_families.csv"
)

OUT_DIR = HERE / "fragment_unsupervised_audit"
MIN_EVENTS_PER_FRAGMENT = 20
TANIMOTO_CUTOFF = 0.60
MORGAN_RADIUS = 2
MORGAN_BITS = 1024

RDLogger.DisableLog("rdApp.*")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "cyclic_amine": "Cyclic amine",
    "ester_or_lactone": "Ester/lactone",
    "halogenated_aromatic": "Halogenated aromatic",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "hydroxamate": "Hydroxamate",
    "phenol_or_aryl_ether": "Phenol/aryl ether",
    "sulfonamide": "Sulfonamide",
    "tertiary_amine": "Tertiary amine",
    "urea_or_carbamate": "Urea/carbamate",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "unassigned": "Unassigned",
    "unassigned_aliphatic": "Unassigned aliphatic",
    "unassigned_heteroatom": "Unassigned heteroatom",
}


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


def condensed_tanimoto_distances(fps: list) -> list[float]:
    distances = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        distances.extend([1.0 - x for x in sims])
    return distances


def load_events() -> pd.DataFrame:
    cols = [
        "event_id",
        "selected_fragment_smiles",
        "selected_family_primary",
        "selected_family_memberships",
        "label",
        "confidence",
        "fragment_margin",
    ]
    events = pd.read_csv(HIGH_CONF, usecols=cols)
    events = events.dropna(subset=["selected_fragment_smiles"]).copy()
    events["label"] = events["label"].astype(int)
    return events


def build_fragment_table(events: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        events.groupby("selected_fragment_smiles")
        .agg(
            n_events=("event_id", "count"),
            up_fraction=("label", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_fragment_margin=("fragment_margin", "mean"),
        )
        .reset_index()
        .sort_values("n_events", ascending=False)
    )
    grouped["mol"] = grouped["selected_fragment_smiles"].map(safe_mol)
    grouped = grouped[grouped["mol"].notna()].copy()
    return grouped


def cluster_fragments(fragments: pd.DataFrame) -> pd.DataFrame:
    focus = fragments[fragments["n_events"] >= MIN_EVENTS_PER_FRAGMENT].copy().reset_index(drop=True)
    generator = GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS, includeChirality=False)
    fps = [generator.GetFingerprint(mol) for mol in focus["mol"]]
    distances = condensed_tanimoto_distances(fps)
    raw_clusters = Butina.ClusterData(
        distances,
        len(fps),
        1.0 - TANIMOTO_CUTOFF,
        isDistData=True,
        reordering=True,
    )
    assignment = {}
    for cluster_id, members in enumerate(raw_clusters):
        for idx in members:
            assignment[idx] = cluster_id
    focus["cluster_id"] = [assignment[i] for i in range(len(focus))]
    return focus


def summarize_clusters(events: pd.DataFrame, clustered: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frag_to_cluster = dict(zip(clustered["selected_fragment_smiles"], clustered["cluster_id"]))
    mapped = events[events["selected_fragment_smiles"].isin(frag_to_cluster)].copy()
    mapped["cluster_id"] = mapped["selected_fragment_smiles"].map(frag_to_cluster)

    family_counts = (
        mapped.groupby(["cluster_id", "selected_family_primary"])
        .size()
        .rename("n_events")
        .reset_index()
    )
    top_family = (
        family_counts.sort_values(["cluster_id", "n_events"], ascending=[True, False])
        .drop_duplicates("cluster_id")
        .rename(columns={"selected_family_primary": "dominant_manual_family", "n_events": "dominant_family_events"})
    )

    rep_frag = (
        clustered.sort_values(["cluster_id", "n_events"], ascending=[True, False])
        .drop_duplicates("cluster_id")[
            ["cluster_id", "selected_fragment_smiles", "n_events", "up_fraction", "mean_confidence", "mean_fragment_margin"]
        ]
        .rename(
            columns={
                "selected_fragment_smiles": "representative_fragment_smiles",
                "n_events": "representative_fragment_events",
                "up_fraction": "representative_fragment_up_fraction",
                "mean_confidence": "representative_fragment_mean_confidence",
                "mean_fragment_margin": "representative_fragment_mean_fragment_margin",
            }
        )
    )
    cluster_stats = (
        mapped.groupby("cluster_id")
        .agg(
            n_events=("event_id", "count"),
            n_unique_fragments=("selected_fragment_smiles", "nunique"),
            up_fraction=("label", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_fragment_margin=("fragment_margin", "mean"),
        )
        .reset_index()
        .merge(rep_frag, on="cluster_id", how="left")
        .merge(top_family[["cluster_id", "dominant_manual_family", "dominant_family_events"]], on="cluster_id", how="left")
    )
    cluster_stats["dominant_manual_family_fraction"] = (
        cluster_stats["dominant_family_events"] / cluster_stats["n_events"]
    )
    cluster_stats = cluster_stats.sort_values("n_events", ascending=False).reset_index(drop=True)
    cluster_stats.insert(0, "cluster_rank", np.arange(1, len(cluster_stats) + 1))

    manual_summary = (
        events.groupby("selected_family_primary")
        .agg(
            n_events=("event_id", "count"),
            n_unique_fragments=("selected_fragment_smiles", "nunique"),
            up_fraction=("label", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_fragment_margin=("fragment_margin", "mean"),
        )
        .reset_index()
        .sort_values("n_events", ascending=False)
    )
    rep_manual = (
        events.groupby(["selected_family_primary", "selected_fragment_smiles"])
        .size()
        .rename("representative_fragment_events")
        .reset_index()
        .sort_values(["selected_family_primary", "representative_fragment_events"], ascending=[True, False])
        .drop_duplicates("selected_family_primary")
        .rename(columns={"selected_fragment_smiles": "representative_fragment_smiles"})
    )
    manual_summary = manual_summary.merge(rep_manual, on="selected_family_primary", how="left")

    overlap = pd.crosstab(mapped["cluster_id"], mapped["selected_family_primary"])
    return cluster_stats, manual_summary, overlap


def plot_overlap(cluster_stats: pd.DataFrame, overlap: pd.DataFrame) -> None:
    top_clusters = cluster_stats.head(12)["cluster_id"].tolist()
    top_families = overlap.sum(axis=0).sort_values(ascending=False).head(10).index.tolist()
    data = overlap.reindex(index=top_clusters, columns=top_families, fill_value=0)
    frac = data.div(data.sum(axis=1), axis=0).fillna(0)

    fig, ax = plt.subplots(figsize=(8.6, 4.25), constrained_layout=True)
    im = ax.imshow(frac.to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(top_families)), [FAMILY_LABELS.get(x, x) for x in top_families], rotation=35, ha="right")
    row_labels = []
    for cid in top_clusters:
        row = cluster_stats[cluster_stats["cluster_id"] == cid].iloc[0]
        row_labels.append(f"C{int(row.cluster_rank)}\nn={int(row.n_events)}")
    ax.set_yticks(np.arange(len(top_clusters)), row_labels)
    ax.set_title("Unsupervised fragment clusters vs. SMARTS-defined families", loc="left", fontweight="bold")
    ax.set_xlabel("Manual SMARTS family")
    ax.set_ylabel("Unsupervised cluster")
    ax.set_xticks(np.arange(-0.5, len(top_families), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(top_clusters), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(frac.shape[0]):
        for j in range(frac.shape[1]):
            val = frac.iloc[i, j]
            if val >= 0.15:
                ax.text(j, i, f"{val * 100:.0f}", ha="center", va="center", fontsize=6.5)
    cbar = fig.colorbar(im, ax=ax, shrink=0.72)
    cbar.set_label("row fraction")
    fig.savefig(OUT_DIR / "fragment_cluster_vs_manual_family_heatmap.png", dpi=350)
    fig.savefig(OUT_DIR / "fragment_cluster_vs_manual_family_heatmap.pdf")
    plt.close(fig)


def draw_representative_grid(cluster_stats: pd.DataFrame, manual_summary: pd.DataFrame) -> None:
    top_clusters = cluster_stats.head(18).copy()
    cluster_mols = [safe_mol(x) for x in top_clusters["representative_fragment_smiles"]]
    cluster_legends = [
        f"C{int(r.cluster_rank)} n={int(r.n_events)}\n{FAMILY_LABELS.get(str(r.dominant_manual_family), str(r.dominant_manual_family))}"
        for r in top_clusters.itertuples(index=False)
    ]
    img = Draw.MolsToGridImage(
        cluster_mols,
        molsPerRow=6,
        subImgSize=(230, 170),
        legends=cluster_legends,
        useSVG=False,
    )
    img.save(OUT_DIR / "unsupervised_cluster_representative_fragments.png")

    top_manual = manual_summary.head(18).copy()
    manual_mols = [safe_mol(x) for x in top_manual["representative_fragment_smiles"]]
    manual_legends = [
        f"{FAMILY_LABELS.get(str(r.selected_family_primary), str(r.selected_family_primary))}\nn={int(r.n_events)}"
        for r in top_manual.itertuples(index=False)
    ]
    img = Draw.MolsToGridImage(
        manual_mols,
        molsPerRow=6,
        subImgSize=(230, 170),
        legends=manual_legends,
        useSVG=False,
    )
    img.save(OUT_DIR / "manual_smarts_family_representative_fragments.png")


def write_readme(summary: dict) -> None:
    text = f"""# Selected Fragment Unsupervised Clustering Audit

This folder contains a supplementary robustness check for Figure 5D/E.

Input:

```text
{HIGH_CONF}
```

Method:

1. Start from high-confidence DIRECT events.
2. Count unique `selected_fragment_smiles`.
3. Keep fragments with at least `{MIN_EVENTS_PER_FRAGMENT}` events.
4. Compute Morgan fingerprints with radius `{MORGAN_RADIUS}` and `{MORGAN_BITS}` bits.
5. Cluster fragments using Butina clustering with Tanimoto similarity cutoff `{TANIMOTO_CUTOFF}`.
6. Compare unsupervised clusters with the pre-specified SMARTS manual families.

Key numbers:

```json
{json.dumps(summary, indent=2, ensure_ascii=False)}
```

Interpretation:

The unsupervised clusters are not used as the main Figure 5 vocabulary because
cluster names are less interpretable and depend on fingerprint/clustering
settings. They are useful as a robustness check: they show whether frequent
model-selected fragments form structural groups that partially align with the
manual SMARTS dictionary.
"""
    (OUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    events = load_events()
    fragments = build_fragment_table(events)
    clustered = cluster_fragments(fragments)
    cluster_stats, manual_summary, overlap = summarize_clusters(events, clustered)

    clustered.drop(columns=["mol"]).to_csv(OUT_DIR / "fragment_level_unsupervised_cluster_assignments.csv", index=False)
    cluster_stats.to_csv(OUT_DIR / "unsupervised_cluster_summary.csv", index=False)
    manual_summary.to_csv(OUT_DIR / "manual_smarts_family_summary.csv", index=False)
    overlap.to_csv(OUT_DIR / "cluster_by_manual_family_event_counts.csv")
    plot_overlap(cluster_stats, overlap)
    draw_representative_grid(cluster_stats, manual_summary)

    summary = {
        "n_events_total": int(len(events)),
        "n_unique_selected_fragments_total": int(fragments["selected_fragment_smiles"].nunique()),
        "min_events_per_fragment_for_clustering": MIN_EVENTS_PER_FRAGMENT,
        "n_unique_fragments_clustered": int(len(clustered)),
        "n_events_covered_by_clustered_fragments": int(clustered["n_events"].sum()),
        "event_coverage_fraction": float(clustered["n_events"].sum() / len(events)),
        "tanimoto_similarity_cutoff": TANIMOTO_CUTOFF,
        "n_unsupervised_clusters": int(cluster_stats["cluster_id"].nunique()),
        "n_manual_primary_families": int(manual_summary["selected_family_primary"].nunique()),
        "top_cluster_events": int(cluster_stats.iloc[0]["n_events"]),
        "top_cluster_dominant_manual_family": str(cluster_stats.iloc[0]["dominant_manual_family"]),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
