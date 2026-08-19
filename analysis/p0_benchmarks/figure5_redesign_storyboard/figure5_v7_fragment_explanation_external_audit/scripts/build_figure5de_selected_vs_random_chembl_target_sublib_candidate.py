#!/usr/bin/env python3
"""Figure 5D/E selected-vs-random ChEMBL target audit using RDKit SubstructLibrary."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdSubstructLibrary


RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
HERE = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/figure5_v7_fragment_explanation_external_audit"
DATA = HERE / "data"
FIG = HERE / "figures"
OUT = DATA / "figure5de_selected_vs_random_chembl_target_sublib_candidate"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PANEL_C = DATA / "panel_c_unsupervised_structure_groups_candidate.csv"
CLUSTER_EVENTS = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_redesign_storyboard/outputs_v1/main_unsupervised_cluster_event_assignments.csv"
HIGH_CONF = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527/tables/high_confidence_events_with_fragment_families.csv"
CHEMBL_DB = Path("/home/data/jiangyun/tmp/chembl36_sqlite/chembl_36/chembl_36_sqlite/chembl_36.db")

TARGET_ORDER = [
    "kinase",
    "gpcr",
    "nuclear_receptor",
    "ion_channel",
    "transporter",
    "protease",
    "epigenetic_regulator",
    "enzyme_other",
    "other_or_unclassified",
]
TARGET_LABELS = {
    "kinase": "Kinase",
    "gpcr": "GPCR",
    "nuclear_receptor": "Nuclear\nreceptor",
    "ion_channel": "Ion\nchannel",
    "transporter": "Transporter",
    "protease": "Protease",
    "epigenetic_regulator": "Epigenetic",
    "enzyme_other": "Other\nenzyme",
    "other_or_unclassified": "Other",
}
COLORS = {"ink": "#222222", "grid": "#E9E9E9", "selected": "#C45A3B", "random": "#B9B9B9"}


def dump_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_query(fragment: str) -> Chem.Mol | None:
    query = Chem.MolFromSmarts(str(fragment))
    if query is not None:
        return query
    mol = Chem.MolFromSmiles(str(fragment), sanitize=False)
    if mol is None:
        return None
    return Chem.MolFromSmarts(Chem.MolToSmarts(mol))


def top_level_family(class_names: list[str], target_type: str | None, target_name: str | None) -> str:
    text = " ".join([str(target_type or ""), str(target_name or "")] + [str(x) for x in class_names]).lower()
    if "kinase" in text:
        return "kinase"
    if "g protein-coupled receptor" in text or "gpcr" in text or "7tm" in text:
        return "gpcr"
    if "nuclear receptor" in text or "steroid receptor" in text or "glucocorticoid receptor" in text:
        return "nuclear_receptor"
    if "ion channel" in text or "voltage-gated" in text or "ligand-gated" in text:
        return "ion_channel"
    if "transporter" in text or "solute carrier" in text or "abc transporter" in text:
        return "transporter"
    if "protease" in text or "peptidase" in text:
        return "protease"
    if "epigenetic regulator" in text or "reader" in text or "writer" in text or "eraser" in text:
        return "epigenetic_regulator"
    if "enzyme" in text or any(x in text for x in ["oxidoreductase", "transferase", "hydrolase", "lyase", "isomerase", "ligase"]):
        return "enzyme_other"
    return "other_or_unclassified"


def load_queries() -> tuple[pd.DataFrame, dict[int, Chem.Mol]]:
    panel = pd.read_csv(PANEL_C)
    rank_to_group = dict(zip(panel["cluster_rank"], panel["structure_group"]))
    group_to_dir = dict(zip(panel["structure_group"], panel["direction"]))
    group_to_logor = dict(zip(panel["structure_group"], panel["log_odds_ratio_up"]))
    events = pd.read_csv(
        CLUSTER_EVENTS,
        usecols=["event_id", "cluster_rank", "cluster_label", "selected_fragment_smiles"],
    )
    events = events[events["cluster_rank"].isin(rank_to_group)].copy()
    events["structure_group"] = events["cluster_rank"].map(rank_to_group)
    events["direction"] = events["structure_group"].map(group_to_dir)
    events["log_odds_ratio_up"] = events["structure_group"].map(group_to_logor)
    random = pd.read_csv(HIGH_CONF, usecols=["event_id", "random_fragment_smiles"])
    events = events.merge(random, on="event_id", how="left")

    selected = events.rename(columns={"selected_fragment_smiles": "fragment_smiles"})[
        ["event_id", "structure_group", "cluster_rank", "cluster_label", "direction", "log_odds_ratio_up", "fragment_smiles"]
    ]
    selected["source"] = "selected"
    random_rows = events.rename(columns={"random_fragment_smiles": "fragment_smiles"})[
        ["event_id", "structure_group", "cluster_rank", "cluster_label", "direction", "log_odds_ratio_up", "fragment_smiles"]
    ]
    random_rows["source"] = "random"
    event_fragments = pd.concat([selected, random_rows], ignore_index=True)
    event_fragments.to_csv(OUT / "event_fragments_selected_random.csv", index=False)

    query_table = (
        event_fragments.groupby(["source", "structure_group", "cluster_rank", "cluster_label", "direction", "fragment_smiles"], dropna=False)
        .agg(event_rows=("event_id", "nunique"), log_odds_ratio_up=("log_odds_ratio_up", "first"))
        .reset_index()
    )
    query_mols = {}
    query_table["query_smarts"] = ""
    query_table["query_valid"] = False
    for idx, row in query_table.iterrows():
        q = build_query(row["fragment_smiles"])
        if q is not None:
            query_mols[idx] = q
            query_table.at[idx, "query_valid"] = True
            query_table.at[idx, "query_smarts"] = Chem.MolToSmarts(q)
    query_table.to_csv(OUT / "query_fragments_selected_random.csv", index=False)
    return query_table, query_mols


def build_substruct_library() -> tuple[rdSubstructLibrary.SubstructLibrary, pd.DataFrame]:
    conn = sqlite3.connect(CHEMBL_DB)
    holder = rdSubstructLibrary.CachedTrustedSmilesMolHolder()
    fps = rdSubstructLibrary.PatternHolder()
    keep_rows = []
    total = 0
    try:
        query = """
            SELECT cs.molregno, cs.canonical_smiles, md.chembl_id AS molecule_chembl_id
            FROM compound_structures cs
            JOIN molecule_dictionary md ON md.molregno = cs.molregno
            WHERE cs.canonical_smiles IS NOT NULL
        """
        for chunk in pd.read_sql_query(query, conn, chunksize=100_000):
            for row in chunk.itertuples(index=False):
                total += 1
                smi = str(row.canonical_smiles)
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                holder.AddSmiles(smi)
                fps.AddFingerprint(Chem.PatternFingerprint(mol))
                keep_rows.append(
                    {
                        "lib_idx": len(keep_rows),
                        "molregno": int(row.molregno),
                        "molecule_chembl_id": row.molecule_chembl_id,
                        "canonical_smiles": smi,
                    }
                )
            print(f"loaded {total:,} ChEMBL structures; valid library size={len(keep_rows):,}", flush=True)
    finally:
        conn.close()
    lib = rdSubstructLibrary.SubstructLibrary(holder, fps)
    index = pd.DataFrame(keep_rows)
    index.to_csv(OUT / "chembl_substruct_library_index.csv", index=False)
    print(f"Built substructure library with {len(index):,} valid ChEMBL structures", flush=True)
    return lib, index


def match_queries(lib: rdSubstructLibrary.SubstructLibrary, index: pd.DataFrame, query_table: pd.DataFrame, query_mols: dict[int, Chem.Mol]) -> pd.DataFrame:
    idx_to_meta = index[["lib_idx", "molregno", "molecule_chembl_id"]].set_index("lib_idx")
    rows = []
    for n, (query_index, query) in enumerate(query_mols.items(), start=1):
        meta = query_table.loc[query_index].to_dict()
        matches = list(lib.GetMatches(query, maxResults=0))
        for lib_idx in matches:
            rec = idx_to_meta.loc[int(lib_idx)]
            rows.append(
                {
                    "query_index": int(query_index),
                    "source": meta["source"],
                    "structure_group": meta["structure_group"],
                    "cluster_label": meta["cluster_label"],
                    "fragment_smiles": meta["fragment_smiles"],
                    "event_rows": int(meta["event_rows"]),
                    "molregno": int(rec["molregno"]),
                    "molecule_chembl_id": rec["molecule_chembl_id"],
                }
            )
        print(f"query {n:03d}/{len(query_mols):03d} {meta['source']} {meta['structure_group']} matches={len(matches):,}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fragment_to_chembl_molecule_matches.csv", index=False)
    return out


def fetch_targets_for_matches(matches: pd.DataFrame) -> pd.DataFrame:
    molregnos = sorted(matches["molregno"].dropna().astype(int).unique().tolist())
    conn = sqlite3.connect(CHEMBL_DB)
    chunks = []
    try:
        for start in range(0, len(molregnos), 800):
            keys = molregnos[start : start + 800]
            placeholders = ",".join(["?"] * len(keys))
            query = f"""
                SELECT DISTINCT
                    act.molregno,
                    td.tid,
                    td.chembl_id AS target_chembl_id,
                    td.pref_name AS target_pref_name,
                    td.target_type,
                    pc.pref_name AS protein_class_name
                FROM activities act
                JOIN assays ass ON ass.assay_id = act.assay_id
                JOIN target_dictionary td ON td.tid = ass.tid
                LEFT JOIN target_components tc ON tc.tid = td.tid
                LEFT JOIN component_class cc ON cc.component_id = tc.component_id
                LEFT JOIN protein_classification pc ON pc.protein_class_id = cc.protein_class_id
                WHERE act.molregno IN ({placeholders})
                  AND ass.confidence_score >= 9
                  AND ass.assay_type IN ('B', 'F')
                  AND td.organism = 'Homo sapiens'
            """
            chunks.append(pd.read_sql_query(query, conn, params=keys))
            if (start // 800 + 1) % 100 == 0:
                print(f"queried targets for {min(start + 800, len(molregnos)):,}/{len(molregnos):,} matched molecules", flush=True)
    finally:
        conn.close()
    raw = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    rows = []
    for (molregno, tid, target_id, target_name, target_type), group in raw.groupby(
        ["molregno", "tid", "target_chembl_id", "target_pref_name", "target_type"], dropna=False
    ):
        classes = group["protein_class_name"].dropna().astype(str).drop_duplicates().tolist()
        rows.append(
            {
                "molregno": int(molregno),
                "target_chembl_id": target_id,
                "target_pref_name": target_name,
                "target_type": target_type,
                "target_family": top_level_family(classes, target_type, target_name),
                "protein_class_names": ";".join(classes[:8]),
            }
        )
    targets = pd.DataFrame(rows).drop_duplicates(["molregno", "target_chembl_id", "target_family"])
    targets.to_csv(OUT / "matched_molecule_target_families.csv", index=False)
    return targets


def summarize(query_table: pd.DataFrame, matches: pd.DataFrame, targets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mt = matches.merge(targets, on="molregno", how="inner")
    mt = mt.drop_duplicates(["query_index", "molregno", "target_family"])
    mt.to_csv(OUT / "fragment_molecule_target_family_long.csv", index=False)
    support_rows = []
    for (source, group), qg in query_table.groupby(["source", "structure_group"]):
        qidx = set(qg.index)
        mg = matches[matches["query_index"].isin(qidx)]
        tg = mt[mt["query_index"].isin(qidx)]
        family_counts = tg.drop_duplicates(["molregno", "target_family"])["target_family"].value_counts()
        probs = family_counts.to_numpy(dtype=float)
        probs = probs / probs.sum() if probs.sum() else probs
        hit_query_idx = set(tg["query_index"].unique())
        support_rows.append(
            {
                "source": source,
                "structure_group": group,
                "unique_fragments": int(len(qg)),
                "target_supported_unique_fragments": int(qg.index.isin(hit_query_idx).sum()),
                "unique_fragment_target_support_rate": float(qg.index.isin(hit_query_idx).sum() / max(len(qg), 1)),
                "event_rows": int(qg["event_rows"].sum()),
                "target_supported_event_rows": int(qg.loc[qg.index.isin(hit_query_idx), "event_rows"].sum()),
                "event_weighted_target_support_rate": float(qg.loc[qg.index.isin(hit_query_idx), "event_rows"].sum() / max(qg["event_rows"].sum(), 1)),
                "substructure_matched_molecules": int(mg["molregno"].nunique()),
                "target_annotated_molecules": int(tg["molregno"].nunique()),
                "target_family_rows": int(family_counts.sum()),
                "top_target_family": str(family_counts.index[0]) if len(family_counts) else "none",
                "top_target_family_share": float(family_counts.iloc[0] / max(family_counts.sum(), 1)) if len(family_counts) else 0.0,
                "target_family_entropy": float(-(probs * np.log2(probs + 1e-12)).sum()) if len(probs) else 0.0,
            }
        )
    support = pd.DataFrame(support_rows)
    deltas = []
    for group in sorted(support["structure_group"].unique()):
        sel = support[(support["structure_group"].eq(group)) & (support["source"].eq("selected"))].iloc[0]
        rnd = support[(support["structure_group"].eq(group)) & (support["source"].eq("random"))].iloc[0]
        deltas.append(
            {
                "structure_group": group,
                "selected_top_share": sel["top_target_family_share"],
                "random_top_share": rnd["top_target_family_share"],
                "delta_top_share": sel["top_target_family_share"] - rnd["top_target_family_share"],
                "selected_event_target_support_rate": sel["event_weighted_target_support_rate"],
                "random_event_target_support_rate": rnd["event_weighted_target_support_rate"],
                "delta_event_target_support_rate": sel["event_weighted_target_support_rate"] - rnd["event_weighted_target_support_rate"],
                "selected_entropy": sel["target_family_entropy"],
                "random_entropy": rnd["target_family_entropy"],
                "selected_top_target_family": sel["top_target_family"],
                "random_top_target_family": rnd["top_target_family"],
            }
        )
    delta = pd.DataFrame(deltas)
    heat = (
        mt.drop_duplicates(["source", "structure_group", "molregno", "target_family"])
        .groupby(["source", "structure_group", "target_family"])
        .size()
        .rename("molecule_count")
        .reset_index()
    )
    support.to_csv(OUT / "figure5d_group_selected_vs_random_target_support_summary.csv", index=False)
    delta.to_csv(OUT / "figure5d_group_selected_vs_random_concentration_delta.csv", index=False)
    heat.to_csv(OUT / "figure5e_group_target_family_counts_long.csv", index=False)
    return support, delta, heat


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot_candidates(support: pd.DataFrame, delta: pd.DataFrame, heat: pd.DataFrame) -> None:
    setup_style()
    groups = sorted(delta["structure_group"].tolist())
    y = np.arange(len(groups))
    sel = support[support["source"].eq("selected")].set_index("structure_group").loc[groups]
    rnd = support[support["source"].eq("random")].set_index("structure_group").loc[groups]
    fig, ax = plt.subplots(figsize=(4.35, 2.75), constrained_layout=True)
    ax.barh(y + 0.17, sel["top_target_family_share"] * 100, height=0.30, color=COLORS["selected"], label="selected")
    ax.barh(y - 0.17, rnd["top_target_family_share"] * 100, height=0.30, color=COLORS["random"], label="matched random")
    ax.set_yticks(y, groups)
    ax.set_xlabel("top target-family share (%)")
    ax.set_title("D candidate: selected vs matched random", loc="left", fontweight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.6)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "panel_d_selected_vs_random_chembl_target_concentration_sublib_candidate.png", dpi=450)
    fig.savefig(FIG / "panel_d_selected_vs_random_chembl_target_concentration_sublib_candidate.pdf")
    plt.close(fig)

    selected_heat = heat[heat["source"].eq("selected")].copy()
    matrix = (
        selected_heat.pivot_table(index="structure_group", columns="target_family", values="molecule_count", aggfunc="sum", fill_value=0)
        .reindex(index=groups, columns=TARGET_ORDER, fill_value=0)
    )
    frac = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fig, ax = plt.subplots(figsize=(5.7, 2.8), constrained_layout=True)
    vmax = max(5, float((frac.to_numpy() * 100).max()))
    im = ax.imshow(frac.to_numpy() * 100, aspect="auto", cmap="Greens", vmin=0, vmax=vmax)
    ax.set_yticks(np.arange(len(groups)), groups)
    ax.set_xticks(np.arange(len(TARGET_ORDER)), [TARGET_LABELS[x] for x in TARGET_ORDER], rotation=35, ha="right")
    ax.set_title("E candidate: selected-group ChEMBL target spectrum", loc="left", fontweight="bold")
    for i in range(frac.shape[0]):
        for j in range(frac.shape[1]):
            val = frac.iloc[i, j] * 100
            if val >= 1:
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=5.5, color=COLORS["ink"])
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("% molecules")
    fig.savefig(FIG / "panel_e_selected_group_chembl_target_family_spectrum_sublib_candidate.png", dpi=450)
    fig.savefig(FIG / "panel_e_selected_group_chembl_target_family_spectrum_sublib_candidate.pdf")
    plt.close(fig)


def main() -> None:
    query_table, query_mols = load_queries()
    lib, index = build_substruct_library()
    matches = match_queries(lib, index, query_table, query_mols)
    targets = fetch_targets_for_matches(matches)
    support, delta, heat = summarize(query_table, matches, targets)
    plot_candidates(support, delta, heat)
    dump_json(
        OUT / "figure5de_selected_vs_random_chembl_target_sublib_candidate_summary.json",
        {
            "n_query_fragments": int(len(query_table)),
            "n_valid_query_fragments": int(query_table["query_valid"].sum()),
            "n_chembl_structures_in_library": int(len(index)),
            "n_fragment_molecule_matches": int(len(matches)),
            "n_target_family_rows": int(len(heat)),
            "claim_boundary": "External ChEMBL target-family annotation context only; not target or MOA causality.",
        },
    )
    print(f"Wrote selected-vs-random ChEMBL target candidate outputs to {OUT}")


if __name__ == "__main__":
    main()
