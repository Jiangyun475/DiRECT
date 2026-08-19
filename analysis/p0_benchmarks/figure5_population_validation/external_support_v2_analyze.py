#!/usr/bin/env python3
"""Supplementary external-support audit for Figure 5.

This script does not modify the existing Figure 5 package. It reuses the
high-confidence event table and the existing ChEMBL cache from the reframed NMI
package to produce a broader, auditable support package:

- selected/random fragment-family universes
- local ChEMBL cache coverage by family
- ChEMBL fetch candidate lists for expanding beyond the two-family exact match
- selected-vs-random target-family spectra from already mapped compounds
- CMap/LINCS mechanism annotation coverage by family
- two candidate panel-E plots that avoid emphasizing the low total coverage
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
FIG5 = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure5_population_validation"
REFRAME = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nmi_reframed_fast_20260527"
TABLES = REFRAME / "tables"
CACHE = REFRAME / "cache"
OUT = FIG5 / "external_support_v2"

HIGH_CONF = TABLES / "high_confidence_events_with_fragment_families.csv"
COMPOUNDINFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
CHEMBL_LONG = TABLES / "chembl_compound_target_family_long.csv"

MAIN_FAMILIES = [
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
]

FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "halogenated_aromatic": "Halogenated aromatic",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "ester_or_lactone": "Ester/lactone",
    "tertiary_amine": "Tertiary amine",
    "cyclic_amine": "Cyclic amine",
    "urea_or_carbamate": "Urea/carbamate",
    "sulfonamide": "Sulfonamide",
    "hydroxamate": "Hydroxamate",
}

TARGET_ORDER = [
    "kinase",
    "nuclear_receptor",
    "enzyme_other",
    "protease",
    "transporter",
    "ion_channel",
    "other_or_unclassified",
]

TARGET_LABELS = {
    "kinase": "Kinase",
    "nuclear_receptor": "Nuclear\nreceptor",
    "enzyme_other": "Other\nenzyme",
    "protease": "Protease",
    "transporter": "Transporter",
    "ion_channel": "Ion\nchannel",
    "other_or_unclassified": "Other",
}

COLORS = {
    "ink": "#202020",
    "muted": "#666666",
    "grid": "#EAEAEA",
    "selected": "#B74A2A",
    "random": "#8A8F98",
    "selected_light": "#E8C2B1",
    "random_light": "#D9DDE2",
    "blue": "#4E79A7",
}


def ensure_out() -> None:
    OUT.mkdir(parents=True, exist_ok=True)


def safe_inchikey(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def load_json(path: Path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def entropy_from_counts(counts: pd.Series) -> float:
    total = float(counts.sum())
    if total <= 0:
        return float("nan")
    p = counts[counts > 0].astype(float) / total
    return float(-(p * np.log2(p)).sum())


def cramers_v(table: pd.DataFrame) -> tuple[float, float]:
    arr = table.to_numpy()
    if arr.sum() <= 0 or min(arr.shape) < 2:
        return float("nan"), float("nan")
    chi2, p, _, _ = stats.chi2_contingency(arr)
    n = arr.sum()
    v = math.sqrt(chi2 / (n * (min(arr.shape) - 1)))
    return float(v), float(p)


def load_events() -> pd.DataFrame:
    cols = [
        "event_id",
        "cell",
        "fold",
        "compound_id",
        "gene_id",
        "gene_symbol",
        "smiles",
        "label",
        "confidence",
        "fragment_margin",
        "selected_family_primary",
        "random_family_primary",
        "selected_family_memberships",
        "random_family_memberships",
    ]
    events = pd.read_csv(HIGH_CONF, usecols=cols)
    compound = pd.read_csv(
        COMPOUNDINFO,
        sep="\t",
        usecols=["pert_id", "cmap_name", "target", "moa", "canonical_smiles", "inchi_key", "compound_aliases"],
    ).rename(
        columns={
            "pert_id": "compound_id",
            "target": "cmap_target",
            "moa": "cmap_moa",
            "inchi_key": "compoundinfo_inchikey",
        }
    )
    compound = (
        compound.sort_values(["compound_id", "cmap_name"], na_position="last")
        .drop_duplicates("compound_id")
        .copy()
    )
    return events.merge(compound, on="compound_id", how="left")


def build_long_universe(events: pd.DataFrame, mol_map: dict) -> pd.DataFrame:
    compound_keys = events[["compound_id", "smiles", "canonical_smiles", "compoundinfo_inchikey"]].drop_duplicates("compound_id").copy()
    # Match the original ChEMBL cache generation: it used the model/event SMILES,
    # not compoundinfo_beta's precomputed InChIKey. Compoundinfo remains useful
    # for MOA/target annotation, but using its key here would make the cache
    # coverage incomparable with the existing ChEMBL tables.
    compound_keys["analysis_smiles"] = compound_keys["smiles"].fillna(compound_keys["canonical_smiles"])
    unique_smiles = compound_keys["analysis_smiles"].dropna().drop_duplicates()
    smiles_to_key = {smi: safe_inchikey(smi) for smi in unique_smiles}
    compound_keys["standard_inchikey"] = compound_keys["analysis_smiles"].map(smiles_to_key)
    compound_keys = compound_keys[["compound_id", "analysis_smiles", "standard_inchikey"]]

    rows = []
    for source, family_col, membership_col in [
        ("selected", "selected_family_primary", "selected_family_memberships"),
        ("random", "random_family_primary", "random_family_memberships"),
    ]:
        sub = events.copy()
        sub["source"] = source
        sub["primary_fragment_family"] = sub[family_col]
        sub["family_memberships"] = sub[membership_col].fillna("")
        sub["fragment_family"] = sub["family_memberships"].str.split(";")
        sub = sub.explode("fragment_family")
        sub = sub[sub["fragment_family"].isin(MAIN_FAMILIES)].copy()
        rows.append(
            sub[
                [
                    "event_id",
                    "cell",
                    "fold",
                    "compound_id",
                    "gene_id",
                    "gene_symbol",
                    "smiles",
                    "label",
                    "confidence",
                    "fragment_margin",
                    "cmap_name",
                    "cmap_target",
                    "cmap_moa",
                    "canonical_smiles",
                    "compoundinfo_inchikey",
                    "compound_aliases",
                    "source",
                    "primary_fragment_family",
                    "fragment_family",
                    "family_memberships",
                ]
            ]
        )
    long = pd.concat(rows, ignore_index=True)
    long = long.merge(compound_keys, on="compound_id", how="left")
    long["chembl_cache_queried"] = long["standard_inchikey"].map(lambda x: bool(x in mol_map) if pd.notna(x) else False)
    long["chembl_exact_mapped"] = long["standard_inchikey"].map(lambda x: bool(mol_map.get(x)) if pd.notna(x) else False)
    long["molecule_chembl_id"] = long["standard_inchikey"].map(
        lambda x: mol_map.get(x, [{}])[0].get("molecule_chembl_id") if pd.notna(x) and mol_map.get(x) else np.nan
    )
    long["has_cmap_moa"] = long["cmap_moa"].notna() & long["cmap_moa"].astype(str).str.len().gt(0)
    long["has_cmap_target"] = long["cmap_target"].notna() & long["cmap_target"].astype(str).str.len().gt(0)
    return long


def summarize_family_universe(long: pd.DataFrame) -> pd.DataFrame:
    df = long[long["fragment_family"].isin(MAIN_FAMILIES)].copy()
    rows = []
    for (source, family), g in df.groupby(["source", "fragment_family"], observed=True):
        compound_family = g.drop_duplicates(["compound_id", "fragment_family"])
        queried = compound_family["chembl_cache_queried"].sum()
        exact = compound_family["chembl_exact_mapped"].sum()
        rows.append(
            {
                "source": source,
                "fragment_family": family,
                "family_label": FAMILY_LABELS.get(family, family),
                "n_events": int(len(g)),
                "n_unique_compounds": int(g["compound_id"].nunique()),
                "n_genes": int(g["gene_id"].nunique()),
                "n_cells": int(g["cell"].nunique()),
                "cmap_moa_annotated_compounds": int(compound_family.loc[compound_family["has_cmap_moa"], "compound_id"].nunique()),
                "cmap_moa_compound_coverage": float(compound_family.groupby("compound_id")["has_cmap_moa"].max().mean()),
                "cmap_target_annotated_compounds": int(compound_family.loc[compound_family["has_cmap_target"], "compound_id"].nunique()),
                "cmap_target_compound_coverage": float(compound_family.groupby("compound_id")["has_cmap_target"].max().mean()),
                "chembl_cache_queried_compound_family_rows": int(queried),
                "chembl_exact_mapped_compound_family_rows": int(exact),
                "chembl_cache_query_coverage": float(queried / len(compound_family)) if len(compound_family) else np.nan,
                "chembl_exact_rate_among_all_local": float(exact / len(compound_family)) if len(compound_family) else np.nan,
                "chembl_exact_rate_among_queried": float(exact / queried) if queried else np.nan,
                "exact_mapped_unique_molecules": int(compound_family.loc[compound_family["chembl_exact_mapped"], "molecule_chembl_id"].nunique()),
            }
        )
    out = pd.DataFrame(rows).sort_values(["source", "n_events"], ascending=[True, False])
    return out


def write_fetch_candidates(long: pd.DataFrame) -> pd.DataFrame:
    candidates = (
        long[
            long["fragment_family"].isin(MAIN_FAMILIES)
            & long["standard_inchikey"].notna()
            & ~long["chembl_cache_queried"]
        ]
        .sort_values(["source", "fragment_family", "confidence"], ascending=[True, True, False])
        .drop_duplicates(["source", "fragment_family", "compound_id"])
        [
            [
                "source",
                "fragment_family",
                "compound_id",
                "cmap_name",
                "standard_inchikey",
                "analysis_smiles",
                "cmap_moa",
                "cmap_target",
            ]
        ]
    )
    candidates.to_csv(OUT / "chembl_fetch_candidates_missing_from_cache.csv", index=False)
    summary = (
        candidates.groupby(["source", "fragment_family"], observed=True)
        .agg(missing_compound_family_rows=("compound_id", "nunique"))
        .reset_index()
        .sort_values(["source", "missing_compound_family_rows"], ascending=[True, False])
    )
    summary.to_csv(OUT / "chembl_fetch_candidates_summary.csv", index=False)
    return summary


def cmap_moa_tables(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = long[
        long["fragment_family"].isin(MAIN_FAMILIES)
        & long["cmap_moa"].notna()
        & long["cmap_moa"].astype(str).str.len().gt(0)
    ].copy()
    # Compound-level, not event-level, to avoid highly repeated compounds
    comp = df.drop_duplicates(["source", "fragment_family", "compound_id", "cmap_moa"])
    top_moa = (
        comp.groupby(["source", "fragment_family", "cmap_moa"], observed=True)
        .agg(n_compounds=("compound_id", "nunique"))
        .reset_index()
        .sort_values(["source", "fragment_family", "n_compounds"], ascending=[True, True, False])
    )
    top_moa["rank_within_family"] = top_moa.groupby(["source", "fragment_family"]).cumcount() + 1
    top_moa.to_csv(OUT / "cmap_moa_top_by_source_family.csv", index=False)

    target = long[
        long["fragment_family"].isin(MAIN_FAMILIES)
        & long["cmap_target"].notna()
        & long["cmap_target"].astype(str).str.len().gt(0)
    ].copy()
    target_comp = target.drop_duplicates(["source", "fragment_family", "compound_id", "cmap_target"])
    top_target = (
        target_comp.groupby(["source", "fragment_family", "cmap_target"], observed=True)
        .agg(n_compounds=("compound_id", "nunique"))
        .reset_index()
        .sort_values(["source", "fragment_family", "n_compounds"], ascending=[True, True, False])
    )
    top_target["rank_within_family"] = top_target.groupby(["source", "fragment_family"]).cumcount() + 1
    top_target.to_csv(OUT / "cmap_target_top_by_source_family.csv", index=False)
    return top_moa, top_target


def target_spectrum_tables(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    chembl = pd.read_csv(CHEMBL_LONG)
    target_by_compound = chembl[
        ["compound_id", "molecule_chembl_id", "target_chembl_id", "target_pref_name", "target_family"]
    ].drop_duplicates().rename(columns={"molecule_chembl_id": "target_molecule_chembl_id"})
    event_targets = long.merge(target_by_compound, on="compound_id", how="inner")
    event_targets = event_targets[event_targets["fragment_family"].isin(MAIN_FAMILIES)].copy()
    event_targets.to_csv(OUT / "chembl_event_targets_selected_random_from_cache.csv", index=False)

    contingency = pd.crosstab(
        [event_targets["source"], event_targets["fragment_family"]],
        event_targets["target_family"],
    )
    contingency = contingency.reindex(columns=TARGET_ORDER, fill_value=0)
    contingency.to_csv(OUT / "chembl_target_family_contingency_selected_random.csv")

    rows = []
    for (source, family), g in event_targets.groupby(["source", "fragment_family"], observed=True):
        counts = g["target_family"].value_counts()
        total = int(counts.sum())
        if total == 0:
            continue
        rows.append(
            {
                "source": source,
                "fragment_family": family,
                "family_label": FAMILY_LABELS.get(family, family),
                "event_target_rows": total,
                "unique_compounds_with_targets": int(g["compound_id"].nunique()),
                "unique_molecules_with_targets": int(g["target_molecule_chembl_id"].nunique()),
                "target_families": int(counts.size),
                "top_target_family": str(counts.idxmax()),
                "top_target_family_fraction": float(counts.max() / total),
                "target_family_entropy_bits": entropy_from_counts(counts),
                **{f"frac_{fam}": float(counts.get(fam, 0) / total) for fam in TARGET_ORDER},
            }
        )
    spectrum = pd.DataFrame(rows).sort_values(["source", "event_target_rows"], ascending=[True, False])
    spectrum.to_csv(OUT / "chembl_target_spectrum_summary_selected_random.csv", index=False)

    # Source-level organization: compare selected/random across all mapped rows.
    source_table = pd.crosstab(event_targets["source"], event_targets["target_family"]).reindex(columns=TARGET_ORDER, fill_value=0)
    v, p = cramers_v(source_table)
    source_rows = []
    for source, counts in source_table.iterrows():
        source_rows.append(
            {
                "source": source,
                "event_target_rows": int(counts.sum()),
                "target_family_entropy_bits": entropy_from_counts(counts),
                "top_target_family": str(counts.idxmax()),
                "top_target_family_fraction": float(counts.max() / counts.sum()) if counts.sum() else np.nan,
            }
        )
    source_summary = pd.DataFrame(source_rows)
    source_summary["selected_vs_random_cramers_v"] = v
    source_summary["selected_vs_random_chi2_p"] = p
    source_summary.to_csv(OUT / "chembl_selected_vs_random_source_summary.csv", index=False)
    return event_targets, contingency, spectrum


def plot_candidate_heatmap(spectrum: pd.DataFrame) -> None:
    selected = spectrum[
        (spectrum["source"] == "selected")
        & (spectrum["unique_molecules_with_targets"] >= 5)
    ].copy()
    if selected.empty:
        return
    selected = selected.sort_values(["unique_molecules_with_targets", "event_target_rows"], ascending=False)
    frac_cols = [f"frac_{fam}" for fam in TARGET_ORDER]
    data = selected[frac_cols].to_numpy()
    labels = [
        f"{FAMILY_LABELS.get(r.fragment_family, r.fragment_family)}\n(n={int(r.unique_molecules_with_targets)} mol)"
        for r in selected.itertuples(index=False)
    ]

    fig_h = max(2.8, 0.46 * len(selected) + 1.0)
    fig, ax = plt.subplots(figsize=(7.4, fig_h), constrained_layout=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "chembl_direct",
        ["#F7F7F7", "#EEE4E0", "#D99A80", COLORS["selected"]],
    )
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xticks(np.arange(len(TARGET_ORDER)), [TARGET_LABELS[x] for x in TARGET_ORDER])
    ax.tick_params(axis="x", labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title("ChEMBL mapped-subset target-family spectra", loc="left", fontweight="bold")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if val >= 0.08:
                ax.text(j, i, f"{val * 100:.0f}%", ha="center", va="center", fontsize=6.2, color="white" if val > 0.55 else COLORS["ink"])
    cbar = fig.colorbar(im, ax=ax, shrink=0.75)
    cbar.set_label("event-target fraction")
    fig.savefig(OUT / "candidate_panelE_chembl_target_heatmap.png", dpi=450, bbox_inches="tight")
    fig.savefig(OUT / "candidate_panelE_chembl_target_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_selected_random_coverage(summary: pd.DataFrame) -> None:
    plot = summary[
        (summary["fragment_family"].isin(MAIN_FAMILIES))
        & (summary["chembl_cache_query_coverage"] >= 0.95)
    ].copy()
    if plot.empty:
        return
    plot["label"] = plot["family_label"] + " (" + plot["source"] + ")"
    plot = plot.sort_values(["fragment_family", "source"])
    fig, ax = plt.subplots(figsize=(7.0, max(2.8, 0.34 * len(plot))), constrained_layout=True)
    y = np.arange(len(plot))
    colors = [COLORS["selected"] if s == "selected" else COLORS["random"] for s in plot["source"]]
    ax.barh(y, plot["chembl_exact_rate_among_queried"] * 100, color=colors, alpha=0.88)
    ax.set_yticks(y, plot["label"])
    ax.set_xlabel("Exact ChEMBL mapping rate among queried compounds (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.6)
    ax.set_title("Exact-match coverage in fully queried local-cache families", loc="left", fontweight="bold")
    for yy, val in zip(y, plot["chembl_exact_rate_among_queried"] * 100):
        ax.text(val + 1.5, yy, f"{val:.1f}%", va="center", fontsize=6.6, color=COLORS["ink"])
    fig.savefig(OUT / "candidate_panelE_coverage_inset_selected_random.png", dpi=450, bbox_inches="tight")
    fig.savefig(OUT / "candidate_panelE_coverage_inset_selected_random.pdf", bbox_inches="tight")
    plt.close(fig)


def write_recommendations(family_summary: pd.DataFrame, fetch_summary: pd.DataFrame, spectrum: pd.DataFrame) -> None:
    selected_ar = family_summary[
        (family_summary["source"] == "selected")
        & (family_summary["fragment_family"] == "aromatic_amine")
    ]
    selected_aa = family_summary[
        (family_summary["source"] == "selected")
        & (family_summary["fragment_family"] == "amino_alcohol")
    ]
    ar_rate = float(selected_ar["chembl_exact_rate_among_queried"].iloc[0]) if len(selected_ar) else float("nan")
    aa_rate = float(selected_aa["chembl_exact_rate_among_queried"].iloc[0]) if len(selected_aa) else float("nan")
    n_missing = int(fetch_summary["missing_compound_family_rows"].sum()) if len(fetch_summary) else 0
    mapped_selected = spectrum[spectrum["source"] == "selected"].copy()
    mapped_families = ", ".join(mapped_selected["family_label"].head(6).tolist())

    text = f"""# Figure 5 External Support v2

## What This Package Adds

This package separates three issues that were collapsed into the old `12.4%`
coverage panel:

1. The local ChEMBL cache only fully queried the original two focus families.
2. Exact ChEMBL mapping is strongly family-dependent.
3. The more relevant main-figure claim is mapped-subset target-family structure,
   not total exact-match coverage.

## Key Local-Cache Findings

- Selected aromatic amine exact-match rate among queried compound-family rows:
  {ar_rate * 100:.1f}%.
- Selected amino alcohol exact-match rate among queried compound-family rows:
  {aa_rate * 100:.1f}%.
- Other Figure 5D families are not fully queried in the current ChEMBL cache.
  The fetch candidate list contains {n_missing:,} source/family/compound rows
  that should be queried before reporting a broad all-family ChEMBL coverage
  rate.
- Existing ChEMBL target rows are sufficient to draw a mapped-subset heatmap for
  mapped selected families: {mapped_families}.

## Recommended Figure 5E

Use `candidate_panelE_chembl_target_heatmap.*` as the main panel concept:
show target-family spectra for mapped selected fragment families with enough
mapped molecules. Put exact-match coverage in a small inset or caption. Do not
use `12.4%` as a large KPI.

Recommended wording:

```text
In the ChEMBL exact-mapped subset, selected chemical handles showed distinct
target-family spectra. Coverage was partial and family-dependent, so this
analysis supports pharmacology-prior alignment rather than target prediction or
mechanism discovery.
```

## Next Data To Fetch

Run ChEMBL exact-structure mapping for rows in:

```text
chembl_fetch_candidates_missing_from_cache.csv
```

Prioritize selected rows from:

- aromatic ring
- halogenated aromatic
- amide
- heteroaromatic ring
- aliphatic heterocycle
- tertiary amine
- cyclic amine

After fetching, regenerate the coverage and target-spectrum tables, then decide
which families have enough mapped molecules for the main Figure 5E heatmap.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_out()
    mol_map = load_json(CACHE / "chembl_molecule_map_by_inchikey.json", {})
    events = load_events()
    long = build_long_universe(events, mol_map)
    long.to_csv(OUT / "high_confidence_selected_random_external_universe.csv", index=False)

    family_summary = summarize_family_universe(long)
    family_summary.to_csv(OUT / "family_universe_and_external_coverage_selected_random.csv", index=False)

    fetch_summary = write_fetch_candidates(long)
    top_moa, top_target = cmap_moa_tables(long)
    event_targets, contingency, spectrum = target_spectrum_tables(long)

    plot_candidate_heatmap(spectrum)
    plot_selected_random_coverage(family_summary)

    source_summary = pd.read_csv(OUT / "chembl_selected_vs_random_source_summary.csv")
    summary = {
        "n_high_confidence_events": int(events["event_id"].nunique()),
        "n_external_universe_rows": int(len(long)),
        "n_main_family_rows": int(long["fragment_family"].isin(MAIN_FAMILIES).sum()),
        "n_fetch_candidate_rows": int(fetch_summary["missing_compound_family_rows"].sum()) if len(fetch_summary) else 0,
        "n_chembl_event_target_rows_from_cache": int(len(event_targets)),
        "n_selected_mapped_families_from_cache": int(
            spectrum.loc[(spectrum["source"] == "selected") & (spectrum["unique_molecules_with_targets"] > 0), "fragment_family"].nunique()
        ),
        "source_level_chembl_summary": source_summary.to_dict(orient="records"),
    }
    with (OUT / "external_support_v2_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    write_recommendations(family_summary, fetch_summary, spectrum)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
