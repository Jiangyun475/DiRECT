#!/usr/bin/env python3
"""Build Figure 6 population-level attribution analysis.

This script intentionally treats chemical fragments and transcript windows as
model-attribution handles. The outputs support population-level association and
enrichment claims, not direct causal claims.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit import RDLogger
from scipy.stats import chi2_contingency, fisher_exact
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[4]
MANUSCRIPT = ROOT / "01_MANUSCRIPT_AND_HANDOFF/NMIv3/nature_style_rewrite_cn"
INPUT_CASES = (
    ROOT
    / "99_RAW_PROJECT_LINKS/main_model_exp15_01_full/cv5_explain_v2_causal/cases/all_ranked_cases.csv"
)
GENE_INFO = ROOT / "03_DATA/metadata/gene_info.csv"
COMPOUND_ANNOT = (
    ROOT
    / "04_EXPLAINABILITY/full_cv5_explain_outputs/cds_domain_drug_class_analysis/selected_region_events_moa_annotated.csv"
)
DRUG_CLASS_TIER_SUMMARY = (
    ROOT
    / "04_EXPLAINABILITY/full_cv5_explain_outputs/cds_domain_drug_class_analysis/drug_class_consistency_tiers/tier_summary.csv"
)
OUT = MANUSCRIPT / "figure6_population_attribution"
TABLES = MANUSCRIPT / "tables"
FIGURES = MANUSCRIPT / "figures"


MIN_CONFIDENCE = 0.90
MIN_FAMILY_EVENTS = 50
MIN_FAMILY_COMPOUNDS = 10
MIN_EDGE_EVENTS = 25
MIN_EDGE_COMPOUNDS = 5
BOOTSTRAPS = 200
RNG_SEED = 20260518


@dataclass(frozen=True)
class SmartsRule:
    family: str
    smarts: str
    priority: int
    description: str


CHEM_RULES = [
    SmartsRule("hydroxamate", "[NX3][CX3](=[OX1])[OX2H,OX1-]", 1, "hydroxamate-like metal-binding group"),
    SmartsRule("sulfonamide", "[SX4](=[OX1])(=[OX1])[NX3]", 2, "sulfonamide/sulfonyl amide"),
    SmartsRule("urea_or_carbamate", "[NX3][CX3](=[OX1])[NX3,OX2]", 3, "urea or carbamate-like carbonyl nitrogen motif"),
    SmartsRule("amino_alcohol", "[NX3;!$(N=*)][C;!$(C=*)][C;!$(C=*)][OX2H,OX2]", 4, "aliphatic amino alcohol"),
    SmartsRule("tertiary_amine", "[NX3;H0;!$(N=*)]([#6])([#6])[#6]", 5, "tertiary amine"),
    SmartsRule("cyclic_amine", "[NX3;R;!$(N=*)]", 6, "ring nitrogen amine"),
    SmartsRule("aromatic_amine", "[c][NX3;!$(N=*)]", 7, "aryl amine/anilide-like nitrogen attachment"),
    SmartsRule("amide", "[NX3][CX3](=[OX1])[#6]", 8, "amide"),
    SmartsRule("ester_or_lactone", "[CX3](=[OX1])[OX2][#6]", 9, "ester or lactone"),
    SmartsRule("phenol_or_aryl_ether", "[c][OX2H,OX2][#6,H]", 10, "phenol or aryl ether"),
    SmartsRule("halogenated_aromatic", "[c][F,Cl,Br,I]", 11, "halogenated aromatic ring"),
    SmartsRule("heteroaromatic_ring", "[n,o,s;r5,r6]", 12, "heteroaromatic ring atom"),
    SmartsRule("aromatic_ring", "a1aaaaa1", 13, "six-membered aromatic ring"),
    SmartsRule("aliphatic_heterocycle", "[C,N,O,S;r5,r6;!a]", 14, "non-aromatic heterocyclic fragment"),
]


GENE_PROGRAM_RULES = [
    ("heat_shock_chaperone", ("HSP", "DNAJ", "BAG", "STIP", "HSF"), ("heat shock", "chaperone")),
    (
        "proteasome_ubiquitin",
        ("PSM", "UBE", "UBC", "USP", "VCP", "CUL", "NEDD", "SKP"),
        ("proteasome", "ubiquitin", "ubiquitin-like"),
    ),
    (
        "interferon_immune",
        ("IFI", "IFIT", "IFITM", "IRF", "STAT", "PLSCR", "HLA", "OAS"),
        ("interferon", "immune", "antigen"),
    ),
    (
        "er_stress_secretory",
        ("EDEM", "HERP", "ATF", "DDIT", "SEC", "COP", "COG", "GOLG", "GOSR", "RAB", "ARF"),
        ("endoplasmic", "golgi", "vesicle", "secretory", "trafficking", "unfolded protein"),
    ),
    (
        "cell_cycle_dna_damage",
        ("CDK", "CCN", "CDC", "CHEK", "MCM", "PCNA", "TOP", "RAD", "BRCA", "GADD", "CDKN"),
        ("cell cycle", "DNA damage", "replication", "checkpoint"),
    ),
    (
        "apoptosis_cell_death",
        ("CASP", "BCL", "BAX", "BAK", "FAS", "TNF", "BBC3"),
        ("apoptosis", "cell death", "caspase"),
    ),
    (
        "chromatin_transcription",
        ("HDAC", "KDM", "KAT", "HIST", "SMAR", "CHD", "TAF", "POLR", "CREB", "DNMT"),
        ("chromatin", "histone", "transcription", "RNA polymerase"),
    ),
    (
        "kinase_phosphatase_signaling",
        ("MAPK", "DUSP", "PTP", "PRK", "PIK", "AKT", "RAF", "GSK", "ABL", "FGF", "EGF"),
        ("kinase", "phosphatase", "signal transduction"),
    ),
    (
        "mitochondrial_metabolism",
        ("NDUF", "COX", "ATP5", "SLC25", "SDH", "IDH", "ACAD", "HK", "LDH", "PDK", "CYB"),
        ("mitochond", "metabolic", "oxidative", "dehydrogenase"),
    ),
    (
        "rna_processing_translation",
        ("SRSF", "HNRN", "SF3", "RPL", "RPS", "EIF", "DDX", "RBM", "LSM"),
        ("RNA binding", "splicing", "ribosomal", "translation"),
    ),
]


FAMILY_LABELS = {
    "amino_alcohol": "Amino alcohol",
    "amide": "Amide",
    "aromatic_amine": "Aromatic amine",
    "aromatic_ring": "Aromatic ring",
    "halogenated_aromatic": "Halogenated aromatic",
    "heteroaromatic_ring": "Heteroaromatic ring",
    "aliphatic_heterocycle": "Aliphatic heterocycle",
    "ester_or_lactone": "Ester / lactone",
    "tertiary_amine": "Tertiary amine",
    "cyclic_amine": "Cyclic amine",
    "urea_or_carbamate": "Urea / carbamate",
    "unassigned_heteroatom": "Other heteroatom",
    "unassigned_aliphatic": "Other aliphatic",
    "unassigned_aromatic": "Other aromatic",
    "unassigned_heteroaromatic": "Other heteroaromatic",
    "unassigned": "Unassigned",
}


def family_label(value: str) -> str:
    return FAMILY_LABELS.get(value, str(value).replace("_", " ").title())


REPRESENTATIVE_FRAGMENT_SMILES = {
    "amino_alcohol": "C[C@H](N)[C@@H](CO)OC",
    "amide": "CC(=O)N1[C@H](C)C[C@@H]1C",
    "aromatic_amine": "Nc1ccccc1",
    "aromatic_ring": "c1ccccc1",
    "halogenated_aromatic": "Fc1cccc(I)c1",
    "ester_or_lactone": "CCOC(C)=O",
}


def bh(pvals: Iterable[float]) -> np.ndarray:
    values = list(pvals)
    if not values:
        return np.array([])
    return multipletests(values, method="fdr_bh")[1]


def odds_ratio_from_counts(up: int, down: int, total_up: int, total_down: int) -> tuple[float, float, float]:
    table = [[up + 0.5, down + 0.5], [total_up - up + 0.5, total_down - down + 0.5]]
    raw = [[up, down], [total_up - up, total_down - down]]
    odds, p = fisher_exact(raw, alternative="two-sided")
    log_or = math.log(table[0][0] * table[1][1] / (table[0][1] * table[1][0]))
    if not math.isfinite(odds):
        odds = math.exp(log_or)
    return odds, log_or, p


def parse_atoms(value: object) -> list[int]:
    if pd.isna(value):
        return []
    return [int(x) for x in str(value).split(",") if x.strip() != ""]


def fragment_smiles(smiles: str, atoms: list[int]) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not atoms:
        return None
    try:
        return Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, canonical=True)
    except Exception:
        return None


def compile_rules() -> list[tuple[SmartsRule, Chem.Mol]]:
    compiled = []
    for rule in CHEM_RULES:
        mol = Chem.MolFromSmarts(rule.smarts)
        if mol is None:
            raise ValueError(f"Invalid SMARTS for {rule.family}: {rule.smarts}")
        compiled.append((rule, mol))
    return compiled


def annotate_fragment_family(frag: str | None, compiled_rules: list[tuple[SmartsRule, Chem.Mol]]) -> list[str]:
    if not frag:
        return ["unassigned"]
    mol = Chem.MolFromSmiles(frag)
    if mol is None:
        return ["unassigned"]
    hits = []
    for rule, patt in compiled_rules:
        if mol.HasSubstructMatch(patt):
            hits.append((rule.priority, rule.family))
    if not hits:
        hetero = any(atom.GetAtomicNum() not in (1, 6) for atom in mol.GetAtoms())
        aromatic = any(atom.GetIsAromatic() for atom in mol.GetAtoms())
        if hetero and aromatic:
            return ["unassigned_heteroaromatic"]
        if hetero:
            return ["unassigned_heteroatom"]
        if aromatic:
            return ["unassigned_aromatic"]
        return ["unassigned_aliphatic"]
    return [name for _, name in sorted(set(hits))]


def classify_gene_programs(symbol: str, title: str) -> list[str]:
    symbol_u = str(symbol or "").upper()
    title_l = str(title or "").lower()
    programs = []
    for program, prefixes, keywords in GENE_PROGRAM_RULES:
        if any(symbol_u.startswith(p) for p in prefixes) or any(k.lower() in title_l for k in keywords):
            programs.append(program)
    return programs or ["other_landmark_gene"]


def stratified_or_p(df: pd.DataFrame, family_col: str, family: str) -> tuple[float, float]:
    arrays = []
    for _, g in df.groupby(["cell", "fold"], dropna=False):
        exposed = g[family_col] == family
        up_exp = int(((g["label_int"] == 1) & exposed).sum())
        down_exp = int(((g["label_int"] == 0) & exposed).sum())
        up_un = int(((g["label_int"] == 1) & ~exposed).sum())
        down_un = int(((g["label_int"] == 0) & ~exposed).sum())
        if up_exp + down_exp + up_un + down_un == 0:
            continue
        arrays.append([[up_exp + 0.5, down_exp + 0.5], [up_un + 0.5, down_un + 0.5]])
    if len(arrays) < 2:
        return np.nan, np.nan
    try:
        st = StratifiedTable(np.asarray(arrays).transpose(1, 2, 0))
        return float(st.oddsratio_pooled), float(st.test_null_odds().pvalue)
    except Exception:
        return np.nan, np.nan


def bootstrap_log_or(df: pd.DataFrame, family_col: str, family: str, rng: np.random.Generator) -> tuple[float, float]:
    compounds = df["compound_id"].dropna().unique()
    if len(compounds) < MIN_FAMILY_COMPOUNDS:
        return np.nan, np.nan
    total_up = int((df["label_int"] == 1).sum())
    total_down = int((df["label_int"] == 0).sum())
    logs = []
    compound_to_idx = df.groupby("compound_id").indices
    for _ in range(BOOTSTRAPS):
        sampled = rng.choice(compounds, size=len(compounds), replace=True)
        idx = np.concatenate([compound_to_idx[c] for c in sampled if c in compound_to_idx])
        b = df.iloc[idx]
        up = int(((b["label_int"] == 1) & (b[family_col] == family)).sum())
        down = int(((b["label_int"] == 0) & (b[family_col] == family)).sum())
        _, log_or, _ = odds_ratio_from_counts(up, down, total_up, total_down)
        logs.append(log_or)
    return float(np.percentile(logs, 2.5)), float(np.percentile(logs, 97.5))


def family_direction_table(df: pd.DataFrame, family_col: str, label: str) -> pd.DataFrame:
    rows = []
    total_up = int((df["label_int"] == 1).sum())
    total_down = int((df["label_int"] == 0).sum())
    rng = np.random.default_rng(RNG_SEED + (11 if label == "selected" else 23))
    for family, g in df.groupby(family_col, dropna=False):
        n = len(g)
        if n < MIN_FAMILY_EVENTS or g["compound_id"].nunique() < MIN_FAMILY_COMPOUNDS:
            continue
        up = int((g["label_int"] == 1).sum())
        down = int((g["label_int"] == 0).sum())
        odds, log_or, p = odds_ratio_from_counts(up, down, total_up, total_down)
        mh_or, mh_p = stratified_or_p(df, family_col, family)
        ci_low, ci_high = bootstrap_log_or(df, family_col, family, rng)
        rows.append(
            {
                "fragment_source": label,
                "fragment_family": family,
                "n_events": n,
                "n_compounds": g["compound_id"].nunique(),
                "n_genes": g["gene_id"].nunique(),
                "n_cells": g["cell"].nunique(),
                "up_n": up,
                "down_n": down,
                "up_fraction": up / n,
                "odds_ratio_up": odds,
                "log_odds_ratio_up": log_or,
                "fisher_p": p,
                "mh_odds_ratio_up": mh_or,
                "mh_p": mh_p,
                "bootstrap_log_or_low": ci_low,
                "bootstrap_log_or_high": ci_high,
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out["fisher_q"] = bh(out["fisher_p"].fillna(1.0))
        out["mh_q"] = bh(out["mh_p"].fillna(1.0))
    return out.sort_values(["mh_q", "n_events"], ascending=[True, False])


def build_family_long(events: pd.DataFrame, selected_col: str, output_col: str) -> pd.DataFrame:
    rows = []
    for event_id, families in zip(events["event_id"], events[selected_col]):
        for family in families:
            rows.append({"event_id": event_id, output_col: family})
    return pd.DataFrame(rows)


def build_program_registry(gene_info: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in gene_info.itertuples(index=False):
        programs = classify_gene_programs(row.gene_symbol, row.gene_title)
        for program in programs:
            rows.append(
                {
                    "gene_id": row.gene_id,
                    "gene_symbol": row.gene_symbol,
                    "gene_title": row.gene_title,
                    "gene_program": program,
                    "annotation_source": "symbol/title rule",
                }
            )
    return pd.DataFrame(rows)


def edge_enrichment(events_long: pd.DataFrame, program_long: pd.DataFrame, source: str) -> pd.DataFrame:
    base = events_long.merge(program_long[["event_id", "gene_program"]], on="event_id", how="inner")
    rows = []
    for direction, ddf in base.groupby("label_int"):
        direction_name = "up" if int(direction) == 1 else "down"
        total_events = ddf["event_id"].nunique()
        if total_events == 0:
            continue
        for family, fdf in ddf.groupby("fragment_family"):
            fam_events = set(fdf["event_id"].unique())
            if len(fam_events) < MIN_EDGE_EVENTS:
                continue
            for program, pdf in ddf.groupby("gene_program"):
                prog_events = set(pdf["event_id"].unique())
                overlap = len(fam_events & prog_events)
                if overlap < MIN_EDGE_EVENTS:
                    continue
                compounds = ddf[ddf["event_id"].isin(fam_events & prog_events)]["compound_id"].nunique()
                if compounds < MIN_EDGE_COMPOUNDS:
                    continue
                table = [
                    [overlap, len(fam_events) - overlap],
                    [len(prog_events) - overlap, total_events - len(fam_events | prog_events)],
                ]
                odds, p = fisher_exact(table, alternative="greater")
                rows.append(
                    {
                        "fragment_source": source,
                        "direction": direction_name,
                        "fragment_family": family,
                        "gene_program": program,
                        "overlap_events": overlap,
                        "family_events": len(fam_events),
                        "program_events": len(prog_events),
                        "direction_events": total_events,
                        "n_compounds": compounds,
                        "odds_ratio": odds,
                        "p": p,
                    }
                )
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = bh(out["p"])
    return out.sort_values(["q", "overlap_events"], ascending=[True, False])


def robustness_table(events: pd.DataFrame, selected_stats: pd.DataFrame, random_stats: pd.DataFrame) -> pd.DataFrame:
    rand = random_stats.set_index("fragment_family")
    rows = []
    for row in selected_stats.itertuples(index=False):
        family = row.fragment_family
        selected_log = row.log_odds_ratio_up
        random_log = rand.loc[family, "log_odds_ratio_up"] if family in rand.index else np.nan
        direction = 1 if selected_log > 0 else -1
        fold_dirs = []
        for fold, g in events.groupby("fold"):
            if (g["selected_family_primary"] == family).sum() < 10:
                continue
            total_up = int((g["label_int"] == 1).sum())
            total_down = int((g["label_int"] == 0).sum())
            up = int(((g["label_int"] == 1) & (g["selected_family_primary"] == family)).sum())
            down = int(((g["label_int"] == 0) & (g["selected_family_primary"] == family)).sum())
            _, log_or, _ = odds_ratio_from_counts(up, down, total_up, total_down)
            fold_dirs.append(np.sign(log_or))
        cell_dirs = []
        for cell, g in events.groupby("cell"):
            if (g["selected_family_primary"] == family).sum() < 10:
                continue
            total_up = int((g["label_int"] == 1).sum())
            total_down = int((g["label_int"] == 0).sum())
            up = int(((g["label_int"] == 1) & (g["selected_family_primary"] == family)).sum())
            down = int(((g["label_int"] == 0) & (g["selected_family_primary"] == family)).sum())
            _, log_or, _ = odds_ratio_from_counts(up, down, total_up, total_down)
            cell_dirs.append(np.sign(log_or))
        leave_one_dirs = []
        for cell in sorted(events["cell"].unique()):
            g = events[events["cell"] != cell]
            if (g["selected_family_primary"] == family).sum() < 20:
                continue
            total_up = int((g["label_int"] == 1).sum())
            total_down = int((g["label_int"] == 0).sum())
            up = int(((g["label_int"] == 1) & (g["selected_family_primary"] == family)).sum())
            down = int(((g["label_int"] == 0) & (g["selected_family_primary"] == family)).sum())
            _, log_or, _ = odds_ratio_from_counts(up, down, total_up, total_down)
            leave_one_dirs.append(np.sign(log_or))
        selected_stronger_than_random = (
            np.isfinite(random_log) and abs(selected_log) > abs(random_log) + 0.05
        )
        bootstrap_pass = (
            np.isfinite(row.bootstrap_log_or_low)
            and np.isfinite(row.bootstrap_log_or_high)
            and (row.bootstrap_log_or_low > 0 or row.bootstrap_log_or_high < 0)
        )
        rows.append(
            {
                "fragment_family": family,
                "direction": "up" if direction > 0 else "down",
                "selected_log_or": selected_log,
                "random_log_or": random_log,
                "selected_minus_random_abs_log_or": abs(selected_log) - abs(random_log)
                if np.isfinite(random_log)
                else np.nan,
                "mh_q": row.mh_q,
                "fdr_pass_q10": row.mh_q < 0.10,
                "bootstrap_pass": bootstrap_pass,
                "selected_stronger_than_random": selected_stronger_than_random,
                "folds_with_sufficient_events": len(fold_dirs),
                "fold_direction_consistency": float(np.mean([d == direction for d in fold_dirs]))
                if fold_dirs
                else np.nan,
                "cells_with_sufficient_events": len(cell_dirs),
                "cell_direction_consistency": float(np.mean([d == direction for d in cell_dirs]))
                if cell_dirs
                else np.nan,
                "leave_one_cell_direction_consistency": float(
                    np.mean([d == direction for d in leave_one_dirs])
                )
                if leave_one_dirs
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("mh_q")


def plot_figure6(
    events: pd.DataFrame,
    selected_stats: pd.DataFrame,
    random_stats: pd.DataFrame,
    robust: pd.DataFrame,
    tier_summary: pd.DataFrame,
    out_png: Path,
    out_pdf: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(10.9, 8.7), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.04, wspace=0.08, hspace=0.08)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.08, 1.0], height_ratios=[0.62, 1.0, 1.0])
    ax_struct = fig.add_subplot(gs[0, :])
    ax_a = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[2, 0])
    ax_d = fig.add_subplot(gs[2, 1])

    # A: representative selected fragments.
    ax_struct.axis("off")
    ax_struct.set_title("A  Representative selected substructures", loc="left", fontweight="bold")
    rep_families = [
        "amino_alcohol",
        "amide",
        "aromatic_amine",
        "aromatic_ring",
        "halogenated_aromatic",
        "ester_or_lactone",
    ]
    stat_lookup = selected_stats.set_index("fragment_family")
    n = len(rep_families)
    for i, family in enumerate(rep_families):
        smi = REPRESENTATIVE_FRAGMENT_SMILES[family]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        img = Draw.MolToImage(mol, size=(230, 145), kekulize=True)
        x0 = i / n + 0.012
        width = 0.145
        inset = ax_struct.inset_axes([x0, 0.22, width, 0.62])
        inset.imshow(img)
        inset.set_xticks([])
        inset.set_yticks([])
        row = stat_lookup.loc[family]
        direction = "up" if row["log_odds_ratio_up"] > 0 else "down"
        edge_color = "#b44d4d" if direction == "up" else "#3f6fa3"
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.4)
            spine.set_edgecolor(edge_color)
        ax_struct.text(
            x0 + width / 2,
            0.10,
            f"{family_label(family)}\n{direction}, n={int(row['n_events']):,}",
            ha="center",
            va="top",
            fontsize=7,
            color="#25364a",
            transform=ax_struct.transAxes,
        )

    # B: selected direction enrichment
    b = selected_stats[
        (selected_stats["fragment_family"].str.startswith("unassigned") == False)
        & (selected_stats["mh_q"] < 0.15)
    ].copy()
    b = b.reindex(b["log_odds_ratio_up"].abs().sort_values(ascending=False).index).head(14)
    b = b.sort_values("log_odds_ratio_up")
    b["fragment_label"] = b["fragment_family"].map(family_label)
    colors = np.where(b["log_odds_ratio_up"] > 0, "#b44d4d", "#3f6fa3")
    sizes = np.clip(np.sqrt(b["n_events"]) * 8, 28, 160)
    ax_a.axvline(0, color="#8b95a1", lw=0.9)
    ax_a.scatter(b["log_odds_ratio_up"], b["fragment_label"], s=sizes, c=colors, alpha=0.9)
    for _, r in b.iterrows():
        ax_a.plot([r["bootstrap_log_or_low"], r["bootstrap_log_or_high"]], [r["fragment_label"]] * 2, color="#333333", lw=0.8, alpha=0.65)
    ax_a.set_xlabel("log odds ratio for up-response")
    ax_a.set_title("B  Direction enrichment of selected fragments", loc="left", fontweight="bold")
    ax_a.tick_params(axis="y", labelsize=8)

    # C: selected vs random comparison
    c = b[["fragment_family", "log_odds_ratio_up"]].merge(
        random_stats[["fragment_family", "log_odds_ratio_up"]],
        on="fragment_family",
        suffixes=("_selected", "_random"),
        how="left",
    )
    c = c.sort_values("log_odds_ratio_up_selected")
    c["fragment_label"] = c["fragment_family"].map(family_label)
    ax_b.axvline(0, color="#8b95a1", lw=0.9)
    for _, r in c.iterrows():
        ax_b.plot(
            [r["log_odds_ratio_up_random"], r["log_odds_ratio_up_selected"]],
            [r["fragment_label"], r["fragment_label"]],
            color="#aeb7c2",
            lw=1.0,
        )
    ax_b.scatter(c["log_odds_ratio_up_random"], c["fragment_label"], s=28, facecolors="white", edgecolors="#4a5568", linewidths=1.2, label="random")
    ax_b.scatter(c["log_odds_ratio_up_selected"], c["fragment_label"], s=34, color="#25364a", label="selected")
    ax_b.set_xlabel("log odds ratio for up-response")
    ax_b.set_title("C  Selected vs random fragments", loc="left", fontweight="bold")
    ax_b.tick_params(axis="y", labelsize=8)
    ax_b.legend(frameon=False, loc="lower right", handletextpad=0.6)

    # D: transcript-side organization by drug class.
    tier_labels = {
        "all": "all",
        "faithful_margin_gt0_drop_ge1": "faithful",
        "high_margin_ge0p5_drop_ge1": "high",
        "strict_margin_ge1_drop_ge2": "strict",
    }
    d = tier_summary.copy()
    d["tier_short"] = d["tier"].map(tier_labels).fillna(d["tier"])
    x = np.arange(len(d))
    ax_c.plot(x, d["within_selected_jaccard_mean"], marker="o", ms=4.2, lw=1.8, color="#25364a", label="within class, selected")
    ax_c.plot(x, d["between_selected_jaccard_mean"], marker="o", ms=4.2, lw=1.2, color="#9aa5b1", label="between class, selected")
    ax_c.plot(x, d["within_random_jaccard_mean"], marker="o", ms=4.2, lw=1.2, color="#b44d4d", label="within class, random")
    ax_c.set_xticks(x, d["tier_short"], rotation=0)
    ax_c.set_ylabel("transcript-window Jaccard", labelpad=4)
    ax_c.set_ylim(0.25, 0.82)
    ax_c.set_title("D  Drug-class consistency of selected transcript windows", loc="left", fontweight="bold")
    ax_c.legend(frameon=False, ncols=1, loc="upper left", handlelength=1.4)
    strict = d[d["tier_short"] == "strict"]
    if len(strict):
        r = strict.iloc[0]
        ax_c.text(
            x[-1],
            r["within_selected_jaccard_mean"] + 0.035,
            f"within-random Δ={r['within_selected_minus_random_jaccard']:.2f}",
            ha="right",
            fontsize=7.5,
            color="#25364a",
        )

    # E: robustness matrix
    e = robust[
        (robust["fragment_family"].str.startswith("unassigned") == False)
        & (robust["mh_q"] < 0.15)
    ].copy()
    e = e.sort_values("mh_q").head(9)
    e["fragment_label"] = e["fragment_family"].map(family_label)
    checks = [
        ("FDR", "fdr_pass_q10"),
        ("bootstrap", "bootstrap_pass"),
        ("selected>random", "selected_stronger_than_random"),
        ("fold", "fold_direction_consistency"),
        ("cell", "leave_one_cell_direction_consistency"),
    ]
    ax_d.set_xlim(-0.5, len(checks) - 0.5)
    ax_d.set_ylim(-0.5, len(e) - 0.5)
    ax_d.set_xticks(range(len(checks)), [x[0] for x in checks], rotation=45, ha="right", fontsize=8)
    ax_d.set_yticks(range(len(e)), e["fragment_label"], fontsize=7)
    for yi, (_, r) in enumerate(e.iterrows()):
        for xi, (_, col) in enumerate(checks):
            val = r[col]
            if isinstance(val, (bool, np.bool_)):
                score = 1.0 if val else 0.0
            elif pd.isna(val):
                score = 0.0
            else:
                score = float(val)
            color = "#25364a" if score >= 0.8 else ("#9aa5b1" if score >= 0.5 else "#e6e9ed")
            ax_d.scatter(xi, yi, s=58, color=color, marker="s")
    ax_d.set_title("E  Robustness gates", loc="left", fontweight="bold")
    for spine in ax_d.spines.values():
        spine.set_visible(False)
    ax_d.tick_params(length=0)

    fig.savefig(out_png, dpi=450, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    cols = [
        "cell",
        "fold",
        "dataset_index",
        "compound_id",
        "gene_id",
        "smiles",
        "label",
        "logit",
        "prob",
        "correct",
        "confidence",
        "gene_margin",
        "chem_margin",
        "fragment_margin",
        "strict_case",
        "selected_fragment_atoms",
        "random_fragment_atoms",
        "selected_gene_start",
        "selected_gene_end",
        "random_gene_start",
        "random_gene_end",
        "gene_selected_abs_drop",
        "gene_random_abs_drop",
        "fragment_selected_abs_drop",
        "fragment_random_abs_drop",
    ]
    raw = pd.read_csv(INPUT_CASES, usecols=cols)
    gene_info = pd.read_csv(GENE_INFO)
    raw = raw.merge(
        gene_info[["gene_id", "gene_symbol", "gene_title", "sequence_length"]],
        on="gene_id",
        how="left",
    )
    compound_annot = pd.read_csv(
        COMPOUND_ANNOT,
        usecols=["compound_id", "cmap_name", "compound_target", "compound_moa"],
    )
    compound_annot = (
        compound_annot.dropna(how="all", subset=["cmap_name", "compound_target", "compound_moa"])
        .sort_values(["compound_id", "cmap_name"])
        .drop_duplicates("compound_id")
    )
    raw = raw.merge(compound_annot, on="compound_id", how="left")
    events = raw[
        (raw["correct"] == True)
        & (raw["strict_case"] == True)
        & (raw["confidence"] >= MIN_CONFIDENCE)
        & (raw["gene_margin"] > 0)
        & (raw["fragment_margin"] > 0)
    ].copy()
    events["event_id"] = np.arange(len(events))
    events["label_int"] = events["label"].astype(int)

    compiled_rules = compile_rules()
    selected_cache: dict[tuple[str, str], str | None] = {}
    random_cache: dict[tuple[str, str], str | None] = {}
    selected_fragments = []
    random_fragments = []
    selected_families = []
    random_families = []
    for row in events.itertuples(index=False):
        sel_atoms_s = str(row.selected_fragment_atoms)
        rnd_atoms_s = str(row.random_fragment_atoms)
        sel_key = (row.smiles, sel_atoms_s)
        rnd_key = (row.smiles, rnd_atoms_s)
        if sel_key not in selected_cache:
            selected_cache[sel_key] = fragment_smiles(row.smiles, parse_atoms(sel_atoms_s))
        if rnd_key not in random_cache:
            random_cache[rnd_key] = fragment_smiles(row.smiles, parse_atoms(rnd_atoms_s))
        sel = selected_cache[sel_key]
        rnd = random_cache[rnd_key]
        selected_fragments.append(sel)
        random_fragments.append(rnd)
        selected_families.append(annotate_fragment_family(sel, compiled_rules))
        random_families.append(annotate_fragment_family(rnd, compiled_rules))
    events["selected_fragment_smiles"] = selected_fragments
    events["random_fragment_smiles"] = random_fragments
    events["selected_families"] = selected_families
    events["random_families"] = random_families
    events["selected_family_primary"] = [x[0] for x in selected_families]
    events["random_family_primary"] = [x[0] for x in random_families]

    program_registry = build_program_registry(gene_info)
    program_map = program_registry.groupby("gene_id")["gene_program"].apply(list).to_dict()
    events["gene_programs"] = events["gene_id"].map(program_map).apply(lambda x: x if isinstance(x, list) else ["other_landmark_gene"])
    events["gene_program_primary"] = [x[0] for x in events["gene_programs"]]

    keep_cols = [
        "event_id",
        "cell",
        "fold",
        "dataset_index",
        "compound_id",
        "cmap_name",
        "compound_target",
        "compound_moa",
        "gene_id",
        "gene_symbol",
        "gene_title",
        "sequence_length",
        "label_int",
        "logit",
        "prob",
        "confidence",
        "gene_margin",
        "chem_margin",
        "fragment_margin",
        "gene_selected_abs_drop",
        "gene_random_abs_drop",
        "fragment_selected_abs_drop",
        "fragment_random_abs_drop",
        "selected_gene_start",
        "selected_gene_end",
        "random_gene_start",
        "random_gene_end",
        "selected_fragment_smiles",
        "random_fragment_smiles",
        "selected_family_primary",
        "random_family_primary",
        "gene_program_primary",
    ]
    events[keep_cols].to_csv(OUT / "figure6_event_level_attribution_table.csv", index=False)

    family_rows = []
    for source, frag_col, fam_col in [
        ("selected", "selected_fragment_smiles", "selected_families"),
        ("random", "random_fragment_smiles", "random_families"),
    ]:
        for frag, families in zip(events[frag_col], events[fam_col]):
            for fam in families:
                family_rows.append({"fragment_source": source, "fragment_smiles": frag, "fragment_family": fam})
    family_registry = (
        pd.DataFrame(family_rows)
        .groupby(["fragment_source", "fragment_smiles", "fragment_family"], dropna=False)
        .size()
        .reset_index(name="n_events")
        .sort_values(["fragment_source", "n_events"], ascending=[True, False])
    )
    rules_df = pd.DataFrame([rule.__dict__ for rule in CHEM_RULES])
    family_registry = family_registry.merge(rules_df[["family", "smarts", "description"]], left_on="fragment_family", right_on="family", how="left").drop(columns=["family"])
    family_registry.to_csv(TABLES / "fragment_family_registry.csv", index=False)
    program_registry.to_csv(TABLES / "gene_program_registry.csv", index=False)

    selected_stats = family_direction_table(events, "selected_family_primary", "selected")
    random_stats = family_direction_table(events, "random_family_primary", "random")
    direction_stats = pd.concat([selected_stats, random_stats], ignore_index=True)
    direction_stats.to_csv(TABLES / "table6_fragment_direction_enrichment.csv", index=False)
    table6_main = selected_stats[
        (selected_stats["fragment_family"].str.startswith("unassigned") == False)
        & (selected_stats["mh_q"] < 0.15)
    ].copy()
    table6_main["fragment_family"] = table6_main["fragment_family"].map(family_label)
    table6_main["direction_bias"] = np.where(table6_main["log_odds_ratio_up"] > 0, "up", "down")
    table6_main = table6_main[
        [
            "fragment_family",
            "direction_bias",
            "n_events",
            "n_compounds",
            "up_fraction",
            "mh_odds_ratio_up",
            "mh_q",
            "bootstrap_log_or_low",
            "bootstrap_log_or_high",
        ]
    ].sort_values("mh_q")
    with (TABLES / "table6_fragment_direction_enrichment.md").open("w", encoding="utf-8") as f:
        f.write("| Fragment family | Bias | Events | Compounds | Up fraction | MH OR for up | MH q | Bootstrap logOR 95% CI |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---|\n")
        for r in table6_main.itertuples(index=False):
            q_text = "<1e-300" if r.mh_q == 0 else f"{r.mh_q:.2e}"
            f.write(
                f"| {r.fragment_family} | {r.direction_bias} | {int(r.n_events):,} | "
                f"{int(r.n_compounds):,} | {r.up_fraction:.3f} | {r.mh_odds_ratio_up:.3f} | "
                f"{q_text} | [{r.bootstrap_log_or_low:.3f}, {r.bootstrap_log_or_high:.3f}] |\n"
            )

    selected_long = events[["event_id", "cell", "fold", "compound_id", "gene_id", "label_int"]].merge(
        build_family_long(events, "selected_families", "fragment_family"), on="event_id", how="inner"
    )
    random_long = events[["event_id", "cell", "fold", "compound_id", "gene_id", "label_int"]].merge(
        build_family_long(events, "random_families", "fragment_family"), on="event_id", how="inner"
    )
    program_long_rows = []
    for event_id, programs in zip(events["event_id"], events["gene_programs"]):
        for program in programs:
            program_long_rows.append({"event_id": event_id, "gene_program": program})
    program_long = pd.DataFrame(program_long_rows)

    selected_edges = edge_enrichment(selected_long, program_long, "selected")
    random_edges = edge_enrichment(random_long, program_long, "random")
    edges = pd.concat([selected_edges, random_edges], ignore_index=True)
    edges.to_csv(TABLES / "table7_fragment_gene_program_edges.csv", index=False)

    robust = robustness_table(events, selected_stats, random_stats)
    robust.to_csv(TABLES / "table8_figure6_robustness_checks.csv", index=False)

    # Transcript-window position check for Methods/notes.
    events["selected_center_frac"] = (
        (events["selected_gene_start"] + events["selected_gene_end"]) / 2
    ) / events["sequence_length"].clip(lower=1)
    events["selected_center_bin"] = pd.cut(
        events["selected_center_frac"].clip(0, 1),
        bins=[-0.01, 0.2, 0.4, 0.6, 0.8, 1.01],
        labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
    )
    position = pd.crosstab(events["selected_center_bin"], events["label_int"])
    position.to_csv(TABLES / "table9_figure6_transcript_position_by_direction.csv")
    chi2, pos_p, _, _ = chi2_contingency(position)

    tier_summary = pd.read_csv(DRUG_CLASS_TIER_SUMMARY)

    summary = {
        "input_cases": str(INPUT_CASES),
        "all_case_rows": int(len(raw)),
        "filtered_events": int(len(events)),
        "confidence_threshold": MIN_CONFIDENCE,
        "selected_unique_fragment_smiles": int(events["selected_fragment_smiles"].nunique()),
        "random_unique_fragment_smiles": int(events["random_fragment_smiles"].nunique()),
        "selected_primary_fragment_families": int(events["selected_family_primary"].nunique()),
        "gene_programs": int(events["gene_program_primary"].nunique()),
        "table6_rows": int(len(direction_stats)),
        "table7_rows": int(len(edges)),
        "table8_rows": int(len(robust)),
        "transcript_position_chi2_p": float(pos_p),
        "drug_class_strict_within_selected_jaccard": float(
            tier_summary.loc[
                tier_summary["tier"] == "strict_margin_ge1_drop_ge2",
                "within_selected_jaccard_mean",
            ].iloc[0]
        ),
        "drug_class_strict_within_random_jaccard": float(
            tier_summary.loc[
                tier_summary["tier"] == "strict_margin_ge1_drop_ge2",
                "within_random_jaccard_mean",
            ].iloc[0]
        ),
        "drug_class_strict_within_vs_between_p": float(
            tier_summary.loc[
                tier_summary["tier"] == "strict_margin_ge1_drop_ge2",
                "mannwhitney_within_vs_between_p",
            ].iloc[0]
        ),
    }
    pd.Series(summary).to_json(OUT / "figure6_analysis_summary.json", indent=2, force_ascii=False)

    plot_figure6(
        events,
        selected_stats,
        random_stats,
        robust,
        tier_summary,
        FIGURES / "figure6_population_attribution_patterns.png",
        FIGURES / "figure6_population_attribution_patterns.pdf",
    )

    print("Figure 6 analysis complete")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
