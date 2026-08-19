#!/usr/bin/env python3
"""Audit provenance, structure identity, checkpoints and strong-label filters.

This script is deliberately diagnostic. It does not make a publication claim;
it records whether the current external DE panel is aligned with the DIRECT
training setup closely enough to be used in Figure 6.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/clean_balanced_external_de_panel"
SOURCE_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"

PANEL = OUT_DIR / "figure6_clean_balanced_external_de_panel_l1000_strict_v1.csv"
COMPOUNDINFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
CTD_IXNS = ROOT / "03_DATA/CTD_chem_gene_ixns.csv"
CTD_PRIORITY = SOURCE_DIR / "figure6_environmental_ctd_priority_chemicals.csv"
CKPT_ROOT = PIPELINE6 / "results_direct_legacy"

CELLS = ["A375", "A549", "HT29", "MCF7"]

PUBCHEM_EXPECTED = {
    # PubChem pages are JavaScript-heavy in the current environment, so these
    # CIDs are recorded as cross-check targets. InChIKey comparison below is
    # based on local RDKit and local CTD/LINCS metadata.
    "Benzo(a)pyrene": {
        "pubchem_cid": "2336",
        "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2336",
        "expected_connectivity_inchikey14": "FMMWHPNWAFZXNH",
    },
    "Trichostatin A": {
        "pubchem_cid": "444732",
        "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/444732",
        "expected_connectivity_inchikey14": "RTKIYFITIVXBLE",
    },
    "Benzo(a)pyrene diolepoxide I (BPDE)": {
        "pubchem_cid": "42879",
        "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/42879",
        "expected_connectivity_inchikey14": "DQEPMTIXHXSFOR",
        "note": "PubChem CID 42879 is a stereospecific BPDE entry; the current panel SMILES is non-isomeric.",
    },
}


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def rdkit_inchikey(smiles: object) -> tuple[str, str, int, int]:
    if pd.isna(smiles) or str(smiles).strip() == "":
        return "", "missing_smiles", 0, 0
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "", "invalid_smiles", 0, 0
    stereo_tags = 0
    for atom in mol.GetAtoms():
        if atom.HasProp("_CIPCode"):
            stereo_tags += 1
    for bond in mol.GetBonds():
        if str(bond.GetStereo()) not in {"STEREONONE", "STEREOANY"}:
            stereo_tags += 1
    try:
        key = inchi.MolToInchiKey(mol)
    except Exception as exc:  # pragma: no cover - depends on RDKit build
        return "", f"inchi_failed:{type(exc).__name__}", mol.GetNumAtoms(), stereo_tags
    return key, "ok", mol.GetNumAtoms(), stereo_tags


def get_ctd_fields(path: Path) -> list[str]:
    lines = path.read_text(errors="ignore").splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "# Fields:" and i + 1 < len(lines):
            return lines[i + 1].strip("# ").split(",")
    raise RuntimeError("Could not find CTD # Fields section")


def summarize_ctd_for_names(names: set[str]) -> pd.DataFrame:
    if not CTD_IXNS.exists():
        return pd.DataFrame()
    fields = get_ctd_fields(CTD_IXNS)
    normalized = {n.lower(): n for n in names}
    rows = []
    for chunk in pd.read_csv(
        CTD_IXNS,
        comment="#",
        names=fields,
        dtype=str,
        chunksize=500_000,
    ):
        hit = chunk[chunk["ChemicalName"].str.lower().isin(normalized.keys())]
        if hit.empty:
            continue
        for chem, g in hit.groupby("ChemicalName"):
            rows.append(
                {
                    "ChemicalName_ctd": chem,
                    "ctd_chemical_ids": "|".join(sorted(g["ChemicalID"].dropna().unique())),
                    "ctd_casrn": "|".join(sorted(g["CasRN"].dropna().unique())),
                    "ctd_rows": int(len(g)),
                    "ctd_human_rows": int((g["Organism"] == "Homo sapiens").sum()),
                    "ctd_unique_genes": int(g["GeneSymbol"].nunique()),
                    "ctd_unique_pmids": int(g["PubMedIDs"].dropna().nunique()),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("ChemicalName_ctd")


def compoundinfo_lookup() -> pd.DataFrame:
    if not COMPOUNDINFO.exists():
        return pd.DataFrame()
    cols = ["pert_id", "cmap_name", "canonical_smiles", "inchi_key", "compound_aliases"]
    return pd.read_csv(COMPOUNDINFO, sep="\t", usecols=cols, dtype=str)


def build_structure_qc(panel: pd.DataFrame) -> pd.DataFrame:
    unique = panel[["ChemicalName", "smiles", "standard_inchikey"]].drop_duplicates().copy()
    comp = compoundinfo_lookup()
    ctd_priority = pd.read_csv(CTD_PRIORITY, dtype=str) if CTD_PRIORITY.exists() else pd.DataFrame()
    ctd_summary = summarize_ctd_for_names(set(unique["ChemicalName"].dropna().astype(str)))

    rows = []
    for _, row in unique.iterrows():
        chemical = str(row["ChemicalName"])
        smiles = row.get("smiles", "")
        stored_key = str(row.get("standard_inchikey", "") or "")
        computed_key, rdkit_status, atom_count, stereo_tags = rdkit_inchikey(smiles)
        stored_conn = stored_key.split("-")[0] if stored_key else ""
        computed_conn = computed_key.split("-")[0] if computed_key else ""

        comp_hits = pd.DataFrame()
        if not comp.empty and stored_key:
            comp_hits = comp[comp["inchi_key"] == stored_key]
        priority_hits = pd.DataFrame()
        if not ctd_priority.empty:
            priority_hits = ctd_priority[
                (ctd_priority.get("standard_inchikey", pd.Series(dtype=str)) == stored_key)
                | (ctd_priority.get("ChemicalName", pd.Series(dtype=str)).astype(str).str.lower() == chemical.lower())
            ]
        ctd_hit = ctd_summary[ctd_summary["ChemicalName_ctd"].str.lower() == chemical.lower()] if not ctd_summary.empty else pd.DataFrame()

        pubchem = PUBCHEM_EXPECTED.get(chemical, {})
        pubchem_conn_ok = ""
        if pubchem.get("expected_connectivity_inchikey14"):
            pubchem_conn_ok = str(computed_conn == pubchem["expected_connectivity_inchikey14"])

        identity_status = "pass_local_metadata"
        notes = []
        if rdkit_status != "ok":
            identity_status = "fail_rdkit"
        elif stored_key != computed_key:
            identity_status = "fail_stored_vs_rdkit"
        elif pubchem_conn_ok == "False":
            identity_status = "fail_pubchem_connectivity"
        if comp_hits.empty:
            notes.append("not_found_in_lincs_compoundinfo_by_full_inchikey")
        if priority_hits.empty:
            notes.append("not_found_in_local_ctd_priority_by_name_or_inchikey")
        if ctd_hit.empty:
            notes.append("not_found_in_full_ctd_by_exact_chemical_name")
        if chemical == "Benzo(a)pyrene diolepoxide I (BPDE)":
            identity_status = "stereo_ambiguous_manual_pubchem_ctd_review_required"
            notes.append("current_smiles_is_non_isomeric; BPDE stereoisomer must be manually fixed before drawing structure")
        if pubchem.get("note"):
            notes.append(pubchem["note"])

        rows.append(
            {
                "ChemicalName": chemical,
                "smiles": smiles,
                "stored_standard_inchikey": stored_key,
                "rdkit_computed_inchikey": computed_key,
                "stored_equals_rdkit": stored_key == computed_key,
                "connectivity_block": computed_conn,
                "rdkit_status": rdkit_status,
                "atom_count": atom_count,
                "stereo_tags_in_smiles": stereo_tags,
                "lincs_pert_ids_by_inchikey": "|".join(sorted(comp_hits["pert_id"].dropna().unique())) if not comp_hits.empty else "",
                "lincs_names_by_inchikey": "|".join(sorted(comp_hits["cmap_name"].dropna().unique())) if not comp_hits.empty else "",
                "local_ctd_priority_names": "|".join(sorted(priority_hits.get("ChemicalName", pd.Series(dtype=str)).dropna().unique())) if not priority_hits.empty else "",
                "local_ctd_priority_ids": "|".join(sorted(priority_hits.get("ChemicalID_std", pd.Series(dtype=str)).dropna().astype(str).unique())) if not priority_hits.empty else "",
                "full_ctd_ids_by_exact_name": "|".join(sorted(ctd_hit["ctd_chemical_ids"].dropna().unique())) if not ctd_hit.empty else "",
                "full_ctd_rows_by_exact_name": int(ctd_hit["ctd_rows"].sum()) if not ctd_hit.empty else 0,
                "pubchem_cid_to_manually_check": pubchem.get("pubchem_cid", ""),
                "pubchem_url_to_manually_check": pubchem.get("pubchem_url", ""),
                "pubchem_connectivity_block_matches_expected": pubchem_conn_ok,
                "identity_status": identity_status,
                "manual_review_notes": "; ".join(notes),
            }
        )
    return pd.DataFrame(rows)


def build_checkpoint_provenance() -> pd.DataFrame:
    rows = []
    for cell in CELLS:
        for fold in range(5):
            ckpt = CKPT_ROOT / cell / f"direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"
            meta = read_json(Path(str(ckpt) + ".meta.json"))
            args = meta.get("args", {})
            rows.append(
                {
                    "paper_model_label": "DIRECT",
                    "cell_line": cell,
                    "fold": fold,
                    "checkpoint_path": str(ckpt),
                    "checkpoint_exists": ckpt.exists(),
                    "meta_exists": Path(str(ckpt) + ".meta.json").exists(),
                    "training_data_dir_from_checkpoint_meta": args.get("data_dir", ""),
                    "meta_fold": args.get("fold", ""),
                    "gene_max_len": args.get("gene_max_len", ""),
                    "gene_stride": args.get("gene_stride", ""),
                    "kmer_k": args.get("kmer_k", ""),
                    "operator_rank": args.get("operator_rank", ""),
                    "seed": args.get("seed", ""),
                    "limit_train_batches": args.get("limit_train_batches", ""),
                    "limit_val_batches": args.get("limit_val_batches", ""),
                }
            )
    return pd.DataFrame(rows)


def build_training_data_provenance() -> pd.DataFrame:
    rows = []
    for cell in CELLS:
        data_dir = ROOT / "03_DATA/model_input_4cells" / cell
        dataset_path = data_dir / "dataset.csv"
        meta = read_json(data_dir / "meta.json")
        label_stats = read_json(data_dir / "label_stats.json")
        df = pd.read_csv(dataset_path, usecols=["zscore", "label"])
        rows.append(
            {
                "cell_line": cell,
                "dataset_path": str(dataset_path),
                "dataset_rows_current": int(len(df)),
                "meta_n_samples": meta.get("n_samples", ""),
                "row_count_matches_meta": str(meta.get("n_samples", "") == len(df)),
                "n_compounds_meta": meta.get("n_compounds", ""),
                "n_genes_meta": meta.get("n_genes", ""),
                "label_1_up_current": int((df["label"] == 1).sum()),
                "label_0_down_current": int((df["label"] == 0).sum()),
                "label_stats_up_regulated": label_stats.get("up_regulated", ""),
                "label_stats_down_regulated": label_stats.get("down_regulated", ""),
                "min_abs_zscore": float(df["zscore"].abs().min()),
                "median_abs_zscore": float(df["zscore"].abs().median()),
                "q75_abs_zscore": float(df["zscore"].abs().quantile(0.75)),
                "q90_abs_zscore": float(df["zscore"].abs().quantile(0.90)),
                "training_label_rule_inferred": "label=1 if zscore>0; label=0 if zscore<0; current dataset is prefiltered to abs(zscore)>=2",
                "sequence_encoding": "first 2000 transcript 6-mer tokens, stride=1, from gene_sequences.json; not promoter DNA",
            }
        )
    return pd.DataFrame(rows)


def build_label_tier_audit(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    df["direction_correct_bool"] = df["direction_correct"].astype(str).str.lower().eq("true")
    tiers = [
        ("current_l1000_strict_panel", np.ones(len(df), dtype=bool)),
        ("fdr05_abslogfc05", (df["FDR"] <= 0.05) & (df["abs_logFC"] >= 0.5)),
        ("fdr05_abslogfc10", (df["FDR"] <= 0.05) & (df["abs_logFC"] >= 1.0)),
        ("fdr01_abslogfc10", (df["FDR"] <= 0.01) & (df["abs_logFC"] >= 1.0)),
        ("fdr01_abslogfc20", (df["FDR"] <= 0.01) & (df["abs_logFC"] >= 2.0)),
    ]
    rows = []
    for tier, mask in tiers:
        sub = df[mask].copy()
        rows.append(
            {
                "tier": tier,
                "n": int(len(sub)),
                "n_correct": int(sub["direction_correct_bool"].sum()) if len(sub) else 0,
                "accuracy": float(sub["direction_correct_bool"].mean()) if len(sub) else math.nan,
                "n_up": int((sub["external_direction"] == "up").sum()) if len(sub) else 0,
                "n_down": int((sub["external_direction"] == "down").sum()) if len(sub) else 0,
                "n_chemicals": int(sub["ChemicalName"].nunique()) if len(sub) else 0,
                "n_genes": int(sub["GeneSymbol"].nunique()) if len(sub) else 0,
                "source_counts": json.dumps(sub["source_label"].value_counts().to_dict(), ensure_ascii=False),
                "mean_abs_logFC": float(sub["abs_logFC"].mean()) if len(sub) else math.nan,
                "median_FDR": float(sub["FDR"].median()) if len(sub) else math.nan,
                "mean_confidence": float(sub["mean_confidence"].mean()) if len(sub) else math.nan,
            }
        )
    return pd.DataFrame(rows)


def build_l1000_overlap_audit(panel: pd.DataFrame) -> pd.DataFrame:
    comp = compoundinfo_lookup()
    key_to_brd = {}
    if not comp.empty:
        key_to_brd = comp.dropna(subset=["inchi_key"]).drop_duplicates("inchi_key").set_index("inchi_key")["pert_id"].to_dict()
    df = panel.copy()
    df["compound_id_from_lincs_inchikey"] = df["standard_inchikey"].map(key_to_brd)
    rows = []
    for cell in CELLS:
        sub = df[df["cell_line"] == cell].copy()
        if sub.empty:
            continue
        train_path = ROOT / "03_DATA/model_input_4cells" / cell / "dataset.csv"
        train = pd.read_csv(train_path)
        train["training_direction"] = train["label"].map({1: "up", 0: "down"})
        merged = sub.merge(
            train,
            left_on=["compound_id_from_lincs_inchikey", "GeneID_std"],
            right_on=["compound_id", "gene_id"],
            how="inner",
        )
        rows.append(
            {
                "cell_line": cell,
                "panel_events": int(len(sub)),
                "events_with_lincs_brd_from_inchikey": int(sub["compound_id_from_lincs_inchikey"].notna().sum()),
                "direct_overlap_with_training_compound_gene": int(len(merged)),
                "external_vs_training_direction_agreement": float((merged["external_direction"] == merged["training_direction"]).mean()) if len(merged) else math.nan,
                "direct_prediction_vs_training_direction_agreement": float((merged["predicted_direction"] == merged["training_direction"]).mean()) if len(merged) else math.nan,
                "overlap_chemicals": "|".join(sorted(merged["ChemicalName"].dropna().unique())) if len(merged) else "",
            }
        )
    return pd.DataFrame(rows)


def write_report(
    structure_qc: pd.DataFrame,
    ckpts: pd.DataFrame,
    training: pd.DataFrame,
    label_tiers: pd.DataFrame,
    overlap: pd.DataFrame,
) -> None:
    def md_table(df: pd.DataFrame) -> str:
        if df.empty:
            return "_No rows._"
        table = df.copy()
        for col in table.columns:
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else str(x))
        header = "| " + " | ".join(table.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(table.columns)) + " |"
        body = ["| " + " | ".join(row) + " |" for row in table.astype(str).values.tolist()]
        return "\n".join([header, sep] + body)

    pass_structures = int((structure_qc["identity_status"] == "pass_local_metadata").sum())
    ambiguous_structures = int((structure_qc["identity_status"] != "pass_local_metadata").sum())
    ckpt_ok = int(ckpts["checkpoint_exists"].sum())
    min_abs_z = training["min_abs_zscore"].min()
    main_acc = label_tiers[label_tiers["tier"] == "current_l1000_strict_panel"]["accuracy"].iloc[0]
    fdr01 = label_tiers[label_tiers["tier"] == "fdr01_abslogfc10"].iloc[0]

    report = f"""# Figure 6 External Panel Provenance/QC Audit v1

## 1. Bottom line

This audit supports four conclusions:

1. The DIRECT checkpoints used for external inference are cell-specific. The canonical prediction set is 20 checkpoints: 4 cell lines x 5 folds.
2. The training labels are strong LINCS/L1000 response labels. In the current local `dataset.csv` files, every training row has `abs(zscore) >= 2`, so weak external DE labels should not be used directly.
3. External DE labels remain risky even after stricter filtering. In the current clean L1000-strict panel, accuracy is {main_acc:.3f}; under `FDR<=0.01 & |logFC|>=1`, n={int(fdr01['n'])}, accuracy={fdr01['accuracy']:.3f}.
4. Chemical identity is not yet publication-ready for Figure 6 structures: BaP passes local checks, but BPDE and TSA both require manual PubChem/CTD structure reconciliation before drawing.

## 2. Checkpoints

- expected canonical checkpoints: 20
- found canonical checkpoints: {ckpt_ok}/20
- checkpoint root: `{CKPT_ROOT}`
- pattern: `direct_legacy_r8_Fold{{fold}}_cv5_augbest_{{cell}}_fold{{fold}}.pt`
- external inference must use only the matching cell line:
  - A549 external DE -> A549 fold0-4 checkpoints
  - MCF7 external DE -> MCF7 fold0-4 checkpoints
  - A375/HT29 only if exact-cell external DE is added

## 3. Training label alignment

- data root: `03_DATA/model_input_4cells/<cell>/dataset.csv`
- columns: `compound_id`, `gene_id`, `zscore`, `label`
- inferred label rule: `label=1` for up and `label=0` for down
- current training prefilter: `min(abs(zscore)) = {min_abs_z:.6f}` across cells, effectively `abs(zscore)>=2`
- input sequence: first 2000 transcript 6-mer tokens, stride 1; this is transcript/cDNA-like sequence, not promoter DNA

One caveat: the current local `dataset.csv` row counts do not exactly match all `meta.json` `n_samples` values. Treat this as a version/provenance warning and keep the checkpoint `.meta.json` plus dataset snapshot together for reproducibility.

## 4. Structure/InChIKey QC

- local structure rows checked: {len(structure_qc)}
- pass local RDKit + LINCS/CTD metadata: {pass_structures}
- ambiguous/manual review required: {ambiguous_structures}

The two structure problems are:

1. BPDE: the table uses a non-isomeric SMILES and therefore `DQEPMTIXHXSFOR-UHFFFAOYSA-N`. PubChem's common BPDE stereospecific entry has the same connectivity block but a different stereochemistry block. For Figure 6, either use a verified stereospecific BPDE structure from PubChem/CTD/vendor source or avoid drawing BPDE stereochemistry.
2. TSA: the stored InChIKey is `RTKIYFITIVXBLE-QEQCGCAPSA-N`, but RDKit computes a different full InChIKey from the current SMILES. The connectivity block matches, so the issue is likely stereochemistry/double-bond geometry encoding. This must be fixed before drawing TSA.

## 5. External DE strong-label tiers

{md_table(label_tiers)}

Interpretation: tightening DE labels does not rescue accuracy. This argues against using this panel as a main external accuracy benchmark.

## 6. Direct L1000 overlap

{md_table(overlap)}

Only a small subset can be directly joined back to the L1000 training table by exact LINCS BRD compound ID and GeneID. Therefore, external failure cannot be cleanly interpreted as model failure alone; it is also a label/platform/context alignment problem.

## 7. Recommended Figure 6 consequence

Do not present the current external DE panel as `external validation accuracy`. Use it as a provenance-controlled audit/failure analysis in SI, or restrict the main Figure 6 to a clearly named `external evidence-constrained explanation audit` with all filtering and failures reported.

Before any main-text chemical case:

1. manually verify PubChem/CTD identity by InChIKey and name synonym;
2. manually verify exact cell line, dose, time and assay from the source paper/GEO;
3. use only the matched cell-specific DIRECT checkpoints;
4. require strong DE label: at minimum `FDR<=0.05 & |logFC|>=1`, and preferably confirm from a final DESeq2/edgeR pipeline where raw counts are available;
5. report failures and dropped candidates in SI.
"""
    (OUT_DIR / "FIGURE6_EXTERNAL_PANEL_PROVENANCE_QC_V1_CN.md").write_text(report)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL)
    structure_qc = build_structure_qc(panel)
    ckpts = build_checkpoint_provenance()
    training = build_training_data_provenance()
    label_tiers = build_label_tier_audit(panel)
    overlap = build_l1000_overlap_audit(panel)

    structure_qc.to_csv(OUT_DIR / "figure6_external_panel_structure_qc_v1.csv", index=False)
    ckpts.to_csv(OUT_DIR / "figure6_checkpoint_provenance_v1.csv", index=False)
    training.to_csv(OUT_DIR / "figure6_training_data_provenance_by_cell_v1.csv", index=False)
    label_tiers.to_csv(OUT_DIR / "figure6_external_label_quality_tiers_v1.csv", index=False)
    overlap.to_csv(OUT_DIR / "figure6_external_panel_l1000_overlap_audit_v1.csv", index=False)

    summary = {
        "panel_rows": int(len(panel)),
        "panel_accuracy": float(panel["direction_correct"].astype(str).str.lower().eq("true").mean()),
        "canonical_checkpoints_found": int(ckpts["checkpoint_exists"].sum()),
        "canonical_checkpoints_expected": 20,
        "structure_identity_status_counts": structure_qc["identity_status"].value_counts().to_dict(),
        "label_tiers": label_tiers.to_dict(orient="records"),
        "l1000_overlap": overlap.to_dict(orient="records"),
    }
    (OUT_DIR / "figure6_external_panel_provenance_qc_v1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_report(structure_qc, ckpts, training, label_tiers, overlap)


if __name__ == "__main__":
    main()
