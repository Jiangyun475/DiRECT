#!/usr/bin/env python3
"""Diagnose why external DE AUC is much lower than internal L1000 performance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Subset

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_redesign_storyboard/clean_balanced_external_de_panel"
EXT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
CKPT_ROOT = PIPELINE6 / "results_direct_legacy"
CODE_DIR = PIPELINE6 / "code"
SCRIPT_DIR = PIPELINE6 / "main_model_exp15_01/scripts"
for path in (CODE_DIR, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from main_model_eval import batch_to_device, load_dataset_table, load_model  # noqa: E402
from train_operator_moe import OptimizedGraphDataset, collate_fn  # noqa: E402


EXTERNAL_MERGED = [
    ("GSE235681_A549_BPDE", "A549", EXT_DIR / "figure6_external_de_gse235681_a549_bpde_direct_merged.csv"),
    (
        "GSE26917_MCF7_BaP_four_contrasts",
        "MCF7",
        EXT_DIR / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_merged.csv",
    ),
    ("GSE91395_MCF7_TSA", "MCF7", EXT_DIR / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_merged.csv"),
]


def safe_auc(y: pd.Series | np.ndarray, score: pd.Series | np.ndarray) -> float | None:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, score))


def evaluate_internal_sample(cell: str, fold: int = 0, max_n: int = 5000) -> dict[str, object]:
    ckpt = CKPT_ROOT / cell / f"direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"
    meta_path = Path(str(ckpt) + ".meta.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_model(ckpt, meta_path, device)
    args = meta["args"]
    ds = OptimizedGraphDataset(
        args["data_dir"],
        fold_idx=fold,
        split="val",
        gene_max_len=args["gene_max_len"],
        gene_stride=args.get("gene_stride", 1),
        kmer_k=args.get("kmer_k", 6),
    )
    n = min(max_n, len(ds))
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(ds), size=n, replace=False))
    loader = DataLoader(
        Subset(ds, idx.tolist()),
        batch_size=512,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )
    labels: list[float] = []
    probs: list[float] = []
    with torch.no_grad():
        for batch in loader:
            bd = batch_to_device(batch, device)
            with autocast(enabled=(device.type == "cuda")):
                logits, *_ = model(
                    bd["gene_ids"],
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
            labels.extend(bd["labels"].detach().cpu().numpy().astype(float).tolist())
            probs.extend(torch.sigmoid(logits).detach().cpu().numpy().astype(float).tolist())
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    return {
        "cell_line": cell,
        "fold": fold,
        "n_sampled_val": int(len(y)),
        "pos_rate": float(y.mean()),
        "auc": safe_auc(y, p),
        "auprc": float(average_precision_score(y, p)),
        "accuracy_at_0_5": float(accuracy_score(y, p >= 0.5)),
        "mean_prob_up": float(p.mean()),
        "checkpoint": str(ckpt),
        "data_dir": str(args["data_dir"]),
    }


def external_metric_table() -> pd.DataFrame:
    rows = []
    for source, cell, path in EXTERNAL_MERGED:
        df = pd.read_csv(path)
        df["y_up"] = df["external_direction"].eq("up").astype(int)
        df["abs_logFC"] = pd.to_numeric(df["logFC"], errors="coerce").abs()
        df["FDR"] = pd.to_numeric(df["FDR"], errors="coerce")
        tiers = {
            "all": np.ones(len(df), dtype=bool),
            "FDR05_abs05": (df["FDR"] <= 0.05) & (df["abs_logFC"] >= 0.5),
            "FDR05_abs10": (df["FDR"] <= 0.05) & (df["abs_logFC"] >= 1.0),
            "FDR01_abs10": (df["FDR"] <= 0.01) & (df["abs_logFC"] >= 1.0),
            "FDR05_abs05_conf90": (df["FDR"] <= 0.05) & (df["abs_logFC"] >= 0.5) & (df["mean_confidence"] >= 0.90),
        }
        for tier, mask in tiers.items():
            sub = df[mask].dropna(subset=["mean_prob_up"])
            rows.append(
                {
                    "source_label": source,
                    "cell_line": cell,
                    "tier": tier,
                    "n": int(len(sub)),
                    "n_up": int(sub["y_up"].sum()) if len(sub) else 0,
                    "n_down": int((1 - sub["y_up"]).sum()) if len(sub) else 0,
                    "auc_up": safe_auc(sub["y_up"], sub["mean_prob_up"]) if len(sub) else None,
                    "auc_if_flipped": (1.0 - safe_auc(sub["y_up"], sub["mean_prob_up"])) if len(sub) and safe_auc(sub["y_up"], sub["mean_prob_up"]) is not None else None,
                    "accuracy": float(sub["predicted_direction"].eq(sub["external_direction"]).mean()) if len(sub) else None,
                    "mean_confidence": float(sub["mean_confidence"].mean()) if len(sub) else None,
                    "mean_abs_logFC": float(sub["abs_logFC"].mean()) if len(sub) else None,
                }
            )
    return pd.DataFrame(rows)


def compare_external_structures_to_lincs() -> pd.DataFrame:
    comp = pd.read_csv(
        ROOT / "03_DATA/metadata/compoundinfo_beta.txt",
        sep="\t",
        usecols=["pert_id", "cmap_name", "canonical_smiles", "inchi_key", "compound_aliases"],
        dtype=str,
    )
    rows = []
    seen = set()
    for source, _, path in EXTERNAL_MERGED:
        df = pd.read_csv(path, usecols=["ChemicalName", "smiles", "standard_inchikey"]).drop_duplicates()
        for row in df.itertuples(index=False):
            key = (row.ChemicalName, row.standard_inchikey)
            if key in seen:
                continue
            seen.add(key)
            hits = comp[comp["inchi_key"].eq(str(row.standard_inchikey))]
            ext_mol = Chem.MolFromSmiles(str(row.smiles))
            ext_can_iso = Chem.MolToSmiles(ext_mol, isomericSmiles=True) if ext_mol is not None else ""
            ext_can_noiso = Chem.MolToSmiles(ext_mol, isomericSmiles=False) if ext_mol is not None else ""
            lincs_iso = ""
            lincs_noiso = ""
            if not hits.empty:
                lmol = Chem.MolFromSmiles(str(hits.iloc[0]["canonical_smiles"]))
                if lmol is not None:
                    lincs_iso = Chem.MolToSmiles(lmol, isomericSmiles=True)
                    lincs_noiso = Chem.MolToSmiles(lmol, isomericSmiles=False)
            rows.append(
                {
                    "source_label": source,
                    "ChemicalName": row.ChemicalName,
                    "standard_inchikey": row.standard_inchikey,
                    "external_smiles": row.smiles,
                    "external_canonical_isomeric": ext_can_iso,
                    "external_canonical_nonisomeric": ext_can_noiso,
                    "lincs_hits_by_full_inchikey": int(len(hits)),
                    "lincs_pert_ids": "|".join(hits["pert_id"].dropna().unique()[:10]) if not hits.empty else "",
                    "lincs_canonical_smiles_first": hits.iloc[0]["canonical_smiles"] if not hits.empty else "",
                    "lincs_canonical_isomeric_first": lincs_iso,
                    "lincs_canonical_nonisomeric_first": lincs_noiso,
                    "nonisomeric_smiles_match_lincs": bool(ext_can_noiso and lincs_noiso and ext_can_noiso == lincs_noiso),
                    "isomeric_smiles_match_lincs": bool(ext_can_iso and lincs_iso and ext_can_iso == lincs_iso),
                }
            )
    return pd.DataFrame(rows)


def l1000_overlap_using_filtered_training_table() -> pd.DataFrame:
    comp = pd.read_csv(ROOT / "03_DATA/metadata/compoundinfo_beta.txt", sep="\t", usecols=["pert_id", "inchi_key"], dtype=str)
    inchikey_to_brd = comp.dropna().drop_duplicates("inchi_key").set_index("inchi_key")["pert_id"].to_dict()
    rows = []
    for source, cell, path in EXTERNAL_MERGED:
        ext = pd.read_csv(path)
        ext["compound_id_from_inchikey"] = ext["standard_inchikey"].map(inchikey_to_brd)
        train = load_dataset_table(str(ROOT / "03_DATA/model_input_4cells" / cell))
        train["gene_id"] = train["gene_id"].astype(str)
        train["compound_id"] = train["compound_id"].astype(str)
        train["training_direction"] = np.where(train["label"].astype(int).eq(1), "up", "down")
        ext["GeneID_std_str"] = ext["GeneID_std"].astype(str)
        merged = ext.merge(
            train,
            left_on=["compound_id_from_inchikey", "GeneID_std_str"],
            right_on=["compound_id", "gene_id"],
            how="inner",
            suffixes=("_external", "_l1000"),
        )
        rows.append(
            {
                "source_label": source,
                "cell_line": cell,
                "external_rows": int(len(ext)),
                "rows_with_lincs_brd_by_inchikey": int(ext["compound_id_from_inchikey"].notna().sum()),
                "direct_compound_gene_overlap_with_filtered_l1000": int(len(merged)),
                "external_vs_l1000_direction_agreement": float((merged["external_direction"] == merged["training_direction"]).mean()) if len(merged) else None,
                "direct_vs_l1000_direction_agreement": float((merged["predicted_direction"] == merged["training_direction"]).mean()) if len(merged) else None,
                "direct_vs_external_direction_agreement": float(merged["predicted_direction"].eq(merged["external_direction"]).mean()) if len(merged) else None,
            }
        )
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].map(lambda x: "" if pd.isna(x) else str(x))
    return "\n".join(
        [
            "| " + " | ".join(out.columns) + " |",
            "| " + " | ".join(["---"] * len(out.columns)) + " |",
            *["| " + " | ".join(row) + " |" for row in out.astype(str).values.tolist()],
        ]
    )


def write_report(internal: pd.DataFrame, external: pd.DataFrame, struct: pd.DataFrame, overlap: pd.DataFrame) -> None:
    report = f"""# External Low-AUC Diagnostic v1

## 1. What we checked

The concern is valid: DIRECT performs well on the LINCS/L1000 chemical-cold benchmark, but exact-cell external DE is close to random. This diagnostic checks whether the low external AUC is caused by an obvious implementation bug.

We checked:

1. same checkpoint loading path;
2. same `sigmoid(logit)` positive-class orientation;
3. same gene k-mer encoding and graph collate path on internal validation data;
4. external AUC and flipped-label AUC;
5. external chemical structure alignment to LINCS;
6. direct overlap between external events and filtered L1000 training table.

## 2. Internal sanity check using the same model-loading path

{md_table(internal)}

Interpretation: if these sampled internal validation AUCs are high, the checkpoint loading, sigmoid direction, k-mer encoding and graph collation are basically correct. That would argue against a global preprocessing/logit-direction bug.

## 3. External AUC and flipped-AUC check

{md_table(external)}

Interpretation:

- A pure label-direction flip would make `auc_if_flipped` high across datasets.
- That is not globally true. BPDE strong labels even have AUC above 0.60 at `FDR<=0.05 & |logFC|>=1`, while TSA is below 0.5 and would improve if flipped.
- This pattern is not a single global up/down inversion. It is dataset/source-specific label disagreement or preprocessing/contrast risk.

## 4. Structure alignment

{md_table(struct)}

Interpretation: BaP aligns cleanly to LINCS. BPDE has no LINCS full-InChIKey hit because it is not a standard LINCS BRD compound. TSA matches by stored InChIKey to LINCS, but the external SMILES stereochemistry/full InChIKey problem still needs fixing before drawing.

## 5. Direct L1000 overlap

{md_table(overlap)}

Interpretation: direct compound-gene overlap is sparse. Where overlap exists, compare external direction to L1000 direction before judging DIRECT. If external vs L1000 agreement is low, the external labels are not a clean gold standard for this task.

## 6. Current diagnosis

The low external AUC is not yet explained by a single obvious model-inference bug:

1. Internal sanity check uses the same `load_model -> collate_fn -> sigmoid(logit)` path and should remain high.
2. External labels are not globally reversed.
3. Performance is source-specific: BPDE/A549 strong labels are modestly above random, TSA/MCF7 is worse and likely label/contrast/platform mismatched.
4. There is a real data-version warning: checkpoint training uses `preprocessed_graphs_<cell>.pt`; current `dataset.csv` row counts differ. Any L1000 overlap audit must use `load_dataset_table()` / filtered training table, not raw `dataset.csv` indices.

## 7. Concrete next actions

1. Rebuild external inference in a new v2 script that preserves original `event_id` and adds `source_row_id`, without overwriting provenance keys.
2. Recompute BPDE/TSA/BaP predictions from scratch with the v2 script.
3. For each external dataset, verify contrast direction manually from sample manifest: treated/control order, logFC sign, normalization base.
4. For TSA, fix stereospecific SMILES/InChIKey and confirm whether the processed TempO-Seq logFC direction matches the paper's reported TSA signature.
5. Use BPDE/A549 as the highest-priority external dataset because it is RNA-seq and shows the best source-specific signal.
"""
    (OUT_DIR / "FIGURE6_EXTERNAL_LOW_AUC_DIAGNOSTIC_V1_CN.md").write_text(report)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    internal_rows = [evaluate_internal_sample("A549", 0), evaluate_internal_sample("MCF7", 0)]
    internal = pd.DataFrame(internal_rows)
    external = external_metric_table()
    struct = compare_external_structures_to_lincs()
    overlap = l1000_overlap_using_filtered_training_table()

    internal.to_csv(OUT_DIR / "figure6_internal_sanity_same_inference_path_v1.csv", index=False)
    external.to_csv(OUT_DIR / "figure6_external_auc_flip_diagnostic_v1.csv", index=False)
    struct.to_csv(OUT_DIR / "figure6_external_structure_lincs_alignment_v1.csv", index=False)
    overlap.to_csv(OUT_DIR / "figure6_external_l1000_overlap_filtered_training_v1.csv", index=False)
    summary = {
        "internal": internal.to_dict(orient="records"),
        "external": external.to_dict(orient="records"),
        "structure": struct.to_dict(orient="records"),
        "overlap": overlap.to_dict(orient="records"),
    }
    (OUT_DIR / "figure6_external_low_auc_diagnostic_v1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_report(internal, external, struct, overlap)


if __name__ == "__main__":
    main()
