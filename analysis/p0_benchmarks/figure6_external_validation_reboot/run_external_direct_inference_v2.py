#!/usr/bin/env python3
"""Run DIRECT inference on external DE candidates with stable provenance.

This v2 runner intentionally differs from the old Figure 6 inference script:

1. it never overwrites the source table's event_id;
2. it records source_row_id, source_event_id, inference_row_id and event_key_v2;
3. it restricts checkpoints to the requested cell line/folds;
4. it writes input hashes and checkpoint metadata for auditability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType, HybridizationType
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
SCRIPT_DIR = PIPELINE6 / "main_model_exp15_01/scripts"
CODE_DIR = PIPELINE6 / "code"
for path in (SCRIPT_DIR, CODE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from main_model_eval import batch_to_device, load_model, top_gene_window  # noqa: E402
from train_operator_moe import collate_fn, encode_kmer_sequence, set_seed  # noqa: E402

CKPT_ROOT = PIPELINE6 / "results_direct_legacy"
DEFAULT_INPUT = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation/"
    / "figure6_external_de_gse235681_a549_bpde_direct_predictable.csv"
)
DEFAULT_OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot/v2_runs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def get_atom_features(atom) -> np.ndarray:
    atom_type_map = {5: 0, 6: 1, 7: 2, 8: 3, 9: 4, 14: 5, 15: 6, 16: 7, 17: 8, 35: 9, 53: 10}
    atom_type = atom_type_map.get(atom.GetAtomicNum(), 11)
    features = []
    features.extend(F.one_hot(torch.tensor(atom_type), 12).tolist())
    features.extend(F.one_hot(torch.tensor(min(atom.GetDegree(), 5)), 6).tolist())
    hyb_map = {
        HybridizationType.SP: 0,
        HybridizationType.SP2: 1,
        HybridizationType.SP3: 2,
        HybridizationType.SP3D: 3,
        HybridizationType.SP3D2: 4,
    }
    features.extend(F.one_hot(torch.tensor(hyb_map.get(atom.GetHybridization(), 5)), 6).tolist())
    features.append(1.0 if atom.GetIsAromatic() else 0.0)
    features.append(max(-3, min(3, atom.GetFormalCharge())) / 3.0)
    features.extend(F.one_hot(torch.tensor(min(atom.GetTotalNumHs(), 4)), 5).tolist())
    return np.array(features, dtype=np.float32)


def get_bond_features(bond) -> np.ndarray:
    bt = bond.GetBondType()
    if bt == BondType.SINGLE:
        return np.array([1, 0, 0, 0], np.float32)
    if bt == BondType.DOUBLE:
        return np.array([0, 1, 0, 0], np.float32)
    if bt == BondType.TRIPLE:
        return np.array([0, 0, 1, 0], np.float32)
    if bt == BondType.AROMATIC:
        return np.array([0, 0, 0, 1], np.float32)
    return np.array([0, 0, 0, 0], np.float32)


def smiles_to_graph(smiles: str) -> dict[str, torch.Tensor] | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor(np.array([get_atom_features(a) for a in mol.GetAtoms()]), dtype=torch.float32)
    edge_index_rows = []
    edge_attr_rows = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = get_bond_features(bond)
        edge_index_rows += [[i, j], [j, i]]
        edge_attr_rows += [bf, bf]
    if edge_index_rows:
        edge_index = torch.tensor(edge_index_rows, dtype=torch.long).t()
        edge_attr = torch.tensor(np.array(edge_attr_rows), dtype=torch.float32)
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr = torch.zeros(0, 4, dtype=torch.float32)
    return {"x": x, "edge_index": edge_index, "edge_attr": edge_attr}


class ExternalCandidateDataset(Dataset):
    def __init__(self, table: pd.DataFrame, gene_max_len: int, gene_stride: int, kmer_k: int):
        self.table = table.reset_index(drop=True).copy()
        graphs = {}
        bad_smiles = set()
        for smiles in sorted(self.table["smiles"].astype(str).unique()):
            graph = smiles_to_graph(smiles)
            if graph is None:
                bad_smiles.add(smiles)
            else:
                graphs[smiles] = graph
        if bad_smiles:
            self.table = self.table[~self.table["smiles"].astype(str).isin(bad_smiles)].reset_index(drop=True)
        self.graphs = graphs
        self.gene_ids = torch.tensor(
            [
                encode_kmer_sequence(seq, k=kmer_k, max_len=gene_max_len, stride=gene_stride)
                for seq in self.table["gene_sequence"].astype(str).tolist()
            ],
            dtype=torch.long,
        )
        self.labels = torch.tensor(
            [1.0 if x == "up" else 0.0 for x in self.table["external_direction"].astype(str)],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.table.iloc[idx]
        return {
            "graph": self.graphs[str(row["smiles"])],
            "gene_ids": self.gene_ids[idx],
            "label": self.labels[idx],
        }


def find_checkpoints(cell: str, folds: list[int]) -> list[Path]:
    ckpts = []
    for fold in folds:
        path = CKPT_ROOT / cell / f"direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"
        if path.exists():
            ckpts.append(path)
    return ckpts


def read_checkpoint_meta(ckpt: Path) -> dict[str, Any]:
    meta_path = Path(str(ckpt) + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    args = meta.get("args", {})
    return {
        "checkpoint_path": str(ckpt),
        "checkpoint_exists": ckpt.exists(),
        "meta_path": str(meta_path),
        "meta_exists": meta_path.exists(),
        "cell_line": ckpt.parent.name,
        "fold": int(args.get("fold", -1)),
        "training_data_dir_from_checkpoint_meta": args.get("data_dir", ""),
        "gene_max_len": int(args.get("gene_max_len", -1)),
        "gene_stride": int(args.get("gene_stride", 1)),
        "kmer_k": int(args.get("kmer_k", 6)),
        "operator_rank": args.get("operator_rank", ""),
        "seed": args.get("seed", ""),
    }


def make_event_key(row: pd.Series) -> str:
    parts = [
        str(row.get("dataset_id", "")),
        str(row.get("cell_line", "")),
        str(row.get("contrast", "")),
        str(row.get("source_accession", "")),
        str(row.get("source_pmid", "")),
        str(row.get("ChemicalID_std", row.get("standard_inchikey", row.get("ChemicalName", "")))),
        str(row.get("standard_inchikey", "")),
        str(row.get("GeneID_std", "")),
        str(row.get("GeneSymbol", "")),
        str(row.get("source_event_id", "")),
        str(row.get("source_row_id", "")),
    ]
    return "||".join(parts)


def load_and_clean_candidates(
    path: Path,
    source_label: str,
    requested_cell: str,
    limit_events: int,
    only_strong: bool,
    max_fdr: float | None,
    min_abs_logfc: float | None,
    input_hash: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)
    original_n = len(df)
    needed = ["ChemicalName", "smiles", "GeneSymbol", "GeneID_std", "external_direction", "gene_sequence"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    df = df.copy()
    df.insert(0, "source_row_id", np.arange(len(df), dtype=np.int64))
    if "event_id" in df.columns:
        df = df.rename(columns={"event_id": "source_event_id"})
    else:
        df["source_event_id"] = ""
    if "cell_line" in df.columns:
        df = df[df["cell_line"].astype(str).eq(requested_cell)].copy()
    df = df[df["external_direction"].isin(["up", "down"])].copy()
    df = df[df["smiles"].notna() & df["gene_sequence"].notna()].copy()
    if only_strong:
        if "de_strong_fdr_0_05_abs_logfc_0_5" in df.columns:
            df = df[df["de_strong_fdr_0_05_abs_logfc_0_5"].astype(str).str.lower().isin(["true", "1"])].copy()
        elif {"FDR", "logFC"}.issubset(df.columns):
            df = df[(pd.to_numeric(df["FDR"], errors="coerce") <= 0.05) & (pd.to_numeric(df["logFC"], errors="coerce").abs() >= 0.5)].copy()
    if max_fdr is not None:
        if "FDR" not in df.columns:
            raise ValueError("--max-fdr requires an FDR column.")
        df = df[pd.to_numeric(df["FDR"], errors="coerce") <= max_fdr].copy()
    if min_abs_logfc is not None:
        if "logFC" not in df.columns:
            raise ValueError("--min-abs-logfc requires a logFC column.")
        df = df[pd.to_numeric(df["logFC"], errors="coerce").abs() >= min_abs_logfc].copy()
    df = df.reset_index(drop=True)
    if limit_events:
        df = df.head(limit_events).copy()
    df.insert(0, "inference_row_id", np.arange(len(df), dtype=np.int64))
    df["source_file"] = str(path)
    df["source_label_v2"] = source_label
    df["input_file_sha256"] = input_hash
    df["event_key_v2"] = df.apply(make_event_key, axis=1)
    df["event_key_v2_sha256"] = df["event_key_v2"].apply(sha256_text)
    df["gene_symbol_norm"] = df["GeneSymbol"].astype(str).str.upper()
    qc = pd.DataFrame(
        [
            {"qc_item": "input_rows_original", "value": original_n},
            {"qc_item": "input_rows_after_cleaning", "value": len(df)},
            {"qc_item": "filter_only_strong_fdr05_abs05", "value": bool(only_strong)},
            {"qc_item": "filter_max_fdr", "value": "" if max_fdr is None else max_fdr},
            {"qc_item": "filter_min_abs_logfc", "value": "" if min_abs_logfc is None else min_abs_logfc},
            {"qc_item": "source_event_id_unique_after_cleaning", "value": int(df["source_event_id"].nunique(dropna=False))},
            {"qc_item": "event_key_v2_unique_after_cleaning", "value": int(df["event_key_v2_sha256"].nunique(dropna=False))},
            {"qc_item": "duplicate_event_key_v2_after_cleaning", "value": int(df["event_key_v2_sha256"].duplicated().sum())},
        ]
    )
    return df, qc


def infer_one_checkpoint(
    ckpt: Path,
    base_table: pd.DataFrame,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta_path = Path(str(ckpt) + ".meta.json")
    model, meta = load_model(ckpt, meta_path, device)
    args = meta["args"]
    dataset = ExternalCandidateDataset(
        base_table,
        gene_max_len=int(args["gene_max_len"]),
        gene_stride=int(args.get("gene_stride", 1)),
        kmer_k=int(args.get("kmer_k", 6)),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    rows = []
    cursor = 0
    checkpoint_cell = ckpt.parent.name
    fold = int(args.get("fold", -1))
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{checkpoint_cell} fold{fold}", leave=False):
            bd = batch_to_device(batch, device)
            with autocast(enabled=(use_amp and device.type == "cuda")):
                logits, spectrum, _, _, aux = model(
                    bd["gene_ids"],
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
            bs = int(logits.shape[0])
            chunk = dataset.table.iloc[cursor : cursor + bs].copy()
            cursor += bs
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            logits_np = logits.detach().cpu().numpy()
            starts, ends, slot_idx, prop_rank, selected_w = top_gene_window(aux, bd["gene_ids"].size(1))
            for i, (_, row) in enumerate(chunk.iterrows()):
                prob = float(probs[i])
                pred = "up" if prob >= 0.5 else "down"
                ext = str(row["external_direction"])
                rows.append(
                    {
                        "inference_row_id": int(row["inference_row_id"]),
                        "source_row_id": int(row["source_row_id"]),
                        "source_event_id": row.get("source_event_id", ""),
                        "event_key_v2": row["event_key_v2"],
                        "event_key_v2_sha256": row["event_key_v2_sha256"],
                        "source_file": row["source_file"],
                        "source_label_v2": row["source_label_v2"],
                        "input_file_sha256": row["input_file_sha256"],
                        "dataset_id": row.get("dataset_id", ""),
                        "input_cell_line": row.get("cell_line", ""),
                        "checkpoint_cell_line": checkpoint_cell,
                        "fold": fold,
                        "checkpoint_path": str(ckpt),
                        "training_data_dir_from_checkpoint_meta": args.get("data_dir", ""),
                        "gene_max_len": int(args.get("gene_max_len", -1)),
                        "gene_stride": int(args.get("gene_stride", 1)),
                        "kmer_k": int(args.get("kmer_k", 6)),
                        "operator_rank": args.get("operator_rank", ""),
                        "contrast": row.get("contrast", ""),
                        "source_accession": row.get("source_accession", ""),
                        "source_pmid": row.get("source_pmid", ""),
                        "assay_type": row.get("assay_type", ""),
                        "de_method": row.get("de_method", ""),
                        "de_method_note": row.get("de_method_note", ""),
                        "logFC": row.get("logFC", np.nan),
                        "pvalue": row.get("pvalue", np.nan),
                        "FDR": row.get("FDR", np.nan),
                        "de_significant_fdr_0_05": row.get("de_significant_fdr_0_05", ""),
                        "de_strong_fdr_0_05_abs_logfc_0_5": row.get("de_strong_fdr_0_05_abs_logfc_0_5", ""),
                        "feature_space": row.get("feature_space", ""),
                        "in_l1000_978": row.get("in_l1000_978", ""),
                        "gene_mapping_status": row.get("gene_mapping_status", ""),
                        "ChemicalName": row["ChemicalName"],
                        "ChemicalID_std": row.get("ChemicalID_std", ""),
                        "ctd_chemical_id": row.get("ctd_chemical_id", row.get("ChemicalID_std", "")),
                        "legacy_numeric_chemical_id": row.get("legacy_numeric_chemical_id", ""),
                        "CasRN": row.get("CasRN", ""),
                        "standard_inchikey": row.get("standard_inchikey", ""),
                        "smiles": row["smiles"],
                        "smiles_source": row.get("smiles_source", ""),
                        "compound_mapping_source": row.get("compound_mapping_source", ""),
                        "compound_interpretation_note": row.get("compound_interpretation_note", ""),
                        "GeneSymbol": row["GeneSymbol"],
                        "GeneID_std": row.get("GeneID_std", ""),
                        "external_direction": ext,
                        "logit": float(logits_np[i]),
                        "prob_up": prob,
                        "predicted_direction": pred,
                        "confidence": float(max(prob, 1.0 - prob)),
                        "direction_match": int(pred == ext),
                        "selected_gene_start": int(starts[i].detach().cpu().item()),
                        "selected_gene_end": int(ends[i].detach().cpu().item()),
                        "top_slot": int(slot_idx[i].detach().cpu().item()),
                        "top_rank": int(prop_rank[i].detach().cpu().item()),
                        "top_weight": float(selected_w[i].detach().cpu().item()),
                        "spectrum_l2": float(torch.linalg.vector_norm(spectrum[i]).detach().cpu().item()),
                    }
                )
    model_meta = read_checkpoint_meta(ckpt)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows), model_meta


def majority_fraction(values: pd.Series) -> float:
    counts = values.value_counts()
    return float(counts.iloc[0] / counts.sum()) if len(counts) else math.nan


def aggregate_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "inference_row_id",
        "source_row_id",
        "source_event_id",
        "event_key_v2",
        "event_key_v2_sha256",
        "source_file",
        "source_label_v2",
        "dataset_id",
        "input_cell_line",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std",
        "external_direction",
    ]
    agg = (
        pred.groupby(group_cols, dropna=False)
        .agg(
            contrast=("contrast", "first"),
            source_accession=("source_accession", "first"),
            source_pmid=("source_pmid", "first"),
            assay_type=("assay_type", "first"),
            de_method=("de_method", "first"),
            de_method_note=("de_method_note", "first"),
            logFC=("logFC", "first"),
            pvalue=("pvalue", "first"),
            FDR=("FDR", "first"),
            de_significant_fdr_0_05=("de_significant_fdr_0_05", "first"),
            de_strong_fdr_0_05_abs_logfc_0_5=("de_strong_fdr_0_05_abs_logfc_0_5", "first"),
            feature_space=("feature_space", "first"),
            in_l1000_978=("in_l1000_978", "first"),
            gene_mapping_status=("gene_mapping_status", "first"),
            n_models=("prob_up", "size"),
            n_checkpoint_cells=("checkpoint_cell_line", "nunique"),
            folds_used=("fold", lambda s: "|".join(str(x) for x in sorted(pd.Series(s).dropna().unique()))),
            checkpoint_paths=("checkpoint_path", lambda s: "|".join(str(x) for x in s)),
            mean_prob_up=("prob_up", "mean"),
            median_prob_up=("prob_up", "median"),
            mean_confidence=("confidence", "mean"),
            direction_match_rate=("direction_match", "mean"),
            prediction_consistency=("predicted_direction", majority_fraction),
            mean_selected_gene_start=("selected_gene_start", "mean"),
            mean_selected_gene_end=("selected_gene_end", "mean"),
            ChemicalID_std=("ChemicalID_std", "first"),
            ctd_chemical_id=("ctd_chemical_id", "first"),
            legacy_numeric_chemical_id=("legacy_numeric_chemical_id", "first"),
            smiles=("smiles", "first"),
            CasRN=("CasRN", "first"),
            standard_inchikey=("standard_inchikey", "first"),
            smiles_source=("smiles_source", "first"),
            compound_mapping_source=("compound_mapping_source", "first"),
            compound_interpretation_note=("compound_interpretation_note", "first"),
        )
        .reset_index()
    )
    agg["predicted_direction"] = np.where(agg["mean_prob_up"] >= 0.5, "up", "down")
    agg["aggregate_match_status"] = np.where(
        agg["predicted_direction"].eq(agg["external_direction"]),
        "direction_matched",
        "opposite_direction",
    )
    agg["rank_score"] = agg["mean_confidence"] * 2.0 + agg["prediction_consistency"] + agg["direction_match_rate"]
    return agg.sort_values(["aggregate_match_status", "rank_score"], ascending=[True, False])


def safe_auc(y: pd.Series | np.ndarray, score: pd.Series | np.ndarray) -> float | None:
    y_arr = np.asarray(y, dtype=int)
    score_arr = np.asarray(score, dtype=float)
    if len(np.unique(y_arr)) < 2:
        return None
    return float(roc_auc_score(y_arr, score_arr))


def metric_block(df: pd.DataFrame, score_col: str = "mean_prob_up") -> dict[str, Any]:
    if len(df) == 0:
        return {"n": 0}
    y = df["external_direction"].eq("up").astype(int)
    p = pd.to_numeric(df[score_col], errors="coerce")
    keep = p.notna()
    out: dict[str, Any] = {
        "n": int(keep.sum()),
        "n_up": int(y[keep].sum()),
        "n_down": int((1 - y[keep]).sum()),
        "accuracy": float(accuracy_score(y[keep], p[keep] >= 0.5)) if keep.sum() else None,
        "auc": safe_auc(y[keep], p[keep]) if keep.sum() else None,
        "auprc": float(average_precision_score(y[keep], p[keep])) if keep.sum() and len(np.unique(y[keep])) > 1 else None,
        "mean_confidence": float(pd.to_numeric(df.loc[keep, "mean_confidence"], errors="coerce").mean()) if "mean_confidence" in df else None,
    }
    return out


def write_summary(
    pred: pd.DataFrame,
    agg: pd.DataFrame,
    cleaned_input: pd.DataFrame,
    input_qc: pd.DataFrame,
    checkpoint_meta: list[dict[str, Any]],
    args: argparse.Namespace,
    output_paths: dict[str, str],
) -> None:
    agg = agg.copy()
    agg["abs_logFC"] = pd.to_numeric(agg.get("logFC", np.nan), errors="coerce").abs()
    agg["FDR_num"] = pd.to_numeric(agg.get("FDR", np.nan), errors="coerce")
    tiers = {
        "all": np.ones(len(agg), dtype=bool),
        "FDR05_abs05": (agg["FDR_num"] <= 0.05) & (agg["abs_logFC"] >= 0.5),
        "FDR05_abs10": (agg["FDR_num"] <= 0.05) & (agg["abs_logFC"] >= 1.0),
        "FDR01_abs10": (agg["FDR_num"] <= 0.01) & (agg["abs_logFC"] >= 1.0),
        "FDR05_abs05_conf90": (agg["FDR_num"] <= 0.05) & (agg["abs_logFC"] >= 0.5) & (agg["mean_confidence"] >= 0.90),
    }
    tier_metrics = {name: metric_block(agg[mask]) for name, mask in tiers.items()}
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "source_label": args.source_label,
        "cell": args.cell,
        "folds": args.folds,
        "only_strong": bool(args.only_strong),
        "limit_events": int(args.limit_events),
        "n_cleaned_input_rows": int(len(cleaned_input)),
        "n_fold_predictions": int(len(pred)),
        "n_aggregated_events": int(len(agg)),
        "n_duplicated_event_key_v2": int(cleaned_input["event_key_v2_sha256"].duplicated().sum()),
        "checkpoint_meta": checkpoint_meta,
        "input_qc": input_qc.to_dict(orient="records"),
        "metrics_by_tier": tier_metrics,
        "output_paths": output_paths,
    }
    Path(output_paths["summary_json"]).write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--source-label", type=str, default="GSE235681_A549_BPDE")
    parser.add_argument("--cell", type=str, default="A549")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-events", type=int, default=0)
    parser.add_argument("--max-checkpoints", type=int, default=0)
    parser.add_argument("--only-strong", action="store_true")
    parser.add_argument("--max-fdr", type=float, default=None)
    parser.add_argument("--min-abs-logfc", type=float, default=None)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--output-prefix", type=str, default="figure6_external_de_gse235681_a549_bpde_direct_v2")
    args = parser.parse_args()
    args.folds = [int(x.strip()) for x in str(args.folds).split(",") if x.strip()]
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    input_hash = sha256_file(args.input)
    table, input_qc = load_and_clean_candidates(
        args.input,
        source_label=args.source_label,
        requested_cell=args.cell,
        limit_events=args.limit_events,
        only_strong=args.only_strong,
        max_fdr=args.max_fdr,
        min_abs_logfc=args.min_abs_logfc,
        input_hash=input_hash,
    )
    if table.empty:
        raise ValueError("No usable rows after v2 cleaning.")

    ckpts = find_checkpoints(args.cell, args.folds)
    if args.max_checkpoints:
        ckpts = ckpts[: args.max_checkpoints]
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found for {args.cell} folds={args.folds}.")

    device = torch.device(args.device)
    pred_frames = []
    checkpoint_meta = []
    for ckpt in ckpts:
        pred_one, meta_one = infer_one_checkpoint(
            ckpt,
            table,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=args.use_amp,
        )
        pred_frames.append(pred_one)
        checkpoint_meta.append(meta_one)

    pred = pd.concat(pred_frames, ignore_index=True)
    agg = aggregate_predictions(pred)

    suffix_parts = []
    if args.only_strong:
        suffix_parts.append("strong")
    if args.max_fdr is not None:
        suffix_parts.append(f"fdr{str(args.max_fdr).replace('.', 'p')}")
    if args.min_abs_logfc is not None:
        suffix_parts.append(f"abslogfc{str(args.min_abs_logfc).replace('.', 'p')}")
    if args.limit_events:
        suffix_parts.append(f"first{args.limit_events}")
    if args.max_checkpoints:
        suffix_parts.append(f"ckpt{args.max_checkpoints}")
    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    pred_path = args.out_dir / f"{args.output_prefix}_predictions{suffix}.csv"
    agg_path = args.out_dir / f"{args.output_prefix}_aggregates{suffix}.csv"
    input_path = args.out_dir / f"{args.output_prefix}_cleaned_input{suffix}.csv"
    qc_path = args.out_dir / f"{args.output_prefix}_input_qc{suffix}.csv"
    ckpt_path = args.out_dir / f"{args.output_prefix}_checkpoint_meta{suffix}.csv"
    summary_path = args.out_dir / f"{args.output_prefix}_summary{suffix}.json"

    pred.to_csv(pred_path, index=False)
    agg.to_csv(agg_path, index=False)
    table.to_csv(input_path, index=False)
    input_qc.to_csv(qc_path, index=False)
    pd.DataFrame(checkpoint_meta).to_csv(ckpt_path, index=False)

    output_paths = {
        "predictions_csv": str(pred_path),
        "aggregates_csv": str(agg_path),
        "cleaned_input_csv": str(input_path),
        "input_qc_csv": str(qc_path),
        "checkpoint_meta_csv": str(ckpt_path),
        "summary_json": str(summary_path),
    }
    write_summary(pred, agg, table, input_qc, checkpoint_meta, args, output_paths)
    print(json.dumps(output_paths, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
