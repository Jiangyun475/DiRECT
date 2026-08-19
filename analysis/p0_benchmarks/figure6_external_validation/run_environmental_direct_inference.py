#!/usr/bin/env python3
"""Run DIRECT inference on external environmental chemical-gene candidates.

The input table is built from the local CTD-style expression data. This script
uses only SMILES and transcript sequence for model inference, then compares the
predicted direction with the CTD/PubMed expression direction as external
evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType, HybridizationType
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

DEFAULT_IN = (
    ROOT
    / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation/"
    / "figure6_environmental_inference_panel_candidates.csv"
)
DEFAULT_OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
CKPT_ROOT = PIPELINE6 / "results_direct_legacy"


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


def smiles_to_graph(smiles: str) -> dict | None:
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

    def __getitem__(self, idx: int) -> dict:
        row = self.table.iloc[idx]
        return {
            "graph": self.graphs[str(row["smiles"])],
            "gene_ids": self.gene_ids[idx],
            "label": self.labels[idx],
        }


def find_checkpoints(cells: list[str], folds: list[int], checkpoint_glob: str | None = None) -> list[Path]:
    ckpts = []
    for cell in cells:
        for fold in folds:
            pattern = checkpoint_glob or (
                f"direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"
            )
            pattern = pattern.format(cell=cell, fold=fold)
            matches = sorted(
                (CKPT_ROOT / cell).glob(pattern)
            )
            ckpts.extend(matches)
    return ckpts


def clean_candidates(path: Path, limit_events: int = 0, allow_unknown_direction: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = ["ChemicalName", "smiles", "GeneSymbol", "GeneID_std", "external_direction", "gene_sequence"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if allow_unknown_direction:
        df["external_direction"] = df["external_direction"].where(
            df["external_direction"].isin(["up", "down", "unknown"]),
            "unknown",
        )
    else:
        df = df[df["external_direction"].isin(["up", "down"])].copy()
    df = df[df["smiles"].notna() & df["gene_sequence"].notna()].copy()
    df["event_id"] = np.arange(len(df), dtype=np.int64)
    df["gene_symbol_norm"] = df["GeneSymbol"].astype(str).str.upper()
    if limit_events:
        df = df.head(limit_events).copy()
    return df.reset_index(drop=True)


def infer_one_checkpoint(
    ckpt: Path,
    base_table: pd.DataFrame,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> pd.DataFrame:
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
    cell = ckpt.parent.name
    fold = int(args.get("fold", -1))
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{cell} fold{fold}", leave=False):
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
                        "event_id": int(row["event_id"]),
                        "dataset_id": row.get("dataset_id", ""),
                        "input_cell_line": row.get("cell_line", ""),
                        "contrast": row.get("contrast", ""),
                        "source_accession": row.get("source_accession", ""),
                        "source_pmid": row.get("source_pmid", ""),
                        "assay_type": row.get("assay_type", ""),
                        "de_method": row.get("de_method", ""),
                        "logFC": row.get("logFC", np.nan),
                        "pvalue": row.get("pvalue", np.nan),
                        "FDR": row.get("FDR", np.nan),
                        "feature_space": row.get("feature_space", ""),
                        "cell": cell,
                        "fold": fold,
                        "ChemicalName": row["ChemicalName"],
                        "ChemicalID_std": row.get("ChemicalID_std", ""),
                        "ctd_chemical_id": row.get("ctd_chemical_id", row.get("ChemicalID_std", "")),
                        "legacy_numeric_chemical_id": row.get("legacy_numeric_chemical_id", ""),
                        "CasRN": row.get("CasRN", ""),
                        "standard_inchikey": row.get("standard_inchikey", ""),
                        "smiles": row["smiles"],
                        "smiles_source": row.get("smiles_source", ""),
                        "compound_mapping_source": row.get("compound_mapping_source", ""),
                        "GeneSymbol": row["GeneSymbol"],
                        "GeneID_std": row.get("GeneID_std", ""),
                        "external_direction": ext,
                        "PubMedIDs": row.get("PubMedIDs", ""),
                        "n_papers": row.get("n_papers", row.get("n_pmids", np.nan)),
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
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def aggregate_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    def majority_fraction(values: pd.Series) -> float:
        counts = values.value_counts()
        return float(counts.iloc[0] / counts.sum()) if len(counts) else math.nan

    agg = (
        pred.groupby(["event_id", "ChemicalName", "GeneSymbol", "GeneID_std", "external_direction"], dropna=False)
        .agg(
            dataset_id=("dataset_id", "first"),
            input_cell_line=("input_cell_line", "first"),
            contrast=("contrast", "first"),
            source_accession=("source_accession", "first"),
            source_pmid=("source_pmid", "first"),
            assay_type=("assay_type", "first"),
            de_method=("de_method", "first"),
            logFC=("logFC", "first"),
            pvalue=("pvalue", "first"),
            FDR=("FDR", "first"),
            feature_space=("feature_space", "first"),
            n_models=("prob_up", "size"),
            n_cells=("cell", "nunique"),
            mean_prob_up=("prob_up", "mean"),
            median_prob_up=("prob_up", "median"),
            mean_confidence=("confidence", "mean"),
            direction_match_rate=("direction_match", "mean"),
            prediction_consistency=("predicted_direction", majority_fraction),
            mean_selected_gene_start=("selected_gene_start", "mean"),
            mean_selected_gene_end=("selected_gene_end", "mean"),
            PubMedIDs=("PubMedIDs", "first"),
            n_papers=("n_papers", "first"),
            ChemicalID_std=("ChemicalID_std", "first"),
            ctd_chemical_id=("ctd_chemical_id", "first"),
            legacy_numeric_chemical_id=("legacy_numeric_chemical_id", "first"),
            smiles=("smiles", "first"),
            CasRN=("CasRN", "first"),
            standard_inchikey=("standard_inchikey", "first"),
            smiles_source=("smiles_source", "first"),
            compound_mapping_source=("compound_mapping_source", "first"),
        )
        .reset_index()
    )
    agg["predicted_direction"] = np.where(agg["mean_prob_up"] >= 0.5, "up", "down")
    agg["aggregate_match_status"] = np.where(
        agg["predicted_direction"].eq(agg["external_direction"]),
        "direction_matched",
        "opposite_direction",
    )
    agg["rank_score"] = (
        agg["mean_confidence"] * 2.0
        + agg["prediction_consistency"]
        + agg["direction_match_rate"]
        + np.log1p(pd.to_numeric(agg["n_papers"], errors="coerce").fillna(0)) / 5.0
    )
    return agg.sort_values(["aggregate_match_status", "rank_score"], ascending=[True, False])


def write_summary(pred: pd.DataFrame, agg: pd.DataFrame, out_path: Path, ckpts: list[Path]) -> None:
    summary = {
        "n_checkpoints": len(ckpts),
        "n_fold_predictions": int(len(pred)),
        "n_events": int(agg.shape[0]),
        "n_chemicals": int(agg["ChemicalName"].nunique()),
        "n_genes": int(agg["GeneSymbol"].nunique()),
        "fold_level_direction_match_rate": float(pred["direction_match"].mean()) if len(pred) else None,
        "aggregate_direction_match_rate": float((agg["aggregate_match_status"] == "direction_matched").mean())
        if len(agg)
        else None,
        "high_confidence_events_ge_0_75": int((agg["mean_confidence"] >= 0.75).sum()),
        "high_confidence_matched_ge_0_75": int(
            ((agg["mean_confidence"] >= 0.75) & (agg["aggregate_match_status"] == "direction_matched")).sum()
        ),
        "cells": sorted(pred["cell"].unique().tolist()) if len(pred) else [],
        "checkpoints": [str(path) for path in ckpts],
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_IN)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--cells", type=str, default="A375,A549,HT29,MCF7")
    p.add_argument("--folds", type=str, default="0,1,2,3,4")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-events", type=int, default=0)
    p.add_argument("--max-checkpoints", type=int, default=0)
    p.add_argument("--output-prefix", type=str, default="figure6_environmental_direct")
    p.add_argument(
        "--checkpoint-glob",
        type=str,
        default="",
        help="Optional glob relative to each cell checkpoint dir. Supports {cell} and {fold}.",
    )
    p.add_argument("--allow-unknown-direction", action="store_true")
    p.add_argument("--use-amp", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells = [x.strip() for x in args.cells.split(",") if x.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    ckpts = find_checkpoints(cells, folds, checkpoint_glob=args.checkpoint_glob or None)
    if args.max_checkpoints:
        ckpts = ckpts[: args.max_checkpoints]
    if not ckpts:
        raise FileNotFoundError("No DIRECT cv5 checkpoints found for requested cells/folds.")
    table = clean_candidates(args.input, args.limit_events, allow_unknown_direction=args.allow_unknown_direction)
    device = torch.device(args.device)

    pred_frames = []
    for ckpt in ckpts:
        pred_frames.append(
            infer_one_checkpoint(
                ckpt,
                table,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
                use_amp=args.use_amp,
            )
        )
    pred = pd.concat(pred_frames, ignore_index=True)
    agg = aggregate_predictions(pred)

    suffix = ""
    if args.limit_events:
        suffix += f"_first{args.limit_events}"
    if args.max_checkpoints:
        suffix += f"_ckpt{args.max_checkpoints}"
    pred_path = args.out_dir / f"{args.output_prefix}_predictions{suffix}.csv"
    agg_path = args.out_dir / f"{args.output_prefix}_prediction_aggregates{suffix}.csv"
    summary_path = args.out_dir / f"{args.output_prefix}_prediction_summary{suffix}.json"
    pred.to_csv(pred_path, index=False)
    agg.to_csv(agg_path, index=False)
    write_summary(pred, agg, summary_path, ckpts)
    print(json.dumps({"predictions": str(pred_path), "aggregates": str(agg_path), "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
