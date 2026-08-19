#!/usr/bin/env python3
"""Run MinimalConcat A549 baseline inference for GSE235681 A549/BPDE."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
CODE_DIR = PIPELINE6 / "code"
OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DEFAULT_IN = OUT / "figure6_external_de_gse235681_a549_bpde_direct_predictable.csv"
CKPT_ROOT = PIPELINE6 / "results_minimal_concat/A549"

for path in (CODE_DIR, OUT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_environmental_direct_inference import smiles_to_graph  # noqa: E402
from train_minimal_concat import MinimalConcatNet  # noqa: E402
from train_operator_moe import collate_fn, encode_kmer_sequence, set_seed  # noqa: E402


class MinimalExternalDataset(Dataset):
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


def clean_candidates(path: Path, limit_events: int = 0) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = ["event_id", "ChemicalName", "smiles", "GeneSymbol", "GeneID_std", "external_direction", "gene_sequence"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[df["external_direction"].isin(["up", "down"])].copy()
    df = df[df["smiles"].notna() & df["gene_sequence"].notna()].copy()
    if limit_events:
        df = df.head(limit_events).copy()
    return df.reset_index(drop=True)


def find_checkpoints(modality: str, folds: list[int]) -> list[Path]:
    ckpts: list[Path] = []
    for fold in folds:
        path = CKPT_ROOT / f"minimal_concat_Fold{fold}_fair_{modality}_A549_fold{fold}.pt"
        if path.exists():
            ckpts.append(path)
    return ckpts


def infer_one_checkpoint(
    ckpt: Path,
    modality: str,
    table: pd.DataFrame,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
    gene_max_len: int,
    gene_stride: int,
    kmer_k: int,
) -> pd.DataFrame:
    model = MinimalConcatNet(hidden_dim=128, dropout=0.3, modality=modality, kmer_k=kmer_k).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    dataset = MinimalExternalDataset(table, gene_max_len=gene_max_len, gene_stride=gene_stride, kmer_k=kmer_k)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    fold = int(str(ckpt.name).split("_Fold", 1)[1].split("_", 1)[0])
    rows = []
    cursor = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{modality} fold{fold}", leave=False):
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_attr = batch["edge_attr"].to(device)
            gene_ids = batch["gene_ids"].to(device)
            with autocast(enabled=(use_amp and device.type == "cuda")):
                logits = model(gene_ids, x, edge_index, edge_attr, batch["num_nodes_list"])
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            logits_np = logits.detach().cpu().numpy()
            bs = int(logits.shape[0])
            chunk = dataset.table.iloc[cursor : cursor + bs].copy()
            cursor += bs
            for i, (_, row) in enumerate(chunk.iterrows()):
                prob = float(probs[i])
                pred = "up" if prob >= 0.5 else "down"
                ext = str(row["external_direction"])
                rows.append(
                    {
                        "event_id": int(row["event_id"]),
                        "modality": modality,
                        "cell": "A549",
                        "fold": fold,
                        "ChemicalName": row["ChemicalName"],
                        "ChemicalID_std": row.get("ChemicalID_std", ""),
                        "ctd_chemical_id": row.get("ctd_chemical_id", row.get("ChemicalID_std", "")),
                        "legacy_numeric_chemical_id": row.get("legacy_numeric_chemical_id", ""),
                        "CasRN": row.get("CasRN", ""),
                        "standard_inchikey": row.get("standard_inchikey", ""),
                        "smiles": row["smiles"],
                        "GeneSymbol": row["GeneSymbol"],
                        "GeneID_std": row.get("GeneID_std", ""),
                        "external_direction": ext,
                        "logFC": row.get("logFC", np.nan),
                        "pvalue": row.get("pvalue", np.nan),
                        "FDR": row.get("FDR", np.nan),
                        "logit": float(logits_np[i]),
                        "prob_up": prob,
                        "predicted_direction": pred,
                        "confidence": float(max(prob, 1.0 - prob)),
                        "direction_match": int(pred == ext),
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
        pred.groupby(["event_id", "modality", "ChemicalName", "GeneSymbol", "GeneID_std", "external_direction"], dropna=False)
        .agg(
            ChemicalID_std=("ChemicalID_std", "first"),
            ctd_chemical_id=("ctd_chemical_id", "first"),
            legacy_numeric_chemical_id=("legacy_numeric_chemical_id", "first"),
            CasRN=("CasRN", "first"),
            standard_inchikey=("standard_inchikey", "first"),
            smiles=("smiles", "first"),
            logFC=("logFC", "first"),
            pvalue=("pvalue", "first"),
            FDR=("FDR", "first"),
            n_models=("prob_up", "size"),
            mean_prob_up=("prob_up", "mean"),
            median_prob_up=("prob_up", "median"),
            mean_confidence=("confidence", "mean"),
            direction_match_rate=("direction_match", "mean"),
            prediction_consistency=("predicted_direction", majority_fraction),
        )
        .reset_index()
    )
    agg["predicted_direction"] = np.where(agg["mean_prob_up"].ge(0.5), "up", "down")
    agg["aggregate_match_status"] = np.where(
        agg["predicted_direction"].eq(agg["external_direction"]), "direction_matched", "opposite_direction"
    )
    return agg.sort_values(["modality", "event_id"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--modalities", type=str, default="all,gene_only,drug_only")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-events", type=int, default=0)
    parser.add_argument("--gene-max-len", type=int, default=1000)
    parser.add_argument("--gene-stride", type=int, default=1)
    parser.add_argument("--kmer-k", type=int, default=6)
    parser.add_argument("--use-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    modalities = [x.strip() for x in args.modalities.split(",") if x.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    table = clean_candidates(args.input, limit_events=args.limit_events)
    device = torch.device(args.device)

    pred_frames = []
    ckpt_paths = []
    for modality in modalities:
        ckpts = find_checkpoints(modality, folds)
        if not ckpts:
            raise FileNotFoundError(f"No MinimalConcat checkpoints found for modality={modality}")
        ckpt_paths.extend(ckpts)
        for ckpt in ckpts:
            pred_frames.append(
                infer_one_checkpoint(
                    ckpt=ckpt,
                    modality=modality,
                    table=table,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    device=device,
                    use_amp=args.use_amp,
                    gene_max_len=args.gene_max_len,
                    gene_stride=args.gene_stride,
                    kmer_k=args.kmer_k,
                )
            )

    pred = pd.concat(pred_frames, ignore_index=True)
    agg = aggregate_predictions(pred)
    suffix = ""
    if args.limit_events:
        suffix += f"_first{args.limit_events}"
    pred_path = args.out_dir / f"figure6_external_de_gse235681_a549_bpde_minimal_concat_predictions{suffix}.csv"
    agg_path = args.out_dir / f"figure6_external_de_gse235681_a549_bpde_minimal_concat_prediction_aggregates{suffix}.csv"
    summary_path = args.out_dir / f"figure6_external_de_gse235681_a549_bpde_minimal_concat_prediction_summary{suffix}.json"
    pred.to_csv(pred_path, index=False)
    agg.to_csv(agg_path, index=False)
    summary = {
        "input": str(args.input),
        "n_events": int(table.shape[0]),
        "n_fold_predictions": int(pred.shape[0]),
        "modalities": modalities,
        "folds": folds,
        "gene_max_len": int(args.gene_max_len),
        "gene_stride": int(args.gene_stride),
        "kmer_k": int(args.kmer_k),
        "checkpoints": [str(path) for path in ckpt_paths],
        "outputs": {"predictions": str(pred_path), "aggregates": str(agg_path)},
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({**summary["outputs"], "summary": str(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
