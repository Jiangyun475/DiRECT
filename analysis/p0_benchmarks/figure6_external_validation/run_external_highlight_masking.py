#!/usr/bin/env python3
"""Run transcript/fragment masking for Figure 6 v3 highlight events.

This reuses the DIRECT masking utilities on external CTD events rather than on
the original train/validation splits. It is intended as an audit table for the
representative Figure 6 events, not as a full-population faithfulness result.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
SCRIPT_DIR = PIPELINE6 / "main_model_exp15_01/scripts"
CODE_DIR = PIPELINE6 / "code"
for path in (SCRIPT_DIR, CODE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from main_model_eval import (  # noqa: E402
    atom_importance_from_aux,
    batch_to_device,
    fragment_mask_pair,
    load_model,
    make_batch_idx,
    mask_gene_windows,
    random_windows_like,
    select_gene_window_and_logits,
)
from run_environmental_direct_inference import (  # noqa: E402
    ExternalCandidateDataset,
    find_checkpoints,
)
from train_operator_moe import collate_fn, set_seed  # noqa: E402

OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DEFAULT_HIGHLIGHTS = OUT / "figure6_environmental_highlight_events_v3_external_new.csv"


def to_base_candidates(highlights: pd.DataFrame) -> pd.DataFrame:
    df = highlights.copy()
    if "gene_sequence" not in df.columns:
        source = pd.read_csv(OUT / "figure6_environmental_inference_panel_candidates.csv")
        source = source.reset_index().rename(columns={"index": "event_id"})
        df = df.merge(source[["event_id", "gene_sequence"]], on="event_id", how="left")
    required = ["event_id", "ChemicalName", "smiles", "GeneSymbol", "GeneID_std", "external_direction", "gene_sequence"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    return df.reset_index(drop=True)


def run_one_checkpoint(
    ckpt: Path,
    table: pd.DataFrame,
    device: torch.device,
    use_amp: bool,
    seed: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    random.seed(seed)
    rng = np.random.default_rng(seed)
    meta_path = Path(str(ckpt) + ".meta.json")
    model, meta = load_model(ckpt, meta_path, device)
    margs = meta["args"]
    dataset = ExternalCandidateDataset(
        table,
        gene_max_len=int(margs["gene_max_len"]),
        gene_stride=int(margs.get("gene_stride", 1)),
        kmer_k=int(margs.get("kmer_k", 6)),
    )
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False, collate_fn=collate_fn, num_workers=0)
    mask_args = SimpleNamespace(
        gene_selection=args.gene_selection,
        gene_causal_score=args.gene_causal_score,
        gene_min_weight=args.gene_min_weight,
        use_amp=use_amp and device.type == "cuda",
    )
    rows = []
    cell = ckpt.parent.name
    fold = int(margs.get("fold", -1))
    with torch.no_grad():
        for batch in loader:
            bd = batch_to_device(batch, device)
            bs = bd["labels"].size(0)
            smiles_list = dataset.table["smiles"].astype(str).tolist()
            batch_idx = make_batch_idx(bd["num_nodes_list"], device)
            with autocast(enabled=(use_amp and device.type == "cuda")):
                base_logits, spectrum, _, _, aux = model(
                    bd["gene_ids"], bd["x"], bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )
                starts, ends, slot_idx, prop_rank, selected_w, gene_selected_logits, gene_causal_score = (
                    select_gene_window_and_logits(model, bd, base_logits, aux, mask_args)
                )
                gene_selected = mask_gene_windows(bd["gene_ids"], starts, ends)
                rand_starts, rand_ends = random_windows_like(bd["gene_ids"], starts, ends)
                gene_random = mask_gene_windows(bd["gene_ids"], rand_starts, rand_ends)
                atom_importance = atom_importance_from_aux(
                    aux,
                    spectrum,
                    batch_idx,
                    bs,
                    args.chem_score,
                    args.chem_slot_weight,
                )
                x_fragment_selected, x_fragment_random, fragment_rows = fragment_mask_pair(
                    bd["x"],
                    atom_importance,
                    smiles_list,
                    bd["num_nodes_list"],
                    args.fragment_max_frac,
                    args.fragment_min_size,
                    args.fragment_score_agg,
                    args.random_fragment_mode,
                    rng,
                )
                gene_random_logits, _, _, _, _ = model(
                    gene_random, bd["x"], bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )
                fragment_selected_logits, _, _, _, _ = model(
                    bd["gene_ids"], x_fragment_selected, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )
                fragment_random_logits, _, _, _, _ = model(
                    bd["gene_ids"], x_fragment_random, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )
                joint_selected_logits, _, _, _, _ = model(
                    gene_selected, x_fragment_selected, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )
                joint_random_logits, _, _, _, _ = model(
                    gene_random, x_fragment_random, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )

            base = base_logits.detach().cpu().numpy()
            gs = gene_selected_logits.detach().cpu().numpy()
            gr = gene_random_logits.detach().cpu().numpy()
            fs = fragment_selected_logits.detach().cpu().numpy()
            fr = fragment_random_logits.detach().cpu().numpy()
            js = joint_selected_logits.detach().cpu().numpy()
            jr = joint_random_logits.detach().cpu().numpy()
            for i, row in dataset.table.reset_index(drop=True).iterrows():
                out = {
                    "event_id": int(row["event_id"]),
                    "event_key": row.get("event_key", ""),
                    "case_no": row.get("case_no", np.nan),
                    "cell": cell,
                    "fold": fold,
                    "ChemicalName": row["ChemicalName"],
                    "GeneSymbol": row["GeneSymbol"],
                    "external_direction": row["external_direction"],
                    "aggregate_match_status": row.get("aggregate_match_status", ""),
                    "base_logit": float(base[i]),
                    "gene_selected_logit": float(gs[i]),
                    "gene_random_logit": float(gr[i]),
                    "fragment_selected_logit": float(fs[i]),
                    "fragment_random_logit": float(fr[i]),
                    "joint_selected_logit": float(js[i]),
                    "joint_random_logit": float(jr[i]),
                    "gene_selected_abs_drop": float(abs(base[i] - gs[i])),
                    "gene_random_abs_drop": float(abs(base[i] - gr[i])),
                    "fragment_selected_abs_drop": float(abs(base[i] - fs[i])),
                    "fragment_random_abs_drop": float(abs(base[i] - fr[i])),
                    "joint_selected_abs_drop": float(abs(base[i] - js[i])),
                    "joint_random_abs_drop": float(abs(base[i] - jr[i])),
                    "selected_gene_start": int(starts[i].detach().cpu().item()),
                    "selected_gene_end": int(ends[i].detach().cpu().item()),
                    "random_gene_start": int(rand_starts[i].detach().cpu().item()),
                    "random_gene_end": int(rand_ends[i].detach().cpu().item()),
                    "selected_gene_weight": float(selected_w[i].detach().cpu().item()),
                    "selected_gene_slot": int(slot_idx[i].detach().cpu().item()),
                    "selected_gene_rank": int(prop_rank[i].detach().cpu().item()),
                    "selected_gene_causal_score": float(gene_causal_score[i].detach().cpu().item()),
                }
                out.update(fragment_rows[i])
                rows.append(out)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    agg = (
        df.groupby(["event_id", "event_key", "case_no", "ChemicalName", "GeneSymbol", "external_direction", "aggregate_match_status"], dropna=False)
        .agg(
            n_models=("base_logit", "size"),
            gene_selected_abs_drop_mean=("gene_selected_abs_drop", "mean"),
            gene_random_abs_drop_mean=("gene_random_abs_drop", "mean"),
            fragment_selected_abs_drop_mean=("fragment_selected_abs_drop", "mean"),
            fragment_random_abs_drop_mean=("fragment_random_abs_drop", "mean"),
            joint_selected_abs_drop_mean=("joint_selected_abs_drop", "mean"),
            joint_random_abs_drop_mean=("joint_random_abs_drop", "mean"),
            selected_fragment_size_mean=("selected_fragment_size", "mean"),
            selected_gene_start_mean=("selected_gene_start", "mean"),
            selected_gene_end_mean=("selected_gene_end", "mean"),
        )
        .reset_index()
    )
    eps = 1e-6
    agg["gene_selectivity_ratio"] = agg["gene_selected_abs_drop_mean"] / agg["gene_random_abs_drop_mean"].clip(lower=eps)
    agg["fragment_selectivity_ratio"] = agg["fragment_selected_abs_drop_mean"] / agg["fragment_random_abs_drop_mean"].clip(lower=eps)
    agg["joint_selectivity_ratio"] = agg["joint_selected_abs_drop_mean"] / agg["joint_random_abs_drop_mean"].clip(lower=eps)
    agg["dual_selectivity_gt10"] = (agg["gene_selectivity_ratio"] > 10) & (agg["fragment_selectivity_ratio"] > 10)
    summary = {
        "events": int(agg.shape[0]),
        "fold_predictions": int(df.shape[0]),
        "gene_selected_minus_random_mean": float((df["gene_selected_abs_drop"] - df["gene_random_abs_drop"]).mean()),
        "fragment_selected_minus_random_mean": float((df["fragment_selected_abs_drop"] - df["fragment_random_abs_drop"]).mean()),
        "joint_selected_minus_random_mean": float((df["joint_selected_abs_drop"] - df["joint_random_abs_drop"]).mean()),
        "dual_selectivity_gt10_events": int(agg["dual_selectivity_gt10"].sum()),
    }
    return agg, summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--highlights", type=Path, default=DEFAULT_HIGHLIGHTS)
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--cells", type=str, default="A375,A549,HT29,MCF7")
    p.add_argument("--folds", type=str, default="0,1,2,3,4")
    p.add_argument("--max-checkpoints", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--use-amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gene-selection", type=str, default="causal_drop", choices=["router_weight", "causal_drop"])
    p.add_argument("--gene-causal-score", type=str, default="abs_drop", choices=["abs_drop", "signed_drop"])
    p.add_argument("--gene-min-weight", type=float, default=0.0)
    p.add_argument("--chem-score", type=str, default="normalized_attention", choices=["raw_max", "normalized_attention"])
    p.add_argument("--chem-slot-weight", type=str, default="spectrum_x_proposal")
    p.add_argument("--fragment-min-size", type=int, default=2)
    p.add_argument("--fragment-max-frac", type=float, default=0.6)
    p.add_argument("--fragment-score-agg", type=str, default="mean_sqrt_size")
    p.add_argument("--random-fragment-mode", type=str, default="candidate_matched")
    p.add_argument("--suffix", type=str, default="v3_external_new")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = to_base_candidates(pd.read_csv(args.highlights))
    cells = [x.strip() for x in args.cells.split(",") if x.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    ckpts = find_checkpoints(cells, folds)
    if args.max_checkpoints:
        ckpts = ckpts[: args.max_checkpoints]
    frames = []
    device = torch.device(args.device)
    for idx, ckpt in enumerate(tqdm(ckpts, desc="checkpoints")):
        frames.append(run_one_checkpoint(ckpt, table, device, args.use_amp, args.seed + idx, args))
    detail = pd.concat(frames, ignore_index=True)
    agg, summary = summarize(detail)
    suffix = args.suffix
    if args.max_checkpoints:
        suffix += f"_ckpt{args.max_checkpoints}"
    detail_path = args.out_dir / f"figure6_highlight_masking_detail_{suffix}.csv"
    agg_path = args.out_dir / f"figure6_highlight_masking_summary_by_event_{suffix}.csv"
    summary_path = args.out_dir / f"figure6_highlight_masking_summary_{suffix}.json"
    detail.to_csv(detail_path, index=False)
    agg.to_csv(agg_path, index=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"detail": str(detail_path), "aggregate": str(agg_path), "summary": str(summary_path), **summary}, indent=2))


if __name__ == "__main__":
    main()
