#!/usr/bin/env python3
"""
Utilities for the exp15_01_fair_soft main-model candidate.

Subcommands:
  export      Re-evaluate a split and export predictions plus model explanations.
  mask-test   Faithfulness test by masking selected vs random gene windows/atoms.
  joint-pair-mask
              Faithfulness test for selected chemical fragment + selected gene block.
"""

import argparse
import csv
import json
import math
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

try:
    from rdkit import Chem
    from rdkit.Chem import BRICS
except Exception:  # pragma: no cover - handled at runtime for fragment mode.
    Chem = None
    BRICS = None


MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parent
CODE_DIR = MODEL_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from train_direct import DIRECTModel  # noqa: E402
from train_interpretable_pair_advanced import parse_float_list  # noqa: E402
from train_operator_moe import OptimizedGraphDataset, collate_fn, scatter_softmax, set_seed  # noqa: E402


DEFAULT_CKPT = Path(
    os.environ.get("DIRECT_CHECKPOINT", REPO_ROOT / "checkpoints/legacy_direct.pt")
)
DEFAULT_META = Path(os.environ.get("DIRECT_CHECKPOINT_META", f"{DEFAULT_CKPT}.meta.json"))
DEFAULT_OUT = Path(os.environ.get("DIRECT_OUTPUT_DIR", REPO_ROOT / "outputs"))
_FRAGMENT_CACHE = {}


def load_meta(meta_path: Path) -> dict:
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_model(meta: dict, device: torch.device) -> DIRECTModel:
    args = meta["args"]
    model = DIRECTModel(
        gene_max_len=args["gene_max_len"],
        hidden_dim=args["hidden_dim"],
        operator_rank=args["operator_rank"],
        dropout=args["dropout"],
        center_anchors=parse_float_list(args["proposal_center_anchors"]),
        width_anchors=parse_float_list(args["proposal_width_anchors"]),
        proposal_width_min=args["proposal_width_min"],
        proposal_width_max=args["proposal_width_max"],
        topk_proposals=args["topk_proposals"],
        proposal_temperature=args["proposal_temperature"],
        proposal_score_scale=args["proposal_score_scale"],
        proposal_weight_fn=args["proposal_weight_fn"],
        gene_attn_fn=args.get("gene_attn_fn", "softmax"),
        center_delta_scale=args.get("center_delta_scale", 0.35),
        width_delta_scale=args.get("width_delta_scale", 0.35),
        gene_global_scale=args.get("gene_global_scale", 0.3),
        block_logit_scale=args.get("block_logit_scale", 0.0),
        kmer_k=args.get("kmer_k", 6),
        router_condition=args.get("router_condition", "drug_gene"),
    )
    return model.to(device)


def load_model(ckpt_path: Path, meta_path: Path, device: torch.device):
    meta = load_meta(meta_path)
    model = build_model(meta, device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, meta


def with_suffix(path: Path, suffix: str) -> Path:
    if not suffix:
        return path
    safe = suffix.strip().strip("_")
    if not safe:
        return path
    return path.with_name(f"{path.stem}_{safe}{path.suffix}")


def parse_dataset_index_filter(args):
    values = []
    if getattr(args, "include_dataset_indices", ""):
        values.extend(
            int(x.strip())
            for x in str(args.include_dataset_indices).split(",")
            if x.strip()
        )
    if getattr(args, "include_dataset_indices_file", ""):
        with open(args.include_dataset_indices_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                values.append(int(line.split(",")[0].strip()))
    return set(values)


def apply_dataset_index_filter(ds, include_indices: set[int]):
    if not include_indices:
        return ds
    keep_pos = [pos for pos, idx in enumerate(ds.indices) if int(idx) in include_indices]
    if not keep_pos:
        raise ValueError(f"No dataset_index in split matched filter: {sorted(include_indices)[:20]}")
    missing = sorted(include_indices - {int(ds.indices[pos]) for pos in keep_pos})
    if missing:
        raise ValueError(f"Requested dataset_index values are not in this split: {missing[:20]}")
    ds.indices = [ds.indices[pos] for pos in keep_pos]
    ds.graph_indices = [ds.graph_indices[pos] for pos in keep_pos]
    ds.labels = ds.labels[keep_pos]
    if ds.zscores is not None:
        ds.zscores = ds.zscores[keep_pos]
    ds.gene_ids = ds.gene_ids[keep_pos]
    return ds


def make_loader(meta: dict, split: str, batch_size: int, num_workers: int, include_indices=None):
    args = meta["args"]
    data_dir = os.environ.get("DIRECT_DATA_DIR", args["data_dir"])
    ds = OptimizedGraphDataset(
        data_dir,
        args["fold"],
        split,
        args["gene_max_len"],
        args.get("gene_stride", 1),
        args.get("kmer_k", 6),
    )
    ds = apply_dataset_index_filter(ds, include_indices or set())
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )
    return ds, loader


def load_dataset_table(data_dir: str) -> pd.DataFrame:
    """Return the filtered model-index table used by preprocessed_graphs.

    ``chemical_cold_splits.pkl`` and ``preprocessed_graphs_<CELL>.pt`` are
    indexed after dropping rows without valid SMILES or gene sequence. The raw
    ``dataset.csv`` is not index-compatible with model outputs.
    """
    data_dir = Path(os.environ.get("DIRECT_DATA_DIR", data_dir))
    csv_path = data_dir / "dataset.csv"
    table = pd.read_csv(csv_path)
    table.insert(0, "original_dataset_index", np.arange(len(table), dtype=np.int64))
    table["compound_id"] = table["compound_id"].astype(str)
    table["gene_id"] = table["gene_id"].astype(str)

    compound_info = Path(
        os.environ.get(
            "L1000_COMPOUND_INFO",
            REPO_ROOT / "data/raw/lincs2020/compoundinfo_beta.txt",
        )
    )
    gene_sequences_path = Path(
        os.environ.get(
            "GENE_SEQUENCES_FILE",
            REPO_ROOT / "data/processed/gene_sequences.json",
        )
    )
    ci = pd.read_csv(compound_info, sep="\t", low_memory=False)
    smiles_col = "canonical_smiles" if "canonical_smiles" in ci.columns else "smiles"
    cid2smi = {
        str(r.pert_id): str(getattr(r, smiles_col))
        for r in ci[["pert_id", smiles_col]].itertuples(index=False)
        if pd.notna(r.pert_id)
        and pd.notna(getattr(r, smiles_col))
        and str(getattr(r, smiles_col)).strip()
        and str(getattr(r, smiles_col)).strip() != "restricted"
    }
    with open(gene_sequences_path, "r", encoding="utf-8") as f:
        gene_sequences = {str(k): str(v) for k, v in json.load(f).items()}

    table["smiles"] = table["compound_id"].map(cid2smi)
    table["gene_sequence"] = table["gene_id"].map(gene_sequences)
    table = table[table["smiles"].notna() & table["gene_sequence"].notna()].copy()
    table = table.reset_index(drop=True)
    table.insert(0, "dataset_index", np.arange(len(table), dtype=np.int64))
    return table


def source_value(source, key, default=""):
    return source[key] if key in source.index else default


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


def metrics_from_logits(labels, logits):
    labels = np.asarray(labels, dtype=np.float32)
    logits = np.asarray(logits, dtype=np.float32)
    probs = sigmoid_np(logits)
    if len(np.unique(labels)) < 2:
        pred = (probs > 0.5).astype(np.int64)
        return {
            "auc": float("nan"),
            "auprc": float("nan"),
            "f1": float(f1_score(labels.astype(np.int64), pred, zero_division=0)),
            "n": int(labels.shape[0]),
            "pos_rate": float(labels.mean()) if labels.shape[0] else float("nan"),
        }
    return {
        "auc": float(roc_auc_score(labels, probs)),
        "auprc": float(average_precision_score(labels, probs)),
        "f1": float(f1_score(labels, (probs > 0.5).astype(np.int64))),
        "n": int(labels.shape[0]),
        "pos_rate": float(labels.mean()),
    }


def batch_to_device(batch, device):
    return {
        "x": batch["x"].to(device),
        "edge_index": batch["edge_index"].to(device),
        "edge_attr": batch["edge_attr"].to(device),
        "gene_ids": batch["gene_ids"].to(device),
        "labels": batch["label"].to(device),
        "num_nodes_list": batch["num_nodes_list"],
    }


def top_gene_window(aux, gene_len: int):
    weights = aux["proposal_weights"]
    B, R, K = weights.shape
    flat_idx = torch.argmax(weights.reshape(B, -1), dim=1)
    slot_idx = flat_idx // K
    prop_rank = flat_idx % K
    b = torch.arange(B, device=weights.device)
    centers = aux["topk_centers"][b, slot_idx, prop_rank]
    widths = aux["topk_widths"][b, slot_idx, prop_rank]
    selected_w = weights[b, slot_idx, prop_rank]
    # Proposal centers/widths are token-space; this is close to gene-id space because
    # GeneTokenBackbone preserves sequence length up to the even-kernel +1 offset.
    seq_len = max(gene_len + 1, 1)
    centers_gene = centers / seq_len * gene_len
    widths_gene = widths / seq_len * gene_len
    starts = torch.floor(centers_gene - widths_gene / 2).long().clamp(min=0, max=gene_len - 1)
    ends = torch.ceil(centers_gene + widths_gene / 2).long().clamp(min=1, max=gene_len)
    ends = torch.maximum(ends, starts + 1)
    return starts, ends, slot_idx, prop_rank, selected_w


def proposal_gene_windows(aux, gene_len: int):
    weights = aux["proposal_weights"]
    valid = aux["topk_valid"]
    B, R, K = weights.shape
    centers = aux["topk_centers"]
    widths = aux["topk_widths"]
    seq_len = max(gene_len + 1, 1)
    centers_gene = centers / seq_len * gene_len
    widths_gene = widths / seq_len * gene_len
    starts = torch.floor(centers_gene - widths_gene / 2).long().clamp(min=0, max=gene_len - 1)
    ends = torch.ceil(centers_gene + widths_gene / 2).long().clamp(min=1, max=gene_len)
    ends = torch.maximum(ends, starts + 1)

    slot_grid = torch.arange(R, device=weights.device).view(1, R, 1).expand(B, R, K)
    rank_grid = torch.arange(K, device=weights.device).view(1, 1, K).expand(B, R, K)
    return {
        "starts": starts.reshape(B, R * K),
        "ends": ends.reshape(B, R * K),
        "slots": slot_grid.reshape(B, R * K),
        "ranks": rank_grid.reshape(B, R * K),
        "weights": weights.reshape(B, R * K),
        "valid": valid.reshape(B, R * K),
    }


def causal_gene_window(
    model,
    batch,
    base_logits,
    aux,
    use_amp: bool,
    score_mode: str,
    min_weight: float,
):
    candidates = proposal_gene_windows(aux, batch["gene_ids"].size(1))
    starts_all = candidates["starts"]
    ends_all = candidates["ends"]
    valid_all = candidates["valid"].bool()
    if min_weight > 0:
        valid_all = valid_all & candidates["weights"].ge(float(min_weight))
    B, C = starts_all.shape
    device = batch["gene_ids"].device

    base_logits_f = base_logits.detach().float()
    best_score = torch.full((B,), -1e30, device=device, dtype=torch.float32)
    best_logits = base_logits_f.clone()
    best_c = torch.zeros(B, device=device, dtype=torch.long)

    for c in range(C):
        masked_gene = mask_gene_windows(batch["gene_ids"], starts_all[:, c], ends_all[:, c])
        with autocast(enabled=use_amp):
            cand_logits, _, _, _, _ = model(
                masked_gene,
                batch["x"],
                batch["edge_index"],
                batch["edge_attr"],
                batch["num_nodes_list"],
            )
        if score_mode == "abs_drop":
            score = (base_logits_f - cand_logits.detach().float()).abs()
        elif score_mode == "signed_drop":
            score = base_logits_f - cand_logits.detach().float()
        else:
            raise ValueError(f"unknown gene_causal_score: {score_mode}")
        score = score.masked_fill(~valid_all[:, c], -1e30)
        update = score > best_score
        best_score = torch.where(update, score, best_score)
        best_logits = torch.where(update, cand_logits.detach().float(), best_logits)
        best_c = torch.where(update, torch.full_like(best_c, c), best_c)

    b = torch.arange(B, device=device)
    starts = starts_all[b, best_c]
    ends = ends_all[b, best_c]
    slots = candidates["slots"][b, best_c]
    ranks = candidates["ranks"][b, best_c]
    selected_w = candidates["weights"][b, best_c]
    return starts, ends, slots, ranks, selected_w, best_logits, best_score


def select_gene_window_and_logits(model, batch, base_logits, aux, args):
    if args.gene_selection == "router_weight":
        starts, ends, slots, ranks, selected_w = top_gene_window(aux, batch["gene_ids"].size(1))
        gene_selected = mask_gene_windows(batch["gene_ids"], starts, ends)
        with autocast(enabled=args.use_amp):
            selected_gene_logits, _, _, _, _ = model(
                gene_selected,
                batch["x"],
                batch["edge_index"],
                batch["edge_attr"],
                batch["num_nodes_list"],
            )
        causal_score = (base_logits.detach() - selected_gene_logits.detach()).abs()
        return starts, ends, slots, ranks, selected_w, selected_gene_logits, causal_score
    if args.gene_selection == "causal_drop":
        return causal_gene_window(
            model,
            batch,
            base_logits,
            aux,
            args.use_amp,
            args.gene_causal_score,
            args.gene_min_weight,
        )
    raise ValueError(f"unknown gene_selection: {args.gene_selection}")


def mask_gene_windows(gene_ids, starts, ends):
    out = gene_ids.clone()
    for i in range(out.size(0)):
        valid_len = int(out[i].ne(0).sum().item())
        if valid_len <= 0:
            continue
        s = int(min(starts[i].item(), valid_len - 1))
        e = int(min(max(ends[i].item(), s + 1), valid_len))
        out[i, s:e] = 0
    return out


def random_windows_like(gene_ids, starts, ends):
    rand_starts = starts.clone()
    rand_ends = ends.clone()
    for i in range(gene_ids.size(0)):
        valid_len = int(gene_ids[i].ne(0).sum().item())
        width = int(max(1, (ends[i] - starts[i]).item()))
        width = min(width, max(valid_len, 1))
        max_start = max(valid_len - width, 0)
        s = random.randint(0, max_start) if max_start > 0 else 0
        rand_starts[i] = s
        rand_ends[i] = min(s + width, valid_len)
    return rand_starts, rand_ends


def atom_top_mask(x, atom_scores, num_nodes_list, mode: str, frac: float):
    out = x.clone()
    offset = 0
    for n in num_nodes_list:
        if n <= 0:
            continue
        scores = atom_scores[offset : offset + n].detach()
        atom_importance = scores.max(dim=1).values
        k = max(1, int(math.ceil(n * frac)))
        if mode == "selected":
            idx = torch.topk(atom_importance, k=k, largest=True).indices
        elif mode == "random":
            idx = torch.randperm(n, device=x.device)[:k]
        else:
            raise ValueError(f"unknown atom mask mode: {mode}")
        out[offset + idx] = 0
        offset += n
    return out


def atom_importance_mask(x, atom_importance, num_nodes_list, mode: str, frac: float):
    out = x.clone()
    offset = 0
    selected_counts = []
    selected_score_means = []
    for n in num_nodes_list:
        if n <= 0:
            selected_counts.append(0)
            selected_score_means.append(0.0)
            continue
        scores = atom_importance[offset : offset + n].detach()
        k = max(1, int(math.ceil(n * frac)))
        if mode == "selected":
            idx = torch.topk(scores, k=k, largest=True).indices
        elif mode == "random":
            idx = torch.randperm(n, device=x.device)[:k]
        else:
            raise ValueError(f"unknown atom mask mode: {mode}")
        out[offset + idx] = 0
        selected_counts.append(int(k))
        selected_score_means.append(float(scores[idx].mean().detach().cpu().item()))
        offset += n
    return out, selected_counts, selected_score_means


def make_batch_idx(num_nodes_list, device):
    return torch.repeat_interleave(
        torch.arange(len(num_nodes_list), device=device),
        torch.tensor(num_nodes_list, device=device),
    )


def atom_importance_from_aux(aux, spectrum, batch_idx, num_graphs, score_mode: str, slot_weight: str):
    atom_scores = aux["atom_scores"].detach()
    if score_mode == "raw_max":
        return atom_scores.max(dim=1).values
    if score_mode != "normalized_attention":
        raise ValueError(f"unknown chem score mode: {score_mode}")

    num_slots = atom_scores.size(1)
    alpha = torch.zeros_like(atom_scores)
    for s in range(num_slots):
        alpha[:, s] = scatter_softmax(atom_scores[:, s], batch_idx)

    if slot_weight == "uniform":
        slot_w = torch.ones(num_graphs, num_slots, device=atom_scores.device, dtype=atom_scores.dtype)
    elif slot_weight == "spectrum_abs":
        slot_w = spectrum.detach().abs().to(dtype=atom_scores.dtype)
    elif slot_weight == "proposal_conf":
        # Per-slot confidence. Unlike mean proposal weight, max weight is not constant.
        slot_w = aux["proposal_weights"].detach().max(dim=-1).values.to(dtype=atom_scores.dtype)
    elif slot_weight == "spectrum_x_proposal":
        slot_w = spectrum.detach().abs().to(dtype=atom_scores.dtype)
        slot_w = slot_w * aux["proposal_weights"].detach().max(dim=-1).values.to(dtype=atom_scores.dtype)
    else:
        raise ValueError(f"unknown chem slot weight: {slot_weight}")

    slot_w = slot_w / slot_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return (alpha * slot_w[batch_idx]).sum(dim=1)


def connected_components_after_bond_removal(mol, bonds_to_remove):
    rw = Chem.RWMol(mol)
    for a, b in bonds_to_remove:
        if rw.GetBondBetweenAtoms(int(a), int(b)) is not None:
            rw.RemoveBond(int(a), int(b))
    return [tuple(sorted(x)) for x in Chem.GetMolFrags(rw.GetMol(), asMols=False)]


def radius_fragment(mol, center, radius):
    atoms = {int(center)}
    frontier = {int(center)}
    for _ in range(radius):
        next_frontier = set()
        for a in frontier:
            atom = mol.GetAtomWithIdx(int(a))
            for nb in atom.GetNeighbors():
                idx = int(nb.GetIdx())
                if idx not in atoms:
                    next_frontier.add(idx)
        atoms.update(next_frontier)
        frontier = next_frontier
    return tuple(sorted(atoms))


def candidate_fragments_for_smiles(smiles, num_atoms, min_size=2, max_frac=0.6, include_radius2=True):
    key = (smiles, int(num_atoms), int(min_size), float(max_frac), bool(include_radius2))
    if key in _FRAGMENT_CACHE:
        return _FRAGMENT_CACHE[key]
    if Chem is None or BRICS is None:
        raise RuntimeError("RDKit is required for fragment-occlusion but is not available.")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() != int(num_atoms):
        fragments = [tuple([i]) for i in range(int(num_atoms))]
        _FRAGMENT_CACHE[key] = fragments
        return fragments

    max_size = max(min_size, int(math.ceil(num_atoms * max_frac)))
    frag_sets = set()

    brics_bonds = []
    for item in BRICS.FindBRICSBonds(mol):
        pair = item[0]
        brics_bonds.append((int(pair[0]), int(pair[1])))
    if brics_bonds:
        for comp in connected_components_after_bond_removal(mol, brics_bonds):
            frag_sets.add(tuple(comp))

    ring_info = mol.GetRingInfo()
    for ring in ring_info.AtomRings():
        frag_sets.add(tuple(sorted(int(x) for x in ring)))

    for atom_idx in range(num_atoms):
        frag_sets.add(radius_fragment(mol, atom_idx, 1))
        if include_radius2:
            frag_sets.add(radius_fragment(mol, atom_idx, 2))

    filtered = []
    for frag in frag_sets:
        frag = tuple(sorted(set(int(x) for x in frag)))
        if min_size <= len(frag) <= max_size and len(frag) < num_atoms:
            filtered.append(frag)
    if not filtered:
        filtered = [tuple([i]) for i in range(int(num_atoms))]
    filtered = sorted(set(filtered), key=lambda x: (len(x), x))
    _FRAGMENT_CACHE[key] = filtered
    return filtered


def score_fragment(atom_scores, frag, agg: str):
    vals = atom_scores[list(frag)]
    if agg == "sum":
        return vals.sum()
    if agg == "mean":
        return vals.mean()
    if agg == "mean_sqrt_size":
        return vals.mean() * math.sqrt(len(frag))
    raise ValueError(f"unknown fragment_score_agg: {agg}")


def choose_selected_fragment(atom_scores, fragments, agg: str):
    scored = [(float(score_fragment(atom_scores, frag, agg).item()), frag) for frag in fragments]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1], scored[0][0]


def choose_random_fragment(num_atoms, fragments, target_size, rng, mode: str):
    if mode == "candidate_matched":
        same = [frag for frag in fragments if len(frag) == target_size]
        if same:
            return tuple(same[int(rng.integers(0, len(same)))])
        close = sorted(fragments, key=lambda frag: (abs(len(frag) - target_size), len(frag)))
        if close:
            return tuple(close[int(rng.integers(0, min(len(close), 8)))])
    if target_size >= num_atoms:
        return tuple(range(num_atoms))
    idx = rng.choice(np.arange(num_atoms), size=target_size, replace=False)
    return tuple(sorted(int(x) for x in idx))


def fragment_mask_pair(
    x,
    atom_importance,
    smiles_list,
    num_nodes_list,
    frac_max,
    min_size,
    score_agg,
    random_mode,
    rng,
):
    selected_x = x.clone()
    random_x = x.clone()
    rows = []
    offset = 0
    atom_importance_cpu = atom_importance.detach().float().cpu()
    for i, n in enumerate(num_nodes_list):
        smiles = smiles_list[i]
        n = int(n)
        fragments = candidate_fragments_for_smiles(smiles, n, min_size=min_size, max_frac=frac_max)
        scores = atom_importance_cpu[offset : offset + n]
        selected_frag, selected_score = choose_selected_fragment(scores, fragments, score_agg)
        random_frag = choose_random_fragment(n, fragments, len(selected_frag), rng, random_mode)
        selected_idx = torch.tensor(selected_frag, device=x.device, dtype=torch.long) + offset
        random_idx = torch.tensor(random_frag, device=x.device, dtype=torch.long) + offset
        selected_x[selected_idx] = 0
        random_x[random_idx] = 0
        rows.append(
            {
                "selected_fragment_atoms": ",".join(map(str, selected_frag)),
                "random_fragment_atoms": ",".join(map(str, random_frag)),
                "selected_fragment_size": int(len(selected_frag)),
                "random_fragment_size": int(len(random_frag)),
                "selected_fragment_score": float(selected_score),
                "num_candidate_fragments": int(len(fragments)),
            }
        )
        offset += n
    return selected_x, random_x, rows


def mask_fragment_indices(x, fragment_rows, num_nodes_list, key):
    out = x.clone()
    offset = 0
    for i, n in enumerate(num_nodes_list):
        atom_text = fragment_rows[i].get(key, "")
        if atom_text:
            local_idx = [int(v) for v in str(atom_text).split(",") if str(v) != ""]
            if local_idx:
                idx = torch.tensor(local_idx, device=x.device, dtype=torch.long) + offset
                out[idx] = 0
        offset += int(n)
    return out


def summarize_variant_metrics(labels, variants):
    summary = {
        "metrics": {name: metrics_from_logits(labels, logits) for name, logits in variants.items()},
        "mean_abs_logit_drop": {},
        "auc_drop": {},
    }
    base = np.asarray(variants["base"])
    for name, logits in variants.items():
        if name == "base":
            continue
        summary["mean_abs_logit_drop"][name] = float(np.mean(np.abs(base - np.asarray(logits))))
        summary["auc_drop"][name] = float(summary["metrics"]["base"]["auc"] - summary["metrics"][name]["auc"])
    return summary


def run_export(args):
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(Path(args.ckpt), Path(args.meta), device)
    ds, loader = make_loader(
        meta,
        args.split,
        args.batch_size,
        args.num_workers,
        parse_dataset_index_filter(args),
    )
    table = load_dataset_table(meta["args"]["data_dir"])

    rows = []
    proposal_rows = []
    labels, logits_all = [], []
    item_hist = torch.zeros(len(model.item_names), dtype=torch.float64)
    item_weight_sum = torch.zeros(len(model.item_names), dtype=torch.float64)
    item_count = torch.zeros(len(model.item_names), dtype=torch.float64)
    spectrum_values = []

    cursor = 0
    with torch.no_grad():
        for batch in loader:
            bd = batch_to_device(batch, device)
            with autocast(enabled=args.use_amp):
                logits, spectrum, sigma, _, aux = model(
                    bd["gene_ids"],
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
            bs = bd["labels"].size(0)
            original_indices = ds.indices[cursor : cursor + bs]
            cursor += bs

            labels_np = bd["labels"].detach().cpu().numpy()
            logits_np = logits.detach().cpu().numpy()
            labels.extend(labels_np.tolist())
            logits_all.extend(logits_np.tolist())
            spectrum_values.append(spectrum.detach().cpu().numpy())

            idx_cpu = aux["topk_idx"].detach().cpu()
            valid_cpu = aux["topk_valid"].detach().cpu().to(torch.float64)
            weights_cpu = aux["proposal_weights"].detach().cpu().to(torch.float64)
            centers_cpu = aux["topk_centers"].detach().cpu()
            widths_cpu = aux["topk_widths"].detach().cpu()
            scores_cpu = aux["topk_scores"].detach().cpu()

            flat_idx = idx_cpu.reshape(-1)
            flat_valid = valid_cpu.reshape(-1)
            flat_w = weights_cpu.reshape(-1)
            item_hist.index_add_(0, flat_idx, flat_valid)
            item_weight_sum.index_add_(0, flat_idx, flat_w * flat_valid)
            item_count.index_add_(0, flat_idx, flat_valid)

            starts, ends, slot_idx, prop_rank, selected_w = top_gene_window(aux, bd["gene_ids"].size(1))
            starts = starts.detach().cpu().numpy()
            ends = ends.detach().cpu().numpy()
            slot_idx = slot_idx.detach().cpu().numpy()
            prop_rank = prop_rank.detach().cpu().numpy()
            selected_w = selected_w.detach().cpu().numpy()

            for i, orig_idx in enumerate(original_indices):
                source = table.iloc[int(orig_idx)]
                graph_key = ds.data["graph_indices"][int(orig_idx)]
                rows.append(
                    {
                        "split": args.split,
                        "dataset_index": int(orig_idx),
                        "compound_id": source_value(source, "compound_id"),
                        "gene_id": source_value(source, "gene_id"),
                        "graph_key": graph_key,
                        "smiles": graph_key,
                        "label": float(labels_np[i]),
                        "logit": float(logits_np[i]),
                        "prob": float(sigmoid_np(logits_np[i])),
                        "zscore": float(source_value(source, "zscore", np.nan)),
                        "top_gene_start": int(starts[i]),
                        "top_gene_end": int(ends[i]),
                        "top_slot": int(slot_idx[i]),
                        "top_rank": int(prop_rank[i]),
                        "top_weight": float(selected_w[i]),
                    }
                )
                for r in range(idx_cpu.size(1)):
                    for k in range(idx_cpu.size(2)):
                        item_id = int(idx_cpu[i, r, k].item())
                        proposal_rows.append(
                            {
                                "dataset_index": int(orig_idx),
                                "slot": r,
                                "rank": k,
                                "item_id": item_id,
                                "item_name": model.item_names[item_id],
                                "weight": float(weights_cpu[i, r, k].item()),
                                "score": float(scores_cpu[i, r, k].item()),
                                "center": float(centers_cpu[i, r, k].item()),
                                "width": float(widths_cpu[i, r, k].item()),
                                "valid": int(valid_cpu[i, r, k].item()),
                            }
                        )

    metrics = metrics_from_logits(labels, logits_all)
    item_freq = item_hist / item_hist.sum().clamp(min=1.0)
    item_cond_weight = item_weight_sum / item_count.clamp(min=1.0)
    global_items = [
        {
            "item_id": i,
            "item_name": name,
            "select_freq": float(item_freq[i].item()),
            "weight_when_selected": float(item_cond_weight[i].item()),
            "select_count": float(item_count[i].item()),
        }
        for i, name in enumerate(model.item_names)
    ]
    global_items.sort(key=lambda x: x["select_freq"], reverse=True)

    pred_path = out_dir / f"{args.split}_predictions.csv"
    proposal_path = out_dir / f"{args.split}_proposal_long.csv"
    summary_path = out_dir / f"{args.split}_summary.json"
    pd.DataFrame(rows).to_csv(pred_path, index=False)
    pd.DataFrame(proposal_rows).to_csv(proposal_path, index=False)
    summary = {
        "checkpoint": str(args.ckpt),
        "meta": str(args.meta),
        "split": args.split,
        "metrics": metrics,
        "top_items": global_items,
        "spectrum_abs_mean": float(np.mean(np.abs(np.concatenate(spectrum_values, axis=0)))),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2)[:4000])
    print(f"Wrote: {pred_path}")
    print(f"Wrote: {proposal_path}")
    print(f"Wrote: {summary_path}")


def run_mask_test(args):
    set_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(Path(args.ckpt), Path(args.meta), device)
    ds, loader = make_loader(
        meta,
        args.split,
        args.batch_size,
        args.num_workers,
        parse_dataset_index_filter(args),
    )

    labels = []
    logits_base = []
    logits_gene_selected = []
    logits_gene_random = []
    logits_atom_selected = []
    logits_atom_random = []
    rows = []
    cursor = 0
    processed_batches = 0

    with torch.no_grad():
        for batch in loader:
            bd = batch_to_device(batch, device)
            with autocast(enabled=args.use_amp):
                base_logits, _, _, _, aux = model(
                    bd["gene_ids"],
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

                starts, ends, slot_idx, prop_rank, selected_w, selected_gene_logits, gene_causal_score = (
                    select_gene_window_and_logits(model, bd, base_logits, aux, args)
                )
                rand_starts, rand_ends = random_windows_like(bd["gene_ids"], starts, ends)
                gene_random = mask_gene_windows(bd["gene_ids"], rand_starts, rand_ends)

                random_gene_logits, _, _, _, _ = model(
                    gene_random,
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

                x_atom_selected = atom_top_mask(
                    bd["x"], aux["atom_scores"], bd["num_nodes_list"], "selected", args.atom_mask_frac
                )
                x_atom_random = atom_top_mask(
                    bd["x"], aux["atom_scores"], bd["num_nodes_list"], "random", args.atom_mask_frac
                )
                selected_atom_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_atom_selected,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                random_atom_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_atom_random,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

            bs = bd["labels"].size(0)
            original_indices = ds.indices[cursor : cursor + bs]
            cursor += bs
            labels_batch = bd["labels"].detach().cpu().numpy()
            base_np = base_logits.detach().cpu().numpy()
            gs_np = selected_gene_logits.detach().cpu().numpy()
            gr_np = random_gene_logits.detach().cpu().numpy()
            as_np = selected_atom_logits.detach().cpu().numpy()
            ar_np = random_atom_logits.detach().cpu().numpy()

            labels.extend(labels_batch.tolist())
            logits_base.extend(base_np.tolist())
            logits_gene_selected.extend(gs_np.tolist())
            logits_gene_random.extend(gr_np.tolist())
            logits_atom_selected.extend(as_np.tolist())
            logits_atom_random.extend(ar_np.tolist())

            starts_cpu = starts.detach().cpu().numpy()
            ends_cpu = ends.detach().cpu().numpy()
            rand_starts_cpu = rand_starts.detach().cpu().numpy()
            rand_ends_cpu = rand_ends.detach().cpu().numpy()
            selected_w_cpu = selected_w.detach().cpu().numpy()
            slot_idx_cpu = slot_idx.detach().cpu().numpy()
            prop_rank_cpu = prop_rank.detach().cpu().numpy()
            gene_causal_score_cpu = gene_causal_score.detach().cpu().numpy()
            for i, orig_idx in enumerate(original_indices):
                rows.append(
                    {
                        "dataset_index": int(orig_idx),
                        "label": float(labels_batch[i]),
                        "base_logit": float(base_np[i]),
                        "gene_selected_logit": float(gs_np[i]),
                        "gene_random_logit": float(gr_np[i]),
                        "atom_selected_logit": float(as_np[i]),
                        "atom_random_logit": float(ar_np[i]),
                        "gene_selected_abs_drop": float(abs(base_np[i] - gs_np[i])),
                        "gene_random_abs_drop": float(abs(base_np[i] - gr_np[i])),
                        "atom_selected_abs_drop": float(abs(base_np[i] - as_np[i])),
                        "atom_random_abs_drop": float(abs(base_np[i] - ar_np[i])),
                        "selected_gene_start": int(starts_cpu[i]),
                        "selected_gene_end": int(ends_cpu[i]),
                        "random_gene_start": int(rand_starts_cpu[i]),
                        "random_gene_end": int(rand_ends_cpu[i]),
                        "selected_weight": float(selected_w_cpu[i]),
                        "selected_gene_slot": int(slot_idx_cpu[i]),
                        "selected_gene_rank": int(prop_rank_cpu[i]),
                        "selected_gene_causal_score": float(gene_causal_score_cpu[i]),
                        "gene_selection": args.gene_selection,
                        "gene_causal_score_mode": args.gene_causal_score,
                        "gene_min_weight": float(args.gene_min_weight),
                    }
                )
            processed_batches += 1
            if args.max_batches is not None and processed_batches >= args.max_batches:
                break

    variants = {
        "base": logits_base,
        "gene_selected": logits_gene_selected,
        "gene_random": logits_gene_random,
        "atom_selected": logits_atom_selected,
        "atom_random": logits_atom_random,
    }
    summary = {
        "checkpoint": str(args.ckpt),
        "split": args.split,
        "atom_mask_frac": args.atom_mask_frac,
        "gene_selection": args.gene_selection,
        "gene_causal_score": args.gene_causal_score,
        "gene_min_weight": args.gene_min_weight,
        "metrics": {name: metrics_from_logits(labels, logits) for name, logits in variants.items()},
        "mean_abs_logit_drop": {
            "gene_selected": float(np.mean(np.abs(np.asarray(logits_base) - np.asarray(logits_gene_selected)))),
            "gene_random": float(np.mean(np.abs(np.asarray(logits_base) - np.asarray(logits_gene_random)))),
            "atom_selected": float(np.mean(np.abs(np.asarray(logits_base) - np.asarray(logits_atom_selected)))),
            "atom_random": float(np.mean(np.abs(np.asarray(logits_base) - np.asarray(logits_atom_random)))),
        },
    }
    summary["auc_drop"] = {
        name: float(summary["metrics"]["base"]["auc"] - metrics["auc"])
        for name, metrics in summary["metrics"].items()
        if name != "base"
    }
    detail_path = with_suffix(out_dir / f"{args.split}_mask_faithfulness.csv", args.name_suffix)
    summary_path = with_suffix(out_dir / f"{args.split}_mask_faithfulness_summary.json", args.name_suffix)
    pd.DataFrame(rows).to_csv(detail_path, index=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {detail_path}")
    print(f"Wrote: {summary_path}")


def run_chem_mask_test(args):
    set_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(Path(args.ckpt), Path(args.meta), device)
    ds, loader = make_loader(
        meta,
        args.split,
        args.batch_size,
        args.num_workers,
        parse_dataset_index_filter(args),
    )

    labels = []
    logits_base = []
    logits_selected = []
    logits_random = []
    rows = []
    cursor = 0
    processed_batches = 0

    with torch.no_grad():
        for batch in loader:
            bd = batch_to_device(batch, device)
            batch_idx = make_batch_idx(bd["num_nodes_list"], device)
            with autocast(enabled=args.use_amp):
                base_logits, spectrum, _, _, aux = model(
                    bd["gene_ids"],
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                atom_importance = atom_importance_from_aux(
                    aux,
                    spectrum,
                    batch_idx,
                    bd["labels"].size(0),
                    args.chem_score,
                    args.chem_slot_weight,
                )
                x_selected, selected_counts, selected_score_means = atom_importance_mask(
                    bd["x"], atom_importance, bd["num_nodes_list"], "selected", args.atom_mask_frac
                )
                x_random, random_counts, random_score_means = atom_importance_mask(
                    bd["x"], atom_importance, bd["num_nodes_list"], "random", args.atom_mask_frac
                )
                selected_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_selected,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                random_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_random,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

            bs = bd["labels"].size(0)
            original_indices = ds.indices[cursor : cursor + bs]
            cursor += bs
            labels_batch = bd["labels"].detach().cpu().numpy()
            base_np = base_logits.detach().cpu().numpy()
            selected_np = selected_logits.detach().cpu().numpy()
            random_np = random_logits.detach().cpu().numpy()

            labels.extend(labels_batch.tolist())
            logits_base.extend(base_np.tolist())
            logits_selected.extend(selected_np.tolist())
            logits_random.extend(random_np.tolist())

            for i, orig_idx in enumerate(original_indices):
                rows.append(
                    {
                        "dataset_index": int(orig_idx),
                        "label": float(labels_batch[i]),
                        "base_logit": float(base_np[i]),
                        "chem_selected_logit": float(selected_np[i]),
                        "chem_random_logit": float(random_np[i]),
                        "chem_selected_abs_drop": float(abs(base_np[i] - selected_np[i])),
                        "chem_random_abs_drop": float(abs(base_np[i] - random_np[i])),
                        "selected_atom_count": int(selected_counts[i]),
                        "random_atom_count": int(random_counts[i]),
                        "selected_atom_score_mean": float(selected_score_means[i]),
                        "random_atom_score_mean": float(random_score_means[i]),
                    }
                )

            processed_batches += 1
            if args.max_batches is not None and processed_batches >= args.max_batches:
                break

    variants = {
        "base": logits_base,
        "chem_selected": logits_selected,
        "chem_random": logits_random,
    }
    summary = summarize_variant_metrics(labels, variants)
    summary.update(
        {
            "checkpoint": str(args.ckpt),
            "split": args.split,
            "chem_score": args.chem_score,
            "chem_slot_weight": args.chem_slot_weight,
            "atom_mask_frac": args.atom_mask_frac,
            "max_batches": args.max_batches,
        }
    )
    tag = f"{args.split}_chem_mask_{args.chem_score}_{args.chem_slot_weight}"
    if args.max_batches is not None:
        tag = f"{tag}_first{args.max_batches}b"
    detail_path = with_suffix(out_dir / f"{tag}.csv", args.name_suffix)
    summary_path = with_suffix(out_dir / f"{tag}_summary.json", args.name_suffix)
    pd.DataFrame(rows).to_csv(detail_path, index=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {detail_path}")
    print(f"Wrote: {summary_path}")


def run_fragment_occlusion(args):
    set_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(Path(args.ckpt), Path(args.meta), device)
    ds, loader = make_loader(
        meta,
        args.split,
        args.batch_size,
        args.num_workers,
        parse_dataset_index_filter(args),
    )

    labels = []
    logits_base = []
    logits_selected = []
    logits_random = []
    rows = []
    cursor = 0
    processed_batches = 0

    with torch.no_grad():
        for batch in loader:
            bd = batch_to_device(batch, device)
            bs = bd["labels"].size(0)
            original_indices = ds.indices[cursor : cursor + bs]
            smiles_list = [ds.data["graph_indices"][int(orig_idx)] for orig_idx in original_indices]
            cursor += bs
            batch_idx = make_batch_idx(bd["num_nodes_list"], device)

            with autocast(enabled=args.use_amp):
                base_logits, spectrum, _, _, aux = model(
                    bd["gene_ids"],
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                atom_importance = atom_importance_from_aux(
                    aux,
                    spectrum,
                    batch_idx,
                    bs,
                    args.chem_score,
                    args.chem_slot_weight,
                )
                x_selected, x_random, fragment_rows = fragment_mask_pair(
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
                selected_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_selected,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                random_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_random,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

            labels_batch = bd["labels"].detach().cpu().numpy()
            base_np = base_logits.detach().cpu().numpy()
            selected_np = selected_logits.detach().cpu().numpy()
            random_np = random_logits.detach().cpu().numpy()

            labels.extend(labels_batch.tolist())
            logits_base.extend(base_np.tolist())
            logits_selected.extend(selected_np.tolist())
            logits_random.extend(random_np.tolist())

            for i, orig_idx in enumerate(original_indices):
                row = {
                    "dataset_index": int(orig_idx),
                    "smiles": smiles_list[i],
                    "label": float(labels_batch[i]),
                    "base_logit": float(base_np[i]),
                    "fragment_selected_logit": float(selected_np[i]),
                    "fragment_random_logit": float(random_np[i]),
                    "fragment_selected_abs_drop": float(abs(base_np[i] - selected_np[i])),
                    "fragment_random_abs_drop": float(abs(base_np[i] - random_np[i])),
                }
                row.update(fragment_rows[i])
                rows.append(row)

            processed_batches += 1
            if args.max_batches is not None and processed_batches >= args.max_batches:
                break

    variants = {
        "base": logits_base,
        "fragment_selected": logits_selected,
        "fragment_random": logits_random,
    }
    summary = summarize_variant_metrics(labels, variants)
    df = pd.DataFrame(rows)
    summary.update(
        {
            "checkpoint": str(args.ckpt),
            "split": args.split,
            "chem_score": args.chem_score,
            "chem_slot_weight": args.chem_slot_weight,
            "fragment_min_size": args.fragment_min_size,
            "fragment_max_frac": args.fragment_max_frac,
            "fragment_score_agg": args.fragment_score_agg,
            "random_fragment_mode": args.random_fragment_mode,
            "max_batches": args.max_batches,
            "fragment_size_mean": float(df["selected_fragment_size"].mean()) if len(df) else 0.0,
            "candidate_fragment_count_mean": float(df["num_candidate_fragments"].mean()) if len(df) else 0.0,
        }
    )
    tag = (
        f"{args.split}_fragment_occlusion_{args.chem_score}_{args.chem_slot_weight}"
        f"_{args.fragment_score_agg}_{args.random_fragment_mode}"
    )
    if args.max_batches is not None:
        tag = f"{tag}_first{args.max_batches}b"
    detail_path = with_suffix(out_dir / f"{tag}.csv", args.name_suffix)
    summary_path = with_suffix(out_dir / f"{tag}_summary.json", args.name_suffix)
    df.to_csv(detail_path, index=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {detail_path}")
    print(f"Wrote: {summary_path}")


def run_joint_pair_mask(args):
    set_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(Path(args.ckpt), Path(args.meta), device)
    ds, loader = make_loader(
        meta,
        args.split,
        args.batch_size,
        args.num_workers,
        parse_dataset_index_filter(args),
    )

    labels = []
    logits_base = []
    logits_gene_selected = []
    logits_gene_random = []
    logits_fragment_selected = []
    logits_fragment_random = []
    logits_joint_selected = []
    logits_joint_random = []
    rows = []
    cursor = 0
    processed_batches = 0

    with torch.no_grad():
        for batch in loader:
            bd = batch_to_device(batch, device)
            bs = bd["labels"].size(0)
            original_indices = ds.indices[cursor : cursor + bs]
            smiles_list = [ds.data["graph_indices"][int(orig_idx)] for orig_idx in original_indices]
            cursor += bs
            batch_idx = make_batch_idx(bd["num_nodes_list"], device)

            with autocast(enabled=args.use_amp):
                base_logits, spectrum, _, _, aux = model(
                    bd["gene_ids"],
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

                starts, ends, slot_idx, prop_rank, selected_w, gene_selected_logits, gene_causal_score = (
                    select_gene_window_and_logits(model, bd, base_logits, aux, args)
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
                    gene_random,
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                fragment_selected_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_fragment_selected,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                fragment_random_logits, _, _, _, _ = model(
                    bd["gene_ids"],
                    x_fragment_random,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

                joint_selected_logits, _, _, _, _ = model(
                    gene_selected,
                    x_fragment_selected,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                joint_random_logits, _, _, _, _ = model(
                    gene_random,
                    x_fragment_random,
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

            labels_batch = bd["labels"].detach().cpu().numpy()
            base_np = base_logits.detach().cpu().numpy()
            gs_np = gene_selected_logits.detach().cpu().numpy()
            gr_np = gene_random_logits.detach().cpu().numpy()
            fs_np = fragment_selected_logits.detach().cpu().numpy()
            fr_np = fragment_random_logits.detach().cpu().numpy()
            js_np = joint_selected_logits.detach().cpu().numpy()
            jr_np = joint_random_logits.detach().cpu().numpy()

            labels.extend(labels_batch.tolist())
            logits_base.extend(base_np.tolist())
            logits_gene_selected.extend(gs_np.tolist())
            logits_gene_random.extend(gr_np.tolist())
            logits_fragment_selected.extend(fs_np.tolist())
            logits_fragment_random.extend(fr_np.tolist())
            logits_joint_selected.extend(js_np.tolist())
            logits_joint_random.extend(jr_np.tolist())

            starts_cpu = starts.detach().cpu().numpy()
            ends_cpu = ends.detach().cpu().numpy()
            rand_starts_cpu = rand_starts.detach().cpu().numpy()
            rand_ends_cpu = rand_ends.detach().cpu().numpy()
            selected_w_cpu = selected_w.detach().cpu().numpy()
            slot_idx_cpu = slot_idx.detach().cpu().numpy()
            prop_rank_cpu = prop_rank.detach().cpu().numpy()
            gene_causal_score_cpu = gene_causal_score.detach().cpu().numpy()
            for i, orig_idx in enumerate(original_indices):
                row = {
                    "dataset_index": int(orig_idx),
                    "smiles": smiles_list[i],
                    "label": float(labels_batch[i]),
                    "base_logit": float(base_np[i]),
                    "gene_selected_logit": float(gs_np[i]),
                    "gene_random_logit": float(gr_np[i]),
                    "fragment_selected_logit": float(fs_np[i]),
                    "fragment_random_logit": float(fr_np[i]),
                    "joint_selected_logit": float(js_np[i]),
                    "joint_random_logit": float(jr_np[i]),
                    "gene_selected_abs_drop": float(abs(base_np[i] - gs_np[i])),
                    "gene_random_abs_drop": float(abs(base_np[i] - gr_np[i])),
                    "fragment_selected_abs_drop": float(abs(base_np[i] - fs_np[i])),
                    "fragment_random_abs_drop": float(abs(base_np[i] - fr_np[i])),
                    "joint_selected_abs_drop": float(abs(base_np[i] - js_np[i])),
                    "joint_random_abs_drop": float(abs(base_np[i] - jr_np[i])),
                    "joint_vs_additive_abs_drop": float(
                        abs(base_np[i] - js_np[i])
                        - abs(base_np[i] - gs_np[i])
                        - abs(base_np[i] - fs_np[i])
                    ),
                    "selected_gene_start": int(starts_cpu[i]),
                    "selected_gene_end": int(ends_cpu[i]),
                    "random_gene_start": int(rand_starts_cpu[i]),
                    "random_gene_end": int(rand_ends_cpu[i]),
                    "selected_gene_weight": float(selected_w_cpu[i]),
                    "selected_gene_slot": int(slot_idx_cpu[i]),
                    "selected_gene_rank": int(prop_rank_cpu[i]),
                    "selected_gene_causal_score": float(gene_causal_score_cpu[i]),
                    "gene_selection": args.gene_selection,
                    "gene_causal_score_mode": args.gene_causal_score,
                    "gene_min_weight": float(args.gene_min_weight),
                }
                row.update(fragment_rows[i])
                rows.append(row)

            processed_batches += 1
            if args.max_batches is not None and processed_batches >= args.max_batches:
                break

    variants = {
        "base": logits_base,
        "gene_selected": logits_gene_selected,
        "gene_random": logits_gene_random,
        "fragment_selected": logits_fragment_selected,
        "fragment_random": logits_fragment_random,
        "joint_selected": logits_joint_selected,
        "joint_random": logits_joint_random,
    }
    summary = summarize_variant_metrics(labels, variants)
    df = pd.DataFrame(rows)
    if len(df):
        summary["margin"] = {
            "gene_selected_minus_random_abs_drop": float(
                (df["gene_selected_abs_drop"] - df["gene_random_abs_drop"]).mean()
            ),
            "fragment_selected_minus_random_abs_drop": float(
                (df["fragment_selected_abs_drop"] - df["fragment_random_abs_drop"]).mean()
            ),
            "joint_selected_minus_random_abs_drop": float(
                (df["joint_selected_abs_drop"] - df["joint_random_abs_drop"]).mean()
            ),
            "joint_selected_gt_random_frac": float(
                (df["joint_selected_abs_drop"] > df["joint_random_abs_drop"]).mean()
            ),
            "joint_selected_gt_gene_selected_frac": float(
                (df["joint_selected_abs_drop"] > df["gene_selected_abs_drop"]).mean()
            ),
            "joint_selected_gt_fragment_selected_frac": float(
                (df["joint_selected_abs_drop"] > df["fragment_selected_abs_drop"]).mean()
            ),
            "joint_vs_additive_abs_drop_mean": float(df["joint_vs_additive_abs_drop"].mean()),
        }
    summary.update(
        {
            "checkpoint": str(args.ckpt),
            "split": args.split,
            "chem_score": args.chem_score,
            "chem_slot_weight": args.chem_slot_weight,
            "fragment_min_size": args.fragment_min_size,
            "fragment_max_frac": args.fragment_max_frac,
            "fragment_score_agg": args.fragment_score_agg,
            "random_fragment_mode": args.random_fragment_mode,
            "gene_selection": args.gene_selection,
            "gene_causal_score": args.gene_causal_score,
            "gene_min_weight": args.gene_min_weight,
            "max_batches": args.max_batches,
            "note": "joint_selected masks the model-selected gene block and selected chemical fragment together; joint_random masks matched random gene window and matched random fragment together.",
        }
    )
    tag = (
        f"{args.split}_joint_pair_mask_{args.chem_score}_{args.chem_slot_weight}"
        f"_{args.fragment_score_agg}_{args.random_fragment_mode}"
    )
    if args.max_batches is not None:
        tag = f"{tag}_first{args.max_batches}b"
    detail_path = with_suffix(out_dir / f"{tag}.csv", args.name_suffix)
    summary_path = with_suffix(out_dir / f"{tag}_summary.json", args.name_suffix)
    df.to_csv(detail_path, index=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Wrote: {detail_path}")
    print(f"Wrote: {summary_path}")


def add_common_args(parser):
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--meta", type=str, default=str(DEFAULT_META))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--name_suffix", type=str, default="")
    parser.add_argument(
        "--include_dataset_indices",
        type=str,
        default="",
        help="Optional comma-separated original model dataset_index values to evaluate.",
    )
    parser.add_argument(
        "--include_dataset_indices_file",
        type=str,
        default="",
        help="Optional file containing one dataset_index per line.",
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_export = sub.add_parser("export")
    add_common_args(p_export)

    p_mask = sub.add_parser("mask-test")
    add_common_args(p_mask)
    p_mask.add_argument("--atom_mask_frac", type=float, default=0.15)
    p_mask.add_argument(
        "--gene_selection",
        type=str,
        default="causal_drop",
        choices=["causal_drop", "router_weight"],
    )
    p_mask.add_argument(
        "--gene_causal_score",
        type=str,
        default="abs_drop",
        choices=["abs_drop", "signed_drop"],
    )
    p_mask.add_argument("--gene_min_weight", type=float, default=0.0)

    p_chem = sub.add_parser("chem-mask-test")
    add_common_args(p_chem)
    p_chem.add_argument("--atom_mask_frac", type=float, default=0.15)
    p_chem.add_argument(
        "--chem_score",
        type=str,
        default="normalized_attention",
        choices=["normalized_attention", "raw_max"],
    )
    p_chem.add_argument(
        "--chem_slot_weight",
        type=str,
        default="spectrum_abs",
        choices=["spectrum_abs", "proposal_conf", "spectrum_x_proposal", "uniform"],
    )

    p_frag = sub.add_parser("fragment-occlusion")
    add_common_args(p_frag)
    p_frag.add_argument(
        "--chem_score",
        type=str,
        default="normalized_attention",
        choices=["normalized_attention", "raw_max"],
    )
    p_frag.add_argument(
        "--chem_slot_weight",
        type=str,
        default="spectrum_abs",
        choices=["spectrum_abs", "proposal_conf", "spectrum_x_proposal", "uniform"],
    )
    p_frag.add_argument("--fragment_min_size", type=int, default=2)
    p_frag.add_argument("--fragment_max_frac", type=float, default=0.6)
    p_frag.add_argument(
        "--fragment_score_agg",
        type=str,
        default="sum",
        choices=["sum", "mean", "mean_sqrt_size"],
    )
    p_frag.add_argument(
        "--random_fragment_mode",
        type=str,
        default="candidate_matched",
        choices=["candidate_matched", "atom_matched"],
    )

    p_joint = sub.add_parser("joint-pair-mask")
    add_common_args(p_joint)
    p_joint.add_argument(
        "--chem_score",
        type=str,
        default="normalized_attention",
        choices=["normalized_attention", "raw_max"],
    )
    p_joint.add_argument(
        "--chem_slot_weight",
        type=str,
        default="spectrum_abs",
        choices=["spectrum_abs", "proposal_conf", "spectrum_x_proposal", "uniform"],
    )
    p_joint.add_argument("--fragment_min_size", type=int, default=2)
    p_joint.add_argument("--fragment_max_frac", type=float, default=0.6)
    p_joint.add_argument(
        "--fragment_score_agg",
        type=str,
        default="mean_sqrt_size",
        choices=["sum", "mean", "mean_sqrt_size"],
    )
    p_joint.add_argument(
        "--random_fragment_mode",
        type=str,
        default="candidate_matched",
        choices=["candidate_matched", "atom_matched"],
    )
    p_joint.add_argument(
        "--gene_selection",
        type=str,
        default="causal_drop",
        choices=["causal_drop", "router_weight"],
    )
    p_joint.add_argument(
        "--gene_causal_score",
        type=str,
        default="abs_drop",
        choices=["abs_drop", "signed_drop"],
    )
    p_joint.add_argument("--gene_min_weight", type=float, default=0.0)

    args = parser.parse_args()
    if args.cmd == "export":
        run_export(args)
    elif args.cmd == "mask-test":
        run_mask_test(args)
    elif args.cmd == "chem-mask-test":
        run_chem_mask_test(args)
    elif args.cmd == "fragment-occlusion":
        run_fragment_occlusion(args)
    elif args.cmd == "joint-pair-mask":
        run_joint_pair_mask(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
