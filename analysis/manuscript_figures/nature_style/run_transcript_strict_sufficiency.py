#!/usr/bin/env python3
"""Transcript-control sensitivity rerun.

This sidecar script reuses the final model evaluator and existing
``val_mask_faithfulness.csv`` selected transcript windows. It adds:

1. overlap-excluded same-length random transcript masking;
2. keep-selected-only transcript input;
3. keep-random-only transcript input.

The first item is a stricter necessity-control sensitivity analysis. The keep
variants are sufficiency sensitivities and should be interpreted as severe
input-restriction tests, not as a replacement for Figure 4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.cuda.amp import autocast


ROOT = Path(__file__).resolve().parents[1]
PIPELINE6_SCRIPTS = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/scripts")
if str(PIPELINE6_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PIPELINE6_SCRIPTS))

import main_model_eval as m  # noqa: E402


DEFAULT_RESULTS = Path("/home/data/jiangyun/cgi_data_pipeline6/results_direct_legacy")
DEFAULT_MASK_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/cv5_explain")
DEFAULT_OUT_ROOT = ROOT / "transcript_control_sensitivity"


def stable_int(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:12], 16)


def overlap_len(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def choose_from_ranges(ranges: list[tuple[int, int]], key: str) -> int:
    counts = [hi - lo + 1 for lo, hi in ranges if hi >= lo]
    total = sum(counts)
    if total <= 0:
        raise ValueError("empty range")
    idx = stable_int(key) % total
    for lo, hi in ranges:
        if hi < lo:
            continue
        count = hi - lo + 1
        if idx < count:
            return lo + idx
        idx -= count
    return ranges[-1][0]


def choose_overlap_excluded_start(
    dataset_index: int,
    valid_len: int,
    selected_start: int,
    selected_end: int,
) -> tuple[int, str, float]:
    width = max(1, selected_end - selected_start)
    width = min(width, max(valid_len, 1))
    max_start = max(valid_len - width, 0)
    selected_start = max(0, min(selected_start, max_start))
    selected_end = min(max(selected_end, selected_start + 1), valid_len)
    key = f"{dataset_index}|{valid_len}|{selected_start}|{selected_end}|strict"

    left_hi = min(max_start, selected_start - width)
    right_lo = max(0, selected_end)
    ranges = []
    if left_hi >= 0:
        ranges.append((0, left_hi))
    if right_lo <= max_start:
        ranges.append((right_lo, max_start))
    if ranges:
        return choose_from_ranges(ranges, key), "nonoverlap", 0.0

    candidates = sorted(
        {
            0,
            max_start,
            max(0, min(max_start, selected_start - width)),
            max(0, min(max_start, selected_end)),
        }
    )
    best = min(
        candidates,
        key=lambda s: (
            overlap_len(s, s + width, selected_start, selected_end) / max(width, 1),
            stable_int(f"{key}|{s}") % 1000000,
        ),
    )
    frac = overlap_len(best, best + width, selected_start, selected_end) / max(width, 1)
    return int(best), "minoverlap_fallback", float(frac)


def mask_outside_windows(gene_ids: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(gene_ids)
    for i in range(gene_ids.size(0)):
        valid_len = int(gene_ids[i].ne(0).sum().item())
        if valid_len <= 0:
            continue
        s = int(min(starts[i].item(), valid_len - 1))
        e = int(min(max(ends[i].item(), s + 1), valid_len))
        out[i, s:e] = gene_ids[i, s:e]
    return out


def metrics(labels: list[float], logits: list[float]) -> dict[str, float]:
    return m.metrics_from_logits(labels, logits)


def direction_agreement(base: np.ndarray, other: np.ndarray) -> float:
    return float(((base >= 0) == (other >= 0)).mean())


def summarize(labels: list[float], variants: dict[str, list[float]]) -> dict[str, object]:
    base = np.asarray(variants["base"], dtype=float)
    out = {
        "metrics": {name: metrics(labels, vals) for name, vals in variants.items()},
        "mean_abs_logit_drop": {},
        "direction_agreement_with_base": {},
    }
    for name, vals in variants.items():
        vals_np = np.asarray(vals, dtype=float)
        if name != "base":
            out["mean_abs_logit_drop"][name] = float(np.abs(base - vals_np).mean())
            out["direction_agreement_with_base"][name] = direction_agreement(base, vals_np)
    return out


def ckpt_for(cell: str, fold: int, results_root: Path) -> Path:
    return results_root / cell / f"direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"


def run_one(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    m.set_seed(args.seed)

    cell = args.cell
    fold = int(args.fold)
    ckpt = Path(args.ckpt) if args.ckpt else ckpt_for(cell, fold, Path(args.results_root))
    meta = Path(args.meta) if args.meta else Path(str(ckpt) + ".meta.json")
    mask_csv = (
        Path(args.mask_csv)
        if args.mask_csv
        else Path(args.mask_root) / cell / f"fold{fold}" / "outputs" / "val_mask_faithfulness.csv"
    )
    out_dir = Path(args.out_root) / cell / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(mask_csv)
    source = source.set_index("dataset_index", drop=False)
    include_indices = set(int(v) for v in source.index)

    device = torch.device(args.device)
    model, model_meta = m.load_model(ckpt, meta, device)
    ds, loader = m.make_loader(model_meta, args.split, args.batch_size, args.num_workers, include_indices)

    labels: list[float] = []
    variants: dict[str, list[float]] = {
        "base": [],
        "gene_selected_masked": [],
        "gene_original_random_masked": [],
        "gene_overlap_excluded_random_masked": [],
        "keep_selected_only": [],
        "keep_overlap_excluded_random_only": [],
    }
    rows = []
    cursor = 0
    processed_batches = 0

    with torch.no_grad():
        for batch in loader:
            bd = m.batch_to_device(batch, device)
            bs = bd["labels"].size(0)
            original_indices = [int(v) for v in ds.indices[cursor : cursor + bs]]
            cursor += bs

            starts = []
            ends = []
            strict_starts = []
            strict_ends = []
            strict_paths = []
            strict_overlap_fracs = []
            original_overlap_fracs = []
            for i, dataset_index in enumerate(original_indices):
                row = source.loc[dataset_index]
                s = int(row["selected_gene_start"])
                e = int(row["selected_gene_end"])
                valid_len = int(bd["gene_ids"][i].ne(0).sum().item())
                strict_s, strict_path, strict_frac = choose_overlap_excluded_start(dataset_index, valid_len, s, e)
                width = max(1, min(e - s, valid_len))
                strict_e = min(strict_s + width, valid_len)
                starts.append(s)
                ends.append(e)
                strict_starts.append(strict_s)
                strict_ends.append(strict_e)
                strict_paths.append(strict_path)
                strict_overlap_fracs.append(strict_frac)
                original_overlap = overlap_len(
                    s,
                    e,
                    int(row["random_gene_start"]),
                    int(row["random_gene_end"]),
                ) / max(e - s, 1)
                original_overlap_fracs.append(float(original_overlap))

            starts_t = torch.tensor(starts, device=device, dtype=torch.long)
            ends_t = torch.tensor(ends, device=device, dtype=torch.long)
            strict_starts_t = torch.tensor(strict_starts, device=device, dtype=torch.long)
            strict_ends_t = torch.tensor(strict_ends, device=device, dtype=torch.long)

            gene_strict_random = m.mask_gene_windows(bd["gene_ids"], strict_starts_t, strict_ends_t)
            keep_selected = mask_outside_windows(bd["gene_ids"], starts_t, ends_t)
            keep_strict_random = mask_outside_windows(bd["gene_ids"], strict_starts_t, strict_ends_t)

            with autocast(enabled=args.use_amp):
                strict_random_logits, _, _, _, _ = model(
                    gene_strict_random,
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                keep_selected_logits, _, _, _, _ = model(
                    keep_selected,
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )
                keep_strict_random_logits, _, _, _, _ = model(
                    keep_strict_random,
                    bd["x"],
                    bd["edge_index"],
                    bd["edge_attr"],
                    bd["num_nodes_list"],
                )

            labels_batch = bd["labels"].detach().cpu().numpy().astype(float)
            strict_np = strict_random_logits.detach().cpu().numpy().astype(float)
            keep_sel_np = keep_selected_logits.detach().cpu().numpy().astype(float)
            keep_rand_np = keep_strict_random_logits.detach().cpu().numpy().astype(float)

            labels.extend(labels_batch.tolist())
            for i, dataset_index in enumerate(original_indices):
                row = source.loc[dataset_index]
                base = float(row["base_logit"])
                selected = float(row["gene_selected_logit"])
                original_random = float(row["gene_random_logit"])
                variants["base"].append(base)
                variants["gene_selected_masked"].append(selected)
                variants["gene_original_random_masked"].append(original_random)
                variants["gene_overlap_excluded_random_masked"].append(float(strict_np[i]))
                variants["keep_selected_only"].append(float(keep_sel_np[i]))
                variants["keep_overlap_excluded_random_only"].append(float(keep_rand_np[i]))
                rows.append(
                    {
                        "cell": cell,
                        "fold": fold,
                        "dataset_index": dataset_index,
                        "label": float(labels_batch[i]),
                        "base_logit": base,
                        "gene_selected_logit": selected,
                        "gene_original_random_logit": original_random,
                        "gene_overlap_excluded_random_logit": float(strict_np[i]),
                        "keep_selected_only_logit": float(keep_sel_np[i]),
                        "keep_overlap_excluded_random_only_logit": float(keep_rand_np[i]),
                        "gene_selected_abs_drop": abs(base - selected),
                        "gene_original_random_abs_drop": abs(base - original_random),
                        "gene_overlap_excluded_random_abs_drop": abs(base - float(strict_np[i])),
                        "keep_selected_abs_shift": abs(base - float(keep_sel_np[i])),
                        "keep_overlap_excluded_random_abs_shift": abs(base - float(keep_rand_np[i])),
                        "selected_gene_start": starts[i],
                        "selected_gene_end": ends[i],
                        "original_random_gene_start": int(row["random_gene_start"]),
                        "original_random_gene_end": int(row["random_gene_end"]),
                        "overlap_excluded_random_gene_start": strict_starts[i],
                        "overlap_excluded_random_gene_end": strict_ends[i],
                        "original_random_overlap_frac": original_overlap_fracs[i],
                        "strict_random_overlap_frac": strict_overlap_fracs[i],
                        "strict_random_path": strict_paths[i],
                    }
                )

            processed_batches += 1
            if args.max_batches is not None and processed_batches >= args.max_batches:
                break

    summary = summarize(labels, variants)
    summary.update(
        {
            "cell": cell,
            "fold": fold,
            "checkpoint": str(ckpt),
            "mask_csv": str(mask_csv),
            "split": args.split,
            "n_events": len(labels),
            "strict_random_path_counts": pd.Series([r["strict_random_path"] for r in rows]).value_counts().to_dict(),
            "original_random_overlap_gt50_frac": float(np.mean([r["original_random_overlap_frac"] > 0.5 for r in rows])),
            "strict_random_overlap_gt50_frac": float(np.mean([r["strict_random_overlap_frac"] > 0.5 for r in rows])),
            "max_batches": args.max_batches,
        }
    )
    detail_path = out_dir / "val_transcript_strict_sufficiency.csv"
    summary_path = out_dir / "val_transcript_strict_sufficiency_summary.json"
    pd.DataFrame(rows).to_csv(detail_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)[:5000])
    print(detail_path)
    print(summary_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, choices=["A375", "A549", "HT29", "MCF7"])
    parser.add_argument("--fold", required=True, type=int, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--meta", default="")
    parser.add_argument("--results_root", default=str(DEFAULT_RESULTS))
    parser.add_argument("--mask_root", default=str(DEFAULT_MASK_ROOT))
    parser.add_argument("--mask_csv", default="")
    parser.add_argument("--out_root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--max_batches", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_one(args)


if __name__ == "__main__":
    main()
