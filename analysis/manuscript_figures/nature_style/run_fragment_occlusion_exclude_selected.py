#!/usr/bin/env python3
"""Run fragment occlusion with a random control that excludes the selected fragment.

This is a sidecar wrapper around the pipeline6 evaluator. It keeps the original
model and selected-fragment logic unchanged, but changes the matched-random
selection so that the random fragment is not allowed to equal the selected one
when any alternative candidate exists.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PIPELINE6_SCRIPTS = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01/scripts")
if str(PIPELINE6_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PIPELINE6_SCRIPTS))

import main_model_eval as m  # noqa: E402


DEFAULT_OUT = ROOT / "fragment_random_control_sensitivity" / "exclude_selected"


def choose_random_fragment_excluding_selected(num_atoms, fragments, target_size, selected_frag, rng, mode: str):
    if mode != "candidate_matched_exclude_selected":
        frag = m.choose_random_fragment(num_atoms, fragments, target_size, rng, mode)
        return frag, "original_mode"

    pool = [frag for frag in fragments if frag != selected_frag]
    if pool:
        same = [frag for frag in pool if len(frag) == target_size]
        if same:
            return tuple(same[int(rng.integers(0, len(same)))]), "same_size_exclude_selected"
        close = sorted(pool, key=lambda frag: (abs(len(frag) - target_size), len(frag)))
        if close:
            return tuple(close[int(rng.integers(0, min(len(close), 8)))]), "closest_size_exclude_selected"

    if target_size >= num_atoms:
        frag = tuple(range(num_atoms))
        return frag, "full_length_fallback"

    for _ in range(64):
        idx = rng.choice(np.arange(num_atoms), size=target_size, replace=False)
        frag = tuple(sorted(int(x) for x in idx))
        if frag != selected_frag:
            return frag, "atom_fallback_exclude_selected"
    return frag, "atom_fallback_retry_exhausted"


def fragment_mask_pair_exclude_selected(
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
        fragments = m.candidate_fragments_for_smiles(smiles, n, min_size=min_size, max_frac=frac_max)
        scores = atom_importance_cpu[offset : offset + n]
        selected_frag, selected_score = m.choose_selected_fragment(scores, fragments, score_agg)
        random_frag, random_path = choose_random_fragment_excluding_selected(
            n,
            fragments,
            len(selected_frag),
            selected_frag,
            rng,
            random_mode,
        )
        selected_idx = m.torch.tensor(selected_frag, device=x.device, dtype=m.torch.long) + offset
        random_idx = m.torch.tensor(random_frag, device=x.device, dtype=m.torch.long) + offset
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
                "random_fragment_mode_effective": str(random_mode),
                "random_fragment_equals_selected": bool(tuple(random_frag) == tuple(selected_frag)),
                "random_fragment_path": str(random_path),
            }
        )
        offset += n
    return selected_x, random_x, rows


def build_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(m.DEFAULT_CKPT))
    parser.add_argument("--meta", type=str, default=str(m.DEFAULT_META))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--name_suffix", type=str, default="")
    parser.add_argument("--include_dataset_indices", type=str, default="")
    parser.add_argument("--include_dataset_indices_file", type=str, default="")
    parser.add_argument("--chem_score", type=str, default="normalized_attention")
    parser.add_argument("--chem_slot_weight", type=str, default="spectrum_abs")
    parser.add_argument("--fragment_min_size", type=int, default=2)
    parser.add_argument("--fragment_max_frac", type=float, default=0.35)
    parser.add_argument("--fragment_score_agg", type=str, default="mean_sqrt_size")
    parser.add_argument("--random_fragment_mode", type=str, default="candidate_matched_exclude_selected")
    args = parser.parse_args(argv)
    return args


def main(argv: list[str] | None = None) -> None:
    args = build_args(argv or sys.argv[1:])
    m.fragment_mask_pair = fragment_mask_pair_exclude_selected
    m.set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    m.run_fragment_occlusion(args)


if __name__ == "__main__":
    main()
