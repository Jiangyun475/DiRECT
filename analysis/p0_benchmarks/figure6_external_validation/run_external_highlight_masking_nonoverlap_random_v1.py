#!/usr/bin/env python3
"""Robust non-overlap random-control masking audit for Figure 6 cases.

This reruns masking for explanation-first Figure 6 candidates with repeated
matched random controls. Random transcript windows and random chemical
fragments are constrained to avoid the model-selected regions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    candidate_fragments_for_smiles,
    choose_selected_fragment,
    load_model,
    make_batch_idx,
    mask_gene_windows,
    select_gene_window_and_logits,
)
from run_environmental_direct_inference import ExternalCandidateDataset, find_checkpoints  # noqa: E402
from train_operator_moe import collate_fn, set_seed  # noqa: E402


OUT = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation"
DEFAULT_PANEL = OUT / "figure6_external_explainability_first_v2_panel.csv"
PREFIX = "figure6_external_explainability_nonoverlap_random_v1"

SOURCE_INPUTS = {
    "exact_de_gse235681_a549_bpde": OUT / "figure6_external_de_gse235681_a549_bpde_masking_input.csv",
    "exact_de_gse26917_mcf7_bap": OUT / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_masking_input.csv",
    "ctd_exact_cell_A375": OUT / "figure6_full_ctd_exact_cellline_fullpmid_masking_input_A375.csv",
    "ctd_exact_cell_A549": OUT / "figure6_full_ctd_exact_cellline_fullpmid_masking_input_A549.csv",
    "ctd_exact_cell_HT29": OUT / "figure6_full_ctd_exact_cellline_fullpmid_masking_input_HT29.csv",
    "ctd_exact_cell_MCF7": OUT / "figure6_full_ctd_exact_cellline_fullpmid_masking_input_MCF7.csv",
    "ctd_highconf_exact_cell": OUT / "figure6_full_ctd_exact_cellline_highconf_masking_input.csv",
    "full_ctd_strong_top40": OUT / "figure6_full_ctd_strong_case_masking_input_top40.csv",
    "v3_external_new": OUT / "figure6_environmental_highlight_events_v3_external_new.csv",
}

ALL_CELLS = ["A375", "A549", "HT29", "MCF7"]


def clean_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    try:
        f = float(text)
        if np.isfinite(f) and f.is_integer():
            return str(int(f))
    except Exception:
        pass
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def interval_overlap(s1: int, e1: int, s2: int, e2: int) -> int:
    return max(0, min(e1, e2) - max(s1, s2))


def interval_overlap_frac(s1: int, e1: int, s2: int, e2: int) -> float:
    width = max(1, e1 - s1)
    return interval_overlap(s1, e1, s2, e2) / width


def jaccard(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def random_windows_nonoverlap(
    gene_ids: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    rng: np.random.Generator,
    max_overlap_frac: float,
    max_attempts: int,
) -> tuple[torch.Tensor, torch.Tensor, list[float], list[bool]]:
    rand_starts = starts.clone()
    rand_ends = ends.clone()
    overlaps: list[float] = []
    limited: list[bool] = []
    for i in range(gene_ids.size(0)):
        valid_len = int(gene_ids[i].ne(0).sum().item())
        sel_s = int(starts[i].item())
        sel_e = int(ends[i].item())
        width = int(max(1, sel_e - sel_s))
        width = min(width, max(valid_len, 1))
        max_start = max(valid_len - width, 0)
        if max_start <= 0:
            rand_starts[i] = 0
            rand_ends[i] = min(width, valid_len)
            overlaps.append(interval_overlap_frac(sel_s, sel_e, 0, min(width, valid_len)))
            limited.append(True)
            continue

        chosen = None
        chosen_overlap = None
        for _ in range(max_attempts):
            s = int(rng.integers(0, max_start + 1))
            e = min(s + width, valid_len)
            ov = interval_overlap_frac(sel_s, sel_e, s, e)
            if ov <= max_overlap_frac:
                chosen = (s, e)
                chosen_overlap = ov
                break
        if chosen is None:
            starts_all = np.arange(0, max_start + 1)
            ovs = np.array([interval_overlap_frac(sel_s, sel_e, int(s), int(s + width)) for s in starts_all])
            best = int(np.argmin(ovs))
            s = int(starts_all[best])
            chosen = (s, min(s + width, valid_len))
            chosen_overlap = float(ovs[best])
            limited.append(chosen_overlap > max_overlap_frac)
        else:
            limited.append(False)
        rand_starts[i] = int(chosen[0])
        rand_ends[i] = int(chosen[1])
        overlaps.append(float(chosen_overlap))
    return rand_starts, rand_ends, overlaps, limited


def mask_fragments(x: torch.Tensor, fragments: list[tuple[int, ...]], num_nodes_list: list[int]) -> torch.Tensor:
    out = x.clone()
    offset = 0
    for frag, n in zip(fragments, num_nodes_list):
        if frag:
            idx = torch.tensor(list(frag), device=x.device, dtype=torch.long) + offset
            out[idx] = 0
        offset += int(n)
    return out


def choose_random_fragment_nonoverlap(
    num_atoms: int,
    fragments: list[tuple[int, ...]],
    selected_frag: tuple[int, ...],
    rng: np.random.Generator,
    max_jaccard: float,
    max_attempts: int,
) -> tuple[tuple[int, ...], float, bool, str]:
    target_size = len(selected_frag)
    same = [tuple(f) for f in fragments if len(f) == target_size and tuple(f) != tuple(selected_frag)]
    eligible = [f for f in same if jaccard(selected_frag, f) <= max_jaccard]
    if eligible:
        pick = eligible[int(rng.integers(0, len(eligible)))]
        return pick, jaccard(selected_frag, pick), False, "same_size_nonoverlap"

    close = [
        tuple(f)
        for f in sorted(fragments, key=lambda z: (abs(len(z) - target_size), len(z), z))
        if tuple(f) != tuple(selected_frag) and jaccard(selected_frag, tuple(f)) <= max_jaccard
    ]
    if close:
        n_pick = min(len(close), max(1, max_attempts))
        pick = close[int(rng.integers(0, n_pick))]
        return pick, jaccard(selected_frag, pick), True, "size_relaxed_nonoverlap"

    fallback = [tuple(f) for f in fragments if tuple(f) != tuple(selected_frag)]
    if fallback:
        fallback = sorted(fallback, key=lambda f: (jaccard(selected_frag, f), abs(len(f) - target_size), len(f)))
        pick = fallback[0]
        return pick, jaccard(selected_frag, pick), True, "limited_min_overlap"

    return tuple(selected_frag), 1.0, True, "no_alternative_fragment"


def selected_fragments_for_batch(
    x: torch.Tensor,
    atom_importance: torch.Tensor,
    smiles_list: list[str],
    num_nodes_list: list[int],
    fragment_max_frac: float,
    fragment_min_size: int,
    fragment_score_agg: str,
) -> tuple[list[tuple[int, ...]], list[float], list[int]]:
    out = []
    scores_out = []
    n_candidates = []
    offset = 0
    atom_importance_cpu = atom_importance.detach().float().cpu()
    for smiles, n in zip(smiles_list, num_nodes_list):
        n = int(n)
        fragments = candidate_fragments_for_smiles(
            str(smiles),
            n,
            min_size=fragment_min_size,
            max_frac=fragment_max_frac,
        )
        scores = atom_importance_cpu[offset : offset + n]
        frag, score = choose_selected_fragment(scores, fragments, fragment_score_agg)
        out.append(tuple(int(v) for v in frag))
        scores_out.append(float(score))
        n_candidates.append(int(len(fragments)))
        offset += n
    return out, scores_out, n_candidates


def random_fragments_for_batch(
    smiles_list: list[str],
    num_nodes_list: list[int],
    selected_fragments: list[tuple[int, ...]],
    rng: np.random.Generator,
    fragment_max_frac: float,
    fragment_min_size: int,
    max_jaccard: float,
    max_attempts: int,
) -> tuple[list[tuple[int, ...]], list[float], list[bool], list[str]]:
    out = []
    jaccards = []
    limited = []
    statuses = []
    for smiles, n, selected in zip(smiles_list, num_nodes_list, selected_fragments):
        fragments = candidate_fragments_for_smiles(
            str(smiles),
            int(n),
            min_size=fragment_min_size,
            max_frac=fragment_max_frac,
        )
        frag, jac, lim, status = choose_random_fragment_nonoverlap(
            int(n),
            fragments,
            tuple(selected),
            rng,
            max_jaccard=max_jaccard,
            max_attempts=max_attempts,
        )
        out.append(frag)
        jaccards.append(float(jac))
        limited.append(bool(lim))
        statuses.append(status)
    return out, jaccards, limited, statuses


def target_cells_for_row(row: pd.Series) -> list[str]:
    source = str(row.get("source_id", ""))
    cell = str(row.get("cell", ""))
    if source == "exact_de_gse235681_a549_bpde":
        return ["A549"]
    if source == "exact_de_gse26917_mcf7_bap":
        return ["MCF7"]
    if source.startswith("ctd_exact_cell_"):
        suffix = source.rsplit("_", 1)[-1]
        if suffix in ALL_CELLS:
            return [suffix]
    if cell in ALL_CELLS:
        return [cell]
    return list(ALL_CELLS)


def load_source_sequences() -> pd.DataFrame:
    frames = []
    for source_id, path in SOURCE_INPUTS.items():
        if not path.exists():
            continue
        df = pd.read_csv(path, low_memory=False)
        if "gene_sequence" not in df.columns:
            continue
        df = df.copy()
        df["source_id"] = source_id
        frames.append(df)
    # The dual-screen file has no sequence column, so recover from full CTD candidates.
    full = OUT / "figure6_full_ctd_direct_predictable_candidates.csv"
    if full.exists():
        df = pd.read_csv(full, low_memory=False)
        df["source_id"] = "dual_screen_matched_conf075_cons090"
        frames.append(df)
        df2 = df.copy()
        df2["source_id"] = "dual_screen_matched_conf075_cons090_ckpt3"
        frames.append(df2)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    out["event_id_key"] = out["event_id"].map(clean_id) if "event_id" in out.columns else ""
    out["GeneID_std_key"] = out["GeneID_std"].map(clean_id)
    keep = [
        "source_id",
        "event_id_key",
        "ChemicalName",
        "GeneSymbol",
        "GeneID_std_key",
        "external_direction",
        "gene_sequence",
        "smiles",
        "standard_inchikey",
    ]
    return out[[c for c in keep if c in out.columns]].drop_duplicates()


def build_candidate_table(args: argparse.Namespace) -> pd.DataFrame:
    panel = pd.read_csv(args.panel, low_memory=False)
    use_values = [x.strip() for x in args.figure6_use.split(",") if x.strip()]
    panel = panel[panel["figure6_use"].isin(use_values)].copy().reset_index(drop=True)
    if args.max_events:
        panel = panel.head(args.max_events).copy()
    panel["event_id_key"] = panel["event_id"].map(clean_id)
    panel["GeneID_std_key"] = panel["GeneID_std"].map(clean_id)
    seq = load_source_sequences()
    merged = panel.merge(
        seq,
        on=["source_id", "event_id_key"],
        how="left",
        suffixes=("", "_seq"),
    )
    missing = merged["gene_sequence"].isna() if "gene_sequence" in merged.columns else pd.Series(True, index=merged.index)
    if missing.any() and not seq.empty:
        fallback = panel.loc[missing].merge(
            seq.drop(columns=["event_id_key"]).drop_duplicates(
                ["source_id", "ChemicalName", "GeneID_std_key", "external_direction"]
            ),
            on=["source_id", "ChemicalName", "GeneID_std_key", "external_direction"],
            how="left",
            suffixes=("", "_seq"),
        )
        for col in ["gene_sequence", "smiles", "standard_inchikey"]:
            if col in fallback.columns:
                merged.loc[missing, col] = fallback[col].values
            seq_col = f"{col}_seq"
            if seq_col in fallback.columns:
                merged.loc[missing, col] = merged.loc[missing, col].where(
                    merged.loc[missing, col].notna(),
                    fallback[seq_col].values,
                )
    for col in ["smiles", "standard_inchikey"]:
        seq_col = f"{col}_seq"
        if seq_col in merged.columns:
            merged[col] = merged[col].where(merged[col].notna(), merged[seq_col])

    missing_seq = merged["gene_sequence"].isna() | merged["gene_sequence"].astype(str).str.len().eq(0)
    if missing_seq.any():
        missing_rows = merged.loc[missing_seq, ["source_id", "event_id", "ChemicalName", "GeneSymbol"]]
        missing_path = OUT / f"{PREFIX}_dropped_missing_sequence_{args.suffix}.csv"
        merged.loc[missing_seq].to_csv(missing_path, index=False)
        if args.drop_missing_sequence:
            merged = merged.loc[~missing_seq].copy()
        else:
            raise ValueError(
                "Missing gene_sequence for rows:\n"
                f"{missing_rows.to_string(index=False)}\n"
                f"Missing-row table written to: {missing_path}\n"
                "Rerun with --drop-missing-sequence to audit only traceable clean candidates."
            )

    merged["target_cells"] = merged.apply(lambda r: ",".join(target_cells_for_row(r)), axis=1)
    merged["robust_event_key"] = (
        merged["source_id"].astype(str)
        + "::"
        + merged["event_id"].map(clean_id)
        + "::"
        + merged["ChemicalName"].astype(str)
        + "::"
        + merged["GeneSymbol"].astype(str)
        + "::"
        + merged["external_direction"].astype(str)
    )
    return merged.reset_index(drop=True)


def run_one_checkpoint(
    ckpt: Path,
    table: pd.DataFrame,
    device: torch.device,
    use_amp: bool,
    seed: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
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
                atom_importance = atom_importance_from_aux(
                    aux,
                    spectrum,
                    batch_idx,
                    bs,
                    args.chem_score,
                    args.chem_slot_weight,
                )
                selected_fragments, selected_fragment_scores, num_candidate_fragments = selected_fragments_for_batch(
                    bd["x"],
                    atom_importance,
                    smiles_list,
                    bd["num_nodes_list"],
                    args.fragment_max_frac,
                    args.fragment_min_size,
                    args.fragment_score_agg,
                )
                x_fragment_selected = mask_fragments(bd["x"], selected_fragments, bd["num_nodes_list"])
                fragment_selected_logits, _, _, _, _ = model(
                    bd["gene_ids"], x_fragment_selected, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )
                joint_selected_logits, _, _, _, _ = model(
                    gene_selected, x_fragment_selected, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                )

            base_np = base_logits.detach().cpu().numpy()
            gs_np = gene_selected_logits.detach().cpu().numpy()
            fs_np = fragment_selected_logits.detach().cpu().numpy()
            js_np = joint_selected_logits.detach().cpu().numpy()
            starts_cpu = starts.detach().cpu().numpy()
            ends_cpu = ends.detach().cpu().numpy()
            selected_w_cpu = selected_w.detach().cpu().numpy()
            slot_idx_cpu = slot_idx.detach().cpu().numpy()
            prop_rank_cpu = prop_rank.detach().cpu().numpy()
            gene_causal_score_cpu = gene_causal_score.detach().cpu().numpy()

            for repeat in tqdm(range(args.random_repeats), desc=f"{cell} fold{fold}", leave=False):
                rep_rng = np.random.default_rng(seed + 1000003 * (repeat + 1))
                rand_starts, rand_ends, gene_overlaps, gene_limited = random_windows_nonoverlap(
                    bd["gene_ids"],
                    starts,
                    ends,
                    rep_rng,
                    max_overlap_frac=args.max_gene_overlap,
                    max_attempts=args.max_random_attempts,
                )
                gene_random = mask_gene_windows(bd["gene_ids"], rand_starts, rand_ends)
                random_fragments, frag_jaccards, frag_limited, frag_status = random_fragments_for_batch(
                    smiles_list,
                    bd["num_nodes_list"],
                    selected_fragments,
                    rep_rng,
                    args.fragment_max_frac,
                    args.fragment_min_size,
                    args.max_fragment_jaccard,
                    args.max_random_attempts,
                )
                x_fragment_random = mask_fragments(bd["x"], random_fragments, bd["num_nodes_list"])
                with autocast(enabled=(use_amp and device.type == "cuda")):
                    gene_random_logits, _, _, _, _ = model(
                        gene_random, bd["x"], bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                    )
                    fragment_random_logits, _, _, _, _ = model(
                        bd["gene_ids"], x_fragment_random, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                    )
                    joint_random_logits, _, _, _, _ = model(
                        gene_random, x_fragment_random, bd["edge_index"], bd["edge_attr"], bd["num_nodes_list"]
                    )
                gr_np = gene_random_logits.detach().cpu().numpy()
                fr_np = fragment_random_logits.detach().cpu().numpy()
                jr_np = joint_random_logits.detach().cpu().numpy()
                rand_starts_cpu = rand_starts.detach().cpu().numpy()
                rand_ends_cpu = rand_ends.detach().cpu().numpy()
                for i, row in dataset.table.reset_index(drop=True).iterrows():
                    rows.append(
                        {
                            "source_id": row["source_id"],
                            "figure6_use": row["figure6_use"],
                            "panel_tier": row["panel_tier"],
                            "robust_event_key": row["robust_event_key"],
                            "event_id": clean_id(row["event_id"]),
                            "case_no": row.get("case_no", np.nan),
                            "cell": cell,
                            "fold": fold,
                            "repeat": repeat,
                            "ChemicalName": row["ChemicalName"],
                            "GeneSymbol": row["GeneSymbol"],
                            "GeneID_std": row["GeneID_std"],
                            "external_direction": row["external_direction"],
                            "base_logit": float(base_np[i]),
                            "gene_selected_logit": float(gs_np[i]),
                            "fragment_selected_logit": float(fs_np[i]),
                            "joint_selected_logit": float(js_np[i]),
                            "gene_random_logit": float(gr_np[i]),
                            "fragment_random_logit": float(fr_np[i]),
                            "joint_random_logit": float(jr_np[i]),
                            "gene_selected_abs_drop": float(abs(base_np[i] - gs_np[i])),
                            "fragment_selected_abs_drop": float(abs(base_np[i] - fs_np[i])),
                            "joint_selected_abs_drop": float(abs(base_np[i] - js_np[i])),
                            "gene_random_abs_drop": float(abs(base_np[i] - gr_np[i])),
                            "fragment_random_abs_drop": float(abs(base_np[i] - fr_np[i])),
                            "joint_random_abs_drop": float(abs(base_np[i] - jr_np[i])),
                            "selected_gene_start": int(starts_cpu[i]),
                            "selected_gene_end": int(ends_cpu[i]),
                            "random_gene_start": int(rand_starts_cpu[i]),
                            "random_gene_end": int(rand_ends_cpu[i]),
                            "gene_random_overlap_frac": float(gene_overlaps[i]),
                            "gene_random_limited": bool(gene_limited[i]),
                            "selected_fragment_atoms": ",".join(map(str, selected_fragments[i])),
                            "random_fragment_atoms": ",".join(map(str, random_fragments[i])),
                            "selected_fragment_size": int(len(selected_fragments[i])),
                            "random_fragment_size": int(len(random_fragments[i])),
                            "fragment_random_jaccard": float(frag_jaccards[i]),
                            "fragment_random_limited": bool(frag_limited[i]),
                            "fragment_random_status": frag_status[i],
                            "num_candidate_fragments": int(num_candidate_fragments[i]),
                            "selected_fragment_score": float(selected_fragment_scores[i]),
                            "selected_gene_weight": float(selected_w_cpu[i]),
                            "selected_gene_slot": int(slot_idx_cpu[i]),
                            "selected_gene_rank": int(prop_rank_cpu[i]),
                            "selected_gene_causal_score": float(gene_causal_score_cpu[i]),
                        }
                    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def summarize_metric(group: pd.DataFrame, metric: str, random_repeats: int) -> dict[str, Any]:
    selected_col = f"{metric}_selected_abs_drop"
    random_col = f"{metric}_random_abs_drop"
    model_cols = ["cell", "fold"]
    selected_by_model = group.drop_duplicates(model_cols)[model_cols + [selected_col]].copy()
    selected_mean = float(selected_by_model[selected_col].mean())
    selected_median = float(selected_by_model[selected_col].median())
    random_by_repeat = group.groupby("repeat")[random_col].mean()
    random_mean = float(random_by_repeat.mean())
    random_median = float(random_by_repeat.median())
    random_p95 = float(random_by_repeat.quantile(0.95))
    random_p99 = float(random_by_repeat.quantile(0.99))
    p_mean = float((1 + (random_by_repeat >= selected_mean).sum()) / (1 + len(random_by_repeat)))

    per_model_random = group.groupby(model_cols)[random_col].agg(
        random_model_median="median",
        random_model_p95=lambda x: x.quantile(0.95),
    )
    per_model = selected_by_model.merge(per_model_random, on=model_cols, how="left")
    pass_median_frac = float((per_model[selected_col] > per_model["random_model_median"]).mean())
    pass_p95_frac = float((per_model[selected_col] > per_model["random_model_p95"]).mean())
    ratio = float(selected_mean / max(random_mean, 1e-6))
    return {
        f"{metric}_selected_mean": selected_mean,
        f"{metric}_selected_median": selected_median,
        f"{metric}_random_mean": random_mean,
        f"{metric}_random_median": random_median,
        f"{metric}_random_p95": random_p95,
        f"{metric}_random_p99": random_p99,
        f"{metric}_ratio": ratio,
        f"{metric}_empirical_p_mean": p_mean,
        f"{metric}_selected_gt_random_mean_p95": bool(selected_mean > random_p95),
        f"{metric}_selected_gt_random_mean_p99": bool(selected_mean > random_p99),
        f"{metric}_model_pass_median_frac": pass_median_frac,
        f"{metric}_model_pass_p95_frac": pass_p95_frac,
    }


def bootstrap_ratio_ci(group: pd.DataFrame, metric: str, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    selected_col = f"{metric}_selected_abs_drop"
    random_col = f"{metric}_random_abs_drop"
    model_keys = group[["cell", "fold"]].drop_duplicates().to_records(index=False).tolist()
    if not model_keys:
        return math.nan, math.nan
    ratios = []
    for _ in range(n_boot):
        sampled = [model_keys[int(rng.integers(0, len(model_keys)))] for _ in model_keys]
        selected_vals = []
        random_vals = []
        for cell, fold in sampled:
            sub = group[(group["cell"].eq(cell)) & (group["fold"].eq(fold))]
            selected_vals.append(float(sub[selected_col].iloc[0]))
            rep = int(rng.integers(0, group["repeat"].nunique()))
            random_vals.append(float(sub[sub["repeat"].eq(rep)][random_col].mean()))
        ratios.append(np.mean(selected_vals) / max(np.mean(random_vals), 1e-6))
    return float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def summarize_details(detail: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for key, group in detail.groupby("robust_event_key", dropna=False):
        first = group.iloc[0]
        out: dict[str, Any] = {
            "robust_event_key": key,
            "source_id": first["source_id"],
            "figure6_use_original": first["figure6_use"],
            "panel_tier_original": first["panel_tier"],
            "event_id": first["event_id"],
            "case_no": first["case_no"],
            "ChemicalName": first["ChemicalName"],
            "GeneSymbol": first["GeneSymbol"],
            "GeneID_std": first["GeneID_std"],
            "external_direction": first["external_direction"],
            "n_model_evals": int(group[["cell", "fold"]].drop_duplicates().shape[0]),
            "random_repeats": int(group["repeat"].nunique()),
            "target_cells_evaluated": ",".join(sorted(group["cell"].astype(str).unique())),
            "gene_random_overlap_max": float(group["gene_random_overlap_frac"].max()),
            "gene_random_limited_frac": float(group["gene_random_limited"].mean()),
            "fragment_random_jaccard_max": float(group["fragment_random_jaccard"].max()),
            "fragment_random_limited_frac": float(group["fragment_random_limited"].mean()),
            "selected_fragment_size_mean": float(group.drop_duplicates(["cell", "fold"])["selected_fragment_size"].mean()),
            "num_candidate_fragments_min": int(group["num_candidate_fragments"].min()),
        }
        for metric in ["gene", "fragment", "joint"]:
            out.update(summarize_metric(group, metric, args.random_repeats))
            lo, hi = bootstrap_ratio_ci(group, metric, args.bootstrap_repeats, args.seed + len(rows) * 17)
            out[f"{metric}_ratio_ci95_low"] = lo
            out[f"{metric}_ratio_ci95_high"] = hi
        rows.append(out)
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    summary["passes_nonoverlap_quality"] = (
        summary["gene_random_overlap_max"].le(args.max_gene_overlap)
        & summary["fragment_random_jaccard_max"].le(args.max_fragment_jaccard)
        & summary["gene_random_limited_frac"].le(args.max_limited_frac)
        & summary["fragment_random_limited_frac"].le(args.max_limited_frac)
    )
    summary["passes_ratio_threshold"] = (
        summary["gene_ratio"].ge(args.min_gene_ratio)
        & summary["fragment_ratio"].ge(args.min_fragment_ratio)
        & summary["joint_ratio"].ge(args.min_joint_ratio)
    )
    summary["passes_random_p95"] = (
        summary["gene_selected_gt_random_mean_p95"]
        & summary["fragment_selected_gt_random_mean_p95"]
        & summary["joint_selected_gt_random_mean_p95"]
    )
    summary["passes_ci_low_gt1"] = (
        summary["gene_ratio_ci95_low"].gt(1.0)
        & summary["fragment_ratio_ci95_low"].gt(1.0)
        & summary["joint_ratio_ci95_low"].gt(1.0)
    )
    summary["passes_stability"] = (
        summary["gene_model_pass_median_frac"].ge(args.min_model_pass_frac)
        & summary["fragment_model_pass_median_frac"].ge(args.min_model_pass_frac)
        & summary["joint_model_pass_median_frac"].ge(args.min_model_pass_frac)
    )
    summary["robust_explainability_tier"] = np.select(
        [
            summary["passes_nonoverlap_quality"]
            & summary["passes_ratio_threshold"]
            & summary["passes_random_p95"]
            & summary["passes_ci_low_gt1"]
            & summary["passes_stability"],
            summary["passes_nonoverlap_quality"]
            & summary["passes_ratio_threshold"]
            & summary["passes_ci_low_gt1"],
            summary["passes_nonoverlap_quality"]
            & (
                summary["gene_ratio"].ge(1.5)
                & summary["fragment_ratio"].ge(1.2)
                & summary["joint_ratio"].ge(1.5)
            ),
        ],
        ["robust_strong", "robust_supportive", "effect_size_only"],
        default="not_robust",
    )
    return summary.sort_values(
        ["robust_explainability_tier", "gene_ratio", "fragment_ratio", "joint_ratio"],
        ascending=[True, False, False, False],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument(
        "--figure6-use",
        default="main_core_exact_de,diverse_candidate_after_review,main_reserve_or_si,si_exact_de_reserve,si_strict_support",
    )
    parser.add_argument("--suffix", default="v2_candidates_B100")
    parser.add_argument("--random-repeats", type=int, default=100)
    parser.add_argument("--bootstrap-repeats", type=int, default=500)
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--drop-missing-sequence", action="store_true")
    parser.add_argument("--cells", default="A375,A549,HT29,MCF7")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=20260617)
    parser.add_argument("--gene-selection", default="causal_drop", choices=["router_weight", "causal_drop"])
    parser.add_argument("--gene-causal-score", default="abs_drop", choices=["abs_drop", "signed_drop"])
    parser.add_argument("--gene-min-weight", type=float, default=0.0)
    parser.add_argument("--chem-score", default="normalized_attention", choices=["raw_max", "normalized_attention"])
    parser.add_argument("--chem-slot-weight", default="spectrum_x_proposal")
    parser.add_argument("--fragment-min-size", type=int, default=2)
    parser.add_argument("--fragment-max-frac", type=float, default=0.6)
    parser.add_argument("--fragment-score-agg", default="mean_sqrt_size")
    parser.add_argument("--max-gene-overlap", type=float, default=0.2)
    parser.add_argument("--max-fragment-jaccard", type=float, default=0.2)
    parser.add_argument("--max-random-attempts", type=int, default=200)
    parser.add_argument("--max-limited-frac", type=float, default=0.05)
    parser.add_argument("--min-gene-ratio", type=float, default=2.0)
    parser.add_argument("--min-fragment-ratio", type=float, default=1.5)
    parser.add_argument("--min-joint-ratio", type=float, default=2.0)
    parser.add_argument("--min-model-pass-frac", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    table = build_candidate_table(args)
    table_path = OUT / f"{PREFIX}_input_{args.suffix}.csv"
    detail_path = OUT / f"{PREFIX}_detail_{args.suffix}.csv"
    summary_path = OUT / f"{PREFIX}_summary_by_event_{args.suffix}.csv"
    json_path = OUT / f"{PREFIX}_run_summary_{args.suffix}.json"
    table.to_csv(table_path, index=False)

    cells = [x.strip() for x in args.cells.split(",") if x.strip()]
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    ckpts = find_checkpoints(cells, folds)
    device = torch.device(args.device)
    frames = []
    for ckpt in tqdm(ckpts, desc="checkpoints"):
        cell = ckpt.parent.name
        sub = table[table["target_cells"].astype(str).str.split(",").apply(lambda xs: cell in xs)].copy()
        if sub.empty:
            continue
        frames.append(
            run_one_checkpoint(
                ckpt,
                sub.reset_index(drop=True),
                device,
                args.use_amp,
                seed=args.seed + int(folds[0] if folds else 0) + len(frames) * 1009,
                args=args,
            )
        )
    detail = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    detail.to_csv(detail_path, index=False)
    summary = summarize_details(detail, args)
    summary.to_csv(summary_path, index=False)
    run_summary = {
        "input_rows": int(len(table)),
        "detail_rows": int(len(detail)),
        "summary_rows": int(len(summary)),
        "random_repeats": int(args.random_repeats),
        "bootstrap_repeats": int(args.bootstrap_repeats),
        "max_gene_overlap": float(args.max_gene_overlap),
        "max_fragment_jaccard": float(args.max_fragment_jaccard),
        "tier_counts": summary["robust_explainability_tier"].value_counts(dropna=False).to_dict()
        if not summary.empty
        else {},
        "outputs": {
            "input": str(table_path),
            "detail": str(detail_path),
            "summary": str(summary_path),
        },
    }
    json_path.write_text(json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(run_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
