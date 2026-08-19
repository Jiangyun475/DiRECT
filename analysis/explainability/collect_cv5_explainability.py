#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd


def read_json(path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metric(summary, variant, name):
    if not summary:
        return None
    return summary.get("metrics", {}).get(variant, {}).get(name)


def drop(summary, key, name):
    if not summary:
        return None
    return summary.get(key, {}).get(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="main_model_exp15_01/cv5_explain")
    parser.add_argument("--out", default="main_model_exp15_01/cv5_explain/cv5_explain_summary.csv")
    args = parser.parse_args()

    root = Path(args.root)
    rows = []
    for cell_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cell = cell_dir.name
        for fold_dir in sorted(p for p in cell_dir.iterdir() if p.is_dir() and p.name.startswith("fold")):
            fold = int(fold_dir.name.replace("fold", ""))
            out_dir = fold_dir / "outputs"
            export = read_json(out_dir / "val_summary.json")
            mask = read_json(out_dir / "val_mask_faithfulness_summary.json")
            chem = read_json(out_dir / "val_chem_mask_normalized_attention_spectrum_abs_summary.json")
            frag = read_json(
                out_dir
                / "val_fragment_occlusion_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched_summary.json"
            )
            joint = read_json(
                out_dir
                / "val_joint_pair_mask_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched_summary.json"
            )
            rows.append(
                {
                    "cell": cell,
                    "fold": fold,
                    "base_auc": metric(export, "base", "auc") or (export or {}).get("metrics", {}).get("auc"),
                    "base_auprc": metric(export, "base", "auprc") or (export or {}).get("metrics", {}).get("auprc"),
                    "base_f1": metric(export, "base", "f1") or (export or {}).get("metrics", {}).get("f1"),
                    "gene_selected_auc": metric(mask, "gene_selected", "auc"),
                    "gene_random_auc": metric(mask, "gene_random", "auc"),
                    "gene_selected_auc_drop": drop(mask, "auc_drop", "gene_selected"),
                    "gene_random_auc_drop": drop(mask, "auc_drop", "gene_random"),
                    "gene_selected_logit_drop": drop(mask, "mean_abs_logit_drop", "gene_selected"),
                    "gene_random_logit_drop": drop(mask, "mean_abs_logit_drop", "gene_random"),
                    "chem_selected_auc": metric(chem, "chem_selected", "auc"),
                    "chem_random_auc": metric(chem, "chem_random", "auc"),
                    "chem_selected_auc_drop": drop(chem, "auc_drop", "chem_selected"),
                    "chem_random_auc_drop": drop(chem, "auc_drop", "chem_random"),
                    "chem_selected_logit_drop": drop(chem, "mean_abs_logit_drop", "chem_selected"),
                    "chem_random_logit_drop": drop(chem, "mean_abs_logit_drop", "chem_random"),
                    "fragment_selected_auc": metric(frag, "fragment_selected", "auc"),
                    "fragment_random_auc": metric(frag, "fragment_random", "auc"),
                    "fragment_selected_auc_drop": drop(frag, "auc_drop", "fragment_selected"),
                    "fragment_random_auc_drop": drop(frag, "auc_drop", "fragment_random"),
                    "fragment_selected_logit_drop": drop(frag, "mean_abs_logit_drop", "fragment_selected"),
                    "fragment_random_logit_drop": drop(frag, "mean_abs_logit_drop", "fragment_random"),
                    "fragment_size_mean": (frag or {}).get("fragment_size_mean"),
                    "candidate_fragment_count_mean": (frag or {}).get("candidate_fragment_count_mean"),
                    "joint_selected_auc": metric(joint, "joint_selected", "auc"),
                    "joint_random_auc": metric(joint, "joint_random", "auc"),
                    "joint_selected_auc_drop": drop(joint, "auc_drop", "joint_selected"),
                    "joint_random_auc_drop": drop(joint, "auc_drop", "joint_random"),
                    "joint_selected_logit_drop": drop(joint, "mean_abs_logit_drop", "joint_selected"),
                    "joint_random_logit_drop": drop(joint, "mean_abs_logit_drop", "joint_random"),
                    "joint_selected_minus_random_logit_drop": drop(
                        joint, "margin", "joint_selected_minus_random_abs_drop"
                    ),
                    "joint_selected_gt_random_frac": drop(joint, "margin", "joint_selected_gt_random_frac"),
                    "joint_selected_gt_gene_selected_frac": drop(
                        joint, "margin", "joint_selected_gt_gene_selected_frac"
                    ),
                    "joint_selected_gt_fragment_selected_frac": drop(
                        joint, "margin", "joint_selected_gt_fragment_selected_frac"
                    ),
                    "joint_vs_additive_abs_drop_mean": drop(joint, "margin", "joint_vs_additive_abs_drop_mean"),
                }
            )

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    if len(df):
        numeric_cols = [c for c in df.columns if c not in {"cell", "fold"}]
        per_cell = df.groupby("cell", dropna=False)[numeric_cols].agg(["mean", "std", "count"])
        per_cell_path = out.with_name(out.stem + "_per_cell.csv")
        per_cell.to_csv(per_cell_path)
        print(f"Wrote: {out}")
        print(f"Wrote: {per_cell_path}")
        print(df.to_string(index=False))
    else:
        print(f"No fold outputs found under {root}")


if __name__ == "__main__":
    main()
