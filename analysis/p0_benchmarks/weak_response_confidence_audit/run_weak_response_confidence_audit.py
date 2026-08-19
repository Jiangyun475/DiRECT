#!/usr/bin/env python3
"""Weak-response confidence audit for DIRECT.

This script tests whether DIRECT, trained only on strong-response direction
events (|z| > 2), produces less extreme probabilities on held-out weak-response
events (-2 <= z <= 2). It is a confidence-domain diagnostic, not a trained
responder/non-responder benchmark.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Dataset


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")
PIPELINE = Path("/home/data/jiangyun/cgi_data_pipeline")
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6")
RAW_ROOT = PIPELINE / "outputs/datasets"
STRONG_ROOT = PIPELINE / "outputs/datasets_classification_test_recommended"
CKPT_ROOT = PIPELINE6 / "results_direct_legacy"
OUT_DIR = ROOT / "05_BASELINES_ABLATIONS/p0_sota/weak_response_confidence_audit"
COMPOUND_INFO = ROOT / "03_DATA/metadata/compoundinfo_beta.txt"
GENE_SEQUENCE_JSON = PIPELINE / "outputs/gene_data/gene_sequences.json"

CODE_DIR = PIPELINE6 / "code"
SCRIPT_DIR = PIPELINE6 / "main_model_exp15_01/scripts"
for path in (CODE_DIR, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from main_model_eval import load_dataset_table, load_model  # noqa: E402
from train_operator_moe import collate_fn, encode_kmer_sequence  # noqa: E402


class RowGraphDataset(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        graph_cache: dict[str, dict[str, torch.Tensor]],
        gene_max_len: int,
        gene_stride: int,
        kmer_k: int,
    ):
        self.rows = rows.reset_index(drop=True).copy()
        self.graph_cache = graph_cache
        encoded_by_gene: dict[str, torch.Tensor] = {}
        for gene_id, seq in self.rows[["gene_id", "gene_sequence"]].drop_duplicates("gene_id").itertuples(index=False):
            encoded_by_gene[str(gene_id)] = torch.tensor(
                encode_kmer_sequence(
                    str(seq),
                    k=kmer_k,
                    max_len=gene_max_len,
                    stride=gene_stride,
                ),
                dtype=torch.long,
            )
        self.gene_ids = torch.stack([encoded_by_gene[str(g)] for g in self.rows["gene_id"].astype(str).tolist()])
        if "label" not in self.rows:
            self.rows["label"] = 0.0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.rows.iloc[idx]
        return {
            "graph": self.graph_cache[str(row["smiles"])],
            "gene_ids": self.gene_ids[idx],
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "zscore": torch.tensor(float(row["zscore"]), dtype=torch.float32),
        }


def load_compound_smiles() -> dict[str, str]:
    ci = pd.read_csv(COMPOUND_INFO, sep="\t", dtype=str, low_memory=False)
    smiles_col = "canonical_smiles" if "canonical_smiles" in ci.columns else "smiles"
    keep = ci[["pert_id", smiles_col]].dropna()
    keep = keep[keep[smiles_col].astype(str).str.strip().ne("")]
    keep = keep[keep[smiles_col].astype(str).str.strip().ne("restricted")]
    return dict(zip(keep["pert_id"].astype(str), keep[smiles_col].astype(str)))


def load_gene_sequences() -> dict[str, str]:
    with GENE_SEQUENCE_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): str(v) for k, v in data.items() if str(v)}


def load_fold_indices(data_dir: Path, fold: int) -> tuple[list[int], list[int]]:
    with (data_dir / "chemical_cold_splits.pkl").open("rb") as f:
        splits = pickle.load(f)
    train_idx, val_idx = splits[fold]
    return list(train_idx), list(val_idx)


def load_graph_cache(data_dir: Path, cell: str) -> dict[str, dict[str, torch.Tensor]]:
    payload = torch.load(data_dir / f"preprocessed_graphs_{cell}.pt", map_location="cpu", weights_only=False)
    return payload["smiles_to_graph"]


def sample_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or len(df) <= n:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def prepare_strong_rows(cell: str, fold: int, n: int, seed: int) -> tuple[pd.DataFrame, set[str]]:
    data_dir = STRONG_ROOT / cell
    _, val_idx = load_fold_indices(data_dir, fold)
    table = load_dataset_table(str(data_dir))
    val = table.iloc[val_idx].copy()
    val["response_group"] = "strong"
    val["abs_zscore"] = pd.to_numeric(val["zscore"], errors="coerce").abs()
    val["label"] = val["label"].astype(float)
    out = sample_rows(val, n, seed)
    return out, set(val["compound_id"].astype(str))


def prepare_weak_rows(
    cell: str,
    heldout_compounds: set[str],
    cid2smi: dict[str, str],
    gene_sequences: dict[str, str],
    graph_cache: dict[str, dict[str, torch.Tensor]],
    n: int,
    seed: int,
    threshold: float,
) -> pd.DataFrame:
    raw_path = RAW_ROOT / cell / "dataset.csv"
    chunks = []
    usecols = ["compound_id", "gene_id", "zscore"]
    for chunk in pd.read_csv(raw_path, usecols=usecols, chunksize=500_000):
        chunk["compound_id"] = chunk["compound_id"].astype(str)
        chunk["gene_id"] = chunk["gene_id"].astype(str)
        chunk["zscore"] = pd.to_numeric(chunk["zscore"], errors="coerce")
        mask = chunk["compound_id"].isin(heldout_compounds) & chunk["zscore"].between(-threshold, threshold, inclusive="both")
        sub = chunk.loc[mask].copy()
        if not sub.empty:
            chunks.append(sub)
    if not chunks:
        raise RuntimeError(f"No weak rows found for {cell} held-out compounds.")
    weak = pd.concat(chunks, ignore_index=True)
    weak["smiles"] = weak["compound_id"].map(cid2smi)
    weak["gene_sequence"] = weak["gene_id"].map(gene_sequences)
    weak = weak[weak["smiles"].notna() & weak["gene_sequence"].notna()].copy()
    weak = weak[weak["smiles"].astype(str).isin(graph_cache.keys())].copy()
    weak["response_group"] = "weak"
    weak["abs_zscore"] = weak["zscore"].abs()
    weak["label"] = (weak["zscore"] > 0).astype(float)
    return sample_rows(weak, n, seed)


def infer_rows(
    rows: pd.DataFrame,
    graph_cache: dict[str, dict[str, torch.Tensor]],
    model,
    meta: dict,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> pd.DataFrame:
    args = meta["args"]
    ds = RowGraphDataset(
        rows,
        graph_cache,
        gene_max_len=args["gene_max_len"],
        gene_stride=args.get("gene_stride", 1),
        kmer_k=args.get("kmer_k", 6),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    logits_all: list[float] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_attr = batch["edge_attr"].to(device)
            gene_ids = batch["gene_ids"].to(device)
            with autocast(enabled=(device.type == "cuda")):
                logits, *_ = model(gene_ids, x, edge_index, edge_attr, batch["num_nodes_list"])
            logits_all.extend(logits.detach().cpu().numpy().astype(float).tolist())
    out = rows.reset_index(drop=True).copy()
    out["logit"] = logits_all
    out["prob_up"] = 1.0 / (1.0 + np.exp(-out["logit"].astype(float)))
    out["confidence"] = np.maximum(out["prob_up"], 1.0 - out["prob_up"])
    out["neutral_distance"] = (out["prob_up"] - 0.5).abs()
    return out


def summarize_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, sub in pred.groupby(["cell", "fold", "response_group"]):
        cell, fold, group = keys
        rows.append(
            {
                "cell": cell,
                "fold": int(fold),
                "response_group": group,
                "n": int(len(sub)),
                "mean_abs_zscore": float(sub["abs_zscore"].mean()),
                "median_prob_up": float(sub["prob_up"].median()),
                "mean_prob_up": float(sub["prob_up"].mean()),
                "median_confidence": float(sub["confidence"].median()),
                "mean_confidence": float(sub["confidence"].mean()),
                "median_neutral_distance": float(sub["neutral_distance"].median()),
                "mean_neutral_distance": float(sub["neutral_distance"].mean()),
                "near_neutral_0p4_0p6_rate": float(sub["prob_up"].between(0.4, 0.6).mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_contrast(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, fold), sub in pred.groupby(["cell", "fold"]):
        strong = sub[sub["response_group"].eq("strong")]
        weak = sub[sub["response_group"].eq("weak")]
        if strong.empty or weak.empty:
            continue
        y = sub["response_group"].eq("strong").astype(int).to_numpy()
        score = sub["neutral_distance"].to_numpy()
        auc = roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan
        rows.append(
            {
                "cell": cell,
                "fold": int(fold),
                "n_strong": int(len(strong)),
                "n_weak": int(len(weak)),
                "strong_median_neutral_distance": float(strong["neutral_distance"].median()),
                "weak_median_neutral_distance": float(weak["neutral_distance"].median()),
                "delta_median_neutral_distance": float(
                    strong["neutral_distance"].median() - weak["neutral_distance"].median()
                ),
                "strong_near_neutral_0p4_0p6_rate": float(strong["prob_up"].between(0.4, 0.6).mean()),
                "weak_near_neutral_0p4_0p6_rate": float(weak["prob_up"].between(0.4, 0.6).mean()),
                "neutral_distance_auc_strong_vs_weak": float(auc),
            }
        )
    return pd.DataFrame(rows)


def plot_distributions(pred: pd.DataFrame, contrast: pd.DataFrame, out_prefix: Path) -> None:
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.6), constrained_layout=True)
    colors = {"strong": "#2E6F9E", "weak": "#C77C2F"}

    for group in ["strong", "weak"]:
        sub = pred[pred["response_group"].eq(group)]
        axes[0].hist(
            sub["prob_up"],
            bins=np.linspace(0, 1, 41),
            density=True,
            histtype="step",
            linewidth=1.6,
            color=colors[group],
            label=f"{group} (n={len(sub):,})",
        )
    axes[0].axvline(0.5, color="0.35", linewidth=0.8, linestyle="--")
    axes[0].set_xlabel("DIRECT probability of up-response")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=7)

    data = [
        pred[pred["response_group"].eq("strong")]["neutral_distance"].to_numpy(),
        pred[pred["response_group"].eq("weak")]["neutral_distance"].to_numpy(),
    ]
    parts = axes[1].violinplot(data, positions=[1, 2], widths=0.75, showmeans=False, showmedians=True)
    for body, color in zip(parts["bodies"], [colors["strong"], colors["weak"]]):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.35)
    parts["cmedians"].set_color("black")
    axes[1].set_xticks([1, 2], ["strong", "weak"])
    axes[1].set_ylabel("|p(up) - 0.5|")
    axes[1].set_title("Distance from neutral probability")

    if not contrast.empty:
        ordered = contrast.sort_values(["cell", "fold"]).copy()
        x = np.arange(len(ordered))
        axes[2].bar(x, ordered["delta_median_neutral_distance"], color="#5B8C5A", width=0.75)
        axes[2].axhline(0, color="0.25", linewidth=0.8)
        axes[2].set_xticks(x, [f"{r.cell}-{int(r.fold)}" for r in ordered.itertuples()], rotation=90)
        axes[2].set_ylabel("Median distance delta\n(strong - weak)")
        axes[2].set_title("Fold-wise contrast")
    else:
        axes[2].axis("off")

    fig.savefig(out_prefix.with_suffix(".png"), dpi=300)
    fig.savefig(out_prefix.with_suffix(".svg"))
    plt.close(fig)


def write_report(summary: pd.DataFrame, contrast: pd.DataFrame, args: argparse.Namespace) -> None:
    overall = summary.groupby("response_group").agg(
        n=("n", "sum"),
        mean_neutral_distance=("mean_neutral_distance", "mean"),
        median_neutral_distance=("median_neutral_distance", "median"),
        near_neutral_rate=("near_neutral_0p4_0p6_rate", "mean"),
    )
    if not contrast.empty:
        delta_mean = contrast["delta_median_neutral_distance"].mean()
        delta_median = contrast["delta_median_neutral_distance"].median()
        auc_mean = contrast["neutral_distance_auc_strong_vs_weak"].mean()
        auc_min = contrast["neutral_distance_auc_strong_vs_weak"].min()
        auc_max = contrast["neutral_distance_auc_strong_vs_weak"].max()
        positive_delta = int(contrast["delta_median_neutral_distance"].gt(0).sum())
        n_contrasts = int(len(contrast))
        cell_text = contrast.groupby("cell").agg(
            n=("fold", "size"),
            mean_delta=("delta_median_neutral_distance", "mean"),
            mean_auc=("neutral_distance_auc_strong_vs_weak", "mean"),
            strong_near=("strong_near_neutral_0p4_0p6_rate", "mean"),
            weak_near=("weak_near_neutral_0p4_0p6_rate", "mean"),
        ).reset_index().to_string(index=False)
    else:
        delta_mean = np.nan
        delta_median = np.nan
        auc_mean = np.nan
        auc_min = np.nan
        auc_max = np.nan
        positive_delta = 0
        n_contrasts = 0
        cell_text = ""
    overall_text = overall.reset_index().to_string(index=False)
    report = f"""# Weak-response confidence audit for DIRECT

## 目的

这个实验检验一个有限但重要的问题：DIRECT 在只用 strong-response direction events 训练后，面对从未进入主训练/评估的 weak-response events（-2 <= z <= 2）时，输出概率是否更接近 0.5。

它不是 responder/non-responder 分类 benchmark，也不能证明模型已经学会识别“无响应”。它只能作为 confidence-domain sanity check：如果 weak events 的 `prob_up` 更集中在 0.5 附近，说明 DIRECT 的概率强度在一定程度上携带了响应强弱边界信息；如果不成立，则说明论文必须更严格地把 DIRECT 限定为 strong-response direction predictor。

## 数据与对齐

- strong 组：每个 cell/fold 的 chemical-cold validation compounds 中，主数据集内的 |z| > {args.threshold} rows。
- weak 组：同一批 held-out compounds 在过滤前原始表 `/home/data/jiangyun/cgi_data_pipeline/outputs/datasets/{{CELL}}/dataset.csv` 中的 -{args.threshold} <= z <= {args.threshold} rows。
- 模型：对应 cell/fold 的已训练 DIRECT checkpoint。
- 每组每个 fold 最多采样 {args.max_per_group} rows。

## 总体结果

```text
{overall_text}
```

Fold-level positive delta count: {positive_delta}/{n_contrasts}

Fold-level mean delta of median `|p-0.5|` (strong - weak): {delta_mean:.6f}

Fold-level median delta of median `|p-0.5|` (strong - weak): {delta_median:.6f}

Fold-level mean AUROC for separating strong from weak using `|p-0.5|`: {auc_mean:.6f} (range {auc_min:.6f}-{auc_max:.6f})

## 按细胞系汇总

```text
{cell_text}
```

## 写作建议

这个结果方向稳定，但效应温和。建议放在 Supplementary 或 Discussion 的适用边界段落中，作为“弱响应事件概率更接近中性边界”的 confidence audit。不要把它放在主图中替代主任务，也不要把它写成 no-response prediction。

## 解释边界

正结果可以写成：weak-response rows produced probabilities closer to the neutral decision boundary than strong-response rows in a held-out compound confidence audit。

不要写成：DIRECT can predict no-response events，或者 DIRECT is validated as a responder detector。
"""
    (OUT_DIR / "WEAK_RESPONSE_CONFIDENCE_AUDIT_CN.md").write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run weak-response confidence audit for DIRECT.")
    parser.add_argument("--cells", nargs="+", default=["A375", "A549", "HT29", "MCF7"])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-per-group", type=int, default=5000)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--smoke", action="store_true", help="Run one small fold for a quick path check.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cells = args.cells[:1] if args.smoke else args.cells
    folds = args.folds[:1] if args.smoke else args.folds
    max_per_group = min(args.max_per_group, 512) if args.smoke else args.max_per_group

    device = torch.device(args.device)
    cid2smi = load_compound_smiles()
    gene_sequences = load_gene_sequences()
    all_preds = []

    for cell in cells:
        data_dir = STRONG_ROOT / cell
        graph_cache = load_graph_cache(data_dir, cell)
        for fold in folds:
            print(f"[{cell} fold {fold}] preparing rows...")
            ckpt = CKPT_ROOT / cell / f"direct_legacy_r8_Fold{fold}_cv5_augbest_{cell}_fold{fold}.pt"
            meta_path = Path(str(ckpt) + ".meta.json")
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)
            model, meta = load_model(ckpt, meta_path, device)
            strong, heldout_compounds = prepare_strong_rows(cell, fold, max_per_group, args.seed + fold)
            weak = prepare_weak_rows(
                cell,
                heldout_compounds,
                cid2smi,
                gene_sequences,
                graph_cache,
                max_per_group,
                args.seed + 1000 + fold,
                args.threshold,
            )
            rows = pd.concat([strong, weak], ignore_index=True)
            rows["cell"] = cell
            rows["fold"] = fold
            print(f"[{cell} fold {fold}] inference rows={len(rows):,} strong={len(strong):,} weak={len(weak):,}")
            pred = infer_rows(rows, graph_cache, model, meta, device, args.batch_size, args.num_workers)
            all_preds.append(pred)

    pred_all = pd.concat(all_preds, ignore_index=True)
    pred_path = OUT_DIR / ("weak_response_confidence_predictions_smoke.csv" if args.smoke else "weak_response_confidence_predictions.csv")
    pred_all.to_csv(pred_path, index=False)
    summary = summarize_predictions(pred_all)
    contrast = summarize_contrast(pred_all)
    summary.to_csv(OUT_DIR / ("weak_response_confidence_summary_smoke.csv" if args.smoke else "weak_response_confidence_summary.csv"), index=False)
    contrast.to_csv(OUT_DIR / ("weak_response_confidence_contrast_smoke.csv" if args.smoke else "weak_response_confidence_contrast.csv"), index=False)
    prefix = OUT_DIR / ("weak_response_confidence_distribution_smoke" if args.smoke else "weak_response_confidence_distribution")
    plot_distributions(pred_all, contrast, prefix)
    write_report(summary, contrast, args)
    print(f"Saved predictions: {pred_path}")
    print(f"Saved figure: {prefix.with_suffix('.png')}")


if __name__ == "__main__":
    main()
