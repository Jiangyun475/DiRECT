#!/usr/bin/env python3
"""Audit DIRECT confidence as a selective direction-prediction signal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "weak_response_confidence_audit" / "weak_response_confidence_predictions_slim.csv"
DEFAULT_OUT = Path(__file__).resolve().parent
COVERAGES = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    x = values.dropna().to_numpy(dtype=float)
    mean = float(np.mean(x))
    if len(x) < 2:
        return mean, float("nan"), float("nan")
    half = float(t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))
    return mean, mean - half, mean + half


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.digitize(p, edges[1:-1], right=False), n_bins - 1)
    ece = 0.0
    for i in range(n_bins):
        keep = bins == i
        if keep.any():
            ece += keep.mean() * abs(y[keep].mean() - p[keep].mean())
    return float(ece)


def prepare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"cell", "fold", "response_group", "zscore", "prob_up"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.loc[df["response_group"].eq("strong")].copy()
    df["label_up"] = (df["zscore"] > 0).astype(np.int8)
    df["prediction_up"] = (df["prob_up"] >= 0.5).astype(np.int8)
    df["correct"] = (df["label_up"] == df["prediction_up"]).astype(np.int8)
    df["confidence"] = np.maximum(df["prob_up"], 1.0 - df["prob_up"])
    return df


def risk_coverage(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (cell, fold), group in df.groupby(["cell", "fold"], sort=True):
        group = group.sort_values("confidence", ascending=False, kind="mergesort")
        for coverage in COVERAGES:
            n_keep = max(1, int(np.ceil(len(group) * coverage)))
            kept = group.iloc[:n_keep]
            accuracy = float(kept["correct"].mean())
            rows.append({
                "cell": cell,
                "fold": int(fold),
                "coverage": float(coverage),
                "n_total": int(len(group)),
                "n_kept": int(n_keep),
                "accuracy": accuracy,
                "risk": 1.0 - accuracy,
                "mean_confidence": float(kept["confidence"].mean()),
            })
    by_fold = pd.DataFrame(rows)
    summary_rows = []
    for coverage, group in by_fold.groupby("coverage", sort=False):
        acc, acc_lo, acc_hi = mean_ci(group["accuracy"])
        risk, risk_lo, risk_hi = mean_ci(group["risk"])
        summary_rows.append({
            "coverage": float(coverage),
            "n_folds": int(len(group)),
            "mean_n_kept": float(group["n_kept"].mean()),
            "accuracy_mean": acc,
            "accuracy_ci95_low": acc_lo,
            "accuracy_ci95_high": acc_hi,
            "risk_mean": risk,
            "risk_ci95_low": risk_lo,
            "risk_ci95_high": risk_hi,
        })
    return by_fold, pd.DataFrame(summary_rows).sort_values("coverage", ascending=False)


def confidence_bins(df: pd.DataFrame) -> pd.DataFrame:
    edges = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0000001]
    labels = ["0.50–0.60", "0.60–0.70", "0.70–0.80", "0.80–0.90", "0.90–0.95", "≥0.95"]
    work = df.copy()
    work["confidence_bin"] = pd.cut(work["confidence"], edges, labels=labels, right=False, include_lowest=True)
    return (
        work.groupby("confidence_bin", observed=True)
        .agg(n=("correct", "size"), accuracy=("correct", "mean"), mean_confidence=("confidence", "mean"))
        .reset_index()
    )


def plot(summary: pd.DataFrame, bins: pd.DataFrame, out_dir: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), constrained_layout=True)
    grid_color = "#e5e5e5"
    text_color = "#2f3437"

    # Panel a uses discrete, explicitly named operating points. This is easier to
    # read than a conventional risk-coverage curve for a non-specialist audience.
    coverages = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]
    s = summary.set_index("coverage").loc[coverages]
    x = np.arange(len(s))
    y = s["accuracy_mean"].to_numpy() * 100
    lo = s["accuracy_ci95_low"].to_numpy() * 100
    hi = s["accuracy_ci95_high"].to_numpy() * 100
    colors_a = ["#b9d8e5", "#8fc8d5", "#59b5c2", "#1f82b9", "#225aa6", "#253494"]
    axes[0].bar(x, y - 50, bottom=50, color=colors_a, width=0.70, edgecolor="white", linewidth=0.6)
    axes[0].errorbar(x, y, yerr=np.vstack([y - lo, hi - y]), fmt="none", ecolor="#40464a",
                     elinewidth=0.8, capsize=2.2, capthick=0.8)
    for xi, yi in zip(x, y):
        axes[0].text(xi, yi + 0.65, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8,
                     color=text_color, fontweight="bold")
    axes[0].set_xticks(x, ["All\n100%", "Top\n80%", "Top\n60%", "Top\n40%", "Top\n20%", "Top\n10%"])
    axes[0].axhline(50, color="#7d858a", linestyle="--", linewidth=0.9)
    axes[0].text(-0.42, 50.8, "Chance", fontsize=7.2, color="#667078", va="bottom")
    axes[0].set(xlabel="Predictions retained (ranked by confidence)", ylabel="Direction accuracy (%)",
                ylim=(48, 102))
    axes[0].set_title("(a) Accuracy after confidence-based filtering", loc="left",
                      fontsize=10.5, fontweight="bold", pad=8)
    axes[0].grid(axis="y", color=grid_color, linewidth=0.75)
    axes[0].set_axisbelow(True)

    # Panel b shows one quantity only: observed accuracy. Sample sizes are placed
    # directly below each confidence interval to make coverage costs visible.
    bx = np.arange(len(bins))
    by = bins["accuracy"].to_numpy() * 100
    colors_b = ["#d8e9ec", "#b9d8e5", "#8fc8d5", "#59b5c2", "#1f82b9", "#253494"]
    axes[1].bar(bx, by - 50, bottom=50, color=colors_b, width=0.70, edgecolor="white", linewidth=0.6)
    for xi, yi in zip(bx, by):
        axes[1].text(xi, yi + 0.65, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8,
                     color=text_color, fontweight="bold")
    axes[1].axhline(50, color="#7d858a", linestyle="--", linewidth=0.9)
    axes[1].text(-0.47, 50.8, "Chance", fontsize=7.2, color="#667078", va="bottom")
    bin_labels = [f"{interval}\nn={int(n):,}" for interval, n in zip(bins["confidence_bin"], bins["n"])]
    axes[1].set_xticks(bx, bin_labels, rotation=24, ha="right")
    axes[1].tick_params(axis="x", labelsize=7.2)
    axes[1].set(xlabel="Model confidence", ylabel="Observed direction accuracy (%)", ylim=(48, 102))
    axes[1].set_title("(b) Accuracy by confidence bin", loc="left",
                      fontsize=10.5, fontweight="bold", pad=8)
    axes[1].grid(axis="y", color=grid_color, linewidth=0.75)
    axes[1].set_axisbelow(True)
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(out_dir / f"direct_selective_prediction.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(metrics: dict, summary: pd.DataFrame, bins: pd.DataFrame, out_dir: Path) -> None:
    selected = summary.set_index("coverage")
    lines = [
        "# DIRECT 置信度与选择性预测审计",
        "",
        "## 结论",
        "",
        "DIRECT 置信度可用于方向预测的拒识与风险控制；它不代表响应强弱或无响应概率。",
        "",
        "## 整体结果",
        "",
        f"- 强响应验证事件：{metrics['n']:,}",
        f"- Accuracy：{metrics['accuracy']:.4f}",
        f"- AUROC：{metrics['auroc']:.4f}",
        f"- AUPRC：{metrics['auprc']:.4f}",
        f"- Brier score：{metrics['brier']:.4f}",
        f"- ECE（10 bins）：{metrics['ece_10']:.4f}",
        "",
        "## Coverage–accuracy",
        "",
        "| 保留比例 | 平均准确率 | 95% CI |",
        "|---:|---:|---:|",
    ]
    for coverage in [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]:
        row = selected.loc[coverage]
        lines.append(f"| {coverage:.0%} | {row.accuracy_mean:.3f} | {row.accuracy_ci95_low:.3f}–{row.accuracy_ci95_high:.3f} |")
    lines += ["", "## 置信度分箱", "", "| 置信度 | n | 准确率 | 平均置信度 |", "|---|---:|---:|---:|"]
    for row in bins.itertuples(index=False):
        lines.append(f"| {row.confidence_bin} | {row.n:,} | {row.accuracy:.3f} | {row.mean_confidence:.3f} |")
    lines += [
        "",
        "## 论文使用边界",
        "",
        "安全结论：高置信度筛选可降低保留预测中的方向错误。",
        "",
        "不支持的结论：低置信度等同于弱响应，或高置信度等同于大效应值。",
    ]
    (out_dir / "SELECTIVE_PREDICTION_AUDIT_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = prepare(args.input)
    y = df["label_up"].to_numpy()
    p = df["prob_up"].to_numpy()
    metrics = {
        "n": int(len(df)),
        "n_cell_folds": int(df[["cell", "fold"]].drop_duplicates().shape[0]),
        "accuracy": float(df["correct"].mean()),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "nll": float(log_loss(y, p)),
        "ece_10": expected_calibration_error(y, p, 10),
    }
    by_fold, summary = risk_coverage(df)
    bins = confidence_bins(df)
    by_fold.to_csv(args.out_dir / "risk_coverage_by_fold.csv", index=False)
    summary.to_csv(args.out_dir / "risk_coverage_summary.csv", index=False)
    bins.to_csv(args.out_dir / "confidence_bin_summary.csv", index=False)
    (args.out_dir / "overall_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    plot(summary, bins, args.out_dir)
    write_report(metrics, summary, bins, args.out_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
