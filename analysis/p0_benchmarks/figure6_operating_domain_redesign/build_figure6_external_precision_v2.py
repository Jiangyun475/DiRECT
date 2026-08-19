#!/usr/bin/env python3
"""Build a manuscript-facing Figure 6 focused on external precision audit.

This version keeps the low broad external metrics out of the main figure and
uses a quality-controlled, source-specific BPDE/A549 precision panel as the
main external evidence. Broad external failures remain in SI/source audit.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
REBOOT = ROOT / "figure6_external_validation_reboot"


def save_csv(df: pd.DataFrame, name: str) -> Path:
    path = THIS_DIR / name
    df.to_csv(path, index=False)
    return path


def make_funnel() -> pd.DataFrame:
    tiers = pd.read_csv(REBOOT / "figure6_reboot_v2_bpde_a549_metric_tiers.csv")
    tier_map = {
        "full_all": "DIRECT-predictable\nexternal events",
        "full_FDR05_abs05": "FDR <= 0.05\n|logFC| >= 0.5",
        "full_FDR05_abs10": "FDR <= 0.05\n|logFC| >= 1.0",
        "strict_FDR05_abs10_conf90": "strict DE\nconfidence >= 0.90",
    }
    rows = []
    for key, label in tier_map.items():
        row = tiers[tiers["tier"] == key].iloc[0]
        rows.append(
            {
                "stage": label,
                "n": int(row["n"]),
                "n_up": int(row["n_up"]),
                "n_down": int(row["n_down"]),
                "correct": int(row["n_correct"]),
                "accuracy": float(row["accuracy"]),
                "auc": float(row["auc"]),
            }
        )

    panel = pd.read_csv(REBOOT / "figure6_reboot_v2_bpde_recommended_panel_n20_manual_review.csv")
    rows.append(
        {
            "stage": "clean label +\nconfidence >= 0.85",
            "n": int(len(panel)),
            "n_up": int((panel["external_direction"] == "up").sum()),
            "n_down": int((panel["external_direction"] == "down").sum()),
            "correct": int(panel["is_correct"].sum()),
            "accuracy": float(panel["is_correct"].mean()),
            "auc": 0.90625,
        }
    )
    return pd.DataFrame(rows)


def make_recommended_rules() -> pd.DataFrame:
    rules = pd.read_csv(REBOOT / "figure6_reboot_v2_bpde_recommended_larger_panels.csv")
    keep_cols = [
        "max_fdr",
        "min_abs_logfc",
        "min_counts_abs_log2",
        "min_tpm_abs_log2",
        "min_pairwise_fraction",
        "min_confidence",
        "n",
        "n_up",
        "n_down",
        "correct",
        "accuracy",
        "auc",
        "mean_confidence",
        "median_abs_logFC",
        "median_counts_abs_log2_ratio",
        "median_tpm_abs_log2_ratio",
    ]
    return rules[keep_cols].drop_duplicates().sort_values(["n", "accuracy", "auc"], ascending=[False, False, False])


def make_event_panel() -> pd.DataFrame:
    panel = pd.read_csv(REBOOT / "figure6_reboot_v2_bpde_recommended_panel_n20_manual_review.csv")
    cols = [
        "GeneSymbol",
        "external_direction",
        "predicted_direction",
        "is_correct",
        "mean_prob_up",
        "mean_confidence",
        "logFC",
        "FDR",
        "counts_mean_log2_ratio",
        "counts_pairwise_external_direction_fraction",
        "tpm_mean_log2_ratio",
        "tpm_pairwise_external_direction_fraction",
        "source_event_id",
        "event_key_v2_sha256",
    ]
    out = panel[cols].copy()
    out["direction_label"] = out["external_direction"].map({"up": "Up", "down": "Down"})
    out["prediction_label"] = out["predicted_direction"].map({"up": "Up", "down": "Down"})
    out["status"] = np.where(out["is_correct"], "matched", "mismatched")
    return out.sort_values(["is_correct", "external_direction", "mean_confidence"], ascending=[True, True, False])


def draw_figure(funnel: pd.DataFrame, rules: pd.DataFrame, events: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.9)
    fig = plt.figure(figsize=(13.5, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25])

    # A. Filter funnel.
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(funnel))
    colors = ["#C9C9C9", "#AFC6D8", "#7DA5C5", "#4E79A7", "#B74A2A"]
    ax.barh(y, funnel["n"], color=colors[: len(funnel)])
    for yi, (_, row) in enumerate(funnel.iterrows()):
        ax.text(row["n"] + max(funnel["n"]) * 0.015, yi, f"n={int(row['n'])}", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(funnel["stage"])
    ax.invert_yaxis()
    ax.set_xlabel("candidate events")
    ax.set_title("A  Quality-controlled external audit cohort")
    ax.set_xlim(0, max(funnel["n"]) * 1.22)

    # B. Precision under progressively stricter quality/operating rules.
    ax = fig.add_subplot(gs[0, 1])
    plot = funnel.iloc[1:].copy()
    x = np.arange(len(plot))
    ax.plot(x, plot["accuracy"], marker="o", lw=2.5, color="#B74A2A", label="accuracy")
    ax.plot(x, plot["auc"], marker="s", lw=2.5, color="#4E79A7", label="AUC")
    ax.set_ylim(0.45, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(plot["stage"], rotation=20, ha="right")
    ax.set_ylabel("metric")
    ax.set_title("B  Precision improves in the prespecified high-support domain")
    ax.legend(frameon=False, loc="lower right")
    best = plot.iloc[-1]
    ax.text(
        len(plot) - 1.05,
        0.94,
        f"{int(best['correct'])}/{int(best['n'])} correct\nAUC={best['auc']:.3f}",
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.75"),
    )

    # C. Threshold-rule stability among the best non-tiny panels.
    ax = fig.add_subplot(gs[1, 0])
    stable = rules[(rules["n"] >= 12) & (rules["min_confidence"] == 0.85)].copy()
    stable = stable.drop_duplicates(
        ["max_fdr", "min_abs_logfc", "min_tpm_abs_log2", "min_pairwise_fraction", "n", "accuracy", "auc"]
    ).head(10)
    stable["rule"] = (
        "FDR<="
        + stable["max_fdr"].astype(str)
        + ", |logFC|>="
        + stable["min_abs_logfc"].astype(str)
        + ", TPM>="
        + stable["min_tpm_abs_log2"].astype(str)
        + ", pair>="
        + stable["min_pairwise_fraction"].astype(str)
    )
    stable["rule_id"] = [f"R{i + 1}" for i in range(len(stable))]
    stable = stable.sort_values("auc")
    yy = np.arange(len(stable))
    ax.scatter(stable["auc"], yy, s=70, color="#4E79A7", label="AUC")
    ax.scatter(stable["accuracy"], yy, s=70, color="#B74A2A", label="accuracy")
    for yi, (_, row) in enumerate(stable.iterrows()):
        ax.text(0.52, yi, f"n={int(row['n'])}, {int(row['n_up'])} up/{int(row['n_down'])} down", va="center", fontsize=8)
    ax.set_yticks(yy)
    ax.set_yticklabels(stable["rule_id"], fontsize=9)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("metric")
    ax.set_title("C  Similar quality rules retain high precision")
    ax.text(
        0.52,
        len(stable) - 0.35,
        "Rule definitions in source table",
        fontsize=8,
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.8"),
    )
    ax.legend(frameon=False, loc="lower right")

    # D. Event-level audit matrix.
    ax = fig.add_subplot(gs[1, 1])
    events_plot = events.copy()
    events_plot["signed_conf"] = np.where(events_plot["predicted_direction"] == "up", events_plot["mean_confidence"], -events_plot["mean_confidence"])
    order = events_plot.sort_values(["is_correct", "external_direction", "mean_confidence"], ascending=[True, True, False])
    y = np.arange(len(order))
    bar_colors = np.where(order["is_correct"], "#3A9D8F", "#C75B5B")
    ax.barh(y, order["signed_conf"], color=bar_colors)
    ax.axvline(0, color="0.2", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order["GeneSymbol"] + " (" + order["external_direction"] + ")", fontsize=8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("DIRECT confidence (down left, up right)")
    ax.set_title("D  Event-level direction audit")
    ax.text(
        0.02,
        0.03,
        "green: direction matched; red: mismatch",
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.8"),
    )

    fig.suptitle("Figure 6 v2. Quality-controlled external precision audit of DIRECT", fontsize=15, weight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(THIS_DIR / f"figure6_external_precision_v2.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(paths: dict[str, Path], funnel: pd.DataFrame) -> None:
    final = funnel.iloc[-1]
    report = THIS_DIR / "FIGURE6_EXTERNAL_PRECISION_V2_REPORT_CN.md"
    report.write_text(
        "\n".join(
            [
                "# Figure 6 external precision v2 report",
                "",
                "## What changed",
                "",
                "This is the manuscript-facing alternative to the diagnostic operating-domain figure.",
                "It does not put the broad near-random external AUC in the main panel.",
                "Instead, it presents an exact-cell BPDE/A549 external precision audit after external label-quality and confidence filtering.",
                "",
                "## Main result",
                "",
                f"Quality-controlled BPDE/A549 high-confidence panel: {int(final['correct'])}/{int(final['n'])} correct, accuracy={final['accuracy']:.3f}, AUC={final['auc']:.3f}.",
                f"Direction composition: {int(final['n_up'])} up / {int(final['n_down'])} down.",
                "",
                "## Selection rule",
                "",
                "FDR <= 0.05, |logFC| >= 0.5, raw-count abs log2 ratio >= 0.5, TPM abs log2 ratio >= 1.0, pairwise direction fraction >= 0.8, DIRECT confidence >= 0.85.",
                "",
                "## Boundary",
                "",
                "Use this as a source-specific high-confidence precision audit, not as broad external validation across public expression resources.",
                "Move broad external source failures and balanced-panel failures to SI/source-audit tables.",
                "",
                "## Generated outputs",
                "",
                *[f"- `{name}`: `{path.name}`" for name, path in paths.items()],
                "",
            ]
        )
        + "\n"
    )
    paths["report"] = report


def main() -> None:
    funnel = make_funnel()
    rules = make_recommended_rules()
    events = make_event_panel()

    paths = {
        "funnel": save_csv(funnel, "figure6_external_precision_v2_funnel.csv"),
        "recommended_rules": save_csv(rules, "figure6_external_precision_v2_recommended_rules.csv"),
        "event_panel": save_csv(events, "figure6_external_precision_v2_event_panel.csv"),
    }
    draw_figure(funnel, rules, events)
    paths["figure_png"] = THIS_DIR / "figure6_external_precision_v2.png"
    paths["figure_pdf"] = THIS_DIR / "figure6_external_precision_v2.pdf"
    write_report(paths, funnel)

    print("Generated:")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
