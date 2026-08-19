#!/usr/bin/env python3
"""Build direction-balanced external audit panels for Figure 6 reboot.

The goal is diagnostic: test whether the high clean-label result survives when
up/down labels are balanced without selecting by correctness.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
EVENTS = ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_events.csv"

OUT_SUMMARY = ROOT / "figure6_reboot_v2_bpde_balanced_panel_summary.csv"
OUT_STRICT = ROOT / "figure6_reboot_v2_bpde_balanced_panel_strict_both_raw_conf85.csv"
OUT_TPM = ROOT / "figure6_reboot_v2_bpde_balanced_panel_tpm_primary_conf85.csv"
OUT_JSON = ROOT / "figure6_reboot_v2_bpde_balanced_panel_summary.json"
OUT_MD = ROOT / "FIGURE6_REBOOT_V2_BALANCED_PANEL_DIAGNOSIS_CN.md"


def summarize(panel: pd.DataFrame, name: str, pool_up: int, pool_down: int) -> dict[str, object]:
    y = (panel["external_direction"] == "up").astype(int)
    pred = (panel["predicted_direction"] == "up").astype(int)
    out = {
        "panel": name,
        "pool_up": int(pool_up),
        "pool_down": int(pool_down),
        "n": int(len(panel)),
        "n_up": int((panel["external_direction"] == "up").sum()),
        "n_down": int((panel["external_direction"] == "down").sum()),
        "pred_up": int((panel["predicted_direction"] == "up").sum()),
        "pred_down": int((panel["predicted_direction"] == "down").sum()),
        "correct": int(panel["is_correct"].sum()),
        "accuracy": float(panel["is_correct"].mean()) if len(panel) else float("nan"),
    }
    out["auc"] = float(roc_auc_score(y, panel["mean_prob_up"])) if len(set(y)) == 2 else float("nan")
    return out


def select_balanced(df: pd.DataFrame, mask: pd.Series) -> tuple[pd.DataFrame, int, int]:
    sub = df.loc[mask].copy()
    ups = sub[sub["external_direction"] == "up"].sort_values("mean_confidence", ascending=False)
    downs = sub[sub["external_direction"] == "down"].sort_values("mean_confidence", ascending=False)
    k = min(len(ups), len(downs))
    panel = pd.concat([ups.head(k), downs.head(k)], ignore_index=True)
    panel = panel.sort_values(["external_direction", "mean_confidence"], ascending=[False, False])
    return panel, len(ups), len(downs)


def add_manual_cols(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    for col in ["manual_de_confirmed", "manual_structure_confirmed", "manual_literature_confirmed", "manual_notes"]:
        out[col] = ""
    cols = [
        "manual_de_confirmed",
        "manual_structure_confirmed",
        "manual_literature_confirmed",
        "manual_notes",
        "source_event_id",
        "source_row_id",
        "GeneSymbol",
        "GeneID_std",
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
        "ChemicalName",
        "standard_inchikey",
        "smiles",
        "source_accession",
        "source_pmid",
        "event_key_v2_sha256",
    ]
    return out[cols]


def main() -> None:
    df = pd.read_csv(EVENTS)

    strict_mask = (
        (df["FDR"] <= 0.05)
        & (df["logFC"].abs() >= 0.5)
        & (df["mean_confidence"] >= 0.85)
        & df["raw_direction_consistent"]
        & (df["counts_pairwise_external_direction_fraction"] >= 0.8)
        & (df["tpm_pairwise_external_direction_fraction"] >= 0.8)
        & (df["counts_mean_log2_ratio"].abs() >= 0.5)
        & (df["tpm_mean_log2_ratio"].abs() >= 0.5)
    )

    tpm_mask = (
        (df["FDR"] <= 0.05)
        & (df["logFC"].abs() >= 0.5)
        & (df["mean_confidence"] >= 0.85)
        & (df["tpm_mean_log2_ratio"].abs() >= 0.5)
        & (df["tpm_pairwise_external_direction_fraction"] >= 0.8)
        & df["tpm_mean_direction_matches_external"]
        & df["tpm_median_direction_matches_external"]
    )

    strict_panel, strict_up, strict_down = select_balanced(df, strict_mask)
    tpm_panel, tpm_up, tpm_down = select_balanced(df, tpm_mask)

    add_manual_cols(strict_panel).to_csv(OUT_STRICT, index=False)
    add_manual_cols(tpm_panel).to_csv(OUT_TPM, index=False)

    summaries = [
        summarize(strict_panel, "strict_both_raw_conf85_balanced", strict_up, strict_down),
        summarize(tpm_panel, "tpm_primary_conf85_balanced", tpm_up, tpm_down),
    ]
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    OUT_JSON.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Balanced external audit diagnosis",
        "",
        "## 结论",
        "",
        "均衡 up/down 后，结果明显变弱。因此 18 条 down-dominated 面板不能作为单独的泛化成功证据。",
        "",
        "## 面板结果",
        "",
        "| panel | pool up/down | selected up/down | predicted up/down | correct | accuracy | AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        md.append(
            "| {panel} | {pool_up}/{pool_down} | {n_up}/{n_down} | {pred_up}/{pred_down} | {correct}/{n} | {accuracy:.3f} | {auc:.3f} |".format(
                **s
            )
        )
    md.extend(
        [
            "",
            "## 解释",
            "",
            "严格 counts+TPM 同时支持时，up 候选池只有 3 条；这说明强 QC 会系统性留下 down-heavy 外部标签。",
            "如果放松为 TPM-primary，可以得到 6 up + 6 down，但 top-confidence balanced accuracy 只有 7/12。",
            "所以外部部分更适合讲成：高置信 clean-label precision audit + balanced failure-mode audit，而不是单一 balanced benchmark。",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
