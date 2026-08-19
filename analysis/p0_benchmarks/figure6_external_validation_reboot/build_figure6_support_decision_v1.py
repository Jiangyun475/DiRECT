#!/usr/bin/env python3
"""Build a decision table for what can support Figure 6."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "figure6_external_validation"
REDESIGN = ROOT.parent / "figure6_redesign_storyboard/clean_balanced_external_de_panel"

OUT_CSV = ROOT / "figure6_reboot_support_decision_v1.csv"
OUT_MD = ROOT / "FIGURE6_REBOOT_SUPPORT_DECISION_V1_CN.md"
OUT_JSON = ROOT / "figure6_reboot_support_decision_v1_summary.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    rows = []

    bpde_tiers = pd.read_csv(ROOT / "figure6_reboot_v2_bpde_clean_label_sensitivity_tiers.csv")
    larger = read_json(ROOT / "figure6_reboot_v2_bpde_larger_panel_options_summary.json")
    balanced = pd.read_csv(ROOT / "figure6_reboot_v2_bpde_balanced_panel_summary.csv")

    clean_balanced_summary = read_json(REDESIGN / "figure6_clean_balanced_external_de_panel_v1_summary.json")
    gse91395 = read_json(OLD / "figure6_external_de_gse91395_mcf7_tsa_direct_pilot_prediction_summary.json")
    gse26917 = read_json(OLD / "figure6_external_de_gse26917_mcf7_bap_four_contrasts_direct_prediction_summary.json")
    ctd = read_json(OLD / "figure6_clean_ctd_auc_summary_v1.json")

    def add(route: str, n: int, metric: str, value: str, verdict: str, role: str, caveat: str) -> None:
        rows.append(
            {
                "route": route,
                "n": n,
                "metric": metric,
                "value": value,
                "verdict": verdict,
                "recommended_role": role,
                "caveat": caveat,
            }
        )

    pick = larger["picked_panel_thresholds"]
    add(
        "A549/BPDE clean-label high-confidence precision panel",
        int(pick["n"]),
        "accuracy/AUC",
        f"{pick['correct']:.0f}/{pick['n']:.0f} = {pick['accuracy']:.3f}; AUC={pick['auc']:.3f}",
        "usable_with_boundary",
        "main Figure 6 precision audit, not benchmark",
        "down-heavy: 2 up / 16 down; threshold-selected",
    )

    for _, r in bpde_tiers.iterrows():
        if r["tier"] in ["all_957", "FDR05_abslogFC10"]:
            add(
                f"A549/BPDE tier: {r['tier']}",
                int(r["n"]),
                "accuracy/AUC",
                f"{r['accuracy']:.3f}; AUC={r['roc_auc']:.3f}",
                "diagnostic",
                "show label-strength sensitivity",
                "not a success benchmark",
            )

    for _, r in balanced.iterrows():
        add(
            f"A549/BPDE balanced audit: {r['panel']}",
            int(r["n"]),
            "accuracy/AUC",
            f"{r['correct']}/{r['n']} = {r['accuracy']:.3f}; AUC={r['auc']:.3f}",
            "failure_diagnostic",
            "SI or small main-panel warning",
            "balanced audit weak; exposes non-generalization",
        )

    add(
        "Clean balanced exact-cell external DE panel",
        int(clean_balanced_summary["panel_l1000_n"]),
        "accuracy",
        "47/100 = 0.470",
        "not_usable_as_success",
        "SI failure-mode audit",
        "balanced up/down but only 3 chemicals and near-random performance",
    )

    add(
        "GSE91395 MCF7/TSA full pilot",
        int(gse91395["n_events"]),
        "aggregate direction match",
        f"{gse91395['aggregate_direction_match_rate']:.3f}",
        "not_usable_as_success",
        "SI dataset-level failure",
        "pilot labels; structure/key issue; near-random",
    )

    add(
        "GSE26917 MCF7/BaP four contrasts",
        int(gse26917["n_events"]),
        "aggregate direction match",
        f"{gse26917['aggregate_direction_match_rate']:.3f}",
        "not_usable_as_success",
        "SI dataset-level failure",
        "processed microarray; very weak external support",
    )

    ctd_main = ctd["main_metrics"][0]
    add(
        "CTD clean direct-label audit",
        int(ctd_main["n"]),
        "AUROC/accuracy",
        f"AUC={ctd_main['auroc']:.3f}; acc={ctd_main['accuracy']:.3f}",
        "not_usable_as_success",
        "SI large-scale label-mismatch audit",
        "CTD is not cell-line-specific expression benchmark",
    )

    add(
        "High-confidence correct external cases",
        18,
        "case count",
        "balanced-ish correct queue: 10 down / 8 up",
        "usable_for_explanation_only",
        "main Figure 6 representative explanation audit",
        "selected after observing correctness; do not use as accuracy",
    )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    summary = {
        "recommended_main_figure6_story": [
            "External data stress test shows full balanced external benchmark is not solved.",
            "A predefined A549/BPDE clean-label high-confidence precision panel shows 15/18 supported nominations.",
            "Balanced external audits and CTD/GSE broad audits are reported as failure-mode diagnostics.",
            "Main biological/explanation value comes from perturbation-faithful explanation audit on manually reviewed correct cases.",
        ],
        "decision_table": str(OUT_CSV),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Figure 6 support decision v1",
        "",
        "## Bottom Line",
        "",
        "Figure 6 should not be designed as a broad external accuracy success figure. The tested external benchmarks are near-random when balanced or broadened. The defensible design is an external audit figure: show the failure honestly, then show where DIRECT has a narrow high-confidence precision operating domain, and use those cases for explanation faithfulness.",
        "",
        "## Tested Routes",
        "",
        "| route | n | metric | value | verdict | recommended role | caveat |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for _, r in out.iterrows():
        md.append(
            f"| {r['route']} | {r['n']} | {r['metric']} | {r['value']} | {r['verdict']} | {r['recommended_role']} | {r['caveat']} |"
        )
    md.extend(
        [
            "",
            "## Recommended New Figure 6",
            "",
            "A. External data QC and task mismatch: show data sources and that the balanced clean external panel is near random.",
            "",
            "B. Operating-domain precision audit: show A549/BPDE clean-label high-confidence tier, including the 15/18 panel, but label it as precision audit rather than benchmark.",
            "",
            "C. Failure-mode panel: show balanced audit and high-confidence wrong cases, especially stable external down but DIRECT up cases.",
            "",
            "D. Explanation audit: choose 4-6 manually reviewed correct cases, balanced by direction when possible, and run selected-vs-non-overlap-random masking. This is the positive model-facing evidence.",
            "",
            "## Manuscript Boundary",
            "",
            "Do not write external accuracy 80%+. Write: DIRECT has a narrow high-confidence external precision operating domain, while broad exact-cell external DE exposes dataset/task mismatch.",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
