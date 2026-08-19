#!/usr/bin/env python3
"""Summarize full exclude-selected fragment-control sensitivity results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "fragment_random_control_sensitivity" / "exclude_selected_full"
OUT_DIR = ROOT / "figures" / "figure4_faithfulness"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_NAME = "val_fragment_occlusion_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched_exclude_selected.csv"
SUMMARY_NAME = "val_fragment_occlusion_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched_exclude_selected_summary.json"


def discover_jobs() -> list[tuple[str, int, Path, Path]]:
    jobs = []
    for summary_path in sorted(BASE.glob("*/fold*/" + SUMMARY_NAME)):
        cell = summary_path.parents[1].name
        fold = int(summary_path.parent.name.replace("fold", ""))
        detail_path = summary_path.with_name(DETAIL_NAME)
        if not detail_path.exists():
            raise FileNotFoundError(detail_path)
        jobs.append((cell, fold, summary_path, detail_path))
    if len(jobs) != 20:
        raise RuntimeError(f"expected 20 jobs, found {len(jobs)}")
    return jobs


def load_summary_rows(jobs: list[tuple[str, int, Path, Path]]) -> list[dict[str, object]]:
    rows = []
    for cell, fold, summary_path, detail_path in jobs:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        base_auc = payload["metrics"]["base"]["auc"]
        selected_auc = payload["metrics"]["fragment_selected"]["auc"]
        random_auc = payload["metrics"]["fragment_random"]["auc"]
        selected_drop = payload["mean_abs_logit_drop"]["fragment_selected"]
        random_drop = payload["mean_abs_logit_drop"]["fragment_random"]
        rows.append(
            {
                "cell": cell,
                "fold": fold,
                "n_events": payload["metrics"]["base"]["n"],
                "base_auc": base_auc,
                "fragment_selected_auc": selected_auc,
                "fragment_random_auc": random_auc,
                "fragment_selected_auc_drop": base_auc - selected_auc,
                "fragment_random_auc_drop": base_auc - random_auc,
                "fragment_selected_logit_drop": selected_drop,
                "fragment_random_logit_drop": random_drop,
                "fragment_selected_minus_random_logit_drop": selected_drop - random_drop,
                "fragment_size_mean": payload["fragment_size_mean"],
                "candidate_fragment_count_mean": payload["candidate_fragment_count_mean"],
                "summary_path": str(summary_path),
                "detail_path": str(detail_path),
            }
        )
    return rows


def parse_atoms(text: str) -> tuple[int, ...]:
    if pd.isna(text) or text == "":
        return tuple()
    return tuple(sorted(int(tok) for tok in str(text).split(",") if tok != ""))


def jaccard(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def summarize_details(jobs: list[tuple[str, int, Path, Path]]) -> dict[str, object]:
    total_events = 0
    identical = 0
    selected_gt_random = 0
    selected_drop_sum = 0.0
    random_drop_sum = 0.0
    jaccard_sum = 0.0
    same_size = 0
    random_path_counts: dict[str, int] = {}
    for _, _, _, detail_path in jobs:
        df = pd.read_csv(detail_path)
        total_events += len(df)
        selected_drop_sum += float(df["fragment_selected_abs_drop"].sum())
        random_drop_sum += float(df["fragment_random_abs_drop"].sum())
        selected_gt_random += int((df["fragment_selected_abs_drop"] > df["fragment_random_abs_drop"]).sum())
        same_size += int((df["selected_fragment_size"] == df["random_fragment_size"]).sum())
        if "random_fragment_equals_selected" in df.columns:
            identical += int(df["random_fragment_equals_selected"].astype(str).str.lower().eq("true").sum())
        else:
            identical += int((df["selected_fragment_atoms"] == df["random_fragment_atoms"]).sum())
        for value, count in df["random_fragment_path"].value_counts().items():
            random_path_counts[str(value)] = random_path_counts.get(str(value), 0) + int(count)
        selected_atoms = df["selected_fragment_atoms"].map(parse_atoms)
        random_atoms = df["random_fragment_atoms"].map(parse_atoms)
        jaccard_sum += sum(jaccard(a, b) for a, b in zip(selected_atoms, random_atoms))

    return {
        "n_events": total_events,
        "identical_selected_random": identical,
        "identical_selected_random_frac": identical / total_events,
        "size_match_frac": same_size / total_events,
        "mean_selected_abs_drop_event_weighted": selected_drop_sum / total_events,
        "mean_random_abs_drop_event_weighted": random_drop_sum / total_events,
        "mean_selected_minus_random_abs_drop_event_weighted": (selected_drop_sum - random_drop_sum) / total_events,
        "selected_gt_random_frac": selected_gt_random / total_events,
        "mean_jaccard": jaccard_sum / total_events,
        "random_fragment_path_counts": random_path_counts,
    }


def write_fold_tables(rows: list[dict[str, object]]) -> tuple[Path, Path]:
    csv_path = OUT_DIR / "table8_fragment_exclude_selected_per_fold.csv"
    md_path = OUT_DIR / "table8_fragment_exclude_selected_per_fold.md"
    fieldnames = [
        "cell",
        "fold",
        "n_events",
        "base_auc",
        "fragment_selected_auc",
        "fragment_random_auc",
        "fragment_selected_auc_drop",
        "fragment_random_auc_drop",
        "fragment_selected_logit_drop",
        "fragment_random_logit_drop",
        "fragment_selected_minus_random_logit_drop",
        "fragment_size_mean",
        "candidate_fragment_count_mean",
        "summary_path",
        "detail_path",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| cell | fold | n_events | selected_drop | random_drop | margin | selected_auc_drop | random_auc_drop |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['cell']} | {row['fold']} | {row['n_events']} | "
            f"{row['fragment_selected_logit_drop']:.6f} | {row['fragment_random_logit_drop']:.6f} | "
            f"{row['fragment_selected_minus_random_logit_drop']:.6f} | "
            f"{row['fragment_selected_auc_drop']:.6f} | {row['fragment_random_auc_drop']:.6f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def write_overall(rows: list[dict[str, object]], details: dict[str, object]) -> tuple[Path, Path, Path]:
    df = pd.DataFrame(rows)
    overall = {
        "n_folds": len(rows),
        "n_events": details["n_events"],
        "fold_mean_selected_logit_drop": float(df["fragment_selected_logit_drop"].mean()),
        "fold_mean_random_logit_drop": float(df["fragment_random_logit_drop"].mean()),
        "fold_mean_margin": float(df["fragment_selected_minus_random_logit_drop"].mean()),
        "folds_selected_gt_random": int((df["fragment_selected_minus_random_logit_drop"] > 0).sum()),
        "fold_mean_selected_auc_drop": float(df["fragment_selected_auc_drop"].mean()),
        "fold_mean_random_auc_drop": float(df["fragment_random_auc_drop"].mean()),
        **details,
    }
    csv_path = OUT_DIR / "table9_fragment_exclude_selected_overall.csv"
    md_path = OUT_DIR / "table9_fragment_exclude_selected_overall.md"
    json_path = OUT_DIR / "table9_fragment_exclude_selected_overall.json"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(overall.keys()))
        writer.writeheader()
        writer.writerow(overall)
    lines = ["| metric | value |", "| --- | ---: |"]
    for key, value in overall.items():
        if isinstance(value, dict):
            lines.append(f"| {key} | {json.dumps(value, ensure_ascii=False)} |")
        elif isinstance(value, float):
            lines.append(f"| {key} | {value:.6f} |")
        else:
            lines.append(f"| {key} | {value} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(overall, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return csv_path, md_path, json_path


def main() -> None:
    jobs = discover_jobs()
    rows = load_summary_rows(jobs)
    details = summarize_details(jobs)
    fold_csv, fold_md = write_fold_tables(rows)
    overall_csv, overall_md, overall_json = write_overall(rows, details)
    print(f"wrote {fold_csv}")
    print(f"wrote {fold_md}")
    print(f"wrote {overall_csv}")
    print(f"wrote {overall_md}")
    print(f"wrote {overall_json}")


if __name__ == "__main__":
    main()
