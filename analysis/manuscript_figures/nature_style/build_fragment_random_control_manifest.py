#!/usr/bin/env python3
"""Build a run manifest for the exclude-selected fragment-control variant."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01")
CHECKPOINT_ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6")
SUMMARY_GLOB = "cv5_explain/*/fold*/outputs/val_fragment_occlusion_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched_summary.json"
OUT_DIR = ROOT / "figures" / "figure4_faithfulness"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_summary_files() -> list[Path]:
    files = sorted(SUMMARY_ROOT.glob(SUMMARY_GLOB))
    if not files:
        raise FileNotFoundError(f"no summary files matched {SUMMARY_ROOT / SUMMARY_GLOB}")
    return files


def load_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in find_summary_files():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        parts = path.parts
        cell = parts[parts.index("cv5_explain") + 1]
        fold = next(int(part[4:]) for part in parts if part.startswith("fold") and part[4:].isdigit())
        checkpoint = Path(payload["checkpoint"])
        if not checkpoint.is_absolute():
            checkpoint = CHECKPOINT_ROOT / checkpoint
        meta = Path(str(checkpoint) + ".meta.json")
        suggested_out_dir = str(
            ROOT / "fragment_random_control_sensitivity" / "exclude_selected_full" / cell / f"fold{fold}"
        )
        rows.append(
            {
                "cell": cell,
                "fold": str(fold),
                "summary_path": str(path),
                "checkpoint": str(checkpoint),
                "meta": str(meta),
                "meta_exists": str(meta.exists()),
                "suggested_out_dir": suggested_out_dir,
            }
        )
    return rows


def write_csv(rows: list[dict[str, str]]) -> Path:
    path = OUT_DIR / "table7_fragment_random_control_run_manifest.csv"
    fieldnames = ["cell", "fold", "summary_path", "checkpoint", "meta", "meta_exists", "suggested_out_dir"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_md(rows: list[dict[str, str]], csv_path: Path) -> Path:
    path = OUT_DIR / "table7_fragment_random_control_run_manifest.md"
    lines = [
        "| cell | fold | checkpoint | meta_exists | suggested_out_dir |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["cell"],
                    row["fold"],
                    row["checkpoint"],
                    row["meta_exists"],
                    row["suggested_out_dir"],
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"CSV output: `{csv_path}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    rows = load_rows()
    csv_path = write_csv(rows)
    md_path = write_md(rows, csv_path)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
