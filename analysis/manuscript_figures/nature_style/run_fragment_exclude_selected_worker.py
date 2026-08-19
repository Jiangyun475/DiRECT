#!/usr/bin/env python3
"""Run a shard of the exclude-selected fragment-control jobs."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "figures" / "figure4_faithfulness" / "table7_fragment_random_control_run_manifest.csv"
RUN_SCRIPT = ROOT / "scripts" / "run_fragment_occlusion_exclude_selected.py"
PYTHON = Path("/home/jiangyun/miniconda3/envs/Rdpy310/bin/python")
SUMMARY_NAME = "val_fragment_occlusion_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched_exclude_selected_summary.json"


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--worker_id", type=int, required=True)
    parser.add_argument("--total_workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--use_amp", action="store_true", default=True)
    parser.add_argument(
        "--log_dir",
        type=Path,
        default=ROOT / "fragment_random_control_sensitivity" / "logs" / "exclude_selected_full",
    )
    return parser.parse_args(argv)


def run_job(row: dict[str, str], args: argparse.Namespace) -> dict[str, object]:
    cell = row["cell"]
    fold = row["fold"]
    out_dir = Path(row["suggested_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / SUMMARY_NAME
    log_dir = args.log_dir / f"gpu{args.gpu}"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cell}_fold{fold}.log"

    if summary_path.exists() and not args.force:
        return {
            "cell": cell,
            "fold": fold,
            "status": "skipped_existing",
            "summary_path": str(summary_path),
            "log_path": str(log_path),
        }

    cmd = [
        str(PYTHON),
        str(RUN_SCRIPT),
        "--ckpt",
        row["checkpoint"],
        "--meta",
        row["meta"],
        "--device",
        f"cuda:{args.gpu}",
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--out_dir",
        str(out_dir),
    ]
    if args.use_amp:
        cmd.append("--use_amp")

    if args.dry_run:
        return {
            "cell": cell,
            "fold": fold,
            "status": "dry_run",
            "command": cmd,
            "summary_path": str(summary_path),
            "log_path": str(log_path),
        }

    started = time.time()
    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write("COMMAND: " + " ".join(cmd) + "\n\n")
        log_handle.flush()
        proc = subprocess.run(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
    elapsed = time.time() - started
    status = "complete" if proc.returncode == 0 else "failed"
    return {
        "cell": cell,
        "fold": fold,
        "status": status,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "summary_path": str(summary_path),
        "log_path": str(log_path),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    rows = load_manifest(args.manifest)
    assigned = [row for idx, row in enumerate(rows) if idx % args.total_workers == args.worker_id]
    status_dir = ROOT / "fragment_random_control_sensitivity" / "status"
    status_dir.mkdir(parents=True, exist_ok=True)
    status_path = status_dir / f"exclude_selected_worker{args.worker_id}_gpu{args.gpu}.jsonl"

    print(f"worker={args.worker_id} gpu={args.gpu} jobs={len(assigned)}")
    failures = 0
    with status_path.open("w", encoding="utf-8") as status_handle:
        for row in assigned:
            result = run_job(row, args)
            status_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            status_handle.flush()
            print(json.dumps(result, ensure_ascii=False))
            if result["status"] == "failed":
                failures += 1
                break
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
