#!/usr/bin/env python3
"""Audit fragment random-control design without changing the main result.

This script reads the existing cv5 fragment-occlusion outputs, quantifies how
often the matched-random fragment is identical to the selected fragment, and
writes a compact fact table for the manuscript record.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PIPELINE6 = Path("/home/data/jiangyun/cgi_data_pipeline6/main_model_exp15_01")
SOURCE_GLOB = "cv5_explain/*/fold*/outputs/val_fragment_occlusion_normalized_attention_spectrum_abs_mean_sqrt_size_candidate_matched.csv"
OUT_DIR = ROOT / "figures" / "figure4_faithfulness"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AuditStats:
    scope: str
    n_events: int
    identical_selected_random: int
    identical_selected_random_frac: float
    size_match_frac: float
    mean_selected_size: float
    mean_random_size: float
    mean_selected_abs_drop: float
    mean_random_abs_drop: float
    mean_selected_minus_random_abs_drop: float
    selected_gt_random_frac: float
    mean_jaccard: float
    median_jaccard: float


def parse_atoms(text: str) -> tuple[int, ...]:
    text = (text or "").strip()
    if not text:
        return tuple()
    return tuple(sorted(int(tok) for tok in text.split(",") if tok != ""))


def jaccard(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return float(inter / union) if union else 0.0


def find_source_files() -> list[Path]:
    files = sorted(PIPELINE6.glob(SOURCE_GLOB))
    if not files:
        raise FileNotFoundError(f"no source files matched {PIPELINE6 / SOURCE_GLOB}")
    return files


def iter_rows():
    for path in find_source_files():
        cell = path.parts[path.parts.index("cv5_explain") + 1]
        fold = None
        for part in path.parts:
            if part.startswith("fold") and part[4:].isdigit():
                fold = int(part[4:])
                break
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                selected_atoms = parse_atoms(row.get("selected_fragment_atoms", ""))
                random_atoms = parse_atoms(row.get("random_fragment_atoms", ""))
                yield {
                    "cell": cell,
                    "fold": fold,
                    "selected_atoms": selected_atoms,
                    "random_atoms": random_atoms,
                    "selected_size": int(row.get("selected_fragment_size", len(selected_atoms)) or 0),
                    "random_size": int(row.get("random_fragment_size", len(random_atoms)) or 0),
                    "selected_drop": float(row.get("fragment_selected_abs_drop", "nan")),
                    "random_drop": float(row.get("fragment_random_abs_drop", "nan")),
                }


def summarize(rows: list[dict[str, object]], scope: str) -> AuditStats:
    n_events = len(rows)
    selected_sizes = np.array([int(r["selected_size"]) for r in rows], dtype=float)
    random_sizes = np.array([int(r["random_size"]) for r in rows], dtype=float)
    selected_drop = np.array([float(r["selected_drop"]) for r in rows], dtype=float)
    random_drop = np.array([float(r["random_drop"]) for r in rows], dtype=float)
    selected_atoms = [r["selected_atoms"] for r in rows]
    random_atoms = [r["random_atoms"] for r in rows]
    identical = np.array([sa == ra for sa, ra in zip(selected_atoms, random_atoms)], dtype=bool)
    same_size = np.array([int(r["selected_size"]) == int(r["random_size"]) for r in rows], dtype=bool)
    jac = np.array([jaccard(sa, ra) for sa, ra in zip(selected_atoms, random_atoms)], dtype=float)

    return AuditStats(
        scope=scope,
        n_events=n_events,
        identical_selected_random=int(identical.sum()),
        identical_selected_random_frac=float(identical.mean()) if n_events else 0.0,
        size_match_frac=float(same_size.mean()) if n_events else 0.0,
        mean_selected_size=float(selected_sizes.mean()) if n_events else 0.0,
        mean_random_size=float(random_sizes.mean()) if n_events else 0.0,
        mean_selected_abs_drop=float(selected_drop.mean()) if n_events else 0.0,
        mean_random_abs_drop=float(random_drop.mean()) if n_events else 0.0,
        mean_selected_minus_random_abs_drop=float((selected_drop - random_drop).mean()) if n_events else 0.0,
        selected_gt_random_frac=float((selected_drop > random_drop).mean()) if n_events else 0.0,
        mean_jaccard=float(jac.mean()) if n_events else 0.0,
        median_jaccard=float(np.median(jac)) if n_events else 0.0,
    )


def make_scope_rows(rows: list[dict[str, object]]) -> list[AuditStats]:
    out = [summarize(rows, "overall")]
    by_cell: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_cell[str(row["cell"])].append(row)
    for cell in ["A375", "A549", "HT29", "MCF7"]:
        if cell in by_cell:
            out.append(summarize(by_cell[cell], cell))
    identical_rows = [row for row in rows if row["selected_atoms"] == row["random_atoms"]]
    nonidentical_rows = [row for row in rows if row["selected_atoms"] != row["random_atoms"]]
    out.append(summarize(identical_rows, "identical_selected_random"))
    out.append(summarize(nonidentical_rows, "nonidentical_selected_random"))
    return out


def write_csv(stats: list[AuditStats]) -> Path:
    path = OUT_DIR / "table6_fragment_random_control_overlap_audit.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(stats[0]).keys()))
        writer.writeheader()
        for stat in stats:
            writer.writerow(asdict(stat))
    return path


def write_md(stats: list[AuditStats], source_files: list[Path], csv_path: Path) -> Path:
    path = OUT_DIR / "table6_fragment_random_control_overlap_audit.md"
    lines = [
        "| scope | n_events | identical_selected_random | identical_selected_random_frac | size_match_frac | mean_selected_size | mean_random_size | mean_selected_abs_drop | mean_random_abs_drop | mean_selected_minus_random_abs_drop | selected_gt_random_frac | mean_jaccard | median_jaccard |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stat in stats:
        lines.append(
            "| "
            + " | ".join(
                [
                    stat.scope,
                    str(stat.n_events),
                    str(stat.identical_selected_random),
                    f"{stat.identical_selected_random_frac:.6f}",
                    f"{stat.size_match_frac:.6f}",
                    f"{stat.mean_selected_size:.6f}",
                    f"{stat.mean_random_size:.6f}",
                    f"{stat.mean_selected_abs_drop:.6f}",
                    f"{stat.mean_random_abs_drop:.6f}",
                    f"{stat.mean_selected_minus_random_abs_drop:.6f}",
                    f"{stat.selected_gt_random_frac:.6f}",
                    f"{stat.mean_jaccard:.6f}",
                    f"{stat.median_jaccard:.6f}",
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Source files:",
    ]
    for src in source_files:
        lines.append(f"- `{src}`")
    lines += [
        "",
        f"CSV output: `{csv_path}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_json(stats: list[AuditStats], source_files: list[Path]) -> Path:
    path = OUT_DIR / "table6_fragment_random_control_overlap_audit_summary.json"
    payload = {
        "source_files": [str(p) for p in source_files],
        "rows": [asdict(stat) for stat in stats],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main() -> None:
    source_files = find_source_files()
    rows = list(iter_rows())
    stats = make_scope_rows(rows)
    csv_path = write_csv(stats)
    md_path = write_md(stats, source_files, csv_path)
    json_path = write_json(stats, source_files)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
