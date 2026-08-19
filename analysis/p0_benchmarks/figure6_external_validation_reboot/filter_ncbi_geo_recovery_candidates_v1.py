#!/usr/bin/env python3
"""Filter NCBI/GEO recovery hits into actionable Figure 6 candidates."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IN_CSV = ROOT / "figure6_ncbi_geo_recovery_v1.csv"
OUT_CSV = ROOT / "figure6_ncbi_geo_recovery_v1_actionable_candidates.csv"
OUT_SUMMARY = ROOT / "figure6_ncbi_geo_recovery_v1_actionable_summary.json"
OUT_MD = ROOT / "FIGURE6_NCBI_GEO_ACTIONABLE_CANDIDATES_V1_CN.md"


SYNONYMS = {
    "fluorouracil": ["fluorouracil", "5-fluorouracil", "5-fu", "5fu"],
    "benzo(a)pyrene": ["benzo", "pyrene", "bap", "bpde"],
    "resveratrol": ["resveratrol"],
    "estradiol": ["estradiol", "e2"],
    "fulvestrant": ["fulvestrant", "ici"],
    "curcumin": ["curcumin"],
    "paclitaxel": ["paclitaxel", "taxol"],
    "bisphenol a": ["bisphenol", "bpa"],
    "tretinoin": ["tretinoin", "retinoic", "atra"],
    "calcitriol": ["calcitriol", "vitamin d"],
    "garcinol": ["garcinol"],
}

CONTROL_TERMS = ["control", "vehicle", "dmso", "ethanol", "untreated", "0nm", "0 nm", "0um", "0 um"]


def norm(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (x or "").lower()).strip()


def contains_any(text: str, terms: list[str]) -> bool:
    t = norm(text)
    return any(norm(term) in t for term in terms if norm(term))


def compound_terms(compound: str) -> list[str]:
    parts = [p.strip().lower() for p in re.split(r"[|;/,]", compound or "") if p.strip()]
    terms: list[str] = []
    for p in parts:
        terms.extend(SYNONYMS.get(p, [p]))
    return sorted(set(terms))


def classify(row: dict[str, str]) -> tuple[str, str]:
    text = " ".join(
        [
            row.get("candidate_title", ""),
            row.get("candidate_gdstype", ""),
            row.get("candidate_sample_titles_head", ""),
            row.get("match_reasons", ""),
        ]
    )
    gdstype = norm(row.get("candidate_gdstype", ""))
    title = norm(row.get("candidate_title", ""))
    samples = row.get("candidate_sample_titles_head", "")
    n_samples = int(float(row.get("candidate_n_samples") or 0))
    score = int(float(row.get("match_score") or 0))
    reasons: list[str] = []

    is_human = "homo sapiens" in norm(row.get("candidate_taxon", ""))
    is_expression = "expression profiling" in gdstype
    bad_assay = any(x in gdstype for x in ["occupancy", "methylation", "non coding", "other"])
    single_cell_like = any(x in title + " " + gdstype for x in ["single cell", "scrna", "triomics"])
    cell_ok = contains_any(samples + " " + row.get("candidate_title", ""), [row.get("cell_line", "")])
    comp_ok = contains_any(samples + " " + row.get("candidate_title", ""), compound_terms(row.get("compound", "")))
    control_ok = contains_any(samples, CONTROL_TERMS)
    exact_pubmed = "exact_pubmed_link" in row.get("match_reasons", "")
    pubmed_elink = "pubmed_elink_gds" in row.get("search_source", "")

    if is_human:
        reasons.append("human")
    if is_expression:
        reasons.append("expression")
    if bad_assay:
        reasons.append("bad_assay")
    if single_cell_like:
        reasons.append("single_cell_like")
    if cell_ok:
        reasons.append("sample_or_title_has_cell")
    if comp_ok:
        reasons.append("sample_or_title_has_compound")
    if control_ok:
        reasons.append("sample_head_has_control")
    if exact_pubmed:
        reasons.append("exact_pubmed")
    if pubmed_elink:
        reasons.append("pubmed_elink")
    if n_samples >= 4:
        reasons.append("n_samples>=4")

    if bad_assay or not is_expression or not is_human or single_cell_like:
        return "exclude_wrong_assay_or_platform", ";".join(reasons)
    if exact_pubmed and cell_ok and comp_ok and control_ok and n_samples >= 4:
        return "ready_to_download_primary", ";".join(reasons)
    if pubmed_elink and cell_ok and comp_ok and n_samples >= 4:
        return "ready_to_download_primary", ";".join(reasons)
    if score >= 45 and cell_ok and comp_ok and control_ok and n_samples >= 4:
        return "near_ready_manual_sample_review", ";".join(reasons)
    if score >= 45 and is_expression and cell_ok and n_samples >= 4:
        return "manual_review_low_specificity", ";".join(reasons)
    return "weak_or_context_only", ";".join(reasons)


def run() -> None:
    with IN_CSV.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        action, filter_reasons = classify(row)
        row = dict(row)
        row["action_class"] = action
        row["filter_reasons"] = filter_reasons
        row["recommended_next_step"] = {
            "ready_to_download_primary": "download GEO matrix/raw files and build exact-cell DE labels",
            "near_ready_manual_sample_review": "open GEO sample table; confirm condition replicates before download",
            "manual_review_low_specificity": "manual review only; likely not main Figure 6 unless exact samples match",
            "exclude_wrong_assay_or_platform": "exclude from quantitative Figure 6; optionally note in recovery audit",
            "weak_or_context_only": "context/exclusion table only",
        }[action]
        out.append(row)

    out = sorted(
        out,
        key=lambda r: (
            {
                "ready_to_download_primary": 0,
                "near_ready_manual_sample_review": 1,
                "manual_review_low_specificity": 2,
                "exclude_wrong_assay_or_platform": 3,
                "weak_or_context_only": 4,
            }[r["action_class"]],
            -int(float(r.get("match_score") or 0)),
            int(float(r.get("input_rank") or 999)),
        ),
    )
    fieldnames = list(out[0].keys()) if out else []
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out)

    counts = Counter(r["action_class"] for r in out)
    unique_accessions = {}
    for r in out:
        unique_accessions.setdefault(r["candidate_accession"], r)

    primary = [r for r in out if r["action_class"] == "ready_to_download_primary"]
    near = [r for r in out if r["action_class"] == "near_ready_manual_sample_review"]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_rows": len(rows),
        "action_counts": dict(counts),
        "unique_accessions": len(unique_accessions),
        "primary_candidates": [
            {
                "dataset_id": r["dataset_id"],
                "pubmed_id": r["pubmed_id"],
                "cell_line": r["cell_line"],
                "compound": r["compound"],
                "accession": r["candidate_accession"],
                "title": r["candidate_title"],
                "n_samples": r["candidate_n_samples"],
                "suppfile": r["candidate_suppfile"],
                "score": r["match_score"],
                "reasons": r["filter_reasons"],
            }
            for r in primary[:20]
        ],
        "near_candidates": [
            {
                "dataset_id": r["dataset_id"],
                "pubmed_id": r["pubmed_id"],
                "cell_line": r["cell_line"],
                "compound": r["compound"],
                "accession": r["candidate_accession"],
                "title": r["candidate_title"],
                "n_samples": r["candidate_n_samples"],
                "score": r["match_score"],
                "reasons": r["filter_reasons"],
            }
            for r in near[:20]
        ],
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Figure 6 actionable GEO candidates v1",
        "",
        f"生成时间 UTC：`{summary['created_utc']}`",
        "",
        "## 结论",
        "",
        "这一步不是做模型性能，而是从 NCBI/GEO 搜索命中里筛出真正可用于外部 DE 构建的候选。",
        "",
        "## 分类统计",
        "",
        "| class | n | meaning |",
        "| --- | ---: | --- |",
    ]
    meanings = {
        "ready_to_download_primary": "可以优先下载并构建 exact-cell DE",
        "near_ready_manual_sample_review": "看起来接近可用，但需打开 GEO 样本表人工确认",
        "manual_review_low_specificity": "关键词命中，特异性不足",
        "exclude_wrong_assay_or_platform": " assay/platform 不适合二分类 DE",
        "weak_or_context_only": "只作背景或排除表",
    }
    for key, n in counts.most_common():
        md.append(f"| {key} | {n} | {meanings.get(key, '')} |")
    md.extend(["", "## Primary download candidates", "", "| PMID | cell | compound | accession | n | score | title |", "| --- | --- | --- | --- | ---: | ---: | --- |"])
    for r in primary[:20]:
        md.append(
            f"| {r['pubmed_id']} | {r['cell_line']} | {r['compound'].replace('|', '/')} | "
            f"{r['candidate_accession']} | {r['candidate_n_samples']} | {r['match_score']} | "
            f"{r['candidate_title'].replace('|', '/')} |"
        )
    md.extend(["", "## Near-ready manual review candidates", "", "| PMID | cell | compound | accession | n | score | title |", "| --- | --- | --- | --- | ---: | ---: | --- |"])
    for r in near[:20]:
        md.append(
            f"| {r['pubmed_id']} | {r['cell_line']} | {r['compound'].replace('|', '/')} | "
            f"{r['candidate_accession']} | {r['candidate_n_samples']} | {r['match_score']} | "
            f"{r['candidate_title'].replace('|', '/')} |"
        )
    md.extend(
        [
            "",
            "## 下一步",
            "",
            "1. 先处理 `ready_to_download_primary`：下载 GEO matrix/raw，确认 vehicle/control 和 treatment replicates。",
            "2. 对 `near_ready_manual_sample_review` 只做样本表复核，通过后再下载。",
            "3. 不把 `manual_review_low_specificity` 或 `weak_or_context_only` 直接用于 Figure 6 主文。",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    run()
