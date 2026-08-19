#!/usr/bin/env python3
"""Fetch PubMed/Europe PMC context for Figure 6 candidate cases.

The goal is to determine the literature context first, then decide whether a
DIRECT cell model is an exact or approximate validation context. CTD event
direction is not enough because the CTD interaction table has no structured
cell-line field.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

import pandas as pd


DEFAULT_DIR = Path(__file__).resolve().parent

TARGET_CELL_PATTERNS = {
    "A375": re.compile(r"\bA[- ]?375\b", re.I),
    "A549": re.compile(r"\bA[- ]?549\b", re.I),
    "HT29": re.compile(r"\bHT[- ]?29\b", re.I),
    "MCF7": re.compile(r"\bMCF[- ]?7\b", re.I),
}

OTHER_HUMAN_CELL_PATTERNS = {
    "BeWo": re.compile(r"\bBeWo\b", re.I),
    "HepG2": re.compile(r"\bHepG2\b", re.I),
    "HeLa": re.compile(r"\bHeLa\b", re.I),
    "HEK293": re.compile(r"\bHEK[- ]?293\b", re.I),
    "Jurkat": re.compile(r"\bJurkat\b", re.I),
    "HCT116": re.compile(r"\bHCT[- ]?116\b", re.I),
    "Caco2": re.compile(r"\bCaco[- ]?2\b", re.I),
    "THP1": re.compile(r"\bTHP[- ]?1\b", re.I),
    "HUVEC": re.compile(r"\bHUVEC\b", re.I),
    "HaCaT": re.compile(r"\bHaCaT\b", re.I),
    "SHSY5Y": re.compile(r"\bSH[- ]?SY5Y\b", re.I),
    "MCF10A": re.compile(r"\bMCF[- ]?10A\b", re.I),
    "T47D": re.compile(r"\bT[- ]?47D\b", re.I),
    "Ishikawa": re.compile(r"\bIshikawa\b", re.I),
    "LNCaP": re.compile(r"\bLNCaP\b", re.I),
    "PC3": re.compile(r"\bPC[- ]?3\b", re.I),
    "U2OS": re.compile(r"\bU[- ]?2OS\b", re.I),
}

HUMAN_TISSUE_PAT = re.compile(
    r"\b(human|patients?|donors?|primary)\b.*\b(tissue|placenta|blood|serum|"
    r"monocyte|macrophage|lymphocyte|fibroblast|epithelial|endothelial|"
    r"hepatocyte|keratinocyte|trophoblast|cell[s]?)\b",
    re.I | re.S,
)
ANIMAL_PAT = re.compile(r"\b(mouse|mice|rat|rats|murine|zebrafish|porcine|bovine)\b", re.I)


def split_pmids(value: object) -> list[str]:
    if pd.isna(value):
        return []
    out = []
    for raw in str(value).replace(",", "|").split("|"):
        token = raw.strip()
        if not token:
            continue
        # pandas may coerce a PMID column to float when read from CSV.
        if re.fullmatch(r"\d+\.0", token):
            token = token[:-2]
        elif re.fullmatch(r"\d+\.\d+", token):
            token = str(int(float(token)))
        out.append(token)
    return out


def fetch_epmc(pmid: str, timeout: int = 20) -> dict:
    query = urllib.parse.urlencode(
        {
            "query": f"EXT_ID:{pmid}",
            "format": "json",
            "resultType": "core",
            "pageSize": "1",
        }
    )
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{query}"
    result = subprocess.run(
        ["curl", "-sS", "--max-time", str(timeout), url],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    results = payload.get("resultList", {}).get("result", [])
    return results[0] if results else {"pmid": pmid}


def flatten_mesh(item: dict) -> str:
    mesh = item.get("meshHeadingList", {}).get("meshHeading", [])
    names = []
    for entry in mesh:
        name = entry.get("descriptorName")
        if name:
            names.append(name)
    return "|".join(names)


def flatten_keywords(item: dict) -> str:
    keywords = item.get("keywordList", {}).get("keyword", [])
    if isinstance(keywords, list):
        return "|".join(str(x) for x in keywords)
    return str(keywords)


def detect_context(text: str, target_cell: str | None = None) -> dict:
    target_hits = [
        name for name, pattern in TARGET_CELL_PATTERNS.items() if pattern.search(text)
    ]
    other_hits = [
        name for name, pattern in OTHER_HUMAN_CELL_PATTERNS.items() if pattern.search(text)
    ]
    exact = bool(target_cell and target_cell in target_hits)
    if exact:
        context_class = "exact_direct_cell"
    elif target_hits:
        context_class = "other_direct_cell"
    elif other_hits:
        context_class = "other_human_cell_line"
    elif HUMAN_TISSUE_PAT.search(text):
        context_class = "human_primary_or_tissue"
    elif ANIMAL_PAT.search(text):
        context_class = "animal_or_mixed"
    else:
        context_class = "unknown_from_title_abstract"
    return {
        "detected_direct_cells": "|".join(target_hits),
        "detected_other_human_cells": "|".join(other_hits),
        "context_class": context_class,
        "exact_target_cell_match": exact,
    }


def load_epmc_cache_file(cache_dir: Path, pmid: str) -> dict | None:
    path = cache_dir / f"{pmid}.json"
    if not path.exists() or path.stat().st_size == 0:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("resultList", {}).get("result", [])
    return results[0] if results else {"pmid": pmid}


def build_records(
    cases: pd.DataFrame, cache_path: Path, cache_dir: Path, sleep_s: float
) -> pd.DataFrame:
    cache: dict[str, dict] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    rows = []
    for _, case in cases.iterrows():
        pmids = split_pmids(case.get("PubMedIDs", ""))
        for pmid in pmids:
            item = load_epmc_cache_file(cache_dir, pmid)
            if item is not None:
                cache[pmid] = item
            elif pmid not in cache:
                try:
                    cache[pmid] = fetch_epmc(pmid)
                    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                    time.sleep(sleep_s)
                except Exception as exc:  # noqa: BLE001
                    cache[pmid] = {"pmid": pmid, "fetch_error": str(exc)}
            item = cache[pmid]
            title = item.get("title", "")
            abstract = item.get("abstractText", "")
            mesh = flatten_mesh(item)
            keywords = flatten_keywords(item)
            text = " ".join([title, abstract, mesh, keywords])
            context = detect_context(text, str(case.get("cell", "")))
            rows.append(
                {
                    "case_no": case.get("case_no"),
                    "cell": case.get("cell", ""),
                    "ChemicalName": case.get("ChemicalName", ""),
                    "GeneSymbol": case.get("GeneSymbol", ""),
                    "external_direction": case.get("external_direction", ""),
                    "cell_confidence": case.get("cell_confidence", ""),
                    "gene_selectivity_ratio": case.get("gene_selectivity_ratio", ""),
                    "fragment_selectivity_ratio": case.get("fragment_selectivity_ratio", ""),
                    "joint_selectivity_ratio": case.get("joint_selectivity_ratio", ""),
                    "pmid": pmid,
                    "doi": item.get("doi", ""),
                    "title": title,
                    "journal": item.get("journalTitle", ""),
                    "pubYear": item.get("pubYear", ""),
                    "abstract": abstract,
                    "mesh_terms": mesh,
                    "keywords": keywords,
                    "chemical_mentioned_in_abstract": str(case.get("ChemicalName", "")).lower()
                    in text.lower(),
                    "gene_mentioned_in_abstract": str(case.get("GeneSymbol", "")).lower()
                    in text.lower(),
                    "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "doi_url": f"https://doi.org/{item.get('doi', '')}" if item.get("doi") else "",
                    **context,
                }
            )
    return pd.DataFrame(rows)


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    def join_unique(values: pd.Series) -> str:
        vals = sorted({str(v) for v in values.dropna() if str(v)})
        return "|".join(vals)

    exact_or_related = {
        "exact_direct_cell",
        "other_direct_cell",
        "other_human_cell_line",
        "human_primary_or_tissue",
    }
    records = records.copy()
    records["is_human_relevant_context"] = records["context_class"].isin(exact_or_related)
    records["is_exact_context"] = records["context_class"].eq("exact_direct_cell")
    summary = (
        records.groupby(
            [
                "case_no",
                "cell",
                "ChemicalName",
                "GeneSymbol",
                "external_direction",
            ],
            dropna=False,
        )
        .agg(
            n_pmids=("pmid", "nunique"),
            n_exact_cell_pmids=("is_exact_context", "sum"),
            n_human_relevant_pmids=("is_human_relevant_context", "sum"),
            context_classes=("context_class", join_unique),
            detected_direct_cells=("detected_direct_cells", join_unique),
            detected_other_human_cells=("detected_other_human_cells", join_unique),
            example_titles=("title", lambda x: " || ".join(list(x.dropna().astype(str))[:3])),
            pubmed_urls=("pubmed_url", lambda x: "|".join(list(x.dropna().astype(str))[:5])),
            cell_confidence=("cell_confidence", "first"),
            gene_selectivity_ratio=("gene_selectivity_ratio", "first"),
            fragment_selectivity_ratio=("fragment_selectivity_ratio", "first"),
            joint_selectivity_ratio=("joint_selectivity_ratio", "first"),
        )
        .reset_index()
    )
    summary["literature_context_status"] = pd.cut(
        summary["n_exact_cell_pmids"],
        bins=[-1, 0, 999999],
        labels=["no_exact_cell_in_title_abstract", "exact_cell_supported"],
    ).astype(str)
    summary.loc[
        (summary["n_exact_cell_pmids"].eq(0))
        & (summary["n_human_relevant_pmids"].gt(0)),
        "literature_context_status",
    ] = "human_context_not_exact_cell"
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_DIR / "figure6_full_ctd_cell_specific_case_candidates.csv",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_DIR / "epmc_json_cache")
    parser.add_argument("--sleep", type=float, default=0.12)
    parser.add_argument(
        "--tiers",
        default="cell_strong_dual,cell_dual_supportive,cell_transcript_strong",
        help="Comma-separated cell_case_tier values to audit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = pd.read_csv(args.cases)
    tiers = {x.strip() for x in args.tiers.split(",") if x.strip()}
    if "cell_case_tier" in cases.columns:
        cases = cases[cases["cell_case_tier"].isin(tiers)].copy()
    cache_path = args.out_dir / "figure6_pubmed_epmc_cache.json"
    records = build_records(cases, cache_path, args.cache_dir, args.sleep)
    summary = summarize(records)

    records_path = args.out_dir / "figure6_full_ctd_pubmed_context_records_cell_cases.csv"
    summary_path = args.out_dir / "figure6_full_ctd_pubmed_context_summary_by_cell_case.csv"
    records.to_csv(records_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(
        json.dumps(
            {
                "input_cases": int(cases.shape[0]),
                "pubmed_records": int(records.shape[0]),
                "summary_rows": int(summary.shape[0]),
                "exact_cell_supported_cases": int(
                    summary["literature_context_status"].eq("exact_cell_supported").sum()
                ),
                "human_context_not_exact_cell_cases": int(
                    summary["literature_context_status"].eq(
                        "human_context_not_exact_cell"
                    ).sum()
                ),
                "outputs": {
                    "records": str(records_path),
                    "summary": str(summary_path),
                    "cache": str(cache_path),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
