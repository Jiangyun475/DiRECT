#!/usr/bin/env python3
"""Recover GEO/SRA accessions for Figure 6 external-validation candidates.

The script intentionally reads NCBI credentials from environment variables and
does not persist them. It also disables proxy use because this workspace's
default proxy path breaks TLS connections to NCBI.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "figure6_external_dataset_recovery_priority_v1.csv"
OUT_CSV = ROOT / "figure6_ncbi_geo_recovery_v1.csv"
OUT_PARTIAL_CSV = ROOT / "figure6_ncbi_geo_recovery_v1.partial.csv"
OUT_JSON = ROOT / "figure6_ncbi_geo_recovery_v1_summary.json"
OUT_MD = ROOT / "FIGURE6_NCBI_GEO_RECOVERY_V1_CN.md"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "DIRECT_external_validation"
EMAIL = os.environ.get("NCBI_EMAIL", "")
API_KEY = os.environ.get("NCBI_API_KEY", "")
MAX_ROWS = int(os.environ.get("FIG6_RECOVERY_MAX_ROWS", "80"))
MAX_GDS_CANDIDATES_PER_QUERY = int(os.environ.get("FIG6_RECOVERY_MAX_GDS", "8"))
QUERY_MODE = os.environ.get("FIG6_RECOVERY_QUERY_MODE", "full")

FIELDNAMES = [
    "input_rank",
    "dataset_id",
    "pubmed_id",
    "cell_line",
    "compound",
    "priority_n_events",
    "original_accession",
    "pubmed_title",
    "pubmed_databank_accessions",
    "candidate_type",
    "candidate_uid",
    "candidate_accession",
    "candidate_gse",
    "candidate_title",
    "candidate_taxon",
    "candidate_gdstype",
    "candidate_n_samples",
    "candidate_suppfile",
    "candidate_ftplink",
    "candidate_pubmedids",
    "candidate_sample_titles_head",
    "search_source",
    "match_score",
    "match_reasons",
    "review_status",
]


def clean_text(x: str | None) -> str:
    return re.sub(r"\s+", " ", x or "").strip()


def norm(x: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (x or "").lower()).strip()


def token_set(x: str | None) -> set[str]:
    stop = {
        "the",
        "and",
        "of",
        "in",
        "to",
        "a",
        "an",
        "with",
        "for",
        "by",
        "on",
        "from",
        "cells",
        "cell",
        "human",
        "gene",
        "expression",
        "profiling",
        "analysis",
        "analyses",
        "response",
    }
    return {t for t in norm(x).split() if len(t) >= 3 and t not in stop}


class NcbiClient:
    def __init__(self) -> None:
        self.last_request = 0.0
        self.min_interval = 0.12 if API_KEY else 0.38

    def get(self, endpoint: str, params: dict[str, str], ret_json: bool = True) -> Any:
        params = dict(params)
        params["tool"] = TOOL
        if EMAIL:
            params["email"] = EMAIL
        if API_KEY:
            params["api_key"] = API_KEY
        url = f"{EUTILS}/{endpoint}?{urllib.parse.urlencode(params)}"
        elapsed = time.time() - self.last_request
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        for attempt in range(4):
            try:
                completed = subprocess.run(
                    [
                        "curl",
                        "--noproxy",
                        "*",
                        "-fsSL",
                        "--max-time",
                        "30",
                        "-A",
                        f"{TOOL}/1.0",
                        url,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                raw = completed.stdout
                self.last_request = time.time()
                if ret_json:
                    return json.loads(raw)
                return raw
            except subprocess.CalledProcessError as exc:
                if attempt == 3:
                    stderr = clean_text(exc.stderr)[-240:]
                    raise RuntimeError(
                        f"NCBI request failed for {endpoint}: curl_exit={exc.returncode}; {stderr}"
                    ) from exc
                time.sleep(1.5 * (attempt + 1))
            except Exception as exc:  # noqa: BLE001 - record final failure with context.
                if attempt == 3:
                    raise RuntimeError(f"NCBI request failed for {endpoint}: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))
        raise AssertionError("unreachable")


@dataclass
class PubmedMeta:
    pmid: str
    title: str = ""
    abstract: str = ""
    databank_accessions: str = ""


def pubmed_meta(client: NcbiClient, pmid: str) -> PubmedMeta:
    xml = client.get(
        "efetch.fcgi",
        {"db": "pubmed", "id": pmid, "retmode": "xml"},
        ret_json=False,
    )
    root = ET.fromstring(xml)
    title = " ".join(root.itertext()) if root.tag == "ERROR" else ""
    article_title = root.findtext(".//ArticleTitle") or ""
    abstract_parts = [clean_text(" ".join(node.itertext())) for node in root.findall(".//AbstractText")]
    databank = []
    for acc in root.findall(".//DataBankList/DataBank/AccessionNumberList/AccessionNumber"):
        if acc.text:
            databank.append(clean_text(acc.text))
    return PubmedMeta(
        pmid=pmid,
        title=clean_text(article_title or title),
        abstract=clean_text(" ".join(abstract_parts)),
        databank_accessions=";".join(databank),
    )


def elink_ids(client: NcbiClient, pmid: str, db: str) -> list[str]:
    data = client.get(
        "elink.fcgi",
        {"dbfrom": "pubmed", "db": db, "id": pmid, "retmode": "json"},
    )
    out: list[str] = []
    for linkset in data.get("linksets", []):
        for linkdb in linkset.get("linksetdbs", []):
            out.extend(linkdb.get("links", []))
    return sorted(set(out), key=lambda x: int(x) if str(x).isdigit() else str(x))


def esearch_ids(client: NcbiClient, db: str, term: str, retmax: int = 8) -> list[str]:
    data = client.get(
        "esearch.fcgi",
        {"db": db, "term": term, "retmode": "json", "retmax": str(retmax)},
    )
    return data.get("esearchresult", {}).get("idlist", [])


def esummary_gds(client: NcbiClient, ids: list[str]) -> list[dict[str, Any]]:
    if not ids:
        return []
    data = client.get(
        "esummary.fcgi",
        {"db": "gds", "id": ",".join(ids), "retmode": "json"},
    )
    result = data.get("result", {})
    rows = []
    for uid in result.get("uids", []):
        rows.append(result.get(uid, {}))
    return rows


def esummary_sra(client: NcbiClient, ids: list[str]) -> list[dict[str, Any]]:
    if not ids:
        return []
    data = client.get(
        "esummary.fcgi",
        {"db": "sra", "id": ",".join(ids), "retmode": "json"},
    )
    result = data.get("result", {})
    return [result.get(uid, {}) for uid in result.get("uids", [])]


def score_gds(row: dict[str, str], pm: PubmedMeta, gds: dict[str, Any], source: str) -> tuple[int, str]:
    cell = row.get("cell_line", "")
    compound = row.get("compound", "")
    hay = " ".join(
        [
            str(gds.get("title", "")),
            str(gds.get("summary", "")),
            str(gds.get("taxon", "")),
            " ".join(s.get("title", "") for s in gds.get("samples", []) if isinstance(s, dict)),
            str(gds.get("platformtitle", "")),
            str(gds.get("samplestaxa", "")),
        ]
    )
    hay_norm = norm(hay)
    score = 0
    reasons: list[str] = []
    pubmedids = {str(x) for x in gds.get("pubmedids", [])}
    if row.get("pubmed_id") in pubmedids:
        score += 80
        reasons.append("exact_pubmed_link")
    if source == "pubmed_elink_gds":
        score += 65
        reasons.append("pubmed_elink_gds")
    if "homo sapiens" in hay_norm:
        score += 8
        reasons.append("human")
    if norm(cell).replace(" ", "") in hay_norm.replace(" ", ""):
        score += 16
        reasons.append(f"cell={cell}")
    compound_terms = [x.strip() for x in re.split(r"[|;/,]", compound) if x.strip()]
    if any(norm(c) and norm(c) in hay_norm for c in compound_terms):
        score += 16
        reasons.append("compound")
    title_overlap = len(token_set(pm.title) & token_set(gds.get("title", "")))
    if title_overlap:
        score += min(18, title_overlap * 3)
        reasons.append(f"title_overlap={title_overlap}")
    if gds.get("entrytype") == "GSE":
        score += 4
        reasons.append("GSE")
    if gds.get("gdstype"):
        score += 2
        reasons.append(str(gds.get("gdstype", ""))[:36])
    return score, ";".join(reasons)


def build_gds_queries(row: dict[str, str], pm: PubmedMeta) -> list[tuple[str, str]]:
    title_tokens = list(token_set(pm.title))
    title_core = " ".join(title_tokens[:8])
    cell = row.get("cell_line", "")
    compound = row.get("compound", "").split("|")[0].strip()
    pmid = row.get("pubmed_id", "")
    queries = [
        ("gds_pmid", f"{pmid}[All Fields]"),
        ("gds_title_core", title_core),
        ("gds_cell_compound", f"{cell} {compound} Homo sapiens"),
        ("gds_cell_compound_expression", f"{cell} {compound} expression profiling"),
    ]
    if QUERY_MODE == "fast":
        queries = queries[:3]
    seen = set()
    out = []
    for label, query in queries:
        query = clean_text(query)
        if query and query not in seen:
            out.append((label, query))
            seen.add(query)
    return out


def sort_recovered(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            -int(r.get("match_score") or 0),
            int(r.get("input_rank") or 9999),
            str(r.get("candidate_accession") or ""),
        ),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(sort_recovered(rows))


def run() -> None:
    with INPUT.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows = rows[:MAX_ROWS]
    client = NcbiClient()
    recovered: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for idx, row in enumerate(rows, 1):
        pmid = row["pubmed_id"]
        print(
            f"[{idx}/{len(rows)}] PMID {pmid} "
            f"{row.get('cell_line', '')}/{row.get('compound', '')}",
            flush=True,
        )
        before = len(recovered)
        try:
            pm = pubmed_meta(client, pmid)
            direct_gds_ids = elink_ids(client, pmid, "gds")
            direct_sra_ids = elink_ids(client, pmid, "sra")

            gds_id_sources: dict[str, set[str]] = {}
            for gid in direct_gds_ids:
                gds_id_sources.setdefault(gid, set()).add("pubmed_elink_gds")
            for label, query in build_gds_queries(row, pm):
                for gid in esearch_ids(client, "gds", query, MAX_GDS_CANDIDATES_PER_QUERY):
                    gds_id_sources.setdefault(gid, set()).add(label)

            gds_rows = esummary_gds(client, sorted(gds_id_sources))
            for gds in gds_rows:
                uid = str(gds.get("uid", ""))
                source = "|".join(sorted(gds_id_sources.get(uid, [])))
                score, reasons = score_gds(row, pm, gds, source)
                samples = gds.get("samples", [])
                sample_titles = "; ".join(
                    s.get("title", "") for s in samples[:8] if isinstance(s, dict)
                )
                recovered.append(
                    {
                        "input_rank": idx,
                        "dataset_id": row.get("dataset_id", ""),
                        "pubmed_id": pmid,
                        "cell_line": row.get("cell_line", ""),
                        "compound": row.get("compound", ""),
                        "priority_n_events": row.get("priority_n_events", ""),
                        "original_accession": row.get("accession", ""),
                        "pubmed_title": pm.title,
                        "pubmed_databank_accessions": pm.databank_accessions,
                        "candidate_type": "GDS_GEO",
                        "candidate_uid": uid,
                        "candidate_accession": gds.get("accession", ""),
                        "candidate_gse": gds.get("gse", ""),
                        "candidate_title": clean_text(str(gds.get("title", ""))),
                        "candidate_taxon": gds.get("taxon", ""),
                        "candidate_gdstype": gds.get("gdstype", ""),
                        "candidate_n_samples": gds.get("n_samples", ""),
                        "candidate_suppfile": gds.get("suppfile", ""),
                        "candidate_ftplink": gds.get("ftplink", ""),
                        "candidate_pubmedids": ";".join(map(str, gds.get("pubmedids", []))),
                        "candidate_sample_titles_head": clean_text(sample_titles),
                        "search_source": source,
                        "match_score": score,
                        "match_reasons": reasons,
                        "review_status": (
                            "strong_auto_candidate"
                            if score >= 80
                            else "manual_review_candidate"
                            if score >= 35
                            else "weak_search_hit"
                        ),
                    }
                )

            sra_rows = esummary_sra(client, direct_sra_ids)
            for sra in sra_rows:
                expxml = clean_text(str(sra.get("expxml", "")))
                recovered.append(
                    {
                        "input_rank": idx,
                        "dataset_id": row.get("dataset_id", ""),
                        "pubmed_id": pmid,
                        "cell_line": row.get("cell_line", ""),
                        "compound": row.get("compound", ""),
                        "priority_n_events": row.get("priority_n_events", ""),
                        "original_accession": row.get("accession", ""),
                        "pubmed_title": pm.title,
                        "pubmed_databank_accessions": pm.databank_accessions,
                        "candidate_type": "SRA",
                        "candidate_uid": sra.get("uid", ""),
                        "candidate_accession": sra.get("runs", ""),
                        "candidate_gse": "",
                        "candidate_title": clean_text(str(sra.get("title", ""))),
                        "candidate_taxon": "",
                        "candidate_gdstype": "",
                        "candidate_n_samples": "",
                        "candidate_suppfile": "",
                        "candidate_ftplink": "",
                        "candidate_pubmedids": "",
                        "candidate_sample_titles_head": expxml[:500],
                        "search_source": "pubmed_elink_sra",
                        "match_score": 70,
                        "match_reasons": "pubmed_elink_sra",
                        "review_status": "manual_review_candidate",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            errors.append({"pubmed_id": pmid, "error": str(exc)})
            print(f"  error: {exc}", flush=True)
        finally:
            added = len(recovered) - before
            print(f"  added={added}; total={len(recovered)}; errors={len(errors)}", flush=True)
            write_csv(OUT_PARTIAL_CSV, recovered)

    recovered_sorted = sort_recovered(recovered)
    write_csv(OUT_CSV, recovered)

    strong = [r for r in recovered_sorted if r.get("review_status") == "strong_auto_candidate"]
    manual = [r for r in recovered_sorted if r.get("review_status") == "manual_review_candidate"]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(INPUT.relative_to(ROOT)),
        "rows_scanned": len(rows),
        "ncbi_email_provided": bool(EMAIL),
        "ncbi_api_key_provided": bool(API_KEY),
        "proxy_disabled_in_script": True,
        "candidate_rows": len(recovered_sorted),
        "strong_auto_candidates": len(strong),
        "manual_review_candidates": len(manual),
        "errors": errors,
        "top_candidates": [
            {
                "dataset_id": r["dataset_id"],
                "pubmed_id": r["pubmed_id"],
                "cell_line": r["cell_line"],
                "compound": r["compound"],
                "candidate_accession": r["candidate_accession"],
                "candidate_title": r["candidate_title"],
                "match_score": r["match_score"],
                "review_status": r["review_status"],
            }
            for r in recovered_sorted[:20]
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Figure 6 NCBI/GEO accession recovery v1",
        "",
        f"生成时间 UTC：`{summary['created_utc']}`",
        "",
        "## 做了什么",
        "",
        "对 `figure6_external_dataset_recovery_priority_v1.csv` 中的候选 PMID 进行自动恢复：",
        "",
        "1. PubMed XML 元数据：题目、摘要、DataBank accession。",
        "2. PubMed -> GEO/GDS/SRA 的 NCBI elink 直接链接。",
        "3. 用 PMID、标题核心词、cell line + compound 在 GEO/GDS 中反查。",
        "4. 对候选 GEO accession 按 PubMed 直连、物种、细胞系、化合物、标题重合度打分。",
        "",
        "脚本强制禁用代理，因为当前 `127.0.0.1:7901` 代理到 NCBI 会造成 TLS 握手失败。",
        "API key 只从环境变量读取，不写入输出文件。",
        "",
        "## 结果摘要",
        "",
        f"- 扫描输入候选：{summary['rows_scanned']}",
        f"- GEO/SRA 候选行：{summary['candidate_rows']}",
        f"- 强自动候选：{summary['strong_auto_candidates']}",
        f"- 需人工复核候选：{summary['manual_review_candidates']}",
        f"- 请求错误 PMID：{len(errors)}",
        "",
        "## Top candidates",
        "",
        "| PMID | cell | compound | accession | score | status | title |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for r in recovered_sorted[:20]:
        md_lines.append(
            "| {pubmed_id} | {cell_line} | {compound} | {candidate_accession} | "
            "{match_score} | {review_status} | {candidate_title} |".format(
                **{k: str(v).replace("|", "/") for k, v in r.items()}
            )
        )
    md_lines.extend(
        [
            "",
            "## 使用边界",
            "",
            "高分候选只能说明 NCBI/GEO 元数据层面可能匹配。进入 Figure 6 定量验证前还必须人工检查：",
            "",
            "1. 样本名里是否确实包含目标 cell line、目标 compound、vehicle/control。",
            "2. 是否单化合物处理，排除 mixture/co-treatment。",
            "3. 是否有至少 2 个 biological replicates/condition。",
            "4. 是否可得到 gene-level count/TPM 或可靠的处理后表达矩阵。",
            "5. 化合物名称是否与 PubChem/CTD InChIKey 对齐。",
            "",
        ]
    )
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")


if __name__ == "__main__":
    run()
