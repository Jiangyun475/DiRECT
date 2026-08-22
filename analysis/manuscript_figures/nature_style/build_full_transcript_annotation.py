#!/usr/bin/env python3
"""Build transcript/CDS/UniProt annotation matched to model gene sequences.

The annotation CSV needed by the external-validation analysis should not be
downloaded as a generic gene-symbol table. It must be rebuilt against the exact
model input sequence in gene_sequences.json. This script fetches RefSeq GenBank
records from NCBI, searches for the transcript whose sequence exactly matches
or prefixes the model sequence, extracts CDS coordinates, then maps UniProt
protein features back to transcript nucleotide coordinates.

Strong downstream claims should use rows with:

  transcript_match_status in {exact, model_prefix_of_refseq}

and, for UniProt feature claims:

  uniprot_sequence_matches_cds_translation == True
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

Entrez = None
SeqIO = None


DEFAULT_GENE_INFO = Path(
    os.environ.get("DIRECT_GENE_INFO", "outputs/gene_data/gene_info.csv")
)
DEFAULT_GENE_SEQ = Path(
    os.environ.get("GENE_SEQUENCES_FILE", "outputs/gene_data/gene_sequences.json")
)
DEFAULT_OUT = Path(
    os.environ.get(
        "DIRECT_TRANSCRIPT_ANNOTATION_OUT",
        "outputs/analysis/full_transcript_cds_uniprot_annotations.csv",
    )
)


def ncbi_search_terms(entrez_id: str) -> list[str]:
    return [
        f'("{entrez_id}"[Gene ID]) AND "Homo sapiens"[Organism] AND "biomol mrna"[Properties] AND refseq[filter]',
        f'("{entrez_id}"[Gene ID]) AND "Homo sapiens"[Organism] AND refseq[filter]',
        f'("{entrez_id}"[Gene ID]) AND "Homo sapiens"[Organism] AND "biomol rna"[Properties]',
        f'"{entrez_id}"[Gene ID] AND "Homo sapiens"[Organism]',
    ]


def clean_seq(seq: str) -> str:
    return "".join(ch for ch in str(seq).upper() if ch in "ACGTU").replace("U", "T")


def clean_protein_seq(seq: str) -> str:
    return "".join(ch for ch in str(seq).upper() if ch.isalpha() and ch not in {">"})


def sequence_match(model_seq: str, refseq: str) -> tuple[str, int]:
    model = clean_seq(model_seq)
    ref = clean_seq(refseq)
    if not model or not ref:
        return "missing_sequence", 0
    if model == ref:
        return "exact", 0
    if ref.startswith(model):
        return "model_prefix_of_refseq", 0
    idx = ref.find(model)
    if idx >= 0:
        return "model_contained_in_refseq", idx
    if model.startswith(ref):
        return "refseq_prefix_of_model", 0
    return "no_match", 0


def fetch_refseq_candidates(entrez_id: str, retmax: int, delay: float) -> list[tuple[Any, str]]:
    seen = set()
    out = []
    for term in ncbi_search_terms(entrez_id):
        time.sleep(delay)
        handle = Entrez.esearch(db="nuccore", term=term, retmax=retmax)
        record = Entrez.read(handle)
        handle.close()
        ids = record.get("IdList", [])
        for rid in ids:
            if rid in seen:
                continue
            seen.add(rid)
            time.sleep(delay)
            try:
                handle = Entrez.efetch(db="nuccore", id=rid, rettype="gb", retmode="text")
                seq_record = SeqIO.read(handle, "genbank")
                handle.close()
                out.append((seq_record, term))
            except Exception:
                continue
    return out


def fetch_refseq_candidates_requests(entrez_id: str, retmax: int, delay: float, api_key: str = "", email: str = "") -> list[tuple[Any, str]]:
    seen = set()
    out = []
    session = requests.Session()
    for term in ncbi_search_terms(entrez_id):
        time.sleep(delay)
        search_params = {
            "db": "nuccore",
            "term": term,
            "retmax": retmax,
            "retmode": "json",
        }
        if api_key:
            search_params["api_key"] = api_key
        if email:
            search_params["email"] = email
        try:
            resp = session.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params=search_params,
                timeout=45,
            )
            resp.raise_for_status()
            ids = resp.json().get("esearchresult", {}).get("idlist", [])
        except Exception:
            ids = []
        for rid in ids:
            if rid in seen:
                continue
            seen.add(rid)
            time.sleep(delay)
            fetch_params = {
                "db": "nuccore",
                "id": rid,
                "rettype": "gb",
                "retmode": "text",
            }
            if api_key:
                fetch_params["api_key"] = api_key
            try:
                fetch = session.get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                    params=fetch_params,
                    timeout=90,
                )
                fetch.raise_for_status()
                from io import StringIO

                seq_record = SeqIO.read(StringIO(fetch.text), "genbank")
                out.append((seq_record, term))
            except Exception:
                continue
    return out


def pick_best_record(model_seq: str, records: list[tuple[Any, str]]) -> tuple[Any | None, str, str, int]:
    priority = {
        "exact": 0,
        "model_prefix_of_refseq": 1,
        "model_contained_in_refseq": 2,
        "refseq_prefix_of_model": 3,
        "no_match": 4,
        "missing_sequence": 5,
    }
    best = None
    best_status = "not_found"
    best_term = ""
    best_offset = 0
    best_rank = 99
    for rec, term in records:
        status, offset = sequence_match(model_seq, str(rec.seq))
        rank = priority.get(status, 99)
        if rank < best_rank:
            best = rec
            best_status = status
            best_term = term
            best_offset = offset
            best_rank = rank
    return best, best_status, best_term, best_offset


def extract_cds(record: Any, model_offset_in_refseq: int) -> dict[str, Any]:
    for feat in record.features:
        if feat.type != "CDS":
            continue
        start_ref = int(feat.location.start)
        end_ref = int(feat.location.end)
        q = feat.qualifiers
        translation = q.get("translation", [""])[0]
        return {
            "cds_start_nt": start_ref - model_offset_in_refseq,
            "cds_end_nt": end_ref - model_offset_in_refseq,
            "cds_start_nt_refseq": start_ref,
            "cds_end_nt_refseq": end_ref,
            "protein_accession": ";".join(q.get("protein_id", [])),
            "cds_product": ";".join(q.get("product", [])),
            "cds_translation": translation,
            "translation_len": len(translation),
        }
    return {
        "cds_start_nt": "",
        "cds_end_nt": "",
        "cds_start_nt_refseq": "",
        "cds_end_nt_refseq": "",
        "protein_accession": "",
        "cds_product": "",
        "cds_translation": "",
        "translation_len": "",
    }


def fetch_uniprot_entry(gene_symbol: str, delay: float) -> dict[str, Any]:
    time.sleep(delay)
    url = "https://rest.uniprot.org/uniprotkb/search"
    params = {
        "query": f"(gene_exact:{gene_symbol}) AND (organism_id:9606) AND (reviewed:true)",
        "format": "json",
        "size": 1,
        "fields": (
            "accession,gene_names,protein_name,sequence,ft_domain,ft_region,ft_motif,"
            "ft_binding,ft_act_site,ft_transmem,ft_signal"
        ),
    }
    resp = requests.get(url, params=params, timeout=45)
    resp.raise_for_status()
    results = resp.json().get("results", [])
    if not results:
        return {}
    return results[0]


def ensembl_get_json(url: str, delay: float) -> Any:
    time.sleep(delay)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    resp = requests.get(url, headers=headers, timeout=45)
    resp.raise_for_status()
    return resp.json()


def ensembl_get_text(url: str, delay: float, sequence_type: str = "dna") -> str:
    time.sleep(delay)
    headers = {"Content-Type": "text/plain", "Accept": "text/plain"}
    resp = requests.get(url, headers=headers, timeout=45)
    resp.raise_for_status()
    text = resp.text.strip().replace("\n", "")
    if sequence_type == "protein":
        return clean_protein_seq(text)
    return clean_seq(text)


def fetch_ensembl_candidates(
    gene: pd.Series,
    model_seq: str,
    delay: float,
    max_transcripts: int = 12,
) -> list[dict[str, Any]]:
    ensembl_id = str(gene.get("ensembl_id", "") or "").strip()
    if not ensembl_id or ensembl_id.lower() == "nan":
        return []
    base_url = "https://rest.ensembl.org"
    try:
        lookup = ensembl_get_json(f"{base_url}/lookup/id/{ensembl_id}?expand=1", delay=delay)
    except Exception:
        return []
    transcripts = lookup.get("Transcript", []) or []
    model_len = len(model_seq)
    def transcript_rank(tr: dict[str, Any]) -> tuple[int, int, int]:
        length = int(tr.get("length", 10**9) or 10**9)
        return (
            0 if tr.get("is_canonical", False) else 1,
            0 if tr.get("biotype", "") == "protein_coding" else 1,
            abs(length - model_len),
        )

    transcripts = sorted(transcripts, key=transcript_rank)[:max_transcripts]
    candidates = []
    for tr in transcripts:
        tid = tr.get("id")
        if not tid:
            continue
        try:
            cdna = ensembl_get_text(f"{base_url}/sequence/id/{tid}?type=cdna", delay=delay, sequence_type="dna")
        except Exception:
            continue
        match_status, offset = sequence_match(model_seq, cdna)
        if match_status == "no_match":
            continue
        cds = ""
        cds_start = ""
        cds_end = ""
        try:
            cds = ensembl_get_text(f"{base_url}/sequence/id/{tid}?type=cds", delay=delay, sequence_type="dna")
        except Exception:
            cds = ""
        if cds:
            cds_idx = cdna.find(cds)
            if cds_idx >= 0:
                cds_start = cds_idx - offset
                cds_end = cds_idx + len(cds) - offset
        translation_id = ""
        protein_seq = ""
        translation = tr.get("Translation") or {}
        if isinstance(translation, dict):
            translation_id = str(translation.get("id", "") or "")
        if translation_id:
            try:
                protein_seq = ensembl_get_text(
                    f"{base_url}/sequence/id/{translation_id}?type=protein",
                    delay=delay,
                    sequence_type="protein",
                )
            except Exception:
                protein_seq = ""
        protein_features = []
        if translation_id:
            try:
                feats = ensembl_get_json(
                    f"{base_url}/overlap/translation/{translation_id}?feature=protein_feature",
                    delay=delay,
                )
            except Exception:
                feats = []
            for feat in feats or []:
                aa_start = feat.get("start")
                aa_end = feat.get("end")
                if aa_start is None or aa_end is None:
                    continue
                desc = feat.get("description", "") or feat.get("interpro", "") or feat.get("id", "")
                ftype = feat.get("type", "") or feat.get("feature_type", "")
                protein_features.append(
                    {
                        "uniprot_accession": "",
                        "domain_source": "Ensembl protein_feature",
                        "domain_id": feat.get("interpro", "") or feat.get("id", ""),
                        "domain_name": f"{ftype}: {desc}".strip(": "),
                        "domain_aa_start": int(aa_start),
                        "domain_aa_end": int(aa_end),
                        "feature_coordinate_source": "Ensembl",
                    }
                )
        candidates.append(
            {
                "transcript_accession": tid,
                "transcript_source": "Ensembl REST cDNA/CDS",
                "transcript_length_nt": len(cdna),
                "transcript_match_status": match_status,
                "model_sequence_exact_refseq_match": match_status == "exact",
                "model_sequence_prefix_of_refseq": match_status == "model_prefix_of_refseq",
                "model_offset_in_refseq": offset,
                "ncbi_search_term": "",
                "cds_start_nt": cds_start,
                "cds_end_nt": cds_end,
                "cds_start_nt_refseq": cds_start,
                "cds_end_nt_refseq": cds_end,
                "protein_accession": translation_id,
                "cds_product": "",
                "cds_translation": protein_seq,
                "translation_len": len(protein_seq),
                "ensembl_protein_features": protein_features,
                "ensembl_is_canonical": bool(tr.get("is_canonical", False)),
                "ensembl_biotype": tr.get("biotype", ""),
                "annotation_evidence_url": f"https://rest.ensembl.org/lookup/id/{ensembl_id}?expand=1",
            }
        )
    priority = {
        "exact": 0,
        "model_prefix_of_refseq": 1,
        "model_contained_in_refseq": 2,
        "refseq_prefix_of_model": 3,
    }
    candidates.sort(
        key=lambda x: (
            priority.get(x["transcript_match_status"], 99),
            not x.get("ensembl_is_canonical", False),
            x.get("transcript_length_nt", 10**9),
        )
    )
    return candidates


def extract_uniprot_features(entry: dict[str, Any]) -> list[dict[str, Any]]:
    if not entry:
        return []
    accession = entry.get("primaryAccession", "")
    rows = []
    allowed = {
        "Domain",
        "Region",
        "Motif",
        "Binding site",
        "Active site",
        "Transmembrane",
        "Signal peptide",
    }
    for feat in entry.get("features", []):
        ftype = feat.get("type", "")
        if ftype not in allowed:
            continue
        loc = feat.get("location", {})
        start = loc.get("start", {}).get("value")
        end = loc.get("end", {}).get("value", start)
        if start is None or end is None:
            continue
        desc = feat.get("description", "") or feat.get("ligand", {}).get("name", "")
        rows.append(
            {
                "uniprot_accession": accession,
                "domain_source": "UniProt",
                "domain_id": "",
                "domain_name": f"{ftype}: {desc}".strip(": "),
                "domain_aa_start": int(start),
                "domain_aa_end": int(end),
            }
        )
    return rows


def uniprot_sequence(entry: dict[str, Any]) -> str:
    seq = entry.get("sequence", {}) if entry else {}
    return clean_protein_seq(seq.get("value", ""))


def make_rows_for_gene(
    gene: pd.Series,
    model_seq: str,
    retmax: int,
    delay: float,
    api_key: str = "",
    email: str = "",
    source: str = "auto",
    max_ensembl_transcripts: int = 12,
) -> list[dict[str, Any]]:
    gene_id = str(gene["gene_id"])
    symbol = str(gene["gene_symbol"])
    base = {
        "gene_symbol": symbol,
        "gene_id": gene_id,
        "gene_title": gene.get("gene_title", ""),
        "model_sequence_length_nt": len(model_seq),
    }
    try:
        records = []
        if source in {"auto", "ncbi"}:
            try:
                records = fetch_refseq_candidates(gene_id, retmax=retmax, delay=delay)
            except Exception:
                records = []
            if not records:
                records = fetch_refseq_candidates_requests(
                    gene_id,
                    retmax=retmax,
                    delay=delay,
                    api_key=api_key,
                    email=email,
                )
        record, match_status, search_term, offset = pick_best_record(model_seq, records)
        ensembl_candidate = None
        if source == "ensembl" or (
            source == "auto"
            and (record is None or match_status not in {"exact", "model_prefix_of_refseq", "model_contained_in_refseq"})
        ):
            ensembl_candidates = fetch_ensembl_candidates(
                gene,
                model_seq,
                delay=delay,
                max_transcripts=max_ensembl_transcripts,
            )
            if ensembl_candidates:
                ensembl_candidate = ensembl_candidates[0]
        if record is None and ensembl_candidate is None:
            return [{**base, "annotation_status": "transcript_not_found"}]

        if ensembl_candidate is not None:
            transcript_accession = ensembl_candidate["transcript_accession"]
            transcript_source = ensembl_candidate["transcript_source"]
            transcript_length_nt = ensembl_candidate["transcript_length_nt"]
            match_status = ensembl_candidate["transcript_match_status"]
            offset = ensembl_candidate["model_offset_in_refseq"]
            search_term = ""
            cds = {
                "cds_start_nt": ensembl_candidate["cds_start_nt"],
                "cds_end_nt": ensembl_candidate["cds_end_nt"],
                "cds_start_nt_refseq": ensembl_candidate["cds_start_nt_refseq"],
                "cds_end_nt_refseq": ensembl_candidate["cds_end_nt_refseq"],
                "protein_accession": ensembl_candidate["protein_accession"],
                "cds_product": ensembl_candidate["cds_product"],
                "cds_translation": ensembl_candidate["cds_translation"],
                "translation_len": ensembl_candidate["translation_len"],
            }
            evidence_url = ensembl_candidate["annotation_evidence_url"]
            extra_ensembl = {
                "ensembl_is_canonical": ensembl_candidate.get("ensembl_is_canonical", ""),
                "ensembl_biotype": ensembl_candidate.get("ensembl_biotype", ""),
            }
            ensembl_features = ensembl_candidate.get("ensembl_protein_features", [])
        else:
            refseq = clean_seq(str(record.seq))
            transcript_accession = record.id
            transcript_source = "NCBI RefSeq via Entrez nuccore"
            transcript_length_nt = len(refseq)
            cds = extract_cds(record, model_offset_in_refseq=offset)
            evidence_url = f"https://www.ncbi.nlm.nih.gov/nuccore/{record.id}"
            extra_ensembl = {"ensembl_is_canonical": "", "ensembl_biotype": ""}
            ensembl_features = []
        try:
            uniprot = fetch_uniprot_entry(symbol, delay=delay)
        except Exception as exc:
            uniprot = {}
            uniprot_error = str(exc)
        else:
            uniprot_error = ""
        up_seq = uniprot_sequence(uniprot)
        cds_translation = str(cds.get("cds_translation", "")).upper()
        seq_match = bool(up_seq and cds_translation and up_seq == cds_translation)
        features = ensembl_features if ensembl_features else extract_uniprot_features(uniprot)
        if not features:
            features = [
                {
                    "uniprot_accession": uniprot.get("primaryAccession", "") if uniprot else "",
                    "domain_source": "",
                    "domain_id": "",
                    "domain_name": "CDS_only_no_uniprot_feature",
                    "domain_aa_start": "",
                    "domain_aa_end": "",
                    "feature_coordinate_source": "",
                }
            ]

        rows = []
        for feat in features:
            domain_nt_start = ""
            domain_nt_end = ""
            feature_coord_source = feat.get("feature_coordinate_source", "UniProt")
            can_map_feature = bool(feature_coord_source == "Ensembl" or seq_match)
            if feat["domain_aa_start"] != "" and cds.get("cds_start_nt") != "" and can_map_feature:
                domain_nt_start = int(cds["cds_start_nt"]) + (int(feat["domain_aa_start"]) - 1) * 3
                domain_nt_end = int(cds["cds_start_nt"]) + int(feat["domain_aa_end"]) * 3
            rows.append(
                {
                    **base,
                    "transcript_accession": transcript_accession,
                    "transcript_source": transcript_source,
                    "transcript_length_nt": transcript_length_nt,
                    "transcript_match_status": match_status,
                    "model_sequence_exact_refseq_match": match_status == "exact",
                    "model_sequence_prefix_of_refseq": match_status == "model_prefix_of_refseq",
                    "model_offset_in_refseq": offset,
                    "ncbi_search_term": search_term,
                    **extra_ensembl,
                    **{k: v for k, v in cds.items() if k != "cds_translation"},
                    "uniprot_accession": feat.get("uniprot_accession", ""),
                    "uniprot_sequence_length": len(up_seq),
                    "uniprot_sequence_matches_cds_translation": seq_match,
                    "uniprot_fetch_error": uniprot_error,
                    "domain_source": feat["domain_source"],
                    "domain_id": feat["domain_id"],
                    "domain_name": feat["domain_name"],
                    "domain_aa_start": feat["domain_aa_start"],
                    "domain_aa_end": feat["domain_aa_end"],
                    "feature_coordinate_source": feature_coord_source,
                    "domain_nt_start": domain_nt_start,
                    "domain_nt_end": domain_nt_end,
                    "annotation_evidence_url": evidence_url,
                    "notes": (
                        "Use CDS rows when transcript_match_status is exact/model_prefix. "
                        "Use UniProt feature coordinates only when uniprot_sequence_matches_cds_translation is true."
                    ),
                    "annotation_status": "fetched",
                }
            )
        return rows
    except Exception as exc:
        return [{**base, "annotation_status": "failed", "error": str(exc)}]


def main() -> None:
    global Entrez, SeqIO
    ap = argparse.ArgumentParser()
    ap.add_argument("--gene_info", type=Path, default=DEFAULT_GENE_INFO)
    ap.add_argument("--gene_sequences", type=Path, default=DEFAULT_GENE_SEQ)
    ap.add_argument("--out_csv", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--email", default=os.environ.get("NCBI_EMAIL", ""))
    ap.add_argument("--api_key", default=os.environ.get("NCBI_API_KEY", ""))
    ap.add_argument("--retmax", type=int, default=8)
    ap.add_argument("--delay", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--source", choices=["auto", "ncbi", "ensembl"], default="auto")
    ap.add_argument("--max_ensembl_transcripts", type=int, default=12)
    ap.add_argument("--max_workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.source in {"auto", "ncbi"} and not args.email.strip():
        ap.error("--email or NCBI_EMAIL is required when NCBI retrieval is enabled")

    try:
        from Bio import Entrez as _Entrez, SeqIO as _SeqIO
    except Exception as exc:
        raise SystemExit("Biopython is required: pip install biopython") from exc
    Entrez = _Entrez
    SeqIO = _SeqIO
    Entrez.email = args.email
    if args.api_key:
        Entrez.api_key = args.api_key

    gene_info = pd.read_csv(args.gene_info)
    gene_info["gene_id"] = gene_info["gene_id"].astype(str)
    with open(args.gene_sequences, "r", encoding="utf-8") as f:
        seqs = {str(k): clean_seq(v) for k, v in json.load(f).items()}
    gene_info = gene_info[gene_info["gene_id"].isin(seqs)].copy()
    if args.limit > 0:
        gene_info = gene_info.head(args.limit).copy()

    done = set()
    rows = []
    if args.resume and args.out_csv.exists():
        old = pd.read_csv(args.out_csv)
        rows.extend(old.to_dict("records"))
        done = set(old["gene_id"].astype(str).unique())

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for _, gene in gene_info.iterrows():
        gene_id = str(gene["gene_id"])
        if gene_id in done:
            continue
        jobs.append(gene)

    def run_one(gene: pd.Series) -> list[dict[str, Any]]:
        gene_id = str(gene["gene_id"])
        return make_rows_for_gene(
            gene,
            seqs[gene_id],
            retmax=args.retmax,
            delay=args.delay,
            api_key=args.api_key,
            email=args.email,
            source=args.source,
            max_ensembl_transcripts=args.max_ensembl_transcripts,
        )

    total = len(jobs)
    completed = 0
    if args.max_workers <= 1:
        for gene in jobs:
            completed += 1
            print(f"[{completed}/{total}] {gene.get('gene_symbol', '')} ({gene.get('gene_id')})", flush=True)
            rows.extend(run_one(gene))
            if completed % 10 == 0:
                pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    else:
        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            future_to_gene = {ex.submit(run_one, gene): gene for gene in jobs}
            for fut in as_completed(future_to_gene):
                gene = future_to_gene[fut]
                completed += 1
                try:
                    rows.extend(fut.result())
                    status = "ok"
                except Exception as exc:
                    rows.append(
                        {
                            "gene_symbol": gene.get("gene_symbol", ""),
                            "gene_id": str(gene.get("gene_id", "")),
                            "gene_title": gene.get("gene_title", ""),
                            "annotation_status": "failed",
                            "error": str(exc),
                        }
                    )
                    status = "failed"
                print(
                    f"[{completed}/{total}] {gene.get('gene_symbol', '')} ({gene.get('gene_id')}) {status}",
                    flush=True,
                )
                if completed % 10 == 0:
                    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} rows={len(rows)} genes={pd.DataFrame(rows)['gene_id'].nunique()}")


if __name__ == "__main__":
    main()
