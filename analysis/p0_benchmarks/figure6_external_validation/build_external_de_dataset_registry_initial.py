#!/usr/bin/env python3
"""Build an initial external-DE dataset registry from cached PubMed metadata.

This is a discovery scaffold, not the final validation table. It mines the
PubMed metadata already fetched for CTD/DIRECT-predictable events and identifies
exact-cell publications likely to contain compound perturbation transcriptomic
data.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


OUT = Path(__file__).resolve().parent
PUBMED_META = OUT / "figure6_full_ctd_pubmed_metadata_full_predictable.csv"
EVENT_MATCHES = OUT / "figure6_full_ctd_exact_cellline_pubmed_event_matches_fullpmid.csv"

TRANSCRIPTOME_RE = re.compile(
    r"\b(transcriptom|RNA[- ]?seq|RNA sequencing|microarray|gene expression "
    r"profil|expression profiling|whole[- ]?genome|genome[- ]?wide|DNA array|"
    r"oligonucleotide array|cDNA array|toxicogenomic|expression profile|"
    r"gene expression changes|mRNA expression)\b",
    re.I,
)
DE_RE = re.compile(r"\b(differential expression|differentially expressed|logFC|fold change|FDR)\b", re.I)
CONTROL_RE = re.compile(r"\b(control|vehicle|DMSO|untreated|mock)\b", re.I)
COMPOUND_RE = re.compile(r"\b(treated|exposed|exposure|treatment|compound|chemical|drug)\b", re.I)
ACCESSION_RE = re.compile(
    r"\b(GSE\d+|GSM\d+|GPL\d+|E-MTAB-\d+|E-GEOD-\d+|E-MEXP-\d+|PRJNA\d+|SRP\d+)\b",
    re.I,
)


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def status_for(text: str, accessions: str) -> tuple[str, str]:
    has_trans = bool(TRANSCRIPTOME_RE.search(text))
    has_control = bool(CONTROL_RE.search(text))
    has_compound = bool(COMPOUND_RE.search(text))
    has_accession = bool(accessions)
    if not has_trans:
        return "exclude_no_transcriptomic_signal", "No transcriptomic keyword in title/abstract."
    if has_accession and has_control and has_compound:
        return "candidate_needs_download", "Transcriptomic exact-cell candidate with accession/control/treatment terms."
    if has_control and has_compound:
        return "candidate_needs_manual_accession_search", "Transcriptomic exact-cell candidate; accession not visible in abstract metadata."
    return "candidate_needs_manual_sample_annotation", "Transcriptomic exact-cell candidate but control/treatment metadata need review."


def main() -> None:
    meta = pd.read_csv(PUBMED_META)
    matches = pd.read_csv(EVENT_MATCHES)
    meta["pmid"] = meta["pmid"].astype(str)
    matches["pmid"] = matches["pmid"].astype(str)

    # Keep only exact DIRECT-cell PubMed records.
    meta = meta[meta["detected_direct_cells"].notna()].copy()
    meta["text"] = (meta["title"].map(clean_text) + " " + meta["abstract"].map(clean_text)).str.strip()
    meta["accessions"] = meta["text"].map(lambda x: "|".join(sorted(set(ACCESSION_RE.findall(x)))))
    meta["has_transcriptomic_signal"] = meta["text"].map(lambda x: bool(TRANSCRIPTOME_RE.search(x)))
    meta["has_de_signal"] = meta["text"].map(lambda x: bool(DE_RE.search(x)))
    meta["has_control_signal"] = meta["text"].map(lambda x: bool(CONTROL_RE.search(x)))
    meta["has_treatment_signal"] = meta["text"].map(lambda x: bool(COMPOUND_RE.search(x)))

    rows = []
    grouped = matches.groupby(["pmid", "literature_cell"], dropna=False)
    for (pmid, cell), ev in grouped:
        m = meta[meta["pmid"].eq(str(pmid))]
        if m.empty:
            continue
        mrow = m.iloc[0]
        compounds = "|".join(sorted(ev["ChemicalName"].dropna().astype(str).unique()))
        genes = "|".join(sorted(ev["GeneSymbol"].dropna().astype(str).unique())[:30])
        directions = "|".join(sorted(ev["external_direction"].dropna().astype(str).unique()))
        status, reason = status_for(mrow["text"], mrow["accessions"])
        rows.append(
            {
                "dataset_id": f"PMID{pmid}_{cell}",
                "source": "PubMed/EuropePMC",
                "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "doi_url": f"https://doi.org/{mrow['doi']}" if isinstance(mrow.get("doi"), str) and mrow.get("doi") else "",
                "pubmed_id": pmid,
                "cell_line": cell,
                "compound": compounds,
                "compound_alias": "",
                "dose": "",
                "time": "",
                "platform": "",
                "assay_type": "unknown_transcriptomic" if mrow["has_transcriptomic_signal"] else "",
                "treated_samples": "",
                "control_samples": "",
                "raw_available": "",
                "processed_matrix_available": "",
                "de_table_available": "",
                "data_accession": mrow["accessions"],
                "sample_metadata_accession": "",
                "compound_mapping_status": "from_ctd_event_match",
                "gene_mapping_status": "from_ctd_event_match",
                "usable_status": status,
                "exclusion_reason": reason if status.startswith("exclude") else "",
                "notes": reason,
                "title": clean_text(mrow["title"]),
                "abstract_hint": clean_text(mrow["abstract"])[:600],
                "matched_ctd_genes_first30": genes,
                "matched_ctd_directions": directions,
                "n_matched_exact_cell_events": int(ev[["ChemicalName", "GeneSymbol", "external_direction"]].drop_duplicates().shape[0]),
                "has_transcriptomic_signal": bool(mrow["has_transcriptomic_signal"]),
                "has_de_signal": bool(mrow["has_de_signal"]),
                "has_control_signal": bool(mrow["has_control_signal"]),
                "has_treatment_signal": bool(mrow["has_treatment_signal"]),
            }
        )
    registry = pd.DataFrame(rows)
    registry = registry.sort_values(
        ["has_transcriptomic_signal", "has_control_signal", "n_matched_exact_cell_events"],
        ascending=[False, False, False],
    )
    registry.to_csv(OUT / "figure6_external_de_dataset_registry_initial.csv", index=False)
    candidates = registry[~registry["usable_status"].str.startswith("exclude")].copy()
    candidates.to_csv(OUT / "figure6_external_de_dataset_registry_candidates.csv", index=False)

    print(
        {
            "registry_rows": int(registry.shape[0]),
            "candidate_rows": int(candidates.shape[0]),
            "status_counts": registry["usable_status"].value_counts().to_dict(),
            "outputs": [
                str(OUT / "figure6_external_de_dataset_registry_initial.csv"),
                str(OUT / "figure6_external_de_dataset_registry_candidates.csv"),
            ],
        }
    )


if __name__ == "__main__":
    main()
