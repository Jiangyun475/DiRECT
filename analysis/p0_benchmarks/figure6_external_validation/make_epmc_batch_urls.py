#!/usr/bin/env python3
"""Create Europe PMC batch query URLs for PMID lists."""

from __future__ import annotations

import argparse
import urllib.parse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("pmid_file", type=Path)
    parser.add_argument("--chunk-size", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pmids = [x.strip() for x in args.pmid_file.read_text().splitlines() if x.strip()]
    for i in range(0, len(pmids), args.chunk_size):
        chunk = pmids[i : i + args.chunk_size]
        query = "EXT_ID:(" + " OR ".join(chunk) + ")"
        params = urllib.parse.urlencode(
            {
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": str(len(chunk)),
            }
        )
        print(f"{i // args.chunk_size:04d}\thttps://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}")


if __name__ == "__main__":
    main()
