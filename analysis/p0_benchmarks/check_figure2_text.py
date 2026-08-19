#!/usr/bin/env python3
"""Check Figure 2 PDF text for forbidden terminology."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


P0_ROOT = Path(__file__).resolve().parent
DEFAULT_PDF = P0_ROOT / "figure2_model_comparison" / "figure2_model_comparison.pdf"
FORBIDDEN_TERMS = ("drug", "Drug", "DRUG", "药物")
CONTEXT_CHARS = 80


def extract_pdf_text(pdf: Path) -> str:
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext is not available on PATH.")

    try:
        result = subprocess.run(
            ["pdftotext", str(pdf), "-"],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip()
        detail = f": {stderr}" if stderr else ""
        raise RuntimeError(f"pdftotext failed with exit code {exc.returncode}{detail}") from exc

    return result.stdout


def context_for(text: str, start: int, end: int) -> str:
    left = max(0, start - CONTEXT_CHARS)
    right = min(len(text), end + CONTEXT_CHARS)
    snippet = text[left:right].replace("\r", " ").replace("\n", " ")
    return " ".join(snippet.split())


def find_forbidden_terms(text: str) -> list[tuple[str, int, str]]:
    matches: list[tuple[str, int, str]] = []
    for term in FORBIDDEN_TERMS:
        start = 0
        while True:
            index = text.find(term, start)
            if index < 0:
                break
            matches.append((term, index, context_for(text, index, index + len(term))))
            start = index + len(term)
    return sorted(matches, key=lambda row: row[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF,
        help=f"Figure 2 PDF to check (default: {DEFAULT_PDF})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pdf = args.pdf

    if not pdf.exists():
        print(f"ERROR: PDF not found: {pdf}", file=sys.stderr)
        return 2
    if not pdf.is_file():
        print(f"ERROR: PDF path is not a file: {pdf}", file=sys.stderr)
        return 2

    try:
        text = extract_pdf_text(pdf)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    matches = find_forbidden_terms(text)
    if matches:
        print(
            "ERROR: Figure 2 text contains forbidden term(s). Use English "
            "'chemical'/'compound' instead of 'drug' or Chinese '药物'.",
            file=sys.stderr,
        )
        for term, index, snippet in matches:
            print(f"- term={term!r} offset={index}: ...{snippet}...", file=sys.stderr)
        return 1

    print(f"PASS: no forbidden Figure 2 terms found in {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
