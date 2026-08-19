#!/usr/bin/env python3
"""Analyze DIRECT literature-concordance scoring outputs.

This implements the P7 summary metrics declared in PROTOCOL_CN.md:
overall hit rate with Wilson CI, direction/cell/cold-start/confidence strata,
majority baseline, and exact binomial tests.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def exact_binomial_two_sided(k: int, n: int, p0: float = 0.5) -> float:
    probs = [math.comb(n, i) * (p0**i) * ((1 - p0) ** (n - i)) for i in range(n + 1)]
    observed = probs[k]
    return min(1.0, sum(prob for prob in probs if prob <= observed + 1e-18))


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        vals = []
        for col in headers:
            val = "" if pd.isna(row[col]) else str(row[col])
            vals.append(val.replace("|", "/"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def summarize(df: pd.DataFrame, mask: pd.Series, label: str) -> dict:
    sub = df[mask].copy()
    n = len(sub)
    hits = int(sub["match"].sum()) if n else 0
    lo, hi = wilson_ci(hits, n)
    return {
        "label": label,
        "n": n,
        "hits": hits,
        "rate": hits / n if n else float("nan"),
        "ci_low": lo,
        "ci_high": hi,
    }


def build_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = [summarize(df, df.index == df.index, "Overall")]
    lit = df["lit_direction"].astype(str).str.lower()
    for direction in ["up", "down"]:
        rows.append(summarize(df, lit == direction, f"lit_direction={direction}"))
    for cell in sorted(df["cell_line"].dropna().unique()):
        rows.append(summarize(df, df["cell_line"] == cell, f"cell_line={cell}"))
    if "compound_in_training" in df.columns:
        training = df["compound_in_training"].astype(str).str.upper()
        for value in ["Y", "N"]:
            rows.append(summarize(df, training == value, f"compound_in_training={value}"))
    conf = pd.to_numeric(df["direct_confidence"], errors="coerce")
    for threshold in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]:
        rows.append(summarize(df, conf >= threshold, f"confidence>={threshold:.2f}"))
    for cell in sorted(df["cell_line"].dropna().unique()):
        for direction in ["up", "down"]:
            mask = (df["cell_line"] == cell) & (lit == direction)
            if int(mask.sum()):
                rows.append(summarize(df, mask, f"{cell}, {direction}"))

    stats = pd.DataFrame(rows)
    stats["rate_pct"] = (100 * stats["rate"]).round(1)
    stats["ci95"] = [
        f"{100 * lo:.1f}-{100 * hi:.1f}%" if not math.isnan(lo) else ""
        for lo, hi in zip(stats["ci_low"], stats["ci_high"])
    ]
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="scored event CSV")
    parser.add_argument("--report", type=Path, required=True, help="Markdown report output")
    parser.add_argument("--stats", type=Path, required=True, help="stratified stats CSV output")
    parser.add_argument("--label", default="candidate 94", help="short label for the report title")
    parser.add_argument("--exploratory", action="store_true", help="mark report as exploratory/unfrozen")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = {"lit_direction", "direct_pred_direction", "direct_confidence", "match"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"ERROR: input missing required columns: {missing}")
    df["match"] = pd.to_numeric(df["match"], errors="coerce").fillna(0).astype(int)

    stats = build_stats(df)
    stats_out = stats[["label", "n", "hits", "rate_pct", "ci95"]]
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    stats_out.to_csv(args.stats, index=False)

    n = len(df)
    hits = int(df["match"].sum())
    lo, hi = wilson_ci(hits, n)
    lit = df["lit_direction"].astype(str).str.lower()
    pred = df["direct_pred_direction"].astype(str).str.lower()
    n_up = int((lit == "up").sum())
    n_down = int((lit == "down").sum())
    maj = max(n_up, n_down)
    maj_dir = "up" if n_up >= n_down else "down"
    maj_rate = maj / n
    p_05 = exact_binomial_two_sided(hits, n, 0.5)
    p_maj = exact_binomial_two_sided(hits, n, maj_rate)

    audit_cols = [
        "event_id",
        "cell_line",
        "compound_name",
        "gene_symbol",
        "lit_direction",
        "direct_pred_direction",
        "direct_confidence",
        "evidence_tier",
        "manual_review_flag",
    ]
    audit_cols = [col for col in audit_cols if col in df.columns]
    matches = df[df["match"] == 1].sort_values("direct_confidence", ascending=False).head(12)
    mismatches = df[df["match"] == 0].sort_values("direct_confidence", ascending=False).head(12)

    status = (
        "Status: exploratory only. This input is not treated as a frozen, manuscript-facing "
        "event table; final concordance should use a human-reviewed frozen event table and "
        "rerun the same script read-only."
        if args.exploratory
        else "Status: scored concordance table."
    )

    report = [
        f"# DIRECT literature-concordance scoring: {args.label}",
        "",
        f"Input: `{args.input}`",
        f"Stats: `{args.stats}`",
        "",
        status,
        "",
        "## Headline",
        f"- Overall hit rate: **{hits}/{n} = {100 * hits / n:.1f}%** "
        f"(Wilson 95% CI {100 * lo:.1f}-{100 * hi:.1f}%).",
        f"- Literature direction balance: up={n_up}, down={n_down}; majority baseline = "
        f"always `{maj_dir}` = {maj}/{n} = {100 * maj_rate:.1f}%.",
        f"- Exact two-sided binomial vs 0.5: p={p_05:.4g}; diagnostic vs majority "
        f"baseline p0={maj_rate:.3f}: p={p_maj:.4g}.",
        f"- DIRECT predicted directions: up={int((pred == 'up').sum())}, "
        f"down={int((pred == 'down').sum())}.",
        "",
        "## Stratified results",
        markdown_table(stats_out),
        "",
        "## Highest-confidence matches",
        markdown_table(matches[audit_cols]),
        "",
        "## Highest-confidence mismatches",
        markdown_table(mismatches[audit_cols]),
        "",
        "## Interpretation note",
        "Compare these results with the preregistered success criteria in PROTOCOL_CN.md "
        "before using the table as a manuscript-facing external concordance result.",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report) + "\n")
    print(stats_out.to_string(index=False))
    print(f"\nwrote {args.stats}")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
