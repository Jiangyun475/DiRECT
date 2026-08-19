#!/usr/bin/env python3
"""Fast cell-stratified scoring for full transcript annotation validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy import stats
except Exception:  # pragma: no cover
    stats = None


BASE = Path("/home/data/jiangyun/cgi_data_pipeline7/01_MANUSCRIPT_AND_HANDOFF/NMIv3/nature_style_rewrite_cn")
EV_DIR = BASE / "gene_fragment_external_validation"
EVENTS = EV_DIR / "outputs/events_external_annotation_eligible.csv"
ANNOT = EV_DIR / "annotations/full_ensembl_transcript_annotations.csv"
OUT = EV_DIR / "outputs/fast_full_feature_enrichment_summary_by_cell.csv"
FIG = EV_DIR / "figures"
CELLS = ["A375", "A549", "HT29", "MCF7"]
GENE_MAX_LEN = 2000

FEATURE_LABELS = {
    "CDS": "CDS",
    "CDS_start_100nt": "CDS start 100 nt",
    "CDS_start_250nt": "CDS start 250 nt",
    "early_CDS_300nt": "Early CDS 300 nt",
    "Protein_domain_region": "Protein domain/region",
    "Protein_motif": "Protein motif",
    "Protein_site": "Protein site",
    "Protein_feature": "Protein feature",
}


def classify_feature(name: str) -> str:
    s = str(name).lower()
    if "active site" in s or "binding site" in s or "prosite_patterns" in s:
        return "Protein_site"
    if "motif" in s or "signal" in s:
        return "Protein_motif"
    if "domain" in s or "region" in s or "mobidb" in s or "seg:" in s or "pfam" in s:
        return "Protein_domain_region"
    return "Protein_feature"


def load_features() -> pd.DataFrame:
    annot = pd.read_csv(ANNOT, low_memory=False)
    annot["gene_id"] = annot["gene_id"].astype(str)
    strong = annot[
        annot["transcript_match_status"].isin(["exact", "model_prefix_of_refseq"])
    ].copy()
    for c in ["cds_start_nt", "cds_end_nt", "domain_nt_start", "domain_nt_end"]:
        strong[c] = pd.to_numeric(strong[c], errors="coerce")

    rows = []
    cds = strong[["gene_id", "gene_symbol", "cds_start_nt", "cds_end_nt"]].drop_duplicates()
    for _, r in cds.iterrows():
        if pd.isna(r["cds_start_nt"]) or pd.isna(r["cds_end_nt"]):
            continue
        s = float(r["cds_start_nt"])
        e = float(r["cds_end_nt"])
        rows.extend(
            [
                (r["gene_id"], r["gene_symbol"], "CDS", s, e),
                (r["gene_id"], r["gene_symbol"], "CDS_start_100nt", s, s + 100),
                (r["gene_id"], r["gene_symbol"], "CDS_start_250nt", s, s + 250),
                (r["gene_id"], r["gene_symbol"], "early_CDS_300nt", s, min(e, s + 300)),
            ]
        )
    pf = strong.dropna(subset=["domain_nt_start", "domain_nt_end"]).copy()
    for _, r in pf.iterrows():
        rows.append(
            (
                r["gene_id"],
                r.get("gene_symbol", ""),
                classify_feature(r.get("domain_name", "")),
                float(r["domain_nt_start"]),
                float(r["domain_nt_end"]),
            )
        )
    features = pd.DataFrame(rows, columns=["gene_id", "gene_symbol", "feature_type", "feature_start", "feature_end"])
    features["feature_start"] = features["feature_start"].clip(lower=0)
    features["feature_end"] = features["feature_end"].clip(lower=0, upper=GENE_MAX_LEN)
    features = features[features["feature_end"] > features["feature_start"]].copy()
    features = features.drop_duplicates()
    return features


def hit_matrix(starts: np.ndarray, ends: np.ndarray, fs: np.ndarray, fe: np.ndarray, chunk: int = 5000) -> np.ndarray:
    out = np.zeros(len(starts), dtype=bool)
    if len(starts) == 0 or len(fs) == 0:
        return out
    fs = fs.astype(float)
    fe = fe.astype(float)
    for i in range(0, len(starts), chunk):
        s = starts[i : i + chunk].astype(float)[:, None]
        e = ends[i : i + chunk].astype(float)[:, None]
        ov = np.minimum(e, fe[None, :]) - np.maximum(s, fs[None, :])
        out[i : i + chunk] = (ov > 0).any(axis=1)
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 1000) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(17)
    vals = [rng.choice(x, len(x), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def sign_p(sel: np.ndarray, ctrl: np.ndarray) -> float:
    wins = int(((sel == 1) & (ctrl == 0)).sum())
    losses = int(((sel == 0) & (ctrl == 1)).sum())
    n = wins + losses
    if n == 0 or stats is None:
        return np.nan
    return float(stats.binomtest(wins, n, p=0.5, alternative="greater").pvalue)


def bh(pvals: list[float]) -> list[float]:
    p = np.asarray([1.0 if pd.isna(v) else float(v) for v in pvals])
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for idx in order[::-1]:
        rank = np.where(order == idx)[0][0] + 1
        val = min(prev, p[idx] * n / rank)
        q[idx] = val
        prev = val
    return q.tolist()


def score(events: pd.DataFrame, features: pd.DataFrame, filt: str) -> pd.DataFrame:
    if filt == "correct_high_faithfulness":
        ev = events[events["correct_high_faithfulness"]].copy()
    elif filt == "high_faithfulness":
        ev = events[events["high_faithfulness"]].copy()
    elif filt == "all_events":
        ev = events.copy()
    elif filt == "long_gene_gt2000_correct_high":
        ev = events[events["correct_high_faithfulness"] & events["long_gene_gt2000"]].copy()
    else:
        raise ValueError(filt)
    rows = []
    feature_types = [
        "CDS",
        "CDS_start_100nt",
        "CDS_start_250nt",
        "early_CDS_300nt",
        "Protein_domain_region",
        "Protein_motif",
        "Protein_site",
        "Protein_feature",
    ]
    feature_by_gene = {gid: g for gid, g in features.groupby("gene_id")}
    for cell in CELLS:
        cev = ev[ev["cell"] == cell].copy()
        for ftype in feature_types:
            sel_hits = []
            orig_hits = []
            pos_hits = []
            for gid, gev in cev.groupby("gene_id", sort=False):
                gf = feature_by_gene.get(str(gid))
                if gf is None:
                    continue
                gf = gf[gf["feature_type"] == ftype]
                if gf.empty:
                    continue
                fs = gf["feature_start"].to_numpy()
                fe = gf["feature_end"].to_numpy()
                sel_hits.append(hit_matrix(gev["selected_gene_start"].to_numpy(), gev["selected_gene_end"].to_numpy(), fs, fe))
                orig_hits.append(hit_matrix(gev["random_gene_start"].to_numpy(), gev["random_gene_end"].to_numpy(), fs, fe))
                pos_hits.append(hit_matrix(gev["position_random_start"].to_numpy(), gev["position_random_end"].to_numpy(), fs, fe))
            if not sel_hits:
                continue
            sel = np.concatenate(sel_hits).astype(int)
            orig = np.concatenate(orig_hits).astype(int)
            pos = np.concatenate(pos_hits).astype(int)
            diff = sel - pos
            lo, hi = bootstrap_ci(diff)
            rows.append(
                {
                    "analysis_filter": filt,
                    "cell": cell,
                    "feature_type": ftype,
                    "n_events": int(len(sel)),
                    "selected_hit_rate": float(sel.mean()),
                    "original_random_hit_rate": float(orig.mean()),
                    "position_random_hit_rate": float(pos.mean()),
                    "selected_minus_position_hit_rate": float(diff.mean()),
                    "ci_low": lo,
                    "ci_high": hi,
                    "sign_test_p": sign_p(sel, pos),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_q"] = bh(out["sign_test_p"].tolist())
    return out


def plot_forest(summary: pd.DataFrame, filt: str) -> None:
    sub = summary[summary["analysis_filter"] == filt].copy()
    if sub.empty:
        return
    order = [
        "CDS",
        "CDS_start_100nt",
        "CDS_start_250nt",
        "early_CDS_300nt",
        "Protein_domain_region",
        "Protein_motif",
        "Protein_site",
        "Protein_feature",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.0), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, cell in zip(axes, CELLS):
        d = sub[sub["cell"] == cell].set_index("feature_type").reindex(order)
        y = np.arange(len(order))
        x = d["selected_minus_position_hit_rate"].to_numpy(float)
        lo = d["ci_low"].to_numpy(float)
        hi = d["ci_high"].to_numpy(float)
        ax.errorbar(x, y, xerr=np.vstack([x - lo, hi - x]), fmt="o", color="#2f6f91", ecolor="#8fb7c9", lw=1.3, ms=4)
        ax.axvline(0, color="#333333", lw=0.8)
        nmin = int(d["n_events"].dropna().min()) if d["n_events"].notna().any() else 0
        nmax = int(d["n_events"].dropna().max()) if d["n_events"].notna().any() else 0
        ax.set_title(f"{cell} (n={nmin:,}-{nmax:,})", fontsize=9)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_xlim(-0.25, 0.45)
        ax.set_yticks(y)
        ax.set_yticklabels([FEATURE_LABELS.get(k, k) for k in order], fontsize=7)
    axes[2].set_xlabel("Selected - position-matched random hit rate", fontsize=8)
    axes[3].set_xlabel("Selected - position-matched random hit rate", fontsize=8)
    fig.suptitle("External feature enrichment by cell line", fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"fig_fast_full_external_feature_forest_{filt}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"fig_fast_full_external_feature_forest_{filt}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    features = load_features()
    events = pd.read_csv(EVENTS, low_memory=False)
    events["gene_id"] = events["gene_id"].astype(str)
    summaries = []
    for filt in ["all_events", "high_faithfulness", "correct_high_faithfulness", "long_gene_gt2000_correct_high"]:
        summaries.append(score(events, features, filt))
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT, index=False)
    for filt in ["all_events", "high_faithfulness", "correct_high_faithfulness"]:
        plot_forest(summary, filt)
    qc = {
        "eligible_event_rows": int(len(events)),
        "eligible_genes": int(events["gene_id"].nunique()),
        "feature_rows": int(len(features)),
        "feature_genes": int(features["gene_id"].nunique()),
        "summary": str(OUT),
    }
    (EV_DIR / "outputs/fast_full_qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
