#!/usr/bin/env python3
"""Score a FROZEN literature-concordance event table with DIRECT (P6).

Pipeline:
  1. Read the frozen event table (schema = templates/event_table_template.csv).
  2. Map gene_symbol -> Entrez GeneID -> transcript sequence.
  3. Per cell line, build a runner-format input and run the validated DIRECT
     external runner (reuses run_external_direct_inference_v2.py) over folds 0-4.
  4. Ensemble across folds; fill direct_pred_direction / direct_confidence / match.
  5. Write outputs/scored_events.csv + provenance.

IMPORTANT (pre-registration): this script must run ONLY on the frozen table
(`data/frozen/event_table_frozen_<date>.csv`) AFTER git-commit freeze. It reads the
events read-only and never filters/reorders them. See PROTOCOL_CN.md §1.

Usage:
  # plumbing check (no GPU / no model load): map sequences, list checkpoints, write per-cell inputs
  python score_with_direct.py --input data/frozen/event_table_frozen_20260701.csv --dry-run

  # full scoring
  python score_with_direct.py --input data/frozen/event_table_frozen_20260701.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
ROOT = Path("/home/data/jiangyun/cgi_data_pipeline7")

GENE_DATA = ROOT / "03_DATA/metadata/gene_data_dir"
SYMBOL_TO_ENTREZ = GENE_DATA / "symbol_to_entrez.json"
GENE_SEQUENCES = GENE_DATA / "gene_sequences.json"

# Validated external runner that reproduced internal MCF7 fold0 AUC 0.933.
RUNNER = ROOT / "05_BASELINES_ABLATIONS/p0_sota/figure6_external_validation_reboot/run_external_direct_inference_v2.py"

CELLS = ["A375", "A549", "HT29", "MCF7"]
FOLDS = [0, 1, 2, 3, 4]


# ----------------------------------------------------------------------------- mapping
def load_gene_maps() -> tuple[dict, dict]:
    sym2ent = json.loads(SYMBOL_TO_ENTREZ.read_text())
    ent2seq = json.loads(GENE_SEQUENCES.read_text())
    # normalize entrez keys to str
    ent2seq = {str(k): v for k, v in ent2seq.items()}
    return sym2ent, ent2seq


def attach_sequences(events: pd.DataFrame, sym2ent: dict, ent2seq: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = events.copy()
    df["GeneSymbol"] = df["gene_symbol"].astype(str)
    df["GeneID_std"] = df["GeneSymbol"].str.upper().map({k.upper(): v for k, v in sym2ent.items()})
    df["GeneID_std"] = df["GeneID_std"].astype("object")
    df["gene_sequence"] = df["GeneID_std"].astype(str).map(ent2seq)
    df["seq_ok"] = df["gene_sequence"].notna() & df["gene_sequence"].astype(str).str.len().gt(0)
    dropped = df[~df["seq_ok"]].copy()
    return df[df["seq_ok"]].copy(), dropped


# ----------------------------------------------------------------------------- per-cell runner input
def build_runner_input(df_cell: pd.DataFrame, cell: str, out_dir: Path) -> Path:
    """Write a CSV in the schema expected by run_external_direct_inference_v2.load_and_clean_candidates."""
    runner_df = pd.DataFrame(
        {
            "event_id": df_cell["event_id"],            # preserved as source_event_id by the runner
            "cell_line": cell,
            "ChemicalName": df_cell["compound_name"],
            "standard_inchikey": df_cell["inchikey"],
            "smiles": df_cell["smiles"],
            "GeneSymbol": df_cell["GeneSymbol"],
            "GeneID_std": df_cell["GeneID_std"],
            "external_direction": df_cell["lit_direction"].astype(str).str.lower(),
            "gene_sequence": df_cell["gene_sequence"],
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"runner_input_{cell}.csv"
    runner_df.to_csv(path, index=False)
    return path


# ----------------------------------------------------------------------------- scoring (imports runner lazily)
def score_cell(input_csv: Path, cell: str, device: str, batch_size: int, scoring_dir: Path) -> pd.DataFrame:
    """Run DIRECT folds 0-4 for one cell, return per-event aggregate with source_event_id."""
    sys.path.insert(0, str(RUNNER.parent))
    import importlib.util

    spec = importlib.util.spec_from_file_location("direct_runner_v2", RUNNER)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)  # type: ignore
    import torch

    R.set_seed(42)
    input_hash = R.sha256_file(input_csv)
    table, _qc = R.load_and_clean_candidates(
        input_csv, source_label=f"litconc_{cell}", requested_cell=cell,
        limit_events=0, only_strong=False, max_fdr=None, min_abs_logfc=None, input_hash=input_hash,
    )
    if table.empty:
        return pd.DataFrame()

    ckpts = R.find_checkpoints(cell, FOLDS)
    if not ckpts:
        raise FileNotFoundError(f"No DIRECT checkpoints for {cell} folds={FOLDS}")

    dev = torch.device(device)
    frames = []
    for ckpt in ckpts:
        pred_one, _meta = R.infer_one_checkpoint(
            ckpt, table, batch_size=batch_size, num_workers=0, device=dev, use_amp=False,
        )
        frames.append(pred_one)
    pred = pd.concat(frames, ignore_index=True)
    agg = R.aggregate_predictions(pred)
    return agg[[
        "source_event_id", "mean_prob_up", "median_prob_up", "mean_confidence",
        "prediction_consistency", "predicted_direction", "external_direction", "n_models",
    ]].copy()


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="frozen event table CSV")
    ap.add_argument("--out", type=Path, default=FOLDER / "outputs/scored_events.csv")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true",
                    help="map sequences, list checkpoints, write per-cell runner inputs; do NOT load model")
    args = ap.parse_args()

    events = pd.read_csv(args.input, dtype=str).fillna("")
    if "event_id" not in events.columns:
        sys.exit("ERROR: input has no event_id column")
    print(f"loaded {len(events)} events from {args.input}")

    sym2ent, ent2seq = load_gene_maps()
    mapped, dropped = attach_sequences(events, sym2ent, ent2seq)
    if len(dropped):
        print(f"WARN: {len(dropped)} events dropped (no transcript sequence): "
              f"{sorted(dropped['gene_symbol'].unique())}")

    scoring_dir = FOLDER / "outputs/scoring"
    scoring_dir.mkdir(parents=True, exist_ok=True)

    # per-cell coverage + runner inputs
    per_cell_inputs = {}
    print("\n=== per-cell coverage / checkpoint availability ===")
    for cell in CELLS:
        sub = mapped[mapped["cell_line"] == cell]
        if len(sub) == 0:
            continue
        per_cell_inputs[cell] = build_runner_input(sub, cell, scoring_dir)
        ck = [f for f in FOLDS
              if (Path("/home/data/jiangyun/cgi_data_pipeline6/results_direct_legacy")
                  / cell / f"direct_legacy_r8_Fold{f}_cv5_augbest_{cell}_fold{f}.pt").exists()]
        print(f"  {cell}: {len(sub)} events | folds available: {ck} | input -> {per_cell_inputs[cell].name}")

    if args.dry_run:
        print("\n[dry-run] wrote per-cell runner inputs; skipping model load. "
              "Remove --dry-run to score.")
        return

    # full scoring
    agg_all = []
    for cell, inp in per_cell_inputs.items():
        print(f"\n=== scoring {cell} ===")
        agg_all.append(score_cell(inp, cell, args.device, args.batch_size, scoring_dir))
    agg = pd.concat([a for a in agg_all if len(a)], ignore_index=True) if agg_all else pd.DataFrame()

    # join back onto the FULL original table (read-only, no row drops)
    out = events.copy()
    amap = agg.set_index("source_event_id") if len(agg) else pd.DataFrame()
    def _get(eid, col):
        return amap.at[eid, col] if (len(amap) and eid in amap.index) else ""
    out["direct_pred_direction"] = out["event_id"].map(lambda e: _get(e, "predicted_direction"))
    out["mean_prob_up"] = out["event_id"].map(lambda e: _get(e, "mean_prob_up"))
    out["prediction_consistency"] = out["event_id"].map(lambda e: _get(e, "prediction_consistency"))
    def _conf(e):
        p = _get(e, "mean_prob_up")
        return "" if p == "" else round(float(max(float(p), 1.0 - float(p))), 4)
    out["direct_confidence"] = out["event_id"].map(_conf)
    out["match"] = [
        ("" if pd == "" else int(str(pd).lower() == str(ld).lower()))
        for pd, ld in zip(out["direct_pred_direction"], out["lit_direction"])
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    n_scored = int((out["match"] != "").sum())
    n_unscored = len(out) - n_scored
    print(f"\nwrote {args.out}  (scored {n_scored}, unscored {n_unscored})")
    if n_unscored:
        print(f"WARN: {n_unscored} events unscored — investigate (missing seq / checkpoint / cell).")
    print("Next: run analyze_concordance.py for hit-rate / CI / per-direction / baseline / strata.")


if __name__ == "__main__":
    main()
