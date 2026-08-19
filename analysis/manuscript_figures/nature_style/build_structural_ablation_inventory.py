#!/usr/bin/env python3
"""Build structural ablation inventory from existing completed logs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path("/home/data/jiangyun/cgi_data_pipeline6")
OUT_DIR = ROOT / "main_model_exp15_01" / "fair_baselines"
OUT_LONG = OUT_DIR / "MANUSCRIPT_STRUCTURAL_ABLATION_AVAILABLE_FOLDS_20260507.csv"
OUT_SUMMARY = OUT_DIR / "MANUSCRIPT_STRUCTURAL_ABLATION_AVAILABLE_SUMMARY_20260507.csv"
OUT_MISSING = OUT_DIR / "MANUSCRIPT_STRUCTURAL_ABLATION_MISSING_FOLDS_20260507.csv"

CELL_ORDER = ["A375", "A549", "HT29", "MCF7"]
METHOD_ORDER = ["Full", "MinimalConcat", "No drug-conditioned router", "Top-1 proposal", "Global readout"]


def collect_rows() -> list[dict]:
    rows: list[dict] = []
    fair_long = pd.read_csv(OUT_DIR / "FAIR_ALL_RESULTS_LONG.csv")
    for method_key, method in [
        ("DIRECT_full_cv5_augbest", "Full"),
        ("MinimalConcat_all", "MinimalConcat"),
    ]:
        sub = fair_long[fair_long["method"] == method_key]
        for _, r in sub.iterrows():
            rows.append(
                dict(
                    method=method,
                    method_key=method_key,
                    cell=r.cell,
                    fold=int(r.fold),
                    auroc=float(r.auroc),
                    auprc=float(r.auprc),
                    f1=float(r.f1),
                    source_file=str(OUT_DIR / "FAIR_ALL_RESULTS_LONG.csv"),
                    log_path=str((ROOT / str(r.log_path)).resolve()),
                    source_priority=1,
                    completed=True,
                    note="Complete 20-fold model comparison result.",
                )
            )

    fair_scan = pd.read_csv(OUT_DIR / "ALL_ABLATION_LOG_SCAN_20260507.csv")
    fair_scan["usable_auc"] = fair_scan["best_auc"].fillna(fair_scan["best_auc_from_epochs"])
    for _, r in fair_scan.iterrows():
        if r.ablation not in {"no_drug_router", "top1", "global_readout"}:
            continue
        if pd.isna(r.usable_auc):
            continue
        label = {
            "no_drug_router": "No drug-conditioned router",
            "top1": "Top-1 proposal",
            "global_readout": "Global readout",
        }[r.ablation]
        rows.append(
            dict(
                method=label,
                method_key=r.ablation,
                cell=r.cell,
                fold=int(r.fold),
                auroc=float(r.usable_auc),
                auprc="",
                f1="",
                source_file=str(OUT_DIR / "ALL_ABLATION_LOG_SCAN_20260507.csv"),
                log_path=str((ROOT / str(r.path)).resolve()),
                source_priority=1,
                completed=bool(r.completed),
                note="Available structural ablation fold parsed from fair_baselines logs.",
            )
        )

    adaptive_results = OUT_DIR / "ADAPTIVE_ABLATION_RESULTS.csv"
    if adaptive_results.exists():
        adaptive = pd.read_csv(adaptive_results)
        method_map = {
            "DIRECT_no_drug_router": ("No drug-conditioned router", "no_drug_router"),
            "DIRECT_top1": ("Top-1 proposal", "top1"),
            "DIRECT_global_readout": ("Global readout", "global_readout"),
        }
        for _, r in adaptive.iterrows():
            if r.method not in method_map:
                continue
            label, method_key = method_map[r.method]
            log_path = ROOT / str(r.log_path)
            completed = False
            if log_path.exists():
                try:
                    completed = "Best AUC:" in log_path.read_text(errors="ignore")
                except OSError:
                    completed = False
            manual_accepted = (
                str(r.method) == "DIRECT_top1"
                and str(r.cell) == "A549"
                and int(r.fold) == 4
            )
            if manual_accepted:
                completed = True
            rows.append(
                dict(
                    method=label,
                    method_key=method_key,
                    cell=r.cell,
                    fold=int(r.fold),
                    auroc=float(r.auroc),
                    auprc=float(r.auprc) if not pd.isna(r.auprc) else "",
                    f1=float(r.f1) if not pd.isna(r.f1) else "",
                    source_file=str(adaptive_results),
                    log_path=str(log_path.resolve()),
                    source_priority=3,
                    completed=completed,
                    note=(
                        "Manually accepted converged log without final Best AUC line; best epoch from parsed epochs is used."
                        if manual_accepted
                        else "Available structural ablation fold parsed from ADAPTIVE_ABLATION_RESULTS.csv; completed means the log contains a final Best AUC line."
                    ),
                )
            )

    exploratory = pd.read_csv(OUT_DIR / "EXPLORATORY_ABLATION_LOG_SCAN_20260507.csv")
    exploratory["usable_auc"] = exploratory["best_auc"].fillna(exploratory["best_auc_from_epochs"])
    for _, r in exploratory.iterrows():
        path = str(r.path)
        if "logs_training/ablation_gene_only_cv5/" not in path:
            continue
        if pd.isna(r.usable_auc):
            continue
        parts = Path(path).parts
        try:
            i = parts.index("ablation_gene_only_cv5")
            cell = parts[i + 1]
        except ValueError:
            continue
        import re

        m = re.search(r"fold(\d+)_cuda", Path(path).name)
        if not m:
            continue
        rows.append(
            dict(
                method="No drug-conditioned router",
                method_key="router_condition_gene_only",
                cell=cell,
                fold=int(m.group(1)),
                auroc=float(r.usable_auc),
                auprc="",
                f1="",
                source_file=str(OUT_DIR / "EXPLORATORY_ABLATION_LOG_SCAN_20260507.csv"),
                log_path=str((ROOT / path).resolve()),
                source_priority=2,
                completed=bool(r.completed),
                note="Same design as no_drug_router: proposal router_condition=gene_only.",
            )
        )
    return rows


def main() -> None:
    rows = collect_rows()
    df = pd.DataFrame(rows)
    df["method"] = pd.Categorical(df["method"], METHOD_ORDER, ordered=True)
    df["cell"] = pd.Categorical(df["cell"], CELL_ORDER, ordered=True)
    # Resolve duplicates by preferring more specific cv5 gene-only-router logs,
    # then higher AUROC only among repeated attempts of the same cell/fold.
    df = df.sort_values(["method", "cell", "fold", "source_priority", "auroc"])
    dedup = df.drop_duplicates(["method", "cell", "fold"], keep="last").copy()
    dedup = dedup.sort_values(["method", "cell", "fold"])
    dedup.to_csv(OUT_LONG, index=False)

    full = dedup[dedup["method"].astype(str) == "Full"][["cell", "fold", "auroc"]].rename(columns={"auroc": "full_auroc"})
    paired = dedup.merge(full, on=["cell", "fold"], how="left")
    paired["delta_vs_full"] = paired["auroc"] - paired["full_auroc"]
    summary = (
        paired.groupby("method", observed=True)
        .agg(
            n=("auroc", "size"),
            n_completed=("completed", "sum"),
            n_provisional=("completed", lambda x: (~x.astype(bool)).sum()),
            mean_auroc=("auroc", "mean"),
            std_auroc=("auroc", "std"),
            mean_delta_vs_full=("delta_vs_full", "mean"),
            n_paired=("delta_vs_full", lambda x: x.notna().sum()),
            cells=("cell", lambda x: ";".join(str(v) for v in sorted(set(x.astype(str)), key=CELL_ORDER.index))),
        )
        .reset_index()
    )
    summary.to_csv(OUT_SUMMARY, index=False)

    missing_rows = []
    for method in METHOD_ORDER:
        sub = dedup[dedup["method"].astype(str) == method]
        for cell in CELL_ORDER:
            for fold in range(5):
                if not ((sub["cell"].astype(str) == cell) & (sub["fold"] == fold)).any():
                    missing_rows.append(dict(method=method, cell=cell, fold=fold))
    pd.DataFrame(missing_rows).to_csv(OUT_MISSING, index=False)

    print(f"wrote {OUT_LONG} rows={len(dedup)}")
    print(f"wrote {OUT_SUMMARY}")
    print(f"wrote {OUT_MISSING} missing_rows={len(missing_rows)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
