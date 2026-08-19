#!/usr/bin/env python3
"""Re-evaluate saved PRNet/CIGER direction checkpoints with expanded metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from protocol import (  # noqa: E402
    CELLS,
    P0_RESULTS_ROOT,
    add_threshold_diagnostics,
    masked_direction_metrics,
)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = torch.device(device)
    if out.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device}, but CUDA is not available")
    return out


def load_result(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_result(path: Path, row: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2, sort_keys=True)


def collect_prnet_arrays(model, loader: DataLoader, device: torch.device, noise_mode: str):
    model.eval()
    ys: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for fp, y, mask, weight in loader:
            logits = model(fp.to(device), noise_mode=noise_mode)
            ys.append(y.numpy())
            masks.append(mask.numpy().astype(bool))
            weights.append(weight.numpy())
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.vstack(ys), np.vstack(scores), np.vstack(masks), np.vstack(weights)


def reevaluate_prnet(cell: str, fold: int, device: torch.device, batch_size: int) -> dict[str, Any]:
    clear_sota_model_modules()
    import train_prnet_direction as prnet

    run_dir = P0_RESULTS_ROOT / "prnet_direction" / cell / f"fold{fold}"
    ckpt_path = run_dir / "best.pt"
    result_path = run_dir / "result.json"
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_args = ckpt.get("args", {})
    gene_order = list(ckpt["gene_order"])
    PAdaptor, PEncoder = prnet.import_prnet_components(Path(ckpt_args.get("prnet_root", prnet.DEFAULT_PRNET_ROOT)))
    split = prnet.build_profile_split(cell, fold, gene_order, data_root=Path(ckpt_args.get("data_root", prnet.DEFAULT_DATA_ROOT)))

    def dataset(smiles, y, mask, weight):
        return prnet.ProfileDataset(
            smiles,
            y,
            mask,
            weight,
            int(ckpt_args.get("fp_radius", 2)),
            int(ckpt_args.get("fp_bits", 1024)),
            str(ckpt_args.get("fingerprint_type", "fcfp")),
            float(ckpt_args.get("dose", 10.0)),
            not bool(ckpt_args.get("no_dose_scale", False)),
        )

    train_loader = DataLoader(dataset(split.train_smiles, split.train_y, split.train_mask, split.train_weight), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(dataset(split.val_smiles, split.val_y, split.val_mask, split.val_weight), batch_size=batch_size, shuffle=False)
    model = prnet.PRNetDirectionModel(
        PAdaptor=PAdaptor,
        PEncoder=PEncoder,
        x_dimension=len(gene_order),
        hidden_layer_sizes=list(ckpt_args.get("hidden_layer_sizes", [128])),
        z_dimension=int(ckpt_args.get("z_dimension", 64)),
        adaptor_layer_sizes=list(ckpt_args.get("adaptor_layer_sizes", [128])),
        comb_dimension=int(ckpt_args.get("comb_dimension", 64)),
        drug_dimension=int(ckpt_args.get("fp_bits", 1024)),
        noise_dimension=int(ckpt_args.get("noise_dimension", 10)),
        dropout_rate=float(ckpt_args.get("dropout", 0.05)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    noise_mode = str(ckpt_args.get("noise_mode", "zero"))
    train_y, train_scores, train_mask, train_weight = collect_prnet_arrays(model, train_loader, device, noise_mode)
    val_y, val_scores, val_mask, val_weight = collect_prnet_arrays(model, val_loader, device, noise_mode)
    metrics = masked_direction_metrics(val_y, val_scores, val_mask, val_weight)
    metrics = add_threshold_diagnostics(
        metrics,
        train_y,
        train_scores,
        train_mask,
        train_weight,
        val_y,
        val_scores,
        val_mask,
        val_weight,
    )
    row = load_result(result_path)
    row.update(metrics)
    row["metrics_note"] = "Expanded metrics: f1 is F1@0.5; calibrated threshold is selected on the training split; oracle threshold is validation-only diagnostic."
    write_result(result_path, row)
    return row


def collect_ciger_arrays(model, loader: DataLoader, gene_template, device: torch.device, fp_type: str, convert_smile_to_feature):
    import train_ciger_direction as ciger

    model.eval()
    ys: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for _, fp, y, mask, weight, _ in loader:
            fp = fp.to(device) if fp_type == "ecfp" else convert_smile_to_feature(fp, device)
            logits = ciger.forward_logits(model, fp, gene_template)
            ys.append(y.numpy())
            masks.append(mask.numpy().astype(bool))
            weights.append(weight.numpy())
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.vstack(ys), np.vstack(scores), np.vstack(masks), np.vstack(weights)


def reevaluate_ciger(cell: str, fold: int, device: torch.device, batch_size: int) -> dict[str, Any]:
    clear_sota_model_modules()
    import train_ciger_direction as ciger

    run_dir = P0_RESULTS_ROOT / "ciger_neuralfp_direction" / cell / f"fold{fold}"
    ckpt_path = run_dir / "best.pt"
    result_path = run_dir / "result.json"
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_args = ckpt.get("args", {})
    CIGER, convert_smile_to_feature = ciger.import_ciger(Path(ckpt_args.get("ciger_root", ciger.DEFAULT_CIGER_ROOT)))
    gene_order, gene_features = ciger.load_gene_features(Path(ckpt_args.get("gene_feature_csv", ciger.DEFAULT_GENE_FEATURE)))
    split = ciger.build_profile_split(
        cell,
        fold,
        gene_order,
        data_root=Path(ckpt_args.get("data_root", ciger.DEFAULT_DATA_ROOT)),
        gene_aliases=ciger.CIGER_GENE_ALIASES,
    )
    fp_type = str(ckpt_args.get("fp_type", "neural"))

    def dataset(smiles, y, mask, weight, z):
        return ciger.ProfileDataset(
            smiles,
            y,
            mask,
            weight,
            z,
            int(ckpt_args.get("fp_radius", 2)),
            int(ckpt_args.get("fp_bits", 1024)),
            fp_type,
        )

    train_loader = DataLoader(
        dataset(split.train_smiles, split.train_y, split.train_mask, split.train_weight, split.train_z),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ciger.profile_collate,
    )
    val_loader = DataLoader(
        dataset(split.val_smiles, split.val_y, split.val_mask, split.val_weight, split.val_z),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ciger.profile_collate,
    )
    gene_tensor = torch.tensor(gene_features, dtype=torch.float32, device=device)
    objective = str(ckpt_args.get("objective", "masked_bce"))
    loss_type = "point_wise_mse" if objective == "masked_bce" else str(ckpt_args.get("native_loss_type", "list_wise_rankcosine"))
    model = CIGER(
        drug_input_dim={"atom": 62, "bond": 6} if fp_type == "neural" else int(ckpt_args.get("fp_bits", 1024)),
        gene_embed=gene_tensor,
        gene_input_dim=gene_features.shape[1],
        encode_dim=int(ckpt_args.get("encode_dim", 512)),
        fp_type=fp_type,
        loss_type=loss_type,
        label_type="real",
        device=device,
        use_pert_type=False,
        use_cell_id=False,
        use_pert_idose=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    gene_template = torch.arange(len(gene_order), dtype=torch.long, device=device).unsqueeze(0)
    train_y, train_scores, train_mask, train_weight = collect_ciger_arrays(
        model, train_loader, gene_template, device, fp_type, convert_smile_to_feature
    )
    val_y, val_scores, val_mask, val_weight = collect_ciger_arrays(
        model, val_loader, gene_template, device, fp_type, convert_smile_to_feature
    )
    metrics = masked_direction_metrics(val_y, val_scores, val_mask, val_weight)
    metrics = add_threshold_diagnostics(
        metrics,
        train_y,
        train_scores,
        train_mask,
        train_weight,
        val_y,
        val_scores,
        val_mask,
        val_weight,
    )
    row = load_result(result_path)
    row.update(metrics)
    row["metrics_note"] = "Expanded metrics: f1 is F1@0.5; calibrated threshold is selected on the training split; oracle threshold is validation-only diagnostic."
    write_result(result_path, row)
    return row


def clear_sota_model_modules() -> None:
    for name in list(sys.modules):
        if name == "models" or name.startswith("models."):
            del sys.modules[name]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["prnet", "ciger"], default=["prnet", "ciger"])
    parser.add_argument("--cells", nargs="+", choices=CELLS, default=list(CELLS))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    for model_name in args.models:
        for cell in args.cells:
            for fold in args.folds:
                if model_name == "prnet":
                    row = reevaluate_prnet(cell, fold, device, args.batch_size)
                else:
                    row = reevaluate_ciger(cell, fold, device, args.batch_size)
                print(
                    f"{row['method']} {cell} fold{fold}: "
                    f"AUROC={float(row['auroc']):.4f} F1@0.5={float(row['f1']):.4f} "
                    f"F1cal={float(row['f1_calibrated']):.4f} F1oracle={float(row['f1_oracle']):.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
