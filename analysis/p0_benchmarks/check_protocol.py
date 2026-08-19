#!/usr/bin/env python3
"""Preflight check for P0 baseline data protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

from protocol import CELLS, DEFAULT_DATA_ROOT, P0_ROOT, assert_protocol, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", default=list(CELLS))
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=P0_ROOT / "protocol_check.json")
    args = parser.parse_args()

    payload = {"data_root": str(args.data_root), "cells": []}
    for cell in args.cells:
        info = assert_protocol(cell, args.data_root)
        payload["cells"].append(info)
        print(
            f"{cell}: rows={info['n_rows']:,} smiles={info['n_smiles']:,} "
            f"genes={info['n_genes']} pos={info['positive_rate']:.4f}"
        )
        for row in info["folds"]:
            print(
                f"  fold{row['fold']}: train_rows={row['train_rows']:,} "
                f"val_rows={row['val_rows']:,} train_smiles={row['train_smiles']:,} "
                f"val_smiles={row['val_smiles']:,} overlap={row['smiles_overlap']}"
            )
    write_json(args.out, payload)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
