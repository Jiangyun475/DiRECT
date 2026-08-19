#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 8: 准备模型训练数据
========================
将pipeline数据转换为CGI模型需要的格式。

模型需要的数据格式:
    splits_dir/
    ├── full_data.pkl          # DataFrame with [smiles, gene_sequence, label]
    ├── warm_start_splits.pkl  # [(train_idx, val_idx), ...] 5-fold
    └── chemical_cold_splits.pkl

使用方法:
    # 准备单个细胞系的数据
    python scripts/08_prepare_model_data.py --cell MCF7
    
    # 准备多个细胞系
    python scripts/08_prepare_model_data.py --cell MCF7 PC3 A549
    
    # 准备所有细胞系
    python scripts/08_prepare_model_data.py --all

输出:
    outputs/model_ready/{cell_name}/
    ├── full_data.pkl
    ├── warm_start_splits.pkl
    └── chemical_cold_splits.pkl
"""

import sys
import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tqdm import tqdm

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *


def load_compound_smiles() -> Dict[str, str]:
    """加载化合物ID到SMILES的映射"""
    print("Loading compound SMILES mapping...")
    
    df = pd.read_csv(COMPOUNDINFO_FILE, sep='\t', low_memory=False)
    
    # 查找SMILES列
    smiles_col = None
    for col in ['canonical_smiles', 'smiles', 'SMILES']:
        if col in df.columns:
            smiles_col = col
            break
    
    if smiles_col is None:
        raise ValueError(f"No SMILES column found. Available: {df.columns.tolist()}")
    
    # 查找compound_id列
    id_col = None
    for col in ['pert_id', 'compound_id', 'cmap_name']:
        if col in df.columns:
            id_col = col
            break
    
    # 构建映射
    mapping = {}
    for _, row in df.iterrows():
        cpd_id = str(row[id_col])
        smiles = row[smiles_col]
        if pd.notna(smiles) and smiles and smiles != 'restricted':
            mapping[cpd_id] = str(smiles)
    
    print(f"  Loaded {len(mapping)} compounds with valid SMILES")
    return mapping


def load_gene_sequences() -> Dict[str, str]:
    """加载基因ID到序列的映射"""
    gene_seq_path = OUTPUT_DIR / 'gene_data' / 'gene_sequences.json'
    
    if not gene_seq_path.exists():
        raise FileNotFoundError(
            f"Gene sequences not found: {gene_seq_path}\n"
            "Run: python scripts/06_fetch_gene_sequences.py --fetch"
        )
    
    print(f"Loading gene sequences from {gene_seq_path}...")
    with open(gene_seq_path, 'r') as f:
        sequences = json.load(f)
    
    print(f"  Loaded {len(sequences)} gene sequences")
    return sequences


def create_chemical_cold_splits(data: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> List:
    """
    创建Chemical Cold拆分
    确保训练集和验证集的化合物不重叠
    """
    unique_smiles = data['smiles'].unique()
    np.random.seed(seed)
    np.random.shuffle(unique_smiles)
    
    # 将化合物分成n_folds份
    smiles_folds = np.array_split(unique_smiles, n_folds)
    
    splits = []
    for fold_idx in range(n_folds):
        # 验证集: 当前fold的化合物
        val_smiles = set(smiles_folds[fold_idx])
        
        # 训练集: 其他所有化合物
        train_smiles = set()
        for i in range(n_folds):
            if i != fold_idx:
                train_smiles.update(smiles_folds[i])
        
        # 获取样本索引
        train_idx = data[data['smiles'].isin(train_smiles)].index.tolist()
        val_idx = data[data['smiles'].isin(val_smiles)].index.tolist()
        
        splits.append((train_idx, val_idx))
    
    return splits


def create_warm_start_splits(data: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> List:
    """
    创建Warm Start拆分（随机拆分）
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = [(train_idx.tolist(), val_idx.tolist()) 
              for train_idx, val_idx in kf.split(data)]
    return splits


def prepare_cell_data(
    cell: str,
    compound_smiles: Dict[str, str],
    gene_sequences: Dict[str, str],
    output_dir: Path,
    use_classification: bool = True,
    n_folds: int = 5
):
    """
    准备单个细胞系的训练数据
    """
    print(f"\n{'='*60}")
    print(f"Preparing data for: {cell}")
    print('='*60)
    
    # 确定数据源
    if use_classification:
        dataset_path = OUTPUT_DIR / 'datasets_classification' / cell / 'dataset.csv'
    else:
        dataset_path = DATASET_DIR / cell / 'dataset.csv'
    
    if not dataset_path.exists():
        print(f"  ⚠️ Dataset not found: {dataset_path}")
        return None
    
    # 加载数据
    df = pd.read_csv(dataset_path)
    print(f"  Original samples: {len(df)}")
    
    # 添加SMILES列
    print("  Adding SMILES...")
    df['smiles'] = df['compound_id'].map(compound_smiles)
    
    # 添加基因序列列
    print("  Adding gene sequences...")
    df['gene_sequence'] = df['gene_id'].astype(str).map(gene_sequences)
    
    # 过滤无效样本
    valid_mask = df['smiles'].notna() & df['gene_sequence'].notna()
    df_valid = df[valid_mask].copy()
    df_valid = df_valid.reset_index(drop=True)
    
    print(f"  Valid samples: {len(df_valid)} ({len(df_valid)/len(df)*100:.1f}%)")
    
    if len(df_valid) == 0:
        print(f"  ⚠️ No valid samples for {cell}")
        return None
    
    # 统计
    n_compounds = df_valid['smiles'].nunique()
    n_genes = df_valid['gene_id'].nunique()
    n_pos = (df_valid['label'] == 1).sum()
    n_neg = (df_valid['label'] == 0).sum()
    
    print(f"  Compounds: {n_compounds}")
    print(f"  Genes: {n_genes}")
    print(f"  Labels: {n_pos} pos, {n_neg} neg")
    
    # 创建输出目录
    cell_output_dir = output_dir / cell
    cell_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存完整数据
    # 保留模型需要的列 + zscore（用于判断上下调方向）
    model_data = df_valid[['smiles', 'gene_sequence', 'label']].copy()

    # 如果原始数据有zscore列，也保存下来用于推理时判断方向
    if 'zscore' in df_valid.columns:
        model_data['zscore'] = df_valid['zscore'].values

    model_data.to_pickle(cell_output_dir / 'full_data.pkl')
    print(f"  Saved: full_data.pkl ({len(model_data)} samples)")
    
    # 创建拆分
    print("  Creating splits...")
    
    # Warm Start
    warm_splits = create_warm_start_splits(model_data, n_folds)
    with open(cell_output_dir / 'warm_start_splits.pkl', 'wb') as f:
        pickle.dump(warm_splits, f)
    print(f"    - warm_start_splits.pkl ({n_folds} folds)")
    
    # Chemical Cold
    cold_splits = create_chemical_cold_splits(model_data, n_folds)
    with open(cell_output_dir / 'chemical_cold_splits.pkl', 'wb') as f:
        pickle.dump(cold_splits, f)
    print(f"    - chemical_cold_splits.pkl ({n_folds} folds)")
    
    # 验证Chemical Cold拆分
    for i, (train_idx, val_idx) in enumerate(cold_splits):
        train_smiles = set(model_data.iloc[train_idx]['smiles'])
        val_smiles = set(model_data.iloc[val_idx]['smiles'])
        overlap = train_smiles & val_smiles
        if overlap:
            print(f"    ⚠️ Fold {i+1}: {len(overlap)} overlapping compounds!")
        else:
            print(f"    ✓ Fold {i+1}: No compound overlap")
    
    # 保存元信息
    meta = {
        'cell': cell,
        'n_samples': len(model_data),
        'n_compounds': n_compounds,
        'n_genes': n_genes,
        'n_positive': int(n_pos),
        'n_negative': int(n_neg),
        'n_folds': n_folds,
        'source': str(dataset_path)
    }
    with open(cell_output_dir / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    
    return meta


def main():
    parser = argparse.ArgumentParser(description='Prepare model training data')
    parser.add_argument('--cell', nargs='+', help='Cell line(s) to process')
    parser.add_argument('--all', action='store_true', help='Process all cell lines')
    parser.add_argument('--use-classification', action='store_true', default=True,
                        help='Use classification dataset (default: True)')
    parser.add_argument('--n-folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: outputs/model_ready)')
    args = parser.parse_args()
    
    # 确定输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = OUTPUT_DIR / 'model_ready'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("Step 8: Prepare Model Training Data")
    print("="*70)
    
    # 加载映射
    compound_smiles = load_compound_smiles()
    gene_sequences = load_gene_sequences()
    
    # 确定要处理的细胞系
    if args.all:
        if args.use_classification:
            dataset_dir = OUTPUT_DIR / 'datasets_classification'
        else:
            dataset_dir = DATASET_DIR
        
        cells = [d.name for d in dataset_dir.iterdir() 
                if d.is_dir() and (d / 'dataset.csv').exists()]
    elif args.cell:
        cells = args.cell
    else:
        print("Please specify --cell or --all")
        return
    
    print(f"\nProcessing {len(cells)} cell lines...")
    
    # 处理每个细胞系
    results = {}
    for cell in cells:
        meta = prepare_cell_data(
            cell=cell,
            compound_smiles=compound_smiles,
            gene_sequences=gene_sequences,
            output_dir=output_dir,
            use_classification=args.use_classification,
            n_folds=args.n_folds
        )
        if meta:
            results[cell] = meta
    
    # 保存汇总
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # 打印汇总
    print("\n" + "="*70)
    print("Preparation Complete!")
    print("="*70)
    print(f"\nOutput directory: {output_dir}")
    print(f"Cells processed: {len(results)}")
    
    total_samples = sum(m['n_samples'] for m in results.values())
    print(f"Total samples: {total_samples:,}")
    
    print(f"\n{'Cell':<12} {'Samples':>10} {'Compounds':>10} {'Genes':>8} {'Pos':>8} {'Neg':>8}")
    print("-"*60)
    for cell, meta in sorted(results.items(), key=lambda x: x[1]['n_samples'], reverse=True):
        print(f"{cell:<12} {meta['n_samples']:>10,} {meta['n_compounds']:>10,} "
              f"{meta['n_genes']:>8,} {meta['n_positive']:>8,} {meta['n_negative']:>8,}")
    
    print(f"\n✅ Data ready for training!")



if __name__ == "__main__":
    main()
