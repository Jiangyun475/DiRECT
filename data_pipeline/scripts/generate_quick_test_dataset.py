#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速测试数据集生成器
==========================
生成极小规模数据集（1000条样本），用于快速验证代码和训练流程。

使用方法:
    python scripts/generate_quick_test_dataset.py

输出:
    outputs/quick_test_data/
    ├── dataset.csv
    ├── full_data.pkl
    ├── warm_start_splits.pkl
    ├── chemical_cold_splits.pkl
    └── meta.json
"""

import sys
import pickle
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *


def generate_quick_test_dataset(
    cell_name='MCF7',
    n_samples=1000,
    random_seed=42
):
    """生成快速测试数据集"""

    np.random.seed(random_seed)

    print("="*70)
    print("生成快速测试数据集")
    print("="*70)
    print(f"  细胞系: {cell_name}")
    print(f"  样本数: {n_samples}")

    # 加载原始数据
    dataset_path = DATASET_DIR / cell_name / 'dataset.csv'
    if not dataset_path.exists():
        print(f"  ❌ 原始数据不存在: {dataset_path}")
        return None

    print(f"\n  加载原始数据...")
    df = pd.read_csv(dataset_path)
    print(f"  原始数据: {len(df):,} 行")

    # 筛选显著样本
    up_data = df[df['zscore'] > 2.0]
    down_data = df[df['zscore'] < -2.0]

    print(f"  显著样本: {len(up_data):,} 上调, {len(down_data):,} 下调")

    # 随机采样
    n_up = n_samples // 2
    n_down = n_samples - n_up

    up_sampled = up_data.sample(n=min(n_up, len(up_data)), random_state=random_seed)
    down_sampled = down_data.sample(n=min(n_down, len(down_data)), random_state=random_seed+1)

    # 合并
    test_data = pd.concat([up_sampled, down_sampled], ignore_index=True)
    test_data = test_data.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    test_data['label'] = (test_data['zscore'] > 0).astype(int)

    print(f"\n  测试数据集: {len(test_data)} 样本")
    print(f"    化合物: {test_data['compound_id'].nunique()}")
    print(f"    基因: {test_data['gene_id'].nunique()}")
    print(f"    正样本: {(test_data['label']==1).sum()}")
    print(f"    负样本: {(test_data['label']==0).sum()}")

    # 加载SMILES和基因序列
    print(f"\n  加载SMILES和基因序列...")

    # 加载化合物SMILES
    df_comp = pd.read_csv(COMPOUNDINFO_FILE, sep='\t', low_memory=False)
    smiles_col = None
    for col in ['canonical_smiles', 'smiles', 'SMILES']:
        if col in df_comp.columns:
            smiles_col = col
            break
    id_col = None
    for col in ['pert_id', 'compound_id', 'cmap_name']:
        if col in df_comp.columns:
            id_col = col
            break

    compound_smiles = {}
    for _, row in df_comp.iterrows():
        cpd_id = str(row[id_col])
        smiles = row[smiles_col]
        if pd.notna(smiles) and smiles and smiles != 'restricted':
            compound_smiles[cpd_id] = str(smiles)

    # 加载基因序列
    gene_seq_path = OUTPUT_DIR / 'gene_data' / 'gene_sequences.json'
    with open(gene_seq_path, 'r') as f:
        gene_sequences = json.load(f)

    # 添加到数据
    test_data['smiles'] = test_data['compound_id'].map(compound_smiles)
    test_data['gene_sequence'] = test_data['gene_id'].astype(str).map(gene_sequences)

    # 过滤无效样本
    valid_mask = test_data['smiles'].notna() & test_data['gene_sequence'].notna()
    test_data_valid = test_data[valid_mask].copy()
    test_data_valid = test_data_valid.reset_index(drop=True)

    print(f"  有效样本: {len(test_data_valid)} ({len(test_data_valid)/len(test_data)*100:.1f}%)")

    if len(test_data_valid) == 0:
        print(f"  ❌ 没有有效样本")
        return None

    # 创建输出目录
    output_dir = OUTPUT_DIR / 'quick_test_data'
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存文件
    print(f"\n  保存文件到: {output_dir}")

    # 1. CSV
    test_data_valid.to_csv(output_dir / 'dataset.csv', index=False)
    print(f"    ✅ dataset.csv ({len(test_data_valid)} 样本)")

    # 2. PKL
    model_data = test_data_valid[['smiles', 'gene_sequence', 'label']].copy()
    if 'zscore' in test_data_valid.columns:
        model_data['zscore'] = test_data_valid['zscore'].values

    model_data.to_pickle(output_dir / 'full_data.pkl')
    print(f"    ✅ full_data.pkl ({len(model_data)} 样本)")

    # 3. 拆分（简化版：2折）
    n_folds = 2
    indices = np.arange(len(model_data))
    np.random.shuffle(indices)

    fold_size = len(indices) // n_folds

    warm_splits = []
    cold_splits = []

    for i in range(n_folds):
        val_indices = indices[i*fold_size:(i+1)*fold_size].tolist()
        train_indices = np.setdiff1d(indices, val_indices).tolist()
        warm_splits.append((train_indices, val_indices))

        # Chemical Cold（简化：直接用相同的索引）
        cold_splits.append((train_indices, val_indices))

    with open(output_dir / 'warm_start_splits.pkl', 'wb') as f:
        pickle.dump(warm_splits, f)
    print(f"    ✅ warm_start_splits.pkl ({n_folds} 折)")

    with open(output_dir / 'chemical_cold_splits.pkl', 'wb') as f:
        pickle.dump(cold_splits, f)
    print(f"    ✅ chemical_cold_splits.pkl ({n_folds} 折)")

    # 4. Meta
    meta = {
        'cell': cell_name,
        'n_samples': len(model_data),
        'n_compounds': model_data['smiles'].nunique(),
        'n_genes': model_data['gene_sequence'].nunique(),
        'n_positive': int((model_data['label'] == 1).sum()),
        'n_negative': int((model_data['label'] == 0).sum()),
        'n_folds': n_folds,
        'purpose': 'quick_test',
        'description': '快速测试数据集，用于验证代码和训练流程'
    }

    with open(output_dir / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"    ✅ meta.json")

    print(f"\n{'='*70}")
    print("✅ 快速测试数据集生成完成！")
    print('='*70)
    print(f"\n数据位置: {output_dir}")
    print(f"文件列表:")
    print(f"  - dataset.csv")
    print(f"  - full_data.pkl")
    print(f"  - warm_start_splits.pkl")
    print(f"  - chemical_cold_splits.pkl")
    print(f"  - meta.json")

    print(f"\n数据统计:")
    print(f"  样本数: {len(model_data)}")
    print(f"  化合物: {meta['n_compounds']}")
    print(f"  基因: {meta['n_genes']}")
    print(f"  正样本: {meta['n_positive']}")
    print(f"  负样本: {meta['n_negative']}")

    return meta


def main():
    parser = argparse.ArgumentParser(description='生成快速测试数据集')
    parser.add_argument('--cell', type=str, default='MCF7', help='细胞系名称')
    parser.add_argument('--samples', type=int, default=1000, help='样本数量')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    generate_quick_test_dataset(
        cell_name=args.cell,
        n_samples=args.samples,
        random_seed=args.seed
    )


if __name__ == "__main__":
    main()
