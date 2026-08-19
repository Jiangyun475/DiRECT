#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键生成测试数据集（CSV + PKL）
================================
生成用于模型测试的少量细胞系数据，支持多种配置。

使用方法:
    # 生成推荐配置数据
    python scripts/generate_test_datasets.py --config recommended

    # 生成激进配置数据
    python scripts/generate_test_datasets.py --config aggressive

    # 自定义细胞系
    python scripts/generate_test_datasets.py --config recommended --cells MCF7 A549

输出:
    outputs/datasets_classification_{config}/
    └── {cell_name}/
        ├── dataset.csv
        ├── label_stats.json
        ├── sampling_info.json
        ├── full_data.pkl (训练用)
        ├── warm_start_splits.pkl
        ├── chemical_cold_splits.pkl
        └── meta.json
"""

import sys
import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from tqdm import tqdm
import shutil

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *


# ==================== 配置定义 ====================

CONFIGS = {
    'recommended': {
        'name': '推荐配置',
        'max_per_gene': 300,
        'max_per_compound': 80,
        'zscore_threshold': 2.0,
        'max_total_samples': 600000,
        'output_suffix': 'test_recommended'
    },
    'aggressive': {
        'name': '激进配置',
        'max_per_gene': 500,
        'max_per_compound': 150,
        'zscore_threshold': 2.0,
        'max_total_samples': 1000000,
        'output_suffix': 'test_aggressive'
    }
}

# 推荐的测试细胞系（不同规模）
RECOMMENDED_CELLS = ['MCF7', 'A549', 'PC3']  # 3个大细胞系


# ==================== 工具函数 ====================

def save_json(data, path):
    """保存JSON文件"""
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def sample_with_constraints(
    data: pd.DataFrame,
    max_per_gene: int,
    max_per_compound: int,
    max_total_samples: int,
    random_seed: int,
    label: str = ""
) -> pd.DataFrame:
    """
    在基因和化合物双重约束下进行采样
    """
    data_shuffled = data.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    gene_count = {}
    compound_count = {}
    selected_rows = []

    for idx, row in tqdm(data_shuffled.iterrows(), total=len(data_shuffled),
                         desc=f"  Sampling {label} samples", leave=False):
        if len(selected_rows) >= max_total_samples:
            break

        gene_id = row['gene_id']
        compound_id = row['compound_id']

        current_gene_count = gene_count.get(gene_id, 0)
        current_compound_count = compound_count.get(compound_id, 0)

        if current_gene_count < max_per_gene and current_compound_count < max_per_compound:
            selected_rows.append(row)
            gene_count[gene_id] = current_gene_count + 1
            compound_count[compound_id] = current_compound_count + 1

    result = pd.DataFrame(selected_rows)

    # 打印统计信息
    n_genes = len(gene_count)
    n_compounds = len(compound_count)
    print(f"    {label.capitalize()} samples: {len(result):,}")
    print(f"      Genes covered: {n_genes:,}")
    print(f"      Compounds covered: {n_compounds:,}")

    return result


# ==================== CSV生成部分 ====================

def build_classification_dataset(
    cell_name: str,
    dataset_dir: Path,
    output_dir: Path,
    config: dict,
    random_seed: int = 42
) -> dict:
    """
    为单个细胞系构建分类数据集（CSV格式）
    """
    np.random.seed(random_seed)

    print(f"\n{'='*70}")
    print(f"Generating Dataset: {cell_name}")
    print('='*70)

    # 加载原始数据
    dataset_path = dataset_dir / cell_name / 'dataset.csv'
    if not dataset_path.exists():
        print(f"  ❌ Dataset not found: {dataset_path}")
        return {'status': 'error', 'error': 'Dataset not found'}

    print(f"  Loading dataset...")

    # 分块读取
    total_rows = sum(1 for _ in open(dataset_path)) - 1
    print(f"  Total rows: {total_rows:,}")

    if total_rows > 1_000_000:
        print(f"  Using chunked processing...")
        up_samples = []
        down_samples = []
        chunk_size = 500_000

        for chunk in tqdm(pd.read_csv(dataset_path, chunksize=chunk_size),
                         desc="Processing chunks",
                         total=(total_rows // chunk_size) + 1):
            up_mask = chunk['zscore'] > config['zscore_threshold']
            up_samples.append(chunk[up_mask])

            down_mask = chunk['zscore'] < -config['zscore_threshold']
            down_samples.append(chunk[down_mask])

        up_data = pd.concat(up_samples, ignore_index=True)
        down_data = pd.concat(down_samples, ignore_index=True)
    else:
        df = pd.read_csv(dataset_path)
        up_data = df[df['zscore'] > config['zscore_threshold']]
        down_data = df[df['zscore'] < -config['zscore_threshold']]

    n_up_original = len(up_data)
    n_down_original = len(down_data)
    n_total_significant = n_up_original + n_down_original

    print(f"  Significant samples: {n_total_significant:,} ({n_total_significant/total_rows*100:.2f}%)")
    print(f"    Up-regulated: {n_up_original:,}")
    print(f"    Down-regulated: {n_down_original:,}")

    print(f"\n  Constraints:")
    print(f"    Max samples per gene: {config['max_per_gene']}")
    print(f"    Max samples per compound: {config['max_per_compound']}")

    # 采样
    print(f"\n  Sampling with constraints...")

    sampled_up = sample_with_constraints(
        up_data,
        max_per_gene=config['max_per_gene'] // 2,
        max_per_compound=config['max_per_compound'] // 2,
        max_total_samples=config['max_total_samples'] // 2,
        random_seed=random_seed,
        label="up"
    )

    sampled_down = sample_with_constraints(
        down_data,
        max_per_gene=config['max_per_gene'] // 2,
        max_per_compound=config['max_per_compound'] // 2,
        max_total_samples=config['max_total_samples'] // 2,
        random_seed=random_seed + 1,
        label="down"
    )

    # 创建标签
    sampled_up = sampled_up.copy()
    sampled_down = sampled_down.copy()
    sampled_up['label'] = 1
    sampled_down['label'] = 0

    # 合并
    final_data = pd.concat([sampled_up, sampled_down], ignore_index=True)
    final_data = final_data.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    print(f"\n  Final dataset: {len(final_data):,} samples")
    print(f"    Compounds: {final_data['compound_id'].nunique():,}")
    print(f"    Genes: {final_data['gene_id'].nunique():,}")

    # 创建输出目录
    cell_output_dir = output_dir / cell_name
    cell_output_dir.mkdir(parents=True, exist_ok=True)

    # 保存CSV
    final_data.to_csv(cell_output_dir / 'dataset.csv', index=False)

    # 统计信息
    gene_counts = final_data.groupby('gene_id').size()
    compound_counts = final_data.groupby('compound_id').size()

    stats = {
        'status': 'success',
        'cell_name': cell_name,
        'original_samples': total_rows,
        'significant_samples': n_total_significant,
        'final_samples': len(final_data),
        'n_compounds': int(final_data['compound_id'].nunique()),
        'n_genes': int(final_data['gene_id'].nunique()),
        'n_up': len(sampled_up),
        'n_down': len(sampled_down),
        'config': config,
        'gene_stats': {
            'min': int(gene_counts.min()),
            'max': int(gene_counts.max()),
            'mean': float(gene_counts.mean()),
            'std': float(gene_counts.std())
        },
        'compound_stats': {
            'min': int(compound_counts.min()),
            'max': int(compound_counts.max()),
            'mean': float(compound_counts.mean()),
            'std': float(compound_counts.std())
        }
    }

    # 保存统计信息
    label_stats = {
        'up_regulated': len(sampled_up),
        'down_regulated': len(sampled_down),
        'up_ratio': len(sampled_up) / len(final_data),
        'down_ratio': len(sampled_down) / len(final_data)
    }

    save_json(label_stats, cell_output_dir / 'label_stats.json')
    save_json(stats, cell_output_dir / 'sampling_info.json')

    return stats


# ==================== PKL转换部分 ====================

def load_compound_smiles() -> Dict[str, str]:
    """加载化合物SMILES映射"""
    print("\nLoading compound SMILES mapping...")

    df = pd.read_csv(COMPOUNDINFO_FILE, sep='\t', low_memory=False)

    smiles_col = None
    for col in ['canonical_smiles', 'smiles', 'SMILES']:
        if col in df.columns:
            smiles_col = col
            break

    if smiles_col is None:
        raise ValueError(f"No SMILES column found. Available: {df.columns.tolist()}")

    id_col = None
    for col in ['pert_id', 'compound_id', 'cmap_name']:
        if col in df.columns:
            id_col = col
            break

    mapping = {}
    for _, row in df.iterrows():
        cpd_id = str(row[id_col])
        smiles = row[smiles_col]
        if pd.notna(smiles) and smiles and smiles != 'restricted':
            mapping[cpd_id] = str(smiles)

    print(f"  Loaded {len(mapping)} compounds with valid SMILES")
    return mapping


def load_gene_sequences() -> Dict[str, str]:
    """加载基因序列映射"""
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
    """创建Chemical Cold拆分"""
    unique_smiles = data['smiles'].unique()
    np.random.seed(seed)
    np.random.shuffle(unique_smiles)

    smiles_folds = np.array_split(unique_smiles, n_folds)

    splits = []
    for fold_idx in range(n_folds):
        val_smiles = set(smiles_folds[fold_idx])
        train_smiles = set()
        for i in range(n_folds):
            if i != fold_idx:
                train_smiles.update(smiles_folds[i])

        train_idx = data[data['smiles'].isin(train_smiles)].index.tolist()
        val_idx = data[data['smiles'].isin(val_smiles)].index.tolist()
        splits.append((train_idx, val_idx))

    return splits


def create_warm_start_splits(data: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> List:
    """创建Warm Start拆分"""
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = [(train_idx.tolist(), val_idx.tolist())
              for train_idx, val_idx in kf.split(data)]
    return splits


def convert_to_pkl(
    cell: str,
    compound_smiles: Dict[str, str],
    gene_sequences: Dict[str, str],
    csv_dir: Path,
    n_folds: int = 5
) -> dict:
    """
    将CSV数据转换为PKL格式
    """
    print(f"\n{'='*70}")
    print(f"Converting to PKL: {cell}")
    print('='*70)

    # 加载CSV
    dataset_path = csv_dir / cell / 'dataset.csv'
    if not dataset_path.exists():
        print(f"  ❌ Dataset not found: {dataset_path}")
        return None

    df = pd.read_csv(dataset_path)
    print(f"  Loaded {len(df)} samples from CSV")

    # 添加SMILES
    print("  Adding SMILES...")
    df['smiles'] = df['compound_id'].map(compound_smiles)

    # 添加基因序列
    print("  Adding gene sequences...")
    df['gene_sequence'] = df['gene_id'].astype(str).map(gene_sequences)

    # 过滤无效样本
    valid_mask = df['smiles'].notna() & df['gene_sequence'].notna()
    df_valid = df[valid_mask].copy()
    df_valid = df_valid.reset_index(drop=True)

    print(f"  Valid samples: {len(df_valid)} ({len(df_valid)/len(df)*100:.1f}%)")

    if len(df_valid) == 0:
        print(f"  ❌ No valid samples for {cell}")
        return None

    # 统计
    n_compounds = df_valid['smiles'].nunique()
    n_genes = df_valid['gene_id'].nunique()
    n_pos = (df_valid['label'] == 1).sum()
    n_neg = (df_valid['label'] == 0).sum()

    print(f"  Compounds: {n_compounds}")
    print(f"  Genes: {n_genes}")
    print(f"  Labels: {n_pos} pos, {n_neg} neg")

    # 保存PKL文件
    cell_dir = csv_dir / cell

    model_data = df_valid[['smiles', 'gene_sequence', 'label']].copy()
    if 'zscore' in df_valid.columns:
        model_data['zscore'] = df_valid['zscore'].values

    model_data.to_pickle(cell_dir / 'full_data.pkl')
    print(f"  Saved: full_data.pkl ({len(model_data)} samples)")

    # 创建拆分
    print("  Creating splits...")

    warm_splits = create_warm_start_splits(model_data, n_folds)
    with open(cell_dir / 'warm_start_splits.pkl', 'wb') as f:
        pickle.dump(warm_splits, f)
    print(f"    - warm_start_splits.pkl ({n_folds} folds)")

    cold_splits = create_chemical_cold_splits(model_data, n_folds)
    with open(cell_dir / 'chemical_cold_splits.pkl', 'wb') as f:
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
    save_json(meta, cell_dir / 'meta.json')

    return meta


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='生成测试数据集（CSV + PKL）')
    parser.add_argument('--config', type=str, required=True,
                        choices=['recommended', 'aggressive'],
                        help='配置名称')
    parser.add_argument('--cells', nargs='+', help='细胞系列表（默认使用推荐细胞系）')
    parser.add_argument('--no-pkl', action='store_true',
                        help='不生成PKL文件（只生成CSV）')
    parser.add_argument('--n-folds', type=int, default=5,
                        help='交叉验证折数（默认5）')
    args = parser.parse_args()

    # 获取配置
    config = CONFIGS[args.config].copy()
    print("="*70)
    print(f"配置: {config['name']}")
    print("="*70)
    print(f"  max_per_gene: {config['max_per_gene']}")
    print(f"  max_per_compound: {config['max_per_compound']}")
    print(f"  zscore_threshold: {config['zscore_threshold']}")
    print(f"  max_total_samples: {config['max_total_samples']}")

    # 确定细胞系
    if args.cells:
        cells = args.cells
    else:
        cells = RECOMMENDED_CELLS

    print(f"\n细胞系: {', '.join(cells)}")

    # 输出目录
    csv_output_dir = OUTPUT_DIR / f"datasets_classification_{config['output_suffix']}"
    csv_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n输出目录:")
    print(f"  CSV: {csv_output_dir}")

    # ==================== 步骤1: 生成CSV ====================
    print("\n" + "="*70)
    print("步骤1: 生成CSV数据集")
    print("="*70)

    csv_results = {}
    for cell in cells:
        stats = build_classification_dataset(
            cell_name=cell,
            dataset_dir=DATASET_DIR,
            output_dir=csv_output_dir,
            config=config,
            random_seed=42
        )
        csv_results[cell] = stats

    # 保存汇总
    summary = {
        'config': config,
        'cells': cells,
        'results': csv_results
    }
    save_json(summary, csv_output_dir / 'summary.json')

    # 打印CSV生成结果
    print("\n" + "="*70)
    print("CSV生成完成！")
    print("="*70)
    print(f"\n{'细胞系':<12} {'最终样本':>12} {'化合物':>10} {'基因':>8} {'上调':>8} {'下调':>8}")
    print("-"*70)

    for cell, stats in csv_results.items():
        if stats.get('status') == 'success':
            print(f"{cell:<12} {stats['final_samples']:>12,} "
                  f"{stats['n_compounds']:>10,} {stats['n_genes']:>8,} "
                  f"{stats['n_up']:>8,} {stats['n_down']:>8,}")

    # ==================== 步骤2: 转换为PKL ====================
    if not args.no_pkl:
        print("\n" + "="*70)
        print("步骤2: 转换为PKL格式")
        print("="*70)

        # 加载映射
        compound_smiles = load_compound_smiles()
        gene_sequences = load_gene_sequences()

        pkl_results = {}
        for cell in cells:
            meta = convert_to_pkl(
                cell=cell,
                compound_smiles=compound_smiles,
                gene_sequences=gene_sequences,
                csv_dir=csv_output_dir,
                n_folds=args.n_folds
            )
            if meta:
                pkl_results[cell] = meta

        # 打印PKL转换结果
        print("\n" + "="*70)
        print("PKL转换完成！")
        print("="*70)
        print(f"\n{'细胞系':<12} {'有效样本':>12} {'化合物':>10} {'基因':>8} {'正样本':>8} {'负样本':>8}")
        print("-"*70)

        for cell, meta in pkl_results.items():
            print(f"{cell:<12} {meta['n_samples']:>12,} "
                  f"{meta['n_compounds']:>10,} {meta['n_genes']:>8,} "
                  f"{meta['n_positive']:>8,} {meta['n_negative']:>8,}")

    print("\n" + "="*70)
    print("✅ 全部完成！")
    print("="*70)
    print(f"\n数据已保存到: {csv_output_dir}")
    print(f"\n文件结构:")
    print(f"  {csv_output_dir / cells[0] / 'dataset.csv'}")
    print(f"  {csv_output_dir / cells[0] / 'sampling_info.json'}")
    if not args.no_pkl:
        print(f"  {csv_output_dir / cells[0] / 'full_data.pkl'}")
        print(f"  {csv_output_dir / cells[0] / 'warm_start_splits.pkl'}")
        print(f"  {csv_output_dir / cells[0] / 'chemical_cold_splits.pkl'}")
        print(f"  {csv_output_dir / cells[0] / 'meta.json'}")


if __name__ == "__main__":
    main()
