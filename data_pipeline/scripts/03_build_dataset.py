#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 3: 构建数据集
==================
将表达矩阵转换为训练用的数据集格式。

核心概念：
- 每个样本是一个 (化合物, 基因, 细胞系) 三元组
- 标签是该化合物对该基因的表达影响（Z-score或分类标签）

使用方法:
    python scripts/03_build_dataset.py [--cells CELL1 CELL2 ...] [--label-type binary|ternary|regression]

输出:
    outputs/datasets/
    ├── {cell_name}/
    │   ├── dataset.csv         # 完整数据集
    │   ├── label_stats.json    # 标签统计
    │   └── compound_gene_matrix.npz  # 稀疏矩阵格式（可选）
    └── dataset_summary.json
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import sparse
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *
from src.utils import timer, save_json, load_json, create_label_from_zscore


def build_dataset_for_cell(
    cell_name: str,
    expression_dir: Path,
    filtered_siginfo: pd.DataFrame,
    output_dir: Path,
    label_type: str = 'binary',
    zscore_threshold: float = 2.0
):
    """
    为单个细胞系构建数据集
    
    数据集格式：
    - compound_id: 化合物ID
    - gene_id: 基因ID
    - zscore: 原始Z-score
    - label: 分类标签（如果label_type不是regression）
    
    Args:
        cell_name: 细胞系名称
        expression_dir: 表达矩阵目录
        filtered_siginfo: 筛选后的签名信息
        output_dir: 输出目录
        label_type: 标签类型
        zscore_threshold: 显著性阈值
    """
    print(f"\n[Building Dataset] {cell_name}")
    
    # 加载表达矩阵
    cell_expr_dir = expression_dir / cell_name
    if not cell_expr_dir.exists():
        print(f"  WARNING: Expression data not found for {cell_name}")
        return {'status': 'error', 'error': 'Expression data not found'}
    
    expression = pd.read_csv(cell_expr_dir / 'expression.csv', index_col=0)
    sig_compound_map = pd.read_csv(cell_expr_dir / 'sig_compound_map.csv')
    
    print(f"  Expression shape: {expression.shape}")
    print(f"  Signatures: {len(sig_compound_map)}")
    
    # 获取该细胞系的签名信息
    cell_sigs = filtered_siginfo[filtered_siginfo['cell_iname'] == cell_name]
    
    # 合并签名和化合物信息
    sig_compound_map = sig_compound_map.set_index('sig_id')
    
    # 对于每个化合物，取多个重复的平均值
    print("  Aggregating replicates by compound...")
    
    # 创建签名到化合物的映射
    expression['pert_id'] = expression.index.map(
        lambda x: sig_compound_map.loc[x, 'pert_id'] if x in sig_compound_map.index else None
    )
    expression = expression.dropna(subset=['pert_id'])
    
    # 按化合物聚合（取平均）
    gene_cols = [c for c in expression.columns if c != 'pert_id']
    compound_expression = expression.groupby('pert_id')[gene_cols].mean()
    
    print(f"  Unique compounds: {len(compound_expression)}")
    print(f"  Genes: {len(gene_cols)}")
    
    # 转换为长格式数据集
    print("  Converting to long format...")
    
    # 方法1：使用melt（适合中等规模数据）
    dataset_rows = []
    
    for compound_id in tqdm(compound_expression.index, desc="Processing compounds", leave=False):
        for gene_id in gene_cols:
            zscore = compound_expression.loc[compound_id, gene_id]
            dataset_rows.append({
                'compound_id': compound_id,
                'gene_id': gene_id,
                'zscore': zscore
            })
    
    dataset = pd.DataFrame(dataset_rows)
    
    # 添加标签
    if label_type == 'regression':
        dataset['label'] = dataset['zscore']
    else:
        dataset['label'] = create_label_from_zscore(
            dataset['zscore'].values,
            threshold=zscore_threshold,
            label_type=label_type
        )
    
    print(f"  Dataset size: {len(dataset):,}")
    
    # 创建输出目录
    cell_dataset_dir = output_dir / cell_name
    cell_dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存数据集
    dataset.to_csv(cell_dataset_dir / 'dataset.csv', index=False)
    
    # 计算标签统计
    if label_type == 'binary':
        label_stats = {
            'positive': int((dataset['label'] == 1).sum()),
            'negative': int((dataset['label'] == 0).sum()),
            'positive_ratio': float((dataset['label'] == 1).mean())
        }
    elif label_type == 'ternary':
        label_stats = {
            'upregulated': int((dataset['label'] == 1).sum()),
            'unchanged': int((dataset['label'] == 0).sum()),
            'downregulated': int((dataset['label'] == -1).sum())
        }
    else:
        label_stats = {
            'mean': float(dataset['label'].mean()),
            'std': float(dataset['label'].std()),
            'min': float(dataset['label'].min()),
            'max': float(dataset['label'].max())
        }
    
    label_stats['total'] = len(dataset)
    label_stats['n_compounds'] = int(dataset['compound_id'].nunique())
    label_stats['n_genes'] = int(dataset['gene_id'].nunique())
    
    save_json(label_stats, cell_dataset_dir / 'label_stats.json')
    
    # 也保存化合物-基因矩阵格式（稀疏格式，节省空间）
    print("  Saving compound-gene matrix...")
    compounds = sorted(dataset['compound_id'].unique())
    genes = sorted(dataset['gene_id'].unique())
    
    compound_to_idx = {c: i for i, c in enumerate(compounds)}
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    
    # 保存索引映射
    save_json({
        'compounds': compounds,
        'genes': [str(g) for g in genes],  # 转为字符串以便JSON序列化
        'n_compounds': len(compounds),
        'n_genes': len(genes)
    }, cell_dataset_dir / 'index_mapping.json')
    
    print(f"  Saved dataset to {cell_dataset_dir}")
    
    return {
        'status': 'success',
        'n_samples': len(dataset),
        'n_compounds': len(compounds),
        'n_genes': len(genes),
        'label_stats': label_stats
    }


def main():
    parser = argparse.ArgumentParser(description='Build datasets')
    parser.add_argument('--cells', nargs='+', help='Cell lines to process')
    parser.add_argument('--label-type', choices=['binary', 'ternary', 'regression'],
                        default='binary', help='Label type')
    parser.add_argument('--threshold', type=float, default=2.0,
                        help='Z-score threshold for significance')
    args = parser.parse_args()
    
    print("=" * 70)
    print("Step 3: Build Datasets")
    print("=" * 70)
    
    # 检查前置步骤
    filtered_siginfo_path = FILTERED_DIR / 'filtered_siginfo.csv'
    if not filtered_siginfo_path.exists():
        print("ERROR: filtered_siginfo.csv not found. Run step 1 first.")
        sys.exit(1)
    
    if not EXPRESSION_DIR.exists():
        print("ERROR: Expression directory not found. Run step 2 first.")
        sys.exit(1)
    
    # 加载数据
    print("\n[Loading data]")
    filtered_siginfo = pd.read_csv(filtered_siginfo_path)
    
    # 确定要处理的细胞系
    if args.cells:
        cells = args.cells
    else:
        filter_config = load_json(FILTERED_DIR / 'filter_config.json')
        cells = filter_config['cells']['all']
    
    # 只处理有表达数据的细胞系
    available_cells = [c for c in cells if (EXPRESSION_DIR / c).exists()]
    print(f"  Cells to process: {len(available_cells)}")
    print(f"  Label type: {args.label_type}")
    print(f"  Z-score threshold: {args.threshold}")
    
    # 构建数据集
    summary = {}
    
    for cell in available_cells:
        result = build_dataset_for_cell(
            cell_name=cell,
            expression_dir=EXPRESSION_DIR,
            filtered_siginfo=filtered_siginfo,
            output_dir=DATASET_DIR,
            label_type=args.label_type,
            zscore_threshold=args.threshold
        )
        summary[cell] = result
    
    # 保存汇总
    summary['config'] = {
        'label_type': args.label_type,
        'zscore_threshold': args.threshold
    }
    save_json(summary, DATASET_DIR / 'dataset_summary.json')
    
    # 打印统计
    n_success = sum(1 for k, v in summary.items() 
                    if k != 'config' and v.get('status') == 'success')
    
    print("\n" + "=" * 70)
    print("Step 3 Complete!")
    print("=" * 70)
    print(f"\nOutput directory: {DATASET_DIR}")
    print(f"Successful: {n_success}/{len(available_cells)}")
    
    # 打印总样本数
    total_samples = sum(v.get('n_samples', 0) for k, v in summary.items() 
                        if k != 'config' and v.get('status') == 'success')
    print(f"Total samples: {total_samples:,}")


if __name__ == "__main__":
    main()