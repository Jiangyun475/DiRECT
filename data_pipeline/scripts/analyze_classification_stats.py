#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统计分类数据集中每个细胞系的化合物和基因数量
"""

import pandas as pd
from pathlib import Path

# 分类数据集目录
dataset_dir = Path("outputs/datasets_classification")

# 统计结果
results = []

for cell_dir in sorted(dataset_dir.iterdir()):
    if not cell_dir.is_dir():
        continue
    
    dataset_path = cell_dir / "dataset.csv"
    if not dataset_path.exists():
        continue
    
    # 加载数据
    df = pd.read_csv(dataset_path)
    
    n_samples = len(df)
    n_compounds = df['compound_id'].nunique()
    n_genes = df['gene_id'].nunique()
    n_up = (df['label'] == 1).sum()
    n_down = (df['label'] == 0).sum()
    
    # 计算平均每个化合物影响多少基因
    avg_genes_per_compound = n_samples / n_compounds
    
    results.append({
        'cell': cell_dir.name,
        'samples': n_samples,
        'compounds': n_compounds,
        'genes': n_genes,
        'up': n_up,
        'down': n_down,
        'avg_genes_per_cpd': avg_genes_per_compound
    })

# 转为DataFrame
df_results = pd.DataFrame(results)
df_results = df_results.sort_values('samples', ascending=False)

# 打印结果
print("=" * 100)
print("Classification Dataset Statistics")
print("=" * 100)
print(f"\n{'Cell':<12} {'Samples':>10} {'Compounds':>10} {'Genes':>8} {'Up':>8} {'Down':>8} {'Avg Genes/Cpd':>14}")
print("-" * 100)

for _, row in df_results.iterrows():
    print(f"{row['cell']:<12} {row['samples']:>10,} {row['compounds']:>10,} {row['genes']:>8} "
          f"{row['up']:>8,} {row['down']:>8,} {row['avg_genes_per_cpd']:>14.1f}")

print("-" * 100)
print(f"{'TOTAL':<12} {df_results['samples'].sum():>10,} {'-':>10} {'-':>8} "
      f"{df_results['up'].sum():>8,} {df_results['down'].sum():>8,}")

# 汇总统计
print(f"\n[Summary]")
print(f"  Total cells: {len(df_results)}")
print(f"  Total samples: {df_results['samples'].sum():,}")
print(f"  Compounds range: {df_results['compounds'].min():,} - {df_results['compounds'].max():,}")
print(f"  Genes range: {df_results['genes'].min()} - {df_results['genes'].max()}")
print(f"  Avg compounds per cell: {df_results['compounds'].mean():.0f}")
print(f"  Avg genes per cell: {df_results['genes'].mean():.0f}")

# 保存结果
df_results.to_csv(dataset_dir / "cell_statistics.csv", index=False)
print(f"\nSaved to {dataset_dir / 'cell_statistics.csv'}")
