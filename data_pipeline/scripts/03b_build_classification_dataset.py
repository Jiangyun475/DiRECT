#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 3b: 构建分类数据集
=======================
从原始数据集中筛选显著变化的样本，构建用于分类任务的数据集。

核心策略：
1. 只保留显著变化的样本（|Z| > threshold）
2. 标签：上调(1) vs 下调(0)
3. 可选：降采样到目标大小
4. 平衡采样（上调和下调各一半）

使用方法:
    python scripts/03b_build_classification_dataset.py
    python scripts/03b_build_classification_dataset.py --max-samples 50000 --threshold 2.0
    python scripts/03b_build_classification_dataset.py --cells MCF7 PC3 A549

输出:
    outputs/datasets_classification/
    ├── {cell_name}/
    │   ├── dataset.csv           # 分类数据集
    │   ├── label_stats.json      # 标签统计
    │   └── sampling_info.json    # 采样信息
    └── summary.json
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import json

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *
from src.utils import save_json, load_json


def build_classification_dataset(
    cell_name: str,
    dataset_dir: Path,
    output_dir: Path,
    zscore_threshold: float = 2.0,
    max_samples: int = 50000,
    balance: bool = True,
    random_seed: int = 42
) -> dict:
    """
    为单个细胞系构建分类数据集
    
    策略：
    1. 筛选 |Z| > threshold 的显著样本
    2. 标签：Z > threshold → 上调(1), Z < -threshold → 下调(0)
    3. 平衡采样：上调和下调各取一半
    4. 如果超过max_samples，进行降采样
    
    Args:
        cell_name: 细胞系名称
        dataset_dir: 原始数据集目录
        output_dir: 输出目录
        zscore_threshold: Z-score阈值
        max_samples: 最大样本数
        balance: 是否平衡采样
        random_seed: 随机种子
        
    Returns:
        统计信息字典
    """
    np.random.seed(random_seed)
    
    print(f"\n[Building Classification Dataset] {cell_name}")
    
    # 加载原始数据集
    dataset_path = dataset_dir / cell_name / 'dataset.csv'
    if not dataset_path.exists():
        print(f"  WARNING: Dataset not found for {cell_name}")
        return {'status': 'error', 'error': 'Dataset not found'}
    
    # 分块读取大文件（节省内存）
    print(f"  Loading dataset...")
    
    # 先统计行数
    total_rows = sum(1 for _ in open(dataset_path)) - 1  # 减去header
    print(f"  Total rows: {total_rows:,}")
    
    # 如果数据量很大，使用分块处理
    if total_rows > 1_000_000:
        print(f"  Using chunked processing...")
        up_samples = []
        down_samples = []
        
        chunk_size = 500_000
        for chunk in tqdm(pd.read_csv(dataset_path, chunksize=chunk_size), 
                         desc="Processing chunks",
                         total=(total_rows // chunk_size) + 1):
            # 筛选上调
            up_mask = chunk['zscore'] > zscore_threshold
            up_samples.append(chunk[up_mask])
            
            # 筛选下调
            down_mask = chunk['zscore'] < -zscore_threshold
            down_samples.append(chunk[down_mask])
        
        up_data = pd.concat(up_samples, ignore_index=True)
        down_data = pd.concat(down_samples, ignore_index=True)
        
    else:
        # 小数据量直接加载
        df = pd.read_csv(dataset_path)
        up_data = df[df['zscore'] > zscore_threshold]
        down_data = df[df['zscore'] < -zscore_threshold]
    
    n_up_original = len(up_data)
    n_down_original = len(down_data)
    n_total_significant = n_up_original + n_down_original
    
    print(f"  Significant samples: {n_total_significant:,} ({n_total_significant/total_rows*100:.2f}%)")
    print(f"    Up-regulated (Z>{zscore_threshold}): {n_up_original:,}")
    print(f"    Down-regulated (Z<-{zscore_threshold}): {n_down_original:,}")
    
    # 采样策略
    if balance:
        # 平衡采样：上调和下调各取一半
        n_per_class = max_samples // 2
        
        # 如果某一类不够，调整
        n_up = min(n_up_original, n_per_class)
        n_down = min(n_down_original, n_per_class)
        
        # 如果总数还是超过max_samples，进一步限制
        if n_up + n_down > max_samples:
            n_up = max_samples // 2
            n_down = max_samples // 2
        
        # 采样
        if n_up < n_up_original:
            up_data = up_data.sample(n=n_up, random_state=random_seed)
        if n_down < n_down_original:
            down_data = down_data.sample(n=n_down, random_state=random_seed)
            
    else:
        # 不平衡采样：按原始比例采样
        if n_total_significant > max_samples:
            sample_ratio = max_samples / n_total_significant
            up_data = up_data.sample(frac=sample_ratio, random_state=random_seed)
            down_data = down_data.sample(frac=sample_ratio, random_state=random_seed)
    
    # 创建分类标签
    up_data = up_data.copy()
    down_data = down_data.copy()
    up_data['label'] = 1      # 上调
    down_data['label'] = 0    # 下调
    
    # 合并
    final_data = pd.concat([up_data, down_data], ignore_index=True)
    
    # 打乱顺序
    final_data = final_data.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    print(f"  Final dataset: {len(final_data):,} samples")
    print(f"    Up (label=1): {len(up_data):,}")
    print(f"    Down (label=0): {len(down_data):,}")
    
    # 创建输出目录
    cell_output_dir = output_dir / cell_name
    cell_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存数据集
    final_data.to_csv(cell_output_dir / 'dataset.csv', index=False)
    
    # 统计信息
    stats = {
        'status': 'success',
        'cell_name': cell_name,
        'original_samples': total_rows,
        'significant_samples': n_total_significant,
        'significant_ratio': n_total_significant / total_rows,
        'final_samples': len(final_data),
        'n_up': len(up_data),
        'n_down': len(down_data),
        'n_compounds': int(final_data['compound_id'].nunique()),
        'n_genes': int(final_data['gene_id'].nunique()),
        'zscore_threshold': zscore_threshold,
        'max_samples': max_samples,
        'balance': balance
    }
    
    # 标签统计
    label_stats = {
        'up_regulated': len(up_data),
        'down_regulated': len(down_data),
        'up_ratio': len(up_data) / len(final_data),
        'down_ratio': len(down_data) / len(final_data),
        'original_up': n_up_original,
        'original_down': n_down_original
    }
    
    save_json(label_stats, cell_output_dir / 'label_stats.json')
    save_json(stats, cell_output_dir / 'sampling_info.json')
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='Build classification datasets')
    parser.add_argument('--cells', nargs='+', help='Cell lines to process (default: all)')
    parser.add_argument('--threshold', type=float, default=2.0,
                        help='Z-score threshold for significance (default: 2.0)')
    parser.add_argument('--max-samples', type=int, default=50000,
                        help='Maximum samples per cell line (default: 50000)')
    parser.add_argument('--no-balance', action='store_true',
                        help='Disable balanced sampling')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    print("=" * 70)
    print("Step 3b: Build Classification Datasets")
    print("=" * 70)
    
    # 检查原始数据集目录
    if not DATASET_DIR.exists():
        print("ERROR: Dataset directory not found. Run step 3 first.")
        sys.exit(1)
    
    # 输出目录
    output_dir = OUTPUT_DIR / 'datasets_classification'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Configuration]")
    print(f"  Z-score threshold: {args.threshold}")
    print(f"  Max samples per cell: {args.max_samples:,}")
    print(f"  Balanced sampling: {not args.no_balance}")
    print(f"  Output directory: {output_dir}")
    
    # 确定要处理的细胞系
    if args.cells:
        cells = args.cells
    else:
        # 获取所有有数据集的细胞系
        cells = [d.name for d in DATASET_DIR.iterdir() 
                 if d.is_dir() and (d / 'dataset.csv').exists()]
    
    print(f"  Cells to process: {len(cells)}")
    
    # 处理每个细胞系
    all_stats = {}
    total_samples = 0
    
    for cell in cells:
        stats = build_classification_dataset(
            cell_name=cell,
            dataset_dir=DATASET_DIR,
            output_dir=output_dir,
            zscore_threshold=args.threshold,
            max_samples=args.max_samples,
            balance=not args.no_balance,
            random_seed=args.seed
        )
        all_stats[cell] = stats
        if stats['status'] == 'success':
            total_samples += stats['final_samples']
    
    # 保存汇总
    summary = {
        'config': {
            'zscore_threshold': args.threshold,
            'max_samples': args.max_samples,
            'balance': not args.no_balance,
            'random_seed': args.seed
        },
        'total_cells': len(cells),
        'successful_cells': sum(1 for s in all_stats.values() if s.get('status') == 'success'),
        'total_samples': total_samples,
        'cells': all_stats
    }
    save_json(summary, output_dir / 'summary.json')
    
    # 打印统计
    print("\n" + "=" * 70)
    print("Step 3b Complete!")
    print("=" * 70)
    print(f"\n[Summary]")
    print(f"  Output directory: {output_dir}")
    print(f"  Successful: {summary['successful_cells']}/{len(cells)}")
    print(f"  Total classification samples: {total_samples:,}")
    
    # 打印各细胞系统计
    print(f"\n[Per-cell Statistics]")
    print(f"{'Cell':<12} {'Original':>12} {'Significant':>12} {'Final':>10} {'Up':>8} {'Down':>8}")
    print("-" * 70)
    
    for cell, stats in sorted(all_stats.items(), key=lambda x: x[1].get('final_samples', 0), reverse=True):
        if stats.get('status') == 'success':
            print(f"{cell:<12} {stats['original_samples']:>12,} {stats['significant_samples']:>12,} "
                  f"{stats['final_samples']:>10,} {stats['n_up']:>8,} {stats['n_down']:>8,}")


if __name__ == "__main__":
    main()