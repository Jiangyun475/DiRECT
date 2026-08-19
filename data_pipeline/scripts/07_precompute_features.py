#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 7: 预计算特征
==================
将化学品-基因对转换为可训练的特征向量。

特征组成：
1. 化学品: Morgan指纹 (ECFP4, 1024维)
2. 基因: k-mer频率向量 (3-mer, 64维)
3. 总特征: 1088维

使用方法:
    # 预计算所有细胞系的特征
    python scripts/07_precompute_features.py --use-classification
    
    # 只处理特定细胞系
    python scripts/07_precompute_features.py --use-classification --cells MCF7 PC3

输出:
    outputs/features_classification/
    ├── {cell_name}/
    │   ├── X.npy              # 特征矩阵 (n_samples, feature_dim)
    │   ├── y.npy              # 标签向量 (n_samples,)
    │   ├── valid_indices.npy  # 有效样本索引
    │   └── meta.json          # 元信息
    └── summary.json
"""

import sys
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *
from src.feature_extractor import FeatureExtractor


def precompute_features(
    use_classification: bool = True,
    cells: list = None,
    fingerprint_size: int = 1024,
    kmer_size: int = 3
):
    """预计算特征"""
    
    print("=" * 70)
    print("Step 7: Precompute Features")
    print("=" * 70)
    
    # 确定数据集目录
    if use_classification:
        dataset_dir = OUTPUT_DIR / 'datasets_classification'
        output_dir = OUTPUT_DIR / 'features_classification'
        print("\n[Using Classification Dataset]")
    else:
        dataset_dir = DATASET_DIR
        output_dir = OUTPUT_DIR / 'features'
        print("\n[Using Full Dataset]")
    
    # 检查前置条件
    gene_sequences_path = OUTPUT_DIR / 'gene_data' / 'gene_sequences.json'
    
    if not dataset_dir.exists():
        print(f"ERROR: Dataset directory not found: {dataset_dir}")
        print("Run step 3 or 3b first.")
        sys.exit(1)
    
    if not gene_sequences_path.exists():
        print(f"ERROR: Gene sequences not found: {gene_sequences_path}")
        print("Run: python scripts/06_fetch_gene_sequences.py --fetch")
        sys.exit(1)
    
    if not COMPOUNDINFO_FILE.exists():
        print(f"ERROR: Compound info not found: {COMPOUNDINFO_FILE}")
        sys.exit(1)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化特征提取器
    print("\n[Initializing Feature Extractor]")
    extractor = FeatureExtractor(
        compoundinfo_path=COMPOUNDINFO_FILE,
        gene_sequences_path=gene_sequences_path,
        fingerprint_size=fingerprint_size,
        kmer_size=kmer_size
    )
    extractor.load()
    
    print(f"\n[Feature Dimensions]")
    print(f"  Compound (Morgan FP): {extractor.compound_feature_dim}")
    print(f"  Gene ({kmer_size}-mer freq): {extractor.gene_feature_dim}")
    print(f"  Total: {extractor.feature_dim}")
    
    # 确定要处理的细胞系
    if cells is None:
        cells = [d.name for d in dataset_dir.iterdir() 
                if d.is_dir() and (d / 'dataset.csv').exists()]
    
    print(f"\n[Processing {len(cells)} cell lines]")
    
    summary = {
        'config': {
            'fingerprint_size': fingerprint_size,
            'fingerprint_type': 'morgan',
            'fingerprint_radius': 2,
            'kmer_size': kmer_size,
            'feature_dim': extractor.feature_dim,
            'compound_dim': extractor.compound_feature_dim,
            'gene_dim': extractor.gene_feature_dim
        },
        'cells': {}
    }
    
    total_samples = 0
    total_valid = 0
    
    for cell in cells:
        print(f"\n[{cell}]")
        
        dataset_path = dataset_dir / cell / 'dataset.csv'
        if not dataset_path.exists():
            print(f"  Skipping: dataset not found")
            continue
        
        # 加载数据集
        dataset = pd.read_csv(dataset_path)
        print(f"  Original samples: {len(dataset)}")
        total_samples += len(dataset)
        
        # 提取特征
        X, y, valid_indices = extractor.get_batch_features(dataset, show_progress=True)
        total_valid += len(X)
        
        # 创建输出目录
        cell_output_dir = output_dir / cell
        cell_output_dir.mkdir(exist_ok=True)
        
        # 保存特征
        np.save(cell_output_dir / 'X.npy', X)
        np.save(cell_output_dir / 'y.npy', y)
        np.save(cell_output_dir / 'valid_indices.npy', np.array(valid_indices))
        
        # 保存元信息
        meta = {
            'n_samples': int(len(X)),
            'n_original': int(len(dataset)),
            'feature_dim': int(extractor.feature_dim),
            'compound_dim': int(extractor.compound_feature_dim),
            'gene_dim': int(extractor.gene_feature_dim),
            'coverage': float(len(X) / len(dataset)),
            'label_distribution': {
                'positive': int((y == 1).sum()),
                'negative': int((y == 0).sum())
            }
        }
        with open(cell_output_dir / 'meta.json', 'w') as f:
            json.dump(meta, f, indent=2)
        
        summary['cells'][cell] = meta
        
        print(f"  Valid samples: {len(X)} ({meta['coverage']*100:.1f}% coverage)")
        print(f"  Labels: {meta['label_distribution']['positive']} pos, "
              f"{meta['label_distribution']['negative']} neg")
    
    # 保存汇总
    summary['total'] = {
        'original_samples': total_samples,
        'valid_samples': total_valid,
        'coverage': total_valid / total_samples if total_samples > 0 else 0
    }
    
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    # 打印统计
    print("\n" + "=" * 70)
    print("Step 7 Complete!")
    print("=" * 70)
    print(f"\n[Summary]")
    print(f"  Output directory: {output_dir}")
    print(f"  Cells processed: {len(summary['cells'])}")
    print(f"  Total samples: {total_valid:,} / {total_samples:,} "
          f"({summary['total']['coverage']*100:.1f}%)")
    print(f"  Feature dimension: {extractor.feature_dim}")
    
    # 打印各细胞系统计
    print(f"\n[Per-cell Statistics]")
    print(f"{'Cell':<12} {'Original':>10} {'Valid':>10} {'Coverage':>10} {'Pos':>8} {'Neg':>8}")
    print("-" * 60)
    
    for cell, meta in sorted(summary['cells'].items(), 
                             key=lambda x: x[1]['n_samples'], reverse=True):
        print(f"{cell:<12} {meta['n_original']:>10,} {meta['n_samples']:>10,} "
              f"{meta['coverage']*100:>9.1f}% "
              f"{meta['label_distribution']['positive']:>8,} "
              f"{meta['label_distribution']['negative']:>8,}")


def main():
    parser = argparse.ArgumentParser(description='Precompute features')
    parser.add_argument('--use-classification', action='store_true',
                        help='Use classification dataset (recommended)')
    parser.add_argument('--cells', nargs='+', help='Cell lines to process')
    parser.add_argument('--fingerprint-size', type=int, default=1024,
                        help='Morgan fingerprint size (default: 1024)')
    parser.add_argument('--kmer-size', type=int, default=3,
                        help='K-mer size for gene encoding (default: 3)')
    args = parser.parse_args()
    
    precompute_features(
        use_classification=args.use_classification,
        cells=args.cells,
        fingerprint_size=args.fingerprint_size,
        kmer_size=args.kmer_size
    )


if __name__ == "__main__":
    main()
