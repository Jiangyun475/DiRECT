#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验二：细胞异质性量化 - 主运行脚本
===================================

一键运行完整的Cross-Cell实验流程：
1. 分析细胞系对
2. 准备数据
3. 训练模型
4. 分析结果

使用方法：
    # 完整流程
    python experiments/run_exp2.py --full --n-pairs 10 --gpu 0

    # 分步运行
    python experiments/run_exp2.py --step analyze
    python experiments/run_exp2.py --step prepare --n-pairs 10
    python experiments/run_exp2.py --step train --gpu 0
    python experiments/run_exp2.py --step analyze-results
"""

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *


def step_analyze(output_dir: Path, data_dir: Path, n_pairs: int = 20, strategy: str = 'balanced'):
    """Step 1: 分析细胞系对"""
    print("\n" + "="*70)
    print("Step 1: Analyzing Cell Pairs")
    print("="*70)
    
    from experiments.exp2_data_prep import CellPairAnalyzer
    
    analyzer = CellPairAnalyzer(data_dir, min_common_compounds=50)
    df = analyzer.analyze_all_pairs()
    
    # 保存分析结果
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'cell_pair_analysis.csv', index=False)
    
    print(f"\nTotal valid pairs: {len(df)}")
    print(f"\nTop 10 pairs by common compounds:")
    print(df[['cell_a', 'cell_b', 'n_common_compounds', 'same_tissue', 'pair_type']].head(10))
    
    # 统计
    print(f"\n[Statistics]")
    print(f"  Same tissue pairs: {df['same_tissue'].sum()}")
    print(f"  Cross tissue pairs: {(~df['same_tissue']).sum()}")
    print(f"  Cancer-Cancer: {(df['pair_type'] == 'cancer-cancer').sum()}")
    print(f"  Cancer-Normal: {(df['pair_type'] == 'cancer-normal').sum()}")
    
    # 推荐pairs
    pairs = analyzer.get_recommended_pairs(df, n_pairs, strategy)
    print(f"\nRecommended {len(pairs)} pairs:")
    for a, b in pairs:
        info = df[(df['cell_a'] == a) & (df['cell_b'] == b)].iloc[0]
        print(f"  {a} → {b}: {info['n_common_compounds']} compounds, "
              f"{'same' if info['same_tissue'] else 'diff'} tissue, {info['pair_type']}")
    
    # 保存推荐pairs
    with open(output_dir / 'recommended_pairs.json', 'w') as f:
        json.dump(pairs, f, indent=2)
    
    return pairs


def step_prepare(output_dir: Path, data_dir: Path, n_folds: int = 5):
    """Step 2: 准备训练数据"""
    print("\n" + "="*70)
    print("Step 2: Preparing Training Data")
    print("="*70)
    
    from experiments.exp2_data_prep import CrossCellDataPreparer
    
    # 加载推荐pairs
    pairs_path = output_dir / 'recommended_pairs.json'
    if not pairs_path.exists():
        print("Error: Please run --step analyze first!")
        return None
    
    with open(pairs_path, 'r') as f:
        pairs = [tuple(p) for p in json.load(f)]
    
    preparer = CrossCellDataPreparer(
        data_dir=data_dir,
        gene_sequences_path=OUTPUT_DIR / 'gene_data' / 'gene_sequences.json',
        compound_smiles_path=COMPOUNDINFO_FILE,
        output_dir=output_dir / 'prepared_data',
        n_folds=n_folds
    )
    
    results = preparer.prepare_and_save(pairs, n_folds)
    
    print(f"\n✅ Data prepared for {len(results)} pairs")
    
    return results


def step_train(output_dir: Path, gpu: int = 0, epochs: int = 30, batch_size: int = 128, n_folds: int = 5):
    """Step 3: 训练模型"""
    print("\n" + "="*70)
    print("Step 3: Training Models")
    print("="*70)
    
    from experiments.exp2_train import CrossCellExperiment
    
    data_dir = output_dir / 'prepared_data'
    if not data_dir.exists():
        print("Error: Please run --step prepare first!")
        return None
    
    # 加载pairs
    pairs_path = output_dir / 'recommended_pairs.json'
    with open(pairs_path, 'r') as f:
        pairs = [tuple(p) for p in json.load(f)]
    
    # 运行实验
    experiment = CrossCellExperiment(
        data_dir=data_dir,
        output_dir=output_dir / 'results',
        device=f'cuda:{gpu}',
        n_folds=n_folds,
        epochs=epochs,
        batch_size=batch_size
    )
    
    experiment.run_all_pairs(pairs)
    
    return experiment.results


def step_analyze_results(output_dir: Path):
    """Step 4: 分析结果"""
    print("\n" + "="*70)
    print("Step 4: Analyzing Results")
    print("="*70)
    
    from experiments.exp2_analysis import generate_report
    
    results_path = output_dir / 'results' / 'all_results.csv'
    if not results_path.exists():
        print("Error: Please run --step train first!")
        return None
    
    report = generate_report(results_path, output_dir / 'analysis')
    
    return report


def main():
    parser = argparse.ArgumentParser(description='Run Cross-Cell Experiment (Experiment 2)')
    
    # 运行模式
    parser.add_argument('--full', action='store_true', help='Run full pipeline')
    parser.add_argument('--step', type=str, choices=['analyze', 'prepare', 'train', 'analyze-results'],
                        help='Run specific step')
    
    # 参数
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: outputs/cross_cell_experiment)')
    parser.add_argument('--n-pairs', type=int, default=20, help='Number of cell pairs')
    parser.add_argument('--n-folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--strategy', type=str, default='balanced',
                        choices=['balanced', 'max_common'], help='Pair selection strategy')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device')
    parser.add_argument('--epochs', type=int, default=30, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    
    args = parser.parse_args()
    
    # 设置输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = OUTPUT_DIR / 'cross_cell_experiment'
    
    data_dir = OUTPUT_DIR / 'datasets_classification'
    
    print("="*70)
    print("Experiment 2: Cross-Cell Heterogeneity Quantification")
    print("="*70)
    print(f"Output directory: {output_dir}")
    print(f"Data directory: {data_dir}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    if args.full:
        # 完整流程
        step_analyze(output_dir, data_dir, args.n_pairs, args.strategy)
        step_prepare(output_dir, data_dir, args.n_folds)
        step_train(output_dir, args.gpu, args.epochs, args.batch_size, args.n_folds)
        step_analyze_results(output_dir)
        
    elif args.step == 'analyze':
        step_analyze(output_dir, data_dir, args.n_pairs, args.strategy)
        
    elif args.step == 'prepare':
        step_prepare(output_dir, data_dir, args.n_folds)
        
    elif args.step == 'train':
        step_train(output_dir, args.gpu, args.epochs, args.batch_size, args.n_folds)
        
    elif args.step == 'analyze-results':
        step_analyze_results(output_dir)
        
    else:
        print("Please specify --full or --step")
        parser.print_help()
        return
    
    print("\n" + "="*70)
    print(f"Experiment completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)


if __name__ == "__main__":
    main()