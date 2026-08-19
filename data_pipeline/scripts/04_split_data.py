#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 4: 拆分数据
================
为每个细胞系创建数据拆分。

支持的拆分策略：
1. warm_start: 随机拆分（化学品在训练/测试中有重叠）
2. chemical_cold: 按化合物拆分（测试化合物在训练中未出现）
3. cross_cell: 跨细胞系拆分（在A细胞系训练，B细胞系测试）
4. kfold: K折交叉验证
5. chemical_cold_kfold: Chemical Cold K折交叉验证

使用方法:
    # 使用分类数据集（推荐）
    python scripts/04_split_data.py --strategy all --use-classification
    
    # 使用完整数据集
    python scripts/04_split_data.py --strategy warm_start
    python scripts/04_split_data.py --strategy chemical_cold
    python scripts/04_split_data.py --strategy cross_cell --train-cell MCF7 --test-cell PC3
    python scripts/04_split_data.py --strategy kfold --n-folds 5

输出:
    outputs/splits/ 或 outputs/splits_classification/
    ├── {cell_name}/
    │   ├── warm_start/
    │   │   ├── train.csv
    │   │   ├── val.csv
    │   │   └── test.csv
    │   ├── chemical_cold/
    │   │   ├── train.csv
    │   │   ├── val.csv
    │   │   ├── test.csv
    │   │   └── compound_splits.json
    │   └── kfold/
    │       ├── fold_0/
    │       ├── fold_1/
    │       └── ...
    ├── cross_cell/
    │   └── {train_cell}_to_{test_cell}/
    └── split_summary.json
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *
from src.data_splitter import DataSplitter, CellDatasetSplitter, create_all_cell_splits
from src.utils import timer, save_json, load_json


def split_single_cell(
    cell_name: str,
    dataset_dir: Path,
    output_dir: Path,
    strategies: list,
    n_folds: int = 5,
    random_seed: int = 42
):
    """
    为单个细胞系创建数据拆分
    
    Args:
        cell_name: 细胞系名称
        dataset_dir: 数据集目录
        output_dir: 输出目录
        strategies: 拆分策略列表
        n_folds: K折数
        random_seed: 随机种子
    """
    print(f"\n[Splitting] {cell_name}")
    
    # 加载数据集
    dataset_path = dataset_dir / cell_name / 'dataset.csv'
    if not dataset_path.exists():
        print(f"  WARNING: Dataset not found for {cell_name}")
        return {'status': 'error', 'error': 'Dataset not found'}
    
    dataset = pd.read_csv(dataset_path)
    print(f"  Loaded {len(dataset):,} samples")
    
    # 创建拆分器
    splitter = DataSplitter(random_seed=random_seed)
    
    # 创建输出目录
    cell_split_dir = output_dir / cell_name
    cell_split_dir.mkdir(parents=True, exist_ok=True)
    
    results = {'status': 'success', 'splits': {}}
    
    # Warm Start
    if 'warm_start' in strategies or 'all' in strategies:
        print("  Creating warm_start split...")
        ws_split = splitter.warm_start_split(dataset)
        
        ws_dir = cell_split_dir / 'warm_start'
        ws_dir.mkdir(exist_ok=True)
        
        for split_name in ['train', 'val', 'test']:
            ws_split[split_name].to_csv(ws_dir / f'{split_name}.csv', index=False)
        
        results['splits']['warm_start'] = {
            'train': len(ws_split['train']),
            'val': len(ws_split['val']),
            'test': len(ws_split['test'])
        }
    
    # Chemical Cold
    if 'chemical_cold' in strategies or 'all' in strategies:
        print("  Creating chemical_cold split...")
        cc_split = splitter.chemical_cold_split(dataset, compound_col='compound_id')
        
        cc_dir = cell_split_dir / 'chemical_cold'
        cc_dir.mkdir(exist_ok=True)
        
        for split_name in ['train', 'val', 'test']:
            cc_split[split_name].to_csv(cc_dir / f'{split_name}.csv', index=False)
        
        # 保存化合物拆分信息
        save_json({
            'train_compounds': cc_split['train_compounds'],
            'val_compounds': cc_split['val_compounds'],
            'test_compounds': cc_split['test_compounds']
        }, cc_dir / 'compound_splits.json')
        
        results['splits']['chemical_cold'] = {
            'train': len(cc_split['train']),
            'val': len(cc_split['val']),
            'test': len(cc_split['test']),
            'train_compounds': len(cc_split['train_compounds']),
            'val_compounds': len(cc_split['val_compounds']),
            'test_compounds': len(cc_split['test_compounds'])
        }
    
    # K-Fold
    if 'kfold' in strategies or 'all' in strategies:
        print(f"  Creating {n_folds}-fold split...")
        kf_splits = splitter.kfold_split(dataset, n_folds=n_folds)
        
        kf_dir = cell_split_dir / 'kfold'
        kf_dir.mkdir(exist_ok=True)
        
        for fold_data in kf_splits:
            fold_idx = fold_data['fold']
            fold_dir = kf_dir / f'fold_{fold_idx}'
            fold_dir.mkdir(exist_ok=True)
            fold_data['train'].to_csv(fold_dir / 'train.csv', index=False)
            fold_data['val'].to_csv(fold_dir / 'val.csv', index=False)
        
        results['splits']['kfold'] = {
            'n_folds': n_folds,
            'fold_sizes': [len(f['val']) for f in kf_splits]
        }
    
    # Chemical Cold K-Fold
    if 'chemical_cold_kfold' in strategies or 'all' in strategies:
        print(f"  Creating chemical_cold {n_folds}-fold split...")
        cc_kf_splits = splitter.chemical_cold_kfold(dataset, n_folds=n_folds, compound_col='compound_id')
        
        cc_kf_dir = cell_split_dir / 'chemical_cold_kfold'
        cc_kf_dir.mkdir(exist_ok=True)
        
        for fold_data in cc_kf_splits:
            fold_idx = fold_data['fold']
            fold_dir = cc_kf_dir / f'fold_{fold_idx}'
            fold_dir.mkdir(exist_ok=True)
            fold_data['train'].to_csv(fold_dir / 'train.csv', index=False)
            fold_data['val'].to_csv(fold_dir / 'val.csv', index=False)
            
            save_json({
                'train_compounds': fold_data['train_compounds'],
                'val_compounds': fold_data['val_compounds']
            }, fold_dir / 'compound_splits.json')
        
        results['splits']['chemical_cold_kfold'] = {
            'n_folds': n_folds,
            'fold_sizes': [len(f['val']) for f in cc_kf_splits]
        }
    
    # 保存元数据
    save_json(results, cell_split_dir / 'split_metadata.json')
    
    return results


def create_cross_cell_split(
    train_cell: str,
    test_cell: str,
    dataset_dir: Path,
    output_dir: Path,
    random_seed: int = 42
):
    """
    创建跨细胞系拆分
    
    Args:
        train_cell: 训练细胞系
        test_cell: 测试细胞系
        dataset_dir: 数据集目录
        output_dir: 输出目录
        random_seed: 随机种子
    """
    print(f"\n[Cross-Cell Split] {train_cell} -> {test_cell}")
    
    # 加载两个细胞系的数据
    train_dataset_path = dataset_dir / train_cell / 'dataset.csv'
    test_dataset_path = dataset_dir / test_cell / 'dataset.csv'
    
    if not train_dataset_path.exists() or not test_dataset_path.exists():
        print(f"  ERROR: Dataset not found")
        return {'status': 'error', 'error': 'Dataset not found'}
    
    train_data = pd.read_csv(train_dataset_path)
    test_data = pd.read_csv(test_dataset_path)
    
    # 合并数据并添加细胞系标识
    train_data['cell_iname'] = train_cell
    test_data['cell_iname'] = test_cell
    combined = pd.concat([train_data, test_data], ignore_index=True)
    
    # 使用DataSplitter创建cross-cell拆分
    splitter = DataSplitter(random_seed=random_seed)
    
    try:
        split_result = splitter.cross_cell_split(
            data=combined,
            train_cell=train_cell,
            test_cell=test_cell,
            compound_col='compound_id',
            cell_col='cell_iname'
        )
    except ValueError as e:
        print(f"  ERROR: {e}")
        return {'status': 'error', 'error': str(e)}
    
    # 保存结果
    cross_cell_dir = output_dir / 'cross_cell' / f'{train_cell}_to_{test_cell}'
    cross_cell_dir.mkdir(parents=True, exist_ok=True)
    
    for split_name in ['train', 'val', 'test']:
        split_result[split_name].to_csv(cross_cell_dir / f'{split_name}.csv', index=False)
    
    save_json({
        'common_compounds': split_result['common_compounds'],
        'train_cell': train_cell,
        'test_cell': test_cell
    }, cross_cell_dir / 'split_info.json')
    
    result = {
        'status': 'success',
        'train_cell': train_cell,
        'test_cell': test_cell,
        'n_common_compounds': len(split_result['common_compounds']),
        'train_samples': len(split_result['train']),
        'val_samples': len(split_result['val']),
        'test_samples': len(split_result['test'])
    }
    
    save_json(result, cross_cell_dir / 'metadata.json')
    
    return result


def main():
    parser = argparse.ArgumentParser(description='Split datasets')
    parser.add_argument('--strategy', required=True,
                        choices=['warm_start', 'chemical_cold', 'cross_cell', 
                                'kfold', 'chemical_cold_kfold', 'all'],
                        help='Split strategy')
    parser.add_argument('--cells', nargs='+', help='Cell lines to process')
    parser.add_argument('--train-cell', help='Training cell for cross_cell strategy')
    parser.add_argument('--test-cell', help='Testing cell for cross_cell strategy')
    parser.add_argument('--n-folds', type=int, default=5, help='Number of folds')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--use-classification', action='store_true',
                        help='Use classification dataset (recommended)')
    args = parser.parse_args()
    
    print("=" * 70)
    print("Step 4: Split Data")
    print("=" * 70)
    
    # 确定数据集目录
    if args.use_classification:
        dataset_dir = OUTPUT_DIR / 'datasets_classification'
        split_output_dir = OUTPUT_DIR / 'splits_classification'
        print("\n[Using Classification Dataset]")
    else:
        dataset_dir = DATASET_DIR
        split_output_dir = SPLIT_DIR
        print("\n[Using Full Dataset]")
    
    # 检查前置步骤
    if not dataset_dir.exists():
        if args.use_classification:
            print("ERROR: Classification dataset not found. Run step 3b first:")
            print("  python scripts/03b_build_classification_dataset.py")
        else:
            print("ERROR: Dataset directory not found. Run step 3 first.")
        sys.exit(1)
    
    print(f"\n[Configuration]")
    print(f"  Strategy: {args.strategy}")
    print(f"  Dataset directory: {dataset_dir}")
    print(f"  Output directory: {split_output_dir}")
    print(f"  Random seed: {args.seed}")
    
    summary = {}
    
    # Cross-Cell拆分（需要特殊处理）
    if args.strategy == 'cross_cell':
        if not args.train_cell or not args.test_cell:
            print("ERROR: --train-cell and --test-cell required for cross_cell strategy")
            sys.exit(1)
        
        result = create_cross_cell_split(
            train_cell=args.train_cell,
            test_cell=args.test_cell,
            dataset_dir=dataset_dir,
            output_dir=split_output_dir,
            random_seed=args.seed
        )
        summary[f'{args.train_cell}_to_{args.test_cell}'] = result
        
    else:
        # 确定要处理的细胞系
        if args.cells:
            cells = args.cells
        else:
            # 获取有数据集的细胞系
            cells = [d.name for d in dataset_dir.iterdir() 
                     if d.is_dir() and (d / 'dataset.csv').exists()]
        
        print(f"  Cells to process: {len(cells)}")
        
        # 确定策略列表
        if args.strategy == 'all':
            strategies = ['warm_start', 'chemical_cold', 'kfold', 'chemical_cold_kfold']
        else:
            strategies = [args.strategy]
        
        print(f"  Strategies: {strategies}")
        
        # 处理每个细胞系
        for cell in tqdm(cells, desc="Processing cells"):
            result = split_single_cell(
                cell_name=cell,
                dataset_dir=dataset_dir,
                output_dir=split_output_dir,
                strategies=strategies,
                n_folds=args.n_folds,
                random_seed=args.seed
            )
            summary[cell] = result
    
    # 保存汇总
    summary['config'] = {
        'strategy': args.strategy,
        'n_folds': args.n_folds,
        'random_seed': args.seed,
        'use_classification': args.use_classification
    }
    save_json(summary, split_output_dir / 'split_summary.json')
    
    # 打印统计
    n_success = sum(1 for k, v in summary.items() 
                    if k != 'config' and v.get('status') == 'success')
    n_total = len([k for k in summary.keys() if k != 'config'])
    
    print("\n" + "=" * 70)
    print("Step 4 Complete!")
    print("=" * 70)
    print(f"\nOutput directory: {split_output_dir}")
    print(f"Successful: {n_success}/{n_total}")


if __name__ == "__main__":
    main()