#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据拆分模块
============
实现三种拆分策略：
1. Warm Start: 随机拆分
2. Chemical Cold: 按化合物拆分
3. Cross-Cell: 跨细胞系拆分
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Union
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from collections import defaultdict
import json
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import *


class DataSplitter:
    """数据拆分器"""
    
    def __init__(
        self,
        random_seed: int = 42,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1
    ):
        """
        初始化拆分器
        
        Args:
            random_seed: 随机种子
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        """
        self.random_seed = random_seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # 验证比例
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        np.random.seed(random_seed)
        
    def warm_start_split(
        self,
        data: pd.DataFrame,
        stratify_col: Optional[str] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Warm Start拆分（随机拆分）
        
        化学品和基因在训练/验证/测试集中都有重叠。
        用于评估模型的插值能力。
        
        Args:
            data: 数据DataFrame，需包含样本信息
            stratify_col: 用于分层的列名（可选）
            
        Returns:
            {'train': df, 'val': df, 'test': df}
        """
        print(f"\n[Warm Start Split]")
        print(f"  Total samples: {len(data):,}")
        print(f"  Ratios: train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio}")
        
        # 第一次拆分：分出测试集
        stratify = data[stratify_col] if stratify_col else None
        train_val, test = train_test_split(
            data,
            test_size=self.test_ratio,
            random_state=self.random_seed,
            stratify=stratify
        )
        
        # 第二次拆分：从剩余中分出验证集
        val_ratio_adjusted = self.val_ratio / (self.train_ratio + self.val_ratio)
        stratify = train_val[stratify_col] if stratify_col else None
        train, val = train_test_split(
            train_val,
            test_size=val_ratio_adjusted,
            random_state=self.random_seed,
            stratify=stratify
        )
        
        result = {
            'train': train.reset_index(drop=True),
            'val': val.reset_index(drop=True),
            'test': test.reset_index(drop=True)
        }
        
        print(f"  Train: {len(result['train']):,}")
        print(f"  Val: {len(result['val']):,}")
        print(f"  Test: {len(result['test']):,}")
        
        return result
    
    def chemical_cold_split(
        self,
        data: pd.DataFrame,
        compound_col: str = 'pert_id'
    ) -> Dict[str, pd.DataFrame]:
        """
        Chemical Cold拆分（按化合物拆分）
        
        测试集中的化合物在训练集中完全未出现。
        用于评估模型预测新化学品的能力。
        
        Args:
            data: 数据DataFrame
            compound_col: 化合物ID列名
            
        Returns:
            {'train': df, 'val': df, 'test': df}
        """
        print(f"\n[Chemical Cold Split]")
        print(f"  Total samples: {len(data):,}")
        
        # 获取所有唯一化合物
        compounds = data[compound_col].unique()
        n_compounds = len(compounds)
        print(f"  Unique compounds: {n_compounds}")
        
        # 打乱化合物顺序
        np.random.shuffle(compounds)
        
        # 按比例分配化合物
        n_test = int(n_compounds * self.test_ratio)
        n_val = int(n_compounds * self.val_ratio)
        n_train = n_compounds - n_test - n_val
        
        train_compounds = set(compounds[:n_train])
        val_compounds = set(compounds[n_train:n_train + n_val])
        test_compounds = set(compounds[n_train + n_val:])
        
        print(f"  Train compounds: {len(train_compounds)}")
        print(f"  Val compounds: {len(val_compounds)}")
        print(f"  Test compounds: {len(test_compounds)}")
        
        # 按化合物分配样本
        train = data[data[compound_col].isin(train_compounds)].reset_index(drop=True)
        val = data[data[compound_col].isin(val_compounds)].reset_index(drop=True)
        test = data[data[compound_col].isin(test_compounds)].reset_index(drop=True)
        
        result = {
            'train': train,
            'val': val,
            'test': test,
            'train_compounds': list(train_compounds),
            'val_compounds': list(val_compounds),
            'test_compounds': list(test_compounds)
        }
        
        print(f"  Train samples: {len(train):,}")
        print(f"  Val samples: {len(val):,}")
        print(f"  Test samples: {len(test):,}")
        
        return result
    
    def cross_cell_split(
        self,
        data: pd.DataFrame,
        train_cell: str,
        test_cell: str,
        compound_col: str = 'pert_id',
        cell_col: str = 'cell_iname',
        val_ratio: float = 0.1
    ) -> Dict[str, pd.DataFrame]:
        """
        Cross-Cell拆分（跨细胞系拆分）
        
        在细胞系A上训练，在细胞系B上测试。
        只使用两个细胞系的共有化合物。
        用于评估跨细胞泛化能力。
        
        Args:
            data: 数据DataFrame（需包含两个细胞系的数据）
            train_cell: 训练细胞系名称
            test_cell: 测试细胞系名称
            compound_col: 化合物ID列名
            cell_col: 细胞系列名
            val_ratio: 从训练集中划分验证集的比例
            
        Returns:
            {'train': df, 'val': df, 'test': df, 'common_compounds': list}
        """
        print(f"\n[Cross-Cell Split]")
        print(f"  Train cell: {train_cell}")
        print(f"  Test cell: {test_cell}")
        
        # 获取两个细胞系的数据
        train_data = data[data[cell_col] == train_cell]
        test_data = data[data[cell_col] == test_cell]
        
        print(f"  {train_cell} samples: {len(train_data):,}")
        print(f"  {test_cell} samples: {len(test_data):,}")
        
        # 找共有化合物
        train_compounds = set(train_data[compound_col].unique())
        test_compounds = set(test_data[compound_col].unique())
        common_compounds = train_compounds & test_compounds
        
        print(f"  {train_cell} compounds: {len(train_compounds)}")
        print(f"  {test_cell} compounds: {len(test_compounds)}")
        print(f"  Common compounds: {len(common_compounds)}")
        
        if len(common_compounds) < SPLIT_CONFIG['cross_cell']['min_common_compounds']:
            raise ValueError(
                f"Too few common compounds ({len(common_compounds)}) "
                f"between {train_cell} and {test_cell}"
            )
        
        # 只保留共有化合物的数据
        train_data = train_data[train_data[compound_col].isin(common_compounds)]
        test_data = test_data[test_data[compound_col].isin(common_compounds)]
        
        # 从训练数据中划分验证集（按化合物划分，确保val中的化合物在train中也有）
        # 这里我们用随机划分样本，但共有化合物都会在train和val中出现
        train_final, val = train_test_split(
            train_data,
            test_size=val_ratio,
            random_state=self.random_seed
        )
        
        result = {
            'train': train_final.reset_index(drop=True),
            'val': val.reset_index(drop=True),
            'test': test_data.reset_index(drop=True),
            'common_compounds': list(common_compounds),
            'train_cell': train_cell,
            'test_cell': test_cell
        }
        
        print(f"  Train (from {train_cell}): {len(result['train']):,}")
        print(f"  Val (from {train_cell}): {len(result['val']):,}")
        print(f"  Test (from {test_cell}): {len(result['test']):,}")
        
        return result
    
    def kfold_split(
        self,
        data: pd.DataFrame,
        n_folds: int = 5,
        stratify_col: Optional[str] = None
    ) -> List[Dict[str, pd.DataFrame]]:
        """
        K折交叉验证拆分
        
        Args:
            data: 数据DataFrame
            n_folds: 折数
            stratify_col: 分层列名
            
        Returns:
            List of {'train': df, 'val': df} for each fold
        """
        print(f"\n[K-Fold Split]")
        print(f"  Total samples: {len(data):,}")
        print(f"  Folds: {n_folds}")
        
        if stratify_col:
            kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.random_seed)
            split_iter = kf.split(data, data[stratify_col])
        else:
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_seed)
            split_iter = kf.split(data)
        
        folds = []
        for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
            train = data.iloc[train_idx].reset_index(drop=True)
            val = data.iloc[val_idx].reset_index(drop=True)
            folds.append({
                'fold': fold_idx,
                'train': train,
                'val': val
            })
            print(f"  Fold {fold_idx}: train={len(train):,}, val={len(val):,}")
        
        return folds
    
    def chemical_cold_kfold(
        self,
        data: pd.DataFrame,
        n_folds: int = 5,
        compound_col: str = 'pert_id'
    ) -> List[Dict[str, pd.DataFrame]]:
        """
        Chemical Cold K折交叉验证
        
        每一折的验证集化合物在训练集中不出现。
        
        Args:
            data: 数据DataFrame
            n_folds: 折数
            compound_col: 化合物列名
            
        Returns:
            List of {'train': df, 'val': df, 'val_compounds': list}
        """
        print(f"\n[Chemical Cold K-Fold Split]")
        print(f"  Total samples: {len(data):,}")
        print(f"  Folds: {n_folds}")
        
        # 获取所有化合物并打乱
        compounds = data[compound_col].unique()
        np.random.shuffle(compounds)
        
        # 将化合物分成n_folds组
        compound_folds = np.array_split(compounds, n_folds)
        
        folds = []
        for fold_idx in range(n_folds):
            val_compounds = set(compound_folds[fold_idx])
            train_compounds = set(compounds) - val_compounds
            
            train = data[data[compound_col].isin(train_compounds)].reset_index(drop=True)
            val = data[data[compound_col].isin(val_compounds)].reset_index(drop=True)
            
            folds.append({
                'fold': fold_idx,
                'train': train,
                'val': val,
                'train_compounds': list(train_compounds),
                'val_compounds': list(val_compounds)
            })
            print(f"  Fold {fold_idx}: train={len(train):,} ({len(train_compounds)} cpds), "
                  f"val={len(val):,} ({len(val_compounds)} cpds)")
        
        return folds


class CellDatasetSplitter:
    """
    单细胞系数据集拆分器
    
    为每个细胞系独立创建数据集和拆分。
    """
    
    def __init__(
        self,
        filtered_siginfo: pd.DataFrame,
        cell_name: str,
        random_seed: int = 42
    ):
        """
        初始化
        
        Args:
            filtered_siginfo: 筛选后的签名信息
            cell_name: 细胞系名称
            random_seed: 随机种子
        """
        self.cell_name = cell_name
        self.random_seed = random_seed
        
        # 获取该细胞系的数据
        self.data = filtered_siginfo[
            filtered_siginfo['cell_iname'] == cell_name
        ].copy().reset_index(drop=True)
        
        if len(self.data) == 0:
            raise ValueError(f"No data found for cell {cell_name}")
        
        self.splitter = DataSplitter(random_seed=random_seed)
        
        print(f"\n[CellDatasetSplitter] Initialized for {cell_name}")
        print(f"  Samples: {len(self.data):,}")
        print(f"  Compounds: {self.data['pert_id'].nunique()}")
    
    def create_warm_start_split(self) -> Dict[str, pd.DataFrame]:
        """创建Warm Start拆分"""
        return self.splitter.warm_start_split(self.data)
    
    def create_chemical_cold_split(self) -> Dict[str, pd.DataFrame]:
        """创建Chemical Cold拆分"""
        return self.splitter.chemical_cold_split(self.data)
    
    def create_kfold_split(self, n_folds: int = 5) -> List[Dict]:
        """创建K折拆分"""
        return self.splitter.kfold_split(self.data, n_folds=n_folds)
    
    def create_chemical_cold_kfold(self, n_folds: int = 5) -> List[Dict]:
        """创建Chemical Cold K折拆分"""
        return self.splitter.chemical_cold_kfold(self.data, n_folds=n_folds)
    
    def save_splits(
        self,
        output_dir: Path,
        include_warm_start: bool = True,
        include_chemical_cold: bool = True,
        include_kfold: bool = True,
        n_folds: int = 5
    ):
        """
        保存所有拆分结果
        
        Args:
            output_dir: 输出目录
            include_warm_start: 是否包含Warm Start
            include_chemical_cold: 是否包含Chemical Cold
            include_kfold: 是否包含K折
            n_folds: K折数
        """
        cell_dir = output_dir / self.cell_name
        cell_dir.mkdir(parents=True, exist_ok=True)
        
        metadata = {
            'cell_name': self.cell_name,
            'n_samples': len(self.data),
            'n_compounds': int(self.data['pert_id'].nunique()),
            'random_seed': self.random_seed,
            'splits': {}
        }
        
        # Warm Start
        if include_warm_start:
            ws_split = self.create_warm_start_split()
            ws_dir = cell_dir / 'warm_start'
            ws_dir.mkdir(exist_ok=True)
            
            for split_name in ['train', 'val', 'test']:
                ws_split[split_name].to_csv(ws_dir / f'{split_name}.csv', index=False)
            
            metadata['splits']['warm_start'] = {
                'train': len(ws_split['train']),
                'val': len(ws_split['val']),
                'test': len(ws_split['test'])
            }
            print(f"  Saved warm_start splits")
        
        # Chemical Cold
        if include_chemical_cold:
            cc_split = self.create_chemical_cold_split()
            cc_dir = cell_dir / 'chemical_cold'
            cc_dir.mkdir(exist_ok=True)
            
            for split_name in ['train', 'val', 'test']:
                cc_split[split_name].to_csv(cc_dir / f'{split_name}.csv', index=False)
            
            # 保存化合物列表
            with open(cc_dir / 'compound_splits.json', 'w') as f:
                json.dump({
                    'train': cc_split['train_compounds'],
                    'val': cc_split['val_compounds'],
                    'test': cc_split['test_compounds']
                }, f)
            
            metadata['splits']['chemical_cold'] = {
                'train': len(cc_split['train']),
                'val': len(cc_split['val']),
                'test': len(cc_split['test']),
                'train_compounds': len(cc_split['train_compounds']),
                'val_compounds': len(cc_split['val_compounds']),
                'test_compounds': len(cc_split['test_compounds'])
            }
            print(f"  Saved chemical_cold splits")
        
        # K-Fold
        if include_kfold:
            kf_splits = self.create_kfold_split(n_folds)
            kf_dir = cell_dir / 'kfold'
            kf_dir.mkdir(exist_ok=True)
            
            for fold_data in kf_splits:
                fold_idx = fold_data['fold']
                fold_dir = kf_dir / f'fold_{fold_idx}'
                fold_dir.mkdir(exist_ok=True)
                fold_data['train'].to_csv(fold_dir / 'train.csv', index=False)
                fold_data['val'].to_csv(fold_dir / 'val.csv', index=False)
            
            metadata['splits']['kfold'] = {
                'n_folds': n_folds,
                'fold_sizes': [len(f['val']) for f in kf_splits]
            }
            print(f"  Saved {n_folds}-fold splits")
        
        # 保存元数据
        with open(cell_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  Saved metadata.json")
        
        return metadata


def create_all_cell_splits(
    filtered_siginfo: pd.DataFrame,
    cells: List[str],
    output_dir: Path,
    random_seed: int = 42,
    n_folds: int = 5
) -> Dict[str, Dict]:
    """
    为所有细胞系创建数据拆分
    
    Args:
        filtered_siginfo: 筛选后的签名信息
        cells: 细胞系列表
        output_dir: 输出目录
        random_seed: 随机种子
        n_folds: K折数
        
    Returns:
        所有细胞系的元数据
    """
    print("\n" + "=" * 60)
    print("Creating splits for all cells")
    print("=" * 60)
    
    all_metadata = {}
    
    for cell in cells:
        try:
            splitter = CellDatasetSplitter(
                filtered_siginfo=filtered_siginfo,
                cell_name=cell,
                random_seed=random_seed
            )
            metadata = splitter.save_splits(
                output_dir=output_dir,
                n_folds=n_folds
            )
            all_metadata[cell] = metadata
        except Exception as e:
            print(f"  Error processing {cell}: {e}")
            all_metadata[cell] = {'error': str(e)}
    
    # 保存汇总
    with open(output_dir / 'all_cells_metadata.json', 'w') as f:
        json.dump(all_metadata, f, indent=2)
    
    print(f"\nSaved all_cells_metadata.json")
    print(f"Successfully processed: {sum(1 for m in all_metadata.values() if 'error' not in m)}/{len(cells)}")
    
    return all_metadata


# 测试代码
if __name__ == "__main__":
    # 创建测试数据
    np.random.seed(42)
    n_samples = 10000
    test_data = pd.DataFrame({
        'sig_id': [f'sig_{i}' for i in range(n_samples)],
        'pert_id': np.random.choice([f'cpd_{i}' for i in range(500)], n_samples),
        'cell_iname': np.random.choice(['MCF7', 'PC3', 'A549'], n_samples),
        'gene_id': np.random.choice(range(978), n_samples),
        'zscore': np.random.randn(n_samples)
    })
    
    splitter = DataSplitter()
    
    # 测试Warm Start
    ws_result = splitter.warm_start_split(test_data)
    
    # 测试Chemical Cold
    cc_result = splitter.chemical_cold_split(test_data)
    
    # 测试Cross-Cell
    cross_result = splitter.cross_cell_split(
        test_data, 
        train_cell='MCF7',
        test_cell='PC3'
    )
    
    # 测试K-Fold
    kf_result = splitter.kfold_split(test_data, n_folds=5)
    
    print("\nAll tests passed!")