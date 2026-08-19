#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验二：细胞异质性量化 - 数据准备模块
=====================================

功能：
1. 分析所有细胞系对的共有化合物
2. 创建Cross-Cell实验所需的数据拆分
3. 生成细胞系配对策略

核心原则：
- 只使用共有化合物进行公平比较
- 化合物级别划分，防止数据泄漏
- 验证集来自测试细胞系（更严格的早停）
"""

import sys
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict
import itertools

import numpy as np
import pandas as pd
from tqdm import tqdm

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *


@dataclass
class CellPairInfo:
    """细胞系对信息"""
    cell_a: str
    cell_b: str
    tissue_a: str
    tissue_b: str
    is_cancer_a: bool
    is_cancer_b: bool
    n_compounds_a: int
    n_compounds_b: int
    n_common_compounds: int
    n_samples_a: int  # Cell A中共有化合物的样本数
    n_samples_b: int  # Cell B中共有化合物的样本数
    same_tissue: bool
    pair_type: str  # 'cancer-cancer', 'cancer-normal', 'normal-normal'
    

@dataclass 
class CrossCellSplitResult:
    """Cross-Cell拆分结果"""
    # 索引
    train_idx: List[int]      # Cell A训练数据索引
    val_idx: List[int]        # Cell B验证数据索引（用于早停）
    test_a_idx: List[int]     # Cell A测试数据索引（Same-cell）
    test_b_idx: List[int]     # Cell B测试数据索引（Cross-cell）
    
    # 化合物集合
    train_compounds: List[str]
    val_compounds: List[str]
    test_compounds: List[str]
    
    # 统计
    n_train_samples: int
    n_val_samples: int
    n_test_a_samples: int
    n_test_b_samples: int


class CellPairAnalyzer:
    """细胞系对分析器"""
    
    def __init__(
        self,
        data_dir: Path,
        cell_info_path: Path = None,
        min_common_compounds: int = 50
    ):
        """
        Args:
            data_dir: 数据目录（包含各细胞系的dataset.csv）
            cell_info_path: 细胞系信息文件（包含组织、癌症类型等）
            min_common_compounds: 最少共有化合物数量
        """
        self.data_dir = Path(data_dir)
        self.min_common = min_common_compounds
        
        # 加载细胞系元信息
        self.cell_meta = self._load_cell_meta(cell_info_path)
        
        # 缓存
        self._compound_cache = {}
        
    def _load_cell_meta(self, cell_info_path: Path = None) -> Dict:
        """加载细胞系元信息"""
        # 默认元信息（基于L1000数据集）
        # 这里需要根据实际的细胞系信息文件更新
        default_meta = {
            # 癌症细胞系
            'MCF7': {'tissue': 'breast', 'is_cancer': True, 'subtype': 'luminal'},
            'A549': {'tissue': 'lung', 'is_cancer': True, 'subtype': 'adenocarcinoma'},
            'HT29': {'tissue': 'colon', 'is_cancer': True, 'subtype': 'adenocarcinoma'},
            'PC3': {'tissue': 'prostate', 'is_cancer': True, 'subtype': 'adenocarcinoma'},
            'VCAP': {'tissue': 'prostate', 'is_cancer': True, 'subtype': 'carcinoma'},
            'A375': {'tissue': 'skin', 'is_cancer': True, 'subtype': 'melanoma'},
            'HEPG2': {'tissue': 'liver', 'is_cancer': True, 'subtype': 'hepatocellular'},
            'HA1E': {'tissue': 'kidney', 'is_cancer': True, 'subtype': 'embryonic'},
            'HCC515': {'tissue': 'lung', 'is_cancer': True, 'subtype': 'adenocarcinoma'},
            'HELA': {'tissue': 'cervix', 'is_cancer': True, 'subtype': 'adenocarcinoma'},
            'JURKAT': {'tissue': 'blood', 'is_cancer': True, 'subtype': 'leukemia'},
            'THP1': {'tissue': 'blood', 'is_cancer': True, 'subtype': 'monocytic_leukemia'},
            'T47D': {'tissue': 'breast', 'is_cancer': True, 'subtype': 'ductal'},
            'MDAMB231': {'tissue': 'breast', 'is_cancer': True, 'subtype': 'triple_negative'},
            'MDAMB468': {'tissue': 'breast', 'is_cancer': True, 'subtype': 'triple_negative'},
            'SKBR3': {'tissue': 'breast', 'is_cancer': True, 'subtype': 'her2_positive'},
            
            # 正常细胞系
            'MCF10A': {'tissue': 'breast', 'is_cancer': False, 'subtype': 'epithelial'},
            'HUVEC': {'tissue': 'blood_vessel', 'is_cancer': False, 'subtype': 'endothelial'},
            'PHH': {'tissue': 'liver', 'is_cancer': False, 'subtype': 'hepatocyte'},
            'NEU': {'tissue': 'brain', 'is_cancer': False, 'subtype': 'neuronal'},
            'NPC': {'tissue': 'brain', 'is_cancer': False, 'subtype': 'neural_progenitor'},
            'ASC': {'tissue': 'adipose', 'is_cancer': False, 'subtype': 'stem_cell'},
            'HEK293': {'tissue': 'kidney', 'is_cancer': False, 'subtype': 'embryonic'},
            'SKB': {'tissue': 'muscle', 'is_cancer': False, 'subtype': 'skeletal'},
        }
        
        if cell_info_path and Path(cell_info_path).exists():
            with open(cell_info_path, 'r') as f:
                loaded_meta = json.load(f)
                default_meta.update(loaded_meta)
        
        return default_meta
    
    def get_cell_compounds(self, cell: str) -> Set[str]:
        """获取细胞系的化合物集合"""
        if cell not in self._compound_cache:
            data_path = self.data_dir / cell / 'dataset.csv'
            if not data_path.exists():
                return set()
            df = pd.read_csv(data_path)
            self._compound_cache[cell] = set(df['compound_id'].unique())
        return self._compound_cache[cell]
    
    def analyze_pair(self, cell_a: str, cell_b: str) -> Optional[CellPairInfo]:
        """分析一对细胞系"""
        compounds_a = self.get_cell_compounds(cell_a)
        compounds_b = self.get_cell_compounds(cell_b)
        
        if not compounds_a or not compounds_b:
            return None
        
        common = compounds_a & compounds_b
        
        if len(common) < self.min_common:
            return None
        
        # 获取共有化合物的样本数
        df_a = pd.read_csv(self.data_dir / cell_a / 'dataset.csv')
        df_b = pd.read_csv(self.data_dir / cell_b / 'dataset.csv')
        
        n_samples_a = len(df_a[df_a['compound_id'].isin(common)])
        n_samples_b = len(df_b[df_b['compound_id'].isin(common)])
        
        # 获取元信息
        meta_a = self.cell_meta.get(cell_a, {'tissue': 'unknown', 'is_cancer': True})
        meta_b = self.cell_meta.get(cell_b, {'tissue': 'unknown', 'is_cancer': True})
        
        # 判断pair类型
        if meta_a['is_cancer'] and meta_b['is_cancer']:
            pair_type = 'cancer-cancer'
        elif not meta_a['is_cancer'] and not meta_b['is_cancer']:
            pair_type = 'normal-normal'
        else:
            pair_type = 'cancer-normal'
        
        return CellPairInfo(
            cell_a=cell_a,
            cell_b=cell_b,
            tissue_a=meta_a.get('tissue', 'unknown'),
            tissue_b=meta_b.get('tissue', 'unknown'),
            is_cancer_a=meta_a.get('is_cancer', True),
            is_cancer_b=meta_b.get('is_cancer', True),
            n_compounds_a=len(compounds_a),
            n_compounds_b=len(compounds_b),
            n_common_compounds=len(common),
            n_samples_a=n_samples_a,
            n_samples_b=n_samples_b,
            same_tissue=meta_a.get('tissue') == meta_b.get('tissue'),
            pair_type=pair_type
        )
    
    def analyze_all_pairs(self, cells: List[str] = None) -> pd.DataFrame:
        """分析所有细胞系对"""
        if cells is None:
            cells = [d.name for d in self.data_dir.iterdir() 
                    if d.is_dir() and (d / 'dataset.csv').exists()]
        
        print(f"Analyzing {len(cells)} cell lines...")
        
        results = []
        for cell_a, cell_b in tqdm(list(itertools.combinations(cells, 2)), 
                                    desc="Analyzing pairs"):
            info = self.analyze_pair(cell_a, cell_b)
            if info:
                results.append(asdict(info))
        
        df = pd.DataFrame(results)
        
        # 排序：共有化合物数量降序
        df = df.sort_values('n_common_compounds', ascending=False)
        
        return df
    
    def get_recommended_pairs(
        self, 
        df: pd.DataFrame = None,
        n_pairs: int = 20,
        strategy: str = 'balanced'
    ) -> List[Tuple[str, str]]:
        """
        获取推荐的细胞系对
        
        Args:
            df: 分析结果DataFrame
            n_pairs: 推荐数量
            strategy: 'balanced'(平衡各类型), 'max_common'(最大共有化合物)
        """
        if df is None:
            cells = [d.name for d in self.data_dir.iterdir() 
                    if d.is_dir() and (d / 'dataset.csv').exists()]
            df = self.analyze_all_pairs(cells)
        
        if strategy == 'max_common':
            # 直接取共有化合物最多的
            selected = df.head(n_pairs)
        
        elif strategy == 'balanced':
            # 平衡选择：同组织/跨组织、癌-癌/癌-正常
            selected_pairs = []
            
            # 同组织癌-癌
            same_tissue_cc = df[(df['same_tissue']) & (df['pair_type'] == 'cancer-cancer')]
            selected_pairs.extend(same_tissue_cc.head(n_pairs // 4).values.tolist())
            
            # 跨组织癌-癌
            diff_tissue_cc = df[(~df['same_tissue']) & (df['pair_type'] == 'cancer-cancer')]
            selected_pairs.extend(diff_tissue_cc.head(n_pairs // 4).values.tolist())
            
            # 癌-正常
            cancer_normal = df[df['pair_type'] == 'cancer-normal']
            selected_pairs.extend(cancer_normal.head(n_pairs // 4).values.tolist())
            
            # 补充
            remaining = n_pairs - len(selected_pairs)
            if remaining > 0:
                used = set([(r[0], r[1]) for r in selected_pairs])
                for _, row in df.iterrows():
                    if (row['cell_a'], row['cell_b']) not in used:
                        selected_pairs.append(row.values.tolist())
                        if len(selected_pairs) >= n_pairs:
                            break
            
            selected = pd.DataFrame(selected_pairs, columns=df.columns)
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        return [(row['cell_a'], row['cell_b']) for _, row in selected.iterrows()]


class CrossCellDataPreparer:
    """Cross-Cell数据准备器"""
    
    def __init__(
        self,
        data_dir: Path,
        gene_sequences_path: Path,
        compound_smiles_path: Path,
        output_dir: Path,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        n_folds: int = 5,
        random_seed: int = 42
    ):
        """
        Args:
            data_dir: 分类数据集目录
            gene_sequences_path: 基因序列文件
            compound_smiles_path: 化合物SMILES文件
            output_dir: 输出目录
            val_ratio: 验证集化合物比例
            test_ratio: 测试集化合物比例
            n_folds: K-fold数量
            random_seed: 随机种子
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.n_folds = n_folds
        self.seed = random_seed
        
        # 加载映射
        print("Loading gene sequences...")
        with open(gene_sequences_path, 'r') as f:
            self.gene_sequences = json.load(f)
        
        print("Loading compound SMILES...")
        self.compound_smiles = self._load_compound_smiles(compound_smiles_path)
        
    def _load_compound_smiles(self, path: Path) -> Dict[str, str]:
        """加载化合物SMILES映射"""
        df = pd.read_csv(path, sep='\t', low_memory=False)
        
        smiles_col = None
        for col in ['canonical_smiles', 'smiles', 'SMILES']:
            if col in df.columns:
                smiles_col = col
                break
        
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
        
        return mapping
    
    def prepare_pair(
        self,
        cell_a: str,
        cell_b: str,
        fold_idx: int = 0
    ) -> Dict:
        """
        准备一对细胞系的数据
        
        Args:
            cell_a: 训练细胞系
            cell_b: 测试细胞系
            fold_idx: fold索引（用于K-fold CV）
            
        Returns:
            包含train/val/test_a/test_b数据的字典
        """
        np.random.seed(self.seed + fold_idx)
        
        # 加载数据
        df_a = pd.read_csv(self.data_dir / cell_a / 'dataset.csv')
        df_b = pd.read_csv(self.data_dir / cell_b / 'dataset.csv')
        
        # 找共有化合物
        compounds_a = set(df_a['compound_id'].unique())
        compounds_b = set(df_b['compound_id'].unique())
        common_compounds = list(compounds_a & compounds_b)
        
        print(f"\n[{cell_a} → {cell_b}] Fold {fold_idx + 1}")
        print(f"  Common compounds: {len(common_compounds)}")
        
        # 只保留共有化合物的数据
        df_a_common = df_a[df_a['compound_id'].isin(common_compounds)].copy()
        df_b_common = df_b[df_b['compound_id'].isin(common_compounds)].copy()
        
        # 化合物级别K-fold划分
        np.random.shuffle(common_compounds)
        
        # 计算每个部分的化合物数量
        n_test = int(len(common_compounds) * self.test_ratio)
        n_val = int(len(common_compounds) * self.val_ratio)
        
        # K-fold: 每次用不同的化合物子集作为测试集
        fold_size = len(common_compounds) // self.n_folds
        start_idx = fold_idx * fold_size
        end_idx = start_idx + fold_size if fold_idx < self.n_folds - 1 else len(common_compounds)
        
        test_compounds = set(common_compounds[start_idx:end_idx])
        remaining = [c for c in common_compounds if c not in test_compounds]
        
        # 从剩余化合物中划分验证集
        n_val_actual = int(len(remaining) * (self.val_ratio / (1 - self.test_ratio)))
        val_compounds = set(remaining[:n_val_actual])
        train_compounds = set(remaining[n_val_actual:])
        
        print(f"  Train compounds: {len(train_compounds)}")
        print(f"  Val compounds: {len(val_compounds)}")
        print(f"  Test compounds: {len(test_compounds)}")
        
        # 创建数据集
        # 训练集：Cell A的训练化合物
        train_data = df_a_common[df_a_common['compound_id'].isin(train_compounds)].copy()
        
        # 验证集：Cell B的验证化合物（关键！用测试细胞系做验证）
        val_data = df_b_common[df_b_common['compound_id'].isin(val_compounds)].copy()
        
        # 测试集A：Cell A的测试化合物（Same-cell）
        test_a_data = df_a_common[df_a_common['compound_id'].isin(test_compounds)].copy()
        
        # 测试集B：Cell B的测试化合物（Cross-cell）
        test_b_data = df_b_common[df_b_common['compound_id'].isin(test_compounds)].copy()
        
        print(f"  Train samples: {len(train_data)}")
        print(f"  Val samples: {len(val_data)}")
        print(f"  Test A (same-cell) samples: {len(test_a_data)}")
        print(f"  Test B (cross-cell) samples: {len(test_b_data)}")
        
        # 添加SMILES和基因序列
        for df in [train_data, val_data, test_a_data, test_b_data]:
            df['smiles'] = df['compound_id'].map(self.compound_smiles)
            df['gene_sequence'] = df['gene_id'].astype(str).map(self.gene_sequences)
        
        # 过滤无效样本
        def filter_valid(df, name):
            valid = df.dropna(subset=['smiles', 'gene_sequence'])
            if len(valid) < len(df):
                print(f"    {name}: {len(valid)}/{len(df)} valid ({len(valid)/len(df)*100:.1f}%)")
            return valid
        
        train_data = filter_valid(train_data, 'Train')
        val_data = filter_valid(val_data, 'Val')
        test_a_data = filter_valid(test_a_data, 'Test A')
        test_b_data = filter_valid(test_b_data, 'Test B')
        
        # 验证化合物不重叠
        assert len(train_compounds & val_compounds) == 0, "Train-Val compound overlap!"
        assert len(train_compounds & test_compounds) == 0, "Train-Test compound overlap!"
        assert len(val_compounds & test_compounds) == 0, "Val-Test compound overlap!"
        
        return {
            'train': train_data,
            'val': val_data,
            'test_a': test_a_data,
            'test_b': test_b_data,
            'train_compounds': list(train_compounds),
            'val_compounds': list(val_compounds),
            'test_compounds': list(test_compounds),
            'meta': {
                'cell_a': cell_a,
                'cell_b': cell_b,
                'fold_idx': fold_idx,
                'n_common_compounds': len(common_compounds),
                'n_train_compounds': len(train_compounds),
                'n_val_compounds': len(val_compounds),
                'n_test_compounds': len(test_compounds),
                'n_train_samples': len(train_data),
                'n_val_samples': len(val_data),
                'n_test_a_samples': len(test_a_data),
                'n_test_b_samples': len(test_b_data),
            }
        }
    
    def prepare_and_save(
        self,
        pairs: List[Tuple[str, str]],
        n_folds: int = 5
    ) -> Dict:
        """
        准备并保存所有细胞系对的数据
        """
        all_results = {}
        
        for cell_a, cell_b in tqdm(pairs, desc="Preparing pairs"):
            pair_key = f"{cell_a}__{cell_b}"
            pair_dir = self.output_dir / pair_key
            pair_dir.mkdir(exist_ok=True)
            
            pair_results = []
            
            for fold_idx in range(n_folds):
                try:
                    result = self.prepare_pair(cell_a, cell_b, fold_idx)
                    
                    # 保存数据
                    fold_dir = pair_dir / f'fold_{fold_idx}'
                    fold_dir.mkdir(exist_ok=True)
                    
                    result['train'].to_pickle(fold_dir / 'train.pkl')
                    result['val'].to_pickle(fold_dir / 'val.pkl')
                    result['test_a'].to_pickle(fold_dir / 'test_a.pkl')
                    result['test_b'].to_pickle(fold_dir / 'test_b.pkl')
                    
                    with open(fold_dir / 'meta.json', 'w') as f:
                        json.dump(result['meta'], f, indent=2)
                    
                    pair_results.append(result['meta'])
                    
                except Exception as e:
                    print(f"  Error in fold {fold_idx}: {e}")
                    continue
            
            all_results[pair_key] = pair_results
        
        # 保存汇总
        with open(self.output_dir / 'all_pairs_meta.json', 'w') as f:
            json.dump(all_results, f, indent=2)
        
        return all_results


def main():
    """主函数：准备实验二数据"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare Cross-Cell experiment data')
    parser.add_argument('--analyze', action='store_true', help='Analyze cell pairs')
    parser.add_argument('--prepare', action='store_true', help='Prepare data for training')
    parser.add_argument('--n-pairs', type=int, default=20, help='Number of pairs to prepare')
    parser.add_argument('--n-folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--strategy', type=str, default='balanced', 
                        choices=['balanced', 'max_common'])
    args = parser.parse_args()
    
    data_dir = OUTPUT_DIR / 'datasets_classification'
    output_dir = OUTPUT_DIR / 'cross_cell_experiment'
    
    if args.analyze:
        print("="*70)
        print("Step 1: Analyzing Cell Pairs")
        print("="*70)
        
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
        print(f"  Normal-Normal: {(df['pair_type'] == 'normal-normal').sum()}")
        
        # 推荐pairs
        pairs = analyzer.get_recommended_pairs(df, args.n_pairs, args.strategy)
        print(f"\nRecommended {len(pairs)} pairs:")
        for a, b in pairs:
            info = df[(df['cell_a'] == a) & (df['cell_b'] == b)].iloc[0]
            print(f"  {a} → {b}: {info['n_common_compounds']} compounds, "
                  f"{'same' if info['same_tissue'] else 'diff'} tissue, {info['pair_type']}")
        
        # 保存推荐pairs
        with open(output_dir / 'recommended_pairs.json', 'w') as f:
            json.dump(pairs, f, indent=2)
    
    if args.prepare:
        print("\n" + "="*70)
        print("Step 2: Preparing Training Data")
        print("="*70)
        
        # 加载推荐pairs
        pairs_path = output_dir / 'recommended_pairs.json'
        if not pairs_path.exists():
            print("Please run --analyze first!")
            return
        
        with open(pairs_path, 'r') as f:
            pairs = [tuple(p) for p in json.load(f)]
        
        preparer = CrossCellDataPreparer(
            data_dir=data_dir,
            gene_sequences_path=OUTPUT_DIR / 'gene_data' / 'gene_sequences.json',
            compound_smiles_path=COMPOUNDINFO_FILE,
            output_dir=output_dir / 'prepared_data',
            n_folds=args.n_folds
        )
        
        results = preparer.prepare_and_save(pairs, args.n_folds)
        
        print(f"\n✅ Data prepared for {len(results)} pairs")
        print(f"   Output: {output_dir / 'prepared_data'}")


if __name__ == "__main__":
    main()