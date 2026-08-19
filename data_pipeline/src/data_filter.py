#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据筛选模块
============
根据配置筛选细胞系和签名
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import *
from src.data_loader import DataLoader


class DataFilter:
    """数据筛选器"""
    
    def __init__(
        self,
        loader: Optional[DataLoader] = None,
        pert_time: int = 24,
        exclude_pool: bool = True,
        min_samples: int = 500,
        min_compounds: int = 500
    ):
        """
        初始化筛选器
        
        Args:
            loader: 数据加载器，None则创建新的
            pert_time: 处理时间（小时）
            exclude_pool: 是否排除Pool类型
            min_samples: 最小样本数
            min_compounds: 最小化合物数
        """
        self.loader = loader if loader else DataLoader()
        self.pert_time = pert_time
        self.exclude_pool = exclude_pool
        self.min_samples = min_samples
        self.min_compounds = min_compounds
        
        # 筛选结果缓存
        self._filtered_siginfo = None
        self._filtered_cells = None
        self._cell_stats = None
        
    def filter_signatures(self) -> pd.DataFrame:
        """
        筛选签名
        
        Returns:
            筛选后的签名信息DataFrame
        """
        if self._filtered_siginfo is not None:
            return self._filtered_siginfo
            
        print(f"\n[Filter] Filtering signatures...")
        print(f"  Conditions: time={self.pert_time}h, "
              f"exclude_pool={self.exclude_pool}, "
              f"min_samples={self.min_samples}, "
              f"min_compounds={self.min_compounds}")
        
        siginfo = self.loader.siginfo
        cellinfo = self.loader.cellinfo
        
        # Step 1: 筛选时间
        mask = siginfo['pert_time'] == self.pert_time
        filtered = siginfo[mask].copy()
        print(f"  After time filter: {len(filtered):,} signatures")
        
        # Step 2: 排除Pool（需要先合并cell_type）
        if self.exclude_pool:
            cell_type_map = cellinfo.set_index('cell_iname')['cell_type'].to_dict()
            filtered['cell_type'] = filtered['cell_iname'].map(cell_type_map)
            filtered = filtered[filtered['cell_type'] != 'pool']
            print(f"  After excluding pool: {len(filtered):,} signatures")
        
        # Step 3: 计算每个细胞系的统计
        cell_stats = filtered.groupby('cell_iname').agg({
            'sig_id': 'count',
            'pert_id': 'nunique'
        }).rename(columns={'sig_id': 'n_samples', 'pert_id': 'n_compounds'})
        
        # 应用阈值筛选细胞系
        valid_cells = cell_stats[
            (cell_stats['n_samples'] >= self.min_samples) &
            (cell_stats['n_compounds'] >= self.min_compounds)
        ].index.tolist()
        
        print(f"  Valid cells: {len(valid_cells)}")
        
        # Step 4: 只保留有效细胞系的签名
        filtered = filtered[filtered['cell_iname'].isin(valid_cells)]
        print(f"  Final signatures: {len(filtered):,}")
        
        self._filtered_siginfo = filtered
        self._filtered_cells = valid_cells
        self._cell_stats = cell_stats.loc[valid_cells]
        
        return filtered
    
    def get_filtered_cells(self) -> List[str]:
        """获取筛选后的细胞系列表"""
        if self._filtered_cells is None:
            self.filter_signatures()
        return self._filtered_cells
    
    def get_cell_stats(self) -> pd.DataFrame:
        """
        获取细胞系统计信息
        
        Returns:
            包含样本数、化合物数等的DataFrame
        """
        if self._cell_stats is None:
            self.filter_signatures()
            
        # 添加更多元信息
        cellinfo = self.loader.cellinfo
        cell_meta = cellinfo.set_index('cell_iname')[
            ['cell_type', 'cell_lineage', 'primary_disease', 'subtype']
        ]
        
        stats = self._cell_stats.join(cell_meta)
        stats['tissue_cn'] = stats['cell_lineage'].map(TISSUE_CN)
        
        return stats.sort_values('n_samples', ascending=False)
    
    def get_tumor_cells(self) -> List[str]:
        """获取Tumor细胞系列表"""
        stats = self.get_cell_stats()
        return stats[stats['cell_type'] == 'tumor'].index.tolist()
    
    def get_normal_cells(self) -> List[str]:
        """获取Normal细胞系列表"""
        stats = self.get_cell_stats()
        return stats[stats['cell_type'] == 'normal'].index.tolist()
    
    def get_paired_tissues(self) -> Dict[str, Dict[str, List[str]]]:
        """
        获取配对组织（同时有Tumor和Normal的组织）
        
        Returns:
            {tissue: {'tumor': [...], 'normal': [...]}}
        """
        stats = self.get_cell_stats()
        paired = {}
        
        for tissue in stats['cell_lineage'].unique():
            tissue_data = stats[stats['cell_lineage'] == tissue]
            tumor_list = tissue_data[tissue_data['cell_type'] == 'tumor'].index.tolist()
            normal_list = tissue_data[tissue_data['cell_type'] == 'normal'].index.tolist()
            
            if tumor_list and normal_list:
                paired[tissue] = {
                    'tumor': tumor_list,
                    'normal': normal_list
                }
        
        return paired
    
    def get_signatures_for_cell(self, cell_name: str) -> pd.DataFrame:
        """获取指定细胞系的筛选后签名"""
        filtered = self.filter_signatures()
        return filtered[filtered['cell_iname'] == cell_name].copy()
    
    def get_compounds_for_cell(self, cell_name: str) -> List[str]:
        """获取指定细胞系的化合物列表"""
        sigs = self.get_signatures_for_cell(cell_name)
        return sigs['pert_id'].unique().tolist()
    
    def get_common_compounds(
        self,
        cell1: str,
        cell2: str
    ) -> List[str]:
        """获取两个细胞系的共有化合物"""
        compounds1 = set(self.get_compounds_for_cell(cell1))
        compounds2 = set(self.get_compounds_for_cell(cell2))
        return list(compounds1 & compounds2)
    
    def compute_compound_overlap_matrix(
        self,
        cells: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        计算细胞系间化合物重叠矩阵
        
        Args:
            cells: 要计算的细胞系列表，None则使用全部
            
        Returns:
            (绝对数量矩阵, 百分比矩阵)
        """
        if cells is None:
            cells = self.get_filtered_cells()
        
        # 获取每个细胞系的化合物集合
        cell_compounds = {}
        for cell in cells:
            cell_compounds[cell] = set(self.get_compounds_for_cell(cell))
        
        n = len(cells)
        overlap_count = np.zeros((n, n))
        overlap_pct = np.zeros((n, n))
        
        for i, c1 in enumerate(cells):
            for j, c2 in enumerate(cells):
                common = len(cell_compounds[c1] & cell_compounds[c2])
                overlap_count[i, j] = common
                
                min_size = min(len(cell_compounds[c1]), len(cell_compounds[c2]))
                overlap_pct[i, j] = common / min_size * 100 if min_size > 0 else 0
        
        count_df = pd.DataFrame(overlap_count, index=cells, columns=cells)
        pct_df = pd.DataFrame(overlap_pct, index=cells, columns=cells)
        
        return count_df, pct_df
    
    def summary(self):
        """打印筛选摘要"""
        stats = self.get_cell_stats()
        tumor = self.get_tumor_cells()
        normal = self.get_normal_cells()
        paired = self.get_paired_tissues()
        
        print("\n" + "=" * 60)
        print("Data Filter Summary")
        print("=" * 60)
        
        print(f"\n[Filter Conditions]")
        print(f"  Time: {self.pert_time}h")
        print(f"  Exclude Pool: {self.exclude_pool}")
        print(f"  Min Samples: {self.min_samples}")
        print(f"  Min Compounds: {self.min_compounds}")
        
        print(f"\n[Results]")
        print(f"  Total cells: {len(stats)}")
        print(f"  Tumor: {len(tumor)}")
        print(f"  Normal: {len(normal)}")
        print(f"  Tissues: {stats['cell_lineage'].nunique()}")
        print(f"  Paired tissues: {len(paired)}")
        
        print(f"\n[Tissue Distribution]")
        tissue_counts = stats.groupby('tissue_cn').size().sort_values(ascending=False)
        for tissue, count in tissue_counts.head(10).items():
            print(f"  {tissue}: {count}")
        
        print(f"\n[Paired Tissues]")
        for tissue, cells in paired.items():
            tissue_cn = TISSUE_CN.get(tissue, tissue)
            print(f"  {tissue_cn}:")
            print(f"    Tumor: {', '.join(cells['tumor'])}")
            print(f"    Normal: {', '.join(cells['normal'])}")
        
        print(f"\n[Top 10 Cells by Samples]")
        for cell, row in stats.head(10).iterrows():
            print(f"  {cell}: {row['n_samples']:,} samples, "
                  f"{row['n_compounds']:,} compounds ({row['cell_type']})")
        
        print("=" * 60)
    
    def save_results(self, output_dir: Optional[Path] = None):
        """
        保存筛选结果
        
        Args:
            output_dir: 输出目录，默认使用config中的路径
        """
        output_dir = Path(output_dir) if output_dir else FILTERED_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存细胞系统计
        stats = self.get_cell_stats()
        stats.to_csv(output_dir / 'cell_stats.csv')
        print(f"Saved cell_stats.csv ({len(stats)} cells)")
        
        # 保存Tumor/Normal列表
        tumor = self.get_tumor_cells()
        normal = self.get_normal_cells()
        
        with open(output_dir / 'tumor_cells.txt', 'w') as f:
            f.write('\n'.join(tumor))
        print(f"Saved tumor_cells.txt ({len(tumor)} cells)")
        
        with open(output_dir / 'normal_cells.txt', 'w') as f:
            f.write('\n'.join(normal))
        print(f"Saved normal_cells.txt ({len(normal)} cells)")
        
        # 保存筛选后的签名信息
        filtered_sig = self.filter_signatures()
        filtered_sig.to_csv(output_dir / 'filtered_siginfo.csv', index=False)
        print(f"Saved filtered_siginfo.csv ({len(filtered_sig):,} signatures)")
        
        # 保存配对组织
        paired = self.get_paired_tissues()
        paired_df = []
        for tissue, cells in paired.items():
            for t in cells['tumor']:
                paired_df.append({'tissue': tissue, 'cell': t, 'type': 'tumor'})
            for n in cells['normal']:
                paired_df.append({'tissue': tissue, 'cell': n, 'type': 'normal'})
        pd.DataFrame(paired_df).to_csv(output_dir / 'paired_tissues.csv', index=False)
        print(f"Saved paired_tissues.csv ({len(paired)} tissues)")


# 测试代码
if __name__ == "__main__":
    filter = DataFilter(
        pert_time=FILTER_CONFIG['pert_time'],
        exclude_pool=FILTER_CONFIG['exclude_pool'],
        min_samples=FILTER_CONFIG['min_samples'],
        min_compounds=FILTER_CONFIG['min_compounds']
    )
    filter.summary()