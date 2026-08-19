#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 1: 筛选细胞系
==================
根据配置的筛选条件筛选细胞系，输出筛选结果。

使用方法:
    python scripts/01_filter_cells.py

输出:
    outputs/filtered/
    ├── cell_stats.csv          # 细胞系统计信息
    ├── tumor_cells.txt         # Tumor细胞系列表
    ├── normal_cells.txt        # Normal细胞系列表
    ├── filtered_siginfo.csv    # 筛选后的签名信息
    └── paired_tissues.csv      # 配对组织信息
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *
from src.data_loader import DataLoader
from src.data_filter import DataFilter
from src.utils import timer, save_json


def main():
    print("=" * 70)
    print("Step 1: Filter Cell Lines")
    print("=" * 70)
    
    # 打印配置
    print(f"\n[Configuration]")
    print(f"  Data directory: {RAW_DATA_DIR}")
    print(f"  Output directory: {FILTERED_DIR}")
    print(f"  Filter conditions:")
    for k, v in FILTER_CONFIG.items():
        print(f"    {k}: {v}")
    
    # 创建数据加载器
    with timer("Loading data"):
        loader = DataLoader(RAW_DATA_DIR)
    
    # 创建筛选器
    with timer("Filtering"):
        filter = DataFilter(
            loader=loader,
            pert_time=FILTER_CONFIG['pert_time'],
            exclude_pool=FILTER_CONFIG['exclude_pool'],
            min_samples=FILTER_CONFIG['min_samples'],
            min_compounds=FILTER_CONFIG['min_compounds']
        )
    
    # 打印筛选摘要
    filter.summary()
    
    # 保存结果
    print("\n[Saving Results]")
    with timer("Saving"):
        filter.save_results(FILTERED_DIR)
    
    # 计算化合物重叠矩阵（核心细胞系）
    print("\n[Computing Compound Overlap for Core Cells]")
    core_cells_available = [c for c in CORE_CELLS if c in filter.get_filtered_cells()]
    
    if len(core_cells_available) >= 2:
        with timer("Computing overlap"):
            count_matrix, pct_matrix = filter.compute_compound_overlap_matrix(core_cells_available)
            count_matrix.to_csv(FILTERED_DIR / 'core_cells_compound_overlap_count.csv')
            pct_matrix.to_csv(FILTERED_DIR / 'core_cells_compound_overlap_pct.csv')
            print(f"  Saved compound overlap matrices for {len(core_cells_available)} core cells")
    
    # 保存配置信息
    config_info = {
        'filter_config': FILTER_CONFIG,
        'n_cells': len(filter.get_filtered_cells()),
        'n_tumor': len(filter.get_tumor_cells()),
        'n_normal': len(filter.get_normal_cells()),
        'n_tissues': filter.get_cell_stats()['cell_lineage'].nunique(),
        'n_paired_tissues': len(filter.get_paired_tissues()),
        'cells': {
            'tumor': filter.get_tumor_cells(),
            'normal': filter.get_normal_cells(),
            'all': filter.get_filtered_cells()
        }
    }
    save_json(config_info, FILTERED_DIR / 'filter_config.json')
    
    print("\n" + "=" * 70)
    print("Step 1 Complete!")
    print("=" * 70)
    print(f"\nOutput directory: {FILTERED_DIR}")
    print(f"Filtered cells: {len(filter.get_filtered_cells())}")
    print(f"  Tumor: {len(filter.get_tumor_cells())}")
    print(f"  Normal: {len(filter.get_normal_cells())}")


if __name__ == "__main__":
    main()