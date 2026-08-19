#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 2: 提取表达矩阵
====================
从.gctx文件中提取筛选后细胞系的表达数据。

使用方法:
    python scripts/02_extract_expression.py [--cells CELL1 CELL2 ...] [--landmark-only]

参数:
    --cells: 指定要提取的细胞系，默认全部
    --landmark-only: 只提取978个landmark基因

输出:
    outputs/expression/
    ├── {cell_name}/
    │   ├── expression.csv      # 表达矩阵
    │   └── metadata.json       # 元数据
    └── expression_summary.json # 汇总信息
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import json
from tqdm import tqdm

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *
from src.data_loader import DataLoader
from src.utils import timer, save_json, load_json


def extract_expression_for_cell(
    loader: DataLoader,
    filtered_siginfo: pd.DataFrame,
    cell_name: str,
    output_dir: Path,
    landmark_only: bool = True
):
    """
    提取单个细胞系的表达矩阵
    
    Args:
        loader: 数据加载器
        filtered_siginfo: 筛选后的签名信息
        cell_name: 细胞系名称
        output_dir: 输出目录
        landmark_only: 是否只提取landmark基因
    """
    print(f"\n[Extracting] {cell_name}")
    
    # 获取该细胞系的签名ID
    cell_sigs = filtered_siginfo[filtered_siginfo['cell_iname'] == cell_name]
    sig_ids = cell_sigs['sig_id'].tolist()
    
    print(f"  Signatures: {len(sig_ids)}")
    
    # 获取基因列表
    if landmark_only:
        gene_ids = loader.get_landmark_genes()
        print(f"  Genes: {len(gene_ids)} (landmark only)")
    else:
        gene_ids = None
        print(f"  Genes: all")
    
    # 提取表达矩阵
    try:
        expression = loader.load_expression_matrix(
            sig_ids=sig_ids,
            gene_ids=gene_ids
        )
        
        # 创建输出目录
        cell_dir = output_dir / cell_name
        cell_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存表达矩阵
        expression.to_csv(cell_dir / 'expression.csv')
        print(f"  Saved expression matrix: {expression.shape}")
        
        # 保存元数据
        metadata = {
            'cell_name': cell_name,
            'n_signatures': len(sig_ids),
            'n_genes': expression.shape[1],
            'landmark_only': landmark_only,
            'shape': list(expression.shape),
            'sig_ids': sig_ids[:100],  # 只保存前100个作为示例
            'gene_ids': list(expression.columns)[:100]
        }
        save_json(metadata, cell_dir / 'metadata.json')
        
        # 保存签名-化合物映射
        sig_compound_map = cell_sigs[['sig_id', 'pert_id', 'pert_idose', 'pert_itime']].copy()
        sig_compound_map.to_csv(cell_dir / 'sig_compound_map.csv', index=False)
        
        return {
            'status': 'success',
            'n_signatures': len(sig_ids),
            'n_genes': expression.shape[1],
            'shape': list(expression.shape)
        }
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return {
            'status': 'error',
            'error': str(e)
        }


def main():
    parser = argparse.ArgumentParser(description='Extract expression matrices')
    parser.add_argument('--cells', nargs='+', help='Cell lines to extract')
    parser.add_argument('--landmark-only', action='store_true', default=True,
                        help='Only extract landmark genes')
    parser.add_argument('--all-genes', action='store_true',
                        help='Extract all genes')
    args = parser.parse_args()
    
    landmark_only = not args.all_genes
    
    print("=" * 70)
    print("Step 2: Extract Expression Matrices")
    print("=" * 70)
    
    # 检查筛选结果是否存在
    filtered_siginfo_path = FILTERED_DIR / 'filtered_siginfo.csv'
    if not filtered_siginfo_path.exists():
        print("ERROR: filtered_siginfo.csv not found. Run step 1 first.")
        sys.exit(1)
    
    # 加载筛选后的签名信息
    print("\n[Loading filtered signatures]")
    filtered_siginfo = pd.read_csv(filtered_siginfo_path)
    print(f"  Loaded {len(filtered_siginfo):,} signatures")
    
    # 确定要处理的细胞系
    if args.cells:
        cells = args.cells
    else:
        filter_config = load_json(FILTERED_DIR / 'filter_config.json')
        cells = filter_config['cells']['all']
    
    print(f"  Cells to process: {len(cells)}")
    print(f"  Landmark only: {landmark_only}")
    
    # 创建数据加载器
    loader = DataLoader(RAW_DATA_DIR)
    
    # 提取每个细胞系的表达矩阵
    summary = {}
    
    for cell in tqdm(cells, desc="Extracting"):
        result = extract_expression_for_cell(
            loader=loader,
            filtered_siginfo=filtered_siginfo,
            cell_name=cell,
            output_dir=EXPRESSION_DIR,
            landmark_only=landmark_only
        )
        summary[cell] = result
    
    # 保存汇总
    save_json(summary, EXPRESSION_DIR / 'expression_summary.json')
    
    # 打印统计
    n_success = sum(1 for r in summary.values() if r['status'] == 'success')
    n_error = sum(1 for r in summary.values() if r['status'] == 'error')
    
    print("\n" + "=" * 70)
    print("Step 2 Complete!")
    print("=" * 70)
    print(f"\nOutput directory: {EXPRESSION_DIR}")
    print(f"Successful: {n_success}/{len(cells)}")
    if n_error > 0:
        print(f"Errors: {n_error}")
        for cell, result in summary.items():
            if result['status'] == 'error':
                print(f"  {cell}: {result['error']}")


if __name__ == "__main__":
    main()