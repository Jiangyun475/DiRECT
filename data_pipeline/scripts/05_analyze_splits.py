#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 5: 分析拆分结果
====================
分析数据拆分的统计信息，生成报告和可视化。

使用方法:
    python scripts/05_analyze_splits.py --use-classification

输出:
    outputs/splits_classification/
    ├── analysis_report.md      # 分析报告
    ├── split_statistics.csv    # 统计表格
    └── figures/
        ├── split_distribution.png
        ├── compound_overlap.png
        └── ...
"""

import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *
from src.utils import load_json, save_json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def collect_split_statistics(split_dir: Path) -> pd.DataFrame:
    """
    收集所有细胞系的拆分统计
    
    Args:
        split_dir: 拆分目录
        
    Returns:
        统计信息DataFrame
    """
    stats_list = []
    
    for cell_dir in split_dir.iterdir():
        if not cell_dir.is_dir() or cell_dir.name in ['cross_cell', 'figures']:
            continue
        
        cell_name = cell_dir.name
        
        # 检查各种拆分
        for split_type in ['warm_start', 'chemical_cold']:
            split_path = cell_dir / split_type
            if not split_path.exists():
                continue
            
            train_path = split_path / 'train.csv'
            val_path = split_path / 'val.csv'
            test_path = split_path / 'test.csv'
            
            if train_path.exists() and val_path.exists() and test_path.exists():
                train = pd.read_csv(train_path)
                val = pd.read_csv(val_path)
                test = pd.read_csv(test_path)
                
                stats = {
                    'cell': cell_name,
                    'split_type': split_type,
                    'train_samples': len(train),
                    'val_samples': len(val),
                    'test_samples': len(test),
                    'total_samples': len(train) + len(val) + len(test),
                    'train_compounds': train['compound_id'].nunique() if 'compound_id' in train.columns else 0,
                    'val_compounds': val['compound_id'].nunique() if 'compound_id' in val.columns else 0,
                    'test_compounds': test['compound_id'].nunique() if 'compound_id' in test.columns else 0,
                }
                
                # 检查化合物重叠
                if 'compound_id' in train.columns:
                    train_cpd = set(train['compound_id'].unique())
                    test_cpd = set(test['compound_id'].unique())
                    stats['compound_overlap'] = len(train_cpd & test_cpd)
                    stats['compound_overlap_pct'] = len(train_cpd & test_cpd) / len(test_cpd) * 100 if test_cpd else 0
                
                stats_list.append(stats)
    
    return pd.DataFrame(stats_list)


def verify_cold_splits(split_dir: Path) -> dict:
    """
    验证Chemical Cold拆分是否正确
    
    Args:
        split_dir: 拆分目录
        
    Returns:
        验证结果
    """
    results = {}
    
    for cell_dir in split_dir.iterdir():
        if not cell_dir.is_dir() or cell_dir.name in ['cross_cell', 'figures']:
            continue
        
        cell_name = cell_dir.name
        cc_path = cell_dir / 'chemical_cold'
        
        if not cc_path.exists():
            continue
        
        train = pd.read_csv(cc_path / 'train.csv')
        test = pd.read_csv(cc_path / 'test.csv')
        
        if 'compound_id' in train.columns:
            train_cpd = set(train['compound_id'].unique())
            test_cpd = set(test['compound_id'].unique())
            overlap = train_cpd & test_cpd
            
            results[cell_name] = {
                'train_compounds': len(train_cpd),
                'test_compounds': len(test_cpd),
                'overlap': len(overlap),
                'is_valid': len(overlap) == 0
            }
    
    return results


def analyze_cross_cell_splits(split_dir: Path) -> pd.DataFrame:
    """
    分析跨细胞系拆分
    
    Args:
        split_dir: 拆分目录
        
    Returns:
        跨细胞拆分统计
    """
    cross_cell_dir = split_dir / 'cross_cell'
    if not cross_cell_dir.exists():
        return pd.DataFrame()
    
    stats_list = []
    
    for pair_dir in cross_cell_dir.iterdir():
        if not pair_dir.is_dir():
            continue
        
        metadata_path = pair_dir / 'metadata.json'
        if metadata_path.exists():
            metadata = load_json(metadata_path)
            stats_list.append(metadata)
    
    return pd.DataFrame(stats_list)


def generate_report(
    split_stats: pd.DataFrame,
    cold_verification: dict,
    cross_cell_stats: pd.DataFrame,
    output_dir: Path
):
    """
    生成分析报告
    
    Args:
        split_stats: 拆分统计
        cold_verification: Cold拆分验证结果
        cross_cell_stats: 跨细胞统计
        output_dir: 输出目录
    """
    report = []
    report.append("# CGI Data Pipeline - Split Analysis Report\n")
    report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 概览
    report.append("\n## 1. Overview\n")
    
    if len(split_stats) > 0:
        n_cells = split_stats['cell'].nunique()
        total_samples = split_stats.groupby('cell')['total_samples'].first().sum()
        
        report.append(f"- **Total cells processed**: {n_cells}\n")
        report.append(f"- **Total samples**: {total_samples:,}\n")
        report.append(f"- **Split types**: {split_stats['split_type'].unique().tolist()}\n")
    
    # Warm Start统计
    report.append("\n## 2. Warm Start Splits\n")
    
    ws_stats = split_stats[split_stats['split_type'] == 'warm_start']
    if len(ws_stats) > 0:
        report.append("\n| Cell | Train | Val | Test | Total | Overlap% |\n")
        report.append("|------|-------|-----|------|-------|----------|\n")
        
        for _, row in ws_stats.head(20).iterrows():
            report.append(
                f"| {row['cell']} | {row['train_samples']:,} | {row['val_samples']:,} | "
                f"{row['test_samples']:,} | {row['total_samples']:,} | "
                f"{row.get('compound_overlap_pct', 0):.1f}% |\n"
            )
        
        if len(ws_stats) > 20:
            report.append(f"\n*... and {len(ws_stats) - 20} more cells*\n")
    
    # Chemical Cold统计
    report.append("\n## 3. Chemical Cold Splits\n")
    
    cc_stats = split_stats[split_stats['split_type'] == 'chemical_cold']
    if len(cc_stats) > 0:
        report.append("\n| Cell | Train | Val | Test | Train Cpd | Test Cpd | Overlap |\n")
        report.append("|------|-------|-----|------|-----------|----------|--------|\n")
        
        for _, row in cc_stats.head(20).iterrows():
            report.append(
                f"| {row['cell']} | {row['train_samples']:,} | {row['val_samples']:,} | "
                f"{row['test_samples']:,} | {row['train_compounds']} | "
                f"{row['test_compounds']} | {row.get('compound_overlap', 0)} |\n"
            )
    
    # Cold拆分验证
    report.append("\n### 3.1 Chemical Cold Verification\n")
    
    if cold_verification:
        n_valid = sum(1 for v in cold_verification.values() if v['is_valid'])
        n_total = len(cold_verification)
        
        report.append(f"- **Valid splits**: {n_valid}/{n_total}\n")
        
        if n_valid < n_total:
            report.append("\n**WARNING: Invalid splits found:**\n")
            for cell, result in cold_verification.items():
                if not result['is_valid']:
                    report.append(f"- {cell}: {result['overlap']} overlapping compounds\n")
        else:
            report.append("\n✓ All Chemical Cold splits are valid (no compound overlap)\n")
    
    # Cross-Cell统计
    report.append("\n## 4. Cross-Cell Splits\n")
    
    if len(cross_cell_stats) > 0:
        report.append("\n| Train Cell | Test Cell | Common Cpd | Train | Val | Test |\n")
        report.append("|------------|-----------|------------|-------|-----|------|\n")
        
        for _, row in cross_cell_stats.iterrows():
            report.append(
                f"| {row.get('train_cell', 'N/A')} | {row.get('test_cell', 'N/A')} | "
                f"{row.get('n_common_compounds', 0)} | {row.get('train_samples', 0):,} | "
                f"{row.get('val_samples', 0):,} | {row.get('test_samples', 0):,} |\n"
            )
    else:
        report.append("\nNo cross-cell splits found.\n")
    
    # 建议
    report.append("\n## 5. Recommendations\n")
    report.append("\n### For Model Training:\n")
    report.append("1. **Warm Start**: Use for baseline and hyperparameter tuning\n")
    report.append("2. **Chemical Cold**: Use for evaluating generalization to new compounds\n")
    report.append("3. **Cross-Cell**: Use for evaluating cell heterogeneity\n")
    report.append("\n### Expected Performance:\n")
    report.append("- Warm Start AUC: ~0.99\n")
    report.append("- Chemical Cold AUC: ~0.93-0.99\n")
    report.append("- Cross-Cell AUC: ~0.80 (23% gap expected)\n")
    
    # 保存报告
    report_path = output_dir / 'analysis_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(''.join(report))
    
    print(f"Saved report to {report_path}")


def create_visualizations(
    split_stats: pd.DataFrame,
    output_dir: Path
):
    """
    创建可视化图表
    
    Args:
        split_stats: 拆分统计
        output_dir: 输出目录
    """
    fig_dir = output_dir / 'figures'
    fig_dir.mkdir(exist_ok=True)
    
    if len(split_stats) == 0:
        print("No data for visualization")
        return
    
    # 1. 样本数分布
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Warm Start
    ws_stats = split_stats[split_stats['split_type'] == 'warm_start'].head(20)
    if len(ws_stats) > 0:
        ws_stats_sorted = ws_stats.sort_values('total_samples', ascending=True)
        
        ax = axes[0]
        y_pos = range(len(ws_stats_sorted))
        ax.barh(y_pos, ws_stats_sorted['train_samples'], label='Train', color='#2ecc71')
        ax.barh(y_pos, ws_stats_sorted['val_samples'], 
                left=ws_stats_sorted['train_samples'], label='Val', color='#f39c12')
        ax.barh(y_pos, ws_stats_sorted['test_samples'],
                left=ws_stats_sorted['train_samples'] + ws_stats_sorted['val_samples'],
                label='Test', color='#e74c3c')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ws_stats_sorted['cell'])
        ax.set_xlabel('Samples')
        ax.set_title('Warm Start Split Distribution')
        ax.legend()
    
    # Chemical Cold
    cc_stats = split_stats[split_stats['split_type'] == 'chemical_cold'].head(20)
    if len(cc_stats) > 0:
        cc_stats_sorted = cc_stats.sort_values('total_samples', ascending=True)
        
        ax = axes[1]
        y_pos = range(len(cc_stats_sorted))
        ax.barh(y_pos, cc_stats_sorted['train_samples'], label='Train', color='#2ecc71')
        ax.barh(y_pos, cc_stats_sorted['val_samples'],
                left=cc_stats_sorted['train_samples'], label='Val', color='#f39c12')
        ax.barh(y_pos, cc_stats_sorted['test_samples'],
                left=cc_stats_sorted['train_samples'] + cc_stats_sorted['val_samples'],
                label='Test', color='#e74c3c')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(cc_stats_sorted['cell'])
        ax.set_xlabel('Samples')
        ax.set_title('Chemical Cold Split Distribution')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(fig_dir / 'split_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. 化合物重叠对比
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ws_overlap = split_stats[split_stats['split_type'] == 'warm_start']['compound_overlap_pct'].dropna()
    cc_overlap = split_stats[split_stats['split_type'] == 'chemical_cold']['compound_overlap_pct'].dropna()
    
    if len(ws_overlap) > 0 and len(cc_overlap) > 0:
        data = [ws_overlap.values, cc_overlap.values]
        bp = ax.boxplot(data, labels=['Warm Start', 'Chemical Cold'], patch_artist=True)
        bp['boxes'][0].set_facecolor('#3498db')
        bp['boxes'][1].set_facecolor('#e74c3c')
        
        ax.set_ylabel('Compound Overlap (%)')
        ax.set_title('Train-Test Compound Overlap by Split Type')
        ax.axhline(0, color='green', linestyle='--', alpha=0.5, label='Ideal for Cold')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(fig_dir / 'compound_overlap_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualizations to {fig_dir}")


def main():
    parser = argparse.ArgumentParser(description='Analyze data splits')
    parser.add_argument('--use-classification', action='store_true',
                        help='Use classification dataset splits')
    args = parser.parse_args()
    
    print("=" * 70)
    print("Step 5: Analyze Splits")
    print("=" * 70)
    
    # 确定拆分目录
    if args.use_classification:
        split_dir = OUTPUT_DIR / 'splits_classification'
        print("\n[Using Classification Dataset Splits]")
    else:
        split_dir = SPLIT_DIR
        print("\n[Using Full Dataset Splits]")
    
    # 检查拆分目录
    if not split_dir.exists():
        print(f"ERROR: Split directory not found: {split_dir}")
        print("Run step 4 first.")
        sys.exit(1)
    
    print(f"  Split directory: {split_dir}")
    
    # 收集统计
    print("\n[Collecting statistics]")
    split_stats = collect_split_statistics(split_dir)
    print(f"  Found {len(split_stats)} split records")
    
    # 验证Cold拆分
    print("\n[Verifying Chemical Cold splits]")
    cold_verification = verify_cold_splits(split_dir)
    n_valid = sum(1 for v in cold_verification.values() if v.get('is_valid', False))
    print(f"  Valid: {n_valid}/{len(cold_verification)}")
    
    # 分析跨细胞拆分
    print("\n[Analyzing Cross-Cell splits]")
    cross_cell_stats = analyze_cross_cell_splits(split_dir)
    print(f"  Found {len(cross_cell_stats)} cross-cell splits")
    
    # 保存统计表格
    if len(split_stats) > 0:
        split_stats.to_csv(split_dir / 'split_statistics.csv', index=False)
        print(f"\nSaved split_statistics.csv")
    
    # 生成报告
    print("\n[Generating report]")
    generate_report(split_stats, cold_verification, cross_cell_stats, split_dir)
    
    # 创建可视化
    print("\n[Creating visualizations]")
    create_visualizations(split_stats, split_dir)
    
    print("\n" + "=" * 70)
    print("Step 5 Complete!")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  - {split_dir / 'analysis_report.md'}")
    print(f"  - {split_dir / 'split_statistics.csv'}")
    print(f"  - {split_dir / 'figures/'}")


if __name__ == "__main__":
    main()