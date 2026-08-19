#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
全量数据集分析脚本
分析所有46个细胞系在两种配置下的数据量分布
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

def load_data(config_name):
    """加载配置数据"""
    summary_file = Path(f"outputs/datasets_classification_test_{config_name}/summary.json")
    if not summary_file.exists():
        return None

    with open(summary_file, 'r') as f:
        return json.load(f)

def analyze_distribution(data, config_name):
    """分析数据分布"""
    cells = []
    for cell_name, stats in data.get('results', {}).items():
        if stats.get('status') == 'success':
            cells.append({
                'cell': cell_name,
                'samples': stats['final_samples'],
                'compounds': stats['n_compounds'],
                'genes': stats['n_genes'],
                'up': stats['n_up'],
                'down': stats['n_down'],
                'gene_mean': stats['gene_stats']['mean'],
                'gene_std': stats['gene_stats']['std'],
                'compound_mean': stats['compound_stats']['mean'],
                'compound_std': stats['compound_stats']['std'],
            })

    df = pd.DataFrame(cells)
    return df

def main():
    print("=" * 100)
    print("全量数据集分析 - 46个细胞系")
    print("=" * 100)

    # 加载数据
    rec_data = load_data('recommended')
    agg_data = load_data('aggressive')

    if not rec_data or not agg_data:
        print("❌ 数据尚未生成完成，请等待...")
        return

    rec_df = analyze_distribution(rec_data, 'recommended')
    agg_df = analyze_distribution(agg_data, 'aggressive')

    # ==================== 总体统计 ====================
    print("\n" + "=" * 100)
    print("1. 总体统计")
    print("=" * 100)

    print(f"\n{'配置':<15} {'细胞系数量':>12} {'总样本数':>15} {'平均样本':>12} {'最小':>10} {'最大':>10} {'中位数':>10}")
    print("-" * 100)

    for name, df in [('推荐配置', rec_df), ('激进配置', agg_df)]:
        total = df['samples'].sum()
        mean = df['samples'].mean()
        min_val = df['samples'].min()
        max_val = df['samples'].max()
        median = df['samples'].median()

        print(f"{name:<15} {len(df):>12} {total:>15,} {mean:>12,.0f} {min_val:>10,} {max_val:>10,} {median:>10,.0f}")

    # ==================== 样本量分级 ====================
    print("\n" + "=" * 100)
    print("2. 样本量分级统计")
    print("=" * 100)

    for name, df in [('推荐配置', rec_df), ('激进配置', agg_df)]:
        print(f"\n{name}:")
        print(f"  🔴 大规模 (>20万): {len(df[df['samples'] > 200000])} 个")
        print(f"  🟡 中规模 (10-20万): {len(df[(df['samples'] >= 100000) & (df['samples'] <= 200000)])} 个")
        print(f"  🟢 小规模 (<10万): {len(df[df['samples'] < 100000])} 个")

    # ==================== Top 20 细胞系 ====================
    print("\n" + "=" * 100)
    print("3. Top 20 细胞系 (推荐配置)")
    print("=" * 100)

    top20 = rec_df.nlargest(20, 'samples')
    print(f"\n{'排名':<6} {'细胞系':<12} {'样本量':>12} {'化合物':>10} {'基因':>8} {'上调':>8} {'下调':>8}")
    print("-" * 100)

    for i, row in top20.iterrows():
        print(f"{top20.index.get_loc(i)+1:<6} {row['cell']:<12} {row['samples']:>12,} "
              f"{row['compounds']:>10,} {row['genes']:>8,} {row['up']:>8,} {row['down']:>8,}")

    # ==================== 分布均匀性分析 ====================
    print("\n" + "=" * 100)
    print("4. 分布均匀性分析")
    print("=" * 100)

    print(f"\n{'细胞系':<12} {'基因CV':>10} {'化合物CV':>12} {'配置':>15}")
    print("-" * 100)

    for config_name, df in [('推荐', rec_df), ('激进', agg_df)]:
        top5 = df.nlargest(5, 'samples')
        for _, row in top5.iterrows():
            gene_cv = row['gene_std'] / row['gene_mean']
            compound_cv = row['compound_std'] / row['compound_mean']
            print(f"{row['cell']:<12} {gene_cv:>10.3f} {compound_cv:>12.3f} {config_name:<15}")

    # ==================== 训练时间估算 ====================
    print("\n" + "=" * 100)
    print("5. 训练时间估算 (batch_size=128, 50 epochs)")
    print("=" * 100)

    print(f"\n假设: 每个batch训练时间 = 0.1秒")

    for name, df in [('推荐配置', rec_df), ('激进配置', agg_df)]:
        print(f"\n{name}:")
        for _, row in df.nlargest(5, 'samples').iterrows():
            samples = row['samples']
            batches = samples // 128
            time_per_epoch = batches * 0.1 / 60  # 分钟
            total_time = time_per_epoch * 50 / 60  # 小时
            print(f"  {row['cell']:<12}: {samples:>8,} 样本 → {time_per_epoch:>5.1f} min/epoch → {total_time:>5.1f} 小时/50ep")

    # ==================== 对比分析 ====================
    print("\n" + "=" * 100)
    print("6. 两种配置对比")
    print("=" * 100)

    merged = pd.merge(
        rec_df[['cell', 'samples']].rename(columns={'samples': 'rec_samples'}),
        agg_df[['cell', 'samples']].rename(columns={'samples': 'agg_samples'}),
        on='cell'
    )
    merged['growth'] = merged['agg_samples'] / merged['rec_samples']
    merged = merged.sort_values('rec_samples', ascending=False)

    print(f"\n{'细胞系':<12} {'推荐配置':>12} {'激进配置':>12} {'增长倍数':>10}")
    print("-" * 60)

    for _, row in merged.iterrows():
        print(f"{row['cell']:<12} {row['rec_samples']:>12,} {row['agg_samples']:>12,} {row['growth']:>9.2f}x")

    print(f"\n平均增长倍数: {merged['growth'].mean():.2f}x")

    # ==================== 磁盘占用 ====================
    print("\n" + "=" * 100)
    print("7. 磁盘占用估算")
    print("=" * 100)

    import subprocess
    for config in ['recommended', 'aggressive']:
        result = subprocess.run(
            ['du', '-sh', f'outputs/datasets_classification_test_{config}'],
            capture_output=True,
            text=True
        )
        size = result.stdout.split()[0]
        print(f"  {config.capitalize()}: {size}")

    # ==================== 保存详细报告 ====================
    print("\n" + "=" * 100)
    print("8. 保存详细报告")
    print("=" * 100)

    report = {
        'recommended': {
            'total_samples': int(rec_df['samples'].sum()),
            'mean_samples': float(rec_df['samples'].mean()),
            'median_samples': float(rec_df['samples'].median()),
            'min_samples': int(rec_df['samples'].min()),
            'max_samples': int(rec_df['samples'].max()),
            'cells': rec_df.to_dict('records')
        },
        'aggressive': {
            'total_samples': int(agg_df['samples'].sum()),
            'mean_samples': float(agg_df['samples'].mean()),
            'median_samples': float(agg_df['samples'].median()),
            'min_samples': int(agg_df['samples'].min()),
            'max_samples': int(agg_df['samples'].max()),
            'cells': agg_df.to_dict('records')
        }
    }

    report_file = Path('outputs/dataset_analysis_report.json')
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 详细报告已保存到: {report_file}")

    print("\n" + "=" * 100)
    print("分析完成！")
    print("=" * 100)

if __name__ == "__main__":
    main()
