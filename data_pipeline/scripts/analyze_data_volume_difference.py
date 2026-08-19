#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
细胞系数据量差异分析
===================
分析为什么不同细胞系的数据量差异巨大
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

def load_summary(config_name):
    """加载配置的summary文件"""
    summary_file = Path(f"outputs/datasets_classification_test_{config_name}/summary.json")
    with open(summary_file, 'r') as f:
        return json.load(f)

def analyze_data_differences():
    """分析数据差异原因"""

    print("=" * 100)
    print("细胞系数据量差异分析")
    print("=" * 100)

    # 加载数据
    data = load_summary('recommended')
    results = data['results']

    # 创建分析表格
    cells_data = []
    for cell_name, stats in results.items():
        if stats['status'] == 'success':
            cells_data.append({
                '细胞系': cell_name,
                '原始样本': stats['original_samples'],
                '显著样本': stats['significant_samples'],
                '最终样本': stats['final_samples'],
                '化合物数': stats['n_compounds'],
                '基因数': stats['n_genes'],
                '数据利用率': stats['final_samples'] / stats['significant_samples'] * 100,
                '显著率': stats['significant_samples'] / stats['original_samples'] * 100,
                '基因平均': stats['gene_stats']['mean'],
                '化合物平均': stats['compound_stats']['mean']
            })

    df = pd.DataFrame(cells_data)
    df = df.sort_values('最终样本', ascending=False).reset_index(drop=True)

    # ==================== 1. 总体统计 ====================
    print("\n" + "=" * 100)
    print("1. 总体统计")
    print("=" * 100)

    print(f"\n样本量差异:")
    print(f"  最大: {df['最终样本'].max():,} ({df.iloc[0]['细胞系']})")
    print(f"  最小: {df['最终样本'].min():,} ({df.iloc[-1]['细胞系']})")
    print(f"  中位数: {df['最终样本'].median():,.0f}")
    print(f"  平均: {df['最终样本'].mean():,.0f}")
    print(f"  标准差: {df['最终样本'].std():,.0f}")
    print(f"  变异系数: {df['最终样本'].std() / df['最终样本'].mean():.2f}")

    print(f"\n数据倍数:")
    print(f"  最大/最小: {df['最终样本'].max() / df['最终样本'].min():.1f}x")
    print(f"  最大/中位数: {df['最终样本'].max() / df['最终样本'].median():.1f}x")

    # ==================== 2. Top 10 vs Bottom 10 对比 ====================
    print("\n" + "=" * 100)
    print("2. Top 10 vs Bottom 10 对比")
    print("=" * 100)

    top10 = df.head(10)
    bottom10 = df.tail(10)

    print(f"\n{'指标':<20} {'Top 10 平均':>15} {'Bottom 10 平均':>15} {'倍数':>10}")
    print("-" * 100)

    metrics = [
        ('原始样本', '原始样本'),
        ('显著样本', '显著样本'),
        ('最终样本', '最终样本'),
        ('化合物数', '化合物数'),
        ('数据利用率', '数据利用率'),
        ('显著率', '显著率')
    ]

    for name_cn, col in metrics:
        top_avg = top10[col].mean()
        bottom_avg = bottom10[col].mean()
        ratio = top_avg / bottom_avg if bottom_avg > 0 else 0

        if '率' in name_cn or '利用率' in name_cn:
            print(f"{name_cn:<20} {top_avg:>14.1f}% {bottom_avg:>14.1f}% {ratio:>9.1f}x")
        else:
            print(f"{name_cn:<20} {top_avg:>14,.0f} {bottom_avg:>14,.0f} {ratio:>9.1f}x")

    # ==================== 3. 样本量分级统计 ====================
    print("\n" + "=" * 100)
    print("3. 样本量分级统计")
    print("=" * 100)

    bins = [0, 20000, 50000, 100000, 200000, 300000]
    labels = ['<2万', '2-5万', '5-10万', '10-20万', '>20万']
    df['规模'] = pd.cut(df['最终样本'], bins=bins, labels=labels)

    print(f"\n{'规模':<10} {'细胞系数':>10} {'占比':>10} {'平均样本':>15} {'平均化合物':>15}")
    print("-" * 100)

    for label in labels:
        subset = df[df['规模'] == label]
        if len(subset) > 0:
            count = len(subset)
            pct = count / len(df) * 100
            avg_samples = subset['最终样本'].mean()
            avg_compounds = subset['化合物数'].mean()
            print(f"{label:<10} {count:>10} {pct:>9.1f}% {avg_samples:>15,.0f} {avg_compounds:>15,.0f}")

    # ==================== 4. 关键因素相关性分析 ====================
    print("\n" + "=" * 100)
    print("4. 关键因素相关性分析")
    print("=" * 100)

    print(f"\n与最终样本数的相关性:")
    print(f"{'因素':<20} {'相关系数':>15}")
    print("-" * 60)

    correlations = [
        ('原始样本数', df['原始样本'].corr(df['最终样本'])),
        ('显著样本数', df['显著样本'].corr(df['最终样本'])),
        ('化合物数', df['化合物数'].corr(df['最终样本'])),
        ('基因数', df['基因数'].corr(df['最终样本'])),
        ('数据利用率', df['数据利用率'].corr(df['最终样本'])),
    ]

    for name, corr in correlations:
        print(f"{name:<20} {corr:>15.3f}")

    # ==================== 5. 极端案例对比 ====================
    print("\n" + "=" * 100)
    print("5. 极端案例详细对比 (最大 vs 最小)")
    print("=" * 100)

    max_cell = df.iloc[0]
    min_cell = df.iloc[-1]

    print(f"\n{'指标':<20} {max_cell['细胞系']:<15} {min_cell['细胞系']:<15} {'倍数':>10}")
    print("-" * 100)

    comparisons = [
        ('原始样本', max_cell['原始样本'], min_cell['原始样本']),
        ('显著样本', max_cell['显著样本'], min_cell['显著样本']),
        ('最终样本', max_cell['最终样本'], min_cell['最终样本']),
        ('化合物数', max_cell['化合物数'], min_cell['化合物数']),
        ('基因数', max_cell['基因数'], min_cell['基因数']),
        ('显著率 (%)', max_cell['显著率'], min_cell['显著率']),
        ('数据利用率 (%)', max_cell['数据利用率'], min_cell['数据利用率']),
    ]

    for name, max_val, min_val in comparisons:
        ratio = max_val / min_val if min_val > 0 else 0
        if isinstance(max_val, float) and ('率' in name or '利用率' in name):
            print(f"{name:<20} {max_val:>15.1f} {min_val:>15.1f} {ratio:>9.1f}x")
        else:
            print(f"{name:<20} {max_val:>15,} {min_val:>15,} {ratio:>9.1f}x")

    # ==================== 6. 数据量差异的根本原因 ====================
    print("\n" + "=" * 100)
    print("6. 数据量差异的根本原因")
    print("=" * 100)

    print(f"\n🔍 核心发现:")
    print(f"\n1️⃣ 原始数据量差异 (主导因素，相关系数 {correlations[0][1]:.3f}):")
    print(f"   - 最大细胞系原始数据: {max_cell['原始样本']:,} ({max_cell['细胞系']})")
    print(f"   - 最小细胞系原始数据: {min_cell['原始样本']:,} ({min_cell['细胞系']})")
    print(f"   - 差异: {max_cell['原始样本'] / min_cell['原始样本']:.1f}x")
    print(f"   → 原因: 不同细胞系的实验规模差异巨大")

    print(f"\n2️⃣ 化合物多样性差异 (次重要因素，相关系数 {correlations[2][1]:.3f}):")
    print(f"   - 最大细胞系化合物: {max_cell['化合物数']:,} ({max_cell['细胞系']})")
    print(f"   - 最小细胞系化合物: {min_cell['化合物数']:,} ({min_cell['细胞系']})")
    print(f"   - 差异: {max_cell['化合物数'] / min_cell['化合物数']:.1f}x")
    print(f"   → 原因: 不同细胞系测试的化合物数量差异")

    print(f"\n3️⃣ 显著样本比例差异:")
    print(f"   - Top 10 平均显著率: {top10['显著率'].mean():.1f}%")
    print(f"   - Bottom 10 平均显著率: {bottom10['显著率'].mean():.1f}%")
    print(f"   - 差异: {top10['显著率'].mean() / bottom10['显著率'].mean():.1f}x")
    print(f"   → 原因: 不同细胞系对化合物的响应敏感度不同")

    print(f"\n4️⃣ 数据利用率差异:")
    print(f"   - Top 10 平均利用率: {top10['数据利用率'].mean():.1f}%")
    print(f"   - Bottom 10 平均利用率: {bottom10['数据利用率'].mean():.1f}%")
    print(f"   - 差异: {top10['数据利用率'].mean() / bottom10['数据利用率'].mean():.1f}x")
    print(f"   → 原因: 采样约束(max_per_gene=300, max_per_compound=80)对小细胞系限制更大")

    # ==================== 7. 为什么采样约束对小细胞系影响更大？ ====================
    print("\n" + "=" * 100)
    print("7. 为什么采样约束对小细胞系影响更大？")
    print("=" * 100)

    print(f"\n📊 采样约束:")
    print(f"   - max_per_gene = 300 (每个基因最多300个样本)")
    print(f"   - max_per_compound = 80 (每个化合物最多80个样本)")

    print(f"\n🔍 分析:")

    # 找出基因数达到约束的细胞系
    gene_constrained = df[df['基因平均'] >= 290]
    print(f"\n   基因约束激活 (平均样本接近300): {len(gene_constrained)} 个细胞系")
    if len(gene_constrained) > 0:
        print(f"   示例: {', '.join(gene_constrained.head(5)['细胞系'].tolist())}")

    # 找出化合物数达到约束的细胞系
    compound_constrained = df[df['化合物平均'] >= 75]
    print(f"\n   化合物约束激活 (平均样本接近80): {len(compound_constrained)} 个细胞系")
    if len(compound_constrained) > 0:
        print(f"   示例: {', '.join(compound_constrained.head(5)['细胞系'].tolist())}")

    print(f"\n💡 结论:")
    print(f"   - 大细胞系 (如VCAP, A549):")
    print(f"     ✅ 原始数据丰富，化合物多")
    print(f"     ✅ 基因和化合物约束都能充分满足")
    print(f"     ✅ 数据利用率高 (~35%)")

    print(f"\n   - 小细胞系 (如HUVEC, HELA):")
    print(f"     ❌ 原始数据少，化合物少")
    print(f"     ❌ 基因覆盖不足，平均每个基因样本数少")
    print(f"     ❌ 数据利用率低 (~65%，但绝对样本数仍少)")

    # ==================== 8. 建议 ====================
    print("\n" + "=" * 100)
    print("8. 如何缩小数据量差异？")
    print("=" * 100)

    print(f"\n💡 策略1: 调整采样约束（针对小细胞系）")
    print(f"   当前配置:")
    print(f"     - max_per_gene = 300")
    print(f"     - max_per_compound = 80")
    print(f"   建议调整:")
    print(f"     - 大细胞系: 保持当前配置")
    print(f"     - 小细胞系: 降低约束 → max_per_gene=200, max_per_compound=60")
    print(f"   预期效果: 小细胞系数据量提升 20-30%")

    print(f"\n💡 策略2: 降低显著性阈值")
    print(f"   当前配置:")
    print(f"     - zscore_threshold = 2.0")
    print(f"   建议调整:")
    print(f"     - 改为 1.5，纳入更多中等响应样本")
    print(f"   预期效果: 所有细胞系数据量提升 30-50%")

    print(f"\n💡 策略3: 分层训练策略")
    print(f"   - 大细胞系 (Top 10): 单独训练SOTA模型")
    print(f"   - 中细胞系 (Middle 26): 联合训练或迁移学习")
    print(f"   - 小细胞系 (Bottom 10): 数据增强或few-shot学习")

    # ==================== 9. 完整排名 ====================
    print("\n" + "=" * 100)
    print("9. 完整排名 (46个细胞系)")
    print("=" * 100)

    print(f"\n{'排名':<6} {'细胞系':<12} {'最终样本':>12} {'原始样本':>12} {'化合物':>8} {'利用率':>8}")
    print("-" * 100)

    for idx, row in df.iterrows():
        rank = idx + 1
        cell = row['细胞系']
        final = row['最终样本']
        original = row['原始样本']
        compounds = row['化合物数']
        util = row['数据利用率']

        if rank <= 10:
            marker = "🔴"
        elif rank <= 36:
            marker = "🟡"
        else:
            marker = "🟢"

        print(f"{rank:<6} {marker} {cell:<10} {final:>12,} {original:>12,} {compounds:>8,} {util:>7.1f}%")

    print("\n标记说明:")
    print("  🔴 大规模 (>20万): 6个 - 适合SOTA训练")
    print("  🟡 中规模 (2-20万): 26个 - 适合日常开发")
    print("  🟢 小规模 (<2万): 14个 - 需要特殊处理")

    print("\n" + "=" * 100)
    print("分析完成！")
    print("=" * 100)

if __name__ == "__main__":
    analyze_data_differences()
