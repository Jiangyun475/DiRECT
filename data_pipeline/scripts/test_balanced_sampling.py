#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试双层平衡采样的不同配置
以MCF7为例，测试不同参数的效果
"""

import sys
from pathlib import Path
import json
import subprocess

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def run_test(config_name, max_gene, max_compound):
    """运行测试配置"""

    print(f"\n{'='*80}")
    print(f"测试配置: {config_name}")
    print(f"{'='*80}")
    print(f"  max_per_gene: {max_gene}")
    print(f"  max_per_compound: {max_compound}")

    cmd = [
        "python", "scripts/03d_build_classification_dataset_double_balanced.py",
        "--cells", "MCF7",
        "--max-per-gene", str(max_gene),
        "--max-per-compound", str(max_compound),
        "--max-total-samples", "600000",
        "--seed", "42"
    ]

    print(f"\n执行命令:")
    print(f"  {' '.join(cmd)}")

    # 运行命令
    result = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"\n❌ 错误:")
        print(result.stderr)
        return None

    # 读取结果
    output_file = project_root / "outputs/datasets_classification_double_balanced/MCF7/sampling_info.json"

    if not output_file.exists():
        print(f"\n❌ 未找到输出文件: {output_file}")
        return None

    with open(output_file, 'r') as f:
        stats = json.load(f)

    print(f"\n✅ 完成!")
    print(f"  最终样本数: {stats['final_samples']:,}")
    print(f"  化合物数: {stats['n_compounds']:,}")
    print(f"  基因数: {stats['n_genes']:,}")
    print(f"  上调: {stats['n_up']:,}")
    print(f"  下调: {stats['n_down']:,}")
    print(f"  数据利用率: {stats['final_samples']/stats['significant_samples']*100:.1f}%")

    # 打印基因和化合物的分布统计
    gene_mean = stats['gene_stats']['mean']
    gene_std = stats['gene_stats']['std']
    compound_mean = stats['compound_stats']['mean']
    compound_std = stats['compound_stats']['std']

    gene_cv = gene_std / gene_mean if gene_mean > 0 else 0
    compound_cv = compound_std / compound_mean if compound_mean > 0 else 0

    print(f"\n  分布均匀性:")
    print(f"    基因样本: 均值={gene_mean:.1f}, 标准差={gene_std:.1f}, CV={gene_cv:.2f}")
    print(f"    化合物样本: 均值={compound_mean:.1f}, 标准差={compound_std:.1f}, CV={compound_cv:.2f}")

    return stats


def main():
    print("="*80)
    print("MCF7 细胞系 - 双层平衡采样配置测试")
    print("="*80)

    # 读取当前配置作为基准
    baseline_file = project_root / "outputs/datasets_classification_double_balanced/MCF7/sampling_info.json"

    if baseline_file.exists():
        with open(baseline_file, 'r') as f:
            baseline = json.load(f)
        print(f"\n📊 当前基准配置:")
        print(f"  样本数: {baseline['final_samples']:,}")
        print(f"  化合物: {baseline['n_compounds']:,}")
        print(f"  基因: {baseline['n_genes']:,}")
    else:
        print(f"\n⚠️ 未找到基准数据")
        baseline = None

    # 测试配置
    test_configs = [
        ("保守配置", 200, 50),
        ("推荐配置", 300, 80),
        ("激进配置", 500, 150),
    ]

    results = {}

    for config_name, max_gene, max_compound in test_configs:
        stats = run_test(config_name, max_gene, max_compound)
        if stats:
            results[config_name] = stats

    # 总结对比
    print(f"\n{'='*80}")
    print("测试结果对比")
    print(f"{'='*80}")

    if baseline:
        print(f"\n{'配置':<12} {'基因上限':>10} {'化合物上限':>12} {'最终样本':>12} {'化合物数':>10} {'利用率':>10} {'基因CV':>10}")
        print("-" * 100)

        print(f"{'当前基准':<12} {100:>10} {20:>12} {baseline['final_samples']:>12,} "
              f"{baseline['n_compounds']:>10,} {baseline['final_samples']/baseline['significant_samples']*100:>9.1f}% "
              f"{baseline['gene_stats']['std']/baseline['gene_stats']['mean']:>9.2f}")

        for config_name in ["保守配置", "推荐配置", "激进配置"]:
            if config_name in results:
                stats = results[config_name]
                gene_cv = stats['gene_stats']['std'] / stats['gene_stats']['mean']
                print(f"{config_name:<12} {stats['max_per_gene']:>10} {stats['max_per_compound']:>12} "
                      f"{stats['final_samples']:>12,} {stats['n_compounds']:>10,} "
                      f"{stats['final_samples']/stats['significant_samples']*100:>9.1f}% {gene_cv:>9.2f}")

    print(f"\n{'='*80}")
    print("💡 建议:")
    print(f"{'='*80}")
    print(f"根据测试结果，选择:")
    print(f"  - 如果追求训练速度: 保守配置")
    print(f"  - 如果追求平衡: 推荐配置 (推荐)")
    print(f"  - 如果追求性能: 激进配置")
    print(f"\n确定配置后，可以运行:")
    print(f"  python scripts/03d_build_classification_dataset_double_balanced.py \\")
    print(f"    --max-per-gene <值> --max-per-compound <值>")


if __name__ == "__main__":
    main()
