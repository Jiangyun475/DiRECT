#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验二：细胞异质性量化 - 结果分析模块
=====================================

功能：
1. 可视化Gap分布
2. 分析组织类型对Gap的影响
3. 分析癌症vs正常细胞的差异
4. 生成论文所需的图表

分析维度：
1. 所有细胞系对的平均Gap
2. 同组织 vs 跨组织
3. 癌症 vs 正常
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class CrossCellAnalyzer:
    """Cross-Cell结果分析器"""
    
    def __init__(self, results_path: Path, cell_meta_path: Path = None):
        """
        Args:
            results_path: 结果CSV文件路径
            cell_meta_path: 细胞系元信息文件（可选）
        """
        self.results = pd.read_csv(results_path)
        
        # 加载细胞系元信息
        self.cell_meta = self._load_cell_meta(cell_meta_path)
        
        # 添加元信息列
        self._enrich_results()
        
    def _load_cell_meta(self, path: Path = None) -> Dict:
        """加载细胞系元信息"""
        default_meta = {
            # 癌症细胞系
            'MCF7': {'tissue': 'breast', 'is_cancer': True},
            'A549': {'tissue': 'lung', 'is_cancer': True},
            'HT29': {'tissue': 'colon', 'is_cancer': True},
            'PC3': {'tissue': 'prostate', 'is_cancer': True},
            'VCAP': {'tissue': 'prostate', 'is_cancer': True},
            'A375': {'tissue': 'skin', 'is_cancer': True},
            'HEPG2': {'tissue': 'liver', 'is_cancer': True},
            'HA1E': {'tissue': 'kidney', 'is_cancer': True},
            'HCC515': {'tissue': 'lung', 'is_cancer': True},
            'HELA': {'tissue': 'cervix', 'is_cancer': True},
            'JURKAT': {'tissue': 'blood', 'is_cancer': True},
            'THP1': {'tissue': 'blood', 'is_cancer': True},
            'T47D': {'tissue': 'breast', 'is_cancer': True},
            'MDAMB231': {'tissue': 'breast', 'is_cancer': True},
            'MDAMB468': {'tissue': 'breast', 'is_cancer': True},
            # 正常细胞系
            'MCF10A': {'tissue': 'breast', 'is_cancer': False},
            'HUVEC': {'tissue': 'blood_vessel', 'is_cancer': False},
            'PHH': {'tissue': 'liver', 'is_cancer': False},
            'NEU': {'tissue': 'brain', 'is_cancer': False},
            'NPC': {'tissue': 'brain', 'is_cancer': False},
            'ASC': {'tissue': 'adipose', 'is_cancer': False},
            'HEK293': {'tissue': 'kidney', 'is_cancer': False},
            'SKB': {'tissue': 'muscle', 'is_cancer': False},
        }
        
        if path and Path(path).exists():
            with open(path, 'r') as f:
                loaded = json.load(f)
                default_meta.update(loaded)
        
        return default_meta
    
    def _enrich_results(self):
        """添加元信息列"""
        # 组织信息
        self.results['tissue_a'] = self.results['cell_a'].map(
            lambda x: self.cell_meta.get(x, {}).get('tissue', 'unknown'))
        self.results['tissue_b'] = self.results['cell_b'].map(
            lambda x: self.cell_meta.get(x, {}).get('tissue', 'unknown'))
        
        # 癌症状态
        self.results['is_cancer_a'] = self.results['cell_a'].map(
            lambda x: self.cell_meta.get(x, {}).get('is_cancer', True))
        self.results['is_cancer_b'] = self.results['cell_b'].map(
            lambda x: self.cell_meta.get(x, {}).get('is_cancer', True))
        
        # 派生特征
        self.results['same_tissue'] = self.results['tissue_a'] == self.results['tissue_b']
        
        # pair类型
        def get_pair_type(row):
            if row['is_cancer_a'] and row['is_cancer_b']:
                return 'Cancer-Cancer'
            elif not row['is_cancer_a'] and not row['is_cancer_b']:
                return 'Normal-Normal'
            else:
                return 'Cancer-Normal'
        
        self.results['pair_type'] = self.results.apply(get_pair_type, axis=1)
    
    def overall_summary(self) -> Dict:
        """总体统计"""
        # 按pair聚合（取fold平均）
        pair_stats = self.results.groupby(['cell_a', 'cell_b']).agg({
            'same_cell_auroc': 'mean',
            'cross_cell_auroc': 'mean',
            'gap_auroc': 'mean'
        }).reset_index()
        
        return {
            'n_pairs': len(pair_stats),
            'n_folds_total': len(self.results),
            'same_cell_auroc': {
                'mean': pair_stats['same_cell_auroc'].mean(),
                'std': pair_stats['same_cell_auroc'].std(),
                'min': pair_stats['same_cell_auroc'].min(),
                'max': pair_stats['same_cell_auroc'].max()
            },
            'cross_cell_auroc': {
                'mean': pair_stats['cross_cell_auroc'].mean(),
                'std': pair_stats['cross_cell_auroc'].std(),
                'min': pair_stats['cross_cell_auroc'].min(),
                'max': pair_stats['cross_cell_auroc'].max()
            },
            'gap_auroc': {
                'mean': pair_stats['gap_auroc'].mean(),
                'std': pair_stats['gap_auroc'].std(),
                'min': pair_stats['gap_auroc'].min(),
                'max': pair_stats['gap_auroc'].max()
            }
        }
    
    def tissue_analysis(self) -> pd.DataFrame:
        """组织类型分析"""
        # 同组织 vs 跨组织
        tissue_stats = self.results.groupby('same_tissue').agg({
            'same_cell_auroc': ['mean', 'std'],
            'cross_cell_auroc': ['mean', 'std'],
            'gap_auroc': ['mean', 'std', 'count']
        }).round(4)
        
        tissue_stats.index = ['Cross-tissue', 'Same-tissue']
        
        return tissue_stats
    
    def cancer_analysis(self) -> pd.DataFrame:
        """癌症vs正常分析"""
        cancer_stats = self.results.groupby('pair_type').agg({
            'same_cell_auroc': ['mean', 'std'],
            'cross_cell_auroc': ['mean', 'std'],
            'gap_auroc': ['mean', 'std', 'count']
        }).round(4)
        
        return cancer_stats
    
    def statistical_tests(self) -> Dict:
        """统计检验"""
        results = {}
        
        # 同组织 vs 跨组织 Gap差异检验
        same_tissue_gaps = self.results[self.results['same_tissue']]['gap_auroc']
        diff_tissue_gaps = self.results[~self.results['same_tissue']]['gap_auroc']
        
        if len(same_tissue_gaps) > 0 and len(diff_tissue_gaps) > 0:
            t_stat, p_value = stats.ttest_ind(same_tissue_gaps, diff_tissue_gaps)
            results['tissue_comparison'] = {
                'same_tissue_gap_mean': same_tissue_gaps.mean(),
                'diff_tissue_gap_mean': diff_tissue_gaps.mean(),
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        # Cancer-Cancer vs Cancer-Normal Gap差异检验
        cc_gaps = self.results[self.results['pair_type'] == 'Cancer-Cancer']['gap_auroc']
        cn_gaps = self.results[self.results['pair_type'] == 'Cancer-Normal']['gap_auroc']
        
        if len(cc_gaps) > 0 and len(cn_gaps) > 0:
            t_stat, p_value = stats.ttest_ind(cc_gaps, cn_gaps)
            results['cancer_comparison'] = {
                'cancer_cancer_gap_mean': cc_gaps.mean(),
                'cancer_normal_gap_mean': cn_gaps.mean(),
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        return results
    
    def per_pair_ranking(self) -> pd.DataFrame:
        """按Gap排序的细胞系对"""
        pair_stats = self.results.groupby(['cell_a', 'cell_b', 'same_tissue', 'pair_type']).agg({
            'same_cell_auroc': 'mean',
            'cross_cell_auroc': 'mean',
            'gap_auroc': ['mean', 'std']
        }).reset_index()
        
        pair_stats.columns = ['cell_a', 'cell_b', 'same_tissue', 'pair_type',
                             'same_cell_auc', 'cross_cell_auc', 'gap_mean', 'gap_std']
        
        return pair_stats.sort_values('gap_mean', ascending=False)


class CrossCellVisualizer:
    """Cross-Cell结果可视化"""
    
    def __init__(self, analyzer: CrossCellAnalyzer, output_dir: Path):
        self.analyzer = analyzer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置样式
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = {
            'same_cell': '#2ecc71',
            'cross_cell': '#e74c3c',
            'same_tissue': '#3498db',
            'diff_tissue': '#9b59b6',
            'cancer_cancer': '#e74c3c',
            'cancer_normal': '#f39c12',
            'normal_normal': '#2ecc71'
        }
    
    def plot_gap_distribution(self) -> Path:
        """绘制Gap分布图"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        df = self.analyzer.results
        
        # 1. Gap直方图
        ax1 = axes[0]
        ax1.hist(df['gap_auroc'], bins=20, color='steelblue', edgecolor='white', alpha=0.7)
        ax1.axvline(df['gap_auroc'].mean(), color='red', linestyle='--', 
                   label=f"Mean: {df['gap_auroc'].mean():.3f}")
        ax1.set_xlabel('Gap (Same-cell AUC - Cross-cell AUC)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Distribution of Cross-Cell Gap')
        ax1.legend()
        
        # 2. Same-cell vs Cross-cell散点图
        ax2 = axes[1]
        ax2.scatter(df['same_cell_auroc'], df['cross_cell_auroc'], 
                   alpha=0.6, c='steelblue', edgecolors='white')
        
        # 添加对角线
        lims = [0.5, 1.0]
        ax2.plot(lims, lims, 'k--', alpha=0.5, label='y=x')
        ax2.set_xlim(lims)
        ax2.set_ylim(lims)
        ax2.set_xlabel('Same-cell AUC')
        ax2.set_ylabel('Cross-cell AUC')
        ax2.set_title('Same-cell vs Cross-cell Performance')
        ax2.legend()
        
        # 3. 箱线图：按pair_type
        ax3 = axes[2]
        pair_types = df['pair_type'].unique()
        gap_by_type = [df[df['pair_type'] == pt]['gap_auroc'] for pt in pair_types]
        
        bp = ax3.boxplot(gap_by_type, labels=pair_types, patch_artist=True)
        colors = ['#e74c3c', '#f39c12', '#2ecc71']
        for patch, color in zip(bp['boxes'], colors[:len(pair_types)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax3.set_ylabel('Gap (AUC)')
        ax3.set_title('Gap by Cell Pair Type')
        ax3.axhline(0, color='gray', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        save_path = self.output_dir / 'gap_distribution.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_tissue_comparison(self) -> Path:
        """绘制组织类型对比图"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        df = self.analyzer.results
        
        # 1. 同组织 vs 跨组织
        ax1 = axes[0]
        same = df[df['same_tissue']]
        diff = df[~df['same_tissue']]
        
        data = [same['gap_auroc'], diff['gap_auroc']]
        bp = ax1.boxplot(data, labels=['Same Tissue', 'Cross Tissue'], patch_artist=True)
        bp['boxes'][0].set_facecolor(self.colors['same_tissue'])
        bp['boxes'][1].set_facecolor(self.colors['diff_tissue'])
        for box in bp['boxes']:
            box.set_alpha(0.7)
        
        ax1.set_ylabel('Gap (AUC)')
        ax1.set_title('Gap: Same vs Cross Tissue')
        ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
        
        # 添加统计检验结果
        if len(same) > 0 and len(diff) > 0:
            t_stat, p_val = stats.ttest_ind(same['gap_auroc'], diff['gap_auroc'])
            sig = '*' if p_val < 0.05 else 'ns'
            ax1.text(0.5, 0.95, f'p={p_val:.3f} ({sig})', 
                    transform=ax1.transAxes, ha='center', fontsize=10)
        
        # 2. 按组织类型的Gap
        ax2 = axes[1]
        
        # 创建tissue pair
        df['tissue_pair'] = df.apply(
            lambda r: f"{r['tissue_a']}-{r['tissue_b']}" if r['tissue_a'] <= r['tissue_b'] 
                     else f"{r['tissue_b']}-{r['tissue_a']}", axis=1)
        
        tissue_gaps = df.groupby('tissue_pair')['gap_auroc'].mean().sort_values(ascending=False)
        
        if len(tissue_gaps) > 0:
            top_n = min(15, len(tissue_gaps))
            tissue_gaps = tissue_gaps.head(top_n)
            
            colors = [self.colors['same_tissue'] if '-' not in tp or tp.split('-')[0] == tp.split('-')[1] 
                     else self.colors['diff_tissue'] for tp in tissue_gaps.index]
            
            ax2.barh(range(len(tissue_gaps)), tissue_gaps.values, color=colors, alpha=0.7)
            ax2.set_yticks(range(len(tissue_gaps)))
            ax2.set_yticklabels(tissue_gaps.index)
            ax2.set_xlabel('Mean Gap (AUC)')
            ax2.set_title(f'Gap by Tissue Pair (Top {top_n})')
            ax2.axvline(0, color='gray', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        save_path = self.output_dir / 'tissue_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_heatmap(self) -> Path:
        """绘制细胞系对Gap热力图"""
        df = self.analyzer.results
        
        # 计算每对的平均Gap
        pair_stats = df.groupby(['cell_a', 'cell_b'])['gap_auroc'].mean().reset_index()
        
        # 获取所有细胞系
        all_cells = sorted(set(pair_stats['cell_a'].unique()) | set(pair_stats['cell_b'].unique()))
        
        # 创建矩阵
        n = len(all_cells)
        gap_matrix = np.full((n, n), np.nan)
        cell_to_idx = {c: i for i, c in enumerate(all_cells)}
        
        for _, row in pair_stats.iterrows():
            i = cell_to_idx[row['cell_a']]
            j = cell_to_idx[row['cell_b']]
            gap_matrix[i, j] = row['gap_auroc']
            gap_matrix[j, i] = row['gap_auroc']  # 对称
        
        # 绘制热力图
        fig, ax = plt.subplots(figsize=(12, 10))
        
        mask = np.isnan(gap_matrix)
        sns.heatmap(gap_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='RdYlGn_r', center=0, 
                   xticklabels=all_cells, yticklabels=all_cells,
                   ax=ax, cbar_kws={'label': 'Gap (AUC)'})
        
        ax.set_title('Cross-Cell Gap Matrix\n(Train on row cell, Test on column cell)')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        save_path = self.output_dir / 'gap_heatmap.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_auc_comparison(self) -> Path:
        """绘制AUC对比图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        df = self.analyzer.results
        pair_stats = df.groupby(['cell_a', 'cell_b']).agg({
            'same_cell_auroc': 'mean',
            'cross_cell_auroc': 'mean'
        }).reset_index()
        
        # 创建pair名称
        pair_stats['pair_name'] = pair_stats['cell_a'] + ' → ' + pair_stats['cell_b']
        pair_stats = pair_stats.sort_values('same_cell_auroc', ascending=True)
        
        # 限制显示数量
        if len(pair_stats) > 20:
            pair_stats = pair_stats.head(20)
        
        y_pos = np.arange(len(pair_stats))
        width = 0.35
        
        bars1 = ax.barh(y_pos - width/2, pair_stats['same_cell_auroc'], width, 
                       label='Same-cell', color=self.colors['same_cell'], alpha=0.8)
        bars2 = ax.barh(y_pos + width/2, pair_stats['cross_cell_auroc'], width,
                       label='Cross-cell', color=self.colors['cross_cell'], alpha=0.8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(pair_stats['pair_name'])
        ax.set_xlabel('AUC')
        ax.set_title('Same-cell vs Cross-cell AUC Comparison')
        ax.legend()
        ax.set_xlim(0.5, 1.0)
        
        plt.tight_layout()
        save_path = self.output_dir / 'auc_comparison.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def generate_all_figures(self) -> Dict[str, Path]:
        """生成所有图表"""
        figures = {}
        
        print("Generating figures...")
        
        figures['gap_distribution'] = self.plot_gap_distribution()
        print(f"  ✓ Gap distribution: {figures['gap_distribution']}")
        
        figures['tissue_comparison'] = self.plot_tissue_comparison()
        print(f"  ✓ Tissue comparison: {figures['tissue_comparison']}")
        
        figures['gap_heatmap'] = self.plot_heatmap()
        print(f"  ✓ Gap heatmap: {figures['gap_heatmap']}")
        
        figures['auc_comparison'] = self.plot_auc_comparison()
        print(f"  ✓ AUC comparison: {figures['auc_comparison']}")
        
        return figures


def generate_report(results_path: Path, output_dir: Path):
    """生成完整分析报告"""
    print("="*70)
    print("Cross-Cell Experiment Analysis Report")
    print("="*70)
    
    # 创建分析器
    analyzer = CrossCellAnalyzer(results_path)
    
    # 总体统计
    print("\n[1] Overall Summary")
    print("-"*50)
    summary = analyzer.overall_summary()
    print(f"Total pairs: {summary['n_pairs']}")
    print(f"Total folds: {summary['n_folds_total']}")
    print(f"\nSame-cell AUC:  {summary['same_cell_auroc']['mean']:.4f} "
          f"± {summary['same_cell_auroc']['std']:.4f}")
    print(f"Cross-cell AUC: {summary['cross_cell_auroc']['mean']:.4f} "
          f"± {summary['cross_cell_auroc']['std']:.4f}")
    print(f"Gap:            {summary['gap_auroc']['mean']:.4f} "
          f"± {summary['gap_auroc']['std']:.4f}")
    
    # 组织分析
    print("\n[2] Tissue Analysis")
    print("-"*50)
    tissue_stats = analyzer.tissue_analysis()
    print(tissue_stats)
    
    # 癌症分析
    print("\n[3] Cancer Analysis")
    print("-"*50)
    cancer_stats = analyzer.cancer_analysis()
    print(cancer_stats)
    
    # 统计检验
    print("\n[4] Statistical Tests")
    print("-"*50)
    tests = analyzer.statistical_tests()
    for test_name, result in tests.items():
        print(f"\n{test_name}:")
        for k, v in result.items():
            print(f"  {k}: {v}")
    
    # 排名
    print("\n[5] Pair Ranking (by Gap)")
    print("-"*50)
    ranking = analyzer.per_pair_ranking()
    print(ranking.head(10).to_string())
    
    # 生成可视化
    print("\n[6] Generating Visualizations")
    print("-"*50)
    visualizer = CrossCellVisualizer(analyzer, output_dir / 'figures')
    figures = visualizer.generate_all_figures()
    
    # 保存报告
    report = {
        'summary': summary,
        'tissue_analysis': tissue_stats.to_dict(),
        'cancer_analysis': cancer_stats.to_dict(),
        'statistical_tests': tests,
        'figures': {k: str(v) for k, v in figures.items()}
    }
    
    with open(output_dir / 'analysis_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n✅ Report saved to: {output_dir}")
    
    return report


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze Cross-Cell experiment results')
    parser.add_argument('--results', type=str, required=True,
                        help='Path to results CSV file')
    parser.add_argument('--output-dir', type=str, default='analysis',
                        help='Output directory')
    args = parser.parse_args()
    
    generate_report(Path(args.results), Path(args.output_dir))


if __name__ == "__main__":
    main()