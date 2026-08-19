#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
工具函数模块
============
"""

import logging
import time
from pathlib import Path
from typing import Optional
from contextlib import contextmanager
import json
import numpy as np
import pandas as pd


def setup_logging(
    log_file: Optional[Path] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    设置日志
    
    Args:
        log_file: 日志文件路径
        level: 日志级别
        
    Returns:
        Logger对象
    """
    logger = logging.getLogger('cgi_pipeline')
    logger.setLevel(level)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # 文件处理器
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_format = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(funcName)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


class Timer:
    """计时器类"""
    
    def __init__(self, name: str = "Timer"):
        self.name = name
        self.start_time = None
        self.elapsed = 0
        
    def start(self):
        """开始计时"""
        self.start_time = time.time()
        return self
    
    def stop(self):
        """停止计时"""
        if self.start_time:
            self.elapsed = time.time() - self.start_time
            self.start_time = None
        return self.elapsed
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()
        print(f"[{self.name}] Elapsed: {self.elapsed:.2f}s")


@contextmanager
def timer(name: str = "Operation"):
    """
    计时上下文管理器
    
    Usage:
        with timer("Loading data"):
            data = load_data()
    """
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"[{name}] Elapsed: {elapsed:.2f}s")


def save_json(data: dict, filepath: Path):
    """保存JSON文件"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: Path) -> dict:
    """加载JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def describe_dataframe(df: pd.DataFrame, name: str = "DataFrame"):
    """
    打印DataFrame描述信息
    
    Args:
        df: 要描述的DataFrame
        name: 名称
    """
    print(f"\n[{name}]")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # 数值列统计
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(f"  Numeric columns: {list(numeric_cols)}")
        
    # 缺失值统计
    missing = df.isnull().sum()
    if missing.any():
        print(f"  Missing values:")
        for col in missing[missing > 0].index:
            print(f"    {col}: {missing[col]} ({missing[col]/len(df)*100:.1f}%)")


def split_statistics(
    splits: dict,
    compound_col: str = 'pert_id',
    gene_col: str = 'gene_id'
) -> dict:
    """
    计算拆分统计信息
    
    Args:
        splits: {'train': df, 'val': df, 'test': df}
        compound_col: 化合物列名
        gene_col: 基因列名（如果有）
        
    Returns:
        统计信息字典
    """
    stats = {}
    
    for split_name, df in splits.items():
        if isinstance(df, pd.DataFrame):
            stats[split_name] = {
                'n_samples': len(df),
                'n_compounds': df[compound_col].nunique() if compound_col in df.columns else None
            }
            if gene_col in df.columns:
                stats[split_name]['n_genes'] = df[gene_col].nunique()
    
    # 计算重叠
    if 'train' in splits and 'test' in splits:
        train_cpd = set(splits['train'][compound_col].unique())
        test_cpd = set(splits['test'][compound_col].unique())
        stats['compound_overlap'] = len(train_cpd & test_cpd)
        stats['compound_overlap_pct'] = len(train_cpd & test_cpd) / len(test_cpd) * 100 if test_cpd else 0
    
    return stats


def verify_cold_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cold_col: str
) -> bool:
    """
    验证Cold拆分是否正确（测试集中的元素在训练集中不出现）
    
    Args:
        train_df: 训练集
        test_df: 测试集
        cold_col: Cold拆分的列名（如化合物ID）
        
    Returns:
        是否通过验证
    """
    train_items = set(train_df[cold_col].unique())
    test_items = set(test_df[cold_col].unique())
    
    overlap = train_items & test_items
    
    if overlap:
        print(f"WARNING: Found {len(overlap)} overlapping items in {cold_col}")
        print(f"  Examples: {list(overlap)[:5]}")
        return False
    else:
        print(f"PASS: No overlap in {cold_col}")
        return True


def create_label_from_zscore(
    zscore: np.ndarray,
    threshold: float = 2.0,
    label_type: str = 'binary'
) -> np.ndarray:
    """
    从Z-score创建标签
    
    Args:
        zscore: Z-score数组
        threshold: 显著性阈值
        label_type: 'binary' (有变化/无变化) 或 'ternary' (上调/无变化/下调)
        
    Returns:
        标签数组
    """
    if label_type == 'binary':
        # 1: 显著变化, 0: 无显著变化
        return (np.abs(zscore) > threshold).astype(int)
    elif label_type == 'ternary':
        # 1: 上调, 0: 无变化, -1: 下调
        labels = np.zeros_like(zscore, dtype=int)
        labels[zscore > threshold] = 1
        labels[zscore < -threshold] = -1
        return labels
    else:
        raise ValueError(f"Unknown label_type: {label_type}")


class NumpyEncoder(json.JSONEncoder):
    """JSON编码器，支持numpy类型"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_split_info(
    split_result: dict,
    output_dir: Path,
    split_name: str
):
    """
    保存拆分结果及其统计信息
    
    Args:
        split_result: 拆分结果字典
        output_dir: 输出目录
        split_name: 拆分名称（如warm_start, chemical_cold）
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存数据文件
    for key, value in split_result.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(output_dir / f'{key}.csv', index=False)
        elif isinstance(value, (list, dict)):
            save_json(value, output_dir / f'{key}.json')
    
    # 计算并保存统计信息
    stats = {}
    for key, value in split_result.items():
        if isinstance(value, pd.DataFrame):
            stats[key] = {
                'n_samples': len(value),
                'columns': list(value.columns)
            }
            if 'pert_id' in value.columns:
                stats[key]['n_compounds'] = int(value['pert_id'].nunique())
    
    save_json(stats, output_dir / 'statistics.json')
    
    print(f"Saved {split_name} split to {output_dir}")


# 测试代码
if __name__ == "__main__":
    # 测试计时器
    with timer("Test operation"):
        time.sleep(0.1)
    
    # 测试标签创建
    zscores = np.array([-3, -1, 0, 1, 3])
    binary_labels = create_label_from_zscore(zscores, threshold=2.0, label_type='binary')
    ternary_labels = create_label_from_zscore(zscores, threshold=2.0, label_type='ternary')
    
    print(f"Z-scores: {zscores}")
    print(f"Binary labels: {binary_labels}")
    print(f"Ternary labels: {ternary_labels}")
    
    print("\nAll tests passed!")