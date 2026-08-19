#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CGI Project Configuration
=========================
全局配置文件
"""

import os
from pathlib import Path

# ============================================================
# 路径配置
# ============================================================

# 原始数据目录
RAW_DATA_DIR = Path(os.environ.get("L1000_RAW_DATA_DIR", "data/raw/lincs2020"))

# 项目输出目录
OUTPUT_DIR = Path("./outputs")
FILTERED_DIR = OUTPUT_DIR / "filtered"
EXPRESSION_DIR = OUTPUT_DIR / "expression"
DATASET_DIR = OUTPUT_DIR / "datasets"
SPLIT_DIR = OUTPUT_DIR / "splits"

# 创建目录
for d in [OUTPUT_DIR, FILTERED_DIR, EXPRESSION_DIR, DATASET_DIR, SPLIT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# 数据文件
# ============================================================

SIGINFO_FILE = RAW_DATA_DIR / "siginfo_beta.txt"
CELLINFO_FILE = RAW_DATA_DIR / "cellinfo_beta.txt"
COMPOUNDINFO_FILE = RAW_DATA_DIR / "compoundinfo_beta.txt"
GENEINFO_FILE = RAW_DATA_DIR / "geneinfo_beta.txt"
EXPRESSION_FILE = RAW_DATA_DIR / "level5_beta_trt_cp_n720216x12328.gctx"

# ============================================================
# 筛选参数
# ============================================================

FILTER_CONFIG = {
    'pert_time': 24,           # 处理时间（小时）
    'exclude_pool': True,       # 排除Pool类型
    'min_samples': 500,         # 最小样本数
    'min_compounds': 500,       # 最小化合物数
}

# ============================================================
# 细胞系列表（筛选后）
# ============================================================

# Tumor细胞系 (39个)
TUMOR_CELLS = [
    'MCF7', 'PC3', 'A549', 'A375', 'HT29', 'MCF10A', 'YAPC', 'HELA',
    'VCAP', 'MDAMB231', 'THP1', 'JURKAT', 'HEPG2', 'HCC515', 'SKB',
    'HEC1A', 'NCIH1573', 'SNU407', 'HEC251', 'OVTOKO', 'JHH5', 'IGR37',
    '22RV1', 'HCC95', 'HEC108', 'T47D', 'SH4', 'GI1', 'MDAMB468', 'CJM',
    'HEC265', 'SKES1', 'A204', 'MELHO', 'CAL29', 'BEN', 'NCIH838',
    'BC3C', 'NCIH2110'
]

# Normal细胞系 (7个)
NORMAL_CELLS = [
    'HA1E', 'HEK293', 'NPC', 'HUVEC', 'ASC', 'NEU', 'PHH'
]

# 全部细胞系 (46个)
ALL_CELLS = TUMOR_CELLS + NORMAL_CELLS

# 核心细胞系 (14个，数据量最大)
CORE_CELLS = [
    'MCF7', 'PC3', 'A549', 'A375', 'HT29',      # Top 5 Tumor
    'HA1E', 'HEK293', 'NPC',                     # Top 3 Normal
    'MCF10A', 'YAPC', 'HELA', 'VCAP',           # 其他大数据量
    'MDAMB231', 'THP1'
]

# 配对组织
PAIRED_TISSUES = {
    'haematopoietic_and_lymphoid_tissue': {
        'tumor': ['THP1', 'JURKAT'],
        'normal': ['PHH']
    },
    'central_nervous_system': {
        'tumor': ['GI1'],
        'normal': ['NPC', 'NEU']
    },
    'soft_tissue': {
        'tumor': ['A204'],
        'normal': ['ASC']
    }
}

# ============================================================
# 数据拆分配置
# ============================================================

SPLIT_CONFIG = {
    # 随机种子
    'random_seed': 42,
    
    # Warm Start 拆分比例
    'warm_start': {
        'train_ratio': 0.8,
        'val_ratio': 0.1,
        'test_ratio': 0.1,
    },
    
    # Chemical Cold 拆分比例
    'chemical_cold': {
        'train_ratio': 0.8,
        'val_ratio': 0.1,
        'test_ratio': 0.1,
    },
    
    # Cross-Cell 配置
    'cross_cell': {
        'min_common_compounds': 100,  # 两个细胞系最少共有化合物数
    },
    
    # K折交叉验证
    'n_folds': 5,
}

# ============================================================
# 标签定义
# ============================================================

LABEL_CONFIG = {
    # Z-score阈值定义显著性
    'zscore_threshold': 2.0,
    
    # 标签类型
    # 'binary': 上调/下调 (|Z| > threshold)
    # 'ternary': 上调/无变化/下调
    # 'regression': 直接预测Z-score
    'label_type': 'binary',
}

# ============================================================
# 特征配置
# ============================================================

FEATURE_CONFIG = {
    # 化学品特征
    'compound_features': ['morgan_fp', 'maccs_fp'],  # 分子指纹类型
    'morgan_radius': 2,
    'morgan_bits': 2048,
    
    # 基因特征
    'gene_features': ['landmark_only'],  # 只用978个landmark基因
    'use_gene_sequence': False,          # 是否使用基因序列
    
    # 是否标准化
    'normalize': True,
}

# ============================================================
# 组织中英文映射
# ============================================================

TISSUE_CN = {
    'haematopoietic_and_lymphoid_tissue': '血液/淋巴',
    'breast': '乳腺',
    'lung': '肺',
    'skin': '皮肤',
    'prostate': '前列腺',
    'endometrium': '子宫内膜',
    'unknown': '未知',
    'soft_tissue': '软组织',
    'central_nervous_system': '中枢神经',
    'urinary_tract': '泌尿道',
    'kidney': '肾',
    'liver': '肝',
    'large_intestine': '结直肠',
    'bone': '骨',
    'cervix': '宫颈',
    'placenta': '胎盘',
    'ovary': '卵巢',
    'autonomic_ganglia': '自主神经节',
    'pancreas': '胰腺',
}

# ============================================================
# 打印配置摘要
# ============================================================

def print_config():
    """打印配置摘要"""
    print("=" * 60)
    print("CGI Project Configuration")
    print("=" * 60)
    print(f"\n[数据路径]")
    print(f"  原始数据: {RAW_DATA_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    
    print(f"\n[筛选条件]")
    for k, v in FILTER_CONFIG.items():
        print(f"  {k}: {v}")
    
    print(f"\n[细胞系]")
    print(f"  Tumor: {len(TUMOR_CELLS)}个")
    print(f"  Normal: {len(NORMAL_CELLS)}个")
    print(f"  核心: {len(CORE_CELLS)}个")
    
    print(f"\n[拆分配置]")
    print(f"  随机种子: {SPLIT_CONFIG['random_seed']}")
    print(f"  K折: {SPLIT_CONFIG['n_folds']}")
    
    print("=" * 60)


if __name__ == "__main__":
    print_config()
