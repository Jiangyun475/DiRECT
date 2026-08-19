#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
特征提取模块
============
将化学品ID和基因ID转换为可训练的特征向量。

特征类型：
1. 化学品特征: SMILES → Morgan指纹 (ECFP)
2. 基因特征: 序列 → k-mer频率 / one-hot编码

使用方法:
    from src.feature_extractor import FeatureExtractor
    
    extractor = FeatureExtractor()
    extractor.load_compound_features()
    extractor.load_gene_features()
    
    # 获取单个样本特征
    features = extractor.get_features(compound_id, gene_id)
    
    # 批量获取
    X, y = extractor.get_batch_features(dataset_df)
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

# 尝试导入RDKit
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("警告: RDKit未安装，化学品特征将不可用")
    print("安装: pip install rdkit")


class CompoundFeatureExtractor:
    """化学品特征提取器"""
    
    def __init__(
        self, 
        compoundinfo_path: Path,
        fingerprint_type: str = 'morgan',
        fingerprint_size: int = 1024,
        fingerprint_radius: int = 2
    ):
        """
        Args:
            compoundinfo_path: compoundinfo文件路径
            fingerprint_type: 指纹类型 ('morgan', 'maccs', 'rdkit')
            fingerprint_size: 指纹维度
            fingerprint_radius: Morgan指纹半径
        """
        self.compoundinfo_path = compoundinfo_path
        self.fingerprint_type = fingerprint_type
        self.fingerprint_size = fingerprint_size
        self.fingerprint_radius = fingerprint_radius
        
        self._compound_to_smiles: Dict[str, str] = {}
        self._fingerprint_cache: Dict[str, np.ndarray] = {}
        
    def load(self):
        """加载化合物信息"""
        logging.info(f"Loading compound info from {self.compoundinfo_path}...")
        
        df = pd.read_csv(self.compoundinfo_path, sep='\t', low_memory=False)
        
        # 查找SMILES列
        smiles_col = None
        for col in ['canonical_smiles', 'smiles', 'SMILES']:
            if col in df.columns:
                smiles_col = col
                break
        
        if smiles_col is None:
            raise ValueError(f"No SMILES column found. Available: {df.columns.tolist()}")
        
        # 查找compound_id列
        id_col = None
        for col in ['pert_id', 'compound_id', 'cmap_name']:
            if col in df.columns:
                id_col = col
                break
        
        if id_col is None:
            raise ValueError(f"No compound ID column found. Available: {df.columns.tolist()}")
        
        # 构建映射
        for _, row in df.iterrows():
            cpd_id = str(row[id_col])
            smiles = row[smiles_col]
            if pd.notna(smiles) and smiles:
                self._compound_to_smiles[cpd_id] = str(smiles)
        
        logging.info(f"  Loaded {len(self._compound_to_smiles)} compounds with SMILES")
        
    def smiles_to_fingerprint(self, smiles: str) -> Optional[np.ndarray]:
        """将SMILES转换为指纹"""
        if not RDKIT_AVAILABLE:
            return None
            
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            if self.fingerprint_type == 'morgan':
                fp = AllChem.GetMorganFingerprintAsBitVect(
                    mol, 
                    self.fingerprint_radius, 
                    nBits=self.fingerprint_size
                )
            elif self.fingerprint_type == 'maccs':
                fp = AllChem.GetMACCSKeysFingerprint(mol)
            else:
                fp = Chem.RDKFingerprint(mol, fpSize=self.fingerprint_size)
            
            return np.array(fp)
            
        except Exception as e:
            logging.debug(f"Fingerprint error for {smiles}: {e}")
            return None
    
    def get_fingerprint(self, compound_id: str) -> Optional[np.ndarray]:
        """获取化合物指纹"""
        # 检查缓存
        if compound_id in self._fingerprint_cache:
            return self._fingerprint_cache[compound_id]
        
        # 获取SMILES
        smiles = self._compound_to_smiles.get(compound_id)
        if smiles is None:
            return None
        
        # 计算指纹
        fp = self.smiles_to_fingerprint(smiles)
        if fp is not None:
            self._fingerprint_cache[compound_id] = fp
        
        return fp
    
    def get_smiles(self, compound_id: str) -> Optional[str]:
        """获取化合物SMILES"""
        return self._compound_to_smiles.get(compound_id)
    
    @property
    def feature_dim(self) -> int:
        """特征维度"""
        if self.fingerprint_type == 'maccs':
            return 167
        return self.fingerprint_size


class GeneFeatureExtractor:
    """基因特征提取器"""
    
    def __init__(
        self,
        gene_sequences_path: Path,
        encoding_type: str = 'kmer',
        kmer_size: int = 3,
        max_seq_length: int = 5000
    ):
        """
        Args:
            gene_sequences_path: 基因序列JSON文件路径
            encoding_type: 编码类型 ('kmer', 'onehot', 'embedding')
            kmer_size: k-mer大小
            max_seq_length: 最大序列长度
        """
        self.gene_sequences_path = gene_sequences_path
        self.encoding_type = encoding_type
        self.kmer_size = kmer_size
        self.max_seq_length = max_seq_length
        
        self._gene_to_sequence: Dict[str, str] = {}
        self._feature_cache: Dict[str, np.ndarray] = {}
        
        # k-mer词表
        self._kmer_vocab: Dict[str, int] = {}
        self._build_kmer_vocab()
        
    def _build_kmer_vocab(self):
        """构建k-mer词表"""
        bases = ['A', 'T', 'G', 'C']
        kmers = ['']
        for _ in range(self.kmer_size):
            new_kmers = []
            for kmer in kmers:
                for base in bases:
                    new_kmers.append(kmer + base)
            kmers = new_kmers
        
        self._kmer_vocab = {kmer: i for i, kmer in enumerate(kmers)}
        
    def load(self):
        """加载基因序列"""
        logging.info(f"Loading gene sequences from {self.gene_sequences_path}...")
        
        if not self.gene_sequences_path.exists():
            logging.warning(f"Gene sequences file not found: {self.gene_sequences_path}")
            logging.warning("Run: python scripts/06_fetch_gene_sequences.py --fetch")
            return
        
        with open(self.gene_sequences_path, 'r') as f:
            self._gene_to_sequence = json.load(f)
        
        logging.info(f"  Loaded {len(self._gene_to_sequence)} gene sequences")
        
    def sequence_to_kmer_freq(self, sequence: str) -> np.ndarray:
        """将序列转换为k-mer频率向量"""
        # 截断序列
        seq = sequence[:self.max_seq_length].upper()
        
        # 统计k-mer频率
        kmer_count = np.zeros(len(self._kmer_vocab), dtype=np.float32)
        
        for i in range(len(seq) - self.kmer_size + 1):
            kmer = seq[i:i + self.kmer_size]
            if kmer in self._kmer_vocab:
                kmer_count[self._kmer_vocab[kmer]] += 1
        
        # 归一化
        total = kmer_count.sum()
        if total > 0:
            kmer_count = kmer_count / total
        
        return kmer_count
    
    def sequence_to_onehot(self, sequence: str) -> np.ndarray:
        """将序列转换为one-hot编码（固定长度）"""
        base_to_idx = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
        
        # 截断或填充到固定长度
        seq = sequence[:self.max_seq_length].upper()
        
        # 编码
        encoding = np.zeros((self.max_seq_length, 4), dtype=np.float32)
        for i, base in enumerate(seq):
            if base in base_to_idx:
                encoding[i, base_to_idx[base]] = 1.0
        
        return encoding.flatten()
    
    def get_features(self, gene_id: str) -> Optional[np.ndarray]:
        """获取基因特征"""
        gene_id = str(gene_id)
        
        # 检查缓存
        if gene_id in self._feature_cache:
            return self._feature_cache[gene_id]
        
        # 获取序列
        sequence = self._gene_to_sequence.get(gene_id)
        if sequence is None:
            return None
        
        # 编码
        if self.encoding_type == 'kmer':
            features = self.sequence_to_kmer_freq(sequence)
        elif self.encoding_type == 'onehot':
            features = self.sequence_to_onehot(sequence)
        else:
            features = self.sequence_to_kmer_freq(sequence)
        
        self._feature_cache[gene_id] = features
        return features
    
    def get_sequence(self, gene_id: str) -> Optional[str]:
        """获取基因序列"""
        return self._gene_to_sequence.get(str(gene_id))
    
    @property
    def feature_dim(self) -> int:
        """特征维度"""
        if self.encoding_type == 'kmer':
            return 4 ** self.kmer_size  # 4^k
        elif self.encoding_type == 'onehot':
            return self.max_seq_length * 4
        return 4 ** self.kmer_size


class FeatureExtractor:
    """综合特征提取器"""
    
    def __init__(
        self,
        compoundinfo_path: Path,
        gene_sequences_path: Path,
        fingerprint_type: str = 'morgan',
        fingerprint_size: int = 1024,
        fingerprint_radius: int = 2,
        gene_encoding: str = 'kmer',
        kmer_size: int = 3
    ):
        """
        Args:
            compoundinfo_path: 化合物信息文件路径
            gene_sequences_path: 基因序列JSON路径
            fingerprint_type: 指纹类型
            fingerprint_size: 指纹维度
            fingerprint_radius: Morgan指纹半径
            gene_encoding: 基因编码类型
            kmer_size: k-mer大小
        """
        self.compound_extractor = CompoundFeatureExtractor(
            compoundinfo_path=compoundinfo_path,
            fingerprint_type=fingerprint_type,
            fingerprint_size=fingerprint_size,
            fingerprint_radius=fingerprint_radius
        )
        
        self.gene_extractor = GeneFeatureExtractor(
            gene_sequences_path=gene_sequences_path,
            encoding_type=gene_encoding,
            kmer_size=kmer_size
        )
        
        self._loaded = False
        
    def load(self):
        """加载所有特征数据"""
        self.compound_extractor.load()
        self.gene_extractor.load()
        self._loaded = True
        
    def get_features(
        self, 
        compound_id: str, 
        gene_id: str
    ) -> Optional[np.ndarray]:
        """
        获取单个样本的特征向量
        
        Args:
            compound_id: 化合物ID
            gene_id: 基因ID
            
        Returns:
            特征向量 [compound_features, gene_features]
        """
        if not self._loaded:
            self.load()
        
        # 获取化合物特征
        compound_features = self.compound_extractor.get_fingerprint(compound_id)
        if compound_features is None:
            return None
        
        # 获取基因特征
        gene_features = self.gene_extractor.get_features(gene_id)
        if gene_features is None:
            return None
        
        # 拼接
        return np.concatenate([compound_features, gene_features])
    
    def get_batch_features(
        self,
        dataset: pd.DataFrame,
        compound_col: str = 'compound_id',
        gene_col: str = 'gene_id',
        label_col: str = 'label',
        show_progress: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        批量获取特征
        
        Args:
            dataset: 数据集DataFrame
            compound_col: 化合物ID列名
            gene_col: 基因ID列名
            label_col: 标签列名
            show_progress: 是否显示进度
            
        Returns:
            X: 特征矩阵 (n_samples, feature_dim)
            y: 标签向量 (n_samples,)
            valid_indices: 有效样本的原始索引
        """
        if not self._loaded:
            self.load()
        
        X_list = []
        y_list = []
        valid_indices = []
        
        iterator = dataset.iterrows()
        if show_progress:
            iterator = tqdm(iterator, total=len(dataset), desc="Extracting features")
        
        for idx, row in iterator:
            compound_id = str(row[compound_col])
            gene_id = str(row[gene_col])
            label = row[label_col]
            
            features = self.get_features(compound_id, gene_id)
            if features is not None:
                X_list.append(features)
                y_list.append(label)
                valid_indices.append(idx)
        
        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        
        logging.info(f"Extracted features: {len(X)}/{len(dataset)} samples "
                    f"({len(X)/len(dataset)*100:.1f}%)")
        
        return X, y, valid_indices
    
    @property
    def feature_dim(self) -> int:
        """总特征维度"""
        return self.compound_extractor.feature_dim + self.gene_extractor.feature_dim
    
    @property
    def compound_feature_dim(self) -> int:
        """化合物特征维度"""
        return self.compound_extractor.feature_dim
    
    @property
    def gene_feature_dim(self) -> int:
        """基因特征维度"""
        return self.gene_extractor.feature_dim


def precompute_all_features(
    compoundinfo_path: Path,
    gene_sequences_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    cells: Optional[List[str]] = None,
    fingerprint_size: int = 1024,
    kmer_size: int = 3
):
    """
    预计算所有细胞系的特征
    
    Args:
        compoundinfo_path: 化合物信息文件
        gene_sequences_path: 基因序列文件
        dataset_dir: 数据集目录
        output_dir: 输出目录
        cells: 要处理的细胞系列表（None=全部）
        fingerprint_size: 指纹维度
        kmer_size: k-mer大小
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化特征提取器
    extractor = FeatureExtractor(
        compoundinfo_path=compoundinfo_path,
        gene_sequences_path=gene_sequences_path,
        fingerprint_size=fingerprint_size,
        kmer_size=kmer_size
    )
    extractor.load()
    
    print(f"\n[Feature Dimensions]")
    print(f"  Compound: {extractor.compound_feature_dim}")
    print(f"  Gene: {extractor.gene_feature_dim}")
    print(f"  Total: {extractor.feature_dim}")
    
    # 确定要处理的细胞系
    if cells is None:
        cells = [d.name for d in dataset_dir.iterdir() 
                if d.is_dir() and (d / 'dataset.csv').exists()]
    
    print(f"\n[Processing {len(cells)} cell lines]")
    
    summary = {}
    
    for cell in cells:
        print(f"\n[{cell}]")
        
        dataset_path = dataset_dir / cell / 'dataset.csv'
        if not dataset_path.exists():
            print(f"  Skipping: dataset not found")
            continue
        
        # 加载数据集
        dataset = pd.read_csv(dataset_path)
        print(f"  Samples: {len(dataset)}")
        
        # 提取特征
        X, y, valid_indices = extractor.get_batch_features(dataset, show_progress=True)
        
        # 保存
        cell_output_dir = output_dir / cell
        cell_output_dir.mkdir(exist_ok=True)
        
        np.save(cell_output_dir / 'X.npy', X)
        np.save(cell_output_dir / 'y.npy', y)
        np.save(cell_output_dir / 'valid_indices.npy', np.array(valid_indices))
        
        # 保存元信息
        meta = {
            'n_samples': len(X),
            'n_original': len(dataset),
            'feature_dim': extractor.feature_dim,
            'compound_dim': extractor.compound_feature_dim,
            'gene_dim': extractor.gene_feature_dim,
            'coverage': len(X) / len(dataset)
        }
        with open(cell_output_dir / 'meta.json', 'w') as f:
            json.dump(meta, f, indent=2)
        
        summary[cell] = meta
        print(f"  Saved: {len(X)} samples ({meta['coverage']*100:.1f}% coverage)")
    
    # 保存汇总
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n[Complete]")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    # 测试代码
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import *
    
    print("Testing FeatureExtractor...")
    
    extractor = FeatureExtractor(
        compoundinfo_path=COMPOUNDINFO_FILE,
        gene_sequences_path=OUTPUT_DIR / 'gene_data' / 'gene_sequences.json'
    )
    
    try:
        extractor.load()
        print(f"Feature dimensions: {extractor.feature_dim}")
        print(f"  Compound: {extractor.compound_feature_dim}")
        print(f"  Gene: {extractor.gene_feature_dim}")
    except Exception as e:
        print(f"Error: {e}")
