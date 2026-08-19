#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据加载模块 (修复版)
====================
加载L1000 LINCS 2020原始数据

修复：
- 正确处理.gctx文件中的字符串ID
- 签名ID是字符串格式如 'ABY001_A375_XH:BRD-A61304759:0.625:24'
- 基因ID也保持原始格式
"""

import pandas as pd
import numpy as np
import h5py
from pathlib import Path
from typing import Optional, List, Dict, Union, Set
from tqdm import tqdm
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import *


class DataLoader:
    """L1000数据加载器"""
    
    def __init__(self, data_dir: Optional[Path] = None):
        """
        初始化数据加载器
        
        Args:
            data_dir: 数据目录路径，默认使用config中的路径
        """
        self.data_dir = Path(data_dir) if data_dir else RAW_DATA_DIR
        self._siginfo = None
        self._cellinfo = None
        self._compoundinfo = None
        self._geneinfo = None
        
        # 缓存gctx文件的索引信息
        self._gctx_row_ids = None
        self._gctx_col_ids = None
        self._gctx_row_id_to_idx = None
        self._gctx_col_id_to_idx = None
        
    @property
    def siginfo(self) -> pd.DataFrame:
        """懒加载签名信息"""
        if self._siginfo is None:
            self._siginfo = self.load_siginfo()
        return self._siginfo
    
    @property
    def cellinfo(self) -> pd.DataFrame:
        """懒加载细胞系信息"""
        if self._cellinfo is None:
            self._cellinfo = self.load_cellinfo()
        return self._cellinfo
    
    @property
    def compoundinfo(self) -> pd.DataFrame:
        """懒加载化合物信息"""
        if self._compoundinfo is None:
            self._compoundinfo = self.load_compoundinfo()
        return self._compoundinfo
    
    @property
    def geneinfo(self) -> pd.DataFrame:
        """懒加载基因信息"""
        if self._geneinfo is None:
            self._geneinfo = self.load_geneinfo()
        return self._geneinfo
    
    def load_siginfo(self) -> pd.DataFrame:
        """加载签名元信息"""
        print(f"Loading siginfo from {SIGINFO_FILE}...")
        df = pd.read_csv(SIGINFO_FILE, sep="\t", low_memory=False)
        print(f"  Loaded {len(df):,} signatures")
        return df
    
    def load_cellinfo(self) -> pd.DataFrame:
        """加载细胞系信息"""
        print(f"Loading cellinfo from {CELLINFO_FILE}...")
        df = pd.read_csv(CELLINFO_FILE, sep="\t")
        print(f"  Loaded {len(df)} cell lines")
        return df
    
    def load_compoundinfo(self) -> pd.DataFrame:
        """加载化合物信息"""
        print(f"Loading compoundinfo from {COMPOUNDINFO_FILE}...")
        df = pd.read_csv(COMPOUNDINFO_FILE, sep="\t")
        print(f"  Loaded {len(df):,} compounds")
        return df
    
    def load_geneinfo(self) -> pd.DataFrame:
        """加载基因信息"""
        print(f"Loading geneinfo from {GENEINFO_FILE}...")
        df = pd.read_csv(GENEINFO_FILE, sep="\t")
        print(f"  Loaded {len(df):,} genes")
        
        # 标记landmark基因
        if 'feature_space' in df.columns:
            n_landmark = (df['feature_space'] == 'landmark').sum()
            print(f"  Landmark genes: {n_landmark}")
        
        return df
    
    def _load_gctx_index(self):
        """加载并缓存gctx文件的索引信息
        
        注意：GCTX格式中META的ROW/COL与数据矩阵的维度对应关系：
        - META/ROW 存储的是基因ID（对应矩阵的列）
        - META/COL 存储的是签名ID（对应矩阵的行）
        - 数据矩阵 shape = (n_signatures, n_genes)
        """
        if self._gctx_row_ids is not None:
            return
        
        print(f"Loading gctx index from {EXPRESSION_FILE}...")
        
        with h5py.File(EXPRESSION_FILE, 'r') as f:
            # 获取元数据
            # 注意：GCTX的META/ROW实际是基因，META/COL实际是签名
            gene_meta = f['0']['META']['ROW']   # 基因信息
            sig_meta = f['0']['META']['COL']    # 签名信息
            
            # 签名ID（样本ID）- 从META/COL读取
            self._gctx_row_ids = []  # 对应矩阵的行（签名）
            for x in sig_meta['id'][:]:
                if isinstance(x, bytes):
                    self._gctx_row_ids.append(x.decode('utf-8'))
                else:
                    self._gctx_row_ids.append(str(x))
            
            # 基因ID - 从META/ROW读取
            self._gctx_col_ids = []  # 对应矩阵的列（基因）
            for x in gene_meta['id'][:]:
                if isinstance(x, bytes):
                    self._gctx_col_ids.append(x.decode('utf-8'))
                else:
                    self._gctx_col_ids.append(str(x))
            
            # 创建ID到索引的映射
            self._gctx_row_id_to_idx = {rid: i for i, rid in enumerate(self._gctx_row_ids)}
            self._gctx_col_id_to_idx = {cid: i for i, cid in enumerate(self._gctx_col_ids)}
            
            print(f"  Signatures (matrix rows): {len(self._gctx_row_ids)}")
            print(f"  Genes (matrix cols): {len(self._gctx_col_ids)}")
            print(f"  Sample signature ID: {self._gctx_row_ids[0]}")
            print(f"  Sample gene ID: {self._gctx_col_ids[0]}")
    
    def load_expression_matrix(
        self,
        sig_ids: Optional[List[str]] = None,
        gene_ids: Optional[List[str]] = None,
        chunk_size: int = 5000,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        加载表达矩阵
        
        Args:
            sig_ids: 要加载的签名ID列表，None表示全部
            gene_ids: 要加载的基因ID列表（字符串格式），None表示全部
            chunk_size: 分块大小（用于大数据）
            verbose: 是否打印详细信息
            
        Returns:
            表达矩阵 DataFrame，行为签名，列为基因
        """
        # 首先加载索引
        self._load_gctx_index()
        
        if verbose:
            print(f"Loading expression matrix...")
        
        with h5py.File(EXPRESSION_FILE, 'r') as f:
            matrix = f['0']['DATA']['0']['matrix']
            
            if verbose:
                print(f"  Full matrix shape: {matrix.shape}")
            
            # 确定要加载的行索引（签名）
            if sig_ids is not None:
                # 找到sig_ids在gctx中的索引
                row_indices = []
                found_sig_ids = []
                for sid in sig_ids:
                    if sid in self._gctx_row_id_to_idx:
                        row_indices.append(self._gctx_row_id_to_idx[sid])
                        found_sig_ids.append(sid)
                
                if verbose:
                    print(f"  Requested signatures: {len(sig_ids)}")
                    print(f"  Found in gctx: {len(row_indices)}")
                
                if len(row_indices) == 0:
                    raise ValueError("No matching signatures found in gctx file")
                
                selected_sig_ids = found_sig_ids
            else:
                row_indices = list(range(len(self._gctx_row_ids)))
                selected_sig_ids = self._gctx_row_ids
            
            # 确定要加载的列索引（基因）
            if gene_ids is not None:
                # gene_ids可能是整数或字符串，统一转为字符串比较
                gene_ids_str = [str(g) for g in gene_ids]
                col_indices = []
                found_gene_ids = []
                for gid in gene_ids_str:
                    if gid in self._gctx_col_id_to_idx:
                        col_indices.append(self._gctx_col_id_to_idx[gid])
                        found_gene_ids.append(gid)
                
                if verbose:
                    print(f"  Requested genes: {len(gene_ids)}")
                    print(f"  Found in gctx: {len(col_indices)}")
                
                if len(col_indices) == 0:
                    raise ValueError("No matching genes found in gctx file")
                
                selected_gene_ids = found_gene_ids
            else:
                col_indices = list(range(len(self._gctx_col_ids)))
                selected_gene_ids = self._gctx_col_ids
            
            if verbose:
                print(f"  Loading {len(row_indices)} signatures x {len(col_indices)} genes...")
            
            # 对列索引排序（h5py要求）
            col_indices_sorted = sorted(col_indices)
            col_sort_order = {idx: i for i, idx in enumerate(col_indices_sorted)}
            
            # 分块加载行数据
            if len(row_indices) > chunk_size:
                chunks = []
                # 对行索引排序
                row_idx_with_original = list(enumerate(row_indices))
                row_idx_with_original.sort(key=lambda x: x[1])
                
                for i in tqdm(range(0, len(row_idx_with_original), chunk_size), 
                             desc="Loading chunks", disable=not verbose):
                    batch = row_idx_with_original[i:i+chunk_size]
                    batch_sorted_indices = [x[1] for x in batch]
                    
                    # 加载这个batch
                    chunk_data = matrix[batch_sorted_indices, :][:, col_indices_sorted]
                    chunks.append((batch, chunk_data))
                
                # 重新按原始顺序组装
                n_rows = len(row_indices)
                n_cols = len(col_indices)
                data = np.zeros((n_rows, n_cols), dtype=np.float32)
                
                for batch, chunk_data in chunks:
                    for local_idx, (orig_idx, sorted_row_idx) in enumerate(batch):
                        data[orig_idx, :] = chunk_data[local_idx, :]
                
            else:
                # 小数据量直接加载
                row_indices_sorted = sorted(row_indices)
                row_sort_map = {idx: i for i, idx in enumerate(row_indices_sorted)}
                
                raw_data = matrix[row_indices_sorted, :][:, col_indices_sorted]
                
                # 恢复原始行顺序
                data = np.zeros((len(row_indices), len(col_indices)), dtype=np.float32)
                for orig_pos, row_idx in enumerate(row_indices):
                    sorted_pos = row_sort_map[row_idx]
                    data[orig_pos, :] = raw_data[sorted_pos, :]
            
            # 创建DataFrame
            df = pd.DataFrame(
                data,
                index=selected_sig_ids,
                columns=selected_gene_ids
            )
            
            if verbose:
                print(f"  Loaded expression matrix: {df.shape}")
            
            return df
    
    def get_landmark_genes(self) -> List[str]:
        """
        获取landmark基因ID列表（字符串格式）
        
        Returns:
            landmark基因ID列表
        """
        geneinfo = self.geneinfo
        if 'feature_space' in geneinfo.columns:
            landmark = geneinfo[geneinfo['feature_space'] == 'landmark']
            # 返回字符串格式的gene_id
            return [str(g) for g in landmark['gene_id'].tolist()]
        else:
            # 如果没有feature_space列，返回前978个
            return [str(g) for g in geneinfo['gene_id'].head(978).tolist()]
    
    def get_cell_metadata(self, cell_name: str) -> Dict:
        """获取指定细胞系的元数据"""
        cellinfo = self.cellinfo
        cell_data = cellinfo[cellinfo['cell_iname'] == cell_name]
        if len(cell_data) == 0:
            return {}
        return cell_data.iloc[0].to_dict()
    
    def get_compound_smiles(self, pert_id: str) -> Optional[str]:
        """获取化合物的SMILES"""
        compoundinfo = self.compoundinfo
        compound_data = compoundinfo[compoundinfo['pert_id'] == pert_id]
        if len(compound_data) == 0:
            return None
        smiles = compound_data.iloc[0].get('canonical_smiles')
        return smiles if pd.notna(smiles) else None
    
    def get_signatures_for_cell(
        self,
        cell_name: str,
        pert_time: Optional[int] = None
    ) -> pd.DataFrame:
        """
        获取指定细胞系的所有签名
        
        Args:
            cell_name: 细胞系名称
            pert_time: 处理时间（小时），None表示全部
            
        Returns:
            签名信息DataFrame
        """
        siginfo = self.siginfo
        mask = siginfo['cell_iname'] == cell_name
        
        if pert_time is not None:
            mask &= siginfo['pert_time'] == pert_time
            
        return siginfo[mask].copy()
    
    def check_gctx_structure(self):
        """检查gctx文件结构（调试用）"""
        print(f"\n[Checking GCTX Structure]")
        print(f"File: {EXPRESSION_FILE}")
        
        with h5py.File(EXPRESSION_FILE, 'r') as f:
            def print_structure(name, obj):
                print(f"  {name}: {type(obj)}")
                if isinstance(obj, h5py.Dataset):
                    print(f"    Shape: {obj.shape}, Dtype: {obj.dtype}")
                    if len(obj.shape) == 1 and obj.shape[0] < 10:
                        print(f"    Values: {obj[:]}")
                    elif len(obj.shape) == 1:
                        print(f"    First 3: {obj[:3]}")
            
            f.visititems(print_structure)
            
            # 检查META
            print("\n[META/ROW]")
            row_meta = f['0']['META']['ROW']
            for key in row_meta.keys():
                ds = row_meta[key]
                print(f"  {key}: shape={ds.shape}, dtype={ds.dtype}")
                if ds.shape[0] > 0:
                    sample = ds[0]
                    if isinstance(sample, bytes):
                        sample = sample.decode()
                    print(f"    Sample: {sample}")
            
            print("\n[META/COL]")
            col_meta = f['0']['META']['COL']
            for key in col_meta.keys():
                ds = col_meta[key]
                print(f"  {key}: shape={ds.shape}, dtype={ds.dtype}")
                if ds.shape[0] > 0:
                    sample = ds[0]
                    if isinstance(sample, bytes):
                        sample = sample.decode()
                    print(f"    Sample: {sample}")
    
    def summary(self):
        """打印数据摘要"""
        print("\n" + "=" * 60)
        print("L1000 LINCS 2020 Data Summary")
        print("=" * 60)
        
        print(f"\n[Signatures]")
        print(f"  Total: {len(self.siginfo):,}")
        print(f"  Unique cells: {self.siginfo['cell_iname'].nunique()}")
        print(f"  Unique compounds: {self.siginfo['pert_id'].nunique()}")
        
        print(f"\n[Time distribution]")
        time_dist = self.siginfo['pert_time'].value_counts().head()
        for t, n in time_dist.items():
            print(f"  {t}h: {n:,} ({n/len(self.siginfo)*100:.1f}%)")
        
        print(f"\n[Cell lines]")
        print(f"  Total: {len(self.cellinfo)}")
        if 'cell_type' in self.cellinfo.columns:
            type_dist = self.cellinfo['cell_type'].value_counts()
            for t, n in type_dist.items():
                print(f"  {t}: {n}")
        
        print(f"\n[Genes]")
        print(f"  Total: {len(self.geneinfo)}")
        n_landmark = len(self.get_landmark_genes())
        print(f"  Landmark: {n_landmark}")
        
        print("=" * 60)


# 测试代码
if __name__ == "__main__":
    loader = DataLoader()
    
    # 检查gctx结构
    loader.check_gctx_structure()
    
    # 测试加载少量数据
    print("\n[Testing expression loading]")
    
    # 获取一些签名ID
    siginfo = loader.siginfo
    test_sigs = siginfo[siginfo['cell_iname'] == 'MCF7'].head(10)['sig_id'].tolist()
    
    # 获取landmark基因
    landmark_genes = loader.get_landmark_genes()[:10]  # 只取前10个测试
    
    print(f"Test sig_ids: {test_sigs[:3]}...")
    print(f"Test gene_ids: {landmark_genes[:3]}...")
    
    # 加载表达矩阵
    try:
        expr = loader.load_expression_matrix(
            sig_ids=test_sigs,
            gene_ids=landmark_genes
        )
        print(f"Success! Shape: {expr.shape}")
        print(f"Sample values:\n{expr.iloc[:3, :3]}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()