#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验二：细胞异质性量化 - 训练与评估模块
=======================================

功能：
1. 训练Cross-Cell模型
2. 计算Same-cell AUC和Cross-cell AUC
3. 计算Gap并进行统计分析

核心流程：
    Train on Cell A (train compounds)
    ↓
    Early stop based on Cell B validation (val compounds)
    ↓
    Evaluate on:
        - Cell A test (test compounds) → Same-cell AUC
        - Cell B test (test compounds) → Cross-cell AUC
    ↓
    Gap = Same-cell AUC - Cross-cell AUC
"""

import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
from tqdm import tqdm
from datetime import datetime

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import *

# 复用模型代码
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski


@dataclass
class CrossCellResult:
    """Cross-Cell实验结果"""
    cell_a: str
    cell_b: str
    fold_idx: int
    
    # 性能指标
    same_cell_auroc: float
    cross_cell_auroc: float
    gap_auroc: float
    
    same_cell_auprc: float
    cross_cell_auprc: float
    gap_auprc: float
    
    same_cell_f1: float
    cross_cell_f1: float
    gap_f1: float
    
    # 训练信息
    best_epoch: int
    val_auroc: float  # 验证集AUC（用于早停）
    
    # 元信息
    n_train_samples: int
    n_val_samples: int
    n_test_a_samples: int
    n_test_b_samples: int


# ============================================================================
# 数据处理
# ============================================================================

def compute_physchem_descriptors(mol):
    """计算物化描述符"""
    if mol is None:
        return np.zeros(20, dtype=np.float32)
    try:
        desc = [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol), Descriptors.RingCount(mol),
            Descriptors.NumAromaticRings(mol), Descriptors.FractionCSP3(mol),
            Descriptors.HeavyAtomCount(mol), Descriptors.NumHeteroatoms(mol),
            Descriptors.NumValenceElectrons(mol), Descriptors.MaxPartialCharge(mol),
            Descriptors.MinPartialCharge(mol), Descriptors.NumRadicalElectrons(mol),
            Lipinski.FractionCSP3(mol), Lipinski.HeavyAtomCount(mol),
            Lipinski.NHOHCount(mol), Lipinski.NOCount(mol), Lipinski.RingCount(mol),
        ]
        return np.array(desc, dtype=np.float32)
    except:
        return np.zeros(20, dtype=np.float32)


def build_chem_features(unique_smiles_list):
    """构建化学品特征"""
    mols = [Chem.MolFromSmiles(s) if s else None for s in unique_smiles_list]
    
    # Morgan指纹
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024) if m else None for m in mols]
    morgan_features = np.zeros((len(unique_smiles_list), 1024), dtype=np.float32)
    for i, fp in enumerate(fps):
        if fp is not None:
            morgan_features[i] = np.array(fp)
    
    # 物化描述符
    physchem = np.array([compute_physchem_descriptors(m) for m in mols])
    physchem = np.nan_to_num(physchem, nan=0.0, posinf=0.0, neginf=0.0)
    physchem = np.clip(physchem, -1e6, 1e6)
    
    mean = physchem.mean(axis=0, keepdims=True)
    std = physchem.std(axis=0, keepdims=True) + 1e-8
    physchem = (physchem - mean) / std
    physchem = np.nan_to_num(physchem, nan=0.0, posinf=0.0, neginf=0.0)
    
    features = np.concatenate([morgan_features, physchem], axis=1)
    return torch.FloatTensor(features)


class GeneProcessorKmer:
    """K-mer基因序列处理器"""
    def __init__(self, k=5, max_len=9600):
        self.k = k
        self.max_len = max_len
        self.kmers = [''.join(p) for p in itertools.product('ACGT', repeat=self.k)]
        self.kmer_to_id = {kmer: i+1 for i, kmer in enumerate(self.kmers)}
        self.vocab_size = len(self.kmers) + 1
        
    def process(self, sequence):
        if not sequence or len(sequence) < self.k:
            return np.zeros(self.max_len, dtype=np.int64)
        
        sequence = sequence.upper().replace('N', '')
        kmers = [sequence[i:i+self.k] for i in range(len(sequence) - self.k + 1)]
        if len(kmers) > self.max_len:
            kmers = kmers[:self.max_len]
        
        ids = [self.kmer_to_id.get(k, 0) for k in kmers]
        padded_ids = np.zeros(self.max_len, dtype=np.int64)
        padded_ids[:len(ids)] = ids
        return padded_ids


class CrossCellDataset(Dataset):
    """Cross-Cell数据集"""
    def __init__(self, data: pd.DataFrame, smiles_to_idx: Dict, gene_processor):
        self.data = data.reset_index(drop=True)
        self.smiles_to_idx = smiles_to_idx
        self.gene_processor = gene_processor
        
        # 预处理基因序列
        self.processed_genes = []
        for seq in tqdm(self.data['gene_sequence'], desc="Processing genes", leave=False):
            self.processed_genes.append(self.gene_processor.process(seq))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        return {
            'chem_idx': self.smiles_to_idx.get(row['smiles'], 0),
            'gene_ids': self.processed_genes[idx],
            'label': float(row['label'])
        }


def collate_fn(batch):
    return {
        'chem_idx': torch.tensor([b['chem_idx'] for b in batch], dtype=torch.long),
        'gene_ids': torch.stack([torch.from_numpy(b['gene_ids']) for b in batch]),
        'label': torch.tensor([b['label'] for b in batch], dtype=torch.float)
    }


# ============================================================================
# 模型定义
# ============================================================================

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class ChemEncoder(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            SEBlock(512),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            SEBlock(512),
            nn.Dropout(dropout),
            nn.Linear(512, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)


class GeneEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, dropout=0.3, stride=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        self.conv_k3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, stride=stride)
        self.conv_k5 = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2, stride=stride)
        self.conv_k7 = nn.Conv1d(embed_dim, embed_dim, kernel_size=7, padding=3, stride=stride)
        
        self.norm = nn.BatchNorm1d(embed_dim * 3)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        mask = (x != 0).float().unsqueeze(1)
        x = self.embedding(x).transpose(1, 2) * mask
        
        c3 = F.relu(self.conv_k3(x))
        c5 = F.relu(self.conv_k5(x))
        c7 = F.relu(self.conv_k7(x))
        
        p3 = F.adaptive_max_pool1d(c3, 1).squeeze(-1)
        p5 = F.adaptive_max_pool1d(c5, 1).squeeze(-1)
        p7 = F.adaptive_max_pool1d(c7, 1).squeeze(-1)
        
        combined = torch.cat([p3, p5, p7], dim=1)
        return self.dropout(self.norm(combined))


class CGIModel(nn.Module):
    """CGI预测模型"""
    def __init__(self, chem_features_lookup, vocab_size=1025, embed_dim=128, dropout=0.3):
        super().__init__()
        self.register_buffer('chem_features', chem_features_lookup)
        
        self.gene_encoder = GeneEncoder(vocab_size, embed_dim, dropout)
        self.chem_encoder = ChemEncoder(chem_features_lookup.size(1), embed_dim*3, dropout)
        
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim*3*2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
        
    def forward(self, batch):
        h_gene = self.gene_encoder(batch['gene_ids'])
        h_chem = self.chem_encoder(self.chem_features[batch['chem_idx']])
        combined = torch.cat([h_gene, h_chem], dim=1)
        logits = self.classifier(combined).squeeze(1)
        return {'logits': logits, 'h_gene': h_gene, 'h_chem': h_chem}


# ============================================================================
# 训练和评估
# ============================================================================

def compute_metrics(y_true, y_prob) -> Dict:
    """计算评估指标"""
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    
    metrics = {}
    
    try:
        metrics['auroc'] = roc_auc_score(y_true, y_prob)
    except:
        metrics['auroc'] = 0.5
    
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        metrics['auprc'] = auc(recall, precision)
    except:
        metrics['auprc'] = 0.5
    
    # 找最佳F1阈值
    best_f1 = 0
    for threshold in np.arange(0.3, 0.7, 0.05):
        y_pred = (y_prob > threshold).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
    metrics['f1'] = best_f1
    
    return metrics


class CrossCellTrainer:
    """Cross-Cell训练器"""
    
    def __init__(
        self,
        device: str = 'cuda',
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 5e-4,
        patience: int = 5,
        embed_dim: int = 128,
        dropout: float = 0.3
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.embed_dim = embed_dim
        self.dropout = dropout
        
        self.gene_processor = GeneProcessorKmer(k=5)
        
    def train_and_evaluate(
        self,
        train_data: pd.DataFrame,
        val_data: pd.DataFrame,
        test_a_data: pd.DataFrame,
        test_b_data: pd.DataFrame,
        cell_a: str,
        cell_b: str,
        fold_idx: int
    ) -> CrossCellResult:
        """
        训练模型并评估
        
        Args:
            train_data: Cell A的训练数据
            val_data: Cell B的验证数据（用于早停）
            test_a_data: Cell A的测试数据（Same-cell）
            test_b_data: Cell B的测试数据（Cross-cell）
        """
        print(f"\n[Training] {cell_a} → {cell_b}, Fold {fold_idx + 1}")
        
        # 构建SMILES映射和特征
        all_smiles = pd.concat([
            train_data['smiles'], val_data['smiles'], 
            test_a_data['smiles'], test_b_data['smiles']
        ]).unique().tolist()
        
        smiles_to_idx = {s: i for i, s in enumerate(all_smiles)}
        chem_features = build_chem_features(all_smiles).to(self.device)
        
        # 创建数据集
        train_ds = CrossCellDataset(train_data, smiles_to_idx, self.gene_processor)
        val_ds = CrossCellDataset(val_data, smiles_to_idx, self.gene_processor)
        test_a_ds = CrossCellDataset(test_a_data, smiles_to_idx, self.gene_processor)
        test_b_ds = CrossCellDataset(test_b_data, smiles_to_idx, self.gene_processor)
        
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,
                                  collate_fn=collate_fn, num_workers=4, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False,
                                collate_fn=collate_fn, num_workers=4)
        test_a_loader = DataLoader(test_a_ds, batch_size=self.batch_size, shuffle=False,
                                   collate_fn=collate_fn, num_workers=4)
        test_b_loader = DataLoader(test_b_ds, batch_size=self.batch_size, shuffle=False,
                                   collate_fn=collate_fn, num_workers=4)
        
        # 创建模型
        model = CGIModel(
            chem_features, 
            self.gene_processor.vocab_size,
            self.embed_dim, 
            self.dropout
        ).to(self.device)
        
        optimizer = optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=1, eta_min=1e-6)
        criterion = nn.BCEWithLogitsLoss()
        
        # 训练循环
        best_val_auc = 0
        best_epoch = 0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.epochs):
            # 训练
            model.train()
            train_loss = 0
            for batch in train_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                optimizer.zero_grad()
                out = model(batch)
                loss = criterion(out['logits'], batch['label'])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()
            
            scheduler.step()
            train_loss /= len(train_loader)
            
            # 验证（在Cell B上！）
            val_metrics = self._evaluate(model, val_loader)
            
            print(f"  Epoch {epoch+1:02d} | Loss: {train_loss:.4f} | "
                  f"Val AUC: {val_metrics['auroc']:.4f}")
            
            # 早停检查
            if val_metrics['auroc'] > best_val_auc:
                best_val_auc = val_metrics['auroc']
                best_epoch = epoch
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
        
        # 加载最佳模型
        if best_model_state:
            model.load_state_dict({k: v.to(self.device) for k, v in best_model_state.items()})
        
        # 最终评估
        print(f"  Best epoch: {best_epoch + 1}, Val AUC: {best_val_auc:.4f}")
        
        same_cell_metrics = self._evaluate(model, test_a_loader)
        cross_cell_metrics = self._evaluate(model, test_b_loader)
        
        print(f"  Same-cell AUC:  {same_cell_metrics['auroc']:.4f}")
        print(f"  Cross-cell AUC: {cross_cell_metrics['auroc']:.4f}")
        print(f"  Gap: {same_cell_metrics['auroc'] - cross_cell_metrics['auroc']:.4f}")
        
        return CrossCellResult(
            cell_a=cell_a,
            cell_b=cell_b,
            fold_idx=fold_idx,
            same_cell_auroc=same_cell_metrics['auroc'],
            cross_cell_auroc=cross_cell_metrics['auroc'],
            gap_auroc=same_cell_metrics['auroc'] - cross_cell_metrics['auroc'],
            same_cell_auprc=same_cell_metrics['auprc'],
            cross_cell_auprc=cross_cell_metrics['auprc'],
            gap_auprc=same_cell_metrics['auprc'] - cross_cell_metrics['auprc'],
            same_cell_f1=same_cell_metrics['f1'],
            cross_cell_f1=cross_cell_metrics['f1'],
            gap_f1=same_cell_metrics['f1'] - cross_cell_metrics['f1'],
            best_epoch=best_epoch,
            val_auroc=best_val_auc,
            n_train_samples=len(train_data),
            n_val_samples=len(val_data),
            n_test_a_samples=len(test_a_data),
            n_test_b_samples=len(test_b_data)
        )
    
    @torch.no_grad()
    def _evaluate(self, model, loader) -> Dict:
        """评估模型"""
        model.eval()
        all_probs, all_labels = [], []
        
        for batch in loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            out = model(batch)
            probs = torch.sigmoid(out['logits']).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(batch['label'].cpu().numpy())
        
        return compute_metrics(all_labels, all_probs)


class CrossCellExperiment:
    """Cross-Cell实验管理器"""
    
    def __init__(
        self,
        data_dir: Path,
        output_dir: Path,
        device: str = 'cuda:0',
        n_folds: int = 5,
        **trainer_kwargs
    ):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.n_folds = n_folds
        self.trainer = CrossCellTrainer(device=device, **trainer_kwargs)
        
        self.results = []
        
    def run_pair(self, cell_a: str, cell_b: str) -> List[CrossCellResult]:
        """运行一对细胞系的实验"""
        pair_key = f"{cell_a}__{cell_b}"
        pair_dir = self.data_dir / pair_key
        
        if not pair_dir.exists():
            print(f"Data not found for {pair_key}")
            return []
        
        pair_results = []
        
        for fold_idx in range(self.n_folds):
            fold_dir = pair_dir / f'fold_{fold_idx}'
            
            if not fold_dir.exists():
                continue
            
            # 加载数据
            train_data = pd.read_pickle(fold_dir / 'train.pkl')
            val_data = pd.read_pickle(fold_dir / 'val.pkl')
            test_a_data = pd.read_pickle(fold_dir / 'test_a.pkl')
            test_b_data = pd.read_pickle(fold_dir / 'test_b.pkl')
            
            # 训练和评估
            result = self.trainer.train_and_evaluate(
                train_data, val_data, test_a_data, test_b_data,
                cell_a, cell_b, fold_idx
            )
            
            pair_results.append(result)
            self.results.append(result)
            
            # 保存单个结果
            with open(fold_dir / 'result.json', 'w') as f:
                json.dump(asdict(result), f, indent=2)
        
        return pair_results
    
    def run_all_pairs(self, pairs: List[Tuple[str, str]]):
        """运行所有细胞系对"""
        for cell_a, cell_b in tqdm(pairs, desc="Running experiments"):
            self.run_pair(cell_a, cell_b)
        
        # 保存所有结果
        self.save_results()
    
    def save_results(self):
        """保存所有结果"""
        # 转换为DataFrame
        results_df = pd.DataFrame([asdict(r) for r in self.results])
        results_df.to_csv(self.output_dir / 'all_results.csv', index=False)
        
        # 计算汇总统计
        summary = self._compute_summary(results_df)
        with open(self.output_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n" + "="*70)
        print("Experiment Summary")
        print("="*70)
        print(f"Total pairs: {len(results_df['cell_a'].unique())}")
        print(f"Total folds: {len(results_df)}")
        print(f"\n[Overall]")
        print(f"  Same-cell AUC:  {summary['overall']['same_cell_auroc_mean']:.4f} "
              f"± {summary['overall']['same_cell_auroc_std']:.4f}")
        print(f"  Cross-cell AUC: {summary['overall']['cross_cell_auroc_mean']:.4f} "
              f"± {summary['overall']['cross_cell_auroc_std']:.4f}")
        print(f"  Gap: {summary['overall']['gap_auroc_mean']:.4f} "
              f"± {summary['overall']['gap_auroc_std']:.4f}")
    
    def _compute_summary(self, df: pd.DataFrame) -> Dict:
        """计算汇总统计"""
        summary = {
            'overall': {
                'same_cell_auroc_mean': df['same_cell_auroc'].mean(),
                'same_cell_auroc_std': df['same_cell_auroc'].std(),
                'cross_cell_auroc_mean': df['cross_cell_auroc'].mean(),
                'cross_cell_auroc_std': df['cross_cell_auroc'].std(),
                'gap_auroc_mean': df['gap_auroc'].mean(),
                'gap_auroc_std': df['gap_auroc'].std(),
            },
            'per_pair': {},
            'timestamp': datetime.now().isoformat()
        }
        
        # 每对细胞系的统计
        for (cell_a, cell_b), group in df.groupby(['cell_a', 'cell_b']):
            pair_key = f"{cell_a}__{cell_b}"
            summary['per_pair'][pair_key] = {
                'same_cell_auroc': f"{group['same_cell_auroc'].mean():.4f} ± {group['same_cell_auroc'].std():.4f}",
                'cross_cell_auroc': f"{group['cross_cell_auroc'].mean():.4f} ± {group['cross_cell_auroc'].std():.4f}",
                'gap_auroc': f"{group['gap_auroc'].mean():.4f} ± {group['gap_auroc'].std():.4f}",
                'n_folds': len(group)
            }
        
        return summary


def main():
    parser = argparse.ArgumentParser(description='Run Cross-Cell experiment')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Directory containing prepared data')
    parser.add_argument('--output-dir', type=str, default='results/cross_cell',
                        help='Output directory')
    parser.add_argument('--pairs', type=str, default=None,
                        help='JSON file with pairs to run (default: all)')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--n-folds', type=int, default=5)
    args = parser.parse_args()
    
    # 加载要运行的pairs
    if args.pairs:
        with open(args.pairs, 'r') as f:
            pairs = [tuple(p) for p in json.load(f)]
    else:
        # 从数据目录获取所有pairs
        data_dir = Path(args.data_dir)
        pairs = []
        for d in data_dir.iterdir():
            if d.is_dir() and '__' in d.name:
                cell_a, cell_b = d.name.split('__')
                pairs.append((cell_a, cell_b))
    
    print(f"Running experiment for {len(pairs)} pairs")
    
    # 运行实验
    experiment = CrossCellExperiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=f'cuda:{args.gpu}',
        n_folds=args.n_folds,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    experiment.run_all_pairs(pairs)


if __name__ == "__main__":
    main()