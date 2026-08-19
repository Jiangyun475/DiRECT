#!/usr/bin/env python3
"""
Integrated Chemical-Gene Interaction Model with Visualization
=============================================================
基于 main.py 修改，集成 TrainingLogger 和自动可视化

使用方法:
    python models/train.py \
        --dataset_name MCF7 \
        --splits_dir outputs/model_ready/MCF7 \
        --split_type chemical_cold \
        --model bias_aware \
        --epochs 30
"""

import argparse
import os
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import itertools
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
from sklearn.cluster import KMeans
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit.Chem import rdFingerprintGenerator
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

# 导入可视化模块
from visualization import TrainingLogger, Visualizer


def load_model_weights(model, save_path, device):
    """只加载模型权重"""
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.to(device)
    print(f"✅ Loaded weights from {save_path}")
    return model


# ============================================================================
# Section 1: Utils (Metrics, Monitoring, Results)
# ============================================================================

def compute_metrics(y_true, y_prob):
    """计算所有评估指标"""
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
    
    best_f1 = 0
    best_threshold = 0.5
    for threshold in np.arange(0.3, 0.7, 0.05):
        y_pred = (y_prob > threshold).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    metrics['f1'] = best_f1
    metrics['threshold'] = best_threshold
    
    return metrics


class ResultsManager:
    """实验结果管理器"""
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results_file = self.output_dir / 'all_results.json'
        self.results = self._load_results()
    
    def _load_results(self):
        if self.results_file.exists():
            with open(self.results_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_results(self):
        with open(self.results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
    
    def get_key(self, dataset, split_type, model_name):
        return f"{dataset}__{split_type}__{model_name}"
    
    def add_result(self, dataset, split_type, model_name, fold_results):
        key = self.get_key(dataset, split_type, model_name)
        
        aucs = [r['auroc'] for r in fold_results]
        auprcs = [r['auprc'] for r in fold_results]
        f1s = [r['f1'] for r in fold_results]
        
        self.results[key] = {
            'dataset': dataset,
            'split_type': split_type,
            'model_name': model_name,
            'fold_results': fold_results,
            'mean_auroc': float(np.mean(aucs)),
            'std_auroc': float(np.std(aucs)),
            'mean_auprc': float(np.mean(auprcs)),
            'std_auprc': float(np.std(auprcs)),
            'mean_f1': float(np.mean(f1s)),
            'std_f1': float(np.std(f1s)),
            'timestamp': datetime.now().isoformat()
        }
        
        self._save_results()
        print(f"📊 Results Saved: {key}")
        print(f"   AUROC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    
    def has_result(self, dataset, split_type, model_name):
        key = self.get_key(dataset, split_type, model_name)
        return key in self.results


class GradientMonitor:
    """梯度监控器"""
    def __init__(self):
        self.history = {
            'gene': [], 'chem': [], 'fusion': [], 'other': [],
            'ratio_g_c': []
        }
        self.current_epoch = {
            'gene': [], 'chem': [], 'fusion': [], 'other': [],
            'ratio_g_c': []
        }
    
    def compute_grad_norms(self, model):
        norms = {'gene': 0.0, 'chem': 0.0, 'fusion': 0.0, 'other': 0.0}
        counts = {'gene': 0, 'chem': 0, 'fusion': 0, 'other': 0}
        
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            
            grad_norm = param.grad.data.norm(2).item()
            
            if any(k in name.lower() for k in ['output_gate', 'res_alpha', 'query_proj', 'film', 'interaction_head']):
                key = 'fusion'
            elif any(k in name.lower() for k in ['chem_key', 'chem_value', 'chem_proj', 'chem_encoder', 'chem_bias']):
                key = 'chem'
            elif 'gene_encoder' in name.lower() or 'gene_bias' in name.lower():
                key = 'gene'
            else:
                key = 'other'
            
            norms[key] += grad_norm
            counts[key] += 1
        
        for key in norms:
            if counts[key] > 0:
                norms[key] /= counts[key]
        
        if norms['chem'] > 1e-8:
            norms['ratio_g_c'] = norms['gene'] / norms['chem']
        else:
            norms['ratio_g_c'] = 0.0
        
        return norms
    
    def update(self, model):
        norms = self.compute_grad_norms(model)
        for key in self.current_epoch:
            if key in norms:
                self.current_epoch[key].append(norms[key])
        return norms
    
    def end_epoch(self):
        epoch_avg = {}
        for key in self.current_epoch:
            if self.current_epoch[key]:
                avg = np.mean(self.current_epoch[key])
                self.history[key].append(avg)
                epoch_avg[key] = avg
            self.current_epoch[key] = []
        return epoch_avg
    
    def get_epoch_summary(self):
        summary = {}
        for key in self.current_epoch:
            if self.current_epoch[key]:
                summary[key] = np.mean(self.current_epoch[key])
        return summary
    
    def print_summary(self):
        if len(self.history['ratio_g_c']) == 0:
            print("Gradient Monitor: No Data")
            return
            
        avg_ratio = np.mean(self.history['ratio_g_c'][-10:])
        print("\n" + "="*50)
        print("📊 Gradient Monitor Summary")
        print(f"  Gene Grad:   {np.mean(self.history['gene']):.6f}")
        print(f"  Chem Grad:   {np.mean(self.history['chem']):.6f}")
        print(f"  Fusion Grad: {np.mean(self.history['fusion']):.6f}")
        print(f"  Ratio (G/C): {np.mean(self.history['ratio_g_c']):.2f}")
        
        if avg_ratio > 10:
            print(f"  Diag: ⚠️ Gene Dominated (ratio={avg_ratio:.2f})")
        elif avg_ratio > 0.5:
            print(f"  Diag: ✅ Balanced (ratio={avg_ratio:.2f})")
        else:
            print(f"  Diag: 🔄 Chem Dominated (ratio={avg_ratio:.2f})")
        print("="*50 + "\n")


# ============================================================================
# Section 2: Data Processing
# ============================================================================

def compute_physchem_descriptors(mol):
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
    print(f"🕸️  Building Chemical Features (N={len(unique_smiles_list)})...")

    mols = [Chem.MolFromSmiles(s) for s in unique_smiles_list]

    # Use new MorganGenerator API to avoid deprecation warning
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [fpgen.GetFingerprint(m) if m else None for m in mols]
    morgan_features = np.zeros((len(unique_smiles_list), 1024), dtype=np.float32)
    for i, fp in enumerate(fps):
        if fp is not None:
            morgan_features[i] = np.array(fp)
            
    physchem = np.array([compute_physchem_descriptors(m) for m in mols])
    physchem = np.nan_to_num(physchem, nan=0.0, posinf=0.0, neginf=0.0)
    physchem = np.clip(physchem, -1e6, 1e6)
    
    mean = physchem.mean(axis=0, keepdims=True)
    std = physchem.std(axis=0, keepdims=True) + 1e-8
    physchem = (physchem - mean) / std
    physchem = np.nan_to_num(physchem, nan=0.0, posinf=0.0, neginf=0.0)
    
    features = np.concatenate([morgan_features, physchem], axis=1)
    print(f"    Feature Dim: {features.shape[1]} (1024 Morgan + 20 PhysChem)")
    
    return torch.FloatTensor(features)


class GeneProcessorKmer:
    def __init__(self, k=5, max_len=9600):
        self.k = k
        self.max_len = max_len
        self.kmers = [''.join(p) for p in itertools.product('ACGT', repeat=self.k)]
        self.kmer_to_id = {kmer: i+1 for i, kmer in enumerate(self.kmers)}
        self.vocab_size = len(self.kmers) + 1
        
    def process(self, sequence):
        sequence = sequence.upper().replace('N', '')
        if len(sequence) < self.k:
            return np.zeros(self.max_len, dtype=np.int64)
        
        kmers = [sequence[i:i+self.k] for i in range(len(sequence) - self.k + 1)]
        if len(kmers) > self.max_len:
            kmers = kmers[:self.max_len]
        
        ids = [self.kmer_to_id.get(k, 0) for k in kmers]
        padded_ids = np.zeros(self.max_len, dtype=np.int64)
        padded_ids[:len(ids)] = ids
        return padded_ids


# ============================================================================
# Section 3: Dataset & Loader
# ============================================================================

class CGIDataset(Dataset):
    def __init__(self, data, smiles_to_idx, gene_processor, cache_genes=True, args=None):
        self.data = data.reset_index(drop=True)
        self.smiles_to_idx = smiles_to_idx
        self.gene_processor = gene_processor
        self.args = args
        
        if 'sample_weight' in self.data.columns:
            self.weights = self.data['sample_weight'].values.astype(np.float32)
        else:
            self.weights = np.ones(len(self.data), dtype=np.float32)
        
        if cache_genes:
            self.processed_genes = []
            iterator = self.data['gene_sequence']
            if len(self.data) > 10000:
                iterator = tqdm(iterator, desc="Processing Genes", leave=False)
            for seq in iterator:
                self.processed_genes.append(self.gene_processor.process(seq))
        else:
            self.processed_genes = None
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        if self.processed_genes is not None:
            gene_ids = self.processed_genes[idx]
        else:
            gene_ids = self.gene_processor.process(row['gene_sequence'])
        
        return {
            'chem_idx': self.smiles_to_idx[row['smiles']],
            'gene_ids': gene_ids,
            'label': float(row['label']),
            'weight': self.weights[idx]
        }


def collate_fn(batch):
    return {
        'chem_idx': torch.tensor([b['chem_idx'] for b in batch], dtype=torch.long),
        'gene_ids': torch.stack([torch.from_numpy(b['gene_ids']) for b in batch]),
        'label': torch.tensor([b['label'] for b in batch], dtype=torch.float),
        'weight': torch.tensor([b['weight'] for b in batch], dtype=torch.float)
    }


def load_data_v3(splits_dir, split_type):
    """
    加载数据（兼容L1000和CTD格式）

    支持的数据格式：
    1. L1000: DataFrame[smiles, gene_sequence, label] (3列)
    2. CTD: DataFrame[..., smiles, gene_sequence, label, ...] (多列，自动提取核心列)

    Args:
        splits_dir: 数据目录路径
        split_type: 拆分类型 (warm_start, chemical_cold等)

    Returns:
        full_data: DataFrame[smiles, gene_sequence, label]
        splits: 拆分索引
        unique_smiles: 唯一的SMILES列表
        smiles_to_idx: SMILES到索引的映射
    """
    splits_dir = Path(splits_dir)

    data_path = splits_dir / 'full_data.pkl'
    if not data_path.exists():
        raise FileNotFoundError(f"Missing data: {data_path}")

    full_data = pd.read_pickle(data_path)

    # 检查数据格式并自动提取核心列
    required_cols = ['smiles', 'gene_sequence', 'label']
    if set(full_data.columns) == set(required_cols):
        # L1000格式：正好3列
        print(f"📂 Loaded Full Data: {len(full_data)} samples (L1000 format)")
    elif all(col in full_data.columns for col in required_cols):
        # CTD格式：有额外列，提取核心列
        original_cols = len(full_data.columns)
        full_data = full_data[required_cols].copy()
        print(f"📂 Loaded Full Data: {len(full_data)} samples (CTD format)")
        print(f"   原始列数: {original_cols}, 提取核心列: 3")
    else:
        # 缺少必需列
        missing_cols = set(required_cols) - set(full_data.columns)
        raise ValueError(f"数据缺少必需列: {missing_cols}. 可用列: {list(full_data.columns)}")

    split_path = splits_dir / f'{split_type}_splits.pkl'
    with open(split_path, 'rb') as f:
        splits = pickle.load(f)
    print(f"📂 Loaded Splits: {split_type}, {len(splits)} folds")

    unique_smiles = sorted(full_data['smiles'].unique().tolist())
    smiles_to_idx = {s: i for i, s in enumerate(unique_smiles)}

    return full_data, splits, unique_smiles, smiles_to_idx


# ============================================================================
# Section 4: Advanced Strategies
# ============================================================================

class RareChemicalHandler:
    def __init__(self, chem_features, rare_threshold=5):
        self.chem_features = chem_features
        self.rare_threshold = rare_threshold
        
    def analyze_distribution(self, data_df):
        chem_counts = data_df['smiles'].value_counts()
        rare_chems = chem_counts[chem_counts < self.rare_threshold].index.tolist()
        
        stats = {
            'rare_count': len(rare_chems),
            'normal_count': len(chem_counts) - len(rare_chems),
        }
        print(f"📊 Chem Distribution: Normal={stats['normal_count']}, Rare={stats['rare_count']}")
        return stats
    
    def compute_sample_weights(self, unique_smiles, smiles_to_idx, data_df, rare_weight=0.3):
        chem_counts = data_df['smiles'].value_counts()
        weights = []
        for _, row in data_df.iterrows():
            if chem_counts.get(row['smiles'], 0) < self.rare_threshold:
                weights.append(rare_weight)
            else:
                weights.append(1.0)
        return np.array(weights, dtype=np.float32)


class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets, weights=None):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if weights is not None:
            focal_loss = focal_loss * weights
            
        return focal_loss.mean()


class PrototypeContrastiveLoss(nn.Module):
    def __init__(self, embed_dim=128, temperature=0.1, num_prototypes=1):
        super().__init__()
        self.temp = temperature
        self.proto_up = nn.Parameter(torch.randn(num_prototypes, embed_dim))
        self.proto_down = nn.Parameter(torch.randn(num_prototypes, embed_dim))
        with torch.no_grad():
            self.proto_up.data = F.normalize(self.proto_up.data, dim=1)
            self.proto_down.data = -self.proto_up.data
            
    def forward(self, proj_c, proj_g, labels):
        proj_c = F.normalize(proj_c, dim=1)
        proj_g = F.normalize(proj_g, dim=1)
        proto_up = F.normalize(self.proto_up, dim=1)
        proto_down = F.normalize(self.proto_down, dim=1)
        
        h_fused = F.normalize((proj_c + proj_g) / 2, dim=1)
        
        sim_up = torch.mm(h_fused, proto_up.t()) / self.temp
        sim_down = torch.mm(h_fused, proto_down.t()) / self.temp
        
        logits = torch.stack([sim_down.max(dim=1)[0], sim_up.max(dim=1)[0]], dim=1)
        loss_proto = F.cross_entropy(logits, labels.long())
        
        loss_sep = torch.mm(proto_up, proto_down.t()).abs().mean()
        
        return loss_proto + 0.1 * loss_sep, {'loss_proto': loss_proto.item()}


class DirectionAwareContrastiveLoss(nn.Module):
    def __init__(self, embed_dim=128, temperature=0.1, margin=0.5):
        super().__init__()
        self.temp = temperature
        self.margin = margin
        self.direction_axis = nn.Parameter(torch.randn(embed_dim))
        
    def forward(self, proj_c, proj_g, labels):
        proj_c = F.normalize(proj_c, dim=1)
        proj_g = F.normalize(proj_g, dim=1)
        direction = F.normalize(self.direction_axis, dim=0)
        h_fused = (proj_c + proj_g) / 2
        
        direction_scores = torch.matmul(h_fused, direction)
        direction_targets = 2 * labels - 1
        loss_dir = F.relu(self.margin - direction_scores * direction_targets).mean()
        
        sim_cg = torch.mm(proj_c, proj_g.t()) / self.temp
        batch_size = proj_c.size(0)
        loss_align = torch.tensor(0.0, device=proj_c.device)
        for i in range(batch_size):
            pos_score = sim_cg[i, i]
            loss_align = loss_align - pos_score + torch.logsumexp(sim_cg[i, :], dim=0)
        loss_align = loss_align / batch_size
        
        total = loss_dir + 0.3 * loss_align
        return total, {'loss_dir': loss_dir.item(), 'loss_align': loss_align.item()}


def create_contrastive_loss(loss_type, embed_dim, temperature=0.1):
    if loss_type == 'prototype':
        return PrototypeContrastiveLoss(embed_dim, temperature)
    elif loss_type == 'direction':
        return DirectionAwareContrastiveLoss(embed_dim, temperature)
    else:
        raise ValueError(f"Unsupported CL type: {loss_type}")


# ============================================================================
# Section 5: Models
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
        y = self.fc(x)
        return x * y


class AdvancedChemEncoder(nn.Module):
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


class OptimizedGeneEncoder(nn.Module):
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
        
        x = self.embedding(x).transpose(1, 2)
        x = x * mask
        
        c3 = F.relu(self.conv_k3(x))
        c5 = F.relu(self.conv_k5(x))
        c7 = F.relu(self.conv_k7(x))
        
        p3 = F.adaptive_max_pool1d(c3, 1).squeeze(-1)
        p5 = F.adaptive_max_pool1d(c5, 1).squeeze(-1)
        p7 = F.adaptive_max_pool1d(c7, 1).squeeze(-1)
        
        combined = torch.cat([p3, p5, p7], dim=1)
        return self.dropout(self.norm(combined))


class BaselineModel(nn.Module):
    """最简单的基线模型：拼接+MLP"""
    def __init__(self, chem_features_lookup, vocab_size=257, embed_dim=128, dropout=0.3):
        super().__init__()

        self.register_buffer('interaction_weight', torch.tensor(1.0))
        self.register_buffer('gene_bias_weight', torch.tensor(0.0))
        self.register_buffer('chem_bias_weight', torch.tensor(0.0))

        self.register_buffer('chem_features', chem_features_lookup)
        
        self.gene_encoder = OptimizedGeneEncoder(vocab_size, embed_dim, dropout)
        self.chem_encoder = AdvancedChemEncoder(chem_features_lookup.size(1), embed_dim*3, dropout)
        
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim*3*2, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
        
        self.gene_proj = nn.Sequential(nn.Linear(embed_dim*3, embed_dim), nn.LayerNorm(embed_dim))
        self.chem_proj = nn.Sequential(nn.Linear(embed_dim*3, embed_dim), nn.LayerNorm(embed_dim))
        
    def forward(self, batch):
        h_gene = self.gene_encoder(batch['gene_ids'])
        h_chem = self.chem_encoder(self.chem_features[batch['chem_idx']])
        
        combined = torch.cat([h_gene, h_chem], dim=1)
        logits = self.classifier(combined).squeeze(1)
        
        proj_c = self.chem_proj(h_chem)
        proj_g = self.gene_proj(h_gene)
        
        return {
            'logits': logits,
            'interaction': logits,
            'gene_bias': torch.zeros_like(logits),
            'chem_bias': torch.zeros_like(logits),
            'proj_c': proj_c,
            'proj_g': proj_g,
            'h_gene': h_gene,
            'h_chem': h_chem
        }
    
    def unfreeze_gene(self):
        pass
    
    def unfreeze_chem(self):
        pass


class BiasAwareModel(nn.Module):
    def __init__(self, chem_features_lookup, vocab_size=257, embed_dim=128, dropout=0.3, 
                 freeze_gene=False, freeze_chem=False, gene_stride=4):
        super().__init__()
        self.register_buffer('chem_features', chem_features_lookup)
        
        self.gene_encoder = OptimizedGeneEncoder(
            vocab_size, 
            embed_dim=embed_dim, 
            dropout=dropout,
            stride=gene_stride)

        self.dim = embed_dim * 3

        chem_in_dim = chem_features_lookup.size(1)
        
        self.chem_encoder = AdvancedChemEncoder(
            input_dim=chem_in_dim, 
            output_dim=self.dim,
            dropout=dropout)

        self.interaction_head = nn.Sequential(
            nn.Linear(self.dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 1)
        )

        self.gene_bias_head = nn.Sequential(nn.Linear(self.dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.chem_bias_head = nn.Sequential(nn.Linear(self.dim, 64), nn.ReLU(), nn.Linear(64, 1))
        
        self.interaction_weight = nn.Parameter(torch.tensor(1.0))
        self.gene_bias_weight = nn.Parameter(torch.tensor(0.5))
        self.chem_bias_weight = nn.Parameter(torch.tensor(0.5))
        

        self.chem_proj = nn.Sequential(nn.Linear(self.dim, embed_dim), nn.LayerNorm(embed_dim))
        self.gene_proj = nn.Sequential(nn.Linear(self.dim, embed_dim), nn.LayerNorm(embed_dim))

        if freeze_gene:
            for p in self.gene_encoder.parameters(): p.requires_grad = False
        if freeze_chem:
            for p in self.chem_encoder.parameters(): p.requires_grad = False
            
    def forward(self, batch):
        h_gene = self.gene_encoder(batch['gene_ids'])
        h_chem = self.chem_encoder(self.chem_features[batch['chem_idx']])
        
        interaction = self.interaction_head(torch.cat([h_gene, h_chem], dim=1)).squeeze(1)
        gene_bias = self.gene_bias_head(h_gene).squeeze(1)
        chem_bias = self.chem_bias_head(h_chem).squeeze(1)
        
        logits = (self.interaction_weight * interaction + 
                  self.gene_bias_weight * gene_bias + 
                  self.chem_bias_weight * chem_bias)
        
        return {
            'logits': logits,
            'interaction': interaction, 'gene_bias': gene_bias, 'chem_bias': chem_bias,
            'proj_c': self.chem_proj(h_chem), 'proj_g': self.gene_proj(h_gene),
            'logits_gene': gene_bias, 'logits_chem': chem_bias,
            'h_gene': h_gene, 'h_chem': h_chem
        }

    def unfreeze_gene(self):
        for p in self.gene_encoder.parameters(): p.requires_grad = True
        
    def unfreeze_chem(self):
        for p in self.chem_encoder.parameters(): p.requires_grad = True
        
    def load_pretrained_gene(self, path, device):
        print(f"📥 Loading pretrained gene: {path}")
        state = torch.load(path, map_location=device)
        self.gene_encoder.load_state_dict(
            {k.replace('gene_encoder.', ''): v for k,v in state.items() 
             if 'gene_encoder' in k or k in self.gene_encoder.state_dict()}, strict=False)


def create_model(model_name, chem_features, vocab_size=257, embed_dim=128, dropout=0.3, 
                device='cuda', freeze_gene=False, freeze_chem=False):
    if model_name == 'bias_aware':
        model = BiasAwareModel(chem_features, vocab_size, embed_dim, dropout, freeze_gene, freeze_chem)
    elif model_name == 'baseline':
        model = BaselineModel(chem_features, vocab_size, embed_dim, dropout)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model.to(device)


# ============================================================================
# Section 6: Training Loop
# ============================================================================

def train_one_epoch(model, loader, optimizer, criterion, cl_criterion, cl_weight, device, grad_monitor):
    model.train()
    meters = {'total': 0, 'cls': 0, 'aux': 0, 'cl': 0, 'or': 0}
    contrib_stats = {'interaction': 0, 'gene_bias': 0, 'chem_bias': 0}
    contrib_count = 0

    for batch in tqdm(loader, desc="Training", leave=False, mininterval=5):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        optimizer.zero_grad()
        out = model(batch)
        
        loss_cls = criterion(out['logits'], batch['label'], weights=batch.get('weight'))
        
        loss_aux = 0
        
        loss_cl = torch.tensor(0.0, device=device)
        if cl_weight > 0 and 'proj_c' in out:
            loss_cl, _ = cl_criterion(out['proj_c'], out['proj_g'], batch['label'])
        
        loss = loss_cls + loss_aux + cl_weight * loss_cl
        loss.backward()
        
        grad_monitor.update(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        meters['total'] += loss.item()
        meters['cls'] += loss_cls.item()
        meters['aux'] += loss_aux if isinstance(loss_aux, float) else loss_aux
        meters['cl'] += (cl_weight * loss_cl).item()
        
        if 'interaction' in out:
            with torch.no_grad():
                i_val = (model.interaction_weight * out['interaction']).abs().mean().item()
                g_val = (model.gene_bias_weight * out['gene_bias']).abs().mean().item()
                c_val = (model.chem_bias_weight * out['chem_bias']).abs().mean().item()
                tot = i_val + g_val + c_val + 1e-8
                contrib_stats['interaction'] += i_val/tot
                contrib_stats['gene_bias'] += g_val/tot
                contrib_stats['chem_bias'] += c_val/tot
                contrib_count += 1

    avg_contrib = {}
    if contrib_count > 0:
        avg_contrib['interaction'] = contrib_stats['interaction']/contrib_count
        avg_contrib['gene_bias'] = contrib_stats['gene_bias']/contrib_count
        avg_contrib['chem_bias'] = contrib_stats['chem_bias']/contrib_count
    
    num_batches = len(loader)
    return {k: v / num_batches for k, v in meters.items()}, avg_contrib


@torch.no_grad()
def evaluate(model, loader, device, return_predictions=False):
    model.eval()
    all_probs, all_labels = [], []
    all_embeddings = {'gene': [], 'chem': [], 'fusion': []}
    
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        out = model(batch)
        all_probs.extend(torch.sigmoid(out['logits']).cpu().numpy())
        all_labels.extend(batch['label'].cpu().numpy())
        
        if return_predictions and 'h_gene' in out:
            all_embeddings['gene'].append(out['h_gene'].cpu().numpy())
            all_embeddings['chem'].append(out['h_chem'].cpu().numpy())
            fusion = torch.cat([out['h_gene'], out['h_chem']], dim=1)
            all_embeddings['fusion'].append(fusion.cpu().numpy())
    
    metrics = compute_metrics(all_labels, all_probs)
    
    if return_predictions:
        embeddings = {k: np.concatenate(v, axis=0) for k, v in all_embeddings.items() if v}
        return metrics, np.array(all_labels), np.array(all_probs), embeddings
    
    return metrics


def train_fold(model, train_loader, val_loader, args, logger, fold_idx, exp_name):
    model_save_dir = Path(args.output_dir) / exp_name / f'fold_{fold_idx}'
    model_save_dir.mkdir(parents=True, exist_ok=True)

    grad_monitor = GradientMonitor()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=args.lr, weight_decay=args.weight_decay)
    
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=1, eta_min=1e-6)
        
    criterion = WeightedFocalLoss(alpha=0.5, gamma=2.0)
    cl_criterion = create_contrastive_loss(args.cl_type, args.embed_dim).to(args.device)
    
    best_metrics = None
    best_auc = 0
    patience_counter = 0
    
    logger.start_fold(fold_idx)
    
    for epoch in range(args.epochs):
        if epoch == args.unfreeze_epoch:
            print(f"\n🔓 Epoch {epoch}: Unfreezing...")
            if args.pretrain_mode in ['gene', 'both']: model.unfreeze_gene()
            if args.pretrain_mode in ['chem', 'both']: model.unfreeze_chem()
            optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

        losses, avg_contrib = train_one_epoch(
            model, train_loader, optimizer, criterion, cl_criterion, 
            args.cl_weight, args.device, grad_monitor)
        
        val_metrics = evaluate(model, val_loader, args.device)
        
        scheduler.step(val_metrics['auroc'])
        
        grad_stats = grad_monitor.end_epoch()
        current_lr = optimizer.param_groups[0]['lr']
        
        logger.log_epoch(
            epoch=epoch,
            losses=losses,
            val_metrics=val_metrics,
            contrib=avg_contrib,
            grad_norms=grad_stats,
            lr=current_lr
        )
        
        loss_str = f"Loss: {losses['total']:.4f} [C:{losses['cls']:.3f} L:{losses['cl']:.3f}]"
        if avg_contrib:
            print(f"  Ep {epoch+1:02d} | {loss_str} | AUC: {val_metrics['auroc']:.4f} | "
                  f"F1: {val_metrics['f1']:.4f} | Bias: Int={avg_contrib['interaction']:.2f}, "
                  f"Gene={avg_contrib['gene_bias']:.2f}, Chem={avg_contrib['chem_bias']:.2f}")
        else:
            print(f"  Ep {epoch+1:02d} | {loss_str} | AUC: {val_metrics['auroc']:.4f} | F1: {val_metrics['f1']:.4f}")

        if val_metrics['auroc'] > best_auc:
            best_auc = val_metrics['auroc']
            best_metrics = val_metrics.copy()
            patience_counter = 0

            save_path = model_save_dir / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_auc': best_auc,
                'val_metrics': val_metrics,
                'args': vars(args),
                'fold_idx': fold_idx
            }, save_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print("  Early stopping.")
                break
    
    final_metrics, final_labels, final_probs, embeddings = evaluate(
        model, val_loader, args.device, return_predictions=True)
    
    logger.log_final_predictions(final_labels, final_probs)
    
    if args.save_embeddings:
        for embed_type, embed_data in embeddings.items():
            logger.log_embeddings(embed_data, final_labels, embed_type)
    
    logger.end_fold()
    grad_monitor.print_summary()
    
    return best_metrics


# ============================================================================
# Section 7: Main Execution
# ============================================================================

def run_experiment(args):
    exp_name = f"{args.dataset_name}_{args.split_type}_{args.model}_{args.cl_type}_w{args.cl_weight}"
    if args.rare_strategy != 'none':
        exp_name += f"_{args.rare_strategy}"
    
    print(f"🚀 Experiment: {exp_name}")
    
    output_dir = Path(args.output_dir) / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_manager = ResultsManager(args.output_dir)
    if results_manager.has_result(args.dataset_name, args.split_type, f"{args.model}_{args.cl_type}") and not args.force:
        print("⚠️  Result exists. Skipping.")
        return

    logger = TrainingLogger(output_dir, exp_name)
    
    # 1. Load Data
    full_data, splits, unique_smiles, smiles_to_idx = load_data_v3(args.splits_dir, args.split_type)
    
    # 2. Rare Handling
    rare_handler = RareChemicalHandler(None, rare_threshold=5)
    rare_handler.analyze_distribution(full_data)
    if args.rare_strategy == 'downweight':
        weights = rare_handler.compute_sample_weights(unique_smiles, smiles_to_idx, full_data, args.rare_weight)
        full_data['sample_weight'] = weights
        print("⚖️  Applied Rare Downweighting")
    
    # 3. Features
    chem_features = build_chem_features(unique_smiles).to(args.device)
    gene_processor = GeneProcessorKmer()
    
    fold_results = []
    
    # 4. Cross Validation
    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\n{'='*15} Fold {fold+1}/{len(splits)} {'='*15}")
        
        train_ds = CGIDataset(full_data.iloc[train_idx], smiles_to_idx, gene_processor, args=args)
        val_ds = CGIDataset(full_data.iloc[val_idx], smiles_to_idx, gene_processor, args=args)
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, 
                                 collate_fn=collate_fn, num_workers=4, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, 
                               collate_fn=collate_fn, num_workers=4)
        
        freeze_gene = args.pretrain_mode in ['gene', 'both'] and args.pretrained_dir
        freeze_chem = args.pretrain_mode in ['chem', 'both']
        
        model = create_model(args.model, chem_features, gene_processor.vocab_size, 
                           args.embed_dim, args.dropout, args.device, freeze_gene, freeze_chem)
        
        if freeze_gene:
            path = Path(args.pretrained_dir) / f"baseline_fold{fold+1}.pth"
            if path.exists(): model.load_pretrained_gene(path, args.device)

        best_metrics = train_fold(model, train_loader, val_loader, args, logger, fold+1, exp_name)
        fold_results.append(best_metrics)
        
        del model
        torch.cuda.empty_cache()
    
    # 5. Save results
    results_manager.add_result(args.dataset_name, args.split_type, 
                              f"{args.model}_{args.cl_type}", fold_results)
    
    logger.save()
    
    print("\n📈 Generating visualizations...")
    viz = Visualizer(logger, output_dir / 'figures')
    figures = viz.plot_all()
    
    print("\n✅ Experiment completed!")
    print(f"📁 Results saved to: {output_dir}")
    print("📊 Generated figures:")
    for name, path in figures.items():
        print(f"   - {name}: {path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--splits_dir', type=str, required=True)
    parser.add_argument('--split_type', type=str, default='chemical_cold')
    parser.add_argument('--model', type=str, default='bias_aware', choices=['bias_aware', 'baseline'])
    parser.add_argument('--output_dir', type=str, default='results')
    
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.3)
    
    parser.add_argument('--cl_type', type=str, default='direction', choices=['direction', 'prototype'])
    parser.add_argument('--cl_weight', type=float, default=0.25)
    parser.add_argument('--rare_strategy', type=str, default='none', choices=['none', 'downweight'])
    parser.add_argument('--rare_weight', type=float, default=0.3)
    
    parser.add_argument('--pretrained_dir', type=str, default=None)
    parser.add_argument('--unfreeze_epoch', type=int, default=0)
    parser.add_argument('--pretrain_mode', type=str, default='gene', choices=['gene', 'chem', 'both', 'none'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--save_embeddings', action='store_true')

    args = parser.parse_args()
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    
    run_experiment(args)
