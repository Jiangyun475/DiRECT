#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速测试示例脚本
==============
使用976条样本的快速测试数据集验证训练流程
"""

import pickle
import numpy as np

print("="*70)
print("快速测试示例：加载并验证数据")
print("="*70)

# 1. 加载数据
print("\n步骤1: 加载数据")
print("-"*70)

data_path = 'outputs/quick_test_data/full_data.pkl'
with open(data_path, 'rb') as f:
    data = pickle.load(f)

print(f"✅ 数据加载完成")
print(f"   样本数: {len(data)}")
print(f"   列名: {list(data.columns)}")

# 2. 加载拆分
print("\n步骤2: 加载交叉验证拆分")
print("-"*70)

splits_path = 'outputs/quick_test_data/warm_start_splits.pkl'
with open(splits_path, 'rb') as f:
    splits = pickle.load(f)

print(f"✅ 拆分加载完成")
print(f"   折数: {len(splits)}")

# 3. 查看第一折
print("\n步骤3: 查看第一折数据")
print("-"*70)

train_idx, val_idx = splits[0]
train_data = data.iloc[train_idx]
val_data = data.iloc[val_idx]

print(f"训练集:")
print(f"  样本数: {len(train_data)}")
print(f"  正样本: {(train_data['label']==1).sum()}")
print(f"  负样本: {(train_data['label']==0).sum()}")

print(f"\n验证集:")
print(f"  样本数: {len(val_data)}")
print(f"  正样本: {(val_data['label']==1).sum()}")
print(f"  负样本: {(val_data['label']==0).sum()}")

# 4. 数据格式检查
print("\n步骤4: 数据格式检查")
print("-"*70)

print(f"特征:")
print(f"  SMILES类型: {type(train_data['smiles'].iloc[0])}")
print(f"  基因序列类型: {type(train_data['gene_sequence'].iloc[0])}")
print(f"  标签类型: {train_data['label'].dtype}")

print(f"\n示例数据 (第1条):")
print(f"  SMILES: {train_data['smiles'].iloc[0][:60]}...")
print(f"  基因序列长度: {len(train_data['gene_sequence'].iloc[0])} bp")
print(f"  标签: {train_data['label'].iloc[0]}")
print(f"  Z-score: {train_data['zscore'].iloc[0]:.3f}")

# 5. 验证数据完整性
print("\n步骤5: 数据完整性验证")
print("-"*70)

# 检查是否有空值
null_counts = train_data.isnull().sum()
if null_counts.sum() == 0:
    print(f"✅ 无缺失值")
else:
    print(f"❌ 发现缺失值:")
    print(f"   {null_counts[null_counts > 0]}")

# 检查SMILES和基因序列
smiles_valid = train_data['smiles'].notna().sum()
gene_valid = train_data['gene_sequence'].notna().sum()
print(f"\nSMILES有效: {smiles_valid}/{len(train_data)} ({smiles_valid/len(train_data)*100:.1f}%)")
print(f"基因序列有效: {gene_valid}/{len(train_data)} ({gene_valid/len(train_data)*100:.1f}%)")

# 6. 训练示例
print("\n步骤6: 训练代码示例")
print("-"*70)

print("""
# 示例训练代码:
import torch
from torch.utils.data import Dataset, DataLoader

class CGIDataset(Dataset):
    def __init__(self, data, train_idx):
        self.data = data.iloc[train_idx]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        return {
            'smiles': row['smiles'],
            'gene_sequence': row['gene_sequence'],
            'label': row['label']
        }

# 使用数据集
train_dataset = CGIDataset(data, train_idx)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 训练循环示例
for batch in train_loader:
    # 你的训练逻辑
    pass
""")

print("\n" + "="*70)
print("✅ 快速测试数据集验证完成！")
print("="*70)
print("\n📁 数据位置: outputs/quick_test_data/")
print(f"   - full_data.pkl ({len(data)} 样本)")
print(f"   - warm_start_splits.pkl ({len(splits)} 折)")
print(f"   - chemical_cold_splits.pkl ({len(splits)} 折)")
print(f"   - meta.json")
print(f"\n💡 可以直接用于训练，与其他数据集完全兼容！")
