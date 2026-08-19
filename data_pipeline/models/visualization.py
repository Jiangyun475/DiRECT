#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练可视化模块
==============
提供训练过程的日志记录和可视化功能。
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any


class TrainingLogger:
    """训练日志记录器"""
    
    def __init__(self, output_dir: Path, exp_name: str):
        self.output_dir = Path(output_dir)
        self.exp_name = exp_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 存储所有fold的数据
        self.all_folds_data = {}
        self.current_fold = None
        self.current_fold_data = None
        
    def start_fold(self, fold_idx: int):
        """开始记录新的fold"""
        self.current_fold = fold_idx
        self.current_fold_data = {
            'epochs': [],
            'train_losses': [],
            'val_auroc': [],
            'val_auprc': [],
            'val_f1': [],
            'contributions': [],
            'grad_norms': [],
            'learning_rates': [],
            'predictions': None,
            'embeddings': {}
        }
        
    def log_epoch(self, epoch: int, losses: Dict, val_metrics: Dict, 
                  contrib: Dict = None, grad_norms: Dict = None, lr: float = None):
        """记录一个epoch的数据"""
        if self.current_fold_data is None:
            return
            
        self.current_fold_data['epochs'].append(epoch)
        self.current_fold_data['train_losses'].append(losses)
        self.current_fold_data['val_auroc'].append(val_metrics.get('auroc', 0))
        self.current_fold_data['val_auprc'].append(val_metrics.get('auprc', 0))
        self.current_fold_data['val_f1'].append(val_metrics.get('f1', 0))
        
        if contrib:
            self.current_fold_data['contributions'].append(contrib)
        if grad_norms:
            self.current_fold_data['grad_norms'].append(grad_norms)
        if lr is not None:
            self.current_fold_data['learning_rates'].append(lr)
            
    def log_final_predictions(self, labels: np.ndarray, probs: np.ndarray):
        """记录最终预测结果"""
        if self.current_fold_data is None:
            return
        self.current_fold_data['predictions'] = {
            'labels': labels.tolist(),
            'probs': probs.tolist()
        }
        
    def log_embeddings(self, embeddings: np.ndarray, labels: np.ndarray, 
                       embed_type: str = 'fusion'):
        """记录嵌入向量"""
        if self.current_fold_data is None:
            return
        self.current_fold_data['embeddings'][embed_type] = {
            'embeddings': embeddings.tolist(),
            'labels': labels.tolist()
        }
        
    def end_fold(self):
        """结束当前fold"""
        if self.current_fold is not None and self.current_fold_data is not None:
            self.all_folds_data[f'fold_{self.current_fold}'] = self.current_fold_data
        self.current_fold = None
        self.current_fold_data = None
        
    def save(self):
        """保存所有日志数据"""
        save_path = self.output_dir / 'training_history.json'
        
        # 转换numpy数组为列表
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            return obj
        
        data = convert_to_serializable(self.all_folds_data)
        
        with open(save_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"📝 Training history saved to: {save_path}")
        
    def load(self, path: Path = None):
        """加载日志数据"""
        if path is None:
            path = self.output_dir / 'training_history.json'
        with open(path, 'r') as f:
            self.all_folds_data = json.load(f)


class Visualizer:
    """可视化器"""
    
    def __init__(self, logger: TrainingLogger, output_dir: Path = None):
        self.logger = logger
        self.output_dir = output_dir or logger.output_dir / 'figures'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def plot_learning_curves(self) -> Path:
        """绘制学习曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        
        for fold_idx, (fold_name, fold_data) in enumerate(self.logger.all_folds_data.items()):
            epochs = fold_data['epochs']
            color = colors[fold_idx % len(colors)]
            
            # Loss
            total_loss = [l.get('total', l.get('cls', 0)) for l in fold_data['train_losses']]
            axes[0, 0].plot(epochs, total_loss, color=color, label=fold_name, alpha=0.7)
            
            # AUROC
            axes[0, 1].plot(epochs, fold_data['val_auroc'], color=color, label=fold_name, alpha=0.7)
            
            # AUPRC
            axes[1, 0].plot(epochs, fold_data['val_auprc'], color=color, label=fold_name, alpha=0.7)
            
            # F1
            axes[1, 1].plot(epochs, fold_data['val_f1'], color=color, label=fold_name, alpha=0.7)
        
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        
        axes[0, 1].set_title('Validation AUROC')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('AUROC')
        axes[0, 1].legend()
        
        axes[1, 0].set_title('Validation AUPRC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUPRC')
        axes[1, 0].legend()
        
        axes[1, 1].set_title('Validation F1')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('F1')
        axes[1, 1].legend()
        
        plt.tight_layout()
        save_path = self.output_dir / 'learning_curves.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
        
    def plot_contributions(self) -> Optional[Path]:
        """绘制分支贡献度变化"""
        # 检查是否有贡献度数据
        has_contrib = any(
            fold_data.get('contributions', []) 
            for fold_data in self.logger.all_folds_data.values()
        )
        if not has_contrib:
            return None
            
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for fold_name, fold_data in self.logger.all_folds_data.items():
            if not fold_data.get('contributions'):
                continue
                
            epochs = fold_data['epochs'][:len(fold_data['contributions'])]
            
            inter = [c.get('interaction', 0) for c in fold_data['contributions']]
            gene = [c.get('gene_bias', 0) for c in fold_data['contributions']]
            chem = [c.get('chem_bias', 0) for c in fold_data['contributions']]
            
            ax.plot(epochs, inter, 'b-', alpha=0.3)
            ax.plot(epochs, gene, 'g-', alpha=0.3)
            ax.plot(epochs, chem, 'r-', alpha=0.3)
        
        ax.plot([], [], 'b-', label='Interaction')
        ax.plot([], [], 'g-', label='Gene Bias')
        ax.plot([], [], 'r-', label='Chem Bias')
        
        ax.set_title('Branch Contributions Over Training')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Contribution Ratio')
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        save_path = self.output_dir / 'contributions.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
        
    def plot_roc_curves(self) -> Optional[Path]:
        """绘制ROC曲线"""
        from sklearn.metrics import roc_curve, auc
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        
        aucs = []
        for fold_idx, (fold_name, fold_data) in enumerate(self.logger.all_folds_data.items()):
            pred_data = fold_data.get('predictions')
            if pred_data is None:
                continue
                
            labels = np.array(pred_data['labels'])
            probs = np.array(pred_data['probs'])
            
            fpr, tpr, _ = roc_curve(labels, probs)
            roc_auc = auc(fpr, tpr)
            aucs.append(roc_auc)
            
            ax.plot(fpr, tpr, color=colors[fold_idx % len(colors)], 
                   alpha=0.7, label=f'{fold_name} (AUC={roc_auc:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        
        if aucs:
            ax.set_title(f'ROC Curves (Mean AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f})')
        else:
            ax.set_title('ROC Curves')
            
        ax.legend(loc='lower right')
        
        plt.tight_layout()
        save_path = self.output_dir / 'roc_curves.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
        
    def plot_pr_curves(self) -> Optional[Path]:
        """绘制PR曲线"""
        from sklearn.metrics import precision_recall_curve, auc
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        colors = plt.cm.tab10(np.linspace(0, 1, 10))
        
        auprcs = []
        for fold_idx, (fold_name, fold_data) in enumerate(self.logger.all_folds_data.items()):
            pred_data = fold_data.get('predictions')
            if pred_data is None:
                continue
                
            labels = np.array(pred_data['labels'])
            probs = np.array(pred_data['probs'])
            
            precision, recall, _ = precision_recall_curve(labels, probs)
            pr_auc = auc(recall, precision)
            auprcs.append(pr_auc)
            
            ax.plot(recall, precision, color=colors[fold_idx % len(colors)], 
                   alpha=0.7, label=f'{fold_name} (AUPRC={pr_auc:.3f})')
        
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        
        if auprcs:
            ax.set_title(f'PR Curves (Mean AUPRC={np.mean(auprcs):.3f}±{np.std(auprcs):.3f})')
        else:
            ax.set_title('PR Curves')
            
        ax.legend(loc='lower left')
        
        plt.tight_layout()
        save_path = self.output_dir / 'pr_curves.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_all(self) -> Dict[str, Path]:
        """生成所有可视化图表"""
        figures = {}
        
        # 学习曲线
        path = self.plot_learning_curves()
        if path:
            figures['learning_curves'] = path
        
        # 贡献度
        path = self.plot_contributions()
        if path:
            figures['contributions'] = path
        
        # ROC曲线
        path = self.plot_roc_curves()
        if path:
            figures['roc_curves'] = path
        
        # PR曲线
        path = self.plot_pr_curves()
        if path:
            figures['pr_curves'] = path
        
        return figures
