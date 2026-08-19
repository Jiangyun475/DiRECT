# DIRECT

[English](README.md)

DIRECT（Dual-input Response Evidence from Chemical Structure and Transcript Sequence）根据化合物结构和转录本序列，预测化合物扰动后基因表达的变化方向。

## 目录结构

```text
direct_model/
  code/          DIRECT 模型定义和训练代码
  evaluation/    预测结果导出及扰动解释代码

data_pipeline/
  src/           L1000 数据读取、筛选、划分和特征提取
  scripts/       数据集构建脚本
  models/        基础模型训练和结果可视化
  experiments/   跨细胞系实验代码

analysis/
  explainability/       模型解释和忠实度分析
  p0_benchmarks/        基线比较、消融实验和外部验证
  manuscript_figures/   论文绘图代码
```

仓库只保留运行算法所需的源码和依赖说明。数据集、模型权重、运行结果、日志、任务队列和论文文件需要单独准备。

## 环境安装

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

绘图和外部验证需要额外安装：

```bash
python -m pip install -r requirements-analysis.txt
```

## 数据处理

设置 LINCS L1000 原始数据目录，然后依次运行数据处理脚本：

```bash
export L1000_RAW_DATA_DIR=/path/to/lincs2020/all_data
python data_pipeline/scripts/01_filter_cells.py
python data_pipeline/scripts/02_extract_expression.py
python data_pipeline/scripts/03b_build_classification_dataset.py
python data_pipeline/scripts/04_split_data.py --strategy chemical_cold
python data_pipeline/scripts/08_prepare_model_data.py
```

## 模型训练

下面的命令以 MCF7 数据和第 0 折为例：

```bash
python direct_model/code/train_direct.py \
  --data_dir /path/to/model_ready/MCF7 \
  --fold 0 \
  --device cuda:0
```

`--data_dir` 指向处理后的模型输入目录。使用其他细胞系或数据划分时，替换相应目录和 `--fold` 参数。

## 评估与模型解释

先设置数据、权重和注释文件路径：

```bash
export DIRECT_DATA_DIR=/path/to/model_ready/MCF7
export DIRECT_CHECKPOINT=/path/to/direct_model.pt
export DIRECT_CHECKPOINT_META=/path/to/direct_model.pt.meta.json
export L1000_COMPOUND_INFO=/path/to/compoundinfo_beta.txt
export GENE_SEQUENCES_FILE=/path/to/gene_sequences.json
```

运行预测导出和解释分析：

```bash
python direct_model/evaluation/main_model_eval.py export --device cuda:0
python direct_model/evaluation/main_model_eval.py mask-test --device cuda:0
python direct_model/evaluation/main_model_eval.py fragment-occlusion --device cuda:0
python direct_model/evaluation/main_model_eval.py joint-pair-mask --device cuda:0
```

各命令的完整参数可通过 `--help` 查看：

```bash
python direct_model/code/train_direct.py --help
python direct_model/evaluation/main_model_eval.py --help
```
