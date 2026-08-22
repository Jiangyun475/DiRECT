# DIRECT

[English](README.md)

**论文题目：** *DIRECT: From black-box prediction to interpretable attribution for chemical-gene responses*

DIRECT（Dual-input Response Explanation from Chemical Structure and Transcript Sequence）根据化合物结构和转录本序列，预测化合物扰动后基因表达的变化方向。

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

仓库只保留运行算法所需的源码和依赖说明。数据集、模型权重、运行结果、日志、任务队列和论文文件需要单独准备。复现论文数值结果所需的处理后数据、冻结模型权重和源数据将在论文归档中单独发布。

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

设置 LINCS L1000 原始数据目录和 NCBI 联系邮箱。NCBI API key 为可选配置，但批量获取序列时建议使用。凭据只从环境变量读取，不应提交到仓库。

```bash
export L1000_RAW_DATA_DIR=/path/to/lincs2020/all_data
export NCBI_EMAIL=your_email@example.org
export NCBI_API_KEY=your_optional_ncbi_api_key

python data_pipeline/scripts/01_filter_cells.py
python data_pipeline/scripts/02_extract_expression.py
python data_pipeline/scripts/03_build_dataset.py
python data_pipeline/scripts/03b_build_classification_dataset.py
python data_pipeline/scripts/06_fetch_gene_sequences.py --fetch
python data_pipeline/scripts/08_prepare_model_data.py --all
```

`08_prepare_model_data.py` 会创建 DIRECT 训练所使用的五折化合物不重叠划分。`04_split_data.py` 和 `07_precompute_features.py` 服务于旧版表格基线流程，DIRECT 训练本身不依赖这两步。如需显式生成旧版分类数据划分，可运行：

```bash
python data_pipeline/scripts/04_split_data.py \
  --strategy chemical_cold_kfold \
  --use-classification \
  --n-folds 5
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
