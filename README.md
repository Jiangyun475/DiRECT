# DIRECT

[中文说明](README_zh-CN.md)

DIRECT (Dual-input Response Evidence from Chemical Structure and Transcript Sequence) predicts compound-gene response direction from chemical structure and transcript sequence inputs.

## Code structure

```text
direct_model/
  code/          DIRECT model definition and training algorithm
  evaluation/    prediction export and perturbation-based explanation algorithms

data_pipeline/
  src/           L1000 loading, filtering, splitting and feature extraction
  scripts/       dataset construction pipeline
  models/        base-model training and visualization
  experiments/   cross-cell experiment code

analysis/
  explainability/       explanation and faithfulness analyses
  p0_benchmarks/        baseline, ablation and external-validation algorithms
  manuscript_figures/   scientific plotting code
```

The repository contains source code only. Datasets, checkpoints, generated results, logs, queues, manuscripts and project-management files are not included.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Additional packages used by plotting and external analyses:

```bash
python -m pip install -r requirements-analysis.txt
```

## Data pipeline

Set the LINCS L1000 input directory and run the processing scripts in order:

```bash
export L1000_RAW_DATA_DIR=/path/to/lincs2020/all_data
python data_pipeline/scripts/01_filter_cells.py
python data_pipeline/scripts/02_extract_expression.py
python data_pipeline/scripts/03b_build_classification_dataset.py
python data_pipeline/scripts/04_split_data.py --strategy chemical_cold
python data_pipeline/scripts/08_prepare_model_data.py
```

## Train DIRECT

```bash
python direct_model/code/train_direct.py \
  --data_dir /path/to/model_ready/MCF7 \
  --fold 0 \
  --device cuda:0
```

## Evaluate and export explanations

```bash
export DIRECT_DATA_DIR=/path/to/model_ready/MCF7
export DIRECT_CHECKPOINT=/path/to/direct_model.pt
export DIRECT_CHECKPOINT_META=/path/to/direct_model.pt.meta.json
export L1000_COMPOUND_INFO=/path/to/compoundinfo_beta.txt
export GENE_SEQUENCES_FILE=/path/to/gene_sequences.json

python direct_model/evaluation/main_model_eval.py export --device cuda:0
python direct_model/evaluation/main_model_eval.py mask-test --device cuda:0
python direct_model/evaluation/main_model_eval.py fragment-occlusion --device cuda:0
python direct_model/evaluation/main_model_eval.py joint-pair-mask --device cuda:0
```
