# DIRECT

[中文说明](README_zh-CN.md)

**Manuscript title:** *DIRECT: From black-box prediction to interpretable attribution for chemical-gene responses*

DIRECT (Dual-input Response Explanation from Chemical Structure and Transcript Sequence) predicts compound-gene response direction from chemical structure and transcript sequence inputs.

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

The repository contains source code only. Datasets, checkpoints, generated results, logs, queues, manuscripts and project-management files are not included. The processed data, frozen checkpoints and source-data archive required to reproduce the reported numerical results will be released separately with the manuscript archive.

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

Set the LINCS L1000 input directory and your NCBI contact email. An NCBI API key is optional but recommended for bulk sequence retrieval. Credentials are read from environment variables and must not be committed to the repository.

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

`08_prepare_model_data.py` creates the five compound-disjoint folds consumed by DIRECT. `04_split_data.py` and `07_precompute_features.py` support legacy tabular-baseline workflows and are not required by the DIRECT trainer. To generate the legacy classification split explicitly, use:

```bash
python data_pipeline/scripts/04_split_data.py \
  --strategy chemical_cold_kfold \
  --use-classification \
  --n-folds 5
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

Use `--help` to inspect the complete command-line options:

```bash
python direct_model/code/train_direct.py --help
python direct_model/evaluation/main_model_eval.py --help
```
