# Replication Package

This repository contains the replication package accompanying the paper:

> **Multi-Language IaC Defect Prediction via
RADON-DeFuse Extensions**

The package reproduces the complete experimental pipeline used in the paper for evaluating telemetry-based software metrics in predicting **failure-prone components** across three Infrastructure-as-Code ecosystems:

- Docker
- Kubernetes
- Terraform

The implementation reproduces the entire experimental workflow described in the paper, including preprocessing, feature analysis, feature selection, model training, re-training and evaluation.

The pipeline can be executed on two dataset configurations:

- **raw** — the original, unprocessed metrics dataset
- **composite** — the extended dataset enriched with cross-cutting complexity (CPX) metrics

---

# Repository Structure

```
ReplicationPackage/
│
├── data/
│   ├── docker/
│   │   └── docker_dataset_raw.csv
│   │   └── docker_dataset_cross_cpx.csv
│   ├── kubernetes/
│   │   └── kubernetes_dataset_raw.csv
│   │   └── kubernetes_dataset_cross_cpx.csv
│   └── terraform/
│       └── terraform_dataset_raw.csv
│       └── terraform_dataset_cross_cpx.csv
│
├── models/
│
├── results/
│   ├── raw/
│   │   ├── docker/
│   │   ├── kubernetes/
│   │   └── terraform/
│   └── composite/
│       ├── docker/
│       ├── kubernetes/
│       └── terraform/
│
├── pipeline/
│   ├── __01_data_loader.py
│   ├── __02_feature_analysis.py
│   ├── __03_model_evaluation.py
│   ├── __04_rebalance.py
│   └── __init__.py
│
├── __init__.py
├── config.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

---

# Requirements

The experiments were developed and tested using **Python 3.9**.

It is recommended to execute the replication package inside a virtual environment.

## Create a virtual environment

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows (Command Prompt)

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Install the required packages

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

# Datasets

The package supports two dataset configurations for each technology: **raw** and **composite**.

```
data/docker/docker_dataset_raw.csv
data/docker/docker_dataset_cross_cpx.csv

data/kubernetes/kubernetes_dataset_raw.csv
data/kubernetes/kubernetes_dataset_cross_cpx.csv

data/terraform/terraform_dataset_raw.csv
data/terraform/terraform_dataset_cross_cpx.csv
```

- `raw` refers to the original dataset containing the base telemetry metrics.
- `composite` refers to the dataset extended with cross-cutting complexity (CPX) metrics.

Dataset paths are configured inside

```
config.py
```

through the `DATASETS` dictionary, which maps each dataset type (`raw`, `composite`) to the corresponding per-technology CSV file:

```python
DATASETS = {
    "raw": {
        "docker": "data/docker/docker_dataset_raw.csv",
        "kubernetes": "data/kubernetes/kubernetes_dataset_raw.csv",
        "terraform": "data/terraform/terraform_dataset_raw.csv",
    },
    "composite": {
        "docker": "data/docker/docker_dataset_cross_cpx.csv",
        "kubernetes": "data/kubernetes/kubernetes_dataset_cross_cpx.csv",
        "terraform": "data/terraform/terraform_dataset_cross_cpx.csv",
    },
}
```

If different filenames are used, simply update the `DATASETS` dictionary.

---

# Running the Experiments

## Execute the complete replication

By default, the pipeline runs on the **composite** dataset for all technologies:

```bash
python -m scripts.run_pipeline
```

This automatically executes the full pipeline for

- Docker
- Kubernetes
- Terraform

## Select the dataset type

Use the `--dataset` (or `-d`) flag to choose between `raw` and `composite`:

```bash
python -m scripts.run_pipeline --dataset raw
python -m scripts.run_pipeline --dataset composite
```

---

## Execute a single technology

Docker

```bash
python -m scripts.run_pipeline --technology docker
```

Kubernetes

```bash
python -m scripts.run_pipeline --technology kubernetes
```

Terraform

```bash
python -m scripts.run_pipeline --technology terraform
```

## Combine technology and dataset type

The `--technology` and `--dataset` flags can be combined to run a specific technology on a specific dataset configuration:

```bash
python -m scripts.run_pipeline --technology docker --dataset raw
python -m scripts.run_pipeline --technology kubernetes --dataset composite
python -m scripts.run_pipeline --technology terraform --dataset raw
```

---

## All possible run combinations

Below is the complete list of runnable commands, covering every combination of technology (`docker`, `kubernetes`, `terraform`, `all`) and dataset type (`raw`, `composite`). Each line can be executed independently — just press "play" on the one you need.

```bash
# --- ALL TECHNOLOGIES ---
python -m scripts.run_pipeline --technology all --dataset raw
python -m scripts.run_pipeline --technology all --dataset composite

# --- DOCKER ---
python -m scripts.run_pipeline --technology docker --dataset raw
python -m scripts.run_pipeline --technology docker --dataset composite

# --- KUBERNETES ---
python -m scripts.run_pipeline --technology kubernetes --dataset raw
python -m scripts.run_pipeline --technology kubernetes --dataset composite

# --- TERRAFORM ---
python -m scripts.run_pipeline --technology terraform --dataset raw
python -m scripts.run_pipeline --technology terraform --dataset composite
```

Shorthand equivalents using `-t` and `-d`:

```bash
python -m scripts.run_pipeline -t all -d raw
python -m scripts.run_pipeline -t all -d composite

python -m scripts.run_pipeline -t docker -d raw
python -m scripts.run_pipeline -t docker -d composite

python -m scripts.run_pipeline -t kubernetes -d raw
python -m scripts.run_pipeline -t kubernetes -d composite

python -m scripts.run_pipeline -t terraform -d raw
python -m scripts.run_pipeline -t terraform -d composite
```

---

# Experimental Pipeline

For each technology and dataset type, the following workflow is executed.

## 1. Dataset loading

The dataset (either `raw` or `composite`, depending on the selected configuration) is loaded and sorted chronologically using the commit timestamp.

Features used only as identifiers are automatically removed:

- commit
- committed_at
- filepath
- repo_id
- failure_prone (target)

---

## 2. Zero-variance removal

Constant features are automatically discarded.

---

## 3. Correlation analysis

The package computes

- Pearson correlation matrix
- heatmap
- highly correlated feature pairs
- feature-target correlation

The results are exported into the corresponding results directory.

---

## 4. Baseline model

A baseline Random Forest model is trained using **all available features**.

Evaluation follows a **time-based walk-forward validation**:

training:

```
release 1
```

test:

```
release 2
```

then

training:

```
release 1 + release 2
```

test:

```
release 3
```

and so on.

The reported metrics are

- AUC
- Accuracy

---

## 5. Feature importance

A Random Forest is trained on the temporal training split.

Feature relevance is estimated using

- permutation importance

---

## 6. Feature selection

Features are ranked by combining

- absolute Pearson correlation with the target

and

- permutation importance

The final ranking is obtained by summing both rankings.

The top-K features (default: 25) are retained.

---

## 7. Training-set rebalancing

Only the training set is rebalanced.

The package performs random oversampling of the minority class until reaching the desired proportion (default: 55%).

No resampling is ever applied to the test set.

---

## 8. Final model

A new Random Forest is trained using only the selected features.

The same walk-forward evaluation protocol is applied.

---

## 9. Result generation

For each technology and dataset type the package stores

- correlation matrix
- correlation heatmap
- highly correlated features
- feature-target correlations
- permutation importance
- selected features
- feature ranking summary
- trained models
- final comparison between baseline and reduced model

---

# Random Forest Configuration

The following hyperparameters are fixed for every experiment.

| Parameter | Value |
|-----------|------:|
| Number of trees | 100 |
| Maximum depth | 10 |
| Minimum samples split | 20 |
| Max features | sqrt(n) |
| Random state | 42 |

---

# Output

For each technology and dataset type a directory is generated inside

```
results/<dataset_type>/<technology>/
```

for example:

```
results/raw/docker/
results/composite/docker/
```

Typical outputs include

```
class_distribution.json
correlation_matrix.csv
correlation_matrix.png
correlation_with_target.csv
high_correlation_pairs.csv
permutation_importance.csv
feature_selection_summary.csv
selected_features.json
model_comparison.csv
final_feature_analysis.csv
```

The trained models are stored inside

```
models/
```

and are named according to technology and dataset type, e.g.

```
models/rf_model_full_docker_raw.joblib
models/rf_model_final_docker_raw.joblib
models/rf_feature_names_docker_raw.joblib

models/rf_model_full_docker_composite.joblib
models/rf_model_final_docker_composite.joblib
models/rf_feature_names_docker_composite.joblib
```

---

# Configuration

The main experimental parameters can be modified inside

```
config.py
```

including

- dataset paths for both `raw` and `composite` configurations (`DATASETS`)
- number of selected features (`TOP_K`)
- oversampling ratio (`REBALANCE_RATIO`)
- random seed (`RANDOM_STATE`)

---

# Reproducibility

All experiments are deterministic.

The replication package fixes the random seed (`42`) for

- Random Forest training
- permutation importance
- resampling
- train balancing

ensuring reproducible results across executions.

---

## Citation

If you use this replication package, please cite the accompanying paper.

```bibtex
@misc{underreview2026,
  title  = {Multi-Language IaC Defect Prediction via RADON-DeFuse Extensions},
  author = {Alessandro De Cicco, Francesco Pio Fuccio and Michele Moccia},
  year   = {2026},
  note   = {Under review}
}
```

---

# License

This replication package is released under the MIT License.
See the `LICENSE` file for details. adopted for the replication package (e.g., MIT License).