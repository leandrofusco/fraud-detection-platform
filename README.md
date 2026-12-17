# Fraud Detection Platform

[![Python CI](https://github.com/leandrofusco/fraud-detection-platform/actions/workflows/python-ci.yml/badge.svg)](https://github.com/leandrofusco/fraud-detection-platform/actions/workflows/python-ci.yml)

An end-to-end machine learning project focused on **unsupervised anomaly detection and suspicious transaction prioritization** in financial environments with scarce or incomplete fraud labels.

Built with Python, scikit-learn and a reproducible synthetic transaction dataset, the project explores behavioral feature engineering, Isolation Forest, business rules, temporal validation and operational alert evaluation.

> **Important:** This project uses entirely synthetic data. Experimental results do not represent real-world fraud detection performance.

## Problem Statement

In real-world financial environments, confirmed fraud cases are often scarce, delayed or incomplete. Transactions without confirmed fraud labels cannot automatically be considered legitimate.

This creates a challenge for traditional supervised classification approaches.

The project explores an alternative approach: combining behavioral anomaly detection with business rules to prioritize suspicious transactions for human investigation.

The system distinguishes between:

- **Anomaly:** unusual behavior identified by the model.
- **Suspicion:** a transaction selected for investigation.
- **Confirmed fraud:** a case established through investigation or authoritative evidence.

The model does not determine fraud with certainty. Its purpose is to support investigation prioritization.

## Project Objectives

- Generate reproducible synthetic financial transactions.
- Explore behavioral patterns and class imbalance.
- Engineer customer-level temporal and behavioral features.
- Implement unsupervised anomaly detection using Isolation Forest.
- Evaluate business rules and anomaly-based alert strategies.
- Compare feature configurations through controlled experiments.
- Analyze alert coverage, ranking quality and operational characteristics.
- Apply chronological validation to reduce temporal leakage.

## Dataset

The project uses a synthetic dataset with the following characteristics:

| Attribute | Value |
|---|---:|
| Transactions | 50,000 |
| Customers | 5,000 |
| Observation period | 30 days |
| Synthetic fraud cases | 468 |
| Fraud prevalence | Approximately 0.94% |
| Original columns | 15 |

### Main attributes

- Transaction amount and timestamp.
- Customer and transaction identifiers.
- Payment channel and device category.
- Customer historical transaction count.
- Historical average transaction amount.
- Relative transaction amount.
- Time-based behavioral indicators.
- Synthetic fraud labels.

The data generator uses a probabilistic mechanism to simulate fraud events. Its internal `fraud_probability` variable is generator metadata and is explicitly excluded from model features to prevent target leakage.

## Methodology

### 1. Data Generation and Exploratory Analysis

A reproducible synthetic transaction generator provides the data used throughout the experiments.

Exploratory analysis covers:

- Class imbalance.
- Transaction amount distributions.
- Customer transaction behavior.
- Temporal patterns.
- Fraud distribution across channels and devices.

### 2. Behavioral Feature Engineering

The project evaluates transaction-level and customer-history features, including:

| Feature | Description |
|---|---|
| `customer_history_count` | Number of previous customer transactions |
| `customer_avg_amount` | Historical average transaction amount |
| `amount_ratio` | Current amount relative to historical average |
| `transactions_last_1h` | Previous transactions within one hour |
| `transactions_last_24h` | Previous transactions within 24 hours |
| `amount_sum_last_24h` | Previous transaction amount within 24 hours |
| `time_since_last_transaction` | Time since the previous transaction |
| `device_transaction_count` | Previous transactions by customer and device |
| `channel_transaction_count` | Previous transactions by customer and channel |

Temporal features are constructed using historical information only. Transactions sharing the same customer and timestamp are handled together to avoid using simultaneous transactions as historical information.

### 3. Anomaly Detection

The main unsupervised approach uses **Isolation Forest**.

The model is trained without using the synthetic fraud target.

Anomaly scores are used to rank transactions and select a limited number of alerts for investigation.

The experimental configuration uses:

- 300 estimators.
- Automatic contamination setting.
- Standardized numerical features.
- One-hot encoding for categorical features.

### 4. Business Rules

Rule-based signals are also evaluated as a complementary detection mechanism.

The experimental rules explore:

- Unusually high transaction amounts relative to customer history.
- High absolute transaction amounts.
- Transactions occurring during selected nighttime hours with a new-device category.

These are synthetic experimental hypotheses, not actual business rules from a financial institution.

### 5. Temporal Validation

The dataset is divided chronologically into three partitions:

| Partition | Transactions | Synthetic frauds |
|---|---:|---:|
| Train | 30,181 | 286 |
| Validation | 9,899 | 93 |
| Final test | 9,920 | 89 |

The split uses unique timestamps to prevent transactions sharing the same timestamp from being separated across partitions.

The final test partition was kept untouched during model selection and evaluated only after the Enhanced configuration had been selected.

## Experimental Results

The validation experiments compare a baseline feature configuration against an enhanced configuration with additional device and channel behavioral history.

### Baseline vs. Enhanced

Results using `random_state=42`:

| Metric | Baseline | Enhanced |
|---|---:|---:|
| PR-AUC | 0.0231 | 0.0202 |
| ROC-AUC | 0.6424 | 0.6222 |
| Alerts at 1% | 99 | 99 |
| Synthetic frauds found | 4 | 5 |
| Precision@1% | 4.04% | 5.05% |
| Recall@1% | 4.30% | 5.38% |

The enhanced configuration identified one additional synthetic fraud within the same alert budget.

However, its overall ranking metrics were lower.

### Feature Ablation

Additional experiments evaluated different behavioral feature groups.

| Configuration | PR-AUC | ROC-AUC | Frauds in top 1% |
|---|---:|---:|---:|
| Baseline | 0.0231 | 0.6424 | 4 |
| Baseline + Interval | 0.0219 | 0.6389 | 3 |
| Baseline + Device/Channel | 0.0202 | 0.6222 | 5 |
| Baseline + Frequency | 0.0191 | 0.6291 | 4 |
| Baseline + 24h Amount | 0.0190 | 0.6272 | 3 |
| Baseline + All | 0.0156 | 0.6105 | 3 |

These results illustrate an important machine learning principle: adding more features does not necessarily improve model performance.

### Random Seed Stability

Five random seeds were evaluated.

| Metric | Baseline mean | Enhanced mean |
|---|---:|---:|
| PR-AUC | 0.0259 | 0.0213 |
| ROC-AUC | 0.6408 | 0.6127 |
| Precision@1% | 4.04% | 4.65% |
| Recall@1% | 4.30% | 4.95% |
| Frauds found | 4.0 | 4.6 |

The baseline achieved stronger average ranking metrics, while the enhanced configuration found more synthetic frauds on average within the fixed top-1% alert budget.

These results come from one fixed validation dataset and do not establish statistical significance or generalization across independent datasets.

### Final Test Evaluation

After selecting the Enhanced configuration using validation data, the model was retrained on Train + Validation and evaluated once on the untouched final test partition.

| Metric | Result |
|---|---:|
| Training transactions | 40,080 |
| Test transactions | 9,920 |
| Synthetic fraud cases in test | 89 |
| Alerts at 1% budget | 100 |
| Synthetic fraud cases found | 5 |
| Precision@1% | 5.00% |
| Recall@1% | 5.62% |
| PR-AUC | 0.0230 |
| ROC-AUC | 0.6585 |

The 100 alerts correspond to rounding up the 1% budget (99.2 transactions). The model identified 5 of the 89 synthetic fraud cases within those alerts. The result is limited and must be interpreted strictly within the synthetic data-generation process.

The Baseline was not evaluated on the final test partition, so these results do not establish that Enhanced outperforms Baseline on unseen data. The final test was used only to evaluate the selected configuration; no features or parameters were adjusted based on its results.

## Key Findings

- Unsupervised anomaly detection can be explored without relying on confirmed fraud labels during model training.
- Feature engineering must be validated empirically rather than assumed to improve performance.
- Ranking quality and performance under a fixed investigation budget are different evaluation objectives.
- A model may identify unusual behavior without identifying fraud.
- Alert prioritization should consider investigation capacity and operational feedback.
- Temporal validation is essential when historical behavior is used to construct features.

## Project Structure

```text
fraud-detection-platform/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
│   ├── experiments.md
│   ├── feature_engineering.md
│   ├── modeling_decisions.md
│   └── limitations.md
├── notebooks/
│   └── 01_eda.ipynb
├── scripts/
├── src/
│   └── fraud_detection/
│       ├── __init__.py
│       └── data.py
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## Documentation

Detailed technical documentation is available in the `docs/` directory:

- [Experimental Analysis](docs/experiments.md)
- [Feature Engineering](docs/feature_engineering.md)
- [Modeling Decisions](docs/modeling_decisions.md)
- [Limitations and Risks](docs/limitations.md)

## Installation

Clone the repository:

```bash
git clone https://github.com/leandrofusco/fraud-detection-platform.git
cd fraud-detection-platform
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Reproducibility and Continuous Integration

The project uses controlled random seeds for synthetic data generation and model experiments.

Chronological partitions and fixed validation procedures are used to support reproducible comparisons.

GitHub Actions runs the automated test suite on pushes to `main`, pull requests targeting `main`, and manual workflow dispatches. The CI workflow checks Python 3.10, 3.11 and 3.12 by installing the project with its development dependencies and running `python -m pytest tests/ -q`.

## Current Development Status

The project is under active development.

Completed work includes:

- Synthetic transaction generation.
- Exploratory data analysis.
- Temporal feature engineering.
- Chronological train, validation and test partitioning.
- Isolation Forest baseline.
- Business rule experiments.
- Feature ablation.
- Random seed stability analysis.
- Operational alert analysis.
- Technical experiment documentation.
- GitHub Actions CI workflow configured for Python 3.10, 3.11 and 3.12.

Further work includes:

- Refinement of the detection and alert prioritization pipeline.
- Additional testing and production-oriented architecture.
- Model explainability and monitoring.
- Reproducible execution and deployment workflows.

## Disclaimer

This repository is an independent educational and portfolio project.

All transaction data is synthetic. No proprietary data, source code or confidential information from any employer or financial institution is used.