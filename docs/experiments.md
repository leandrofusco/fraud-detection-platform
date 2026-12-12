# Experimental Analysis

## 1. Objective

Evaluate an unsupervised anomaly detection approach for transaction monitoring under a scenario of scarce and potentially incomplete fraud labels.

The objective is not to classify every transaction as fraudulent or legitimate. It is to prioritize unusual transactions for human investigation.

## 2. Dataset

The experiments use a synthetic dataset with:

- 50,000 transactions.
- 5,000 customers.
- 15 original columns.
- 468 synthetic fraud cases.
- Approximately 0.94% synthetic fraud prevalence.
- A 30-day observation period.

The synthetic target is used exclusively for retrospective evaluation. It is not used to train Isolation Forest.

## 3. Temporal split

The dataset was divided chronologically using unique timestamps, ensuring that transactions sharing the same customer and timestamp were not separated across partitions.

| Partition | Transactions | Frauds | Fraud rate |
|---|---:|---:|---:|
| Train | 30,181 | 286 | 0.948% |
| Validation | 9,899 | 93 | 0.939% |
| Final test | 9,920 | 89 | 0.897% |

The final test partition remains reserved for the final evaluation.

## 4. Baseline model

The baseline uses eight features:

- amount
- channel
- device
- customer_history_count
- customer_avg_amount
- amount_ratio
- hour
- day

Numeric variables are imputed using the median and standardized. Categorical variables are imputed using the most frequent value and one-hot encoded.

Isolation Forest configuration:

- n_estimators: 300
- contamination: auto
- random_state: 42 for the reference experiment
- n_jobs: -1

The anomaly score is defined as the negative of the Isolation Forest decision function. Higher values indicate greater anomaly.

## 5. Behavioral feature engineering

Seven additional features were evaluated:

- transactions_last_1h
- transactions_last_24h
- amount_sum_last_24h
- time_since_last_transaction
- device_transaction_count
- channel_transaction_count
- has_previous_transaction

The complete 15-feature configuration was called Enhanced.

## 6. Baseline vs. Enhanced

Validation results for random_state=42:

| Metric | Baseline | Enhanced |
|---|---:|---:|
| PR-AUC | 0.0231 | 0.0202 |
| ROC-AUC | 0.6424 | 0.6222 |
| Alerts at 1% | 99 | 99 |
| Synthetic frauds found | 4 | 5 |
| Precision@1% | 4.04% | 5.05% |
| Recall@1% | 4.30% | 5.38% |

The Enhanced configuration found one additional synthetic fraud among the top 1% of anomaly scores, without increasing the alert budget.

However, its overall ranking metrics were lower.

## 7. Feature ablation

| Configuration | Features | PR-AUC | ROC-AUC | Frauds in top 1% |
|---|---:|---:|---:|---:|
| Baseline | 8 | 0.0231 | 0.6424 | 4 |
| Baseline + Interval | 10 | 0.0219 | 0.6389 | 3 |
| Baseline + Device/Channel | 10 | 0.0202 | 0.6222 | 5 |
| Baseline + Frequency | 10 | 0.0191 | 0.6291 | 4 |
| Baseline + 24h Amount | 9 | 0.0190 | 0.6272 | 3 |
| Baseline + All | 15 | 0.0156 | 0.6105 | 3 |

Device and channel history was the only isolated feature group that improved the top-1% fraud count.

No behavioral feature group improved PR-AUC over the baseline in this experiment.

## 8. Random seed stability

Five seeds were evaluated: 7, 21, 42, 84 and 123.

| Metric | Baseline mean | Enhanced mean |
|---|---:|---:|
| PR-AUC | 0.0259 | 0.0213 |
| ROC-AUC | 0.6408 | 0.6127 |
| Precision@1% | 4.04% | 4.65% |
| Recall@1% | 4.30% | 4.95% |
| Frauds found | 4.0 | 4.6 |

The baseline found four synthetic frauds in every seed.

Enhanced found between four and six. It outperformed the baseline in two seeds and tied in three.

These experiments measure sensitivity to model randomness on one fixed validation partition. They do not establish generalization across independent datasets or time periods.

## 9. Operational analysis

For random_state=42, both models generated 99 alerts.

| Indicator | Baseline | Enhanced |
|---|---:|---:|
| Distinct customers alerted | 95 | 98 |
| Customers with multiple alerts | 4 | 1 |
| Synthetic frauds found | 4 | 5 |
| Alert precision | 4.04% | 5.05% |

The models shared 70 alerts. Each generated 29 alerts not selected by the other.

The Enhanced configuration therefore changed the composition of the alert queue while retaining the same alert budget.

### Minimum exposure analysis

A separate analysis considered customers with at least five transactions in validation.

Only 258 of 4,287 customers met this criterion.

| Indicator | Baseline | Enhanced |
|---|---:|---:|
| Eligible customers alerted | 14 | 17 |
| Alerts | 14 | 17 |
| Customers with multiple alerts | 0 | 0 |
| Mean alert rate among alerted customers | 17.82% | 17.68% |
| Median alert rate | 18.33% | 16.67% |
| 90th percentile | 20.00% | 20.00% |

This restricted analysis is descriptive and should not be interpreted as evidence of a statistically significant operational improvement.

## 10. Current interpretation

The baseline has better PR-AUC and ROC-AUC.

The Enhanced configuration has a modest advantage in the top-1% alert budget in the evaluated validation partition.

The two configurations remain candidates until the final test evaluation.

The final test evaluation is documented in Section 11.


## 11. Final Test Evaluation

After model selection using the validation partition, the Enhanced configuration
was retrained on Train + Validation and evaluated on the untouched final test set.

Configuration:
- Model: Isolation Forest
- Features: Baseline + device/channel behavioral history
- Random state: 42
- Estimators: 300
- Alert budget: 1%

### Final test results

| Metric | Result |
|---|---:|
| Training transactions | 40,080 |
| Test transactions | 9,920 |
| Synthetic frauds in test | 89 |
| Alerts generated | 100 |
| Synthetic frauds found in top 1% | 5 |
| Precision@1% | 0.0500 |
| Recall@1% | 0.0562 |
| PR-AUC | 0.0230 |
| ROC-AUC | 0.6585 |

The alert count is 100 because the 1% budget is rounded up from 99.2 transactions.

### Interpretation

The model identified 5 of the 89 synthetic fraud cases within the highest-ranked
100 transactions. This corresponds to a recall of 5.62% and a precision of 5%.

The ranking metrics indicate some separation between synthetic fraud and
non-fraud transactions, but the overall detection capability remains limited.

These results must be interpreted in the context of the synthetic data
generation process. They do not demonstrate real-world fraud detection
performance.

The final test was used only after model selection. No model parameters or
features were adjusted based on these results.

### Final experimental status

The Enhanced configuration is the selected candidate under the predefined
1% investigation-budget criterion. Its selection is based on validation results;
the final test provides an independent assessment of that selected configuration.

The final test was not used to compare or select between Baseline and Enhanced.
