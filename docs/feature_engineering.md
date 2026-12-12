# Feature Engineering

## 1. Objective

Create transaction-level features that describe the transaction itself and the customer's historical behavior.

All behavioral features must use information available strictly before the transaction timestamp.

## 2. Original features

| Feature | Description |
|---|---|
| amount | Transaction amount |
| channel | Transaction channel |
| device | Device category |
| customer_history_count | Number of previous customer transactions |
| customer_avg_amount | Average amount of previous customer transactions |
| amount_ratio | Current amount divided by previous customer average |
| hour | Transaction hour |
| day | Day of the observation period |

## 3. Excluded fields

| Field | Reason |
|---|---|
| transaction_id | Identifier, not behavioral signal |
| customer_id | Identifier; not directly used as a model feature |
| timestamp | Used for temporal ordering and validation |
| fraud_probability | Synthetic label-generation metadata; potential target leakage |
| is_fraud | Evaluation target, never a model feature |
| is_night | Redundant with hour in the initial feature set |
| is_new_device | Initially redundant with the device category and not a true customer-device novelty measure |

## 4. Behavioral features

| Feature | Description |
|---|---|
| transactions_last_1h | Previous transactions by the customer in the preceding hour |
| transactions_last_24h | Previous transactions by the customer in the preceding 24 hours |
| amount_sum_last_24h | Previous transaction amount sum in the preceding 24 hours |
| time_since_last_transaction | Minutes since the customer's previous transaction |
| device_transaction_count | Previous transactions by the same customer and device |
| channel_transaction_count | Previous transactions by the same customer and channel |
| has_previous_transaction | Indicates whether a previous transaction exists |

## 5. Temporal correctness

Transactions from the same customer with the same timestamp must not influence one another.

The temporal aggregation therefore operates on customer-timestamp groups and uses only strictly earlier timestamps.

For rolling windows, the current timestamp is excluded.

This prevents simultaneous transactions from being treated as historical information.

## 6. Missing history

For customers without previous transactions:

- Count and amount aggregates are initialized to zero.
- has_previous_transaction is set to zero.
- time_since_last_transaction remains missing.

The missing time interval is not replaced with an arbitrary duration. Imputation is performed within the model preprocessing pipeline.

## 7. Feature evaluation

The behavioral features were evaluated through ablation experiments.

The device/channel history group improved the number of synthetic frauds found in the top 1% of alerts from four to five in the seed-42 validation experiment.

However, the group did not improve PR-AUC or ROC-AUC.

The full behavioral feature set reduced all evaluated ranking metrics relative to the baseline.

## 8. Known limitations

The current synthetic generator defines is_new_device as a device category different from "known". It does not represent actual device novelty for a specific customer.

A future generator revision should model customer-device history explicitly, while preserving strict temporal causality.

Feature importance or predictive contribution should not be interpreted as causal evidence.
