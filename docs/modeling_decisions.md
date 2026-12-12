# Modeling Decisions

## 1. Problem framing

The project treats fraud detection as an anomaly detection and investigation-prioritization problem.

This framing is appropriate for scenarios where confirmed fraud labels are scarce or incomplete.

An anomaly is not necessarily fraud. A transaction without an alert is not necessarily legitimate.

## 2. Why Isolation Forest?

Isolation Forest provides an unsupervised anomaly-ranking approach that does not require confirmed fraud labels during training.

The model is used to prioritize transactions for review, not to establish fraud with certainty.

## 3. Why retain a baseline?

The baseline provides a simpler reference configuration with eight features.

It achieved better PR-AUC and ROC-AUC than the Enhanced configuration in the evaluated experiments.

Keeping a baseline allows behavioral feature groups to be assessed against a stable reference.

## 4. Why evaluate device and channel history?

The device/channel feature group found five synthetic frauds in the top 1% of validation alerts, compared with four for the baseline, using random_state=42.

The result motivated additional stability and operational analysis.

It does not establish that device/channel history is universally superior.

## 5. Why not use every behavioral feature?

The full 15-feature configuration reduced PR-AUC from 0.0231 to 0.0156 and ROC-AUC from 0.6424 to 0.6105 in the seed-42 validation experiment.

Feature addition is therefore treated as an empirical decision, not an automatic improvement.

## 6. Alert budget

The top 1% of anomaly scores was used as an experimental alert budget.

This corresponds to 99 alerts in the 9,899-transaction validation partition.

The 1% threshold is an experimental operational constraint, not a universal production threshold.

A production threshold would need to reflect investigation capacity, costs, risk appetite and observed feedback.

## 7. Current candidate configurations

### Baseline

Preferred reference for overall ranking quality.

### Enhanced

Alternative candidate for a constrained top-1% alert budget.

The Enhanced configuration found more synthetic frauds on average across the five seeds, but its PR-AUC and ROC-AUC means were lower.

Neither configuration has been declared the final model.

## 8. Final evaluation policy

The final test partition must remain untouched until model and feature selection are complete.

No further model selection or threshold tuning should be performed using final test results.

The final evaluation should report ranking metrics and operational alert metrics together.


## 9. Final Model Selection and Test Evaluation

The Enhanced configuration was selected based on validation results and the
predefined objective of maximizing synthetic fraud cases found within a fixed
1% alert budget.

The selection was made before evaluating the final test partition.

The selected configuration was retrained using Train + Validation, without
using fraud labels during Isolation Forest training.

### Final test outcome

- 9,920 test transactions.
- 89 synthetic fraud cases.
- 100 alerts at the 1% budget.
- 5 synthetic fraud cases found.
- Precision@1%: 5.00%.
- Recall@1%: 5.62%.
- PR-AUC: 0.0230.
- ROC-AUC: 0.6585.

The final test results are reported as an independent evaluation of the
selected configuration. They are not used to revise the model selection.

The result does not establish superiority over the Baseline on the final test,
because the Baseline was not evaluated on this reserved partition.
