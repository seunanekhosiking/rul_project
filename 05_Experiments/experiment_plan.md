# Experiment Plan

## Phase 1: FD001 Baselines

| Run ID | Dataset | Model | Purpose | Output |
| --- | --- | --- | --- | --- |
| E001 | FD001 | XGBoost | First tabular baseline | Completed: RMSE 16.8675, MAE 12.1346, Score 32826.6165 |
| E002 | FD001 | GRU | First temporal baseline | Completed: RMSE 10.4463, MAE 7.8584, Score 4634.6568 |
| E003 | FD001 | GRU-XGBoost | Residual correction test | Completed: RMSE 11.1038, MAE 7.8575, Score 7172.5710 |

## Phase 2: Sensitivity Analysis

Use one-parameter-at-a-time experiments after a strong default hybrid configuration is selected.

| Group | Parameter | Values |
| --- | --- | --- |
| GRU | sequence length | 20, 30, 40, 50, 60, 70, 80, 90, 100 |
| GRU | units | 16, 32, 64, 128, 256 |
| GRU | dropout | 0.0, 0.1, 0.2, 0.3, 0.5 |
| GRU | learning rate | 0.0001, 0.0005, 0.001, 0.005, 0.01 |
| XGBoost | learning rate | 0.01, 0.05, 0.1, 0.2, 0.3 |
| XGBoost | max depth | 3, 5, 7, 10, 15 |
| XGBoost | n estimators | 50, 100, 200, 300, 500, 1000 |
| XGBoost | subsample | 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 |

## Phase 3: Cross-Subset Robustness

Train and evaluate XGBoost, GRU, and GRU-XGBoost on FD001, FD002, FD003, and FD004.

## Phase 4: Deployment Evaluation

Measure model size, CPU inference latency, and accuracy change after pruning and dynamic INT8 quantisation.
