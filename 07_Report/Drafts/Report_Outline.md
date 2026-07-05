# Final Report Draft Outline

## Title

A Novel Hybrid GRU-XGBoost Model for Remaining Useful Life Prediction on the NASA CMAPSS Turbofan Dataset with Parameter Sensitivity Analysis

## Chapter 1: Introduction

- Background to predictive maintenance and RUL prediction.
- Problem statement: need for accurate, robust, and deployable RUL models.
- Research gap: limited systematic evaluation of GRU-XGBoost for turbofan RUL, limited parameter sensitivity analysis, limited cross-subset robustness analysis, and limited edge deployment evaluation.
- Research questions RQ1-RQ4.
- Research objectives Obj1-Obj7.
- Scope and delimitations.
- Report structure.

## Chapter 2: Literature Review

- CMAPSS benchmark dataset.
- Deep learning models for RUL prediction.
- GRU-based RUL models.
- XGBoost and tree-based RUL models.
- Hybrid models for RUL prediction.
- Parameter sensitivity and uncertainty in RUL.
- Edge deployment and compression.
- Summary of gaps addressed by this study.

## Chapter 3: Methodology

- Dataset description: FD001-FD004.
- RUL target construction and RUL cap.
- Preprocessing and feature scaling.
- Train/validation/test protocol.
- XGBoost baseline.
- GRU baseline.
- Proposed GRU-XGBoost residual correction model.
- Hyperparameter optimisation.
- Sensitivity analysis design.
- Cross-subset robustness evaluation.
- Compression and latency evaluation.
- Evaluation metrics: RMSE, MAE, PHM08 Score.
- Reproducibility protocol.

## Chapter 4: Implementation

- Software environment.
- Project structure.
- Data pipeline implementation.
- Model implementation.
- Experiment tracking.
- Hardware used for training and latency tests.

## Chapter 5: Results

- FD001 baseline comparison.
- Hybrid model performance.
- Residual correction and shrinkage trade-off: RMSE/MAE improve with partial correction, but PHM08 Score remains best for plain GRU on FD001.
- Sensitivity analysis plots and tables.
- GRU sequence-length sensitivity: 80 cycles gave the best FD001 RMSE, MAE, and PHM08 Score.
- GRU-units sensitivity: 128 units gave the best RMSE/MAE, while 64 units gave the best PHM08 Score.
- FD001-FD004 robustness comparison.
- Metric-dependent ranking on FD004: XGBoost gives lower RMSE/MAE, but GRU gives lower PHM08 Score.
- Compression and inference latency results.
- Statistical or practical significance discussion.

## Chapter 6: Discussion

- Interpretation of RQ1-RQ4.
- Comparison with literature.
- Practical implications for PHM deployment.
- Limitations.
- Threats to validity.

## Chapter 7: Conclusion and Future Work

- Summary of contributions.
- Final answer to each research question.
- Recommendations for future research.

## Appendices

- Sensor descriptions.
- Hyperparameter grids.
- Full result tables.
- Key source code excerpts.
- Ethics or reproducibility statement if required.
