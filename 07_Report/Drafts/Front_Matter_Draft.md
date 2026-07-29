# A Novel Hybrid GRU-XGBoost Model for Remaining Useful Life Prediction on the NASA CMAPSS Turbofan Dataset with Parameter Sensitivity Analysis

**Student:** Khosi Mafanya  
**Student Number:** 19132379  
**Supervisor:** Prof. M. Sumbwanyambe  
**Department:** Electrical and Smart Systems Engineering  
**Institution:** University of South Africa  
**Draft Date:** July 2026

## Declaration

I declare that this research report is my own work and that all sources used or quoted have been indicated and acknowledged by means of complete references.

## Abstract

Remaining Useful Life (RUL) prediction is an important task in Prognostics and Health Management because it supports predictive maintenance, reduces unplanned downtime, and improves safety. This study investigates RUL prediction on the NASA CMAPSS turbofan engine dataset using XGBoost, Gated Recurrent Unit (GRU), and a two-stage GRU-XGBoost hybrid model. The hybrid model uses GRU for temporal RUL prediction and XGBoost for residual correction.

The study implements a reproducible Python workflow for data preprocessing, baseline modelling, hybrid modelling, sensitivity analysis, and official CMAPSS test-set evaluation. Validation experiments showed that GRU performed strongly across the CMAPSS subsets, especially by PHM08 Score. However, official test-set evaluation produced subset-dependent results: FD001 was metric-dependent, FD002 favoured XGBoost, FD003 favoured GRU, and FD004 was mixed. The hybrid model did not automatically outperform standalone GRU, but residual shrinkage showed useful trade-offs between average error and safety-weighted error. Sensitivity analysis showed that sequence length and GRU units significantly affect performance.

The findings demonstrate that RUL model selection depends on metric choice, dataset complexity, and hyperparameter configuration. The study concludes that hybrid residual correction must be tuned carefully and should not be assumed superior without multi-metric and cross-subset evaluation.

## Acknowledgements

I would like to thank my supervisor, Prof. M. Sumbwanyambe, for guidance during the research process. I also acknowledge the University of South Africa for the academic environment in which this work was developed.

## List of Abbreviations

| Abbreviation | Meaning |
| --- | --- |
| CMAPSS | Commercial Modular Aero-Propulsion System Simulation |
| FD | Fault Data subset |
| GRU | Gated Recurrent Unit |
| MAE | Mean Absolute Error |
| PHM | Prognostics and Health Management |
| RMSE | Root Mean Square Error |
| RUL | Remaining Useful Life |
| XGBoost | Extreme Gradient Boosting |

## Table of Contents

1. Introduction  
2. Literature Review  
3. Methodology  
4. Implementation  
5. Results  
6. Discussion  
7. Conclusion and Future Work  
8. References

## List of Figures

| Figure | Description | File |
| --- | --- | --- |
| Figure 5.1 | GRU sequence-length sensitivity on FD001 | `06_Results/Figures/sensitivity_gru_sequence_length_FD001.png` |
| Figure 5.2 | GRU-units sensitivity on FD001 | `06_Results/Figures/sensitivity_gru_units_FD001.png` |

## List of Tables

Key tables are embedded in Chapters 3, 5, and 7.
