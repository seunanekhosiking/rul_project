# Chapter 3: Methodology

## 3.1 Introduction

This chapter describes the methodology used to evaluate Remaining Useful Life (RUL) prediction models on the NASA CMAPSS turbofan engine degradation dataset. The study follows a reproducible experimental workflow consisting of data acquisition, preprocessing, baseline model development, hybrid model development, parameter sensitivity analysis, and cross-subset robustness evaluation. The main models evaluated are a standalone XGBoost regressor, a standalone Gated Recurrent Unit (GRU) neural network, and a two-stage GRU-XGBoost hybrid model.

The methodology is designed to answer the research questions by comparing predictive accuracy, safety-weighted prediction quality, robustness across CMAPSS subsets, and sensitivity to important model hyperparameters.

![Figure 3.1: Research methodology workflow from CMAPSS acquisition to reporting](../../06_Results/Figures/methodology_workflow.png)

## 3.2 Dataset

The study uses the NASA Commercial Modular Aero-Propulsion System Simulation (CMAPSS) dataset. CMAPSS contains simulated run-to-failure trajectories for turbofan engines. Each engine unit is observed over multiple operating cycles until failure. Each row contains the engine unit number, cycle number, three operational settings, and twenty-one sensor measurements.

Four CMAPSS subsets were used:

| Subset | Operating Conditions | Fault Modes | Complexity |
| --- | ---: | ---: | --- |
| FD001 | 1 | 1 | Low |
| FD002 | 6 | 1 | Medium |
| FD003 | 1 | 2 | Medium-high |
| FD004 | 6 | 2 | High |

These subsets allow the study to evaluate model behaviour under increasing operational and fault complexity.

![Figure 3.2: CMAPSS subset complexity in terms of operating conditions and fault modes](../../06_Results/Figures/cmapss_subset_complexity.png)

## 3.3 Data Acquisition and Organisation

The CMAPSS dataset was downloaded using a reproducible Python script. The downloaded NASA archive contains a nested compressed file, so the extraction procedure recursively extracts nested zip files and copies the CMAPSS text files into the raw data directory.

The project stores data in the following structure:

| Directory | Purpose |
| --- | --- |
| `03_Data/Raw` | Original CMAPSS text files |
| `03_Data/Processed` | Preprocessed train and validation files |
| `06_Results/Tables` | Metrics, result tables, and report summaries |
| `06_Results/Figures` | Sensitivity plots and visual outputs |

## 3.4 RUL Target Construction

For each training trajectory, RUL was calculated as the difference between the engine unit's final observed cycle and the current cycle:

```text
RUL = max_cycle_for_engine - current_cycle
```

The RUL value was capped at 125 cycles. This capped target is commonly used in CMAPSS studies because early-life degradation is often weak or not clearly observable, and an uncapped RUL target can make the model overemphasise long early-life horizons.

## 3.5 Preprocessing

Each CMAPSS subset was loaded using the following columns:

- engine unit number
- cycle number
- operational settings 1-3
- sensor measurements 1-21

The preprocessing procedure consisted of:

1. Loading the selected CMAPSS subset.
2. Constructing the capped RUL target.
3. Splitting engine units into training and validation sets.
4. Standardising feature columns using `StandardScaler`.
5. Saving processed tabular files for reproducible experiments.

The split was performed by engine unit rather than by individual rows. This prevents cycles from the same engine appearing in both training and validation sets, reducing leakage between train and validation data.

The processed row counts were:

| Subset | Training Rows | Validation Rows |
| --- | ---: | ---: |
| FD001 | 16561 | 4070 |
| FD002 | 43464 | 10295 |
| FD003 | 20012 | 4708 |
| FD004 | 49294 | 11955 |

## 3.6 Evaluation Metrics

Three metrics were used to evaluate model performance: Root Mean Square Error (RMSE), Mean Absolute Error (MAE), and the PHM08 asymmetric scoring function.

RMSE penalises large prediction errors more strongly than smaller errors:

```text
RMSE = sqrt(mean((actual - predicted)^2))
```

MAE measures average absolute error in cycles:

```text
MAE = mean(abs(actual - predicted))
```

The PHM08 Score is an asymmetric metric commonly used for CMAPSS RUL prediction. It penalises prediction errors differently depending on whether the model predicts too much or too little remaining life. This is important in prognostics because late maintenance recommendations may carry higher safety risk than conservative early predictions.

In this study, lower values are better for all three metrics.

## 3.7 XGBoost Baseline

The first baseline model was an XGBoost regressor trained on tabular cycle-level features. The input features consisted of the three operational settings and twenty-one sensor measurements after standardisation. The target variable was capped RUL.

The XGBoost baseline used the following initial configuration:

| Hyperparameter | Value |
| --- | ---: |
| `n_estimators` | 300 |
| `max_depth` | 6 |
| `learning_rate` | 0.05 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `objective` | `reg:squarederror` |

This baseline provides a non-sequential comparison model. Since XGBoost receives each cycle as a tabular input, it does not explicitly model temporal dependencies across cycles.

## 3.8 GRU Baseline

The GRU baseline was implemented as a sequence model. For each engine trajectory, sliding windows of sensor and operational-setting values were generated. Each input sequence was paired with the RUL value at the final cycle of the window.

The initial GRU architecture was:

| Layer | Configuration |
| --- | --- |
| Input | `(sequence_length, number_of_features)` |
| GRU | 64 units, dropout 0.2 |
| Dense | 32 units, ReLU activation |
| Output | 1 unit, linear RUL prediction |

The model used the Adam optimiser with a learning rate of 0.001 and mean squared error loss. Early stopping monitored validation loss and restored the best weights. Random seeds were fixed to improve reproducibility.

The initial sequence length was 50 cycles. Later sensitivity analysis varied this value.

## 3.9 GRU-XGBoost Hybrid Model

The proposed hybrid model was implemented as a two-stage residual correction architecture.

Stage 1 used the GRU model to generate an initial RUL prediction:

```text
y_gru = GRU(sequence_window)
```

Stage 2 used XGBoost to model the residual error of the GRU:

```text
residual = actual_RUL - y_gru
```

The XGBoost residual model received the current-cycle tabular features together with the GRU prediction. The final hybrid prediction was calculated as:

```text
y_hybrid = y_gru + predicted_residual
```

This design tests whether a tree-based model can correct nonlinear residual patterns left by the sequence model.

## 3.10 Residual Tuning and Shrinkage

Initial experiments showed that full residual correction could reduce average error slightly while increasing PHM08 Score. Therefore, an additional residual shrinkage experiment was conducted.

Residual shrinkage applies only a proportion of the predicted residual:

```text
y_hybrid = y_gru + alpha * predicted_residual
```

The tested shrinkage values were:

```text
0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00
```

This experiment evaluates how strongly the residual model should be trusted and whether partial correction improves the balance between RMSE, MAE, and PHM08 Score.

## 3.11 Parameter Sensitivity Analysis

Parameter sensitivity analysis was conducted to determine how key hyperparameters affect model performance. The first sensitivity experiments focused on the GRU model because it was the strongest baseline by PHM08 Score.

The sequence-length experiment tested:

```text
20, 30, 40, 50, 60, 70, 80
```

The GRU-units experiment fixed sequence length at the best observed value of 80 cycles and tested:

```text
16, 32, 64, 128
```

Each configuration was evaluated using RMSE, MAE, and PHM08 Score on the FD001 validation split. Results were saved in JSON, CSV, and plot formats for reproducibility and reporting.

## 3.12 Cross-Subset Robustness Evaluation

To evaluate robustness, XGBoost and GRU baselines were trained and evaluated on all four CMAPSS subsets: FD001, FD002, FD003, and FD004.

The purpose of this evaluation was to determine whether model rankings remain consistent as dataset complexity increases. FD002 and FD004 introduce multiple operating conditions, while FD003 and FD004 introduce multiple fault modes.

Model performance was compared across:

- low complexity: FD001
- multiple operating conditions: FD002
- multiple fault modes: FD003
- multiple operating conditions and multiple fault modes: FD004

## 3.13 Reproducibility

The project uses a script-based workflow to support reproducibility. All major steps are executed through Python scripts stored under `09_Code/Scripts`.

Key reproducibility measures include:

- fixed random seed where applicable
- saved processed datasets
- saved JSON and CSV result files
- saved model files for trained baselines
- explicit dependency list in `requirements.txt`
- generated report summaries from recorded results

## 3.14 Summary

This methodology provides a structured approach for comparing tabular, sequential, and hybrid RUL prediction models. XGBoost establishes a non-sequential baseline, GRU evaluates temporal sequence modelling, and the GRU-XGBoost hybrid tests residual correction. Sensitivity analysis examines the effect of GRU hyperparameters, while cross-subset evaluation tests robustness under increasing CMAPSS complexity.
