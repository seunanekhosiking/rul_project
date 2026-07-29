# Chapter 4: Implementation

## 4.1 Introduction

This chapter describes the practical implementation of the RUL prediction system. The implementation follows the methodology described in Chapter 3 and converts the research design into executable scripts, reusable Python modules, generated datasets, trained models, and recorded experimental outputs.

The implementation was designed around reproducibility. Each major stage of the project can be executed from a script, and generated outputs are stored in predictable project folders. This makes it possible to repeat preprocessing, rerun model training, regenerate result tables, and update report summaries as new experiments are completed.

## 4.2 Development Environment

The project was implemented in Python 3.11 on Windows. The main Python libraries used were:

| Library | Purpose |
| --- | --- |
| `pandas` | Loading, cleaning, and saving tabular CMAPSS data |
| `numpy` | Numerical operations |
| `scikit-learn` | Data splitting and feature scaling |
| `xgboost` | XGBoost baseline and residual correction model |
| `tensorflow` | GRU neural network implementation |
| `matplotlib` | Sensitivity-analysis plots |
| `joblib` | Saving XGBoost models |

Dependencies were recorded in `requirements.txt` to support environment recreation.

## 4.3 Project Structure

The implementation uses the following main folders:

| Folder | Description |
| --- | --- |
| `03_Data/Raw` | Raw CMAPSS data files extracted from the NASA archive |
| `03_Data/Processed` | Processed train and validation CSV files |
| `04_Model_Development` | Saved trained model files |
| `05_Experiments` | Experiment planning and tracking |
| `06_Results/Figures` | Generated plots |
| `06_Results/Tables` | JSON, CSV, and Markdown result summaries |
| `07_Report/Drafts` | Draft report chapters |
| `09_Code/Scripts` | Executable experiment scripts |
| `09_Code/src/rul_project` | Reusable project modules |

This structure separates raw data, processed data, executable code, results, and report drafts.

## 4.4 Reusable Code Modules

Reusable functionality was placed under `09_Code/src/rul_project`.

| Module | Main Function |
| --- | --- |
| `config.py` | Project paths, CMAPSS column names, constants, and directory creation |
| `data.py` | CMAPSS loading, RUL construction, train-validation splitting, and feature scaling |
| `features.py` | Sequence-window generation for GRU models |
| `metrics.py` | RMSE, MAE, PHM08 Score, and metric report generation |

Separating these utilities from the experiment scripts reduces duplication and makes the implementation easier to maintain.

## 4.5 Data Download and Extraction

The dataset was downloaded using:

```text
09_Code/Scripts/download_cmapss.py
```

The NASA archive contains a nested compressed file. The download script handles this by extracting the outer archive, detecting nested zip files, extracting them, and copying the CMAPSS text files into `03_Data/Raw`.

After extraction, the raw directory contains files such as:

```text
train_FD001.txt
train_FD002.txt
train_FD003.txt
train_FD004.txt
```

## 4.6 Preprocessing Implementation

Preprocessing was executed using:

```text
09_Code/Scripts/preprocess_cmapss.py
```

The script accepts a subset argument, for example:

```text
python 09_Code/Scripts/preprocess_cmapss.py --subset FD001
```

For each subset, the script:

1. Loads the raw CMAPSS training file.
2. Assigns descriptive column names.
3. Calculates capped RUL values.
4. Splits data by engine unit into training and validation sets.
5. Fits a `StandardScaler` on the training features.
6. Applies the scaler to training and validation features.
7. Saves the processed files to `03_Data/Processed/<subset>`.

The generated files are:

```text
train_tabular.csv
validation_tabular.csv
```

## 4.7 XGBoost Baseline Implementation

The XGBoost baseline was implemented in:

```text
09_Code/Scripts/train_xgboost_baseline.py
```

The script loads the processed tabular training and validation files for the chosen subset. It trains an `XGBRegressor` using standardised operational settings and sensor measurements as input features. The trained model is saved under:

```text
04_Model_Development/XGBoost
```

The validation metrics are saved as JSON files in:

```text
06_Results/Tables
```

The XGBoost baseline was run on FD001, FD002, FD003, and FD004.

## 4.8 GRU Baseline Implementation

The GRU baseline was implemented in:

```text
09_Code/Scripts/train_gru_baseline.py
```

This script converts processed tabular data into sliding windows using the sequence-generation utilities in `features.py`. Each sequence consists of a fixed number of cycles, and the target is the RUL at the final cycle of the sequence.

The GRU model consists of:

1. an input layer,
2. a GRU layer,
3. a dense hidden layer,
4. a single linear output neuron.

The model is trained with the Adam optimiser and early stopping. After training, validation predictions are evaluated using RMSE, MAE, and PHM08 Score. The trained Keras model is saved under:

```text
04_Model_Development/GRU
```

The GRU baseline was run on FD001, FD002, FD003, and FD004.

## 4.9 GRU-XGBoost Hybrid Implementation

The first hybrid model was implemented in:

```text
09_Code/Scripts/train_hybrid_gru_xgboost.py
```

The hybrid implementation has two stages.

![Figure 4.1: Implemented two-stage GRU-XGBoost residual correction architecture](../../06_Results/Figures/hybrid_architecture.png)

In the first stage, a GRU model is trained to predict RUL from sequence windows. The GRU produces an initial prediction for each sequence.

In the second stage, XGBoost is trained to predict the residual error:

```text
residual = actual_RUL - GRU_prediction
```

The residual model receives the final-cycle tabular features and the GRU prediction as inputs. The final hybrid prediction is:

```text
hybrid_prediction = GRU_prediction + predicted_residual
```

The hybrid model was initially evaluated on FD001.

## 4.10 Hybrid Tuning and Residual Shrinkage

Two additional scripts were implemented to investigate why the initial hybrid did not improve PHM08 Score.

The residual XGBoost tuning script is:

```text
09_Code/Scripts/tune_hybrid_residual_xgboost.py
```

This script trains one GRU stage and then evaluates several conservative XGBoost residual configurations.

The residual shrinkage script is:

```text
09_Code/Scripts/tune_hybrid_residual_shrinkage.py
```

This script applies different shrinkage values to the predicted residual:

```text
hybrid_prediction = GRU_prediction + alpha * predicted_residual
```

The shrinkage experiment tested values from 0.00 to 1.00. This implementation allowed the study to identify how residual correction strength affects RMSE, MAE, and PHM08 Score.

## 4.11 Sensitivity Analysis Implementation

Two GRU sensitivity-analysis scripts were implemented.

The sequence-length sensitivity script is:

```text
09_Code/Scripts/sensitivity_gru_sequence_length.py
```

It evaluates sequence lengths:

```text
20, 30, 40, 50, 60, 70, 80
```

The GRU-units sensitivity script is:

```text
09_Code/Scripts/sensitivity_gru_units.py
```

It fixes sequence length at 80 cycles and evaluates:

```text
16, 32, 64, 128
```

Both scripts save:

- JSON result summaries,
- CSV result tables,
- PNG sensitivity plots.

The generated plots are stored in:

```text
06_Results/Figures
```

## 4.12 Result Summary Generation

A report-summary script was implemented:

```text
09_Code/Scripts/make_results_summary.py
```

This script creates a Markdown summary of the main experimental findings and writes it to:

```text
06_Results/Tables/chapter_5_results_summary_draft.md
```

This keeps the report draft aligned with the experimental outputs and reduces the chance of copying incorrect metric values manually.

## 4.13 Implementation Outputs

The implementation produced the following main output types:

| Output Type | Location |
| --- | --- |
| Processed datasets | `03_Data/Processed` |
| Trained XGBoost models | `04_Model_Development/XGBoost` |
| Trained GRU models | `04_Model_Development/GRU` |
| Hybrid model components | `04_Model_Development/Hybrid` |
| Metric JSON files | `06_Results/Tables` |
| Sensitivity CSV files | `06_Results/Tables` |
| Sensitivity plots | `06_Results/Figures` |
| Report drafts | `07_Report/Drafts` |

## 4.14 Summary

The implementation converted the approved research design into a reproducible Python workflow. Scripts were created for downloading and extracting the dataset, preprocessing CMAPSS subsets, training XGBoost and GRU baselines, evaluating the GRU-XGBoost hybrid, tuning residual correction, running sensitivity analysis, and generating report-ready summaries. The implementation provides a traceable link between the methodology, the experimental results, and the final report.
