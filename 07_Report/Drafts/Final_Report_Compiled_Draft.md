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

---

# Chapter 1: Introduction

## 1.1 Background

Remaining Useful Life (RUL) prediction is a major task in Prognostics and Health Management (PHM). RUL prediction estimates how long a machine, component, or system can continue operating before failure. Accurate RUL prediction supports predictive maintenance, reduces unplanned downtime, improves equipment availability, and helps maintenance engineers make safer and more cost-effective decisions.

In modern industrial systems, large volumes of sensor data are collected from machines during operation. These data streams provide an opportunity to detect degradation patterns before failure occurs. However, RUL prediction remains challenging because degradation is often nonlinear, time-dependent, and affected by operating conditions and fault modes.

Aircraft turbofan engines are a common benchmark system for RUL prediction research. Their degradation behaviour is complex, and failures can have serious safety and economic consequences. For this reason, the NASA CMAPSS turbofan engine degradation dataset is widely used to evaluate RUL prediction models.

## 1.2 Problem Statement

Although machine learning and deep learning models have been widely applied to RUL prediction, several challenges remain.

First, many models are evaluated only on simple benchmark subsets, especially FD001, without fully considering how performance changes under more complex operating conditions and fault modes.

Second, hybrid models are often assumed to improve prediction performance because they combine the strengths of different algorithms. However, hybridisation does not guarantee better performance, especially when safety-weighted metrics such as the PHM08 Score are considered.

Third, hyperparameter choices such as sequence length, GRU units, and residual correction strength can strongly affect model behaviour. Without sensitivity analysis, it is difficult to know whether a reported result is robust or simply the result of a favourable parameter choice.

This study addresses these issues by evaluating standalone XGBoost, standalone GRU, and a GRU-XGBoost hybrid model for RUL prediction on the NASA CMAPSS dataset. It also investigates parameter sensitivity and cross-subset robustness.

## 1.3 Research Aim

The aim of this research is to develop and evaluate a GRU-XGBoost hybrid model for Remaining Useful Life prediction on the NASA CMAPSS turbofan engine dataset, and to compare its performance with standalone GRU and XGBoost baselines under different metrics, hyperparameter settings, and dataset complexities.

## 1.4 Research Objectives

The objectives of this study are:

1. To download, preprocess, and prepare the NASA CMAPSS FD001-FD004 datasets for RUL prediction.
2. To implement and evaluate a standalone XGBoost baseline.
3. To implement and evaluate a standalone GRU baseline.
4. To implement and evaluate a two-stage GRU-XGBoost residual correction hybrid.
5. To analyse residual correction and shrinkage behaviour in the hybrid model.
6. To conduct GRU parameter sensitivity analysis, focusing on sequence length and number of GRU units.
7. To compare XGBoost and GRU robustness across FD001, FD002, FD003, and FD004.
8. To produce reproducible scripts, result files, plots, and report-ready summaries.

## 1.5 Research Questions

The study is guided by the following research questions:

**RQ1:** How does the proposed two-stage GRU-XGBoost hybrid model compare with standalone GRU and standalone XGBoost baselines for RUL prediction on the NASA CMAPSS FD001 subset?

**RQ2:** How does predictive performance change as key hyperparameters are varied, especially GRU sequence length, GRU units, and residual correction strength?

**RQ3:** Does the relative performance of XGBoost and GRU differ across the four CMAPSS subsets FD001-FD004?

**RQ4:** What is the impact of post-training compression and quantisation on prediction accuracy and inference latency?

At the current stage of the project, RQ1-RQ3 have been experimentally investigated. RQ4 remains future work.

## 1.6 Scope of the Study

This study focuses on data-driven RUL prediction using the NASA CMAPSS turbofan engine degradation dataset. The main experimental focus is on XGBoost, GRU, and GRU-XGBoost hybrid models.

The study includes:

- CMAPSS FD001-FD004 preprocessing,
- capped RUL target construction,
- XGBoost baseline modelling,
- GRU sequence modelling,
- GRU-XGBoost residual correction,
- residual shrinkage analysis,
- GRU sequence-length sensitivity,
- GRU-units sensitivity,
- cross-subset robustness evaluation.

The current stage does not yet include official test-set benchmarking, pruning, quantisation, or latency evaluation. These are identified as future work.

## 1.7 Significance of the Study

This study is significant because it does not only compare model accuracy. It also examines how model behaviour changes under different metrics and hyperparameter settings.

The results show that GRU models are strong for safety-weighted RUL prediction across CMAPSS subsets. The study also shows that GRU-XGBoost residual correction can improve average error metrics but may worsen PHM08 Score. This is important for PHM applications because a model with lower average error is not necessarily safer for maintenance decision-making.

The parameter sensitivity results provide practical guidance for configuring GRU models. In particular, sequence length and number of GRU units were shown to affect performance significantly.

## 1.8 Research Method Overview

The research followed a script-based experimental workflow.

First, the CMAPSS dataset was downloaded and extracted. Then, each subset was preprocessed by constructing capped RUL targets, splitting by engine unit, and standardising the feature columns.

Second, XGBoost and GRU baseline models were trained and evaluated. XGBoost used tabular cycle-level features, while GRU used sliding windows of sensor and operating-condition sequences.

Third, a GRU-XGBoost hybrid was implemented. The GRU generated initial RUL predictions, and XGBoost was trained to predict the residual error. Additional residual tuning and shrinkage experiments were performed to study correction behaviour.

Fourth, sensitivity analysis was performed for GRU sequence length and GRU units. Finally, XGBoost and GRU were compared across FD001-FD004.

## 1.9 Structure of the Report

The remainder of the report is organised as follows:

Chapter 2 presents the literature review on RUL prediction, CMAPSS, GRU models, XGBoost, hybrid models, sensitivity analysis, and deployment considerations.

Chapter 3 describes the research methodology, including dataset preparation, target construction, model design, evaluation metrics, and experimental protocol.

Chapter 4 explains the practical implementation of the project, including scripts, modules, data folders, models, and result outputs.

Chapter 5 presents the experimental results.

Chapter 6 discusses the meaning of the results, including implications, limitations, and threats to validity.

Chapter 7 concludes the study and presents future work.

## 1.10 Summary

This chapter introduced the research problem, aim, objectives, questions, scope, significance, and report structure. The study investigates RUL prediction on the NASA CMAPSS dataset using XGBoost, GRU, and a GRU-XGBoost hybrid model. The central focus is not only predictive accuracy but also parameter sensitivity, metric-dependent behaviour, and robustness across dataset complexity.

---

# Chapter 2: Literature Review

## 2.1 Introduction

This chapter reviews literature related to Remaining Useful Life (RUL) prediction, the NASA CMAPSS turbofan engine dataset, deep learning models for prognostics, XGBoost-based approaches, hybrid RUL prediction models, parameter sensitivity analysis, and deployment considerations [1]-[8]. The purpose of the chapter is to position the present study within existing research and to identify the gap addressed by the GRU-XGBoost hybrid investigation.

The chapter shows that although deep learning methods have improved RUL prediction performance, several issues remain. These include limited systematic evaluation of GRU-XGBoost residual hybrid models for turbofan RUL prediction, limited parameter sensitivity analysis, inconsistent cross-subset evaluation across FD001-FD004, and limited consideration of deployment constraints.

## 2.2 Remaining Useful Life Prediction and Predictive Maintenance

Remaining Useful Life prediction is a central task in Prognostics and Health Management. RUL describes the estimated time or number of operating cycles remaining before a component or system reaches failure. Accurate RUL prediction supports condition-based maintenance and predictive maintenance by allowing maintenance actions to be planned before unexpected failure occurs [1]-[5].

Traditional maintenance strategies include corrective maintenance, where action is taken after failure, and preventive maintenance, where maintenance is scheduled at fixed intervals. Predictive maintenance improves on these approaches by using sensor data and degradation models to estimate actual asset condition. In industries such as aviation, energy, transport, and manufacturing, predictive maintenance can reduce downtime, improve safety, and lower maintenance costs [1], [3], [4].

RUL prediction is difficult because degradation is often nonlinear and affected by operating conditions, fault modes, noise, and sensor variability. As a result, data-driven models have become popular because they can learn patterns directly from historical run-to-failure data [2], [5].

## 2.3 The NASA CMAPSS Dataset

The NASA Commercial Modular Aero-Propulsion System Simulation dataset is one of the most widely used benchmarks for turbofan engine RUL prediction. The dataset contains simulated degradation trajectories for multiple turbofan engines. Each engine begins operation with different initial conditions and is observed over time until failure [6], [7].

Each record contains:

- engine unit number,
- cycle number,
- three operational settings,
- twenty-one sensor measurements.

The dataset is divided into four subsets:

| Subset | Training Trajectories | Test Trajectories | Operating Conditions | Fault Modes |
| --- | ---: | ---: | ---: | ---: |
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 249 | 248 | 6 | 2 |

FD001 is the simplest subset because it contains one operating condition and one fault mode. FD004 is the most complex because it contains six operating conditions and two fault modes. This structure makes CMAPSS useful for testing not only model accuracy but also robustness under increasing operational complexity [6]-[8].

Many RUL studies focus mainly on FD001. Although FD001 is useful for initial model development, evaluation only on FD001 may overstate general model robustness. For this reason, cross-subset evaluation is important [8], [9], [25].

## 2.4 Machine Learning Approaches for RUL Prediction

Machine learning models have been widely applied to RUL prediction. Common approaches include Random Forests, Support Vector Regression, Gradient Boosting, and XGBoost. These models are attractive because they are relatively efficient, can model nonlinear relationships, and often perform well on engineered tabular features [2], [5], [21], [22].

Tree-based models such as XGBoost are especially useful when the input is represented as a tabular snapshot of sensor and operational features. XGBoost builds an ensemble of boosted decision trees and can capture nonlinear interactions between variables. It also provides practical advantages such as fast training, regularisation, and feature importance measures [21], [22].

However, a limitation of standard tabular machine learning models is that they do not naturally model temporal dependencies. In RUL prediction, the sequence of sensor changes over time is often more informative than a single cycle snapshot. For this reason, deep sequence models have become popular [14]-[20].

## 2.5 Deep Learning for RUL Prediction

Deep learning methods are widely used for RUL prediction because they can learn complex nonlinear patterns from high-dimensional sensor data. Common architectures include Convolutional Neural Networks, Long Short-Term Memory networks, Gated Recurrent Units, Temporal Convolutional Networks, and Transformer-based models [14]-[20], [23]-[28].

Recurrent neural networks are particularly relevant to RUL prediction because they are designed for sequential data. LSTM and GRU models can process time-series windows and learn degradation trends over operating cycles. Compared with traditional recurrent networks, LSTM and GRU architectures reduce the vanishing-gradient problem and can learn longer temporal dependencies [10], [11], [14], [15], [18].

GRU models are often considered more computationally efficient than LSTM models because they use fewer gates. A GRU cell includes update and reset gates, allowing it to decide how much previous information to retain and how much new information to incorporate. This makes GRU suitable for RUL prediction tasks where degradation history is important but model complexity must be controlled [11], [24].

In CMAPSS studies, GRU-based models have shown strong performance because they can learn temporal degradation trajectories directly from sequences of sensor readings. However, GRU performance depends on hyperparameters such as sequence length, number of units, dropout rate, learning rate, and batch size [24], [25], [26].

## 2.6 XGBoost for RUL Prediction

XGBoost is a gradient boosting algorithm based on decision tree ensembles. It has been used in predictive maintenance and RUL prediction because it can handle nonlinear relationships and interactions between sensor features. XGBoost can also perform well with limited preprocessing and can provide feature importance information [21], [22].

In RUL prediction, XGBoost is usually applied to tabular features such as current sensor values, operational settings, rolling statistics, or engineered degradation indicators. Its strength is modelling nonlinear feature relationships. Its limitation is that it does not inherently understand temporal order unless temporal features are manually engineered [21], [22].

For CMAPSS, XGBoost can provide a useful baseline. If XGBoost performs well, this suggests that current-cycle sensor features contain strong degradation information. If sequence models outperform XGBoost, this suggests that temporal history provides additional predictive value.

## 2.7 Hybrid Models for RUL Prediction

Hybrid models combine two or more modelling approaches in order to exploit complementary strengths. In RUL prediction, hybrid models may combine feature extraction, sequence modelling, tree-based correction, or ensemble prediction [19], [20], [23], [24].

Examples of hybrid strategies include:

- CNN-LSTM or CNN-GRU models, where convolution layers extract local sensor patterns and recurrent layers model temporal dependencies [23];
- Transformer-GRU models, where attention-based components capture long-range relationships and GRU layers model sequential behaviour [24];
- LSTM-XGBoost or GRU-XGBoost models, where a sequence model produces predictions or latent features and XGBoost performs correction or final regression [21], [22].

The motivation for a GRU-XGBoost hybrid is that GRU can model temporal degradation patterns, while XGBoost can model nonlinear residual relationships that remain after the GRU prediction. In a residual hybrid, the first model predicts RUL, and the second model predicts the error of the first model.

However, hybridisation can introduce risk. If the second-stage model over-corrects the first-stage prediction, it may reduce average error while increasing large or safety-critical errors. Therefore, hybrid models must be evaluated carefully using multiple metrics.

## 2.8 Parameter Sensitivity in RUL Prediction

Parameter sensitivity analysis investigates how changes in model hyperparameters affect prediction performance. This is important in RUL prediction because different hyperparameter choices can lead to different conclusions about model quality [5], [25], [26].

For GRU models, important parameters include:

- sequence length,
- number of GRU units,
- dropout rate,
- learning rate,
- batch size,
- number of epochs.

Sequence length controls how much historical degradation information is visible to the model. If the sequence is too short, the model may not observe enough degradation history. If it is too long, training may become slower or include unnecessary early-life information [14], [15], [18].

The number of GRU units controls model capacity. Too few units may underfit degradation patterns, while too many units may overfit or produce less favourable safety-weighted behaviour.

For XGBoost, important parameters include [21]:

- number of estimators,
- maximum tree depth,
- learning rate,
- subsample ratio,
- column subsample ratio,
- regularisation terms.

In a hybrid model, parameter sensitivity becomes more complex because GRU-stage parameters and XGBoost-stage parameters interact. For this reason, sensitivity analysis is not just a tuning exercise; it is part of understanding model behaviour.

## 2.9 Evaluation Metrics for RUL Prediction

RUL prediction studies commonly use RMSE and MAE. RMSE penalises large errors more strongly because errors are squared before averaging. MAE measures average absolute prediction error in cycles and is easier to interpret [2], [8], [15]-[17].

The PHM08 Score is also widely used for CMAPSS. It is an asymmetric scoring function that penalises prediction errors differently depending on whether the prediction is early or late. This matters because, in safety-critical maintenance, some types of error may be more dangerous than others [7], [8], [14].

Metric choice can change model interpretation. A model with lower MAE may not necessarily have a better PHM08 Score. Therefore, RUL studies should report multiple metrics instead of relying on a single accuracy measure.

## 2.10 Cross-Subset Robustness

Cross-subset robustness refers to how well a model performs across FD001, FD002, FD003, and FD004. A model that performs well only on FD001 may not be robust under multiple operating conditions or multiple fault modes [6]-[8], [25].

FD002 and FD004 are more difficult because they include six operating conditions. This means that sensor readings can vary because of both operating regime and degradation state. The model must distinguish between normal variation caused by operating conditions and variation caused by degradation [6]-[8].

FD003 and FD004 include two fault modes. Multiple fault modes can make degradation trajectories more diverse.

Evaluating all four subsets is therefore important for understanding whether a model is robust or only effective under simple conditions.

## 2.11 Deployment and Edge Considerations

In practical PHM systems, RUL models may need to operate on edge devices or maintenance platforms with limited computational resources. This creates additional requirements beyond prediction accuracy, including [5], [24], [28]:

- model size,
- inference latency,
- CPU efficiency,
- memory usage,
- robustness under deployment constraints.

Post-training compression techniques such as pruning and quantisation are often used to reduce model size or improve inference efficiency. However, compression does not always improve real deployment performance. For small or compact models, pruning masks or quantisation overhead can sometimes reduce expected benefits [24], [28].

Although deployment evaluation is part of the broader project aim, it has not yet been completed in the current stage of this work. It remains an important future direction.

## 2.12 Research Gap

The literature suggests several gaps that motivate this study.

First, although GRU and XGBoost have both been used for RUL prediction, systematic evaluation of a GRU-XGBoost residual hybrid for CMAPSS turbofan RUL prediction remains limited [21], [22], [24].

Second, many studies focus on prediction accuracy but do not fully examine how hyperparameters affect model behaviour. This is important because sequence length, GRU units, and residual correction strength can change which model appears best [5], [25], [26].

Third, some studies focus primarily on FD001 and do not provide sufficient cross-subset robustness evaluation across FD001-FD004 [8], [22], [25].

Fourth, hybrid models are often presented as automatically beneficial, but the safety-weighted effect of residual correction is not always carefully analysed.

This study addresses these gaps by implementing XGBoost, GRU, and GRU-XGBoost models; evaluating them using RMSE, MAE, and PHM08 Score; performing parameter sensitivity analysis; and comparing XGBoost and GRU across FD001-FD004.

## 2.13 Conceptual Framework

The conceptual framework of this study is based on the relationship between sensor history, temporal modelling, residual correction, and RUL prediction performance.

The framework can be summarised as follows:

1. CMAPSS sensor and operational data provide degradation information.
2. Preprocessing converts raw engine trajectories into standardised tabular features and sequence windows.
3. XGBoost models nonlinear tabular relationships.
4. GRU models temporal degradation patterns.
5. GRU-XGBoost residual correction attempts to correct GRU prediction errors.
6. Evaluation metrics reveal different aspects of prediction quality.
7. Sensitivity analysis explains how hyperparameter choices affect model behaviour.
8. Cross-subset evaluation tests robustness under increasing complexity.

This framework supports the study's central argument that model performance should be evaluated not only by accuracy, but also by temporal context, parameter sensitivity, safety-weighted scoring, and dataset complexity.

## 2.14 Summary

This chapter reviewed the main literature themes relevant to the study. RUL prediction is important for predictive maintenance and PHM [1]-[5]. The NASA CMAPSS dataset provides a standard benchmark with four subsets of increasing complexity [6]-[8]. XGBoost is useful as a tabular nonlinear baseline [21], while GRU is suitable for learning temporal degradation patterns [11], [24]. Hybrid GRU-XGBoost modelling is promising but must be evaluated carefully because residual correction can introduce metric-dependent trade-offs.

The review identified the need for systematic GRU-XGBoost evaluation, parameter sensitivity analysis, and cross-subset robustness testing. These gaps form the basis for the methodology and experiments presented in the following chapters.

---

# Chapter 3: Methodology

## 3.1 Introduction

This chapter describes the methodology used to evaluate Remaining Useful Life (RUL) prediction models on the NASA CMAPSS turbofan engine degradation dataset. The study follows a reproducible experimental workflow consisting of data acquisition, preprocessing, baseline model development, hybrid model development, parameter sensitivity analysis, and cross-subset robustness evaluation. The main models evaluated are a standalone XGBoost regressor, a standalone Gated Recurrent Unit (GRU) neural network, and a two-stage GRU-XGBoost hybrid model.

The methodology is designed to answer the research questions by comparing predictive accuracy, safety-weighted prediction quality, robustness across CMAPSS subsets, and sensitivity to important model hyperparameters.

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

---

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

---

# Chapter 5: Results

## 5.1 Introduction

This chapter presents the experimental results obtained from the RUL prediction models developed in this study. The results are organised according to the main experimental objectives: baseline comparison on FD001, evaluation of the GRU-XGBoost hybrid model, residual correction analysis, parameter sensitivity analysis, and cross-subset robustness evaluation across FD001-FD004.

The models are evaluated using Root Mean Square Error (RMSE), Mean Absolute Error (MAE), and the PHM08 asymmetric scoring function. Lower values indicate better performance for all three metrics. RMSE and MAE measure average prediction error, while PHM08 Score gives additional importance to safety-relevant prediction behaviour.

## 5.2 FD001 Baseline Comparison

The first experiment compared the standalone XGBoost and GRU baseline models on FD001. FD001 is the simplest CMAPSS subset, containing one operating condition and one fault mode.

| Model | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: |
| XGBoost baseline | 16.8675 | 12.1346 | 32826.6165 |
| Seeded GRU baseline | 11.2358 | 8.5036 | 5886.8071 |

The GRU baseline substantially outperformed XGBoost on all three metrics. RMSE decreased from 16.8675 to 11.2358, MAE decreased from 12.1346 to 8.5036, and PHM08 Score decreased from 32826.6165 to 5886.8071.

This result indicates that temporal modelling is important for FD001 RUL prediction. XGBoost treats each cycle as a tabular observation, while the GRU receives a sequence of previous cycles and can learn degradation patterns over time.

## 5.3 Initial GRU-XGBoost Hybrid Result

The proposed GRU-XGBoost hybrid model was evaluated on FD001. The hybrid used the GRU as the first-stage predictor and XGBoost as a second-stage residual correction model.

| Model | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: |
| Seeded GRU baseline | 11.2358 | 8.5036 | 5886.8071 |
| Seeded GRU-XGBoost hybrid | 11.7302 | 8.4971 | 7986.1865 |

The initial hybrid model slightly improved MAE, reducing it from 8.5036 to 8.4971. However, RMSE increased from 11.2358 to 11.7302, and PHM08 Score worsened from 5886.8071 to 7986.1865.

This shows that the initial residual correction stage did not improve overall FD001 performance. Although it corrected some average absolute error, it introduced larger errors that were penalised by RMSE and PHM08 Score. Therefore, the hybrid model required further tuning and analysis.

## 5.4 Residual XGBoost Tuning

To reduce over-correction, several more conservative XGBoost residual configurations were tested. The best configuration by PHM08 Score was the `very_conservative` model.

| Candidate | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: |
| very_conservative | 11.2223 | 8.1767 | 6832.9106 |
| shallow_low_lr | 11.3016 | 8.1960 | 7024.1863 |
| shallow_medium_lr | 11.4919 | 8.3345 | 7464.0059 |
| moderate_regularized | 11.5592 | 8.3703 | 7614.9471 |

The tuned residual model improved RMSE and MAE relative to the seeded GRU baseline. RMSE decreased from 11.2358 to 11.2223, and MAE decreased from 8.5036 to 8.1767. However, PHM08 Score remained worse than the GRU baseline, increasing from 5886.8071 to 6832.9106.

This result suggests that residual correction can reduce average error, but may still increase safety-weighted error. This motivated the residual shrinkage experiment.

## 5.5 Residual Shrinkage Analysis

Residual shrinkage was used to control how much of the XGBoost residual correction was applied to the GRU prediction. A shrinkage value of 0.00 corresponds to the plain GRU model, while a value of 1.00 applies the full XGBoost residual correction.

| Residual Shrinkage | RMSE | MAE | PHM08 Score |
| ---: | ---: | ---: | ---: |
| 0.00 | 11.2358 | 8.5036 | 5886.8071 |
| 0.10 | 11.2047 | 8.4481 | 5943.9716 |
| 0.20 | 11.1802 | 8.3978 | 6007.3269 |
| 0.30 | 11.1622 | 8.3524 | 6079.9760 |
| 0.40 | 11.1509 | 8.3118 | 6160.9843 |
| 0.50 | 11.1462 | 8.2769 | 6250.7125 |
| 0.75 | 11.1636 | 8.2112 | 6513.3988 |
| 1.00 | 11.2223 | 8.1767 | 6832.9106 |

The best RMSE was obtained at shrinkage 0.50, with RMSE 11.1462. The best MAE was obtained at full correction, with MAE 8.1767. However, the best PHM08 Score was obtained at shrinkage 0.00, which is the plain GRU baseline.

This result reveals a clear trade-off. Increasing residual correction strength improves MAE and improves RMSE up to a point, but PHM08 Score worsens as correction strength increases. For safety-critical RUL prediction, the plain GRU remains preferable on FD001 when PHM08 Score is prioritised. If RMSE or MAE is prioritised instead, a partially corrected hybrid may be useful.

## 5.6 GRU Sequence-Length Sensitivity

The first GRU sensitivity experiment varied the input sequence length. The tested sequence lengths were 20, 30, 40, 50, 60, 70, and 80 cycles.

| Sequence Length | RMSE | MAE | PHM08 Score |
| ---: | ---: | ---: | ---: |
| 20 | 13.7681 | 10.0454 | 16257.3374 |
| 30 | 12.7908 | 9.8395 | 10297.3196 |
| 40 | 10.9087 | 8.1297 | 6137.2421 |
| 50 | 11.2358 | 8.5036 | 5886.8071 |
| 60 | 10.9992 | 8.1861 | 5322.7575 |
| 70 | 10.9174 | 8.2697 | 4191.8611 |
| 80 | 10.6523 | 7.9783 | 4152.9596 |

The best sequence length was 80 cycles, which achieved the best RMSE, MAE, and PHM08 Score. Shorter windows of 20 and 30 cycles performed substantially worse, indicating that they did not contain enough degradation history for accurate RUL prediction.

The sequence-length result supports the importance of temporal context in GRU-based RUL prediction. Longer windows allowed the model to observe more degradation history and produced better validation performance.

![Figure 5.1: GRU sequence-length sensitivity on FD001](../../06_Results/Figures/sensitivity_gru_sequence_length_FD001.png)

## 5.7 GRU-Units Sensitivity

The second GRU sensitivity experiment fixed sequence length at 80 cycles and varied the number of GRU units.

| GRU Units | RMSE | MAE | PHM08 Score |
| ---: | ---: | ---: | ---: |
| 16 | 15.1358 | 11.4570 | 9531.5710 |
| 32 | 10.5181 | 8.0344 | 4239.2649 |
| 64 | 10.6523 | 7.9783 | 4152.9596 |
| 128 | 10.1359 | 7.1543 | 5038.9119 |

The best RMSE and MAE were achieved with 128 GRU units. However, the best PHM08 Score was achieved with 64 GRU units.

This result shows a metric-dependent model-capacity trade-off. Increasing the number of GRU units from 64 to 128 reduced average prediction error, but worsened the PHM08 Score. This suggests that a larger model may make predictions that are more accurate on average but less favourable under the asymmetric safety-weighted scoring function.

![Figure 5.2: GRU-units sensitivity on FD001](../../06_Results/Figures/sensitivity_gru_units_FD001.png)

## 5.8 Cross-Subset Robustness Results

To evaluate robustness, XGBoost and GRU baselines were trained and evaluated on all four CMAPSS subsets.

| Subset | Model | RMSE | MAE | PHM08 Score |
| --- | --- | ---: | ---: | ---: |
| FD001 | XGBoost | 16.8675 | 12.1346 | 32826.6165 |
| FD001 | GRU | 11.2358 | 8.5036 | 5886.8071 |
| FD002 | XGBoost | 19.7141 | 14.3863 | 163871.0354 |
| FD002 | GRU | 19.1051 | 14.1151 | 98304.1361 |
| FD003 | XGBoost | 15.8481 | 10.6171 | 44314.0582 |
| FD003 | GRU | 11.0741 | 7.8815 | 7225.0725 |
| FD004 | XGBoost | 19.6920 | 13.8464 | 173018.2425 |
| FD004 | GRU | 19.8218 | 14.5256 | 162084.1400 |

GRU achieved the best PHM08 Score on all four subsets. This supports the conclusion that temporal modelling is valuable for safety-weighted RUL prediction.

On FD001, FD002, and FD003, GRU also achieved the best RMSE and MAE. On FD004, however, XGBoost achieved slightly better RMSE and MAE, while GRU achieved the better PHM08 Score. This indicates that FD004 is a more difficult and metric-dependent case because it contains both multiple operating conditions and multiple fault modes.

## 5.9 Official Test-Set Evaluation

An additional benchmark-style evaluation was conducted using the official CMAPSS test trajectories and RUL labels. Unlike the validation-split experiments, the official test sets contain truncated engine trajectories, and each engine has one final RUL label.

| Subset | Model | Test Units | RMSE | MAE | PHM08 Score |
| --- | --- | ---: | ---: | ---: | ---: |
| FD001 | XGBoost | 100 | 17.8593 | 13.0812 | 766.5482 |
| FD001 | GRU | 100 | 17.9830 | 13.7899 | 494.0451 |
| FD002 | XGBoost | 259 | 29.0047 | 20.6039 | 10208.6793 |
| FD002 | GRU | 259 | 35.3960 | 23.8744 | 56606.4785 |
| FD003 | XGBoost | 100 | 21.7736 | 16.5118 | 2212.0561 |
| FD003 | GRU | 100 | 15.0639 | 12.1029 | 365.6365 |
| FD004 | XGBoost | 248 | 30.0786 | 22.5770 | 8257.7372 |
| FD004 | GRU | 248 | 31.3834 | 22.1992 | 12589.0282 |

On the official FD001 test set, XGBoost achieved slightly better RMSE and MAE. However, GRU achieved the better PHM08 Score. This result is important because it confirms that model ranking depends on the metric. If average error is prioritised, XGBoost is slightly better on this official FD001 test experiment. If safety-weighted asymmetric scoring is prioritised, GRU is better.

The official test-set result also differs from the validation-split result, where GRU outperformed XGBoost on all metrics. This difference highlights the importance of using the official CMAPSS test protocol before making final benchmark claims.

The official FD002 test-set result showed a different pattern. XGBoost outperformed the current GRU configuration on RMSE, MAE, and PHM08 Score. This differs from the FD002 validation-split result, where GRU performed better. A likely explanation is that the current GRU official-test configuration was selected from FD001 sensitivity experiments and may not be optimal for the FD002 setting with six operating conditions. This result shows that hyperparameters and model rankings may not transfer directly across CMAPSS subsets.

The official FD003 test-set result favoured GRU. GRU achieved lower RMSE, lower MAE, and a substantially lower PHM08 Score than XGBoost. This is consistent with the validation-split FD003 result and supports the conclusion that temporal modelling is particularly effective when the subset has a single operating condition, even when two fault modes are present.

The official FD004 test-set result was mixed. XGBoost achieved better RMSE and PHM08 Score, while GRU achieved slightly better MAE. Since FD004 contains both six operating conditions and two fault modes, this result confirms that the most complex CMAPSS setting is sensitive to both model choice and evaluation metric.

## 5.10 Summary of Research Question Findings

RQ1 asked how the proposed GRU-XGBoost hybrid compares with standalone GRU and XGBoost on FD001. The results show that GRU clearly outperforms XGBoost. The initial GRU-XGBoost hybrid does not outperform the GRU baseline by PHM08 Score. However, tuned and shrinkage-based hybrid variants can improve RMSE and MAE.

RQ2 asked how performance changes under hyperparameter variation. The sensitivity experiments show that sequence length and GRU units both have a strong effect on performance. Sequence length 80 was best across all metrics. For GRU units, 128 units achieved the best RMSE and MAE, while 64 units achieved the best PHM08 Score.

RQ3 asked whether model performance changes across FD001-FD004. GRU achieved the best PHM08 Score on every validation subset, suggesting stronger safety-weighted robustness under the validation protocol. However, FD004 showed that XGBoost can still produce lower RMSE and MAE under the highest-complexity setting. Official test-set results showed that benchmark-style rankings differ by subset: FD001 was metric-dependent, FD002 favoured XGBoost across all metrics, FD003 favoured GRU across all metrics, and FD004 was mixed.

RQ4 asked about post-training compression and edge deployment. This stage has not yet been completed in the current experimental results.

## 5.11 Conclusion

The results show that GRU-based temporal modelling is generally stronger than XGBoost for CMAPSS RUL prediction, especially when PHM08 Score is prioritised. The GRU-XGBoost hybrid does not automatically improve safety-weighted prediction performance, but residual tuning and shrinkage reveal useful trade-offs between average error and asymmetric safety-weighted error.

The sensitivity analysis confirms that GRU performance is strongly affected by sequence length and model capacity. The cross-subset results further show that model rankings can depend on both dataset complexity and evaluation metric. These findings provide the empirical basis for the discussion and conclusions in the following chapters.

---

# Chapter 6: Discussion

## 6.1 Introduction

This chapter discusses the experimental findings presented in Chapter 5. The discussion focuses on the meaning of the results in relation to the research questions, the original expectations of the study, and the broader objective of developing reliable Remaining Useful Life (RUL) prediction models for prognostics and health management.

The key finding is that the GRU baseline performed strongly across the CMAPSS subsets, particularly when evaluated using the PHM08 asymmetric scoring function. The proposed GRU-XGBoost hybrid did not automatically outperform the standalone GRU. However, the hybrid experiments revealed important trade-offs between average error metrics and safety-weighted error, which directly supports the study's focus on parameter sensitivity and model behaviour.

## 6.2 Interpretation of Baseline Results

The baseline experiments showed that GRU outperformed XGBoost on FD001, FD002, and FD003 across RMSE, MAE, and PHM08 Score. This is consistent with the expectation that turbofan degradation is a temporal process. The GRU model receives sequences of previous cycles and can learn how sensor patterns evolve over time, while XGBoost receives cycle-level tabular features without explicit temporal memory.

The FD001 result was especially clear. XGBoost achieved an RMSE of 16.8675 and PHM08 Score of 32826.6165, while the seeded GRU achieved an RMSE of 11.2358 and PHM08 Score of 5886.8071. This large difference shows that sequence modelling is valuable even in the simplest CMAPSS setting.

FD003 further supports this interpretation. Although FD003 includes two fault modes, it has only one operating condition. GRU achieved much better performance than XGBoost, suggesting that the temporal structure of degradation remains highly informative when operating conditions are consistent.

FD002 and FD004 show that multiple operating conditions increase difficulty. Both models produced much higher PHM08 Scores on FD002 and FD004 than on FD001 and FD003. This suggests that operating-condition variation is one of the main drivers of prediction difficulty in CMAPSS.

The official test-set evaluation added a more benchmark-oriented view. On official FD001, XGBoost achieved slightly better RMSE and MAE, while GRU achieved the better PHM08 Score. This differs from the validation-split FD001 result, where GRU was better across all metrics. On official FD002, XGBoost outperformed the current GRU configuration across all metrics. On official FD003, GRU outperformed XGBoost across all metrics. On official FD004, XGBoost achieved better RMSE and PHM08 Score, while GRU achieved slightly better MAE. These differences reinforce the need to report the evaluation protocol clearly and to avoid making broad claims from a single split or subset.

## 6.3 Interpretation of the GRU-XGBoost Hybrid Results

The original proposal expected that combining GRU and XGBoost could improve RUL prediction by allowing the GRU to learn temporal degradation patterns and XGBoost to correct nonlinear residual errors. The results show that this idea is only partially supported.

The initial GRU-XGBoost hybrid did not outperform the standalone GRU by PHM08 Score. It slightly improved MAE, but worsened RMSE and PHM08 Score. This suggests that the residual correction model was able to correct some small errors, but also introduced larger errors that were more heavily penalised.

This is an important finding because it shows that hybridisation is not automatically beneficial. A second-stage residual model can over-correct the predictions of a strong sequence model. In RUL prediction, this is especially important because the cost of different prediction errors is asymmetric. A model that improves average absolute error may still be less suitable for safety-critical maintenance decisions if it worsens the PHM08 Score.

The tuned residual model improved RMSE and MAE compared with the seeded GRU. However, it still worsened PHM08 Score. This indicates that the hybrid has useful predictive information, but the residual correction must be controlled carefully.

## 6.4 Residual Shrinkage Trade-Off

The residual shrinkage experiment provided one of the clearest insights in the study. As the shrinkage factor increased, MAE improved, and RMSE improved up to a shrinkage factor of 0.50. However, PHM08 Score worsened as residual correction strength increased.

This pattern shows a trade-off between average error and safety-weighted error:

- stronger residual correction improves average prediction accuracy,
- weaker or no residual correction gives better PHM08 Score,
- the best model depends on the metric priority.

For example, the 0.50-shrinkage hybrid achieved the best RMSE of 11.1462, while the plain GRU achieved the best PHM08 Score of 5886.8071. This means that if the objective is to minimise average squared error, partial residual correction is useful. If the objective is safety-weighted RUL prediction, the standalone GRU is preferable on FD001.

This finding contributes directly to the parameter sensitivity objective of the study. It shows that residual correction strength is not a minor implementation detail; it changes the interpretation of which model is best.

## 6.5 GRU Hyperparameter Sensitivity

The GRU sequence-length sensitivity experiment showed that longer sequence windows improved performance on FD001. The best sequence length was 80 cycles, which achieved the best RMSE, MAE, and PHM08 Score. Short windows of 20 and 30 cycles performed poorly, indicating that they did not contain enough degradation history.

This supports the idea that RUL prediction depends on temporal context. A short window may capture the current sensor state, but not enough of the degradation trend. A longer window allows the GRU to observe how the engine state has changed over time.

The GRU-units sensitivity experiment showed a different type of trade-off. The 128-unit GRU achieved the best RMSE and MAE, while the 64-unit GRU achieved the best PHM08 Score. This suggests that increasing model capacity can reduce average error but may also increase safety-weighted penalty.

Together, these experiments show that hyperparameter choices affect not only model accuracy but also metric-dependent behaviour. This supports the proposal's claim that parameter sensitivity analysis is necessary for RUL prognostics.

## 6.6 Cross-Subset Robustness

The cross-subset evaluation showed that GRU achieved the best PHM08 Score on all four CMAPSS subsets. This is an important robustness result because the PHM08 Score is highly relevant for prognostics applications.

However, the FD004 result was mixed. XGBoost achieved slightly better RMSE and MAE, while GRU achieved better PHM08 Score. FD004 is the most complex subset because it includes both six operating conditions and two fault modes. This result shows that model ranking can depend on both the subset and the metric.

The cross-subset results suggest three main points:

1. GRU is generally stronger for safety-weighted RUL prediction.
2. Multiple operating conditions significantly increase prediction difficulty.
3. The most complex subset can produce metric-dependent model rankings.

These findings are useful for practical PHM model selection. A practitioner should not choose a model based only on RMSE or MAE if the maintenance decision context is safety-critical.

The official test-set results add an additional practical message: hyperparameters selected on one subset may not transfer well to another subset. The current official GRU configuration used sequence length 80 and 64 GRU units, which were selected from FD001 sensitivity analysis. Its weaker FD002 and FD004 official-test performance suggests that subset-specific tuning may be required when operating conditions change. However, the same configuration performed strongly on FD003, suggesting that multiple fault modes alone may be less challenging for this GRU configuration than multiple operating conditions.

## 6.7 Relationship to the Original Hypotheses

The proposal included the expectation that the GRU-XGBoost hybrid would outperform standalone GRU and XGBoost on FD001. The results do not fully support this hypothesis. The hybrid improved some average-error metrics after tuning and shrinkage, but it did not outperform the standalone GRU by PHM08 Score.

This does not invalidate the study. Instead, it refines the contribution. The results show that hybrid residual correction is sensitive and metric-dependent. The study therefore contributes evidence that a GRU-XGBoost hybrid must be tuned carefully and should not be assumed superior simply because it combines two strong model families.

The hypothesis that GRU would be robust across more complex subsets is partly supported. GRU achieved the best PHM08 Score on all subsets. However, FD004 showed that XGBoost can still achieve lower RMSE and MAE under high complexity.

The hypothesis that parameter settings influence model behaviour is strongly supported. Sequence length, GRU units, and residual correction strength all changed performance meaningfully.

## 6.8 Practical Implications

The results have several practical implications for RUL prediction and predictive maintenance.

First, GRU models are strong candidates for CMAPSS-style degradation modelling because they capture temporal patterns that tabular models may miss.

Second, model selection should be based on the operational objective. If the objective is to minimise average error, a tuned or shrinkage-based hybrid may be useful. If the objective is safety-weighted performance, the standalone GRU was preferable in the FD001 experiments.

Third, parameter sensitivity analysis should be included in RUL model development. The best sequence length and number of GRU units were not obvious before experimentation. The results show that default hyperparameter choices may lead to weaker conclusions.

Fourth, FD004 demonstrates that complex operating conditions and multiple fault modes can change metric behaviour. A model that performs well on FD001 should not be assumed to generalise automatically to FD004.

## 6.9 Limitations

Several limitations should be acknowledged.

First, official test-set evaluation used one GRU configuration selected from FD001 sensitivity analysis. Subset-specific tuning should be performed before making final claims about the best possible GRU performance on FD002 and FD004.

Second, the hybrid model was evaluated most deeply on FD001. Cross-subset hybrid evaluation remains future work unless additional experiments are completed.

Third, only selected hyperparameters were tested. Sequence length and GRU units were analysed, but further sensitivity analysis could include dropout rate, learning rate, batch size, XGBoost depth, XGBoost learning rate, and number of estimators.

Fourth, the edge deployment objective has not yet been completed. Compression, model size, and inference latency still need to be evaluated to fully answer RQ4.

Fifth, results may vary across random seeds and hardware. The study used fixed seeds where possible, but neural network training can still show minor numerical differences.

## 6.10 Threats to Validity

Internal validity may be affected by the train-validation splitting strategy, preprocessing choices, and stochastic neural network training. Splitting by engine unit reduces leakage, but different validation splits may produce different numerical results.

Construct validity depends on whether RMSE, MAE, and PHM08 Score adequately represent the desired maintenance objective. The results show that these metrics can disagree, so conclusions must specify which metric is being prioritised.

External validity is limited because CMAPSS is a simulated dataset. Real turbofan data may contain additional noise, missing values, maintenance interventions, and operating behaviours not represented in the simulation.

Reproducibility validity is supported by the script-based workflow, saved result files, and fixed seeds, but complete reproducibility also depends on software versions and hardware configuration.

## 6.11 Summary

The discussion shows that the strongest finding of this study is not simply that one model wins in all cases. Instead, the results reveal metric-dependent and parameter-dependent behaviour in RUL prediction. GRU provides strong safety-weighted performance across CMAPSS subsets, while GRU-XGBoost residual correction can improve average error but may worsen PHM08 Score.

These findings support the importance of systematic sensitivity analysis in prognostics. They also show that hybrid models should be evaluated carefully under multiple metrics before being recommended for safety-critical predictive maintenance applications.

---

# Chapter 7: Conclusion and Future Work

## 7.1 Introduction

This chapter concludes the study by summarising the research problem, the work completed, the main findings, and the answers to the research questions. It also identifies limitations and future work required to extend the study.

The purpose of this research was to investigate Remaining Useful Life (RUL) prediction on the NASA CMAPSS turbofan engine dataset using standalone XGBoost, standalone GRU, and a proposed GRU-XGBoost hybrid model. The study also investigated parameter sensitivity and cross-subset robustness.

## 7.2 Summary of Work Completed

The project implemented a reproducible RUL prediction workflow. The main completed tasks were:

- downloaded and extracted the NASA CMAPSS dataset,
- preprocessed FD001, FD002, FD003, and FD004,
- constructed capped RUL targets,
- implemented an XGBoost baseline,
- implemented a GRU baseline,
- implemented a two-stage GRU-XGBoost residual hybrid,
- tuned the residual XGBoost stage,
- evaluated residual shrinkage,
- performed GRU sequence-length sensitivity analysis,
- performed GRU-units sensitivity analysis,
- evaluated XGBoost and GRU robustness across FD001-FD004,
- generated report-ready result tables and plots.

The implementation produced reusable scripts, processed data files, trained model outputs, JSON and CSV result files, sensitivity plots, and draft report chapters.

## 7.3 Main Findings

The first major finding is that GRU outperformed XGBoost on FD001, FD002, and FD003 across RMSE, MAE, and PHM08 Score. This confirms the value of temporal modelling for turbofan degradation trajectories.

The second major finding is that GRU achieved the best PHM08 Score across all four CMAPSS subsets. This is important because PHM08 Score reflects asymmetric safety-weighted prediction behaviour, which is relevant to predictive maintenance.

The third major finding is that the proposed GRU-XGBoost hybrid did not automatically outperform the standalone GRU. The initial hybrid slightly improved MAE but worsened RMSE and PHM08 Score. This shows that residual correction can over-correct GRU predictions.

The fourth major finding is that residual shrinkage creates a trade-off. Partial residual correction improved RMSE and MAE, but the best PHM08 Score remained with the plain GRU. This means the preferred model depends on the metric and maintenance objective.

The fifth major finding is that GRU hyperparameters strongly affect performance. A sequence length of 80 cycles gave the best FD001 performance across RMSE, MAE, and PHM08 Score. For GRU units, 128 units gave the best RMSE and MAE, while 64 units gave the best PHM08 Score.

The sixth major finding is that FD004 is the most difficult subset. On FD004, XGBoost achieved slightly better RMSE and MAE, while GRU achieved better PHM08 Score. This shows that model rankings can depend on both dataset complexity and evaluation metric.

The seventh major finding is that official test-set evaluation produced subset-dependent conclusions. On official FD001, XGBoost achieved slightly better RMSE and MAE, while GRU achieved the better PHM08 Score. On official FD002, XGBoost outperformed the current GRU configuration across all metrics. On official FD003, GRU outperformed XGBoost across all metrics. On official FD004, XGBoost achieved better RMSE and PHM08 Score, while GRU achieved slightly better MAE.

## 7.4 Answers to Research Questions

### RQ1: How does the proposed GRU-XGBoost hybrid compare to standalone GRU and XGBoost on FD001?

On FD001, the standalone GRU clearly outperformed XGBoost. The initial GRU-XGBoost hybrid did not outperform GRU by PHM08 Score. However, tuned and shrinkage-based hybrid variants improved RMSE and MAE compared with the seeded GRU baseline.

Therefore, the answer to RQ1 is that the hybrid can improve some average-error metrics after tuning, but the standalone GRU remains the best FD001 model when PHM08 Score is prioritised.

### RQ2: How does predictive performance change as key hyperparameters are varied?

Performance changed substantially as hyperparameters were varied. Sequence length had a strong effect: 80 cycles produced the best FD001 results across RMSE, MAE, and PHM08 Score. GRU units also affected performance: 128 units produced the best RMSE and MAE, but 64 units produced the best PHM08 Score.

Residual correction strength was also sensitive. Stronger correction improved MAE but worsened PHM08 Score. This confirms that hyperparameter choices affect both average error and safety-weighted error.

### RQ3: Does relative model performance differ across FD001-FD004?

Yes. GRU achieved the best PHM08 Score on all four validation subsets. However, FD004 showed a metric-dependent result: XGBoost achieved better RMSE and MAE, while GRU achieved better PHM08 Score. Official test-set evaluation showed that benchmark-style rankings differ by subset. FD001 official testing was metric-dependent, FD002 official testing favoured XGBoost across all metrics, FD003 official testing favoured GRU across all metrics, and FD004 official testing was mixed.

This means that GRU is more robust when safety-weighted performance is prioritised, but model ranking can change when average-error metrics are prioritised.

### RQ4: What is the impact of compression and quantisation on accuracy and latency?

This research question has not yet been fully answered in the current stage of the project. Compression, quantisation, model size, and inference latency experiments remain future work.

## 7.5 Contributions of the Study

The study makes the following contributions:

1. It provides a reproducible CMAPSS RUL prediction pipeline for XGBoost, GRU, and GRU-XGBoost models.
2. It evaluates a GRU-XGBoost residual hybrid and shows that hybridisation does not automatically improve safety-weighted RUL prediction.
3. It demonstrates that residual correction strength creates a trade-off between RMSE/MAE and PHM08 Score.
4. It provides GRU sequence-length and GRU-units sensitivity results on FD001.
5. It compares XGBoost and GRU across all four CMAPSS subsets.
6. It shows that metric choice can change model interpretation, especially on FD004.

## 7.6 Limitations

Several limitations remain.

First, official CMAPSS test-set evaluation used the FD001-selected GRU configuration across all subsets. Additional subset-specific tuning is needed before finalising claims about GRU performance on FD002 and FD004.

Second, the GRU-XGBoost hybrid was analysed mainly on FD001. Further hybrid experiments should be conducted on FD002, FD003, and FD004.

Third, only selected sensitivity experiments have been completed. Further analysis should include dropout rate, learning rate, batch size, XGBoost max depth, XGBoost learning rate, and XGBoost number of estimators.

Fourth, the edge deployment objective has not yet been completed. Model compression, quantisation, model size, and CPU inference latency still need to be evaluated.

Fifth, although random seeds were used, neural network training can still show small variations depending on hardware and software environment.

## 7.7 Future Work

Future work should first tune GRU hyperparameters separately for FD002 and FD004, especially because these subsets contain six operating conditions. This will show whether the weaker official-test GRU results are caused by model limitations or by transfer of FD001-selected hyperparameters.

Second, the hybrid model should be evaluated across FD002, FD003, and FD004. This will show whether residual correction behaves differently under multiple operating conditions and multiple fault modes.

Third, additional hyperparameter sensitivity experiments should be conducted. Important next parameters include GRU dropout rate, GRU learning rate, batch size, XGBoost max depth, XGBoost learning rate, XGBoost number of estimators, and XGBoost regularisation parameters.

Fourth, edge deployment experiments should be completed. This should include model size measurement, pruning, quantisation, and CPU inference latency testing.

Fifth, future work could investigate alternative hybrid designs. Instead of direct residual correction, possible approaches include:

- using XGBoost as a feature selector before GRU training,
- using GRU latent features as XGBoost inputs,
- using ensemble averaging between GRU and XGBoost,
- using uncertainty-aware residual correction,
- applying residual correction only in specific RUL ranges.

Finally, future work could compare GRU with other temporal architectures such as LSTM, Temporal Convolutional Networks, CNN-GRU models, and Transformer-based models.

## 7.8 Final Conclusion

This study investigated RUL prediction on the NASA CMAPSS dataset using XGBoost, GRU, and a GRU-XGBoost hybrid model. The results show that GRU is a strong temporal baseline and achieves the best PHM08 Score across all four CMAPSS subsets. The proposed GRU-XGBoost hybrid does not automatically outperform GRU, but residual tuning and shrinkage reveal useful trade-offs between average prediction error and safety-weighted error.

The study demonstrates that model performance in RUL prediction is highly dependent on metric choice, hyperparameter settings, and dataset complexity. Therefore, a model should not be selected based on a single metric or a single CMAPSS subset. Systematic sensitivity analysis and cross-subset evaluation are necessary for reliable prognostics model development.

---

# References

## Core PHM and RUL Background

[1] A. K. S. Jardine, D. Lin, and D. Banjevic, "A review on machinery diagnostics and prognostics implementing condition-based maintenance," *Mechanical Systems and Signal Processing*, vol. 20, no. 7, pp. 1483-1510, 2006. DOI: https://doi.org/10.1016/j.ymssp.2005.09.012

[2] X.-S. Si, W. Wang, C.-H. Hu, and D.-H. Zhou, "Remaining useful life estimation: A review on the statistical data driven approaches," *European Journal of Operational Research*, vol. 213, no. 1, pp. 1-14, 2011. DOI: https://doi.org/10.1016/j.ejor.2010.11.018

[3] G. Vachtsevanos, F. Lewis, M. Roemer, A. Hess, and B. Wu, *Intelligent Fault Diagnosis and Prognosis for Engineering Systems*. Hoboken, NJ: Wiley, 2006. Publisher page: https://www.wiley.com/

[4] M. G. Pecht, *Prognostics and Health Management of Electronics*. Hoboken, NJ: Wiley, 2008. Publisher page: https://www.wiley.com/

[5] Y. Lei, N. Li, L. Guo, N. Li, T. Yan, and J. Lin, "Machinery health prognostics: A systematic review from data acquisition to RUL prediction," *Mechanical Systems and Signal Processing*, vol. 104, pp. 799-834, 2018. DOI: https://doi.org/10.1016/j.ymssp.2017.11.016

## NASA CMAPSS Dataset and Benchmarking

[6] A. Saxena and K. Goebel, "Turbofan engine degradation simulation data set," NASA Prognostics Data Repository, NASA Ames Research Center, 2008. Repository: https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository

[7] A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," in *Proc. International Conference on Prognostics and Health Management*, 2008. DOI/search: https://doi.org/10.1109/PHM.2008.4711414

[8] E. Ramasso and A. Saxena, "Performance benchmarking and analysis of prognostic methods for CMAPSS datasets," *International Journal of Prognostics and Health Management*, 2014. Journal: https://papers.phmsociety.org/

[9] J. Cohen, X. Huan, and J. Ni, "Fault prognosis of turbofan engines: Eventual failure prediction and remaining useful life estimation," arXiv preprint, 2023. URL: https://arxiv.org/abs/2303.12982

## Recurrent and Deep Learning Foundations

[10] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735-1780, 1997. DOI: https://doi.org/10.1162/neco.1997.9.8.1735

[11] K. Cho, B. van Merrienboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, and Y. Bengio, "Learning phrase representations using RNN encoder-decoder for statistical machine translation," in *Proc. EMNLP*, 2014. URL: https://arxiv.org/abs/1406.1078

[12] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," arXiv preprint, 2014. URL: https://arxiv.org/abs/1412.6980

[13] R. C. Staudemeyer and E. R. Morris, "Understanding LSTM: A tutorial into long short-term memory recurrent neural networks," arXiv preprint, 2019. URL: https://arxiv.org/abs/1909.09586

## Deep Learning for CMAPSS RUL Prediction

[14] F. O. Heimes, "Recurrent neural networks for remaining useful life estimation," in *Proc. International Conference on Prognostics and Health Management*, 2008. DOI/search: https://doi.org/10.1109/PHM.2008.4711422

[15] J. Zheng, K. Ristovski, A. Farahat, and C. Gupta, "Long short-term memory network for remaining useful life estimation," in *Proc. IEEE International Conference on Prognostics and Health Management*, 2017. IEEE Xplore search: https://ieeexplore.ieee.org/

[16] G. S. Babu, P. Zhao, and X.-L. Li, "Deep convolutional neural network based regression approach for estimation of remaining useful life," in *Proc. Database Systems for Advanced Applications*, 2016, pp. 214-228. DOI/search: https://doi.org/10.1007/978-3-319-32025-0_14

[17] X. Li, Q. Ding, and J.-Q. Sun, "Remaining useful life estimation in prognostics using deep convolution neural networks," *Reliability Engineering & System Safety*, vol. 172, pp. 1-11, 2018. DOI: https://doi.org/10.1016/j.ress.2017.11.021

[18] N. Gugulothu, V. TV, P. Malhotra, L. Vig, P. Agarwal, and G. Shroff, "Predicting remaining useful life using time series embeddings based on recurrent neural networks," arXiv preprint, 2017. URL: https://arxiv.org/abs/1709.01073

[19] L. Jayasinghe, T. Samarasinghe, C. Yuen, J. C. N. Low, and S. S. Ge, "Temporal convolutional memory networks for remaining useful life estimation of industrial machinery," arXiv preprint, 2018. URL: https://arxiv.org/abs/1810.05644

[20] D. Solis-Martin, J. Galan-Paez, and J. Borrego-Diaz, "A stacked deep convolutional neural network to predict the remaining useful life of a turbofan engine," arXiv preprint, 2021. URL: https://arxiv.org/abs/2111.12689

## XGBoost, Classical Models, and Hybrid Models

[21] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785-794. URL: https://arxiv.org/abs/1603.02754

[22] A. Goel, S. Galchar, and S. Kanu, "Remaining useful life estimation for turbofan engines: A comparative study of classical, CNN, and LSTM approaches," arXiv preprint, 2026. URL: https://arxiv.org/abs/2604.27234

[23] M. G. and J. Philip, "CNN-LSTM hybrid deep learning model for remaining useful life estimation," arXiv preprint, 2024. URL: https://arxiv.org/abs/2412.15998

[24] V. T. Chirukiri, U. B. Cheerala, S. Kanta, A. Karim, and P. Damacharla, "FTT-GRU: A hybrid fast temporal transformer with GRU for remaining useful life prediction," arXiv preprint, 2025. URL: https://arxiv.org/abs/2511.00564

## Uncertainty, Sensitivity, and Deployment Context

[25] K. Sharma, "Uncertainty-aware deep learning framework for remaining useful life prediction in turbofan engines with learned aleatoric uncertainty," arXiv preprint, 2025. URL: https://arxiv.org/abs/2511.19124

[26] W. Nie, W. Wang, and Y. Su, "Liquid latent state dynamics for interpretable turbofan degradation modeling," arXiv preprint, 2026. URL: https://arxiv.org/abs/2607.01986

[27] Z. Zhao, B. Liang, X. Wang, and W. Lu, "Remaining useful life prediction of aircraft engine based on degradation pattern learning," *Reliability Engineering & System Safety*, vol. 164, pp. 74-83, 2017. DOI/search: https://doi.org/10.1016/j.ress.2017.02.007

[28] R. Zhao, R. Yan, Z. Chen, K. Mao, P. Wang, and R. X. Gao, "Deep learning and its applications to machine health monitoring," *Mechanical Systems and Signal Processing*, vol. 115, pp. 213-237, 2019. DOI: https://doi.org/10.1016/j.ymssp.2018.05.050


<!--
Figure insertion note:
When converting to Word/PDF, insert these image files where they are referenced in Chapter 5:
- 06_Results/Figures/sensitivity_gru_sequence_length_FD001.png
- 06_Results/Figures/sensitivity_gru_units_FD001.png
-->
