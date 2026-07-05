# Chapter 2: Literature Review

## 2.1 Introduction

This chapter reviews literature related to Remaining Useful Life (RUL) prediction, the NASA CMAPSS turbofan engine dataset, deep learning models for prognostics, XGBoost-based approaches, hybrid RUL prediction models, parameter sensitivity analysis, and deployment considerations [R1]-[R8]. The purpose of the chapter is to position the present study within existing research and to identify the gap addressed by the GRU-XGBoost hybrid investigation.

The chapter shows that although deep learning methods have improved RUL prediction performance, several issues remain. These include limited systematic evaluation of GRU-XGBoost residual hybrid models for turbofan RUL prediction, limited parameter sensitivity analysis, inconsistent cross-subset evaluation across FD001-FD004, and limited consideration of deployment constraints.

## 2.2 Remaining Useful Life Prediction and Predictive Maintenance

Remaining Useful Life prediction is a central task in Prognostics and Health Management. RUL describes the estimated time or number of operating cycles remaining before a component or system reaches failure. Accurate RUL prediction supports condition-based maintenance and predictive maintenance by allowing maintenance actions to be planned before unexpected failure occurs [R1]-[R5].

Traditional maintenance strategies include corrective maintenance, where action is taken after failure, and preventive maintenance, where maintenance is scheduled at fixed intervals. Predictive maintenance improves on these approaches by using sensor data and degradation models to estimate actual asset condition. In industries such as aviation, energy, transport, and manufacturing, predictive maintenance can reduce downtime, improve safety, and lower maintenance costs [R1], [R3], [R4].

RUL prediction is difficult because degradation is often nonlinear and affected by operating conditions, fault modes, noise, and sensor variability. As a result, data-driven models have become popular because they can learn patterns directly from historical run-to-failure data [R2], [R5].

## 2.3 The NASA CMAPSS Dataset

The NASA Commercial Modular Aero-Propulsion System Simulation dataset is one of the most widely used benchmarks for turbofan engine RUL prediction. The dataset contains simulated degradation trajectories for multiple turbofan engines. Each engine begins operation with different initial conditions and is observed over time until failure [R6], [R7].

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

FD001 is the simplest subset because it contains one operating condition and one fault mode. FD004 is the most complex because it contains six operating conditions and two fault modes. This structure makes CMAPSS useful for testing not only model accuracy but also robustness under increasing operational complexity [R6]-[R8].

Many RUL studies focus mainly on FD001. Although FD001 is useful for initial model development, evaluation only on FD001 may overstate general model robustness. For this reason, cross-subset evaluation is important [R8], [R9], [R25].

## 2.4 Machine Learning Approaches for RUL Prediction

Machine learning models have been widely applied to RUL prediction. Common approaches include Random Forests, Support Vector Regression, Gradient Boosting, and XGBoost. These models are attractive because they are relatively efficient, can model nonlinear relationships, and often perform well on engineered tabular features [R2], [R5], [R21], [R22].

Tree-based models such as XGBoost are especially useful when the input is represented as a tabular snapshot of sensor and operational features. XGBoost builds an ensemble of boosted decision trees and can capture nonlinear interactions between variables. It also provides practical advantages such as fast training, regularisation, and feature importance measures [R21], [R22].

However, a limitation of standard tabular machine learning models is that they do not naturally model temporal dependencies. In RUL prediction, the sequence of sensor changes over time is often more informative than a single cycle snapshot. For this reason, deep sequence models have become popular [R14]-[R20].

## 2.5 Deep Learning for RUL Prediction

Deep learning methods are widely used for RUL prediction because they can learn complex nonlinear patterns from high-dimensional sensor data. Common architectures include Convolutional Neural Networks, Long Short-Term Memory networks, Gated Recurrent Units, Temporal Convolutional Networks, and Transformer-based models [R14]-[R20], [R23]-[R28].

Recurrent neural networks are particularly relevant to RUL prediction because they are designed for sequential data. LSTM and GRU models can process time-series windows and learn degradation trends over operating cycles. Compared with traditional recurrent networks, LSTM and GRU architectures reduce the vanishing-gradient problem and can learn longer temporal dependencies [R10], [R11], [R14], [R15], [R18].

GRU models are often considered more computationally efficient than LSTM models because they use fewer gates. A GRU cell includes update and reset gates, allowing it to decide how much previous information to retain and how much new information to incorporate. This makes GRU suitable for RUL prediction tasks where degradation history is important but model complexity must be controlled [R11], [R24].

In CMAPSS studies, GRU-based models have shown strong performance because they can learn temporal degradation trajectories directly from sequences of sensor readings. However, GRU performance depends on hyperparameters such as sequence length, number of units, dropout rate, learning rate, and batch size [R24], [R25], [R26].

## 2.6 XGBoost for RUL Prediction

XGBoost is a gradient boosting algorithm based on decision tree ensembles. It has been used in predictive maintenance and RUL prediction because it can handle nonlinear relationships and interactions between sensor features. XGBoost can also perform well with limited preprocessing and can provide feature importance information [R21], [R22].

In RUL prediction, XGBoost is usually applied to tabular features such as current sensor values, operational settings, rolling statistics, or engineered degradation indicators. Its strength is modelling nonlinear feature relationships. Its limitation is that it does not inherently understand temporal order unless temporal features are manually engineered [R21], [R22].

For CMAPSS, XGBoost can provide a useful baseline. If XGBoost performs well, this suggests that current-cycle sensor features contain strong degradation information. If sequence models outperform XGBoost, this suggests that temporal history provides additional predictive value.

## 2.7 Hybrid Models for RUL Prediction

Hybrid models combine two or more modelling approaches in order to exploit complementary strengths. In RUL prediction, hybrid models may combine feature extraction, sequence modelling, tree-based correction, or ensemble prediction [R19], [R20], [R23], [R24].

Examples of hybrid strategies include:

- CNN-LSTM or CNN-GRU models, where convolution layers extract local sensor patterns and recurrent layers model temporal dependencies [R23];
- Transformer-GRU models, where attention-based components capture long-range relationships and GRU layers model sequential behaviour [R24];
- LSTM-XGBoost or GRU-XGBoost models, where a sequence model produces predictions or latent features and XGBoost performs correction or final regression [R21], [R22].

The motivation for a GRU-XGBoost hybrid is that GRU can model temporal degradation patterns, while XGBoost can model nonlinear residual relationships that remain after the GRU prediction. In a residual hybrid, the first model predicts RUL, and the second model predicts the error of the first model.

However, hybridisation can introduce risk. If the second-stage model over-corrects the first-stage prediction, it may reduce average error while increasing large or safety-critical errors. Therefore, hybrid models must be evaluated carefully using multiple metrics.

## 2.8 Parameter Sensitivity in RUL Prediction

Parameter sensitivity analysis investigates how changes in model hyperparameters affect prediction performance. This is important in RUL prediction because different hyperparameter choices can lead to different conclusions about model quality [R5], [R25], [R26].

For GRU models, important parameters include:

- sequence length,
- number of GRU units,
- dropout rate,
- learning rate,
- batch size,
- number of epochs.

Sequence length controls how much historical degradation information is visible to the model. If the sequence is too short, the model may not observe enough degradation history. If it is too long, training may become slower or include unnecessary early-life information [R14], [R15], [R18].

The number of GRU units controls model capacity. Too few units may underfit degradation patterns, while too many units may overfit or produce less favourable safety-weighted behaviour.

For XGBoost, important parameters include [R21]:

- number of estimators,
- maximum tree depth,
- learning rate,
- subsample ratio,
- column subsample ratio,
- regularisation terms.

In a hybrid model, parameter sensitivity becomes more complex because GRU-stage parameters and XGBoost-stage parameters interact. For this reason, sensitivity analysis is not just a tuning exercise; it is part of understanding model behaviour.

## 2.9 Evaluation Metrics for RUL Prediction

RUL prediction studies commonly use RMSE and MAE. RMSE penalises large errors more strongly because errors are squared before averaging. MAE measures average absolute prediction error in cycles and is easier to interpret [R2], [R8], [R15]-[R17].

The PHM08 Score is also widely used for CMAPSS. It is an asymmetric scoring function that penalises prediction errors differently depending on whether the prediction is early or late. This matters because, in safety-critical maintenance, some types of error may be more dangerous than others [R7], [R8], [R14].

Metric choice can change model interpretation. A model with lower MAE may not necessarily have a better PHM08 Score. Therefore, RUL studies should report multiple metrics instead of relying on a single accuracy measure.

## 2.10 Cross-Subset Robustness

Cross-subset robustness refers to how well a model performs across FD001, FD002, FD003, and FD004. A model that performs well only on FD001 may not be robust under multiple operating conditions or multiple fault modes [R6]-[R8], [R25].

FD002 and FD004 are more difficult because they include six operating conditions. This means that sensor readings can vary because of both operating regime and degradation state. The model must distinguish between normal variation caused by operating conditions and variation caused by degradation [R6]-[R8].

FD003 and FD004 include two fault modes. Multiple fault modes can make degradation trajectories more diverse.

Evaluating all four subsets is therefore important for understanding whether a model is robust or only effective under simple conditions.

## 2.11 Deployment and Edge Considerations

In practical PHM systems, RUL models may need to operate on edge devices or maintenance platforms with limited computational resources. This creates additional requirements beyond prediction accuracy, including [R5], [R24], [R28]:

- model size,
- inference latency,
- CPU efficiency,
- memory usage,
- robustness under deployment constraints.

Post-training compression techniques such as pruning and quantisation are often used to reduce model size or improve inference efficiency. However, compression does not always improve real deployment performance. For small or compact models, pruning masks or quantisation overhead can sometimes reduce expected benefits [R24], [R28].

Although deployment evaluation is part of the broader project aim, it has not yet been completed in the current stage of this work. It remains an important future direction.

## 2.12 Research Gap

The literature suggests several gaps that motivate this study.

First, although GRU and XGBoost have both been used for RUL prediction, systematic evaluation of a GRU-XGBoost residual hybrid for CMAPSS turbofan RUL prediction remains limited [R21], [R22], [R24].

Second, many studies focus on prediction accuracy but do not fully examine how hyperparameters affect model behaviour. This is important because sequence length, GRU units, and residual correction strength can change which model appears best [R5], [R25], [R26].

Third, some studies focus primarily on FD001 and do not provide sufficient cross-subset robustness evaluation across FD001-FD004 [R8], [R22], [R25].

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

This chapter reviewed the main literature themes relevant to the study. RUL prediction is important for predictive maintenance and PHM [R1]-[R5]. The NASA CMAPSS dataset provides a standard benchmark with four subsets of increasing complexity [R6]-[R8]. XGBoost is useful as a tabular nonlinear baseline [R21], while GRU is suitable for learning temporal degradation patterns [R11], [R24]. Hybrid GRU-XGBoost modelling is promising but must be evaluated carefully because residual correction can introduce metric-dependent trade-offs.

The review identified the need for systematic GRU-XGBoost evaluation, parameter sensitivity analysis, and cross-subset robustness testing. These gaps form the basis for the methodology and experiments presented in the following chapters.
