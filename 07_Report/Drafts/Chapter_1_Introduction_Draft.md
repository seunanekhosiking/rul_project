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
- cross-subset robustness evaluation,
- official CMAPSS test-set evaluation using the provided test trajectories and RUL labels.

The current stage does not yet include pruning, quantisation, or latency evaluation. These are identified as future work.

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

The study also included an official CMAPSS test-set evaluation to compare validation-split findings with the benchmark-style protocol based on truncated test trajectories and final RUL labels.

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
