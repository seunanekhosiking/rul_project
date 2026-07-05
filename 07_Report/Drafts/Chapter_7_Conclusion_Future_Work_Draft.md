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
