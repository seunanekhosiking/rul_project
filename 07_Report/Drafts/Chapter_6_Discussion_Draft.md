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
