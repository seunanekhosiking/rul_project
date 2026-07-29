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

![Figure 5.1: Validation baseline comparison between XGBoost and GRU across CMAPSS subsets](../../06_Results/Figures/validation_baseline_comparison.png)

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

![Figure 5.2: Residual shrinkage trade-off for the FD001 GRU-XGBoost hybrid model](../../06_Results/Figures/residual_shrinkage_tradeoff.png)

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

![Figure 5.3: GRU sequence-length sensitivity on FD001](../../06_Results/Figures/sensitivity_gru_sequence_length_FD001.png)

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

![Figure 5.4: GRU-units sensitivity on FD001](../../06_Results/Figures/sensitivity_gru_units_FD001.png)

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

![Figure 5.5: Official CMAPSS test-set comparison between XGBoost and GRU](../../06_Results/Figures/official_test_comparison.png)

![Figure 5.6: Metric-level winning model on the official CMAPSS test sets](../../06_Results/Figures/official_test_metric_winners.png)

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
