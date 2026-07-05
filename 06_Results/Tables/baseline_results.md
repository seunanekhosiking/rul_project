# Baseline Results

## FD001 Validation Results

| Model | RMSE | MAE | PHM08 Score | Notes |
| --- | ---: | ---: | ---: | --- |
| XGBoost baseline | 16.8675 | 12.1346 | 32826.6165 | First tabular validation run |
| GRU baseline | 10.4463 | 7.8584 | 4634.6568 | Sequence length 50; early stopping restored best weights |
| GRU-XGBoost hybrid | 11.1038 | 7.8575 | 7172.5710 | Residual correction improved MAE very slightly, but worsened RMSE and PHM08 Score |

## XGBoost Cross-Subset Results

| Subset | Operational Conditions | Fault Modes | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | 1 | 1 | 16.8675 | 12.1346 | 32826.6165 |
| FD002 | 6 | 1 | 19.7141 | 14.3863 | 163871.0354 |
| FD003 | 1 | 2 | 15.8481 | 10.6171 | 44314.0582 |
| FD004 | 6 | 2 | 19.6920 | 13.8464 | 173018.2425 |

XGBoost performs worse on subsets with six operating conditions (FD002 and FD004), especially in PHM08 Score. FD003 has two fault modes but only one operating condition, and its RMSE/MAE remain closer to FD001. This suggests that varying operating conditions are a major source of difficulty for the tabular baseline.

## GRU Cross-Subset Results

| Subset | Operational Conditions | Fault Modes | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | 1 | 1 | 11.2358 | 8.5036 | 5886.8071 |
| FD002 | 6 | 1 | 19.1051 | 14.1151 | 98304.1361 |
| FD003 | 1 | 2 | 11.0741 | 7.8815 | 7225.0725 |
| FD004 | 6 | 2 | 19.8218 | 14.5256 | 162084.1400 |

On FD002, GRU improves over XGBoost on RMSE, MAE, and PHM08 Score. The Score reduction is especially large, from 163871.0354 to 98304.1361, suggesting that temporal modelling reduces safety-weighted errors under multiple operating conditions.

On FD003, GRU also improves substantially over XGBoost despite the presence of two fault modes. This supports the pattern that temporal modelling is especially useful for degradation trajectories.

On FD004, GRU improves PHM08 Score compared with XGBoost (162084.1400 vs 173018.2425), but RMSE and MAE are slightly worse. This suggests that GRU reduces some safety-critical asymmetric errors while not necessarily reducing average error on the most complex subset.

## XGBoost vs GRU Cross-Subset Comparison

| Subset | Best RMSE | Best MAE | Best PHM08 Score | Main Finding |
| --- | --- | --- | --- | --- |
| FD001 | GRU | GRU | GRU | GRU clearly outperforms XGBoost |
| FD002 | GRU | GRU | GRU | GRU improves all metrics under six operating conditions |
| FD003 | GRU | GRU | GRU | GRU handles two fault modes much better |
| FD004 | XGBoost | XGBoost | GRU | Mixed result: XGBoost has lower average error, GRU has safer Score |

Across all four subsets, GRU gives the best PHM08 Score, which is important for safety-critical RUL prediction. However, FD004 shows that the model ranking can depend on the chosen metric.

## Official FD001 Test-Set Results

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

On the official FD001 test set, XGBoost achieved slightly better RMSE and MAE, while GRU achieved the better PHM08 Score. This differs from the validation-split result where GRU was better across all metrics. The official test-set result strengthens the conclusion that model ranking depends on the evaluation metric and data split.

On the official FD002 test set, XGBoost outperformed the current GRU configuration on all three metrics. This differs from the FD002 validation-split result, where GRU performed better. The difference suggests that the GRU configuration selected from FD001 validation experiments may not transfer directly to the official FD002 test setting with six operating conditions.

On the official FD003 test set, GRU outperformed XGBoost on all three metrics. This is consistent with the validation-split FD003 result and suggests that GRU handles the two-fault, single-operating-condition subset well.

On the official FD004 test set, the result was mixed. XGBoost achieved better RMSE and PHM08 Score, while GRU achieved slightly better MAE. This confirms that the most complex subset produces metric-dependent behaviour and that the current FD001-tuned GRU configuration is not consistently superior under six operating conditions.

## GRU Sequence-Length Sensitivity on FD001

| Sequence Length | RMSE | MAE | PHM08 Score |
| ---: | ---: | ---: | ---: |
| 20 | 13.7681 | 10.0454 | 16257.3374 |
| 30 | 12.7908 | 9.8395 | 10297.3196 |
| 40 | 10.9087 | 8.1297 | 6137.2421 |
| 50 | 11.2358 | 8.5036 | 5886.8071 |
| 60 | 10.9992 | 8.1861 | 5322.7575 |
| 70 | 10.9174 | 8.2697 | 4191.8611 |
| 80 | 10.6523 | 7.9783 | 4152.9596 |

The best sequence length in this experiment is 80 cycles, which achieved the best RMSE, MAE, and PHM08 Score. The results show that short windows of 20-30 cycles do not capture enough degradation history, while longer windows of 70-80 cycles provide stronger temporal context for FD001.

## GRU Units Sensitivity on FD001

Sequence length fixed at 80 cycles.

| GRU Units | RMSE | MAE | PHM08 Score |
| ---: | ---: | ---: | ---: |
| 16 | 15.1358 | 11.4570 | 9531.5710 |
| 32 | 10.5181 | 8.0344 | 4239.2649 |
| 64 | 10.6523 | 7.9783 | 4152.9596 |
| 128 | 10.1359 | 7.1543 | 5038.9119 |

The best model by RMSE and MAE used 128 GRU units. The best model by PHM08 Score used 64 GRU units. This suggests that increasing model capacity reduces average error, but can increase safety-weighted error. As with residual shrinkage, the preferred configuration depends on whether the project prioritises RMSE/MAE or PHM08 Score.

## Initial Interpretation

The first hybrid run does not beat the standalone GRU on FD001. This is still a valuable research result because it suggests that a residual XGBoost stage can over-correct GRU predictions, reducing average absolute error slightly while increasing larger errors that are punished by RMSE and PHM08 Score.

## Seeded Reproducibility Run

| Model | RMSE | MAE | PHM08 Score | Notes |
| --- | ---: | ---: | ---: | --- |
| GRU baseline | 11.2358 | 8.5036 | 5886.8071 | TensorFlow seed set to 42; sequence length 50 |
| GRU-XGBoost hybrid | 11.7302 | 8.4971 | 7986.1865 | Same seeded GRU stage; residual XGBoost slightly reduced MAE but increased RMSE and Score |

### Seeded Comparison Interpretation

The seeded comparison confirms the first-run pattern. XGBoost residual correction does not yet improve FD001 performance overall. It reduces MAE by only 0.0065 cycles, but increases RMSE by 0.4944 and increases PHM08 Score by 2099.3794. This suggests that the residual model is correcting many small errors while introducing a smaller number of larger high-penalty errors.

## Residual XGBoost Tuning

| Candidate | RMSE | MAE | PHM08 Score | Notes |
| --- | ---: | ---: | ---: | --- |
| very_conservative | 11.2223 | 8.1767 | 6832.9106 | Best tuned residual model by PHM08 Score |
| shallow_low_lr | 11.3016 | 8.1960 | 7024.1863 | Lower learning rate, shallow trees |
| shallow_medium_lr | 11.4919 | 8.3345 | 7464.0059 | More boosting rounds increased penalty |
| moderate_regularized | 11.5592 | 8.3703 | 7614.9471 | Deeper trees performed worse |

The best tuned hybrid slightly improves RMSE compared with the seeded GRU baseline (11.2223 vs 11.2358) and improves MAE more clearly (8.1767 vs 8.5036), but PHM08 Score remains worse (6832.9106 vs 5886.8071). This indicates that residual correction can reduce average error while still increasing safety-weighted penalty.

## Residual Shrinkage Tuning

| Residual Shrinkage | RMSE | MAE | PHM08 Score |
| ---: | ---: | ---: | ---: |
| 0.00 | 11.2358 | 8.5036 | 5886.8071 |
| 0.10 | 11.2047 | 8.4481 | 5942.9716 |
| 0.20 | 11.1802 | 8.3978 | 6007.3269 |
| 0.30 | 11.1622 | 8.3524 | 6079.9760 |
| 0.40 | 11.1509 | 8.3118 | 6160.9843 |
| 0.50 | 11.1462 | 8.2769 | 6250.7125 |
| 0.75 | 11.1636 | 8.2112 | 6513.3988 |
| 1.00 | 11.2223 | 8.1767 | 6832.9106 |

Best by PHM08 Score: shrinkage 0.00, which is the plain GRU baseline.

Best by RMSE: shrinkage 0.50, with RMSE 11.1462 and MAE 8.2769, but PHM08 Score worsens to 6250.7125.

### Shrinkage Interpretation

Residual shrinkage reveals a clear trade-off. Increasing the residual correction improves MAE monotonically and improves RMSE up to 0.50 shrinkage, but PHM08 Score worsens as correction strength increases. Because PHM08 Score penalises safety-critical prediction errors asymmetrically, the plain GRU remains the best FD001 model when Score is prioritised. A 0.50-shrinkage hybrid may be considered when RMSE or MAE is prioritised instead.
