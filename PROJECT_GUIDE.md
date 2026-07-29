# Project Guide

This file tracks where the project is right now and what to do next.

## Current Status

The proposal has been accepted. The project implementation has started.

Completed:

- CMAPSS dataset downloaded and extracted.
- FD001-FD004 preprocessing completed.
- XGBoost baseline trained on FD001.
- GRU baseline trained on FD001.
- First GRU-XGBoost hybrid trained on FD001.

## Current Results

| Model | Dataset | RMSE | MAE | PHM08 Score | Interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| XGBoost baseline | FD001 | 16.8675 | 12.1346 | 32826.6165 | Weakest first baseline |
| GRU baseline | FD001 | 10.4463 | 7.8584 | 4634.6568 | Best result so far |
| GRU-XGBoost hybrid | FD001 | 11.1038 | 7.8575 | 7172.5710 | Did not beat GRU; likely residual over-correction |

## Seeded Reproducibility Results

| Model | Dataset | RMSE | MAE | PHM08 Score | Interpretation |
| --- | --- | ---: | ---: | ---: | --- |
| GRU baseline | FD001 | 11.2358 | 8.5036 | 5886.8071 | Seeded comparison anchor |
| GRU-XGBoost hybrid | FD001 | 11.7302 | 8.4971 | 7986.1865 | Slightly better MAE, worse RMSE and Score |
| Tuned hybrid, very conservative | FD001 | 11.2223 | 8.1767 | 6832.9106 | Better RMSE and MAE, still worse Score |
| Shrinkage hybrid, alpha 0.50 | FD001 | 11.1462 | 8.2769 | 6250.7125 | Best RMSE, but worse Score than GRU |

## XGBoost Cross-Subset Results

| Subset | RMSE | MAE | PHM08 Score | Interpretation |
| --- | ---: | ---: | ---: | --- |
| FD001 | 16.8675 | 12.1346 | 32826.6165 | Low complexity |
| FD002 | 19.7141 | 14.3863 | 163871.0354 | Six operating conditions make prediction harder |
| FD003 | 15.8481 | 10.6171 | 44314.0582 | Two fault modes, but one operating condition |
| FD004 | 19.6920 | 13.8464 | 173018.2425 | Highest complexity; worst Score |

## Official FD001 Test-Set Results

| Model | RMSE | MAE | PHM08 Score | Interpretation |
| --- | ---: | ---: | ---: | --- |
| XGBoost | 17.8593 | 13.0812 | 766.5482 | Better RMSE/MAE |
| GRU | 17.9830 | 13.7899 | 494.0451 | Better PHM08 Score |

## Official FD002 Test-Set Results

| Model | RMSE | MAE | PHM08 Score | Interpretation |
| --- | ---: | ---: | ---: | --- |
| XGBoost | 29.0047 | 20.6039 | 10208.6793 | Best across all metrics |
| GRU | 35.3960 | 23.8744 | 56606.4785 | Current FD001-tuned GRU does not transfer well |

## Official FD003 Test-Set Results

| Model | RMSE | MAE | PHM08 Score | Interpretation |
| --- | ---: | ---: | ---: | --- |
| XGBoost | 21.7736 | 16.5118 | 2212.0561 | Weaker than GRU |
| GRU | 15.0639 | 12.1029 | 365.6365 | Best across all metrics |

## Official FD004 Test-Set Results

| Model | RMSE | MAE | PHM08 Score | Interpretation |
| --- | ---: | ---: | ---: | --- |
| XGBoost | 30.0786 | 22.5770 | 8257.7372 | Better RMSE and Score |
| GRU | 31.3834 | 22.1992 | 12589.0282 | Slightly better MAE |

## GRU Cross-Subset Results

| Subset | RMSE | MAE | PHM08 Score | Interpretation |
| --- | ---: | ---: | ---: | --- |
| FD001 | 11.2358 | 8.5036 | 5886.8071 | Strong low-complexity result |
| FD002 | 19.1051 | 14.1151 | 98304.1361 | Better than XGBoost on all metrics |
| FD003 | 11.0741 | 7.8815 | 7225.0725 | Strong improvement over XGBoost |
| FD004 | 19.8218 | 14.5256 | 162084.1400 | Better Score than XGBoost, but worse RMSE/MAE |

## Cross-Subset Finding

GRU achieves the best PHM08 Score on all four subsets. This supports the argument that temporal modelling is valuable for safety-critical RUL prediction. However, FD004 is mixed: XGBoost has better RMSE and MAE, while GRU has better PHM08 Score.

## Sequence-Length Sensitivity Result

| Best Parameter | Value | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: | ---: |
| GRU sequence length | 80 | 10.6523 | 7.9783 | 4152.9596 |

Sequence length 80 was best by all three metrics on FD001.

## GRU-Units Sensitivity Result

| Best By | Units | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: | ---: |
| RMSE/MAE | 128 | 10.1359 | 7.1543 | 5038.9119 |
| PHM08 Score | 64 | 10.6523 | 7.9783 | 4152.9596 |

Increasing GRU units improves RMSE and MAE, but 64 units is safer by PHM08 Score.

## What This Means

The first result does not prove the proposal wrong. It gives the project a real research direction:

> A simple GRU-XGBoost residual correction stage does not automatically improve RUL prediction on FD001. The hybrid must be tuned and analysed to determine when, why, and under which settings it helps or hurts.

That fits the accepted proposal because parameter sensitivity analysis is one of the main contributions.

## Next Step

Re-run the GRU and hybrid after the reproducibility seed update. This makes the comparison fairer.

The seeded GRU, seeded hybrid, residual XGBoost tuning, and residual shrinkage runs are complete. The shrinkage result shows a useful trade-off: alpha 0.50 gives the best RMSE, but alpha 0.00, the plain GRU, gives the best PHM08 Score.

Next, read the methodology draft and mark anything your supervisor requires that is missing.

Draft files:

- `07_Report\Drafts\Chapter_1_Introduction_Draft.md`
- `07_Report\Drafts\Chapter_2_Literature_Review_Draft.md`
- `07_Report\Drafts\Chapter_3_Methodology_Draft.md`
- `07_Report\Drafts\Chapter_4_Implementation_Draft.md`
- `07_Report\Drafts\Chapter_5_Results_Draft.md`
- `07_Report\Drafts\Chapter_6_Discussion_Draft.md`
- `07_Report\Drafts\Chapter_7_Conclusion_Future_Work_Draft.md`
- `07_Report\Drafts\Final_Report_Assembly_Checklist.md`
- `07_Report\Drafts\References_Draft.md`

Official FD001-FD004 test-set evaluation is complete. Reference drafting has started with more than 20 academic/technical sources, and Chapter 2 now has citation markers.

Final report compiler added:

```powershell
python 09_Code\Scripts\compile_final_report.py
```

Output: `07_Report\Drafts\Final_Report_Compiled_Draft.md`

Overleaf report generator added:

```powershell
python 09_Code\Scripts\create_overleaf_report.py
```

Output: `07_Report\Overleaf\main.tex`

Next recommended step: compile the Overleaf LaTeX report and review formatting.

## After That

If the seeded hybrid still underperforms GRU, the next experiment will tune the XGBoost residual stage:

- smaller `max_depth`
- lower `learning_rate`
- fewer `n_estimators`
- regularisation using `reg_alpha` and `reg_lambda`

The goal is to stop XGBoost from over-correcting GRU predictions.
