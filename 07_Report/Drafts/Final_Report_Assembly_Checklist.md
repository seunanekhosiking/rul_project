# Final Report Assembly Checklist

## Draft Chapters

| Chapter | Draft File | Status | Next Action |
| --- | --- | --- | --- |
| Chapter 1: Introduction | `Chapter_1_Introduction_Draft.md` | Drafted | Check alignment with supervisor format |
| Chapter 2: Literature Review | `Chapter_2_Literature_Review_Draft.md` | Drafted with citation markers | Verify references and final citation style |
| Chapter 3: Methodology | `Chapter_3_Methodology_Draft.md` | Drafted | Add software/hardware details if required |
| Chapter 4: Implementation | `Chapter_4_Implementation_Draft.md` | Drafted | Add code screenshots or workflow diagram if required |
| Chapter 5: Results | `Chapter_5_Results_Draft.md` | Drafted | Insert sensitivity plots and final tables |
| Chapter 6: Discussion | `Chapter_6_Discussion_Draft.md` | Drafted | Check wording against final claims |
| Chapter 7: Conclusion and Future Work | `Chapter_7_Conclusion_Future_Work_Draft.md` | Drafted | Update after any extra experiments |

## Results Already Available

| Result Area | Status | Evidence Location |
| --- | --- | --- |
| FD001 XGBoost baseline | Complete | `06_Results/Tables/baseline_results.md` |
| FD001 GRU baseline | Complete | `06_Results/Tables/baseline_results.md` |
| FD001 GRU-XGBoost hybrid | Complete | `06_Results/Tables/baseline_results.md` |
| Residual XGBoost tuning | Complete | `06_Results/Tables/baseline_results.md` |
| Residual shrinkage | Complete | `06_Results/Tables/baseline_results.md` |
| XGBoost FD001-FD004 | Complete | `06_Results/Tables/baseline_results.md` |
| GRU FD001-FD004 | Complete | `06_Results/Tables/baseline_results.md` |
| GRU sequence-length sensitivity | Complete | `06_Results/Tables/sensitivity_gru_sequence_length_FD001.csv` |
| GRU-units sensitivity | Complete | `06_Results/Tables/sensitivity_gru_units_FD001.csv` |

## Figures Available

| Figure | File | Use In |
| --- | --- | --- |
| GRU sequence-length sensitivity | `06_Results/Figures/sensitivity_gru_sequence_length_FD001.png` | Chapter 5 |
| GRU-units sensitivity | `06_Results/Figures/sensitivity_gru_units_FD001.png` | Chapter 5 |

## Important Findings to Preserve

1. GRU outperformed XGBoost on FD001, FD002, and FD003 across all metrics.
2. GRU achieved the best PHM08 Score on all four CMAPSS subsets.
3. FD004 produced a metric-dependent result: XGBoost had better RMSE/MAE, but GRU had better PHM08 Score.
4. The initial GRU-XGBoost hybrid did not beat the standalone GRU by PHM08 Score.
5. Residual tuning and shrinkage improved RMSE/MAE but worsened PHM08 Score.
6. Sequence length 80 was best across RMSE, MAE, and PHM08 Score on FD001.
7. GRU units 128 was best by RMSE/MAE, while 64 was best by PHM08 Score.

## Citation Work Needed

Chapter 2 needs formal citations for:

- predictive maintenance and PHM background,
- NASA CMAPSS dataset documentation,
- GRU/LSTM RUL prediction studies,
- XGBoost RUL prediction studies,
- hybrid RUL prediction models,
- parameter sensitivity and uncertainty in RUL,
- edge deployment/compression studies.

Use the proposal reference list first, then add any additional papers approved by the supervisor.

Current reference bank: `07_Report/Drafts/References_Draft.md`

Status: at least 20 academic/technical sources have been added, with citation markers inserted into Chapter 2. The next step is to verify bibliographic details and convert `[R#]` markers into the required final format.

## Optional Experiments

These are useful but not required to keep the current report coherent:

| Experiment | Why It Helps | Priority |
| --- | --- | --- |
| Official CMAPSS test-set evaluation | Makes results comparable with published benchmarks | High |
| Hybrid evaluation on FD002-FD004 | Extends core hybrid claim across complexity | Medium |
| Dropout sensitivity | Adds another GRU hyperparameter | Medium |
| Learning-rate sensitivity | Adds optimisation behaviour analysis | Medium |
| XGBoost max-depth sensitivity | Adds XGBoost-stage sensitivity | Medium |
| Compression/quantisation/latency | Answers RQ4 | High if supervisor insists on RQ4 |

## Before Final Submission

- Confirm required university report format.
- Add title page, declaration, acknowledgements, abstract, table of contents, list of figures, and list of tables.
- Convert Markdown chapters into Word or LaTeX format.
- Insert figure captions and table captions.
- Add in-text citations.
- Add final reference list.
- Check all research questions are answered.
- Check RQ4 wording if compression experiments are not completed.
- Run spelling and grammar check.
- Check plagiarism/similarity requirements.
- Export final PDF.
