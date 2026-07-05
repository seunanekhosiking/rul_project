import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import TABLES_DIR, ensure_project_dirs


SUMMARY = """# Chapter 5 Results Summary Draft

## Baseline and Hybrid Evaluation on FD001

The first set of experiments evaluated XGBoost, GRU, and GRU-XGBoost models on the FD001 subset. FD001 is the lowest-complexity CMAPSS subset, containing one operating condition and one fault mode.

| Model | RMSE | MAE | PHM08 Score |
| --- | ---: | ---: | ---: |
| XGBoost baseline | 16.8675 | 12.1346 | 32826.6165 |
| Seeded GRU baseline | 11.2358 | 8.5036 | 5886.8071 |
| Seeded GRU-XGBoost hybrid | 11.7302 | 8.4971 | 7986.1865 |
| Tuned hybrid, very conservative | 11.2223 | 8.1767 | 6832.9106 |
| Shrinkage hybrid, alpha 0.50 | 11.1462 | 8.2769 | 6250.7125 |

The GRU baseline substantially outperformed XGBoost on FD001. The initial GRU-XGBoost hybrid did not improve overall performance. Tuning and residual shrinkage improved RMSE and MAE, but the PHM08 Score remained best for the plain GRU. This indicates that residual correction can reduce average prediction error while increasing safety-weighted errors.

## Residual Shrinkage Finding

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

Residual shrinkage produced a clear trade-off. Increasing the correction strength improved MAE and improved RMSE up to alpha 0.50, but PHM08 Score worsened as correction strength increased. Therefore, the best model depends on the metric priority: GRU is best by PHM08 Score, while the 0.50-shrinkage hybrid is best by RMSE.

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

The best sequence length was 80 cycles, which achieved the best RMSE, MAE, and PHM08 Score. The sensitivity pattern indicates that short windows of 20-30 cycles do not provide enough degradation history, while longer windows improve temporal context. This supports the importance of sequence length as a key GRU hyperparameter.

## GRU Units Sensitivity on FD001

The GRU-units sensitivity experiment fixed sequence length at 80 cycles and varied the number of GRU units.

| GRU Units | RMSE | MAE | PHM08 Score |
| ---: | ---: | ---: | ---: |
| 16 | 15.1358 | 11.4570 | 9531.5710 |
| 32 | 10.5181 | 8.0344 | 4239.2649 |
| 64 | 10.6523 | 7.9783 | 4152.9596 |
| 128 | 10.1359 | 7.1543 | 5038.9119 |

The best model by RMSE and MAE used 128 GRU units, while the best model by PHM08 Score used 64 units. This indicates a metric-dependent capacity trade-off: larger capacity reduced average error but increased safety-weighted penalty compared with the 64-unit model.

## Cross-Subset Robustness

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

GRU achieved the best PHM08 Score on all four subsets. On FD001, FD002, and FD003, GRU also achieved the best RMSE and MAE. FD004 produced a metric-dependent result: XGBoost had slightly lower RMSE and MAE, while GRU achieved the lower PHM08 Score. This supports the conclusion that temporal modelling improves safety-weighted RUL prediction, but the benefit is affected by subset complexity and the chosen evaluation metric.

## Current Answer to Research Questions

RQ1: On FD001, GRU outperforms both XGBoost and the initial GRU-XGBoost hybrid by PHM08 Score. A tuned shrinkage hybrid improves RMSE and MAE but not PHM08 Score.

RQ2: Sequence length, GRU units, and residual correction strength are sensitive. Sequence length 80 produced the best GRU result on FD001. For GRU units, 128 units produced the best RMSE/MAE, while 64 units produced the best PHM08 Score. Larger XGBoost correction improves MAE but worsens PHM08 Score, indicating a trade-off between average error and safety-weighted error.

RQ3: GRU is more robust than XGBoost by PHM08 Score across FD001-FD004. However, FD004 shows that model ranking can change when RMSE/MAE are prioritised.

RQ4: Edge deployment has not yet been evaluated.
"""


def main() -> None:
    ensure_project_dirs()
    output_path = TABLES_DIR / "chapter_5_results_summary_draft.md"
    output_path.write_text(SUMMARY, encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
