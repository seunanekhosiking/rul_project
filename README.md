# RUL Project

Hybrid GRU-XGBoost Remaining Useful Life prediction on the NASA CMAPSS turbofan dataset.

## Approved Scope

The accepted project investigates whether a two-stage GRU-XGBoost model improves RUL prediction compared with standalone GRU and XGBoost baselines. The main evaluation uses NASA CMAPSS FD001, then extends to FD002-FD004 for robustness analysis. The project also includes one-parameter-at-a-time sensitivity analysis and deployment-oriented compression/latency evaluation.

## Folder Map

- `01_Proposal/`: accepted proposal files.
- `02_Literature_Review/`: papers, summaries, and reading matrix.
- `03_Data/Raw/`: original CMAPSS files.
- `03_Data/Processed/`: generated train/validation/test datasets.
- `04_Model_Development/`: notebooks or exploratory model work.
- `05_Experiments/`: experiment plans and run outputs.
- `06_Results/`: figures, tables, and logs for the report.
- `07_Report/`: report drafts and final submission.
- `09_Code/`: reproducible scripts and reusable Python modules.

## First Setup

On Windows, first check that Python is properly installed:

```powershell
python --version
where.exe python
```

If `where.exe python` only shows `C:\Users\seuna\AppData\Local\Microsoft\WindowsApps\python.exe`, follow [SETUP_WINDOWS.md](SETUP_WINDOWS.md).

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the CMAPSS dataset:

```powershell
python 09_Code\Scripts\download_cmapss.py
```

Preprocess FD001:

```powershell
python 09_Code\Scripts\preprocess_cmapss.py --subset FD001
```

Train the first XGBoost baseline:

```powershell
python 09_Code\Scripts\train_xgboost_baseline.py --subset FD001
```

Train the first GRU baseline:

```powershell
python 09_Code\Scripts\train_gru_baseline.py --subset FD001
```

Train the first GRU-XGBoost hybrid:

```powershell
python 09_Code\Scripts\train_hybrid_gru_xgboost.py --subset FD001
```

Tune the hybrid residual XGBoost stage:

```powershell
python 09_Code\Scripts\tune_hybrid_residual_xgboost.py --subset FD001
```

Tune residual shrinkage:

```powershell
python 09_Code\Scripts\tune_hybrid_residual_shrinkage.py --subset FD001
```

Generate the current results summary draft:

```powershell
python 09_Code\Scripts\make_results_summary.py
```

Run GRU sequence-length sensitivity analysis:

```powershell
python 09_Code\Scripts\sensitivity_gru_sequence_length.py --subset FD001
```

Run GRU-units sensitivity analysis:

```powershell
python 09_Code\Scripts\sensitivity_gru_units.py --subset FD001
```

Evaluate on the official CMAPSS test set:

```powershell
python 09_Code\Scripts\evaluate_xgboost_official_test.py --subset FD001
python 09_Code\Scripts\evaluate_gru_official_test.py --subset FD001
```

Compile the full report draft:

```powershell
python 09_Code\Scripts\compile_final_report.py
```

Create an Overleaf-ready LaTeX report:

```powershell
python 09_Code\Scripts\create_overleaf_report.py
```

## Immediate Research Milestones

1. Complete the reading matrix for 10-15 key papers.
2. Download and verify CMAPSS FD001-FD004.
3. Produce the FD001 preprocessing pipeline.
4. Train XGBoost baseline on FD001.
5. Train GRU baseline on FD001.
6. Implement GRU-XGBoost residual correction.
7. Generate first report tables: RMSE, MAE, PHM08 Score.

For the current step-by-step working guide, see [PROJECT_GUIDE.md](PROJECT_GUIDE.md).
