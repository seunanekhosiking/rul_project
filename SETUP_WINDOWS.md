# Windows Setup

## Problem: `where python` Shows WindowsApps

If this command:

```powershell
where.exe python
```

shows only:

```text
C:\Users\seuna\AppData\Local\Microsoft\WindowsApps\python.exe
```

then Python is not properly installed. That file is a Microsoft Store launcher placeholder, and it cannot run this project reliably.

## Recommended Fix

Install Python 3.11 or 3.12 with `winget`:

```powershell
winget install Python.Python.3.11
```

Close and reopen PowerShell, then verify:

```powershell
python --version
pip --version
where python
```

`where.exe python` should show a real Python install path before or instead of the WindowsApps path.

## Alternative Fix

Download Python from:

```text
https://www.python.org/downloads/windows/
```

During installation, tick:

```text
Add python.exe to PATH
```

Then reopen PowerShell and verify:

```powershell
python --version
pip --version
```

## Project Environment

After Python works:

```powershell
cd "C:\Users\seuna\Desktop\UNISA\Research Project\RUL_Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then run the first project steps:

```powershell
python 09_Code\Scripts\download_cmapss.py
python 09_Code\Scripts\preprocess_cmapss.py --subset FD001
python 09_Code\Scripts\train_xgboost_baseline.py --subset FD001
```
