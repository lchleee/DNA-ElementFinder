@echo off
rem Resume remaining A/B ablation steps (B: svm k4 / rf k3 / rf k4 / CNN; A: CNN).
rem Paths are derived from this script location (%~dp0..), no machine-specific paths.
rem Override interpreter with: set PYTHON=C:\path\to\python.exe
setlocal
cd /d "%~dp0.."

if defined PYTHON (set "PY=%PYTHON%") else (set "PY=python")

rem Dependency check: fail fast if the interpreter is the Store stub or lacks deps.
"%PY%" -c "import sklearn, torch" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Cannot import sklearn/torch with "%PY%".
  echo         Activate the environment first: conda activate dna-ef
  echo         Or specify interpreter: set PYTHON=C:\path\to\python.exe
  exit /b 1
)

if not exist "data\processed\dataset_dinuc.tsv" (
  echo [ERROR] Missing data\processed\dataset_dinuc.tsv. Run: "%PY%" scripts\build_ablation_data.py
  exit /b 1
)
if not exist results mkdir results

echo === B svm k4 === >> results\ablation_timing.log
"%PY%" -m src.training.train --model svm --k 4 --seed 42 --split fixed > results\run_B_svm_k4.log 2>&1
echo B_svm_k4 %TIME% >> results\ablation_timing.log
"%PY%" -m src.training.train --model rf --k 3 --seed 42 --split fixed > results\run_B_rf_k3.log 2>&1
echo B_rf_k3 %TIME% >> results\ablation_timing.log
"%PY%" -m src.training.train --model rf --k 4 --seed 42 --split fixed > results\run_B_rf_k4.log 2>&1
echo B_rf_k4 %TIME% >> results\ablation_timing.log
"%PY%" -m src.training.train_cnn --seed 42 --split dinuc --dataset data/processed/dataset_dinuc.tsv > results\run_A_cnn.log 2>&1
echo A_cnn %TIME% >> results\ablation_timing.log
"%PY%" -m src.training.train_cnn --seed 42 --split fixed > results\run_B_cnn.log 2>&1
echo B_cnn %TIME% >> results\ablation_timing.log
echo ALL_DONE %TIME% >> results\ablation_timing.log
