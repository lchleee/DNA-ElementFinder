@echo off
cd /d D:\学习\生物信息学\DNA-ElementFinder
set PY=D:\conda_envs\dna-ef\python.exe
echo === B svm k4 === >> results\ablation_timing.log
%PY% -m src.training.train --model svm --k 4 --seed 42 --split fixed > results\run_B_svm_k4.log 2>&1
echo B_svm_k4 %TIME% >> results\ablation_timing.log
%PY% -m src.training.train --model rf --k 3 --seed 42 --split fixed > results\run_B_rf_k3.log 2>&1
echo B_rf_k3 %TIME% >> results\ablation_timing.log
%PY% -m src.training.train --model rf --k 4 --seed 42 --split fixed > results\run_B_rf_k4.log 2>&1
echo B_rf_k4 %TIME% >> results\ablation_timing.log
%PY% -m src.training.train_cnn --seed 42 --split dinuc --dataset data/processed/dataset_dinuc.tsv > results\run_A_cnn.log 2>&1
echo A_cnn %TIME% >> results\ablation_timing.log
%PY% -m src.training.train_cnn --seed 42 --split fixed > results\run_B_cnn.log 2>&1
echo B_cnn %TIME% >> results\ablation_timing.log
echo ALL_DONE %TIME% >> results\ablation_timing.log
