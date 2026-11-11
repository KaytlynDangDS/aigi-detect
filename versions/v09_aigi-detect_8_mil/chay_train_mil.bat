@echo off
REM Train + test lai 10 run voi cach cat moi (anh kich thuoc bat ky, nhieu manh 256x256 lien ket bang MIL).
REM Run cu giu nguyen; run moi co duoi _mil. Uoc tinh GTX 1650: ~20 gio cho ca 10 run (K=4 manh/anh).
REM Nhanh hon: --tiles-train 2 (khoang mot nua thoi gian).
REM Chi train mo hinh chinh (~4 gio):  chay_train_mil.bat --runs VIT3_all_vrex_select VIT3_all_vrex_final_s0
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HOME=%~dp0hf_cache
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python train_mil.py %*
pause
