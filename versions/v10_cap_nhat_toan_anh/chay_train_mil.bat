@echo off
REM Train + test lai 10 run tren anh kich thuoc bat ky, KHONG cat anh (che do toan anh, run moi duoi _full).
REM Run cu va run _mil giu nguyen. Xem ke hoach:  chay_train_mil.bat --dry-run
REM Chi mo hinh chinh:  chay_train_mil.bat --runs VIT3_all_vrex_select VIT3_all_vrex_final_s0
REM Che do cat manh nhu ban truoc:  chay_train_mil.bat --mode tile
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HOME=%~dp0hf_cache
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python train_mil.py %*
pause
