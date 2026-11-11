@echo off
REM Train + danh gia mo hinh gop 4 dac trung (RGB, WPT, HH, NPR) - bo FFT va CLIP. GTX 1650: khoang 2-3 gio.
REM Xem truoc cau hinh:  chay_train_4_dac_trung.bat --dry-run
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HOME=%~dp0hf_cache
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python train_4_dac_trung.py %*
pause
