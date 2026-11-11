@echo off
REM Run bo sung: ViT THUAN (ViT-S/16 pretrained, chi anh RGB, khong dac trung thu cong / CLIP / cong / MIL) - train + test toan anh.
REM Xem ke hoach:  chay_train_vit_thuan.bat --dry-run
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HOME=C:/Users/OS_MAY_002/Downloads/aigi-detect_2/aigi-data/hf_cache
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python train_vit_thuan.py %*
pause
