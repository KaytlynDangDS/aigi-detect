@echo off
REM ============================================================================
REM  CHAY VIT TOI UU THOI GIAN - so sanh ViT truoc / sau khi ket hop dac trung
REM    GD1: ViT chi RGB
REM    GD2: ViT RGB + tung dac trung (wavelet, HH, Fourier, NPR, CLIP)
REM    GD3: ViT + tat ca dac trung (ERM) va + cong + phat V-REx
REM  Bam dup file nay. Bi ngat thi chay lai: buoc da xong tu bo qua.
REM  Ket qua: paper\vit   Log: chay_vit_toi_uu.log
REM
REM  Toi uu so voi chay_tat_ca.bat:
REM   - KHONG cai lai thu vien, KHONG smoke test, KHONG tai du lieu (da co)
REM   - Bo mo phong vae_flux (dang loi, chi dung lam VAL) va run VIT1_rgb_raw (chi de tinh DROP)
REM   - Test 600 anh/(generator, nhan), moi truong mo phong 4000 anh, 3 epoch, cache crop, EMA
REM  TRUOC KHI CHAY: tat cua so dang chay chay_tat_ca.bat / run_all.py (2 tien trinh cung luc se tranh GPU)
REM ============================================================================
chcp 65001 >nul
cd /d "%~dp0"
set DATA_ROOT=C:/Users/OS_MAY_002/Downloads/aigi-detect_2/aigi-data
set HF_HOME=%DATA_ROOT%/hf_cache
set PYTHONUNBUFFERED=1
set LOG=chay_vit_toi_uu.log

if not exist .venv\Scripts\activate.bat (
  echo [LOI] Chua co .venv - chay chay_tat_ca.bat mot lan truoc de cai moi truong.
  pause & exit /b 1
)
call .venv\Scripts\activate.bat
python -c "import torch,sys; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHONG THAY GPU'); sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (echo [LOI] Khong thay GPU - kiem tra nvidia-smi & pause & exit /b 1)

echo ===== %date% %time% ===== >> %LOG%
echo Cac buoc se chay:
python run_all.py --profile vittoiuu --list
echo.
echo Bat dau chay (dong Chrome/Zalo... de GPU ranh). Log chi tiet: %LOG%
python run_all.py --profile vittoiuu 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOG%' -Append"

echo.
echo XONG. Bang so sanh ViT: paper\vit\table_stages.md   Theo generator: paper\vit\table_auroc_wide.csv
pause
