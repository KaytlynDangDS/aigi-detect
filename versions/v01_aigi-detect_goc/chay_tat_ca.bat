@echo off
REM ============================================================================
REM  CHAY TAT CA - BAN HOI NGHI (Windows). Bam dup file nay, hoac go .\chay_tat_ca.bat trong Terminal VS Code.
REM  Lam lan luot: moi truong Python -> PyTorch CUDA -> thu vien -> smoke test -> tai du lieu (tiep phan thieu)
REM                -> chay 49 buoc (run_conf.py --may-yeu). Bi ngat thi chay lai: buoc da xong bo qua.
REM
REM  BA CAI DAT (sua o day neu can):
set DATA_ROOT=C:/Users/OS_MAY_002/Downloads/aigi-detect_2/aigi-data
set N_TRAIN=12000
set PROFILE=full
set MODE=--may-yeu
set MAX_MINUTES=60
set NO_LIMIT=S_clip_ft S_convnext
REM    DATA_ROOT = noi luu du lieu + ket qua
REM    N_TRAIN   = so anh MOI LOP train SD1.4; khop voi bo du lieu fit75 hien co (12k goc/lop).
REM    PROFILE   = full (110 buoc; ~3 ngay GTX 1650) | core (87 buoc) | conf (49 buoc)
REM    MODE      = --may-yeu cho GPU 4 GB (cache crop, 3 epoch, run phu 1 seed, EMA...); de trong neu GPU >= 12 GB
REM    MAX_MINUTES = buoc nao chay qua so phut nay thi DUNG va BO QUA (ghi runs/skipped_timeout.json); 0 = khong gioi han
REM    NO_LIMIT  = ma cac buoc KHONG ap gioi han tren (cach nhau boi dau cach); de trong neu khong co
REM ============================================================================
chcp 65001 >nul
set PYTHONUTF8=1
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set LOG=chay_tat_ca.log
echo ===== %date% %time% ===== >> %LOG%

REM ---------- 1. Python 3.10-3.12 (thu "python", neu bi Windows chuyen sang Store thi dung "py -3.11" / "py -3")
set PYEXE=
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul && set PYEXE=python
if not defined PYEXE py -3.11 -c "import sys" >nul 2>nul && set PYEXE=py -3.11
if not defined PYEXE py -3.12 -c "import sys" >nul 2>nul && set PYEXE=py -3.12
if not defined PYEXE py -3.10 -c "import sys" >nul 2>nul && set PYEXE=py -3.10
if not defined PYEXE (
  echo [LOI] Khong tim thay Python 3.10-3.12. Neu da cai: Settings ^> Apps ^> Advanced app settings ^> App execution aliases,
  echo       TAT python.exe va python3.exe. Chua cai: https://www.python.org/downloads/release/python-3119/ ^(tick "Add python.exe to PATH"^)
  pause & exit /b 1
)
echo Dung Python: %PYEXE%

REM ---------- 2. Moi truong .venv + PyTorch CUDA + thu vien
if not exist .venv\Scripts\python.exe (echo [1/6] Tao .venv ... & %PYEXE% -m venv .venv || (echo [LOI] Khong tao duoc .venv & pause & exit /b 1))
set "VENV_PY=%CD%\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (echo [LOI] Khong tim thay Python trong .venv & pause & exit /b 1)
"%VENV_PY%" -m pip install --upgrade pip >> %LOG% 2>&1
"%VENV_PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if errorlevel 1 (
  echo [2/6] Cai PyTorch CUDA ^(vai GB, 5-15 phut^) ...
  for %%C in (cu126 cu124 cu121) do (
    "%VENV_PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
    if errorlevel 1 "%VENV_PY%" -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/%%C >> %LOG% 2>&1
  )
)
"%VENV_PY%" -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHONG THAY GPU - kiem tra nvidia-smi')"
echo [3/6] Cai thu vien ...
"%VENV_PY%" -m pip install -r requirements.txt >> %LOG% 2>&1 || (echo [LOI] Cai thu vien loi - xem %LOG% & pause & exit /b 1)
"%VENV_PY%" -m pip cache purge >nul 2>nul

REM ---------- 3. Smoke test (chi lan dau)
if not exist .smoke_ok (
  echo [4/6] Smoke test tren anh gia lap ^(5-10 phut^) ...
  "%VENV_PY%" run_all.py --smoke || (echo [LOI] Smoke test loi - gui thong bao loi cho Claude & pause & exit /b 1)
  echo ok> .smoke_ok
)

REM ---------- 4. Chuyen du lieu cu tu D sang C (neu co va C chua co), roi doi co du lieu neu N_TRAIN thay doi
if /i not "%DATA_ROOT%"=="D:/aigi-data" if exist "D:\aigi-data" if not exist "%DATA_ROOT%" (
  echo Chuyen D:\aigi-data -^> %DATA_ROOT% ^(robocopy, co the mat 10-30 phut^) ...
  robocopy "D:\aigi-data" "%DATA_ROOT%" /E /MOVE /MT:8 /NFL /NDL /NJH /NJS >> %LOG% 2>&1
)
if exist .n_train (set /p N_TRAIN_OLD=<.n_train) else (set N_TRAIN_OLD=12000)
if not "!N_TRAIN_OLD!"=="%N_TRAIN%" (
  echo Co du lieu train doi !N_TRAIN_OLD! -^> %N_TRAIN%: ket qua cu cat sang runs_!N_TRAIN_OLD! ^(khong xoa^)
  if exist "%DATA_ROOT%\runs"  move "%DATA_ROOT%\runs"  "%DATA_ROOT%\runs_!N_TRAIN_OLD!"  >nul
  if exist "%DATA_ROOT%\cache" move "%DATA_ROOT%\cache" "%DATA_ROOT%\cache_!N_TRAIN_OLD!" >nul
  if exist lists move lists lists_!N_TRAIN_OLD! >nul
)
echo %N_TRAIN%> .n_train
set HF_HOME=%DATA_ROOT%/hf_cache

REM ---------- 5. Tai du lieu (loc + nen ngay khi tai; tai tiep phan con thieu)
echo [5/6] Tai du lieu ^(%N_TRAIN% anh/lop; vai gio tuy mang^) ...
"%VENV_PY%" -m src.prepare_data --root "%DATA_ROOT%" --plan fit75 --fit-n-raw %N_TRAIN% --fit-n-clean %N_TRAIN% --force genimage_sd14_fit || (echo [LOI] Tai du lieu loi - chay lai file nay de tai tiep & pause & exit /b 1)
"%VENV_PY%" -m src.prepare_data --root "%DATA_ROOT%" --usage

REM ---------- 6. Chay that
echo [6/6] CHAY THAT ^(PROFILE=%PROFILE%; GTX 1650: 1,5-3 ngay^). Dong Chrome/Edge/ChatGPT/Zalo de GPU ranh. Chay lai file nay se tiep tuc.
if /i "%PROFILE%"=="conf" ("%VENV_PY%" run_conf.py %MODE%) else ("%VENV_PY%" run_all.py --profile %PROFILE% %MODE% --max-minutes %MAX_MINUTES% --no-limit %NO_LIMIT%)
if errorlevel 1 (echo [LOI] Chay thuc nghiem loi - xem %LOG% & pause & exit /b 1)
if /i not "%PROFILE%"=="conf" "%VENV_PY%" -m src.short_paper --out paper/short
if errorlevel 1 (echo [LOI] Tao bao cao loi - xem %LOG% & pause & exit /b 1)
echo.
echo XONG. Bang/hinh cho bai: paper\short   Bang day du: paper\tables   Hinh: paper\figures   Log: %DATA_ROOT%/runs
pause
