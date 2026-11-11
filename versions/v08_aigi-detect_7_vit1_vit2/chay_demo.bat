@echo off
REM ============================================================================
REM  DEMO phat hien anh AI - mo hinh ViT + tat ca dac trung + phat V-REx (VIT3_all_vrex_final_s0)
REM  Cach dung:
REM    - Bam dup: chay tren cac anh mau trong thu muc demo_anh
REM    - Keo tha anh / thu muc anh vao file nay: chay tren anh cua ban
REM  Ket qua: demo.html (tu mo trong trinh duyet) + demo_ket_qua.csv
REM  Lan dau: tao .venv + cai thu vien (vai GB) va tai CLIP ViT-L/14 (~900 MB) -> can Internet.
REM  Khong can GPU (CPU chay duoc, cham hon). Khong can du lieu GenImage.
REM ============================================================================
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HOME=%~dp0hf_cache

if not exist .venv\Scripts\activate.bat (
  echo [1/2] Tao moi truong .venv va cai thu vien ^(lan dau, 10-30 phut^) ...
  python -m venv .venv || (echo [LOI] Can Python 3.10-3.12 trong PATH & pause & exit /b 1)
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 || pip install torch torchvision
  pip install -r requirements.txt || (echo [LOI] Cai thu vien loi & pause & exit /b 1)
) else (
  call .venv\Scripts\activate.bat
)

set IMGS=demo_anh
if not "%~1"=="" set IMGS=%*
echo [2/2] Chay demo tren: %IMGS%
python -m src.demo --run VIT3_all_vrex_final_s0 --images %IMGS% --html demo.html --csv demo_ket_qua.csv
if errorlevel 1 (echo [LOI] Demo loi - xem thong bao phia tren & pause & exit /b 1)
start "" demo.html
pause
