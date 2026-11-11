@echo off
REM ============================================================================
REM  DEMO 4 dac trung cuc bo: mo hinh GOP 4 dac trung (RGB + WPT + HH + NPR)
REM  so sanh voi 4 mo hinh train rieng tung dac trung (RGB, WPT, HH, NPR).
REM  Cach dung:
REM    - Bam dup: chay tren cac anh mau trong thu muc demo_anh
REM    - Keo tha anh / thu muc anh vao file nay: chay tren anh cua ban
REM  Ket qua: demo_4_dac_trung.html (tu mo trong trinh duyet) + demo_4_dac_trung_ket_qua.csv
REM  Lan dau: tao .venv + cai thu vien (vai GB) -> can Internet. Khong can CLIP.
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
python -m src.demo --runs VIT3_local4_erm_full_s0 VIT1_rgb_deb_full_s0 VIT2_wpt_deb_full_s0 VIT2_hh_deb_full_s0 VIT2_npr_deb_full_s0 --images %IMGS% --html demo_4_dac_trung.html --csv demo_4_dac_trung_ket_qua.csv
if errorlevel 1 (echo [LOI] Demo loi - xem thong bao phia tren & pause & exit /b 1)
start "" demo_4_dac_trung.html
pause
