@echo off
chcp 65001 >nul
cd /d "%~dp0"
python ghep_trong_so.py %*
pause
