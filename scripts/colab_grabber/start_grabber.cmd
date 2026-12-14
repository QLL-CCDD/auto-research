@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set NO_PROXY=127.0.0.1,localhost
cd /d "%~dp0"
echo ========================================================
echo   Google Colab GPU Auto-Grabber (Interactive Mode)
echo ========================================================
"E:\miniconda3\python.exe" -u colab_grabber.py %*
pause
