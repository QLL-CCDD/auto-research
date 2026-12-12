@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting Auto-Research Visual Dashboard at http://127.0.0.1:8768 ...
start "" http://127.0.0.1:8768
python dashboard\server.py --host 127.0.0.1 --port 8768
pause
