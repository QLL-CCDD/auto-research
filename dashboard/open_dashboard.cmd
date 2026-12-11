@echo off
chcp 65001 >nul
set "DASH_URL=http://127.0.0.1:8768"
set "SERVER_PY=C:\Users\33539\Desktop\auto\auto-research\dashboard\server.py"
set "PYTHONW=E:\miniconda3\pythonw.exe"
if not exist "%PYTHONW%" set "PYTHONW=pythonw"

powershell -NoProfile -Command "$c = New-Object System.Net.Sockets.TcpClient; try { if ($c.ConnectAsync('127.0.0.1', 8768).Wait(500) -and $c.Connected) { exit 0 } else { exit 1 } } finally { $c.Dispose() }"
if %errorlevel% neq 0 (
    start "" /B "%PYTHONW%" "%SERVER_PY%" --host 127.0.0.1 --port 8768
    powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { $c = New-Object System.Net.Sockets.TcpClient; try { if ($c.ConnectAsync('127.0.0.1', 8768).Wait(300) -and $c.Connected) { break } } finally { $c.Dispose() }; Start-Sleep -Milliseconds 250 }"
)

start "" "%DASH_URL%"
exit /b 0
