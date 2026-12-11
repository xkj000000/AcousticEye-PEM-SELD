@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
title AcousticEye Wi-Fi Setup
"..\.venv\Scripts\python.exe" -B -u tools\configure_wifi.py %*
set "EXIT_STATUS=%ERRORLEVEL%"
echo.
pause
exit /b %EXIT_STATUS%
