@echo off
if "%~1"=="" (
    call "%~dp0start_audio_visualization.cmd"
    exit /b
)
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
title AcousticEye PEM - Recording and Diagnosis
".venv\Scripts\python.exe" -u bridge\monitor.py run %*
set "EXIT_STATUS=%ERRORLEVEL%"
pause
exit /b %EXIT_STATUS%
