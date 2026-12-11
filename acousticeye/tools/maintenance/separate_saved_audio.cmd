@echo off
setlocal
cd /d "%~dp0..\.."
set PYTHONUTF8=1
title AcousticEye Offline ILRMA Separation
if "%~1"=="" (
    echo Drag a saved 48 kHz, 16-bit, four-channel WAV onto this CMD file.
    echo Output: recordings\review\timestamp_inputname
    echo This processes a saved file and never connects to the ESP32.
    pause
    exit /b 1
)
if not exist "..\.venv\Scripts\python.exe" (
    echo Missing the joint project Python environment. See ..\README.md.
    pause
    exit /b 1
)
echo Stationary recording experiment: learn from seconds 6-18, then apply to all.
echo Recommended input length: at least 18 seconds. Moving sources are not validated.
"..\.venv\Scripts\python.exe" -B -u tools\learned_music_separation.py --input "%~1" --output-root recordings\review --fit-start 6 --fit-seconds 12 --iterations 50
set "EXIT_STATUS=%ERRORLEVEL%"
echo.
pause
exit /b %EXIT_STATUS%
