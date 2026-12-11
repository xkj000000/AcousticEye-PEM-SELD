@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
title AcousticEye Audio Spectrum
"..\.venv\Scripts\python.exe" -B -u tools\audio_spectrum.py --open %*
set "EXIT_STATUS=%ERRORLEVEL%"
echo.
pause
exit /b %EXIT_STATUS%
