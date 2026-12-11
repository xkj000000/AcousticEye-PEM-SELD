@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
start "" "%~dp0.venv\Scripts\pythonw.exe" -B "%~dp0acousticeye\tools\audio_spectrum.py" --open %*
exit /b %ERRORLEVEL%
