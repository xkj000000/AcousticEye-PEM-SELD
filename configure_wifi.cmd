@echo off
if "%~1"=="" (
    call "%~dp0start_audio_visualization.cmd" --setup-wifi
    exit /b
)
call "%~dp0acousticeye\configure_wifi.cmd" %*
exit /b %ERRORLEVEL%
