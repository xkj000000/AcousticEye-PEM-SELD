@echo off
call "%~dp0..\start_monitor.cmd" %*
exit /b %ERRORLEVEL%
