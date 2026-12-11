@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
set PYTHONUTF8=1
set "ODAS_TOOLS=%CD%\external\odas-toolchain\ucrt64"
if not exist "%ODAS_TOOLS%\bin\gcc.exe" for %%P in ("%CD%\..\..\AcousticEye\external\odas-toolchain\ucrt64") do set "ODAS_TOOLS=%%~fP"
if not exist "%ODAS_TOOLS%\bin\gcc.exe" (
    echo ODAS compiler missing. Use ..\.venv\Scripts\python.exe tools\install_odas_toolchain.py
    exit /b 1
)
set "ODAS_BUILD=%CD%\build_odas"
if not "%~1"=="" set "ODAS_BUILD=%~f1"
set "PATH=%ODAS_TOOLS%\bin;%PATH%"
"..\.venv\Scripts\python.exe" -B tools\prepare_odas_windows.py --build-dir "%ODAS_BUILD%"
if errorlevel 1 exit /b 1
"D:\vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" -S native\odas -B "%ODAS_BUILD%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="%ODAS_TOOLS%/bin/gcc.exe" -DODAS_DEPENDENCIES="%ODAS_TOOLS%" -DCMAKE_MAKE_PROGRAM="D:\vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if errorlevel 1 exit /b 1
"D:\vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" --build "%ODAS_BUILD%" --parallel 2
exit /b %ERRORLEVEL%
