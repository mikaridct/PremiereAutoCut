@echo off
title Build PremiereAutoCut_Setup.exe
cd /d "%~dp0"

set "ISCC="
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC (
    where iscc >nul 2>&1
    if not errorlevel 1 set "ISCC=iscc"
)

if not defined ISCC goto :missing_iscc

echo Compiling PremiereAutoCut_Setup.exe...
"%ISCC%" "%~dp0installer\PremiereAutoCut.iss"
if errorlevel 1 (
    echo.
    echo [ERROR] Compilation failed. See the error message above.
    pause
    exit /b 1
)

echo.
echo [DONE] Built: %~dp0Output\PremiereAutoCut_Setup.exe
explorer "%~dp0Output"
pause
exit /b 0

:missing_iscc
echo [ERROR] Inno Setup 6 ISCC.exe was not found.
echo Install it from: https://jrsoftware.org/isinfo.php
echo Or run in Command Prompt: winget install -e --id JRSoftware.InnoSetup
pause
exit /b 1
