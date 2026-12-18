@echo off
title Premiere Auto-Cut Builder v6.8
cd /d "%~dp0"
set "PATH=%~dp0bin;%PATH%"

if not exist "%~dp0venv\Scripts\python.exe" (
    echo [SETUP] Virtual environment not found. Running setup/repair...
    call "%~dp0repair_setup.bat"
    exit /b %errorlevel%
)

if not exist "%~dp0install_ok.flag" (
    echo [SETUP] Previous installation did not finish cleanly.
    echo Running repair_setup.bat to complete installation...
    call "%~dp0repair_setup.bat"
    if not exist "%~dp0install_ok.flag" exit /b 1
)

"%~dp0venv\Scripts\python.exe" "%~dp0launch.py"
if errorlevel 1 (
    echo.
    echo [ERROR] App exited with an error. Check logs\ or run repair_setup.bat.
    pause
)
