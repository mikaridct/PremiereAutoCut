@echo off
title Premiere Auto-Cut Builder v6.8 - Repair / Finish Setup
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_deps.ps1"
if errorlevel 1 (
    echo.
    echo [ERROR] Setup encountered an issue. Review install_log.txt for details.
    pause
    exit /b 1
)
echo.
echo Setup/repair complete. You can now launch Premiere Auto-Cut Builder.
pause
