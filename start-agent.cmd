@echo off
setlocal
where pwsh.exe >nul 2>&1
if errorlevel 1 (
    echo Please install PowerShell 7 and see docs\AGENT-SETUP.md.
    pause
    exit /b 1
)
pwsh.exe -NoProfile -File "%~dp0start-agent.ps1"
if errorlevel 1 (
    echo Check the message above and docs\AGENT-SETUP.md.
    pause
    exit /b 1
)
