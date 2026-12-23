@echo off
setlocal
pwsh.exe -NoProfile -File "%~dp0scripts\strong.ps1" -Start
if errorlevel 1 pause
