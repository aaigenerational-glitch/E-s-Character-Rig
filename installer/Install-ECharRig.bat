@echo off
rem E's Char Rig installer launcher (Windows). Double-click to install.
rem   Install-ECharRig.bat            install from this checkout
rem   Install-ECharRig.bat -Update    update to latest from GitHub
rem   Install-ECharRig.bat -Rollback  restore newest backup
rem   Install-ECharRig.bat -DryRun    show actions, change nothing
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
