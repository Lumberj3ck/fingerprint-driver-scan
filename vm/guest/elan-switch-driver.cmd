@echo off
rem Right-click -> Run as administrator
net session >nul 2>&1 || (echo Please right-click this file and choose "Run as administrator". & pause & exit /b 1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0elan-switch-driver.ps1"
pause
