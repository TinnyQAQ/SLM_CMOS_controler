@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B main.py
) else (
  python -B main.py
)
if errorlevel 1 pause
