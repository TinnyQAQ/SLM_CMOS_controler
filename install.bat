@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install pypylon
if errorlevel 1 echo Camera dependency missing. Simulation is still available.
pause
exit /b 0
:failed
echo Installation failed. Check Python and pip.
pause
exit /b 1
