@echo off
cd /d "%~dp0"
if exist "..\.deltaforce-venv\Scripts\python.exe" (
    "..\.deltaforce-venv\Scripts\python.exe" -u -B gui_server.py --open
) else (
    python -u -B gui_server.py --open
)
if errorlevel 1 pause
