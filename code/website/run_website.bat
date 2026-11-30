@echo off
REM Starts the website at http://127.0.0.1:8000 (uses backend\.venv if it exists)
cd /d "%~dp0backend"
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (set PY=python)
%PY% -m uvicorn app.main:app --port 8000
