@echo off
cd /d "%~dp0"
set "ROOT=.."
if not exist "..\atlus-surrogate" set "ROOT=..\.."
if exist "%ROOT%\atlus-surrogate\dataset\outputs\c1\plan.json" if exist "%ROOT%\atlus-pre-c2\src\atlus\simulation\c1_score.py" if exist "%ROOT%\atlus\.venv\Scripts\pythonw.exe" goto native
echo Docker is required for a fresh checkout. Wait for "Atlus ready" before opening the link.
docker compose up --build
goto done
:native
start "" "%ROOT%\atlus\.venv\Scripts\pythonw.exe" -B launch.py
exit /b
:done
pause
