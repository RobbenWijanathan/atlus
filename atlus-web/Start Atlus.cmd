@echo off
cd /d "%~dp0"
echo Starting the local Atlus engine. Keep this window open during the presentation.
echo If the engine is already running, open http://127.0.0.1:8765/
set "ROOT=.."
if not exist "..\atlus-surrogate" set "ROOT=..\.."
if exist "%ROOT%\atlus-surrogate\dataset\outputs\c1\plan.json" if exist "%ROOT%\atlus-pre-c2\src\atlus\simulation\c1_score.py" if exist "%ROOT%\atlus\.venv\Scripts\python.exe" goto native
echo Docker is required for a fresh checkout. Wait for "Atlus ready" before opening the link.
docker compose up --build
goto done
:native
"%ROOT%\atlus\.venv\Scripts\python.exe" -B server.py --open
:done
pause
