@echo off
cd /d "%~dp0"
echo Starting the local Atlus engine. Keep this window open during the presentation.
echo If the engine is already running, open http://127.0.0.1:8765/
set "ROOT=.."
if not exist "..\atlus-surrogate" set "ROOT=..\.."
"%ROOT%\atlus\.venv\Scripts\python.exe" -B server.py --open
pause
