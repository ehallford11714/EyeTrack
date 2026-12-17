@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto check
py -3.12 -m venv .venv
if errorlevel 1 goto fail
:check
".venv\Scripts\python.exe" -c "import mediapipe as mp, tkinter, cv2, psycopg, scipy; assert mp.__version__ == '0.10.21'" >nul 2>&1
if not errorlevel 1 goto launch
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
:launch
if defined EYETRACK_BLIND (
  start "" ".venv\Scripts\pythonw.exe" app.py --postgres --blind
) else (
  start "" ".venv\Scripts\pythonw.exe" app.py --postgres --motion
)
exit /b 0
:fail
echo Unable to start EyeTrack. Please check Python 3.12 and the installation messages.
pause
exit /b 1
