@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto check
echo Creating a local environment with Python 3.12...
py -3.12 -m venv .venv
if errorlevel 1 goto fail
:check
".venv\Scripts\python.exe" -c "import cv2, mediapipe as m, tkinter; assert m.__version__ == '0.10.21'" >nul 2>&1
if not errorlevel 1 goto launch
echo Installing local test dependencies. This first setup needs internet access.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
:launch
".venv\Scripts\python.exe" reading_lab.py live --open
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check the message above and see README.md for setup and camera help.
pause
exit /b 1
