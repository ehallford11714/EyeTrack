@echo off
setlocal
set "EYETRACK_BLIND=1"
set "studio=%~dp0Start-EyeTrack.cmd"
if exist "%studio%" goto launch
set "studio=%USERPROFILE%\Desktop\EyeTrack\Start-EyeTrack.cmd"
if exist "%studio%" goto launch
set "studio=%~dp0EyeTrack\Start-EyeTrack.cmd"
if exist "%studio%" goto launch
echo Extract the EyeTrack folder onto your Desktop or next to this launcher.
pause
exit /b 1
:launch
call "%studio%"
exit /b %errorlevel%
