@echo off
cd /d "%~dp0"
where pythonw.exe >nul 2>nul
if errorlevel 1 goto console
start "" pythonw.exe "%~dp0app\video_demo_desktop.py"
exit /b 0
:console
python "%~dp0app\video_demo_desktop.py"
if errorlevel 1 pause
