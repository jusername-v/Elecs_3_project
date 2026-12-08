@echo off
cd /d "%~dp0"
echo ============================================================
echo   MediaPipe Grip-Force Selection Robotic Gripping System
echo ============================================================
.\.venv\Scripts\python.exe main_controller.py %*
pause
