@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PROJECT_PYTHONW=%USERPROFILE%\.conda\envs\PTTF\pythonw.exe"
if exist "%PROJECT_PYTHONW%" (
  start "" "%PROJECT_PYTHONW%" desktop_app.py
  exit /b
)
set "PROJECT_PYTHON=%USERPROFILE%\.conda\envs\PTTF\python.exe"
if exist "%PROJECT_PYTHON%" (
  "%PROJECT_PYTHON%" desktop_app.py
  exit /b
)
python desktop_app.py