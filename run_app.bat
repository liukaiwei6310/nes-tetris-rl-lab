@echo off
set "PROJECT_DIR=%~dp0"
if exist "%PROJECT_DIR%.venv\Scripts\pythonw.exe" (
  start "" "%PROJECT_DIR%.venv\Scripts\pythonw.exe" "%PROJECT_DIR%ui\app.py"
  exit /b 0
)
start "" pythonw "%PROJECT_DIR%ui\app.py"
