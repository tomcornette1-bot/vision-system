@echo off
set "APP_DIR=%USERPROFILE%\CortechVision"
if not exist "%APP_DIR%\run.py" (
  echo Could not find run.py in: %APP_DIR%
  echo Run INSTALL.bat from the installer zip first.
  pause
  exit /b 1
)
cd /d "%APP_DIR%"
"%APP_DIR%\.venv\Scripts\python.exe" run.py
if errorlevel 1 (
  echo.
  echo Cortech Vision exited with an error.
  pause
)
