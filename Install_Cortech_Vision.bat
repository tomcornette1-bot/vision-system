@echo off
setlocal
cd /d "%~dp0"
echo === Cortech Vision installer ===
where py >nul 2>nul
if %errorlevel%==0 (set "PY=py") else (set "PY=python")
%PY% --version || (echo Python not found. Install Python 3 from python.org and tick "Add to PATH". & pause & exit /b 1)
echo Installing required packages...
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements.txt || (echo Package install failed. & pause & exit /b 1)
echo Creating desktop shortcut...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut($d+'\Cortech Vision.lnk'); $s.TargetPath=(Get-Command $env:PY -ErrorAction SilentlyContinue).Source; if(-not $s.TargetPath){$s.TargetPath=(Get-Command python).Source}; $s.Arguments='run.py'; $s.WorkingDirectory='%~dp0'; $s.Save()"
echo.
echo Done. Launch with the "Cortech Vision" desktop shortcut, or: %PY% run.py
pause
