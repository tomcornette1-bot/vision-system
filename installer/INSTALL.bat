@echo off
setlocal
set "SRC=%~dp0app"
set "DEST=%USERPROFILE%\CortechVision"
echo ==== Cortech Vision installer ====
echo Install folder: %DEST%
echo.
if not exist "%SRC%\run.py" (echo Extract the whole zip first, then run INSTALL.bat from the extracted folder. & pause & exit /b 1)

where py >nul 2>nul && (set "PY=py") || (set "PY=python")
%PY% --version >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Trying to install it with winget...
  winget install -e --id Python.Python.3.13 --accept-source-agreements --accept-package-agreements
  echo.
  echo If Python installed, close this window and run INSTALL.bat again.
  echo Otherwise install Python 3 from python.org ^(tick "Add python.exe to PATH"^) and re-run.
  pause & exit /b 1
)

echo Copying files...
robocopy "%SRC%" "%DEST%" /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (echo Copy failed. & pause & exit /b 1)

echo Creating private Python environment...
%PY% -m venv "%DEST%\.venv" || (echo venv creation failed. & pause & exit /b 1)
"%DEST%\.venv\Scripts\python.exe" -m pip install --upgrade pip >nul
echo Installing packages ^(this can take a few minutes^)...
"%DEST%\.venv\Scripts\python.exe" -m pip install -r "%DEST%\requirements.txt" || (echo Package install failed. & pause & exit /b 1)

echo Creating shortcuts...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$w=New-Object -ComObject WScript.Shell; $d='%DEST%'; foreach($loc in @([Environment]::GetFolderPath('Desktop'),[Environment]::GetFolderPath('Programs'))){ $s=$w.CreateShortcut($loc+'\Cortech Vision.lnk'); $s.TargetPath=$d+'\.venv\Scripts\pythonw.exe'; $s.Arguments='run.py'; $s.WorkingDirectory=$d; $s.Save() }"

echo Running self-test...
set QT_QPA_PLATFORM=offscreen
"%DEST%\.venv\Scripts\python.exe" "%DEST%\run.py" --selftest > "%DEST%\selftest_result.txt" 2>&1
set QT_QPA_PLATFORM=
type "%DEST%\selftest_result.txt" | findstr /i "pass fail"
echo.
echo Installed. Launch with the "Cortech Vision" shortcut on your Desktop or Start menu.
echo First launch takes 10-20 s while fonts are indexed.
pause
