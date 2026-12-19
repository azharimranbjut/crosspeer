@echo off
setlocal EnableExtensions
title CrossPeer - quick check
cd /d "%~dp0"
echo ======================================================================
echo  CrossPeer QUICK CHECK: GPU setup, data download and a short test run
echo  Keep this window open. If it closes or the PC restarts, double-click
echo  this file again: finished parts are skipped.
echo  Progress is also written to logs\status.json and logs\run_*.log
echo ======================================================================
echo.

set "PY="
for %%V in (3.12 3.11 3.13 3.10 3.14) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  for %%P in ("%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" "%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe" "%ProgramData%\miniconda3\python.exe") do (
    if not defined PY if exist %%P set PY="%%~P"
  )
)
if not defined PY (
  echo Python 3.10 or newer was not found.
  echo Install Python 3.12 from https://www.python.org/downloads/windows/
  echo ^(tick "Add python.exe to PATH" during setup^), then double-click this file again.
  echo.
  pause
  exit /b 2
)
echo Using Python: %PY%
echo.

set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
%PY% "%~dp0setup_and_run.py" --quick --skip-sensitivity %*
set RC=%ERRORLEVEL%
echo.
if "%RC%"=="0" (
  echo Quick check finished. See results_quick\SUMMARY.md, then run RUN_ME_windows.bat for the full study.
) else (
  echo Stopped with code %RC%. The newest file in the logs folder says why.
)
echo.
pause
exit /b %RC%
