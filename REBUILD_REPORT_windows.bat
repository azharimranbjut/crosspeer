@echo off
rem Rebuilds results\tables, results\figures and results\manuscript_values.json from the finished runs.
rem It does not run any experiment. Details go to logs\report_only.log.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
if not exist logs mkdir logs
if not exist ".venv\Scripts\python.exe" (
  echo The Python environment is missing. Run RUN_ME_windows.bat first.> logs\report_only.log
  echo The Python environment is missing. Run RUN_ME_windows.bat first.
  timeout /t 10 >nul
  exit /b 1
)
echo Rebuilding tables and figures from the finished runs. This takes about a minute...
".venv\Scripts\python.exe" -m crosspeer report --results results > logs\report_only.log 2>&1
echo exit code %ERRORLEVEL%>> logs\report_only.log
echo Done. Details are in logs\report_only.log
timeout /t 5 >nul
