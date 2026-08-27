@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src;%PYTHONPATH%"

set "PYTHON_CMD="
if defined PYTHON_EXE if exist "%PYTHON_EXE%" set "PYTHON_CMD=%PYTHON_EXE%"
if not defined PYTHON_CMD if exist ".venv\Scripts\python.exe" set "PYTHON_CMD=%CD%\.venv\Scripts\python.exe"
if not defined PYTHON_CMD for /f "delims=" %%P in ('where python 2^>nul') do if not defined PYTHON_CMD echo %%P | findstr /i /v "WindowsApps" >nul && set "PYTHON_CMD=%%P"

if not defined PYTHON_CMD (
  echo BLOCKED_RELEASE_CHECK reason=PYTHON_NOT_FOUND
  echo Create .venv or set PYTHON_EXE to a real python.exe.
  exit /b 3
)

"%PYTHON_CMD%" -m pytest -q
if errorlevel 1 goto :failed

"%PYTHON_CMD%" scripts\run_demo.py
if errorlevel 1 goto :failed

"%PYTHON_CMD%" scripts\publication_guard.py .
if errorlevel 1 goto :failed

echo PASS_RELEASE_CHECK
exit /b 0

:failed
set RC=%ERRORLEVEL%
echo BLOCKED_RELEASE_CHECK rc=%RC%
exit /b %RC%
