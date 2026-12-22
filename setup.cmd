@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || exit /b 1
)
if /i "%~1"=="demo" (
  ".venv\Scripts\python.exe" -m pip install -r requirements-demo.txt || exit /b 1
) else (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
)
echo Setup complete.
