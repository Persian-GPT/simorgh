@echo off
rem Simorgh volunteer app: first run installs everything (a few GB), later runs start right away.
cd /d "%~dp0.."
if not exist .venv\Scripts\python.exe (
  echo Installing, this takes a while the first time...
  python -m venv .venv || (echo Python 3.12 is needed: https://www.python.org/downloads/ & pause & exit /b)
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r volunteer\requirements.txt
)
.venv\Scripts\python.exe volunteer\volunteer.py
pause
