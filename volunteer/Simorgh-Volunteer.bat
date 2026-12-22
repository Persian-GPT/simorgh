@echo off
rem Simorgh volunteer: double-click to start. Needs nothing installed.
rem Everything goes into %USERPROFILE%\SimorghVolunteer (delete that folder to remove it all).
rem Code: https://github.com/Persian-GPT/simorgh/tree/main/volunteer
title Simorgh volunteer
if not defined SIMORGH_HOME set "SIMORGH_HOME=%USERPROFILE%\SimorghVolunteer"
if not exist "%SIMORGH_HOME%" mkdir "%SIMORGH_HOME%"
echo Getting the latest launcher...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; $d=$env:SIMORGH_HOME; try { Invoke-WebRequest 'https://raw.githubusercontent.com/Persian-GPT/simorgh/main/volunteer/launcher.ps1' -OutFile \"$d\launcher.new\"; Move-Item -Force \"$d\launcher.new\" \"$d\launcher.ps1\" } catch { }"
if not exist "%SIMORGH_HOME%\launcher.ps1" (
  echo Could not download the app. Check your internet connection and try again.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%SIMORGH_HOME%\launcher.ps1"
pause
