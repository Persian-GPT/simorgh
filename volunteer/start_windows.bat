@echo off
rem Same as Simorgh-Volunteer.bat (needs nothing installed): always runs the latest code from GitHub.
set "SIMORGH_HOME=%~dp0..\.volunteer-home"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher.ps1"
pause
