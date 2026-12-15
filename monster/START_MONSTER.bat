@echo off
setlocal
cd /d "%~dp0"
 title Monster Battle Setup and Launcher
if exist ".venv\Scripts\python.exe" goto deps
set "PY="
py -3.12 -c "import sys" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3.11 -c "import sys" >nul 2>&1 && set "PY=py -3.11"
if not defined PY py -3 -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,14)" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,14)" >nul 2>&1 && set "PY=python"
if not defined PY goto nopy
%PY% -m venv .venv > setup_log.txt 2>&1
if errorlevel 1 goto failed
:deps
".venv\Scripts\python.exe" -c "import cv2,numpy; assert not hasattr(cv2,'currentUIFramework') or cv2.currentUIFramework()" >nul 2>&1
if not errorlevel 1 goto run
 echo Installing dependencies. Internet is needed for first setup.
".venv\Scripts\python.exe" -m pip install -r requirements-runtime.txt > setup_log.txt 2>&1
if errorlevel 1 goto failed
:run
".venv\Scripts\python.exe" launcher.py
if errorlevel 1 goto failed
exit /b 0
:nopy
 echo Install Python 3.12 from python.org, then double-click this file again.
 pause
 exit /b 1
:failed
 echo Setup or launch failed. Send setup_log.txt or startup_error.txt.
 if exist setup_log.txt type setup_log.txt
 pause
 exit /b 1
