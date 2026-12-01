@echo off
rem Starts the web demo (builds the renderers first if needed).
setlocal
cd /d "%~dp0"

if exist bin\cu_smallpt.exe goto built
echo Renderers are not built yet - running build.bat first ...
call build.bat
if errorlevel 1 goto build_failed
:built

set "PY="
where py >nul 2>nul
if errorlevel 1 goto try_python
set "PY=py -3"
goto have_py
:try_python
where python >nul 2>nul
if errorlevel 1 goto no_py
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul
if errorlevel 1 goto no_py
set "PY=python"
:have_py

%PY% demo\server.py %*
if errorlevel 1 pause
endlocal
exit /b 0

:no_py
echo [ERROR] Python 3.8+ was not found.
echo         Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH")
echo         - no extra packages are needed.
echo         The findings pages also work offline: open demo\index.html in a browser.
pause
endlocal
exit /b 1

:build_failed
echo [ERROR] Build failed - see the messages above.
pause
endlocal
exit /b 1
