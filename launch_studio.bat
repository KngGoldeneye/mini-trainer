@echo off
setlocal
cd /d "%~dp0"

set "PY_CMD="

if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
    goto :found_py
)

where python >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
    goto :found_py
)

echo Python was not found in PATH. Please install Python 3.10+ from https://www.python.org/
pause
exit /b 1

:found_py
%PY_CMD% -c "import PySide6" >nul 2>&1
if errorlevel 1 (
    echo Installing PySide6 for miniGPT Studio using %PY_CMD%...
    %PY_CMD% -m pip install -r requirements-gui.txt
    if errorlevel 1 (
        echo Failed to install PySide6.
        pause
        exit /b 1
    )
)

%PY_CMD% studio.py
if errorlevel 1 pause
