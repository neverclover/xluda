@echo off
setlocal EnableDelayedExpansion
set "DOCTOR_SCRIPT=%~dp0xluda_doctor.py"
if not exist "%DOCTOR_SCRIPT%" (
    echo [xluda-doctor] ERROR: xluda_doctor.py not found next to wrapper: "%DOCTOR_SCRIPT%" 1>&2
    exit /b 2
)
if exist "%~dp0..\python_runtime\python.exe" (
    "%~dp0..\python_runtime\python.exe" -B -X utf8 "%DOCTOR_SCRIPT%" %*
    exit /b !errorlevel!
)
where.exe py >nul 2>nul
if not errorlevel 1 (
    py -3 -c "import sys" >nul 2>nul
    if not errorlevel 1 (
        py -3 -B -X utf8 "%DOCTOR_SCRIPT%" %*
        exit /b !errorlevel!
    )
)
where.exe python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys" >nul 2>nul
    if not errorlevel 1 (
        python -B -X utf8 "%DOCTOR_SCRIPT%" %*
        exit /b !errorlevel!
    )
)
echo [xluda-doctor] Python 3 was not found on this machine. 1>&2
echo Install Python 3 from https://www.python.org/downloads/ ^(check "Add python.exe to PATH"^), 1>&2
echo or place an embeddable CPython runtime at: "%~dp0..\python_runtime\python.exe" 1>&2
exit /b 2
