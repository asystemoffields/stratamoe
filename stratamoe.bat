@echo off
setlocal

set "STRATA_PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
if %ERRORLEVEL% EQU 0 set "STRATA_PY=py -3"

if not defined STRATA_PY python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
if not defined STRATA_PY if %ERRORLEVEL% EQU 0 set "STRATA_PY=python"

if not defined STRATA_PY python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
if not defined STRATA_PY if %ERRORLEVEL% EQU 0 set "STRATA_PY=python3"

if not defined STRATA_PY (
    >&2 echo [stratamoe] Error: Python 3.9+ was not found ^(or only the Microsoft Store stub is present^).
    >&2 echo   Install Python 3.10+ from https://www.python.org/downloads/ and check "Add python.exe to PATH".
    exit /b 1
)

%STRATA_PY% "%~dp0stratamoe" %*
exit /b %ERRORLEVEL%
