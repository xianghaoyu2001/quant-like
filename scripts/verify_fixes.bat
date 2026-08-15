@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=D:\ai-quant-data\venv\Scripts\python.exe"

echo [1/2] Running pytest (project tests only)...
"%PY%" -m pytest -q -x --maxfail=1 --durations=10 tests
set "TEST_RC=%ERRORLEVEL%"

echo.
echo [2/2] Syntax check (ruff not installed in this venv)...
"%PY%" -m compileall -q aiq scripts tests
set "SYNTAX_RC=%ERRORLEVEL%"

echo.
echo pytest exit=%TEST_RC% compileall exit=%SYNTAX_RC%
exit /b %TEST_RC%
