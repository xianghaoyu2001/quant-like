@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=D:\ai-quant-data\venv\Scripts\python.exe"

echo [1/3] 语法编译检查...
"%PY%" -m compileall -q aiq scripts tests
if errorlevel 1 (
  echo compileall FAILED
  exit /b 1
)

echo [2/3] 本轮修改相关测试...
"%PY%" -m pytest -q -x ^
  tests/test_stage_fatal.py ^
  tests/test_backtest_engine.py ^
  tests/test_walk_forward.py
if errorlevel 1 exit /b 1

echo [3/3] ruff（未安装则跳过）...
where ruff >nul 2>nul
if %errorlevel%==0 (
  "%PY%" -m ruff check aiq tests scripts
) else (
  echo ruff not installed in venv, skipped
)
exit /b 0
