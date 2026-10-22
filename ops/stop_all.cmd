@echo off
REM AIQ one-click stop: all logic in kill_guards.ps1 (guards -> tasks -> exes)
echo [AIQ] stopping (guards, tasks, exes)...
powershell -NoProfile -ExecutionPolicy Bypass -File E:\aiq-portable\kill_guards.ps1
echo [AIQ] all stopped. tasks cleaned.
