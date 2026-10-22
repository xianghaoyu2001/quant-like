@echo off
REM AIQ one-click start -- thin launcher only (P 2026-09-18).
REM All logic lives in start_all.ps1: cmd interleaving with PowerShell proved
REM unreliable here (lines after a powershell call were silently skipped, so the
REM guard tasks were never registered -- user saw "won't start / panel not found").
REM This file is ASCII-only + CRLF: cmd parses it as ANSI.
setlocal
set "ROOT=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%start_all.ps1"
endlocal
