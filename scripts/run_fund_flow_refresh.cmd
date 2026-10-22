@echo off
rem 资金流回补启动器（节流版，防 IP 限流）
rem 用法：直接运行，或用计划任务调本 cmd（PowerShell 嵌套引号易错，故用 cmd 包装）
rem 模式：gap=只补缺失股（默认）；all=全量重刷指定起始日
"D:\ai-quant-data\venv\Scripts\python.exe" -X utf8 "E:\ai-quant\scripts\fund_flow_backfill.py" --db "E:\aiq-portable\data\aiq.db" --mode gap --start 2026-08-27 --delay 0.7 --jitter 0.3 --breaker 8 > "E:\aiq-portable\data\logs\fflow_backfill.log" 2>&1
