# AIQ 数据库在线备份：sqlite3 backup API（WAL 模式安全，不锁业务）
# 由 AIQ_BackupDb 周任务（周日 21:00）调用，也可手动运行。
# 策略：备份到 data\backup\，保留最近 3 份；python 解释器找不到则记日志跳过。
$ErrorActionPreference = 'Continue'
$Root      = $PSScriptRoot
$DbFile    = Join-Path $Root 'data\aiq.db'
$BackupDir = Join-Path $Root 'data\backup'
$LogFile   = Join-Path $Root 'data\logs\backup.log'

function Write-BkLog([string]$Msg) {
    try { Add-Content -LiteralPath $LogFile -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Msg" } catch { }
}

# python 解释器解析顺序：环境变量覆盖 → 本机已知 venv → 放弃（留痕）
$pyCandidates = @($env:AIQ_PY, 'D:\ai-quant-data\venv\Scripts\python.exe') | Where-Object { $_ }
$py = $pyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $py) {
    Write-BkLog 'SKIP 未找到 python 解释器（可设环境变量 AIQ_PY 指向），本次不备份'
    exit 0
}
if (-not (Test-Path $DbFile)) {
    Write-BkLog "ERROR 数据库不存在: $DbFile"
    exit 1
}

New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
$stamp   = Get-Date -Format 'yyyyMMdd_HHmmss'
$tmpDst  = Join-Path $BackupDir "_inprogress_$stamp.db"
$finalDst = Join-Path $Root "data\backup\aiq_$stamp.db"

# 在线备份：只读打开源库 + backup API 逐页拷贝，业务进程无感
$code = @"
import sqlite3, sys
src, dst = sys.argv[1], sys.argv[2]
s = sqlite3.connect(f'file:{src}?mode=ro', uri=True)
d = sqlite3.connect(dst)
with d:
    s.backup(d)
d.close(); s.close()
print('ok')
"@
$out = & $py -X utf8 -c $code $DbFile $tmpDst 2>&1
if ($LASTEXITCODE -eq 0 -and "$out".Trim() -eq 'ok') {
    Move-Item -LiteralPath $tmpDst -Destination $finalDst -Force
    $mb = [math]::Round((Get-Item $finalDst).Length / 1MB, 1)
    Write-BkLog "OK $finalDst (${mb}MB)"
} else {
    Write-BkLog "ERROR backup failed: $out"
    Remove-Item $tmpDst -Force -ErrorAction SilentlyContinue
    exit 1
}

# 保留最近 3 份
Get-ChildItem -LiteralPath $BackupDir -Filter 'aiq_*.db' |
    Sort-Object LastWriteTime -Descending |
    Select-Object -Skip 3 |
    ForEach-Object { Write-BkLog "PRUNE 删除旧备份 $($_.Name)"; Remove-Item $_.FullName -Force }
