# AIQ 运维脚本同步/校验（单一来源 = 源码仓 ops/，P 2026-09-21）
#
# 背景：一键启停相关的 ps1/cmd/vbs 曾经**只存在于生产目录**（E:\aiq-portable），
# 不在版本控制里。2026-09-21 生产目录里的 start_panel.ps1 丢失且无副本可恢复，
# 表现为"一键启动报 not recognized as a script file"、面板起不来。
# 现把 ops/ 作为唯一来源：本脚本负责把 ops/ 同步到任意便携部署目录，并可 --Verify
# 只检查不写入（用于巡检/排障）。
#
# 用法：
#   powershell -File ops\sync_ops_to_portable.ps1 -Target E:\aiq-portable
#   powershell -File ops\sync_ops_to_portable.ps1 -Target E:\aiq-portable -Verify
param(
    [string]$Target = 'E:\aiq-portable',
    [switch]$Verify
)

$ErrorActionPreference = 'Continue'
$Src = $PSScriptRoot
$files = @(
    'start_all.ps1', 'start_all.cmd', 'stop_all.cmd',
    'start_panel.ps1', 'register_guard_tasks.ps1', 'kill_guards.ps1',
    'menu.ps1', 'check_aiq.ps1', 'check_system.ps1', 'watchdog.ps1',
    'email_alert.py', 'check_data_gap.py',
    'guard_wrap.vbs', 'check_system_wrap.vbs', 'backup_wrap.vbs', 'backup_db.ps1'
)

if (-not (Test-Path $Target)) { Write-Output "目标目录不存在: $Target"; exit 1 }

$missing = @()
$changed = @()
foreach ($f in $files) {
    $s = Join-Path $Src $f
    $t = Join-Path $Target $f
    if (-not (Test-Path $s)) { Write-Output "  [源缺失] $f"; continue }
    if (-not (Test-Path $t)) { $missing += $f; continue }
    # 逐字节比较（ps1 的 BOM/cmd 的 CRLF 都影响运行，必须二进制比对）
    $sb = [IO.File]::ReadAllBytes($s)
    $tb = [IO.File]::ReadAllBytes($t)
    if ($sb.Length -ne $tb.Length) { $changed += $f; continue }
    for ($i = 0; $i -lt $sb.Length; $i++) {
        if ($sb[$i] -ne $tb[$i]) { $changed += $f; break }
    }
}

if ($missing.Count -gt 0) { Write-Output ("缺失: " + ($missing -join ', ')) }
if ($changed.Count -gt 0) { Write-Output ("内容不同: " + ($changed -join ', ')) }

if ($Verify) {
    if ($missing.Count -eq 0 -and $changed.Count -eq 0) { Write-Output "校验通过：$($files.Count) 个运维脚本与 ops/ 一致" ; exit 0 }
    Write-Output "校验失败：请运行不带 -Verify 的同步"
    exit 1
}

$n = 0
foreach ($f in ($missing + $changed | Select-Object -Unique)) {
    Copy-Item -LiteralPath (Join-Path $Src $f) -Destination (Join-Path $Target $f) -Force
    $n++
}
Write-Output "已同步 $n 个文件到 $Target"
if ($n -eq 0) { Write-Output "全部一致，无需同步" }
