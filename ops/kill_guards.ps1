# AIQ 一键停止（stop_all.cmd 调用本脚本，全部逻辑在此，避免 cmd 批次中断风险）
#
# P（2026-09-16 根治"停止无效"）：旧实现的三个漏洞导致停不干净：
#   ① 杀进程正则只匹配 guard_aiq/check_aiq*/check_system —— **漏掉常驻的
#      watchdog.ps1**（本机实证：该进程 9-11 起连跑数天），它每 55s 把调度器拉起；
#   ② 未删 AIQ_Watchdog 计划任务（开机触发）—— 重启后守护自动回来；
#   ③ 未阻止 check_system.ps1 的"任务自愈"—— 它会重建刚被删的 Guard2/CheckSystem
#      （实测每分钟重建一次）。
# 现按"标记优先 → 杀进程 → 删任务 → 杀 exe"顺序执行：先写停止标记，任何在跑的
# 守护脚本下一轮即静默退出，彻底断掉复活链。启动时由 start_all.cmd / menu 清除标记。
$ErrorActionPreference = 'SilentlyContinue'
$Root = $PSScriptRoot
$StopMarker = Join-Path $Root 'data\.aiq_stopped'
$LogFile = Join-Path $Root 'data\logs\guard.log'

function Write-StopLog([string]$Msg) {
    try { Add-Content -LiteralPath $LogFile -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Msg" } catch { }
}

# ① 停止标记（最高优先级：让 check_aiq/check_system/watchdog 自行退出，不再复活）
try {
    New-Item -ItemType Directory -Path (Join-Path $Root 'data') -Force | Out-Null
    Set-Content -LiteralPath $StopMarker -Value "stopped $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding UTF8
    Write-StopLog 'one-click stop: .aiq_stopped marker written'
} catch { Write-StopLog "stop: marker write failed: $_" }

# ② 杀净守护链：覆盖 watchdog + 所有 check_* / guard_* 脚本宿主（含 wscript 包装）
$self = $PID
Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $self -and
    $_.Name -match 'powershell|pwsh|cmd|wscript|cscript' -and
    $_.CommandLine -match 'aiq-portable\\(watchdog|guard_aiq|check_aiq\d*|check_system)\.(ps1|vbs)'
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
# 兜底：按进程名清 watchdog 宿主（wscript 启动的 powershell 命令行可能不含脚本名）
Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $self -and $_.Name -match 'powershell|pwsh' -and
    $_.CommandLine -match 'watchdog\.ps1'
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

# ③ 删/停所有会自动拉起系统的计划任务（含开机触发的 Watchdog —— 旧实现遗漏）
foreach ($tn in 'AIQ_Guard2', 'AIQ_Guard3', 'AIQ_CheckSystem', 'AIQ_Watchdog') {
    $t = Get-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue
    if ($t) {
        try {
            Unregister-ScheduledTask -TaskName $tn -Confirm:$false -ErrorAction Stop
            Write-StopLog "one-click stop: task $tn removed"
        } catch {
            & schtasks /Delete /TN $tn /F 2>$null | Out-Null   # 老版本 PowerShell 回退
            Write-StopLog "one-click stop: task $tn delete attempted (fallback)"
        }
    }
}
# 停用会自动跑重活的自定义任务（保留定义，便于 start_all 重新启用）
foreach ($tn in 'AIQ_FetchRetry', 'aiq_night_tune_train') {
    if (Get-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue) {
        Disable-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue | Out-Null
        Write-StopLog "one-click stop: task $tn disabled"
    }
}

# ④ 杀业务进程（调度器 / 面板 / fetch 子进程）
Stop-Process -Name aiq, aiq-dashboard -Force -ErrorAction SilentlyContinue
# 面板走 venv streamlit 直跑，按命令行清理
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'streamlit.*app\.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

Remove-Item (Join-Path $Root 'data\scheduler.pid') -Force -ErrorAction SilentlyContinue
Write-StopLog 'one-click stop: done (scheduler/panel/guards stopped, stop marker set)'
