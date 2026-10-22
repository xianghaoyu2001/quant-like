# AIQ 常驻看门狗（P 2026-08-26）
# 背景：任务计划"每分钟重复"型任务在本机存在状态机假死（State=Running 卡死、
# 触发被静默拒绝、服务重启仅偶发恢复），而 ONCE 型任务始终可靠。
# 架构：ONCE/ONSTART 任务只负责把本进程拉起一次；此后本进程自循环，
# 每 55s 执行一轮幂等检查（check_aiq.ps1 单轮自身有防重叠语义：
# pf 判活 + byName 兜底 + 面板健康探测，双跑无害）。
#
# P（2026-09-16 一键停止根治）：本进程是"停止后复活"的根因——旧 stop_all 的
# kill_guards.ps1 杀进程正则不含 watchdog，且本进程会调用 check_system.ps1，
# 后者自带"任务自愈"会重建刚被删除的守护任务 → 停止 55 秒内被撤销、告警继续。
# 现约定：data\.aiq_stopped 存在 = 用户已一键停止，本进程立即退出（不再复活）。
$ErrorActionPreference = 'Continue'
$root = 'E:\aiq-portable'
$log  = Join-Path $root 'data\logs\watchdog.log'
$stopMarker = Join-Path $root 'data\.aiq_stopped'
function W([string]$m) {
    try { Add-Content -LiteralPath $log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" } catch { }
}
# 一键停止标记：存在即退出（开机触发也会在此止步，停止可跨重启保持）
if (Test-Path $stopMarker) { W 'stopped marker present, watchdog exit (one-click stop honored)'; exit 0 }
W "watchdog started pid=$PID user=$(whoami)"
# 单实例锁：防止 ONSTART 与手动拉起重叠
$mutex = New-Object System.Threading.Mutex($false, 'Global\AIQ_Watchdog')
if (-not $mutex.WaitOne(0)) { W 'another watchdog holds mutex, exit'; exit 0 }
try {
    $tick = 0
    while ($true) {
        # 每轮先查停止标记：一键停止后立即生效，无需等待下一轮 sleep
        if (Test-Path $stopMarker) { W 'stopped marker present, watchdog exit'; break }
        try { & (Join-Path $root 'check_aiq.ps1') } catch { W "check error: $_" }
        # 每 32 轮(~30 分钟)并入一次 CheckSystem 深度巡检——
        # 消除最后一个分钟型重复任务(AIQ_CheckSystem)的同款假死风险
        $tick = $tick + 1
        if ($tick % 32 -eq 0) {
            try { & (Join-Path $root 'check_system.ps1') } catch { W "system check error: $_" }
        }
        Start-Sleep -Seconds 55
    }
} finally { $mutex.ReleaseMutex() | Out-Null }
