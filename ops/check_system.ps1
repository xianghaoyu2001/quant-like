# AIQ 系统巡检：进程 / 面板 / 周期 —— 异常才发邮件告警（微信已弃用）
# v6（2026-08-21 重构）：
#   1. 全部路径改为 $PSScriptRoot 推导 —— 恢复便携性（旧版硬编码 E:\aiq-portable）
#   2. 移除对 D:\ai-quant-data venv 的硬依赖：
#      - 周期健康改读 data\cycle_progress.json（调度器每轮写入，纯 PowerShell 可解析）
#      - 邮件发送仍需 python 解释器（QQ SMTP 465 隐式 SSL，.NET SmtpClient 不支持）；
#        找得到 venv 就发信，找不到则记 DEGRADED 日志 —— 不再静默吞掉
#   3. 各段独立 try/catch：一段失败不影响其余检查；所有异常落 check_system.log

$ErrorActionPreference = 'Continue'
$Root    = $PSScriptRoot
$LogDir  = Join-Path $Root 'data\logs'
$LogFile = Join-Path $LogDir 'check_system.log'
$VenvPy  = 'D:\ai-quant-data\venv\Scripts\python.exe'   # 可选：仅用于发邮件与 DB 深检
$StopMarker  = Join-Path $Root 'data\.aiq_stopped'       # 一键停止标记（存在=用户已停）
$PauseMarker = Join-Path $Root 'data\.aiq_paused'        # 暂停标记（存在=用户已暂停）
$AlertState  = Join-Path $Root 'data\.alert_last.txt'    # 告警去重：上一条告警的签名

function Write-AiqLog([string]$Level, [string]$Msg) {
    try {
        Add-Content -LiteralPath $LogFile -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $level $msg"
    } catch { }
}

# ---- 尊重用户的一键停止 / 暂停（P 2026-09-16）----
# 事故：停止只杀进程+删任务，但 watchdog 常驻且本脚本自带"任务自愈"→ 55 秒内
# 复活守护、告警照发（用户实证"stop all / 暂停也一直邮件轰炸"）。
# 约定：data\.aiq_stopped 存在 → 本巡检完全静默退出（不发信、不重建任务）；
#       data\.aiq_paused  存在 → 静默退出（用户主动暂停，非故障）。
if (Test-Path $StopMarker) { exit 0 }
if (Test-Path $PauseMarker) { exit 0 }

# ---- 0) 自愈：确保守护任务存在（Guard2 每分钟拉起；本任务每 30 分钟巡检）----
# P（2026-09-16 修复）：旧实现 `if (-not $exists)` 在 schtasks 查询失败/输出为空时
# 恒为真 → 每分钟"重建"一次并记录，造成告警节奏异常与任务抖动。改用 Task
# Scheduler API 判存在、仅缺失才建。
# P（2026-09-18）：改调 register_guard_tasks.ps1（Register-ScheduledTask 结构化参数）。
# 旧的 `schtasks /Create /TR "wscript.exe ..."` 在 cmd 上下文会把内嵌参数误判为自身
# 选项，导致任务缺失或 /TR 被截断成裸文件名（启动即 0xFFFD0000）。注册逻辑单一实现。
$missing = @('AIQ_Guard2', 'AIQ_CheckSystem', 'AIQ_Watchdog') |
    Where-Object { -not (Get-ScheduledTask -TaskName $_ -ErrorAction SilentlyContinue) }
if ($missing.Count -gt 0) {
    # P（2026-09-21）：同进程调用（见 check_aiq.ps1 同款注释）
    $rg = Join-Path $Root 'register_guard_tasks.ps1'
    if (Test-Path $rg) {
        try {
            & $rg | Out-Null
            Write-AiqLog 'INFO' ("guard tasks re-registered (missing: " + ($missing -join ',') + ")")
        } catch { Write-AiqLog 'ERROR' "task re-register failed: $_" }
    } else {
        Write-AiqLog 'ERROR' 'task re-register SKIPPED: register_guard_tasks.ps1 missing'
    }
}

# ---- 逐项检查 ----
$issues = [System.Collections.Generic.List[string]]::new()

# 1) 调度器进程
try {
    if (-not (Get-Process aiq -ErrorAction SilentlyContinue)) { $issues.Add('scheduler down') }
} catch { $issues.Add("scheduler probe error: $_") }

# 2) 面板健康端点
try {
    $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8501/_stcore/health' -TimeoutSec 8 -UseBasicParsing
    if ($r.StatusCode -ne 200) { $issues.Add("panel 8501 ($($r.StatusCode))") }
} catch { $issues.Add('panel 8501 unreachable') }

# 3) 最近一轮周期状态（cycle_progress.json 由调度器每轮原子覆写）
try {
    $progFile = Join-Path $Root 'data\cycle_progress.json'
    if (-not (Test-Path $progFile)) {
        $issues.Add('cycle_progress.json missing')
    } else {
        # -Encoding UTF8 必须显式指定：PS5.1 默认按 ANSI/GBK 读无 BOM 的 UTF-8 文件，
        # 中文乱码会吞引号导致 ConvertFrom-Json 报错（2026-08-21 19:38 误报教训）
        $prog = Get-Content $progFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($prog.error)            { $issues.Add("cycle error: $($prog.error)") }
        elseif ($prog.status -in @('error', 'failed')) { $issues.Add("cycle status=$($prog.status)") }
        # 注：不做新鲜度判断——周末/节假日无新周期属正常，与旧版 DB 语义一致
    }
} catch { $issues.Add("cycle probe error: $_") }

# ---- 告警（异常才发；同签名告警去重，防每分钟轰炸）----
if ($issues.Count -gt 0) {
    # P（2026-09-16 防轰炸）：旧实现每次巡检只要有问题就发信——周期处于 error 状态
    # 时 check_system 每分钟触发 → 用户被同一封邮件轰炸（实证 09:37~09:48 连发 12 条）。
    # 现按"问题签名"去重：签名变化立即发；签名相同则至少间隔 30 分钟再提醒一次。
    $sig = ($issues -join '|')
    $now = Get-Date
    $lastSig = ''
    $lastTs = [datetime]::MinValue
    if (Test-Path $AlertState) {
        try {
            $parts = (Get-Content $AlertState -Raw -Encoding UTF8).Split("`t")
            if ($parts.Count -ge 2) { $lastSig = $parts[0]; $lastTs = [datetime]::Parse($parts[1]) }
        } catch { }
    }
    $sameIssue = ($sig -eq $lastSig)
    $elapsed = ($now - $lastTs).TotalMinutes
    if ($sameIssue -and $elapsed -lt 30) {
        Write-AiqLog 'INFO' "alert suppressed (same issue, $([int]$elapsed)min ago): $sig"
    } else {
        $body = "AIQ 巡检异常 $($now.ToString('yyyy-MM-dd HH:mm:ss'))：$($issues -join '；')"
        try {
            Set-Content -LiteralPath (Join-Path $LogDir 'check_body.txt') -Value $body -Encoding UTF8
            if (Test-Path $VenvPy) {
                & $VenvPy -X utf8 (Join-Path $Root 'email_alert.py') 2>&1 | Out-Null
                Write-AiqLog 'WARN' "alert dispatched ok=$($LASTEXITCODE -eq 0) issues=$sig"
            } else {
                Write-AiqLog 'DEGRADED' "venv python not found, email NOT sent | issues=$sig"
            }
            # 派发后清理正文，防止陈旧 body 被后续误用（历史教训：2026-08-19 遗留正文被冒烟测试重发）
            Remove-Item -LiteralPath (Join-Path $LogDir 'check_body.txt') -Force -ErrorAction SilentlyContinue
            Set-Content -LiteralPath $AlertState -Value "$sig`t$($now.ToString('o'))" -Encoding UTF8
        } catch { Write-AiqLog 'ERROR' "alert dispatch failed: $_" }
    }
} else {
    # 恢复正常：清空去重状态，使下次同类告警能立即发出
    Remove-Item -LiteralPath $AlertState -Force -ErrorAction SilentlyContinue
    Write-AiqLog 'INFO' 'ok=true'
}
