# AIQ 一键启动（单一实现在本脚本，P 2026-09-18）
#
# 为什么把逻辑从 start_all.cmd 挪到这里：cmd 与 PowerShell 交错调用时行为不可靠
# （实测 start_all.cmd 调用 start_panel.ps1 后**后续行不再执行**，守护任务因此从未
# 注册，用户表现为"启动不了/面板 not found"）。PowerShell 剧本内编排则完全可控。
# start_all.cmd 现在只是两行 launcher，调本脚本。
#
# 步骤（与 kill_guards.ps1 严格对称）：
#   1) 清停止标记 + 重新启用被 stop 停用的任务
#   2) 拉起调度器（写 scheduler.pid 供面板/守护识别）
#   3) 拉起面板（委托 start_panel.ps1，venv streamlit）
#   4) 注册守护任务（委托 register_guard_tasks.ps1）
$ErrorActionPreference = 'Continue'
$Root   = $PSScriptRoot
$LogDir = Join-Path $Root 'data\logs'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

function Say([string]$m) { Write-Host "[AIQ] $m" }

# ---- 0) 必需脚本自检（P 2026-09-21）----
# 事故：start_panel.ps1 曾丢失（原因不明），一键启动到面板那步报
# "不是脚本文件"、面板起不来，而提示只有 pwsh 的用法横幅，难以定位。
# 这里先显式检查，缺失即点名报错（写 guard.log 便于事后查）。
$required = @('start_panel.ps1', 'register_guard_tasks.ps1')
$missingFiles = @($required | Where-Object { -not (Test-Path (Join-Path $Root $_)) })
if ($missingFiles.Count -gt 0) {
    Say ("MISSING REQUIRED SCRIPT(S): " + ($missingFiles -join ', '))
    Add-Content -LiteralPath (Join-Path $LogDir 'guard.log') `
        -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start_all: missing files: $($missingFiles -join ',')" -ErrorAction SilentlyContinue
}

# ---- 1) 清停止标记 + 恢复被停用任务 ----
Remove-Item -LiteralPath (Join-Path $Root 'data\.aiq_stopped') -Force -ErrorAction SilentlyContinue
foreach ($tn in 'AIQ_FetchRetry', 'aiq_night_tune_train') {
    if (Get-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue) {
        Enable-ScheduledTask -TaskName $tn -ErrorAction SilentlyContinue | Out-Null
    }
}

# ---- 2) 调度器（幂等：已有存活进程则跳过）----
$PidFile = Join-Path $Root 'data\scheduler.pid'
$alive = $null
if (Test-Path $PidFile) {
    try {
        $old = [int](Get-Content $PidFile -Raw).Trim()
        $p = Get-Process -Id $old -ErrorAction SilentlyContinue
        if ($p -and $p.ProcessName -eq 'aiq') { $alive = $old }
        else { Remove-Item $PidFile -Force -ErrorAction SilentlyContinue }
    } catch { Remove-Item $PidFile -Force -ErrorAction SilentlyContinue }
}
if ($alive) {
    Say "scheduler already running (pid $alive, skip)"
} else {
    $p = Start-Process -FilePath (Join-Path $Root 'aiq.exe') -ArgumentList 'run' `
        -WorkingDirectory $Root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir 'scheduler_console.log') `
        -RedirectStandardError  (Join-Path $LogDir 'scheduler_console_err.log') `
        -PassThru
    # 不抢先写 pid：调度器启动成功后会自写（否则它会读到自己的 pid 误判"已在运行"而自杀）
    Say "scheduler started (pid $($p.Id))"
}

# ---- 3) 面板（同进程调用；旧实现嵌套 powershell -File，受 PATH 上的
#          powershell.cmd→pwsh shim 影响、且多开一个进程无必要）----
Say 'starting dashboard...'
$panelScript = Join-Path $Root 'start_panel.ps1'
if (Test-Path $panelScript) {
    & $panelScript
} else {
    Say 'panel NOT started (start_panel.ps1 missing)'
}

# ---- 4) 守护任务 ----
Say 'registering guard tasks...'
$regScript = Join-Path $Root 'register_guard_tasks.ps1'
if (Test-Path $regScript) {
    & $regScript
} else {
    Say 'guard tasks NOT registered (register_guard_tasks.ps1 missing)'
}

Say 'all started (scheduler + panel + guards). window can be closed.'
