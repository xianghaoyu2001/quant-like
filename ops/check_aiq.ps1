# 单次检查（AIQ_Guard2，每分钟）：调度器不在则拉起；面板健康检查失败则重启面板
# v3（2026-08-21 重构）：
#   1. 路径全部 $PSScriptRoot 推导 —— 恢复便携性
#   2. 调度器判定改为 pid 文件优先（data\scheduler.pid，与 menu.ps1/aiq 调度管理器同格式）：
#      - pid 存活且进程名确为 aiq → 不动（防 PID 复用误判）
#      - pid 文件存在但进程已死 → 清理后按名兜底再决定是否拉起
#      - 拉起成功回写新 pid —— 与 menu.ps1 行为一致，消除多守护源并发双拉起竞态
$ErrorActionPreference = 'SilentlyContinue'
$Root    = $PSScriptRoot
$LogDir  = Join-Path $Root 'data\logs'
$PidFile = Join-Path $Root 'data\scheduler.pid'
$StopMarker = Join-Path $Root 'data\.aiq_stopped'

function Write-GuardLog([string]$Msg) {
    Add-Content -LiteralPath (Join-Path $LogDir 'guard.log') `
        -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Msg"
}

# ---- 一键停止标记（P 2026-09-16）：存在即直接退出，不再拉起调度器/面板 ----
# 事故：stop_all 杀掉进程与守护任务后，watchdog 常驻并反复调用本脚本 → 55 秒内
# 把调度器重新拉起（用户实证"停止无效"）。停止标记由 kill_guards.ps1 写入、
# start_all.cmd / menu 启动时清除，是本机统一的运行状态单一事实源。
if (Test-Path $StopMarker) { exit 0 }

# ---- 调度器守护 ----
$schedulerAlive = $false
$savedPid = $null
if (Test-Path $PidFile) {
    try { $savedPid = [int]((Get-Content $PidFile -Raw).Trim()) } catch { $savedPid = $null }
}
if ($savedPid) {
    $p = Get-Process -Id $savedPid -ErrorAction SilentlyContinue
    if ($p -and ($p.ProcessName -eq 'aiq' -or $p.ProcessName -eq 'python')) {
        $schedulerAlive = $true
    } else {
        # pid 已死或被复用给别的程序：清掉陈旧记录，交给按名兜底判断
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        $savedPid = $null
    }
}
# ---- 内存自愈（P 2026-08-24 OOM 事故新增）----
# 事故：调度器进程内跑周期，周期数据累积泄漏（实测 178MB → 3.7GB），
# 打爆 16GB 物理内存 → 盘中周期 OOM 失败。超 2.5GB 强制重启（周期间隙执行，
# 最多损失一个进行中的周期，远好于全系统 OOM）。
if ($schedulerAlive -and $p) {
    $memMB = $p.WorkingSet64 / 1MB
    if ($memMB -gt 2560) {
        Write-GuardLog ("scheduler mem {0:N0}MB > 2560MB threshold, force restart" -f $memMB)
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 5
        $schedulerAlive = $false
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    }
}

# ---- 僵死自愈（P 2026-08-26 下午假死事故新增）----
# 事故：调度器进程存活但主循环冻结（aiq.log 自 13:30 断流、14:00 job 未触发），
# 上面的 pid 判活检测不到"活着不干活"。aiq.log 由调度器线程周期写入
# （微信轮询空闲时也约每 10 分钟一条），超过 15 分钟零更新 = 僵死，强杀重启。
if ($schedulerAlive -and $p) {
    $aiqLog = Join-Path $LogDir 'aiq.log'
    if (Test-Path $aiqLog) {
        $staleMin = ((Get-Date) - (Get-Item $aiqLog).LastWriteTime).TotalMinutes
        if ($staleMin -gt 15) {
            Write-GuardLog ("scheduler log stale {0:N0}min > 15min, force restart" -f $staleMin)
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 5
            $schedulerAlive = $false
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        }
    }
}

if (-not $schedulerAlive) {
    # 兜底：按进程名+命令行找调度器（P: 必须匹配 ' run'，防止把 aiq.exe fetch
    # 子进程误认成调度器——fetch 常驻期间守护会漏拉真死锁的调度器）
    $byName = Get-CimInstance Win32_Process -Filter "Name='aiq.exe'" |
        Where-Object { $_.CommandLine -match '\srun\b' } | Select-Object -First 1
    if ($byName) {
        if (-not $savedPid) {
            Set-Content -LiteralPath $PidFile -Value $byName.ProcessId -NoNewline   # 修复缺失的 pid 记录
        }
    } else {
        New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
        # P(2026-08-26 下午): onedir 版 aiq.exe 恢复可用，守护目标切回部署版。
        # （venv 直跑过渡方案废弃——不带 AIQ_CONFIG 会读写错库，见 HANDOFF_ADDENDUM_20260826.md）
        # frozen exe 以自身目录定位 config/data/.env，无需注入环境变量。
        $p = Start-Process -FilePath (Join-Path $Root 'aiq.exe') `
            -ArgumentList 'run' `
            -WorkingDirectory $Root `
            -RedirectStandardOutput (Join-Path $LogDir 'scheduler_console.log') `
            -RedirectStandardError  (Join-Path $LogDir 'scheduler_console_err.log') `
            -WindowStyle Hidden -PassThru
        # P（2026-08-24 死循环修复）：不再抢先写 pid 文件——PyInstaller 解压需数秒，
        # 此处写入的 pid 会被刚启动的调度器自己读到 → 误判"已在运行"→ 启动即自杀
        # → 守护每分钟重拉死循环。调度器启动成功后会自己写 pid（cli.py cmd_run）。
        Write-GuardLog "scheduler restarted (schtasks, launching pid $($p.Id))"
    }
}

# ---- 面板守护：健康端点不通 = 死（进程死亡或挂死都算）----
# P（2026-09-18）：同时探**根路径** `/`。旧实现只看 /_stcore/health——打包版
# aiq-dashboard.exe 的 health 返回 200（FastAPI 根路由未注册，是"假健康"），
# 守护因此判为正常、永不修复，而用户打开 8501 看到的是 not found。
$panelOk = $false
try {
    $h = Invoke-WebRequest -Uri 'http://127.0.0.1:8501/_stcore/health' -TimeoutSec 8 -UseBasicParsing
    $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8501/' -TimeoutSec 8 -UseBasicParsing
    # 根路径必须有真实 HTML（长度 >100）——排除 404 空页/占位页
    if ($h.StatusCode -eq 200 -and $r.StatusCode -eq 200 -and $r.Content.Length -gt 100) {
        $panelOk = $true
    }
} catch { $panelOk = $false }
if (-not $panelOk) {
    # 统一走 start_panel.ps1（面板启动单一实现，-Force 先清旧进程再拉起）。
    # P（2026-09-21）：同进程调用（`& 脚本`）——旧的 `powershell -File` 依赖 PATH，
    # 而本机 PATH 上的 powershell 是转发到 pwsh 的 cmd shim；同进程调用也避免
    # 子进程继承异常环境（脚本缺失时只有 pwsh 用法横幅，难定位）。
    $sp = Join-Path $Root 'start_panel.ps1'
    if (Test-Path $sp) {
        try {
            & $sp -Force | Out-Null
            Write-GuardLog 'panel restarted via start_panel.ps1 (health/root unreachable)'
        } catch { Write-GuardLog "panel restart failed: $_" }
    } else {
        Write-GuardLog "panel restart SKIPPED: start_panel.ps1 missing"
    }
}

# ---- 数据完整性守护（P 2026-08-25 用户要求自动化新增）----
# 事故背景：fetch 限流中断 → 8-24 日线仅 177 只（全 000 段）→ 打分截面只剩
# 000 股票，需人工发现并手动 fetch。本段自动化：08:00-22:00 窗口内检测最新
# 交易日日线 < 4000 只 → 自动 spawn fetch 自愈（缺口补拉模式）。
# 防重入三层：fetch 内建 daily_update task_lock + 此处进程级检查 + 告警每日去重。
try {
    $hour = (Get-Date).Hour
    if ($hour -ge 8 -and $hour -lt 22) {
        $fetchRunning = @(Get-CimInstance Win32_Process -Filter "Name='aiq.exe'" |
            Where-Object { $_.CommandLine -match '\sfetch\b' }).Count
        if ($fetchRunning -eq 0) {
            $gapOut = & 'D:\ai-quant-data\venv\Scripts\python.exe' -X utf8 `
                (Join-Path $Root 'check_data_gap.py') 2>$null
            if ("$gapOut" -match '^GAP') {
                Write-GuardLog "data gap detected ($gapOut) - spawning fetch"
                Start-Process -FilePath (Join-Path $Root 'aiq.exe') -ArgumentList 'fetch' `
                    -WorkingDirectory $Root -WindowStyle Hidden
            }
        }
    }
} catch {}
