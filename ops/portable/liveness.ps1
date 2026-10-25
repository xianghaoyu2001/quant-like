# AI量化 存活巡检（Windows 计划任务入口，每 30 分钟）
#
# 存在理由（2026-10-23 用户反馈"最近没收到邮件"）：
#   2026-09-30 系统 OOM 停机 → 直到 10-23 01:06 才人工拉起。
#   这 3 周 push_log 一条记录都没有，用户以为"邮件坏了"，实际是进程死了。
#
# 为什么不能只靠已有的 watchdog.ps1（自循环自愈）：
#   它由 AIQ_BootVerify 在**开机/登录**时拉起（上次 2026-10-21 12:12）。
#   机器一直不重启 → 崩掉之后没有任何东西再拉它 → 自愈链条断掉。
#   所以必须有**周期性**的进程外检查：本脚本 + 计划任务 AIQ_Liveness。
#
# 本脚本只**报警**、不自动重启（避免在重训/用户手动停止时误启）。
# 若要自动重启，把 $AutoRestart 改成 $true —— 会尊重 data\.aiq_stopped 标记。
#
# 注册（只需一次）：
#   schtasks /create /tn "AIQ_Liveness" ^
#     /tr "powershell -NoProfile -ExecutionPolicy Bypass -File E:\aiq-portable\liveness.ps1" ^
#     /sc minute /mo 30 /f

$ErrorActionPreference = 'Continue'
$AutoRestart = $true           # 2026-10-24：调度器掉线时自愈。前提是 cli.py 的单例保护已恢复"保守优先"
$Portable = 'E:\aiq-portable'
$Src = 'E:\ai-quant'
$VenvPy = 'D:\ai-quant-data\venv\Scripts\python.exe'
$LogDir = Join-Path $Portable 'data\logs'
$LogFile = Join-Path $LogDir 'liveness.log'
$StopMarker = Join-Path $Portable 'data\.aiq_stopped'

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
function W([string]$m) {
    try { Add-Content -LiteralPath $LogFile -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" } catch { }
}

# 用户一键停止 → 静默退出（跨重启保持，不复活）
if (Test-Path $StopMarker) { W 'stopped marker present, liveness exit'; exit 0 }

$env:AIQ_CONFIG = Join-Path $Portable 'config\config.yaml'
$env:AIQ_ENV = Join-Path $Portable '.env'
$env:PYTHONPATH = $Src
$env:PYTHONIOENCODING = 'utf-8'
$env:REQUESTS_CA_BUNDLE = 'D:\ai-quant-data\venv\Lib\site-packages\certifi\cacert.pem'

$out = & $VenvPy -X utf8 (Join-Path $Src 'scripts\watchdog.py') 2>&1 | Out-String
$code = $LASTEXITCODE
W ("watchdog exit=$code :: " + ($out -replace "`r?`n", ' | ').Trim())

if ($code -ne 0 -and $AutoRestart) {
    # 只在"调度器进程不存在"时尝试拉起；watchdog 已发过告警邮件
    # 2026-10-25：两种形态都要认——源码(python -m aiq.cli run) 与 打包(aiq.exe run)。
    # 只认前者会在打包版正常运行时误判"缺失"→ 每次巡检都尝试重启（虽被单例挡住，但噪音）。
    $running = @()
    $running += Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'aiq\.cli run|aiq[\\/]cli\.py run' }
    $running += Get-CimInstance Win32_Process -Filter "Name='aiq.exe'" |
        Where-Object { $_.CommandLine -match '\brun\b' }
    if (-not $running) {
        W 'scheduler absent → inline restart (not via start_source.ps1)'
        # 2026-10-24 实测 BUG：原实现 `& powershell ... start_source.ps1 *>&1 | Out-File`。
        # start_source.ps1 内部用 Start-Process 拉起调度器，**子进程继承管道句柄**
        # → 管道永不关闭 → 整个调用永久挂起（实测 10 分钟无返回、日志也未写入）。
        # 因此这里**内联**启动：本脚本开头已设好 4 个必需环境变量，直接用 Start-Process
        # 重定向文件（不经管道），不会挂起。
        try {
            # 2026-10-25：用户要求**日常使用打包版**。优先 aiq.exe（onedir，随源码重建），
            # 缺失时回退源码模式。注意：exe 是快照——改了源码必须重新打包才生效。
            $AiQExe = Join-Path $Portable 'aiq.exe'
            if (Test-Path $AiQExe) {
                $np = Start-Process -FilePath $AiQExe `
                    -ArgumentList 'run' `
                    -WorkingDirectory $Portable -WindowStyle Hidden `
                    -RedirectStandardOutput (Join-Path $LogDir 'scheduler_console.log') `
                    -RedirectStandardError  (Join-Path $LogDir 'scheduler_console_err.log') `
                    -PassThru
            } else {
                $np = Start-Process -FilePath $VenvPy `
                    -ArgumentList '-X','utf8','-m','aiq.cli','run' `
                    -WorkingDirectory $Portable -WindowStyle Hidden `
                    -RedirectStandardOutput (Join-Path $LogDir 'scheduler_console.log') `
                    -RedirectStandardError  (Join-Path $LogDir 'scheduler_console_err.log') `
                    -PassThru
            }
            # ⚠️ **绝对不要**在这里写 data/scheduler.pid —— 调度器启动时会读该文件，
            # 若读到自己的 pid 会误判"已在运行"而自杀（`cli.py` 单例保护的姊妹坑，
            # `ops/start_all.ps1:59` 早有同一警告）。让它自己写。
            W "scheduler restarted inline pid=$($np.Id)"
        } catch {
            W "inline restart error: $_"
        }
    }
}
exit $code
