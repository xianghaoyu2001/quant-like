# AIQ 守护任务注册（单一实现，P 2026-09-18）
#
# 为什么不用 schtasks /Create：cmd 里 `/TR "powershell.exe -NoProfile ..."` 的
# 内嵌参数会被 schtasks 误判为自身选项（实测报「无效参数/选项 - '-NoProfile'」），
# 结果是任务缺失、或 /TR 被截断成裸文件名（`-File watchdog.ps1`）——任务建了但
# 一启动就 0xFFFD0000（找不到脚本），守护链静默断掉。Register-ScheduledTask 用
# 结构化参数，无命令行解析问题，是可靠路径。
#
# 供 start_all.cmd 与 check_system.ps1（自愈）共用，消除多处实现导致的行为分叉。
# 幂等：反复运行安全（-Force 覆盖）。
$ErrorActionPreference = 'Continue'
$Root   = $PSScriptRoot
$LogDir = Join-Path $Root 'data\logs'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

function Write-RegLog([string]$Msg) {
    try { Add-Content -LiteralPath (Join-Path $LogDir 'guard.log') -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') reg: $Msg" } catch { }
}

function Register-AiqTask {
    param(
        [string]$Name,
        [string]$ScriptFile,
        [ValidateSet('MINUTE', 'ONSTART')][string]$Schedule,
        [int]$EveryMinutes = 0
    )
    $scriptPath = Join-Path $Root $ScriptFile
    if (-not (Test-Path $scriptPath)) { Write-RegLog "$Name skipped (missing $scriptPath)"; return }
    # 用 schtasks 的 MINUTE/ONSTART 计划类型（自带无限重复，无需拼 Repetition XML）。
    # 关键：必须**在 PowerShell 里**调用——同样的命令在 cmd 批处理里会把 /TR 内嵌的
    # `-NoProfile` 误判为 schtasks 自身选项（报"无效参数"），导致任务缺失或 /TR 被截断。
    $trArg = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}"' -f $scriptPath
    if ($Schedule -eq 'ONSTART') {
        $out = schtasks /Create /TN $Name /TR $trArg /SC ONSTART /RU SYSTEM /F 2>&1
    } else {
        $out = schtasks /Create /TN $Name /TR $trArg /SC MINUTE /MO $EveryMinutes /RU SYSTEM /F 2>&1
    }
    if ($LASTEXITCODE -ne 0) {
        Write-RegLog "$Name REGISTER FAILED rc=$LASTEXITCODE : $out"
        return
    }
    $chk = Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
    if ($chk) { Write-RegLog "$Name registered (args=$($chk.Actions[0].Arguments) rep=$($chk.Triggers[0].Repetition.Interval))" }
    else { Write-RegLog "$Name REGISTER VERIFY FAILED" }
}

Register-AiqTask -Name 'AIQ_Guard2'      -ScriptFile 'check_aiq.ps1'    -Schedule MINUTE -EveryMinutes 1
Register-AiqTask -Name 'AIQ_CheckSystem' -ScriptFile 'check_system.ps1' -Schedule MINUTE -EveryMinutes 30
Register-AiqTask -Name 'AIQ_Watchdog'    -ScriptFile 'watchdog.ps1'     -Schedule ONSTART

# 常驻看门狗立即拉起（ONSTART 型任务在停止后不会自动回来）
if (Test-Path (Join-Path $Root 'watchdog.ps1')) {
    try { Start-ScheduledTask -TaskName 'AIQ_Watchdog' -ErrorAction SilentlyContinue } catch { }
}

# 校验：三个任务的 -File 必须是绝对路径（防再次出现裸文件名）
foreach ($n in 'AIQ_Guard2', 'AIQ_CheckSystem', 'AIQ_Watchdog') {
    $t = Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue
    if ($t) {
        $a = $t.Actions[0].Arguments
        if ($a -notmatch [regex]::Escape($Root)) { Write-RegLog "$n WARN: args lack absolute root -> $a" }
        Write-Output ("{0}: {1}" -f $n, $a)
    } else { Write-Output ("{0}: MISSING" -f $n) }
}
