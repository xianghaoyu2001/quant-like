$host.UI.RawUI.WindowTitle = "AI 量化交易工具（便携版）"
Set-Location $PSScriptRoot
$PIDFILE = Join-Path $PSScriptRoot "data\scheduler.pid"

# 后台隐藏启动（不弹命令行窗口），返回 PID
function Start-Background {
    param([string]$Exe, [string[]]$Args)
    $p = Start-Process -FilePath (Join-Path $PSScriptRoot $Exe) -ArgumentList $Args `
        -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
    return $p.Id
}

# 精确进程名匹配（Get-Process -Name "aiq" 会误匹配 "aiq-dashboard"，必须用精确名）
function Test-Running {
    param([string]$Exe)
    return [bool](Get-Process -Name $Exe -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -eq $Exe })
}

# 写/读/删 scheduler.pid（与 aiq/scheduler/manager.py 同格式，供面板状态显示与防重复）
function Write-SchedPid { param([int]$Pid) New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot "data") -Force | Out-Null; Set-Content -Path $PIDFILE -Value $Pid -NoNewline }
function Read-SchedPid {
    if (Test-Path $PIDFILE) {
        try { return [int](Get-Content $PIDFILE -Raw).Trim() } catch { return $null }
    }
    return $null
}
function Remove-SchedPid { Remove-Item $PIDFILE -Force -ErrorAction SilentlyContinue }

# 启动调度器（写 pid 防重复 + 供面板识别）
function Start-Scheduler {
    $pid_alive = $null
    $existing = Read-SchedPid
    if ($existing) {
        if (Get-Process -Id $existing -ErrorAction SilentlyContinue) { $pid_alive = $existing }
        else { Remove-SchedPid }
    }
    if ($pid_alive) { Write-Host "调度器已在运行（PID $pid_alive，跳过）。"; return }
    $p = Start-Background "aiq.exe" @("run")
    Write-SchedPid $p.Id
    Write-Host "调度器已后台启动（PID $p.Id，无窗口）。"
}

function Show-Menu {
    Clear-Host
    Write-Host "=========================================="
    Write-Host "      AI 量化交易工具（便携版）"
    Write-Host "=========================================="
    Write-Host ""
    Write-Host "  6. 一键启动（调度器 + 面板，后台隐藏运行）"
    Write-Host "  2. 仅启动面板（浏览器监控 http://localhost:8501）"
    Write-Host "  3. 查看状态（模型/暂停/自训练）"
    Write-Host "  4. 微信扫码登录"
    Write-Host "  5. 手动更新数据"
    Write-Host "  8. 暂停运行（保留进程，跳过周期与告警）"
    Write-Host "  9. 恢复运行"
    Write-Host "  7. 停止全部（调度器+面板+守护，含停止标记）"
    Write-Host "  0. 退出"
    Write-Host ""
}

while ($true) {
    if (-not (Test-Path ".env")) {
        Clear-Host
        Write-Host "[首次使用] 未检测到密钥文件 .env，已生成模板。"
        Copy-Item ".env.example" ".env" -Force
        Write-Host "请用记事本打开 .env 填入 DEEPSEEK_API_KEY（DeepSeek 密钥），"
        Write-Host "微信推送密钥用'微信扫码登录'自动生成，可先留空。保存后重新运行本脚本。"
        Start-Process notepad ".env"
        Read-Host "按回车退出"
        exit
    }
    if (-not (Test-Path "data\aiq.db")) {
        Clear-Host
        if (Test-Path "data.zip") {
            Write-Host "[首次使用] 正在解压内置数据（约 284MB，需 1-3 分钟）..."
            Expand-Archive -Path "data.zip" -DestinationPath "." -Force
        }
        if (-not (Test-Path "data\aiq.db")) {
            Write-Host "[首次使用] 未找到数据文件，正在初始化数据库..."
            & ".\aiq.exe" init
            if ($LASTEXITCODE -ne 0) {
                Write-Host "初始化失败：请检查网络（需要访问行情数据源）。"
                Read-Host "按回车退出"
                exit
            }
        }
        Write-Host "数据就绪。"
    }
    Show-Menu
    $c = Read-Host "请输入选项"
    switch ($c) {
        "6" {
            # P（2026-09-18）：统一走 start_all.ps1（启动编排单一实现：清停止标记 +
            # 调度器 + 面板 + 注册守护任务）。旧实现只起调度器/面板，不注册守护任务，
            # 且面板用打包版 exe（根路径 404 → 浏览器 not found）。
            # P（2026-09-21）：改**同进程调用**（`& 脚本`）。旧的
            # `powershell -NoProfile ... -File <脚本>` 依赖 PATH 上的 powershell，
            # 而本机 PATH 里 `powershell` 是个转发到 pwsh 的 cmd shim，多开进程
            # 既慢又易受环境影响（脚本缺失时报错只有 pwsh 用法横幅，难定位）。
            $sa = Join-Path $PSScriptRoot 'start_all.ps1'
            if (Test-Path $sa) { & $sa } else { Write-Host "启动脚本缺失: $sa" }
            Start-Sleep -Milliseconds 800
            Start-Process "http://localhost:8501"
        }
        "2" {
            $sp = Join-Path $PSScriptRoot 'start_panel.ps1'
            if (Test-Path $sp) { & $sp } else { Write-Host "面板脚本缺失: $sp" }
            Start-Sleep -Milliseconds 800
            Start-Process "http://localhost:8501"
        }
        "3" { & ".\aiq.exe" status; Read-Host "按回车继续" }
        "4" { & ".\aiq.exe" login; Read-Host "按回车继续" }
        "5" { & ".\aiq.exe" fetch; Read-Host "按回车继续" }
        "8" {
            # P（2026-09-16）：暂停 = DB 状态 + shell 可读标记（.aiq_paused）。
            # 标记由本脚本直接写（不依赖 aiq.exe 是否已重建）——check_system/
            # check_aiq 据此静默，否则暂停期间仍每分钟发告警邮件。
            New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot 'data') -Force | Out-Null
            Set-Content -LiteralPath (Join-Path $PSScriptRoot 'data\.aiq_paused') -Value "paused $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding UTF8
            & ".\aiq.exe" pause | Out-Null
            Write-Host "已暂停（周期跳过、巡检告警静默）。恢复请选 9。"
            Start-Sleep -Milliseconds 1000
        }
        "9" {
            Remove-Item -LiteralPath (Join-Path $PSScriptRoot 'data\.aiq_paused') -Force -ErrorAction SilentlyContinue
            & ".\aiq.exe" resume | Out-Null
            Write-Host "已恢复运行。"
            Start-Sleep -Milliseconds 800
        }
        "7" {
            # P（2026-09-16 根治）：改用 kill_guards.ps1 统一停止——旧实现只杀
            # aiq/aiq-dashboard 两个进程，watchdog 会立刻把调度器拉回来（停止无效）。
            # P（2026-09-21）：同进程调用（见选项 6 注释）。
            $kg = Join-Path $PSScriptRoot 'kill_guards.ps1'
            if (Test-Path $kg) { & $kg } else { Write-Host "停止脚本缺失: $kg" }
            Remove-SchedPid
            Write-Host "已停止调度器、面板与全部守护（含停止标记，重启也不会自动恢复）。"
            Write-Host "下次运行请选 6 一键启动（会自动清除停止标记）。"
            Start-Sleep -Milliseconds 1200
        }
        "0" { exit }
    }
}