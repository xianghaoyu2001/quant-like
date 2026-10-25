# AIQ 面板启动/重启（面板启动的单一实现，P 2026-09-18）
#
# 背景：面板启动此前有 3 份不一致实现——check_aiq.ps1 用 venv streamlit 直跑（正确），
# 而 menu.ps1 / start_all.cmd 启动打包版 aiq-dashboard.exe。打包版因 streamlit 1.60
# 的 onefile 兼容问题**根路径永远 404**（health 端点却返回 200，是"假健康"），
# 用户点一键启动后浏览器打开 8501 就是 not found。
# 本脚本是面板启动的唯一入口，供 start_all.ps1 / menu.ps1 / check_aiq.ps1 共用，
# 消除"同一件事多处实现"导致的行为分叉。
#
# 用法（应**同进程**调用，不要另开 powershell 进程）：
#   & (Join-Path $PSScriptRoot 'start_panel.ps1')          # 幂等：健康则跳过
#   & (Join-Path $PSScriptRoot 'start_panel.ps1') -Force   # 先杀旧进程再拉起
#
# P（2026-09-21）：脚本内一律用 return（不用 exit）——本脚本会被其它脚本以 `&`
# 同进程调用，`exit` 会把调用方一起终止（早期版本用 exit 0，导致 start_all 后续
# 步骤被跳过）。同时"已健康"判定改为 health+根路径双探（旧版只看 health，
# 打包版假健康会被误判为正常）。
param([switch]$Force)

$ErrorActionPreference = 'Continue'
$Root    = $PSScriptRoot
$LogDir  = Join-Path $Root 'data\logs'
$VenvPy  = 'D:\ai-quant-data\venv\Scripts\python.exe'
$SrcRoot = 'E:\ai-quant'
$AppPy   = Join-Path $SrcRoot 'dashboard\app.py'
$Port    = 8501
# 2026-10-25：日常改用**打包版**面板（onedir 重建，根路径 200 已验证）。
# 独立目录 + 自己的 _internal，避免与 aiq.exe 的 _internal 冲突。
$PanelExe = Join-Path $Root 'panel\aiq-dashboard.exe'

function Write-PanelLog([string]$Msg) {
    try { Add-Content -LiteralPath (Join-Path $LogDir 'guard.log') -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Msg" } catch { }
}

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

function Test-PanelHealthy {
    try {
        $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/_stcore/health" -TimeoutSec 5 -UseBasicParsing
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/" -TimeoutSec 5 -UseBasicParsing
        return ($h.StatusCode -eq 200 -and $r.StatusCode -eq 200 -and $r.Content.Length -gt 100)
    } catch { return $false }
}

if (-not $Force -and (Test-PanelHealthy)) {
    Write-Output 'panel already healthy (skip)'
    return
}

$usePackaged = Test-Path $PanelExe
if ($usePackaged) {
    Write-PanelLog "panel mode: packaged ($PanelExe)"
} else {
    if (-not (Test-Path $VenvPy))  { Write-Output "panel start FAILED: venv python missing ($VenvPy)"; Write-PanelLog "panel start failed: venv python missing"; return }
    if (-not (Test-Path $AppPy))   { Write-Output "panel start FAILED: app.py missing ($AppPy)"; Write-PanelLog "panel start failed: app.py missing"; return }
    Write-PanelLog "panel mode: source (venv streamlit) — packaged exe missing"
}

# 清理旧的面板进程（含 venv streamlit；打包版 aiq-dashboard.exe 一并清）
Get-Process aiq-dashboard -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'streamlit' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2

# 面板读生产库：必须注入 AIQ_CONFIG/AIQ_ENV（否则回退源码默认 → 读错库）
$env:AIQ_CONFIG = Join-Path $Root 'config\config.yaml'
$env:AIQ_ENV    = Join-Path $Root '.env'
$env:REQUESTS_CA_BUNDLE = 'D:\ai-quant-data\venv\Lib\site-packages\certifi\cacert.pem'

if ($usePackaged) {
    $p = Start-Process -FilePath $PanelExe `
        -WorkingDirectory (Join-Path $Root 'panel') -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir 'dashboard.out') `
        -RedirectStandardError  (Join-Path $LogDir 'dashboard.err') `
        -PassThru
    Write-Output ("panel started (packaged) PID " + $p.Id)
    Write-PanelLog ("panel started via packaged aiq-dashboard.exe (pid " + $p.Id + ")")
} else {
    $p = Start-Process -FilePath $VenvPy `
        -ArgumentList '-m', 'streamlit', 'run', $AppPy,
                      '--server.port', "$Port", '--server.headless', 'true',
                      '--server.address', '127.0.0.1' `
        -WorkingDirectory $SrcRoot -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir 'dashboard.out') `
        -RedirectStandardError  (Join-Path $LogDir 'dashboard.err') `
        -PassThru
    Write-Output ("panel started (venv streamlit) PID " + $p.Id)
    Write-PanelLog ("panel started via venv streamlit (pid " + $p.Id + ")")
}
