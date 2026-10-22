# AIQ 运维脚本（唯一来源）

生产便携部署目录（默认 `E:\aiq-portable`）里的一键启停/守护脚本的**权威副本**。
这些脚本此前只存在于生产目录、不在版本控制里 —— 2026-09-21 `start_panel.ps1`
丢失后无法恢复，导致一键启动报 "not recognized as a script file"、面板起不来。

## 目录内容

| 文件 | 作用 |
|---|---|
| `start_all.cmd` | 一键启动入口（两行 launcher，转 `start_all.ps1`） |
| `start_all.ps1` | 启动编排：清停止标记 → 调度器 → 面板 → 注册守护任务 |
| `start_panel.ps1` | 面板启动唯一实现（venv streamlit；打包版 exe 根路径 404 已弃用） |
| `register_guard_tasks.ps1` | 守护任务注册唯一实现（schtasks 必须在 PowerShell 里调） |
| `stop_all.cmd` / `kill_guards.ps1` | 一键停止（写 `.aiq_stopped` 标记 → 杀 watchdog → 删任务 → 杀进程） |
| `menu.ps1` | 交互菜单（6 启动 / 7 停止 / 8 暂停 / 9 恢复） |
| `check_aiq.ps1` | 每分钟守护：调度器/面板存活 + 内存与僵死自愈 + 数据缺口 |
| `check_system.ps1` | 30 分钟巡检：进程/面板/周期，异常发邮件（同签名 30 分钟内去重） |
| `watchdog.ps1` | 常驻看门狗（55s 一轮；尊重停止标记） |
| `email_alert.py` / `check_data_gap.py` | 邮件告警 / 数据缺口探测 |
| `*_wrap.vbs` / `backup_db.ps1` | 任务包装与数据库周备份 |

## 同步到部署目录

```powershell
# 校验（逐字节比对，不写入）
powershell -File ops\sync_ops_to_portable.ps1 -Target E:\aiq-portable -Verify

# 同步（只复制缺失/不一致的文件）
powershell -File ops\sync_ops_to_portable.ps1 -Target E:\aiq-portable
```

## 修改约定

1. **改脚本先改这里**，再同步到部署目录（不要直接改生产目录，改动会丢）。
2. 编码：`.ps1` 含中文注释必须 **UTF-8 BOM**（PS 5.1 否则按 ANSI 读，乱码致解析错误）；
   `.cmd` 必须 **ASCII + CRLF**（非 ASCII 注释破坏解析，LF 会让批处理提前中断）。
3. 脚本间互调一律**同进程** `& (Join-Path $PSScriptRoot 'x.ps1')`，不要
   `powershell -File`（本机 `powershell` 是转发 pwsh 的 shim，且脚本内 `exit` 会连带
   终止调用方）。
