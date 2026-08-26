# 交接补充（ADDENDUM）— 2026-08-26 下午接管处置记录

> 接管时间：2026-08-26 14:10 起 ｜ 前置文档：HANDOFF_20260826.md
> 本文记录接管后的处置、根因修正与新 SOP。**与前置文档冲突之处以本文为准。**

---

## 1. 重大根因发现：venv 直跑配置错位（今日多个未解之谜的同源根因）

`aiq/config.py` 的路径解析逻辑：

```
PROJECT_ROOT = exe 目录（frozen）或 源码包根（E:\ai-quant）
CONFIG_PATH  = $env:AIQ_CONFIG 或 PROJECT_ROOT/config/config.yaml
ENV_PATH     = $env:AIQ_ENV    或 PROJECT_ROOT/.env
```

**venv 直跑不设 AIQ_CONFIG/AIQ_ENV 时，读的是开发库配置**
（E:\ai-quant\config\config.yaml → `data_dir: D:/ai-quant-data`），不是生产库！

由此产生的连锁后果（全部已验证）：

| 现象 | 真相 |
|---|---|
| 13:42/14:04 兜底周期"成功"但 E 盘库无记录 | 写进了 D 盘旧库（D:\ai-quant-data\aiq.db mtime=14:22:27 实锤）；成果已导出 `E:\ops_export\dbD_cycle140452_export.json` 后作废 |
| 巡检 13:31/14:01 连报 "scheduler down" 但进程活着 | check_aiq.ps1 按 E 盘 pf 判活；venv 调度器把 pf 写到了 D 盘 |
| 疑点 6.6 "asof 回退 8-24 而 8-25 已补齐" | E 库 8-25=5530 行完好；D 库 8-25=0 行。周期读了 D 库，回退行为本身正确 |
| 15:05 前邮件推送会失败 | .env 也错位：开发库 .env 只有 DEEPSEEK_API_KEY，无 MAIL_* |

## 2. 新版启动 SOP（唯一正确姿势，含全部四个环境变量）

```powershell
$env:PYTHONPATH = 'E:\ai-quant'
$env:AIQ_CONFIG = 'E:\aiq-portable\config\config.yaml'
$env:AIQ_ENV    = 'E:\aiq-portable\.env'
$env:REQUESTS_CA_BUNDLE = 'D:\ai-quant-data\venv\Lib\site-packages\certifi\cacert.pem'
Start-Process -FilePath 'D:\ai-quant-data\venv\Scripts\python.exe' `
  -ArgumentList '-X','utf8','-m','aiq.cli','run' `
  -WorkingDirectory 'E:\aiq-portable' -WindowStyle Hidden `
  -RedirectStandardOutput 'E:\aiq-portable\data\logs\scheduler_console.log' `
  -RedirectStandardError  'E:\aiq-portable\data\logs\scheduler_console_err.log'
```

验证三件套：
1. `E:\aiq-portable\data\scheduler.pid` 存在且 PID 活着
2. aiq.log 出现 `SimpleScheduler 启动，作业：...`
3. 进程树只有一对 run（launcher+real child）

**单例锁注意**：强杀调度器不会清理 pid 文件；重启前手动删除
pf（生产=E 盘 data\scheduler.pid；若曾有旧实例走错配置则还有 D:\ai-quant-data\scheduler.pid）。
pid_alive() 用裸 OpenProcess，Windows PID 复用会误判存活——盘后建议加进程名校验。

## 3. 接管处置时间线

| 时间 | 处置 |
|---|---|
| 14:13 | 体检：兜底周期活着（特征计算中）；commit 仅剩 ~4.5GB；C 盘仅 0.09GB |
| 14:15 | 杀 LeagueClient 残留进程回收 commit；定位 C 盘元凶=C:\pagefile.sys 自动扩张至 16.99GB（系统托管随 commit 压力增长）|
| 14:26 | 发现调度器主循环疑似假死（aiq.log 断流自 13:30:28、14:00 无触发、巡检判死）→ 重启调度器 |
| 14:29 | 第一次重启被幽灵锁挡退（D 盘陈旧 pf=15968 + OpenProcess PID 复用误判）|
| 14:31 | 发现双实例并行（AIQ_Guard2 实际在每分钟运行，非文档所说"禁用中"！它拉起的第二实例走错配置）→ **Disable AIQ_Guard2 / AIQ_HealCheck / AIQ_FirstCheck**，杀幽灵对 |
| 14:33 | 14:04 兜底周期结果确认：`{"status":"ok","n_universe":4111,"n_recs":7}`（写在 D 库，留档作废）|
| 14:37 | 最终规范化重启：AIQ_CONFIG+AIQ_ENV 注入 → pf=>10792 落 E 盘，作业表完整加载 |
| 14:40 | D 库成果导出留档；确认 D 库 paper_position=0（无持仓残留）；asof 疑点实锤结案 |

## 4. 当前系统状态（截至 14:45）

- 调度器：PID 10792（launcher 20956），生产配置+生产库+.env 全对齐，唯一实例
- 今日盘中周期落库（E 库）：09:35 ✓ 10:05 ✓（exe 时代）；11:00 后全灭；14:04 成果在 D 库已作废
- 待验证节点：**15:05 close_summary（邮件通道应已修复）**、**15:30 daily_update（写 E 库）**
- 守护任务：AIQ_Guard2/HealCheck/FirstCheck 已禁用（check_aiq.ps1 的 venv 启动段没带 AIQ_CONFIG，启用前必须先修脚本）
- 微信推送：context_token 过期（errcode=-14 循环），**需用户扫码重新激活**
- LLM 裁定：DeepSeek API **402 Insufficient Balance**，**需用户充值**；欠费期间裁定降级为缓存模式

## 5. 更新后的问题清单（编号接续原文档）

9. **pagefile 危局**：C 盘 pagefile.sys 已被自动管理撑到 ~17GB，C 盘余量 <100MB。
   方案：关闭自动托管 → C 盘固定 2-4GB（或无）→ E 盘固定 24-32GB → 重启生效。
   重启会杀调度器，须在收盘后执行并按第 2 节 SOP 拉起。
10. **pid_alive 防 PID 复用**：OpenProcess 后应校验进程名/exe 路径。
11. **check_aiq.ps1 二次改造**：venv 启动段补 AIQ_CONFIG/AIQ_ENV/REQUESTS_CA_BUNDLE；改完才可重新 Enable AIQ_Guard2。
12. **aiq.log 断流根因待查**：13:30:28 后调度器所有线程同时停止写日志但进程存活，怀疑 logging handler 死锁或多进程句柄冲突；看门狗（stall>10min execv）未触发原因待查（_last_tick 由主循环更新，主循环若死在看门狗应动作——本次未动作，异常）。
13. **畸形持仓**（原 6.7）：E 库 8 只 000 开头持仓仍在（8-25 建立）。明日正常周期产生 buy 后由持仓替换自然清出；否则考虑 reset-paper（需用户拍板）。
14. **夜间任务分裂**：AIQ_FetchRetry（23:00，fetch_then_train_v3.ps1）与周日 retrain 走哪套配置需要梳理统一。

## 6. 绝对禁止（新增两条）

- 不设 AIQ_CONFIG 就用 venv 直跑任何读写数据的命令（cycle/fetch/train）
- 在 AIQ_Guard2 启用状态下重启调试调度器（会拉起走错配置的第二实例）

---

## 9. 傍晚追加：守护任务三连环陷阱与限流治理（2026-08-26 17:00-17:30）

### 9.1 SYSTEM 化改造中的三个坑（重启无人值守的前提）

1. **wscript 相对路径 + Session 0 = 静默挂死**：SYSTEM 触发的 `wscript.exe guard_wrap.vbs`
   （相对路径 TR）在 System32 工作目录下找不到文件 → 无桌面弹窗等待 → 实例永久挂死；
   任务默认 IgnoreNew 策略下，一个僵尸阻塞全部后续触发（错误码 0x800710E0）。
2. **Register-ScheduledTask 静默失败**：与运行中实例冲突时 -Force 写入可能被丢弃且无报错，
   Get-ScheduledTask 读到的是旧定义——读写视角分裂。改用 `schtasks /Create /F` 直写可靠。
3. **Schedule 服务内存缓存不刷新**：磁盘 XML 已更新，服务仍按旧定义触发。
   必须 `Restart-Service Schedule -Force` 强制重载。

**最终形态**：Guard2/CheckSystem 直跑 `powershell.exe -File <绝对路径>`（无 vbs 层），
StopExisting 多实例策略 + ExecutionTimeLimit 10min；开机自愈已实测打通
（guard.log `17:21:06 scheduler restarted` → 调度器+面板自动归位）。

### 9.2 fetch 全市场限流根因与治理

- 根因：`update_daily_bars` 默认 **8 线程并发** × 四级降级链放大，触发新浪反爬（456）/腾讯（501）；
  当日部署切换导致同 IP 三轮全市场扫描，进入站点长冷却（数小时）。
- 治理：provider 新增全局节流闸 `_http_throttle()`（HTTP 源相邻请求 ≥0.25s）+
  `_backoff_if_rate_limited()`（456/501 后退避 1.5s 再降级）；workers 默认 8→3。
- 注意：惩罚期内节流也救不了（IP 被拒），需等冷却；baostock 独立 TCP 不受影响但晚间不稳。

### 9.3 pagefile 迁移（02:00 自动执行）

`AIQ_PagefileMigrate`（ONCE/SYSTEM/02:00）：全停组件→重建 SYSTEM 守护→C 盘固定 4GB+
E 盘系统托管→强制重启。开机自检挂 `AIQ_BootVerify`（ONSTART/SYSTEM），结果写
`data/logs/boot_verify.log`。明晨看该日志即可确认自愈成功。
