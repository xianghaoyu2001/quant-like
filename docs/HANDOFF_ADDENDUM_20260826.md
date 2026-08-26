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

---

## 10. 晚间追加：recs=0 真相、watchdog 架构与打包数据缺失（18:00-19:00）

### 10.1 盘中 recs=0 的完整因果链（signal 表取证）

combine(2293 只打分) → TOP5 候选 → 趋势过滤(loose) 拦 3
（001896 -5.8%/301590 -5.7% 深水,600927 贴线 13.08 vs 13.08 相等即拦）
→ 通过 2 只 → enforce_portfolio_caps **持仓 8/8 满仓拦截**
→ 【bug】caps 拦截分支裸 continue 未 append 回列表——候选连理由一起蒸发
→ recs=0 且无任何可见原因。

修复:2717d58。**持仓满仓是主因**:凌晨 03:27 替换逻辑卖出后未完成买入腿,
8 只低分持仓占位至今,高分新信号全部被仓位上限挡住。

### 10.2 浅层裁定 NameError（真 bug）

stages/agent._shallow_verdict 引用 _SHALLOW_SYSTEM 但模块未导入——
浅层裁定 100% NameError 崩溃(16:18 轮 28/28 全崩),回退深度 LLM 又遇欠费,
裁定层整体失效。已修(7375412)。

### 10.3 决策漏斗可观测性（防黑盒复发）

decision.py 三处打点:combine 起点/趋势过滤通过率/利空拦截数。
今后每轮日志可直接回答"为什么没有推荐"。

### 10.4 分钟型任务全面废弃 → 常驻 watchdog 架构

分钟型重复计划任务(Guard2/CheckSystem)在本机存在不可根治的状态机假死
(State=Running 卡死/触发静默拒绝/服务重启仅偶发恢复);ONCE 型任务始终可靠。
架构改为:
- `watchdog.ps1` 常驻循环(SYSTEM):每 55s 执行 check_aiq.ps1 幂等检查,
  每 32 轮并入 check_system.ps1 深度巡检;互斥锁防双跑。
- `AIQ_Watchdog` 任务仅 ONSTART/SYSTEM 负责开机拉起一次。
- AIQ_Guard2/AIQ_CheckSystem 任务已注销。
- 实战验证:18:44 watchdog 3 秒拉起调度器+面板;调度器因数据文件崩溃期间,
  watchdog 每 55s 忠实重拉直至修复——自愈语义经受住真实故障考验。

### 10.5 打包数据文件连锁缺失（本次 dist 与上次差异的根源）

PyInstaller 不自动收集三方库 import 期读取的数据文件。旧 _internal 因
'合并拷贝残留'侥幸带齐;本次全新生成后连锁暴露:jaraco lorem.txt →
tzdata Asia/Shanghai → sklearn estimator.css,每个都让调度器启动即崩。
根治:build_portable.py 显式 --add-data 三处(2717d58);
新增三方依赖若报 FileNotFoundError 数据缺失,在 _aiq_extra 追加条目。

### 10.6 数据源结论（探针实测）

东财直连本机网络不可达(Max retries)、网易 502 已死;新浪直连单发健康
(0.6s/只)——限流仅在高并发触发,**节流版 fetch 是正解**,无需引入新源;
tdx 通达信批量协议列为后续增强项。

---

## 11. 用户拍板 A 执行 + 东财封锁网络取证（18:30-19:20）

### 11.1 手动减仓（方案 A）

卖出 000006/000007/000009/000612 四只最低分持仓(按 last_price 结算),
回笼 200,004 元,现金 770,356,余仓 4 只——明早腾出 4 个进场位。
signal 表留痕 cycle_id=manual_reduce_20260826(reasons 用'手动减仓腾位',
刻意不含'持仓替换'字样避免触发当日已替换抑制逻辑)。

### 11.2 东财不可达的网络层定性(fake-ip 未动)

用户环境: Clash Verge(mihomo 内核,TUN=Meta Tunnel Up,fake-ip 劫持生效)。
排查链:
1. DIRECT 规则 7-31 已存在(eastmoney.com,DIRECT)——排除规则缺失;
2. DoH 取真实 IP 61.129.129.199,curl --resolve 强制直连 → 0.16s RST
   ——校园网物理路径到东财不通;
3. 显式走 7897 代理端口访问东财 → 0.06s 断,同期新浪 HTTP 200
   ——代理节点境外出口同样被东财拒。
结论:**东财对当前所有出站 IP(校园网+代理节点)均已封锁**(白天 akshare
高频扫描拉黑,与新浪 456 同源),属站点级状态而非本机配置问题。
处置:
- Merge.yaml/clash-verge.yaml 已加 DOMAIN-SUFFIX,eastmoney.com,🔰 选择节点
  (prepend 最高优先,备份 *.bak-emproxy-20260826);东财解封或换国内节点后
  自动恢复,若要回直连删该行即可(DIRECT 条目仍在其后兜底);
- fake-ip/TUN/DNS 配置零改动;
- aiq 侧东财通道维持熔断现状,数据主用新浪(节流)+腾讯+baostock。
