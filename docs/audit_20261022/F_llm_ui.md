# F. LLM / 推送 / 面板 / 运维 审计报告

> 审计对象：`E:\ai-quant`（分支 main，基线 commit `8b76f4f`）+ 生产目录 `E:\aiq-portable`
> 审计时间：2026-10-22 ｜ 审计范围：task-6（LLM / notify / dashboard / ops）
> 生产库**本审计全程只读**（`file:...?mode=ro`），未启动/停止任何进程与计划任务，未发送任何真实推送，未调用 DeepSeek。
> 当前系统状态：**停止中**（`data\.aiq_stopped` = `stopped 2026-09-30 13:12:55`；无 `scheduler.pid`；无 `aiq.exe`/`streamlit` 进程；三个守护任务已不存在）

> ⚠️ **审计期间生产库被并发写入（非本任务所为，务必知悉）**
> `2026-10-22 23:36:27` 出现 `D:\ai-quant-data\venv\Scripts\python.exe -X utf8 -m aiq.cli fetch`（PID 32012 / 子 29528），
> 正在写 `E:\aiq-portable\data\aiq.db`：`daily_update.lock` = 29528、`aiq.log` 23:39:07 出现
> `日线更新进度 600/5534`、`aiq.db` mtime 23:39:08。该进程**不是**本审计启动的（本任务只跑只读探针），
> 也解释了为什么 `daily_bar` 里 2026-10-08~10-22 的"最近交易日"行数在我多次探测中从 325 → 409 → 478 持续增长。
> 影响：① 本文所有"库内现状"数字都是**该时刻快照**；② 性能实测是在并发写压力下取得的（只会偏慢，不影响结论方向）；
> ③ 若这是有人为了补数据而手动跑的，请注意它正在写**生产库**，且 `.aiq_stopped` 仍存在（无人监督）。

---

## 0. 结论摘要（先看这 8 条）

| # | 结论 | 证据 |
|---|---|---|
| 1 | **微信主通道已 100% 失效**：`push_log` 中 weixin `failed` 136 次、`ok` 仅 26 次（最后一次 ok = **2026-08-28**）；2026-08-31~09-29 共 **77 次推送，微信腿 0 成功、邮件腿 76 成功 / 1 失败**——全靠邮件兜底，且无任何"主通道坏"的升级告警 | `push_log` 全表统计 / `aiq.log` 126 条"微信推送失败，已邮件兜底" |
| 2 | **重启后微信仍然发不出去**：`data\weixin_context.json` 不存在（被 `-14` 逻辑 `clear_context()` 删除后未重建）。iLink 主动推送**必须**有 context_token，只能靠用户在微信里给机器人发一条消息生成 | `weixin_channel.py:225-233`；`data\` 无该文件；`errcode=-14` 计数 3630 |
| 3 | **LLM 层整体失效且完全静默**：DeepSeek 余额 402，`aiq.log` 中 981 次"新闻情绪分析失败"+1445 次"浅层裁定失败"+776 次"agent 分析失败"，但 `cycle_log.status` 仍是 `ok`、`llm_available` 仍为 True、面板 LLM 分只显示"—"、无邮件告警 | `aiq.log` 末 40 行；`news.py:116-119` 只捕 stage 级异常 |
| 4 | **HANDOFF 6.3 的"TLS CA"已不是当前故障**：`_internal\certifi\cacert.pem` 现已存在（240KB），最后一条 CA 报错停在 2026-08-27；2026-09-26 之后的微信轮询错误是 `RemoteDisconnected`（网络层）。**别再照着 HANDOFF 调 CA** | `Test-Path _internal\certifi\cacert.pem` = True；`aiq.log` 分类计数 |
| 5 | **一键停止在 venv 直跑模式下无效**：`kill_guards.ps1` 只杀 `aiq.exe` / `aiq-dashboard.exe` / `streamlit`，不杀 `python -m aiq.cli run`；调度器本身也不读 `.aiq_stopped` | `kill_guards.ps1:64-68`；全仓 grep `aiq_stopped` 仅命中 ops/*.ps1 |
| 6 | **守护链现在是空的**：`AIQ_Guard2/AIQ_CheckSystem/AIQ_Watchdog` 三个任务已被 `kill_guards.ps1` 注销，只剩 5 个遗留调试任务（含 3 个 Ready）。恢复启动必须显式重建守护，否则再崩无人自愈 | `Get-ScheduledTask AIQ*` |
| 7 | **面板首屏有 12 秒级全表扫描**：`MAX(trade_date) FROM daily_valuation WHERE pe_ttm IS NOT NULL` = **8.9s**（656 万行）、`MAX(trade_date) FROM daily_bar` = **3.2s**（768 万行），两者都在 `_kpi_data()` 里 | 实测（只读）+ `EXPLAIN QUERY PLAN` |
| 8 | **LLM 预算熔断是"装饰品"**：20 元/日预算 vs 实测日均 0.4~4.9 元（从未逼近）；且熔断不是"降级链"而是**整层关闭**（直接纯 ML），单周期内可继续超支 | `llm_cost_daily` 30 天汇总；`news.py:58-62` |

---

## 0.1 库内数据现状（恢复启动前必须知道）

| 事实 | 数字 |
|---|---|
| 最后一个**完整**交易日 | `2026-09-29`：5522 只（000:412 / 300:934 / 002:917 / 600:745 / 603:613 / 688:610 / 301:462 / 920:331 …） |
| `2026-09-30` | 495 只（000 段 411）——当天 13:12 被一键停止打断 |
| `2026-10-08 ~ 2026-10-22` | **只有 478 只/日，全部是 `000` 段 + 极少数其它，`source='sina_raw'`**；`rowid` 按 symbol 连续（单个批次插入的特征），是 2026-10-22 23:36 那个 `aiq.cli fetch` 正在补的数据 |
| `realtime_snapshot` 最新批次 | `2026-09-30T13:00:06`（5571 条）——面板"现价/涨跌%"当前都是 3 周前的快照 |
| `daily_valuation` 最新 | `2026-09-27`（5533 条）→ 顶部 KPI"估值新鲜度"会显示 25 天前 |
| 模拟盘 | 8 只持仓满仓（`max_positions=8`），总资产 968,389 元，现金 570,345 元；最后结算 `2026-09-30T11:30` |

**这带来 3 个连锁后果**：
1. **as-of 会保护你**：`数据末日行数 < 1000 → 回退上一交易日` 的规则会把"10-22 只有 478 行"判为不完整 → 特征/决策实际用 **2026-09-29** 的截面（`aiq.log` 里 09-30 那行 `asof 回退到数据末日 2026-09-29` 就是这条规则在工作）。所以恢复后不会用残片决策，但**会用一个月前的行情**。
2. **面板会说"数据新鲜 0 天前"**：`_kpi_data` 只取 `MAX(trade_date)`，不看行数 → 与 as-of 的判断口径不一致（一个说 10-22，一个用 09-29）。
3. **守护一恢复就会触发一次全市场 fetch**：`check_data_gap.py` 会看到 `COUNT(*) = 478 < 4000` → 打 `GAP` → `check_aiq.ps1:145` spawn `aiq.exe fetch`。这是**预期行为**，但要知道它会在启动后几分钟内自动跑一轮全市场抓取（可能撞新浪/腾讯限流，见 ADDENDUM #9.2）。

> 建议恢复顺序：**先手动把 fetch 跑完（并确认 E 库最新交易日 ≥4000 只），再恢复守护**，这样既不会被自动 fetch 打断，也能避免"限流中又叠加守护触发的第二轮"。

---

## 1. 模块地图

### 1.1 审计范围内的文件与职责

```
aiq/llm/
├── deepseek_client.py   103 行  OpenAI 兼容客户端：tenacity 重试(429/5xx)、JSON 模式、thinking 兜底、usage_hook
├── sentiment.py          99 行  按 symbol 分组(≤10 条/批)打分 → {news_id:{label,score,reason}}；aggregate=mean*1.2
├── agents_bridge.py      83 行  AgentPort 协议 + AnalysisContext（结构上禁止 ML 分进入 LLM）+ LocalChainPort
├── agents_local.py      143 行  5 角色串行链（分析师→研究员→交易员→风控→组合经理）+ 动作锚定规则
└── cost.py               86 行  CostTracker(usage_hook) → llm_cost_daily；over_budget() 预算熔断

aiq/notify/
├── notifier.py           63 行  唯一推送入口 push_with_fallback：微信 → 失败邮件兜底 → push_log 双写
├── weixin_channel.py    277 行  iLink Bot API：getupdates 长轮询缓存 context_token / sendmessage 三重退避 / -14 清缓存
├── weixin_login.py      180 行  扫码登录：get_bot_qrcode → 轮询 status → 写回 .env(WEIXIN_TOKEN)
├── email_channel.py      60 行  SMTP_SSL(465) 邮件兜底（os.environ 读 MAIL_*）
├── webhook.py            55 行  通用 webhook（钉钉/企业微信），push.webhook_url 非空才启用
└── report.py            214 行  文本渲染：持仓报告（动态止盈线/模型分位/建议）+ 信号详情

dashboard/app.py        1515 行  Streamlit 9 页；**既能只读展示，也能写库**（手动交易/重置模拟盘/改 config/启停调度器）
dashboard/launcher.py    37 行  面板启动壳

scripts/test_dashboard_apptest.py  129 行  面板无头自测（Streamlit AppTest）
scripts/vote_holdings.py           115 行  持仓算法表决（硬编码 4 只持仓）

ops/  （权威副本，与 E:\aiq-portable 同名文件逐字节一致，见 5.3）
├── start_all.cmd / start_all.ps1 / start_panel.ps1 / register_guard_tasks.ps1
├── stop_all.cmd / kill_guards.ps1
├── check_aiq.ps1(150行,每1min) / check_system.ps1(122行,每30min) / watchdog.ps1(39行,55s常驻)
├── menu.ps1(143行) / sync_ops_to_portable.ps1 / backup_db.ps1 / email_alert.py / check_data_gap.py
└── guard_wrap.vbs / check_system_wrap.vbs / backup_wrap.vbs（wscript 包装，当前无人引用）
```

### 1.2 运行时拓扑（当前应为 3 层，实际只剩 0 层）

```
[应存在] 计划任务 AIQ_Watchdog(ONSTART) → watchdog.ps1 常驻 55s 循环
              ↓ 同进程调用
          check_aiq.ps1（调度器/面板存活、内存>2560MB 强杀、aiq.log>15min 判僵死、数据缺口 spawn fetch）
              ↓ 每 32 轮(~30min) 并入
          check_system.ps1（进程/面板/周期状态 → 邮件告警，同签名 30min 去重）
              ↓ 拉起
          aiq.exe run（E:\aiq-portable，frozen：config/.env 以 exe 目录解析）
              ├─ 主线程 SimpleScheduler 每 20s tick（8 个 intraday + close_summary + daily_update + retrain + valuation）
              ├─ 重作业子进程隔离：cycle --force / fetch（stdout=DEVNULL → **崩溃静默**）
              └─ 微信长轮询线程（唯一周期心跳，~9.3min 一条"长轮询空闲"）
          start_panel.ps1 → venv streamlit run E:\ai-quant\dashboard\app.py（读生产库，注入 AIQ_CONFIG/AIQ_ENV/CA）
[实际存在] 无调度器、无面板、无守护任务；只剩 AIQ_BackupDb(周日21:00) 与 AIQ_BootVerify(开机) 仍 Ready
```

**关键不对称**：面板跑**源码**（`E:\ai-quant\dashboard\app.py`），调度器跑 **exe**（`E:\aiq-portable\aiq.exe`，onedir）——两套代码路径并存，见 5.2。

### 1.3 两套启动方式的配置解析差异（本次审计最重要的一张表）

| 启动方式 | `PROJECT_ROOT` | config | .env | 数据目录 | 结论 |
|---|---|---|---|---|---|
| `E:\aiq-portable\aiq.exe run`（start_all / menu / check_aiq） | exe 目录 = `E:\aiq-portable` | `E:\aiq-portable\config\config.yaml` | `E:\aiq-portable\.env` | `E:/aiq-portable/data` | ✅ 正确（无需任何环境变量） |
| `venv\python -m aiq.cli run`（HANDOFF SOP） | **源码根 = `E:\ai-quant`** | `E:\ai-quant\config\config.yaml` = `data_dir: D:/ai-quant-data` | `E:\ai-quant\.env`（**无 MAIL_\***） | **`D:\ai-quant-data\aiq.db`（2.1GB 陈旧库，mtime 2026-08-26）** | ❌ 不设 `AIQ_CONFIG/AIQ_ENV` 就是 8-26 那场"成果写进 D 库"事故的原样重演 |

代码位置：`aiq/config.py:33-38`（`frozen` 分支取 exe 目录，否则取源码包根）、`aiq/config_schema.py:289-301`（同一套逻辑的第二份实现）。

---

## 2. LLM / 推送失败模式矩阵

> 判定"静默"的口径：**是否只有 `aiq.log` 里有 WARNING、而周期状态/面板/邮件都显示正常**。凡是"静默=是"的行，都意味着用户不会知道出了事。

### 2.1 LLM 链路

| # | 失败点 | 当前行为 | 静默 | 后果 | 修复 |
|---|---|---|---|---|---|
| L1 | DeepSeek 余额不足 → HTTP 402 | `_should_retry` 只对 429/5xx 重试，402 直接抛；`score_news_sentiment` 和 `AgentStage` 都**逐股 try/except 吞掉**，只 `logger.warning` | **是** | 周期 `status=ok`、`recs=` 正常，但 LLM 分量全缺；实测 981+1445+776 次失败无告警。用户以为"LLM 只是没意见" | 在 `NewsStage` 统计失败率（如 >50%）→ 置 `ctx.llm_available=False` + `llm_degraded_reason`，并在 `close_summary` 里带一行"LLM 全失败"；`push_with_fallback` 每日一次告警 |
| L2 | 402/429 持续期间无熔断 | 每个周期、每只股票、每个角色都重打一次；`agent_concurrency=4` 只是配置值，代码无自适应 | **是** | 每日 200~600 次注定失败的调用，周期被拉长（2026-09-30 11:05 周期：11:05:05 触发 → 11:30:11 结束，25 分钟里大半是 402 往返） | Stage 级失败计数器（本周期前 N 次失败即打开熔断，后续 symbol 直接跳过）；429 读 `Retry-After` |
| L3 | 单次调用 429 | tenacity `wait_exponential(multiplier=1,max=30)`、`stop_after_attempt(3)` → 最坏等 1+2+4s | 半静默（WARNING） | 4 并发×20 只时退避窗口互相叠加，某只失败即永久缺失该股裁定 | 加 `Retry-After` 感知 + 全局并发闸（当前无 rate limiter） |
| L4 | thinking 参数被服务端拒绝 | `except` 里判断 `"thinking" in str(e)` → 去掉 `extra_body` **再发一次**；外面还套了 tenacity | 是（WARNING） | 同一次调用最多 3×2=6 次请求；且判断条件是**字符串包含**，误判面大（如"thinking"出现在无关报错里） | 用 error code/type 判断；把"关思考"作为实例级降级开关而非重试 |
| L5 | 输出被 `max_tokens=8192` 截断（thinking 模式 token 计入 completion） | `complete_json` 先 `json.loads`，失败再截取首 `{` 到末 `}` | 半静默 | 深链最后一跳（组合经理）拿到半截 JSON → ValueError → 该股裁定丢失 | 提高 max_tokens 或对 5 角色链末跳单独设 `response_format` + 失败降级为 `_shallow_verdict` |
| L6 | 预算超限 | `NewsStage` 在**建 client 之前**返回 → `ctx.llm_client=None` → `AgentStage` 直接 return | 否（有 warning + `llm_degraded_reason`） | **降级链不存在**：不是"深度链→浅层单次→纯 ML"，而是"有钱=全开 / 没钱=LLM 全关"。20 元预算从未触发（实测日 0.4~4.9 元）| 要么删掉这个假开关，要么做成真分级：预算 80% → 只跑深链前 3 只 + 关闭 thinking；100% → 纯 ML |
| L7 | 预算口径/单价 | `cost.py:43` 硬编码 `2.0/8.0 元/M`；`make_tracker` 读 `llm.price_per_1m_input`，但 **`LlmConfig` 没有这两个字段**（`config_schema.py:130-145`），且 `validate_config` 会 `model_dump()` 把未知键**丢掉** → 写进 yaml 也读不到 | 是 | 单价永远无法校准；缓存命中折扣未计入 → 系统性高估（对预算而言偏保守，OK） | 把 price 字段加进 schema；`usage_hook` 增加 cache-hit token 计数 |
| L8 | 成本落库失败 | `cost.py:49-54` 只 `logger.warning` | 是 | `llm_cost_daily` 少记 → 预算熔断永远不触发 | 落库失败计入进程内累计并降级为"内存口径" |
| L9 | 跨零点周期 | `make_tracker` 在周期开始时取 `date`（`cost.py:67`） | 是 | 23:50 起跑、00:10 结束的周期费用全记到前一天 | 用 `now()` 在 hook 内取日期 |
| L10 | 情绪缓存键实际不含 model_version | `news.py:93` 调 `load_sentiment(news_ids)` 不传版本；`sqlite_store.py:563-575` 只在传版本时过滤 | 是 | 一条新闻**第一次**被打分后永不重算（实测：`news_id` 多版本行数 = **0**），`news_sentiment.model_version` 沦为审计装饰 | 传 `registry.gen_version("sent")` 或明确"永久缓存"语义并删掉版本列 |
| L11 | 实盘/回放取情绪的规则不一致 | 实盘：`SELECT ... WHERE news_id IN (...)` 多行时 dict 后者覆盖（顺序不定）；回放：`replay.py:56-60` 取 `MAX(model_version)` | 是 | 一旦某新闻有多版本，两条路径取到**不同分数**，回放结论不可复现 | 统一为"最新版本"并在 `load_sentiment` 里实现 |
| L12 | 裁定缓存 | `agent.py:59` `WHERE substr(ts,1,10)=?`（函数包列 → **全表扫描**，实测 205ms）；持仓+前 5 名强制新鲜（`:67-71`） | 否 | 语义正确（当日缓存）；但 `:178` 的 `n_reused = len(by_symbol) - len(fresh_pool)` 在全部失败时打出 `-25/25` 的**负数**，误导排障 | 用 `len(reused)` 计数；给 `ts` 建可用的日期列或改用范围查询 |
| L13 | 复用行缺 `context` | `agent.py:56-59` SELECT 里没有 `context`，`:139` 却 `rv.get("context")` | 是 | 当天复用的裁定在面板"智能体输入上下文"区永远空白（复盘能力下降） | SELECT 补 `context` |
| L14 | 5 角色全部开思考 | `agents_local.py:92-113` 每角色都 `thinking_mode=True`，与 `deepseek_client.py:49-51` 注释"中间角色关思考省 ~60%"**直接矛盾** | 是 | 单只股票深链 = 5 次串行思考调用 ≈ 2-4 分钟 + 3-5 倍 token；`deep_dive_top_n=5` + 持仓 8 只 → 单周期深链最坏 13 只×5 次 | 按代码注释实现：分析师/研究员/交易员/风控关思考，仅组合经理开 |

### 2.2 推送链路

| # | 失败点 | 当前行为 | 静默 | 后果 | 修复 |
|---|---|---|---|---|---|
| P1 | **无 context_token**（当前状态） | `send_message` 在建连前就返回 `PushResult(False,"无有效 context_token…")`（`weixin_channel.py:230-231`） | 否（WARNING）但**无升级** | 100% 微信失败；已连续 34 天 | 启动后必须让用户给机器人发一条消息；在 `close_summary` 里加"微信通道未激活"提醒 |
| P2 | `-14` 会话过期 | `push_log` 记 failed 后立刻 `clear_context()` **删缓存** → 此后变成 P1 | 否 | 同一故障循环：-14 → 删缓存 → 无 token → 只能人工扫码 | 收到 -14 时**发邮件**要求重扫（当前只写日志） |
| P3 | 邮件兜底 | 微信失败 → `send_email`（`email_channel.py`）→ 成功则 WARNING 级日志 | 否 | ✅ 兜底真的兜住了（邮件 ok 129 次 / failed 1 次） | 保持；但把"微信失败"升级为**每日一次**的邮件标题提示，否则用户永远不知道主通道坏了 |
| P4 | 邮件配置缺失 | `email_channel.py:40-43` 返回 `(False,"未配置")` | 是（只有 warning） | 生产 `.env` 有 MAIL_*（已验证）；开发 `.env` **没有** → 在 venv 误配置模式下运行时微信+邮件**双断**，用户完全收不到 | 启动自检里断言 MAIL_* 存在；`portable_check` 增加推送通道探活 |
| P5 | 邮件端口能力 | `email_channel.py:53` 只有 `SMTP_SSL`（465）；`ops/email_alert.py:76-81` 支持 465/STARTTLS | — | 两套实现、能力不同；若换 587 邮箱，业务兜底链直接不可用 | 合并为一个实现 |
| P6 | `max_daily_pushes` 只约束信号推送 | `cycle.py:165` 仅在 `_maybe_push` 里查 `push_count_since`；`close_summary`（`jobs.py:97`）、持仓异动（`alert.py:55`）、行业偏离（`risk_rules.py:410`）、webhook 都不受约束 | 是 | "每日最多 5 条"的承诺不成立；坏行情下"下跌告警+收盘总结+信号"可叠加到 8+ 条 | 把配额判断下沉到 `push_with_fallback` 内部（带 `kind` 参数） |
| P7 | `push.mode` 非 `only_on_signal` | `cycle.py:160-161` 直接 `return` | 是 | `always` / `summary_only` 是**死配置**，配了等于没有信号推送 | 实现或从 schema 里删掉 |
| P8 | 去重键太粗 | `cycle.py:168-173`：当天 `pushed_flag=1` 的 `(symbol, action)` 集合 → 新信号才推 | 否 | 合理；但 `pushed_flag` 只按 `cycle_id+symbol` 回填（`:199-202`），若同一 symbol 当日二次出现不同 action 会重复推 | 去重键加日期 |
| P9 | webhook 未配置时的"成功"假象 | `webhook.py:24-26` `@property ok` 恒返回 `True`（无任何调用点使用） | 是 | 误导后续维护者 | 删除 |
| P10 | 推送文本里写死个人持仓 | `report.py:95` `user_syms = user_symbols or {"688307"}` | 是 | 简报里的 ★ 标注所有用户都是同一只票（硬编码残留） | 移到 config 或删掉 ★ 功能 |
| P11 | 推送路径上的同步外网请求 | `report.py:19-43` `_live_prices` 在 15:05 收盘总结里同步调腾讯 spot（无超时参数控制，失败才回退快照） | 是 | 网络抖动时收盘总结延迟（最坏 +20s+） | 复用周期快照，或显式 3s 超时 |
| P12 | 面板触发的推送类操作 | 面板"更新新闻"直接在 UI 线程串行抓 20 只（`app.py:1055-1066`） | 否（阻塞） | 每次点击 UI 卡 10-60s；`st.spinner` 期间整页不可用 | 改子进程 + 进度文件（面板已有 `_launch`） |

### 2.3 运维/守护链路

| # | 失败点 | 当前行为 | 静默 | 后果 | 修复 |
|---|---|---|---|---|---|
| O1 | 守护任务已全部消失 | `kill_guards.ps1:43-54` 注销 Guard2/CheckSystem/Watchdog；当前 `Get-ScheduledTask AIQ*` 只剩 BackupDb/BootVerify + 4 个遗留调试任务 | **是** | 调度器/面板再崩无人拉起；开机 `boot_verify.log` 从 2026-10-04 起**每次**都记 `MISSING/DOWN` | 见第 6 节恢复步骤 |
| O2 | venv 模式一键停止无效 | `kill_guards.ps1:64-68` 只杀 `aiq.exe`/`aiq-dashboard`/`streamlit` | 否（用户以为停了） | 调度器继续跑周期、继续推邮件；`.aiq_stopped` 只让守护静默 → 变成"无人监督地继续交易" | 增加 `python.exe` 且命令行含 `aiq.cli`（或 `-m aiq.cli run`）的清理 |
| O3 | venv 模式巡检永久误报 | `check_system.ps1:60` `Get-Process aiq`、`check_aiq.ps1:77` 只按 `Name='aiq.exe'` 兜底 | 否 | 每 30 分钟"schedule down"邮件；`check_aiq` 每分钟 `Start-Process aiq.exe`（注定自杀）刷日志 | 统一"存活判定"实现（见 5.2 的 4 份 pid_alive） |
| O4 | 僵死判定阈值 | `check_aiq.ps1:60-72` `aiq.log` mtime > 15min → 强杀 | 是（只写 guard.log） | **唯一周期心跳是微信长轮询**（实测 ~9.3min/条，`第 N 轮` 递增 30 轮）；一旦微信轮询异常（当前 `RemoteDisconnected` 每 5s 重试会刷日志，反而不会静默）或 token 缺失导致线程没起来（`cli.py:100-112` 打一行警告就不开线程）→ 夜间/周末必然 >15min 静默 → 每 15 分钟被杀一次 | 让 `SimpleScheduler` 每 tick 打一条 DEBUG/INFO 心跳；或把阈值提到 40min |
| O5 | `start_all.ps1` 启动时重新启用两个外部任务 | `start_all.ps1:34-38` Enable `AIQ_FetchRetry`(→`D:\ai-quant-data\sandbox\fetch_then_train_v3.ps1`)、`aiq_night_tune_train`(→`D:\ai-quant-data\train_tuned_night.py`) | **是** | 夜间 23:00 跑一个**不在本仓、配置未知**的 fetch+train，极可能写 D 库（8-26 事故同款） | 从 start_all 里删掉这两行，或把脚本迁入 `ops/` 并注入 AIQ_CONFIG |
| O6 | 数据缺口自愈 | `check_aiq.ps1:135-150`：**08:00~22:00 每分钟**（≈840 次/天）`Start-Process` 一个 python 跑 `check_data_gap.py`，`GAP` 就 spawn `aiq.exe fetch` | 否 | ① 该脚本**硬编码 `E:\aiq-portable\data\aiq.db` 且会 INSERT alert_log**（`:9,23-29`）——守护脚本写生产库；② 它的 `SELECT … WHERE trade_date=(SELECT MAX(trade_date) FROM daily_bar WHERE trade_date<date('now'))` 实测 **2.0~2.3 秒**（768 万行，`SCAN … USING COVERING INDEX`），每分钟一次 = 每天白烧 ~30 分钟 CPU；③ DB 被锁时抛异常 → `$gapOut` 不含 `GAP` → 自愈静默失效 | 改只读 + 路径来自 config；把"最新交易日行数"缓存进 `app_state`（由 fetch 写）；告警去重改文件 |
| O7 | 面板与调度器代码版本分裂 | 面板 = 源码 `E:\ai-quant\dashboard\app.py`；调度器 = exe（2026-09-16 构建） | 是 | 改了 dashboard 立刻生效，改了 aiq/ 要重新打包；两边对同一字段的理解可能不同 | 统一（要么都 exe，要么都源码） |
| O8 | 面板无鉴权 + 0.0.0.0 | `start_panel.ps1:62-68` 无 `--server.address 127.0.0.1`，也无 `.streamlit/config.toml`；面板可 `DELETE FROM paper_position`、改 `config.yaml`、停调度器 | 是 | 局域网内任意设备可改账目/停系统 | `--server.address=127.0.0.1` + `server.headless`，或加密码 |
| O9 | 遗留调试任务 | `AIQ_DebugRun→debug_wrapper.ps1`(写 `E:\ops_export`)、`AIQ_DebugRun2→dbg_wrapper.ps1`(写 `C:\Windows\Temp\dbg.txt`)、`AIQ_ProbeTest`(`-Command exit`)、`AIQ_FirstCheck/HealCheck`(指向已删除的 `C:\...\Temp\opencode\*.py`) | 是 | 全部 Ready，某天被误启用就产生 C 盘残留/无害空转；排障时误判"守护还在" | `Unregister-ScheduledTask` 清理（见第 6 节） |
| O10 | `boot_verify.ps1` | 开机 +180s 检查，只看 `aiq.exe run` 与 8501，不检查 `.aiq_stopped` | 否（写日志） | 停摆期每天写 `MISSING/DOWN`（有用但噪音）；恢复后若仍写 DOWN 说明真没起来 | 读 `.aiq_stopped` 时写 `SKIPPED(stopped)` 而不是 MISSING |

---

## 3. 面板页面取数表

> 实测环境：生产库 `E:\aiq-portable\data\aiq.db`（2.74GB），只读连接，单次查询耗时（`perf_probe.py`）。
> 表规模：`signal` 877,300 ｜ `prediction` 212,369 ｜ `daily_bar` 7,678,290（单版本 v1）｜ `daily_valuation` 6,560,728 ｜ `fund_flow_daily` 6,214,338 ｜ `agent_verdict` 3,967 ｜ `push_log` 292 ｜ `llm_cost_daily` 35 ｜ `news` 12,075 ｜ `news_sentiment` 9,263 ｜ `recommendation` 355 ｜ `realtime_snapshot` 150,367（27 个快照批次）

### 3.1 逐页取数

| 页面/区块 | 表 | SQL 特征 | 缓存 | 性能 / 正确性风险 |
|---|---|---|---|---|
| 顶部 KPI（`_kpi_data` `app.py:347-401`） | `daily_bar`, `daily_valuation`, `model_registry`, `paper_equity` | `MAX(trade_date)` ×2；`latest_model`；`paper_equity WHERE ts<? ORDER BY ts DESC LIMIT 1` | `ttl=300` | 🔴 **`daily_valuation` MAX+`pe_ttm IS NOT NULL` = 8.9s**（656 万行全扫）；🔴 **`daily_bar` MAX = 3.2s**（PK 是 `(symbol,trade_date,data_version)`，无法用于 MAX(trade_date)）。冷缓存首屏 ≈ **12s** |
| 顶部告警横幅（`_alert_banner:405`） | `app_state`, 复用 `_kpi_data` | — | 复用 | ✅（同一份缓存） |
| 驾舱 KPI（`_overview_kpis:424`） | `paper_account`, `paper_position`, `recommendation` | `COUNT(*) WHERE ts>=?`（`recommendation` 无任何索引，但仅 355 行） | 无 | 🟡 每帧重查但表小；`regime` 计算走 `signals/regime` |
| 实时信号（`latest_cycle:218` / `cycle_signals:229` / `cycle_verdicts:240`） | `signal`, `agent_verdict` | `DISTINCT cycle_id LIKE 'cyc_%' ORDER BY cycle_id DESC LIMIT 1`；`WHERE cycle_id=?` | `ttl=60` | ✅ 走 `idx_signal_cycle`（9ms）/ `agent_verdict` PK（0.6ms） |
| 实时信号-模型徽章（`app.py:561-562`） | `prediction` | `SELECT model_version FROM prediction ORDER BY ts DESC LIMIT 1` | **无** | 🔴 **798ms**，`EXPLAIN`: `SCAN prediction` + `TEMP B-TREE`（`ts` 无索引）→ 每次刷新信号页都付一次 |
| 实时信号-现价（`:600-636`） | `realtime_snapshot` | `WHERE ts=(SELECT MAX(ts) …)` ×2 | 无 | 🟡 11ms（`idx_snapshot_ts`）；⚠️ 现场调腾讯 spot（UI 线程同步外网） |
| 实时信号-搜索（`_universe_search:188-215`） | `instrument`, `daily_bar`, `signal` | 相关性排序缺失；每命中 1 只再查 1 次 `signal WHERE symbol=?` | 无 | 🟡 20 行 × (2 个 correlated subquery + 1 次 signal 查询) ≈ 数十 ms（`idx_signal_sym_cycle` 有效） |
| 行情情绪（`:682-770`） | `fund_flow_daily`, `limit_up_pool`, `lhb_record` | `MAX(trade_date)` ×3 + 按日过滤 + `ORDER BY main_net` | 无 | ✅ 各表 PK 命中；⚠️ `fund_flow_daily` 已 621 万行，`ORDER BY main_net DESC LIMIT 15` 对单日全市场（~5000 行）排序可接受 |
| 多智能体辩论（`:772-796`） | `agent_verdict` | `WHERE cycle_id=? ORDER BY conviction DESC` | `ttl=60` | ✅；⚠️ 复用行的 `context` 恒空（缺陷 L13） |
| 控制台-调度器（`:820-876`） | `paper_equity`, `app_state`, 文件 | `MAX(total_asset)`, `ORDER BY ts DESC LIMIT 1`, 读 `scheduler.pid` + 探 8501 | 无 | ✅（214 行） |
| 控制台-模型（`:879-954`） | `model_registry`, `signal`, `prediction` | `COUNT(*), COUNT(DISTINCT raw_score) WHERE cycle_id=?` | `_cached_ic ttl=300`、`_retrain_status ttl=300` | ✅；`compute_ic` 内部已按 symbol 分块走 `idx_daily_bar_sym_date` |
| 控制台-改频率（`:1016-1031`） | 写 `config.yaml` | `yaml.safe_dump` 全量重写 | — | 🟠 **写生产配置**：`safe_dump` 会丢掉所有注释（当前 yaml 的 60+ 条注释全部蒸发）；并发写无锁 |
| 控制台-更新新闻（`:1055-1066`） | `signal` + 网络 | `SELECT DISTINCT symbol FROM signal ORDER BY ts DESC LIMIT 20` | 无 | 🔴 **2.56s**（877k 行 `SCAN` + `TEMP B-TREE` ×2） |
| 回测页（`:1111-1207`） | `backtest_run`, `backtest_trade`, `backtest_position` | 全表 LIMIT 5/10 + 按 `run_id` | 无 | ✅（有 `idx_bt_trade_run`/`idx_bt_pos_run`） |
| 模拟盘（`:1209-1355`） | `paper_account`, `paper_position`, `paper_trade`, `paper_equity` | `SELECT *` + `ORDER BY ts DESC LIMIT 50` | 无 | ✅；🟠 页面内 `DELETE FROM paper_position` / `UPDATE paper_account`（无确认、无审计） |
| 手动交易（`:1357-1430`） | `paper_position`, `paper_trade`, `paper_account`, `position_archive` | 多条 UPDATE/INSERT，**非事务**（`_record_manual_trade:79-153`） | 无 | 🟠 买/卖跨 3-4 条语句无事务：中途异常 = 现金与持仓不一致，且**直接改生产账本** |
| 成本与状态（`:1432-1487`） | `llm_cost_daily`, `model_registry`, `backtest_run` | `ORDER BY date DESC LIMIT 30` | 无 | 🔴 "今日 LLM 花费"取 `costs["date"].max()`（`:1439`）→ 停摆期显示 **2026-09-28** 的数字并标"今日" |
| 运行日志（`:1489-1509`） | `cycle_log`, `push_log` | `ORDER BY ts DESC LIMIT 200/20` | 无 | ✅（`ts` 上无索引但表小） |

### 3.2 未来函数判定

面板是**展示层**，不参与训练/回测/决策，因此**面板本身不构成未来函数风险**。逐页核对结论：

- 所有"当日/最新"取值都基于"当前时刻"（`pd.Timestamp.now()`）或"库内最大值"，不涉及决策日期回溯 → 无泄漏。
- `_kpi_data` 的"今日盈亏"用 `paper_equity WHERE ts<今天 ORDER BY ts DESC LIMIT 1`（`:396-398`）——语义正确（上一收盘权益）。
- `latest_cycle()` 刻意用 `cycle_id` 而非 `signal.ts` 排序（`:220-225` 注释），正确规避了 replay 周期污染。
- ⚠️ **唯一会误导的地方**：`现价` 列用"当前腾讯实时价/最新快照价"渲染"最近周期"的行——周期若是上午 09:35 的，用户会拿 15:00 的价格看 09:35 的决策。这是**展示语义**问题（不是回测泄漏），建议在表头标"现价=当前，非决策时点价"。

真正需要盯 as-of 的地方在 `aiq/pipeline/replay.py`（回放）：那里有一处**比实盘更严格**的规则（`replay.py:67-78`：15:05 之后发布的新闻归入下一交易日），实盘路径没有对应实现——两侧口径不完全一致（不是泄漏，是回放偏保守）。

---

## 4. 缺陷清单（P0 / P1 / P2）

> 编号规则：F = 本任务（F. LLM/UI/运维）。P0 = 恢复运行前必须处理；P1 = 影响可信度/可观测性，一周内修；P2 = 技术债。

### P0（3 条，恢复启动前必须处理）

**F-P0-1 微信主通道 100% 失效且无升级告警，重启也不会自愈**
- `aiq/notify/notifier.py:36-45`、`aiq/notify/weixin_channel.py:225-233`、`.env`/`data\weixin_context.json`
- 现象：`push_log` weixin `failed` 136 / `ok` 26，最后一次 ok = 2026-08-28；`data\weixin_context.json` **不存在**。`send_message` 在无 token 时直接返回，**连网络都不会发**。失败只写一行 WARNING，用户侧只有邮件（收件人不知道主通道坏了）。
- 影响：交付物（推送）的可靠性完全依赖单一邮件通道；`-14` → `clear_context()` → 无 token 的死循环已固化。
- 修复：①（运行前置）微信里给机器人发任意一条消息 → 生成 `data\weixin_context.json`；② `notifier` 增加"连续 3 次微信失败 → 邮件标题前缀 `[微信通道异常]`"，每日最多一次；③ `-14` 时主动发邮件要求重扫（`weixin_channel.py:257-260` 目前只清缓存）。

**F-P0-2 守护链为空 + `.aiq_stopped` 仍在 → 直接启动会"跑起来但没人看"**
- `ops/kill_guards.ps1:43-54`、`E:\aiq-portable\data\.aiq_stopped`、`ops/register_guard_tasks.ps1:47-53`
- 现象：`AIQ_Guard2/AIQ_CheckSystem/AIQ_Watchdog` 均已注销；`boot_verify.log` 从 2026-10-04 起每次开机都记 `MISSING/DOWN`。
- 影响：调度器/面板任一崩掉都不会自愈；若只 `python -m aiq.cli run` 而不删标记，后续注册的守护脚本会**静默 exit 0**（`check_aiq.ps1:23`、`check_system.ps1:30`、`watchdog.ps1:20`），形成"看起来有守护、实际全静默"的最坏状态。
- 修复：严格按第 6 节步骤（先删标记 → 起进程 → 注册任务 → 验证 `guard.log`）。

**F-P0-3 LLM 层整体失效（402）无任何告警，且每天仍在打 200-600 次注定失败的调用**
- `aiq/pipeline/stages/news.py:100-119`、`aiq/pipeline/stages/agent.py:82-88`、`aiq/llm/sentiment.py:62-64`
- 现象：`aiq.log` 中三类 LLM 失败 WARNING 共 **3,202 条**（981 情绪 + 1,445 浅层 + 776 agent，最近样本全是 `Error code: 402 Insufficient Balance`）；`cycle_log` 全 `ok`；`llm_degraded_reason` 为空；面板 LLM 分显示"—"。
- 影响：LLM 分量（新闻情绪 + 5 角色裁定）在最近几十个周期里**完全缺席**，而所有界面都显示"正常"。2026-09-30 11:05 周期耗时 25 分钟（11:05:05→11:30:11），其中大半是 402 往返。
- 修复：① 充值或 `llm.enabled=false`（后者能立刻把周期缩短、日志变干净）；② Stage 级失败熔断（本周期失败率 >50% 即停止后续调用并置 `llm_degraded_reason`）；③ 面板顶部横幅显示"LLM 不可用（最近 N 次全失败）"。

### P1（16 条）

| ID | 位置 | 现象 | 影响 | 修复 |
|---|---|---|---|---|
| F-P1-1 | `dashboard/app.py:351-352` | `MAX(trade_date)` on `daily_bar`(3.2s) + `daily_valuation`(8.9s) | 冷启动首屏 ~12s；每个新 session 一次 | 在 `daily_valuation(trade_date)`、`daily_bar(trade_date)` 建索引；或把"数据新鲜度"落到 `app_state` 由 fetch 写入 |
| F-P1-2 | `dashboard/app.py:561-562` | `prediction ORDER BY ts DESC LIMIT 1` = 798ms | 每次渲染信号页卡 0.8s | `prediction(ts)` 索引，或改查 `model_registry.trained_at DESC` |
| F-P1-3 | `dashboard/app.py:1058-1059` | `DISTINCT symbol FROM signal ORDER BY ts DESC LIMIT 20` = 2.56s | 点"更新新闻"卡 2.5s + 后续串行抓取 | 改用 `SELECT symbol FROM signal WHERE cycle_id=<latest>` |
| F-P1-4 | `dashboard/app.py:1439` | "今日花费"= `costs["date"].max()` | 停摆期显示 09-28 花费冒充"今日" | 与 `aiq.llm.cost.daily_cost()` 同口径（今天） |
| F-P1-5 | `dashboard/app.py:1038-1043` | `_pid_alive` 用 `os.kill(pid,0)`；项目另 3 处都改用 OpenProcess 并注释"os.kill(pid,0) 有 CTL_C 副作用" | Windows 下对存活进程可能直接终止（"更新行情数据"连点会杀掉在跑的 fetch） | 直接 `from aiq.scheduler.manager import pid_alive` |
| F-P1-6 | `ops/kill_guards.ps1:63-68` | 不杀 venv 直跑的调度器 | 一键停止在 venv 模式无效（用户以为停了） | 增加 `Name='python.exe' -and CommandLine -match 'aiq\.cli'` |
| F-P1-7 | `ops/check_system.ps1:60` | `Get-Process aiq` 只认 exe | venv 模式每 30min 误报 scheduler down | 复用 pid 文件 + 命令行判断 |
| F-P1-8 | `ops/check_aiq.ps1:77-99` | 兜底只找 `aiq.exe` | venv 模式每分钟拉起一个必自杀的 exe，日志噪音 + 双实例风险 | 同上；或干脆废弃 venv 模式 |
| F-P1-9 | `ops/check_aiq.ps1:60-72` | 15min 无日志即强杀；唯一心跳是微信长轮询(~9.3min) | 微信轮询线程没起来时（`cli.py:111-112` 只打一行警告）夜间/周末每 15-20min 被杀一次 | `SimpleScheduler.run_forever` 每 tick 打心跳；阈值提到 40min |
| F-P1-10 | `ops/start_all.ps1:34-38` | 启动时 Enable 两个指向 `D:\ai-quant-data` 的外部任务 | 夜间 23:00 用未知配置跑 fetch+train，可能写 D 库 | 删除这两行（或迁入 ops/ + 注入 AIQ_CONFIG） |
| F-P1-11 | `ops/check_data_gap.py:9,23-29` | 硬编码生产库路径 + **写入** `alert_log`；其 `MAX(trade_date)` 子查询实测 **2.0~2.3s**，而 `check_aiq.ps1:137` 在 08:00-22:00 是**每分钟**跑一次 | 守护脚本写生产库；换目录即失效；DB 锁 → 自愈静默失效；每天白烧 ~30min CPU | 只读 + 路径来自 config；告警去重改文件；结果缓存到 `app_state` |
| F-P1-12 | `ops/register_guard_tasks.ps1:47-49` | 重建分钟型 Guard2(1min)/CheckSystem(30min)，与 watchdog(55s) 并存 | ADDENDUM #10.4 已判定分钟型任务假死并注销，此处又装回去；三套守护重复拉起 | 只注册 `AIQ_Watchdog`(ONSTART)，其余两个不建 |
| F-P1-13 | `scripts/test_dashboard_apptest.py:33,38-107` | 断言"页签=8"（实际 **9**）；页签索引在"手动交易"插入后全部错位（成本页断言打在手动交易页）；大量 `len(x)>=0` 恒真断言；模块级代码 + `sys.exit` | 自测必挂/结论无效；且 `sys.exit` 会污染 pytest 收集 | 改成 `len(tabs)==9` + 按 label 取页签 + 真断言；加 `if __name__=="__main__"` |
| F-P1-14 | `dashboard/app.py`（整体）+ `start_panel.ps1:62-68` | 无鉴权、默认绑 0.0.0.0；可停调度器/重置模拟盘/改 config | 局域网内任意设备可操作 | `--server.address=127.0.0.1`；或加 `server.enableXsrfProtection` + 反向代理口令 |
| F-P1-15 | `aiq/data/sqlite_store.py:563-575` + `news.py:93` | 情绪缓存键不含版本（多版本行=0，即永不重算）；与 `replay.py:58` 的 `MAX(model_version)` 规则不一致 | 换模型后情绪分不刷新；实盘/回放取值规则不同 | 统一走"最新版本"查询，删除版本列或真正使用它 |
| F-P1-16 | `dashboard/app.py:957-979` | `_task_running()` 只在 `_p.info["name"] == "aiq.exe"` 时才认任务在跑（`:971`）；面板跑的是 venv python，面板自己 `_launch` 出来的子进程名是 `python.exe` | **2026-08-24 OOM 事故的防线在 venv 模式下完全失效**：连点"立即跑一个周期"会真起两个 cycle 子进程（各 ~2GB）→ 再现 OOM | 匹配 `name in ("aiq.exe","python.exe")` 且 cmdline 含目标子命令 |

### P2（25 条，按主题）

**LLM / 成本**
1. `aiq/llm/agents_local.py:92-113` — 5 角色全开 thinking，与 `deepseek_client.py:49-51` 注释"中间角色关思考省 60%"矛盾；单只股票深链 5 次串行思考调用。
2. `aiq/llm/cost.py:63-69` + `config_schema.py:130-145` — `llm.price_per_1m_input/output` 不在 schema，被 `model_dump()` 剥离 → 单价覆盖是死配置。
3. `aiq/llm/cost.py:43` — 不计 cache-hit 折扣；`DEFAULT_PRICE_IN/OUT` 硬编码。
4. `aiq/llm/cost.py:49-54` — 落库失败仅 warning → 预算统计可少记。
5. `aiq/llm/cost.py:67` — `date` 在 tracker 构造时固定，跨零点周期记错日期。
6. `aiq/llm/deepseek_client.py:71-77` — `"thinking" in str(e)` 字符串匹配降级，外加 tenacity 重试 → 单次调用最坏 6 请求。
7. `aiq/llm/deepseek_client.py:18` — `_MAX_OUTPUT=8192` 对 thinking 模式偏小，JSON 可能截断。
8. `aiq/llm/deepseek_client.py:36-42` — 429 不读 `Retry-After`；无全局速率闸。
9. `aiq/pipeline/stages/news.py:58-62` — 预算熔断只在阶段入口检查一次；单周期可超支；"降级到浅层"的说法与实现不符（直接纯 ML）。
10. `aiq/pipeline/stages/agent.py:178` — `n_reused` 可为负（实测日志 `-25/25`）。
11. `aiq/pipeline/stages/agent.py:56-59` — 复用行 SELECT 缺 `context`，面板复盘区恒空。
12. `aiq/llm/config_schema.py:141` — `llm.ensure_top_k=5` 是已删功能（`news.py:39-41` 注释）的遗留字段。
13. `config.yaml:90-99` — `signals` 段 5 行空行 + 注释错位（`max_buys_low_breadth` 行尾挂了 `sell_buy_cooldown_hours` 的注释）。

**推送**
14. `aiq/notify/webhook.py:24-26` — `ok` property 恒 True。
15. `aiq/notify/weixin_login.py:70-78` — 脱敏只对顶层键生效；若 API 返回 `{"data":{"bot_token":...}}` 则 `data` 整块落盘（当前样本是扁平结构，未泄漏）；且写入的是 Python repr 而非 JSON；`ilink_user_id` 明文落盘。
16. `aiq/notify/report.py:95` — 硬编码 `{"688307"}`。
17. `aiq/notify/email_channel.py:53` vs `ops/email_alert.py:76-81` — 两套 SMTP 实现，能力不同（前者只 465）。

**面板 / 脚本**
18. `scripts/vote_holdings.py:20-25,43-49` — 硬编码 4 只持仓（与当前 `paper_position` 完全无关）；文档说支持 `[symbol1,...]` 但**从不读 `sys.argv`**；对全市场 5800 只逐只 `load_bars` 再重算特征（≈25 分钟）。
19. `dashboard/app.py:804-818` — `_launch` 用 `stdout/stderr=DEVNULL`，面板触发的 cycle/train/backtest 失败**完全静默**（HANDOFF 踩坑 #3 的翻版）。
20. `dashboard/app.py:1294,1302` — 重置/调整现金无二次确认、无审计留痕（`paper_trade` 不记录）。

**运维脚本**
21. `ops/migrate_pagefile.ps1` — 目标"C 盘固定 4GB + E 盘托管"，实际 `pagefile_migration.log` 只有 `E:\pagefile.sys`，**C 盘页面文件已不存在**（`boot_verify.log` 亦只列 E:）→ 蓝屏无 dump 可写；且脚本含 `Restart-Computer -Force`，只应执行一次。
22. `ops/stop_all.cmd:4` — 硬编码 `E:\aiq-portable\kill_guards.ps1`（start_all.cmd 用的是 `%~dp0`）。
23. 4 个仅在部署目录、**未进版本控制**的脚本：`boot_verify.ps1`、`debug_wrapper.ps1`、`dbg_wrapper.ps1`、`migrate_pagefile.ps1`（2026-09-21 `start_panel.ps1` 丢失事故的同款风险）。
24. `ops/README.md:21` 仍把 `*_wrap.vbs` 列为在用（实际已无引用，见 5.2）。

**调度器自愈**
25. `aiq/scheduler/simple.py:117-128` — 僵死自愈 `os.execv(sys.executable, [sys.executable] + sys.argv)`：源码模式下 `sys.argv[0]` 已是 `…\aiq\cli.py`，重启命令变成 `python …\aiq\cli.py run`（不再是 `-m aiq.cli`）→ `import aiq` 失败；exe 模式下变成 `aiq.exe aiq.exe run` → argparse 报错退出。日志里有 2 次 `调度主循环已停滞` CRITICAL（最后一次 2026-09-07 15:37）。正确写法：`os.execv(sys.executable, [sys.executable, "-m", "aiq.cli", "run"])`（或直接 `os._exit(1)` 交给守护）。

---

## 5. 死代码 / 双套机制清单

### 5.1 死代码（无调用点或必然不生效）

| 项 | 位置 | 判据 |
|---|---|---|
| `TradingAgentsCNPort` 空壳 | `aiq/llm/agents_bridge.py:66-78` | `run()` 直接 `raise BridgeUnavailable`；`get_agent_port` 永不返回它 |
| `webhook.WebhookChannel.ok` | `webhook.py:24-26` | 恒 True，无调用点 |
| `push.mode` 的 `always` / `summary_only` | `cycle.py:160-161` | 非 `only_on_signal` 直接 return |
| `llm.ensure_top_k` | `config_schema.py:141` | 使用处已在 `news.py:39-41` 删除 |
| `llm.price_per_1m_input/output` | `cost.py:68-69` | schema 无字段 → 被 `model_dump()` 剥离 |
| `vote_holdings.py` 的 argv 入口 | `scripts/vote_holdings.py:3,28` | 文档承诺支持命令行参数，`main()` 从不解析 |
| `_wrap.vbs` ×3 | `ops/guard_wrap.vbs`、`check_system_wrap.vbs`、`backup_wrap.vbs` | 只有 `backup_wrap.vbs` 仍被 `AIQ_BackupDb` 使用；另两个已无任何任务/脚本引用（ADDENDUM #9.1 已改为 `powershell.exe -File 绝对路径`） |
| `debug_wrapper.ps1` / `dbg_wrapper.ps1` | `E:\aiq-portable\` | 只被两个遗留调试任务调用（`AIQ_DebugRun/DebugRun2`，TimeTrigger 已无下次运行） |
| `migrate_pagefile.ps1` | `E:\aiq-portable\` | 一次性任务已注销；脚本含强制重启，属高危遗留 |
| `dashboard/_TabSafe` 之外的 `st.sidebar.button("立即刷新")` | `app.py:487` | 无 `if` 分支，点击无任何行为 |

### 5.2 双套/多套机制

| 机制 | 版本 A | 版本 B | 风险 |
|---|---|---|---|
| **启动方式** | `aiq.exe run`（start_all/menu/check_aiq，config 以 exe 目录解析） | `python -m aiq.cli run`（HANDOFF SOP，需 4 个环境变量） | 后者不设 `AIQ_CONFIG` 即写 D 库（8-26 事故根因）；两套并存 = 谁都能启动、谁都能启动错 |
| **面板启动** | `start_panel.ps1`（venv streamlit，**唯一实现**） | `dashboard/launcher.py` / 历史 `aiq-dashboard.exe` | README 仍提到 exe 面板（根路径 404 的假健康版本） |
| **调度器实现** | `SimpleScheduler`（exe 生产，主线程 tick） | `apscheduler`（`scheduler/jobs.py:8-10`，dev 路径） | 两套调度器共享 `scheduler/specs.py`（这点是对的）；但 `jobs.py` 的 APScheduler 分支在生产永不执行 |
| **守护** | `watchdog.ps1` 55s 常驻（ADDENDUM 最终形态） | `AIQ_Guard2`(1min)/`AIQ_CheckSystem`(30min) 分钟型任务（`register_guard_tasks.ps1:47-48` 又装回来） | 三套同时存在 → 重复拉起、状态机假死回归 |
| **邮件** | `aiq/notify/email_channel.py`（业务兜底） | `ops/email_alert.py`（巡检告警） | 配置解析/端口能力/正文来源都不同 |
| **pid 存活判定** | `manager.pid_alive`(OpenProcess) | `task_lock._pid_alive`(OpenProcess)、`cycle._pid_alive`(OpenProcess) | **`dashboard/app.py:1038` 的 `os.kill(pid,0)` 是危险的第五份** |
| **微信通道** | `weixin_channel.WeixinChannel`（唯一发送实现） | `weixin_login`（登录，复用 `_uin_header`） | ✅ 没有第二套发送实现（这点澄清：不是"两套 weixin 通道"，而是"通道 + 登录"两个模块，共享常量正确） |
| **notifier** | `notifier.push_with_fallback`（唯一入口，5 处调用点） | — | ✅ 单一入口，无重复实现（`cycle.py/alert.py/jobs.py/risk_rules.py` 全部走它） |
| **推送阶段** | `stages/push.py:PushStage` | `cycle.py:_maybe_push` | PushStage 只是薄壳并**反向 import cycle**（`push.py:29`），为规避循环导入做了局部 import；建议把 `_maybe_push` 搬进 `stages/push.py` |
| **周期锁** | `cycle.py:_acquire_cycle_lock`（`cycle.lock`） | `task_lock.acquire_task_lock`（`<name>.lock`） | 两套文件锁语义相似、实现重复 |
| **暂停状态** | `app_state.paused`（DB） | `data\.aiq_paused`（文件） | `set_paused` 双写（`auto.py:33-44`）✅ 正确；但 `menu.ps1:119` 也自己写标记，绕过了 `set_paused` |
| **停止标记** | `data\.aiq_stopped`（仅 ops 层读） | Python 侧**完全不读** | 语义只覆盖"守护"，不覆盖"调度器/周期" |
| **README** | `E:\ai-quant\README.md`（与源码同步） | `E:\aiq-portable\README.md` + `使用说明书.md` | 部署目录 README 仍写"数据目录 D:\ai-quant-data""RL 仓位""APScheduler"，与生产实际（E 盘、RL 禁用、SimpleScheduler）不符 |

### 5.3 运维脚本一致性（本次校验结论：**当前无漂移**）

`ops/` 与 `E:\aiq-portable\` 同名 16 个文件 SHA-256 全部一致（`backup_db.ps1`、`check_aiq.ps1`、`check_system.ps1`、`kill_guards.ps1`、`menu.ps1`、`register_guard_tasks.ps1`、`start_all.ps1/.cmd`、`start_panel.ps1`、`stop_all.cmd`、`watchdog.ps1`、3 个 vbs、`email_alert.py`、`check_data_gap.py`）。
差异项：`sync_ops_to_portable.ps1`（只在 ops/，符合设计）、`README.md`（两份内容不同）。
**缺口**：`boot_verify.ps1`、`debug_wrapper.ps1`、`dbg_wrapper.ps1`、`migrate_pagefile.ps1` 只在部署目录，不在任何版本控制里。

---

## 6. 启动 / 停止标准操作步骤（基于当前停止状态）

### 6.0 当前状态核对（先跑这 6 条，确认与审计时一致）

```powershell
# 1) 停止标记仍在？应输出 stopped 2026-09-30 13:12:55
Get-Content 'E:\aiq-portable\data\.aiq_stopped' -Raw
# 2) 没有调度器 pid 文件？
Test-Path 'E:\aiq-portable\data\scheduler.pid'            # 期望 False
# 3) 没有残留进程？
Get-CimInstance Win32_Process -Filter "Name='aiq.exe' or Name='aiq-dashboard.exe'"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'streamlit|aiq\.cli' }   # 期望空
# 4) 守护任务确实不在？
Get-ScheduledTask -TaskName 'AIQ_Guard2','AIQ_CheckSystem','AIQ_Watchdog' -ErrorAction SilentlyContinue
# 5) 数据库没被占用（WAL 可共享，但异常锁要排）
Get-ChildItem 'E:\aiq-portable\data\aiq.db*'
# 6) 陈旧锁：cycle.lock 内容为 40972（该 PID 已死，可安全删除）
Get-Content 'E:\aiq-portable\data\cycle.lock'
```

### 6.1 启动前置（3 分钟，必做）

```powershell
# ① 清理上次中断留下的陈旧锁（仅当 pid 已死；40972 已验证不存活）
if (Test-Path 'E:\aiq-portable\data\cycle.lock') {
    $cid = (Get-Content 'E:\aiq-portable\data\cycle.lock' -Raw).Trim()
    if (-not (Get-Process -Id $cid -ErrorAction SilentlyContinue)) {
        Remove-Item 'E:\aiq-portable\data\cycle.lock' -Force
        Write-Host "removed stale cycle.lock (pid $cid dead)"
    }
}

# ② 确认 exe 与其依赖完整（onedir：aiq.exe + _internal）
Test-Path 'E:\aiq-portable\aiq.exe'                       # 必 True（34,020,629 bytes, 2026-09-16）
Test-Path 'E:\aiq-portable\_internal\certifi\cacert.pem'  # 必 True（TLS 依赖，已确认存在）
Test-Path 'E:\aiq-portable\config\config.yaml'            # 必 True
Test-Path 'E:\aiq-portable\.env'                          # 必 True

# ③ 确认生产库与配置对得上（只读校验，不会写）
Select-String -Path 'E:\aiq-portable\config\config.yaml' -Pattern 'data_dir'
#   期望：data_dir: E:/aiq-portable/data

# ④ LLM 余额（决定是否临时关掉 LLM，避免每周期 200+ 次 402）
#   若确定欠费：把 config.yaml 的 llm.enabled 改 false（改前备份），或先充值。
Copy-Item 'E:\aiq-portable\config\config.yaml' 'E:\aiq-portable\config\config.yaml.bak_20261022' -Force
```

### 6.2 方案 A（推荐）：exe + 完整守护 —— 一条命令

```powershell
# 必须以管理员身份运行（register_guard_tasks 用 schtasks /RU SYSTEM）
Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-NoExit','-Command',`
  "Set-Location 'E:\aiq-portable'; & 'E:\aiq-portable\start_all.ps1'"
```

它按序做四件事（`start_all.ps1`）：
1. 删除 `data\.aiq_stopped`（**这是让守护复活的前提**）；
2. 重新 Enable `AIQ_FetchRetry` / `aiq_night_tune_train`（⚠️ 见 F-P1-10，建议先把 `start_all.ps1:34-38` 这两行注释掉再跑）；
3. `E:\aiq-portable\aiq.exe run`，cwd=`E:\aiq-portable`，stdout → `data\logs\scheduler_console.log`（**不预写 pid**，由调度器自己写，避免"启动即自杀"死循环）；
4. `start_panel.ps1` 起 venv streamlit（注入 `AIQ_CONFIG`/`AIQ_ENV`/`REQUESTS_CA_BUNDLE`），再 `register_guard_tasks.ps1` 注册并启动 `AIQ_Watchdog`。

### 6.3 方案 B（不用 exe / 想跑源码）：venv 直跑（4 个环境变量一个都不能少）

```powershell
$env:PYTHONPATH          = 'E:\ai-quant'                                             # 否则 import aiq 失败
$env:AIQ_CONFIG          = 'E:\aiq-portable\config\config.yaml'                       # 否则读 D:/ai-quant-data（旧库！）
$env:AIQ_ENV             = 'E:\aiq-portable\.env'                                     # 否则无 MAIL_*（邮件兜底也断）
$env:REQUESTS_CA_BUNDLE  = 'D:\ai-quant-data\venv\Lib\site-packages\certifi\cacert.pem'
# 若不想让守护盯着（先观察），先删停止标记再自行不注册任务；若要守护，必须先删标记：
Remove-Item 'E:\aiq-portable\data\.aiq_stopped' -Force -ErrorAction SilentlyContinue

Start-Process -FilePath 'D:\ai-quant-data\venv\Scripts\python.exe' `
  -ArgumentList '-X','utf8','-m','aiq.cli','run' `
  -WorkingDirectory 'E:\aiq-portable' -WindowStyle Hidden `
  -RedirectStandardOutput 'E:\aiq-portable\data\logs\scheduler_console.log' `
  -RedirectStandardError  'E:\aiq-portable\data\logs\scheduler_console_err.log'
```

> ⚠️ 方案 B 的已知坑（本次审计实测/读码确认）：
> - `check_system.ps1` 只认 `aiq.exe` → 会每 30min 误报 scheduler down（F-P1-7）；
> - `check_aiq.ps1` 会每分钟再拉一个 exe（F-P1-8）；
> - `kill_guards.ps1` 杀不掉它（F-P1-6）——停止必须手动 `Stop-Process`。
> 因此方案 B **只建议临时观察用**，长期仍应回到方案 A。

### 6.4 只启动面板看盘（不动调度器）

```powershell
& 'E:\aiq-portable\start_panel.ps1'
# 面板跑的是源码 E:\ai-quant\dashboard\app.py，读生产库（AIQ_CONFIG 已注入）
# 打开 http://localhost:8501
```

### 6.5 启动后验证（全部只读，5 条全绿才算成功）

```powershell
# 1) 调度器 pid 与进程
$pid1 = (Get-Content 'E:\aiq-portable\data\scheduler.pid' -Raw).Trim()
Get-Process -Id $pid1 | Select-Object Id, ProcessName, @{n='MemMB';e={[int]($_.WorkingSet64/1MB)}}
#   期望：aiq（方案A）或 python（方案B），MemMB 远低于 2560（守护阈值）

# 2) 启动日志出现作业表（这就是"活"的证明）
Get-Content 'E:\aiq-portable\data\logs\scheduler_console.log' -Tail 20 -Encoding UTF8
#   期望：SimpleScheduler 启动，作业：intraday_0935(09:35), ... close_summary(15:05), daily_update(15:30) ...

# 3) 微信轮询线程是否起来（决定夜间会不会被"僵死判定"强杀）
Select-String -Path 'E:\aiq-portable\data\logs\aiq.log' -Pattern '微信会话轮询已启动|微信长轮询空闲' |
  Select-Object -Last 2 | ForEach-Object { $_.Line }

# 4) 面板健康（health + 根路径都要 200，且根路径内容 >100 字节）
$h = Invoke-WebRequest 'http://127.0.0.1:8501/_stcore/health' -UseBasicParsing -TimeoutSec 8
$r = Invoke-WebRequest 'http://127.0.0.1:8501/' -UseBasicParsing -TimeoutSec 8
"$($h.StatusCode) / $($r.StatusCode) / len=$($r.Content.Length)"

# 5) 守护链是否真的在跑（方案 A）
Get-ScheduledTask -TaskName 'AIQ_Watchdog','AIQ_Guard2','AIQ_CheckSystem' |
  Select-Object TaskName, State
Get-Content 'E:\aiq-portable\data\logs\guard.log' -Tail 15
#   期望：registered (args=...watchdog.ps1...)、watchdog started、周期性 check 记录
```

### 6.6 空跑验证（不发推送、不成交）

```powershell
$env:PYTHONPATH='E:\ai-quant'
$env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
$env:AIQ_ENV='E:\aiq-portable\.env'
& 'D:\ai-quant-data\venv\Scripts\python.exe' -X utf8 -m aiq.cli cycle --dry-run --force
# --dry-run：PushStage 直接 return（push.py:25-26），AlertStage 也 return，不写模拟盘
# 判断成功：末尾输出 {"status": "ok", ...}，且 aiq.log 出现 "完成: universe=... recs=..."
```

### 6.7 先补数据，再恢复守护（重要，见 0.1 节）

```powershell
# ① 把日线补到"最新交易日 >= 4000 只"（否则守护一启动就会自动 spawn 一轮 fetch）
$env:PYTHONPATH='E:\ai-quant'
$env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
$env:AIQ_ENV='E:\aiq-portable\.env'
& 'D:\ai-quant-data\venv\Scripts\python.exe' -X utf8 -m aiq.cli fetch

# ② 复核（只读）：最新 "交易日 + 行数" 必须 >= 4000
@'
import sqlite3
con = sqlite3.connect(r"file:E:\aiq-portable\data\aiq.db?mode=ro", uri=True)
for r in con.execute("SELECT trade_date, COUNT(*) n FROM daily_bar "
                     "GROUP BY trade_date ORDER BY trade_date DESC LIMIT 5"):
    print(r)
'@ | Out-File E:\ai-quant\research\_audit_F\check_latest.py -Encoding utf8
& 'D:\ai-quant-data\venv\Scripts\python.exe' -X utf8 E:\ai-quant\research\_audit_F\check_latest.py
```

> `fetch` 走的是 `aiq.data.incremental.update_daily_bars`（默认 3 线程 + `_http_throttle` 0.25s + 456/501 退避）。
> 若东财依旧不可达（当前网络环境：`ProxyError('Unable to connect to proxy')`），会一路降级到新浪/腾讯，
> 全市场约 30-60 分钟；中途被打断就会出现"只有 000 段"的残片（正是 0.1 节那张表的成因）。

### 6.8 恢复微信推送（必做，否则推送全靠邮件）

1. 手机微信 → 找到 iLink 机器人 → **给它发任意一条消息**（"你好"即可）；
2. 调度器里的长轮询线程会自动捕获并写 `E:\aiq-portable\data\weixin_context.json`（`weixin_channel.py:104-129`）；
3. 验证：
```powershell
Test-Path 'E:\aiq-portable\data\weixin_context.json'      # 期望 True
Get-Content 'E:\aiq-portable\data\weixin_context.json' -Raw
# 期望 {"context_token": "...", "chat_id": "...", "updated_at": "..."}
# 若 token 已失效：管理员跑 & 'E:\aiq-portable\aiq.exe' login（扫码），再重复步骤 1
```
4. 确认通道恢复（**不要**用 `aiq push --yes` 发真实消息，除非用户同意）：观察下一个周期的 `push_log` 是否出现 `weixin/ok`。

### 6.9 停止标准步骤（分模式，别用错）

**方案 A（exe）停止**：
```powershell
& 'E:\aiq-portable\kill_guards.ps1'      # 等价于 stop_all.cmd
# 它做：写 .aiq_stopped → 杀 watchdog/check_* → 注销 Guard2/CheckSystem/Watchdog
#      → Disable FetchRetry/night_tune → 杀 aiq/aiq-dashboard/streamlit → 删 scheduler.pid
```

**方案 B（venv）停止 —— kill_guards 不够，必须补两刀**：
```powershell
& 'E:\aiq-portable\kill_guards.ps1'
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'aiq\.cli' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Remove-Item 'E:\aiq-portable\data\scheduler.pid','E:\aiq-portable\data\cycle.lock' -Force -ErrorAction SilentlyContinue
```

**暂停（不停止进程）**：面板控制台按钮 / `aiq.exe pause` / `menu.ps1` 选 8 —— 三处都会同时写 `app_state.paused=1` 和 `data\.aiq_paused`（`auto.py:33-44`），巡检据此静默。

### 6.10 恢复后建议清理项（一次做完）

```powershell
# 删除 4 个遗留调试/无害任务（它们指向已删除的 C:\...\Temp\opencode\*.py 或一次性脚本）
foreach ($t in 'AIQ_DebugRun','AIQ_DebugRun2','AIQ_ProbeTest','AIQ_FirstCheck','AIQ_HealCheck') {
    Unregister-ScheduledTask -TaskName $t -Confirm:$false -ErrorAction SilentlyContinue
}
# 保留：AIQ_Watchdog（守护）、AIQ_BackupDb（周日 21:00 备份，实测正常：3 份 2.6GB）、AIQ_BootVerify（开机自检）
```

---

## 7. 面向「科创板 / 普通 A 股 双轨拆分」的改造建议

### 7.1 现状约束（为什么现在拆不了）

| 约束 | 证据 |
|---|---|
| 股票池是**一条** boards 列表，没有轨的概念 | `config.yaml:12` `boards: ["688","689","300","301","600","601","603","605","000","001","002","003"]` |
| 科创板只有"占比上限"这一个弱约束 | `config.yaml:122` `max_star_frac: 0.3` |
| 全局只有**一个** `top_k_recommend` / `max_positions` / `position_frac` | `config.yaml:97-129` |
| 模拟盘账户**物理上只有一个**：`paper_position` 主键是 `symbol`，`paper_equity` 主键是 `ts`，都没有 `account_id`；15+ 处硬编码 `paper_account WHERE id=1` | `sqlite_store.py:82-97`；`account.py:32,112,146`；`report.py:83`；`dashboard/app.py:426,1210` |
| 推送只有一条通道、一个标题、一份去重键 | `cycle.py:157-217` |
| `signal` 表**没有主键**（877k 行），加列容易、加轨要自己保证幂等 | `sqlite_store.py:62-68` |

### 7.2 数据层改造（最小可行）

```sql
-- 1) 轨道列（加列不破坏现有数据；signal 无主键，需回填）
ALTER TABLE signal        ADD COLUMN track TEXT DEFAULT 'main';   -- 'star' | 'main'
ALTER TABLE recommendation ADD COLUMN track TEXT DEFAULT 'main';
ALTER TABLE agent_verdict ADD COLUMN track TEXT DEFAULT 'main';
ALTER TABLE paper_trade   ADD COLUMN account_id INTEGER DEFAULT 1;
ALTER TABLE paper_equity  ADD COLUMN account_id INTEGER DEFAULT 1;

-- 2) 账户（paper_account 已有 PK id，可直接加第二行）
INSERT INTO paper_account(id, name, cash, market_value, total_asset, updated_at)
VALUES (2, '模拟盘-科创板', 500000, 0, 500000, datetime('now'));

-- 3) 持仓必须换主键（当前 PK=symbol，双账户无法共存）——SQLite 需重建表
CREATE TABLE paper_position_new(
  account_id INTEGER NOT NULL DEFAULT 1, symbol TEXT NOT NULL, qty INTEGER,
  available_qty INTEGER, avg_cost REAL, last_price REAL, realized_pnl REAL,
  buy_date TEXT, peak_price REAL, PRIMARY KEY(account_id, symbol));
INSERT INTO paper_position_new(account_id,symbol,qty,available_qty,avg_cost,last_price,
  realized_pnl,buy_date,peak_price)
  SELECT 1,symbol,qty,available_qty,avg_cost,last_price,realized_pnl,buy_date,peak_price
  FROM paper_position;
DROP TABLE paper_position;
ALTER TABLE paper_position_new RENAME TO paper_position;

-- 4) 补索引（顺便解决第 3 节的两处红灯）
CREATE INDEX IF NOT EXISTS idx_prediction_ts     ON prediction(ts);
CREATE INDEX IF NOT EXISTS idx_signal_ts         ON signal(ts);
CREATE INDEX IF NOT EXISTS idx_daily_valuation_td ON daily_valuation(trade_date);
CREATE INDEX IF NOT EXISTS idx_daily_bar_td      ON daily_bar(trade_date);
CREATE INDEX IF NOT EXISTS idx_agent_verdict_day ON agent_verdict(substr(ts,1,10));
CREATE INDEX IF NOT EXISTS idx_recommendation_ts ON recommendation(ts);
```

> 注：`_SCHEMA`（`sqlite_store.py:12-185`）里**没有**生产库实际存在的 `idx_signal_cycle`/`idx_signal_sym_cycle`/`idx_news_pubtime`/`idx_agent_verdict_ts`/`idx_prediction_model_date` 等索引——这些是 `migrate_schema.py` 补的。新建库会缺索引，**建议把索引定义合并进 `_SCHEMA`**。

### 7.3 配置层：一个 `tracks` 段替代散落的单轨参数

```yaml
# 新增（与现有 signals/risk_rules 并存；单轨模式下 tracks 只有一项）
tracks:
  star:
    boards: ["688", "689"]
    label: "科创板"
    signals:
      top_k_recommend: 3
      position_frac: 0.08          # 科创板 200 股一手 + 波动大，单只仓位更高
      max_buys_low_breadth: 1
    risk_rules:
      max_positions: 4
      max_industry_frac: 0.35      # 科创板行业集中度高，放宽单行业
    paper:
      account_id: 2
      initial_capital: 500000.0
    push:
      max_daily_pushes: 3          # 与 main 轨独立计数
      min_new_signals_to_push: 1
  main:
    boards: ["300", "301", "600", "601", "603", "605", "000", "001", "002", "003"]
    label: "普通A股"
    signals: { top_k_recommend: 5, position_frac: 0.05, max_buys_low_breadth: 3 }
    risk_rules: { max_positions: 8, max_industry_frac: 0.25 }
    paper: { account_id: 1, initial_capital: 500000.0 }
    push: { max_daily_pushes: 5, min_new_signals_to_push: 1 }
```

### 7.4 推送如何区分两轨

1. **标题带轨**：`AI量化信号[科创板] 10-22 10:05` / `AI量化信号[主板] ...`。`report.build_signal_text` 增加 `track` 参数，科创板的行加 `🅺` 前缀。
2. **去重键加轨**：`cycle.py:168-173` 的 `(symbol, action)` 集合天然分轨（代码段不同），但 `max_daily_pushes` 计数必须按轨：在 `push_log` 增加 `track` 列（`insert_push_log(..., track=...)`），`push_count_since` 加 `AND track=?`。
3. **一条消息 vs 两条**：建议**两条独立消息**（不同轨节奏不同：科创板 20cm 波动、盘中异动更频繁）。若用户嫌吵，用 `tracks.*.push.mode` 单独控制（科创板 `only_on_signal`，主板 `summary_only`）。
4. **收盘总结分轨**：`close_summary` 里按 `tracks` 循环，各发一份"科创板/主板 收盘总结"（当前是一份全局报告，`jobs.py:77-97`）。
5. **异动告警分轨**：`alert.py:52` 标题加轨标签，并把 `alert_drop_pct` 按轨配置（科创板 5%、主板 3% 更合理）。

### 7.5 面板如何分页展示两轨

| 方案 | 做法 | 优点 | 代价 |
|---|---|---|---|
| A（推荐，改动最小） | 侧边栏 `st.radio("轨道", ["全部","科创板","主板"])`，作用到"实时信号/模拟盘/成本/运行日志"四页的 `WHERE track=?` | 一套页面，一处过滤 | 需要在 `cycle_signals`/`paper_*` 查询上加参数 |
| B | `st.tabs(["科创板","主板"])` 各一对页签（信号/模拟盘），共 4 个新页签 | 两轨并排对比 | 页签从 9 → 13，`test_dashboard_apptest.py` 必须同步改（当前已因页签数变化而失效，F-P1-13） |
| C | 顶部 KPI 直接双列：科创板总资产/今日盈亏 ｜ 主板总资产/今日盈亏 | 一眼看两轨 | 只解决概览，明细仍需 A/B |

具体建议：**KPI 用 C（双列）+ 明细页用 A（筛选器）**，并在"模拟盘"页的账户卡片上方标明 `account_id`（`paper_account` 已有 `name` 列，直接显示"模拟盘-科创板"）。

### 7.6 模拟盘账户如何分开

1. 上面 7.2 的 `paper_position PK(account_id, symbol)` 是**前置硬条件**（否则两轨共用持仓表，`max_positions` 会互相挤压——这正是 2026-09-26 之后长期 `recs=0` 的机制之一：8/8 满仓 + `enforce_portfolio_caps` 拦截所有新买入）。
2. `PaperAccount(store, cfg)` 需要接 `account_id`（当前 `account.py:32` 写死 `WHERE id=1`），并把 `paper_account`/`paper_equity`/`paper_trade` 的读写全部带 `account_id`。
3. `report.build_holdings_report`（`:77-84`）、`risk_rules`（`:423-431` 组合熔断峰值）、`dashboard` 的三处 `paper_account WHERE id=1`（`:426,1210`、`report.py:83`）都要改。
4. **数据迁移风险**：`paper_equity` 现有 214 行是单账户历史，迁移时统一标 `account_id=1`；`paper_trade` 162 行同理；迁移脚本必须先 `VACUUM INTO` 冷备（`ops/backup_db.ps1` 的 `sqlite3.backup` 思路可直接复用）。

### 7.7 双轨改造的落地顺序（建议）

1. **先补索引 + 修 F-P0-1/F-P0-2/F-P0-3**（半天）——不修这三条，任何双轨实验都在不可信的基础上跑；
2. 加 `track` 列 + 回填（1 小时，纯加列，不动主键）；
3. 配置里加 `tracks`，pipeline 按轨循环（`universe` 阶段已有 `boards` 过滤，按轨传不同 boards 即可，改动集中在 `UniverseStage`/`MlStage`/`AggregateStage`/`PaperStage`）；
4. `paper_position` 换主键（需要停机窗口，30 分钟内可完成）；
5. 推送分轨（改 3 个函数：`build_signal_text`、`close_summary`、`alert`）；
6. 面板分轨（KPI 双列 + 筛选器）；
7. 回测/回放按轨跑（`backtest.py` 的 `top_k` 与 `signals` 参数化后，两轨各出一份 walk-forward 结果）。

---

## 附录 A：本次审计的取证脚本（只读，位于 `E:\ai-quant\research\_audit_F\`）

| 脚本 | 作用 |
|---|---|
| `db_probe.py` | 表规模、索引清单、push_log/llm_cost_daily/cycle_log/agent_verdict 分布、模拟盘现状 |
| `perf_probe.py` | 面板 18 条关键 SQL 的实测耗时 + `EXPLAIN QUERY PLAN` |
| `log_scan.py` | `aiq.log`（39MB）24 类故障模式的计数与最近样本 |
| `gap_probe.py` | `check_data_gap.py` 的查询耗时（2.0~2.3s）+ 逐日推送渠道统计 |
| `rowid_probe.py` / `data_state.py` / `unknown_writer.py` | `daily_bar` 逐日行数与 rowid 形态、`source` 分布、10-xx 残片的成因取证 |

脚本全部以 `file:E:\aiq-portable\data\aiq.db?mode=ro` 只读打开，未写入生产库、未启动进程、未调用外网。
（注：`gap_probe.py` 首次运行期间发现外部 `aiq.cli fetch` 正在写库，此后所有数字均为该时刻快照。）

## 附录 B：本次审计对既有文档的更正

| 文档说法 | 实测结论 |
|---|---|
| HANDOFF 6.3「微信推送 TLS CA 错误：venv 直跑 requests 找不到 CA bundle」 | 当前故障**不是** CA：`_internal\certifi\cacert.pem` 存在，最后一条 CA 报错 2026-08-27；现在是 **context_token 缺失**（文件不存在）+ `RemoteDisconnected`。CA 只在 2026-08-27 之前的 onefile 构建里缺过 |
| HANDOFF 2.2「微信轮询线程（当前 TLS CA 报错循环，无害但刷日志）」 | 已确认刷日志量级：`微信长轮询异常` 24,061 条、`微信长轮询网络异常` 3,853 条（aiq.log 39MB 的主因） |
| ADDENDUM 4「微信推送：context_token 过期（errcode=-14 循环），需用户扫码重新激活」 | 方向正确，但**扫码不够**：`login()` 之后仍须用户在微信里发一条消息（`weixin_login.py:153-154` 自己也这么提示） |
| ADDENDUM #10.4「分钟型任务全面废弃 → 常驻 watchdog」 | `register_guard_tasks.ps1:47-48` 又把 `AIQ_Guard2`(1min)/`AIQ_CheckSystem`(30min) 装回来了，与 watchdog 三套并存 |
| README「LLM 预算熔断：超出后周期自动降级纯 ML」「成本分级：深度池+浅层池（省钱）」 | 预算→纯 ML 跳跃（无"浅层"中间态）；浅层/深度分级是**按股票**的成本分层，不是预算降级 |
| `使用说明书` / `aiq-portable\README.md`「数据目录 D:\ai-quant-data」「RL 仓位建议」「APScheduler」 | 生产数据在 `E:\aiq-portable\data`；`rl.enabled=false`；调度器是自研 `SimpleScheduler` |
