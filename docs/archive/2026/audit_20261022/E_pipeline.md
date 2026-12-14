# E 审计报告：编排层（pipeline / scheduler / cli / config）

> 审计对象：`E:\ai-quant`（git `main`，基线 `8b76f4f`，2026-10-22 快照）
> 生产参照：`E:\aiq-portable`（config/data 只读；**未启停任何进程与计划任务**）
> 审计方式：逐行通读 `aiq/pipeline/**`、`aiq/scheduler/**`、`aiq/cli.py`、`aiq/config.py`、`aiq/config_schema.py`、`aiq.spec`、`scripts/{nightly_pipeline,smoke_test,portable_check,evaluate_overnight}.py`、13 个指定测试；并用三个临时脚本（`research/_audit_E/`）把 config.yaml 的 126 个叶子键双向映射到代码；生产库/生产日志只读取证。
> 行号均以基线 `8b76f4f` 为准。

---

## 0. 一页结论（TL;DR）

1. **编排骨架本身是好的**：11 个 Stage 的边界、`fatal` 语义、`run_stages` 的"致命即停/非致命降级"、`build_decision_chain` 实盘/回放共用——这几件事确实做到了，`test_stage_fatal.py` 也锁住了语义。屎不在骨架，在**骨架的接缝**。
2. **P0-1 内存峰值点没修完**：2026-09 的两轮 OOM 修的是 `bars_bulk_map`（600 天窗口）和分块构建，但 `FeatureStage` 每个 30 分钟周期仍在**全历史**拉两张表——`daily_valuation`（生产 **6,560,728 行**，`load_valuation_many` 无窗口）和 `daily_valuation` 的 pb 全见行（`_build_ind_state`）。生产库 2.74GB 里这两张表占绝对大头。这与"9-30 13:01 股票池写完、13:02:33 打完 asof 回退日志后再无任何日志、`cycle_progress.json` 永远停在 pct=8/running"的现象完全吻合。
3. **P0-2 周期锁无超时/无心跳**：`cycle.lock` 只做"PID 还活着吗"，一个活着但卡死的 cycle 会让之后**所有**周期秒退，且没有任何告警。HANDOFF 里写的坑**依然在**，生产上刚发生过一次（`data/cycle.lock`=40972、`cycle_progress` running、`data/.aiq_stopped` 在 12 分钟后才由人工写入）。
4. **P0-3 调度器子进程双 DEVNULL + 无配置锚定**：`simple.py:161-162` 的 `stdout/stderr=DEVNULL` 让 cycle 的崩溃彻底静默；同时子进程只继承环境变量，代码里**没有** `AIQ_CONFIG`/`AIQ_ENV` 的注入或校验，ADDENDUM §1 的"配置错位写错库"根因在代码层仍是敞开的。
5. **配置消费矩阵（第 3 节，本次最有用交付物）**：126 个 yaml 叶子键里，**11 个完全没人读（死配置）**、**3 个只实现一半**（`push.mode` 只认 `only_on_signal`、`universe.include_main_board` 是冗余开关、`universe.top_n_candidates` 名不符实），其余真生效（其中 12 个 `ml.lgb_params.*` 是经 `**kwargs` 透传生效）；另有 **9 个 schema-only 死键**和 **5 个幽灵键**（代码 `.get()` 读了、但 yaml 与 schema 都没有 → **写进 yaml 也会被 pydantic 丢掉，永远配不了**）；**约 40 个键 schema 有默认值、yaml 没写**，其中 `ml.label_h`、`ml.use_ranker`、`ml.monotone_caps`、`ml.calibrate_prob`、`llm.agent_chain_enabled`、`rl.enabled`、`risk_rules.trend_filter_loose` 这 7 个的默认值与生产意图**相反**，删掉一行 yaml 就会静默改变行为。`signals` 段那 8 行空白不是"空 key"，是**被手工删掉的键留下的空格**（`yaml` 忽略之），且注释被合并错位（`max_buys_low_breadth` 那行把 `sell_buy_cooldown_hours` 的注释吞了），属于配置考古学证据：**这个文件被反复手改过，而 schema 默认值在无声接管**。
6. 另有 **23 条 P1/P2**（`MlStage` 未声明 fatal、`push.mode` 的 always/summary_only 是死开关、`backtest.fill_on` 根本不存在、`min_auc/min_best_iteration` 质量控制门是注释而非代码、watchdog 的 `execv` 在 exe 形态下会自杀、回放把 sell 当 buy 候选、`replay` 进度写错文件、`retrain_check` 把训练塞进常驻进程……）。详见第 4 节。
7. **双轨（科创板/主板）结论**：不要在编排层跑两次。特征/打分/LLM 三条重链路对两个板块是同一份计算；拆两次等于把已经 OOM 的峰值翻倍、把 8 分钟周期变成 16 分钟。正确形态是**一次跑完、在决策链处分池**（第 7 节给了配置面、模型面、锁与进度面的具体改法）。

---

## 1. 模块地图

### 1.1 文件清单与角色

| 文件 | 规模 | 角色 | 谁调用 |
|---|---|---|---|
| `aiq/pipeline/cycle.py` | 217 行 | 周期薄壳：校验→锁→`run_stages`→`cycle_log`；另含 `_maybe_push`（历史遗留） | `aiq.cli cycle`、`scheduler.jobs`（APScheduler 死路径） |
| `aiq/pipeline/stages/__init__.py` | 68 行 | `STAGES` 顺序表 + `run_stages` 执行器 | `cycle.run_cycle`、`replay.replay_today_decision` |
| `aiq/pipeline/stages/_shared.py` | 69 行 | `CycleContext`（可变上下文）、`CycleFatal`、`Stage` 基类 | 全部 stage |
| `stages/validate.py` | 45 | 交易日/暂停/时段三连校验 | Stage #1 |
| `stages/snapshot.py` | 58 | 全市场快照（3 次重试 90s 超时）**fatal** | #2 |
| `stages/universe.py` | 51 | 股票池 + 持仓强制入池 **fatal** | #3 |
| `stages/features.py` | 165 | asof 判定 + 特征计算 + 行业动量/状态 **fatal** | #4 |
| `stages/ml.py` | 180 | regime 检测 → 选模型 → 集成打分 → 落 prediction | #5 |
| `stages/news.py` | 122 | LLM 候选池 + 新闻抓取 + 情绪打分 | #6 |
| `stages/agent.py` | 208 | 浅层裁定 + 5 角色深度链 + 裁定落库 | #7 |
| `stages/aggregate.py` | 200 | `build_decision_chain` + 风控/换仓/行业配额 + 落 signal/recommendation **fatal** | #8 |
| `stages/paper.py` | 145 | 组合熔断 + 模拟盘结算/成交（09:15-15:05 时段门） | #9 |
| `stages/alert.py` | 63 | 持仓跌幅告警（当日去重） | #10 |
| `stages/push.py` | 33 | 反向 import `cycle._maybe_push` | #11 |
| `aiq/pipeline/progress.py` | 63 | `{cycle,backtest,train}_progress.json` 原子写 + 跨进程锁 | cycle/train/backtest/replay |
| `aiq/pipeline/auto.py` | 195 | 暂停标记、IC 漂移自训练判定、周期时刻生成 | validate、scheduler、cli |
| `aiq/pipeline/backtest.py` | 185 | 离线回测（walk-forward 模型回放） | `cli backtest` |
| `aiq/pipeline/bt_data.py` | 83 | 回测/回放共享数据+特征准备 | backtest、replay |
| `aiq/pipeline/replay.py` | 332 | 全链路回放（两遍迭代）+ `replay_today_decision`（**无调用方**） | `cli replay` |
| `aiq/pipeline/train.py` | 531 | 训练（walk-forward CV → refit 全窗口 → 全量+bull+bear 三件套） | `cli train`、`jobs.retrain_check`、`run_full_retrain.py`、`nightly_pipeline.py` |
| `aiq/scheduler/simple.py` | 188 | **生产调度器**：20s 轮询 + 分钟匹配 + 线程作业 + 看门狗 + 子进程 spawn | `cli run` |
| `aiq/scheduler/specs.py` | 38 | 作业清单唯一事实来源（双调度器共享） | simple / jobs |
| `aiq/scheduler/jobs.py` | 292 | APScheduler 版（**生产不用**）+ `close_summary/daily_update/retrain_check/valuation_backfill` | `cli run` 只借了函数，没借 `build_scheduler` |
| `aiq/scheduler/manager.py` | 115 | 面板用：启停调度器、pid 文件、日志 tail | dashboard |
| `aiq/cli.py` | 386 | 17 个子命令 | 人 / 调度器子进程 / 面板 |
| `aiq/config.py` | 132 | yaml+env 加载、mtime 缓存、schema 合并校验 | 全项目 |
| `aiq/config_schema.py` | 333 | pydantic 模型 + 未知键警告（1 层）+ 默认值 | config.py |
| `aiq.spec` | 44 | PyInstaller onedir 规格（EXCLUDES 含 pyarrow） | `build_portable.py` |

### 1.2 进程/线程拓扑（生产形态）

```
aiq.exe run  ── cmd_run (cli.py:75)
  ├─ scheduler.pid 单例（cli.py:85-99，OpenProcess 判活，无进程名校验）
  ├─ weixin-poll 线程（cli.py:107，TLS/context_token 报错循环）
  ├─ SimpleScheduler.run_forever 主线程（simple.py:104）
  │   ├─ _tick 每 20s：按分钟精确匹配 12 个 job（simple.py:75）
  │   ├─ 每个 job 一个 daemon 线程（simple.py:91）
  │   │   ├─ intraday_*  → Popen(aiq.exe cycle --force)  ← DEVNULL/DEVNULL
  │   │   ├─ daily_update → Popen(aiq.exe fetch)         ← DEVNULL/DEVNULL
  │   │   ├─ close_summary / retrain_check / valuation_backfill → 进程内直接跑
  │   └─ scheduler_watchdog 线程：60s 检查 `_last_tick`，停滞 >10min → os.execv
  └─ cycle 子进程：run_cycle → ValidateStage → cycle.lock → 10 个 stage → cycle_log
```

### 1.3 生产现场快照（只读取证，2026-10-22 23:30）

| 事实 | 证据 |
|---|---|
| 系统自 2026-09-30 13:12 起处于停止态 | `E:\aiq-portable\data\.aiq_stopped` = `stopped 2026-09-30 13:12:55`；`aiq.db` mtime 09-30 13:01；`aiq.log` 最后一行 09-30 13:06:43 |
| 最后一个周期卡死在特征阶段 | `data\cycle_progress.json`：`phase=股票池, pct=8, status=running, pid=40972, ts=2026-09-30 13:01:08`；`data\cycle.lock`=40972（进程早死，文件留着）；日志 13:02:33 打完 `asof 回退到数据末日` 后同周期再无一行 |
| 调度器与 cycle 同时"哑掉" | 13:06:43 后 `aiq.log`/`scheduler_console.log` 双断流；主循环没停（微信轮询仍在打），看门狗没动作 —— 复现 ADDENDUM 问题 12 |
| 已部署 exe 比源码旧 | `aiq.exe` mtime 2026-09-16 13:30；源码基线 2026-10-22（含 09-21 守卫脚本、09-24 之后的修复）。**当前 exe 不含基线里的任何 09-16 之后改动** |
| 模型三件套 | `lgb_20260910_202625`(+`_bull`/`_bear`)，`status=active`，`train_end_date` 分别 2026-08-11/08-10/07-22 |
| 库规模（OOM 分母） | `daily_bar` 7,678,290；`daily_valuation` **6,560,728**；`fund_flow_daily` 6,214,338；`signal` 877,300；`prediction` 212,369；`instrument` 5,533；`cycle_log` 296 |
| 遗留锁 | `train.lock`=31340（9-27 20:00 训练残留，PID 已死）；`cycle.lock`=40972 |

---

## 2. 阶段依赖图与失败行为

### 2.1 依赖图（实线=顺序执行，箭头标注传递的上下文）

```mermaid
flowchart TD
  V["1 校验 validate<br/>fatal=false"] -->|skip| SKIP["返回 skipped<br/>不落 cycle_log"]
  V --> SNAP["2 行情 snapshot<br/>fatal=True"]
  SNAP -->|ctx.snapshot| UNI["3 股票池 universe<br/>fatal=True"]
  UNI -->|ctx.universe / n_universe| FEAT["4 特征 features<br/>fatal=True"]
  FEAT -->|ctx.features / ctx.view / ctx.asof*| ML["5 ML 推理 ml<br/>fatal=False（显式抛 CycleFatal）"]
  ML -->|ctx.predictions / model_version / top_ensured* / regime| NEWS["6 新闻情绪 news<br/>fatal=false（内部全捕获）"]
  NEWS -->|ctx.news_scores / holdings / llm_pool* / llm_client| AGENT["7 智能体裁定 agent<br/>fatal=false（无总 try）"]
  AGENT -->|ctx.agent_verdicts| AGG["8 聚合 aggregate<br/>fatal=True"]
  AGG -->|ctx.recs / active_recs / n_recs| PAPER["9 模拟盘 paper<br/>fatal=false（内部全捕获）"]
  PAPER --> ALERT["10 告警 alert<br/>fatal=false"]
  ALERT --> PUSH["11 推送 push<br/>fatal=false"]
```

\* `ctx.asof`、`ctx.top_ensured`、`ctx.llm_pool` 是**运行期动态挂上去的属性**，`CycleContext` dataclass 里没有声明（见 P2-3）。

### 2.2 每阶段 输入 / 输出 / 失败行为

| # | Stage | 关键输入 | 输出（写回 ctx） | `fatal` | 失败时实际行为 | 下游后果 |
|---|---|---|---|---|---|---|
| 1 | 校验 | `now`、`calendar.is_trade_date`、`app_state.paused`、`resolve_intraday_times` | `ctx.skip` ∈ {skip_non_trading, paused, skip_off_schedule} | false | 不抛异常；写 progress `status=skipped` | 直接 return，**不写 `cycle_log`**，调度器与面板看不到这次跳过（只有 progress 文件被覆盖） |
| 2 | 行情 | `provider.spot_snapshot`（90s 线程超时 × 3 次，间隔 5s） | `snapshot`、`upsert_snapshot` | **true** | 三次空 → `CycleFatal("快照为空")` | 周期 error，`cycle_log.status=error`，后续全不执行 |
| 3 | 股票池 | snapshot、`universe.*` 配置 | `universe`、`n_universe`，持仓强制并入 | **true** | 空池 → `CycleFatal`；持仓并池异常仅 warning | 同上 |
| 4 | 特征 | store（日线末日/行数判定）、`PointInTimeView`、估值/行业/情绪/市场状态 | `features`、`view`、`asof` | **true** | 空特征 → `CycleFatal`；估值加载失败仅 warning（估值列全 NaN） | 同上。**这是内存峰值点**（见第 6 节） |
| 5 | ML | `ctx.view`（regime）、`model_registry`、`ml.ensemble`/`auto_ensemble_k`/`ensemble_weighting` | `predictions`、`model_version`、`regime`、`top_ensured`、`save_prediction` | **false**（但 3 处显式 `CycleFatal`） | 无模型/无特征/predict 异常 → `CycleFatal`；**其它任何异常（DB、集成成员解析 `sqlite3` 错误等）走 `run_stages` 的非致命分支 → 继续跑** | ⚠️ 若异常发生在 `ctx.predictions` 赋值前：predictions 为空 → 新闻池空、聚合 recs 空、`apply_risk_rules` **只遍历 recs**（`risk_rules.py:92`）→ **持仓止损/止盈整体失明**，而周期仍报 `ok`、`recs=0` |
| 6 | 新闻情绪 | `llm.*`、预算、provider.news、`news_sentiment` 缓存 | `news_scores`、`llm_client`、`holdings`、`llm_pool`、`llm_available`、`llm_degraded_reason` | false | 整体 try/except → 降级纯 ML（`llm_available=False`） | 聚合层无新闻分量，`decision` 的利空硬过滤失效；日志有 `llm_degraded_reason` |
| 7 | 智能体裁定 | `ctx.llm_client`、`ctx.llm_pool`、`agent_verdict` 当日缓存、`llm.deep_dive_top_n` | `agent_verdicts`、`upsert_agent_verdicts` | false | **没有总 try**：深度池循环里任何异常（`view.bars`、`_fmt_ctx`、`ex.submit`）会打断整段 → `agent_verdicts` 保持 `{}` | 聚合层只剩 ML 排名 + 新闻，无 LLM 确认/否决；**`run_stages` 只记 warning**，周期状态仍 ok |
| 8 | 聚合 | predictions/features/news/verdicts/holdings + `signals.*`、`risk_rules.*` | `recs`、`active_recs`、`n_recs`、`regime`、落 `signal`/`recommendation` | **true** | `build_decision_chain` 抛错 → 周期 error | 无推荐、无推送；模拟盘仍不成交 |
| 9 | 模拟盘 | `active_recs`、snapshot、时段 | 成交/持仓/权益；熔断时改写 `active_recs` | false | 内部 try/except → 只 warning | 推荐已落库但未成交，权益不更新 → 次日开盘语义与实际脱节 |
| 10 | 告警 | snapshot、`ctx.holdings`、`push.alert_drop_pct`、`alert_log` | 微信/邮件 + `alert_log` | false | 内部 try/except | 静默 |
| 11 | 推送 | `active_recs`、`push.*`、`push_log` | `pushed_flag=1`、webhook 留痕 | false | 内部 try/except；`_maybe_push` 内部还有两层 try | 静默（但会写 `push_log` 的 error 行） |

### 2.3 "skipped 状态下下游会怎样" —— 三种 skip 的完整链条

1. **`skip_non_trading` / `paused` / `skip_off_schedule`（Stage#1）**：`run_cycle` 在 `ctx.skip` 非空时**立刻 return**，不进入锁、不进入其它 stage、不写 `cycle_log`。下游不受影响（因为没有任何下游）。
2. **`skip_overlap`（锁失败）**：写一条 progress `status=skipped`，返回 `{"status":"skip_overlap"}`。**不写 `cycle_log`** → 生产上从库里无法统计"有多少周期因重叠被丢"（`cycle_log` 296 行全是真跑或 error 的）。HANDOFF 说的"新 cycle 全部秒退"就是这个分支，且没有任何计数器/告警。
3. **无"阶段级 skip"**：11 个 stage 里没有任何一个会把 ctx 置成 skip 后继续；`run_stages` 里的 `if ctx.skip: break` 实际只有 Stage#1 用过（`STAGES[1:]` 传进去时它已经不在了）。因此**"ML 失败但聚合照跑"只会以"异常+降级"形式发生，不会以 skipped 形式发生**；而它一旦发生，聚合用的是**空的** predictions（不是旧分数），结果就是"周期 ok、0 推荐、持仓风控失明"——比直接失败更危险。
   - 注：`prediction` 表里确实有历史分数（212,369 行），但**代码从不读回旧分数**充当本次打分，这一点是安全的。

### 2.4 阶段顺序的一处结构风险

`stages/__init__.py:35-47` 的 `STAGES` 是模块级单例列表，`cycle.py:125` 用 `STAGES[1:]` 跳过校验。这意味着：
- 任何人往 `STAGES` 头部插入新 stage，`STAGES[1:]` 就会把它悄悄漏掉（双轨改造时最容易踩）；
- `replay.replay_today_decision`（replay.py:323-324）自己拼了一个 6 元素子列表，与 `STAGES` 无引用关系 → 未来加 stage 必须手改两处（目前它连调用方都没有，见 P2-6）。

---

## 3. 配置键消费方矩阵（完整交付物）

### 3.0 方法与图例

- 用 `research/_audit_E/key_matrix.py` 把 `config.yaml` 展开成 **126 个叶子键**，逐键在 `aiq/ + scripts/ + dashboard/ + tests/` 里做上下文感知 grep；再用 `reverse_matrix.py` / `ghost_keys.py` 反向抽取代码侧访问点；最后**逐个人工核验**（启发式会漏掉 `_sig.get("x")` 这类经中间变量的访问，也会把 `kwargs` 透传误判为未读）。
- 图例：✅ 真生效 ｜ ⚙️ 间接生效（经 dict 透传/被别处包一层）｜ ⚠️ 读了但语义与注释不符 / 只实现一半 ｜ 💀 无人读（死配置）｜ 🧪 仅测试引用 ｜ 👻 幽灵键（代码读了，yaml+schema 都没有 → **写进 yaml 也会被 pydantic 丢弃，永远配不了**）｜ 🅢 schema 有默认值、yaml 没写（靠合并兜底）
- `值` 列取**开发库** `E:\ai-quant\config\config.yaml`；生产库 `E:\aiq-portable\config\config.yaml` 只有 `paths.data_dir` 不同（`E:/aiq-portable/data`），并**缺少 `ml.drop_features` 与 `ml.tree_count_selection` 两个键**（走 schema 默认值，恰好同值——但这是两份 config 漂移的直接证据）。

### 3.1 paths（2）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `paths.data_dir` | `D:/ai-quant-data`（生产 `E:/aiq-portable/data`） | `config.py:113-115`（相对路径解析）、`cycle.py:29`、`train.py:371`、`backtest.py:53`、`replay.py:211`、`cli.py` 全部 cmd、`progress.py:22`、`task_lock.py:42/58`、`calendar.py:25`、`jobs.py:27` | ✅ 全项目唯一根；**但没有任何启动日志打印它**（见 P1-2） |
| `paths.db_file` | `aiq.db` | 同上的 `SqliteStore(...)` 构造点（cycle/backtest/train/replay/cli×8/jobs） | ✅ |

### 3.2 universe（7）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `universe.boards` | 12 个前缀 | `data/universe.py:10,24-25` | ✅ |
| `universe.include_main_board` | false | `universe.py:11`（`if include_main: prefixes += 主板前缀`） | ⚠️ 冗余开关：`boards` 已含 000/001/002/003，注释也承认"已全量覆盖"；关掉它**没有任何效果**，容易被误读为"排除主板" |
| `universe.exclude_st` | true | `universe.py:12,28` | ✅ |
| `universe.min_market_cap` | 2e9 | `universe.py:13,37` | ✅ |
| `universe.min_price` | 5.0 | `universe.py:14,34` | ✅ |
| `universe.max_price` | 500 | `universe.py:15,34` | ✅ |
| `universe.top_n_candidates` | 20 | `stages/news.py:48`（`cap = top_n + len(holdings)`，只截断 LLM 池） | ⚠️ 语义漂移：名字暗示"ML 初筛候选池"，实际只当**上限**用；`llm.analysis_top_n` 才是真正的池大小（两者不一致时以较小者生效） |

### 3.3 ml（41）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `ml.label_h` | 20 | `train.py:233,337`；`auto.py:153`；`backtest.py:80`；`replay.py:234`；`engine.py:201`；`readme` | ✅（**但 schema 默认 5**：删掉这行 → 标签/回测/调仓周期全变 5 日，无告警） |
| `ml.residual_neutral_size` | false | `train.py:256-281` | ✅ |
| `ml.label_industry_neutral` | **true** | `train.py:289-298`（按 (date,f_industry_code) 去均值 → 目标列换 `ret_fwd_ind_neutral`） | ✅（schema 默认 false → 删掉即静默回退非中性标签，这是 8-26 上线的主策略开关） |
| `ml.label_threshold` | 0.03 | `train.py:234`（透传 `make_labels`）；`ml/tuning.py:61` | ✅ |
| `ml.fit_labels` | binary_median | `train.py:376,406` → `lgb_model.train(fit_labels=…)` | ✅（schema 默认 `continuous` → 删掉即静默换目标形态） |
| `ml.drop_features` | `[]` | `train.py:246-250` | ✅（**生产方式缺失该键** → 走 schema 默认 `[]`，效果同值） |
| `ml.train_min_bars` | 1200 | `train.py:316`（`HAVING COUNT(*)>=train_min_bars`） | ✅（代码里 `.get` 默认值是 1500，与 schema 1200 不一致，第三个默认值来源） |
| `ml.train_years` | 5 | `train.py:123` | ✅ |
| `ml.retrain_weekly` | true | **无** | 💀 死键。重训完全由 `schedule.retrain_check` + `should_retrain()` 驱动 |
| `ml.use_ranker` | false | `train.py:375,405`；`_walk_forward_metrics` 参数 | ✅（schema 默认 **True** → 删掉这行会静默切成 LambdaRank，需要 groups，训练形态全变） |
| `ml.ic_retrain_threshold` | 0.02 | `auto.py:167` | ✅ |
| `ml.min_auc` | 0.45 | **无** | 💀 死键。yaml 注释写"质量门 AUC 放宽"，但全项目只有 `config_schema.py:67` 提到它；**模型注册的实际门槛只有 `lgb_model.py:489` 的 `degenerate`（n_distinct/std/IC≤0）** |
| `ml.min_best_iteration` | 1 | **无** | 💀 死键。注释写"树数门槛"，实际 `lgb_model.py:427-429` 明确记录"min_best fallback 已移除" |
| `ml.min_bars` | 100 | **生产代码无**；仅 `tests/test_train_refit.py:71` | 💀/🧪 死配置。实际门槛是硬编码：`train.py:32` `<100` 丢弃、`bt_data.py:38` `min_bars=65`、`technical.py` 的 `MIN_BARS=65` |
| `ml.history_min_bars` | 800 | **生产代码无**；仅测试 | 💀/🧪 同上（README 说"RL 池/回放/评估统一"，代码里找不到） |
| `ml.feature_workers` | 0 | `train.py:186` → `compute_features_cached(workers=_fw or None)` | ✅（0 → 串行；见第 6 节） |
| `ml.cv_folds` | 4 | `train.py:384` | ✅ |
| `ml.tree_count_selection` | walk_forward_median | `train.py:395-396,476` | ✅（**生产方式缺该键** → schema 默认同为 `walk_forward_median`） |
| `ml.n_seeds` | 3 | `train.py:457` | ✅ |
| `ml.sample_decay_halflife_days` | 365 | `train.py:458` | ✅ |
| `ml.refit_full` | true | `train.py:451` | ✅（schema 默认 true） |
| `ml.auto_ensemble_k` | 3 | `stages/ml.py:88-100`（取最近 K 个同 regime 模型 rank 平均） | ✅ |
| `ml.monotone_caps` | false | `train.py:460` → `lgb_model` 单调约束 | ✅（schema 默认 **True**） |
| `ml.calibrate_prob` | false | `train.py:459` → isotonic 校准 | ✅（schema 默认 **True**） |
| `ml.engine` | lightgbm | `train.py:387,461` → `lgb_model.train(engine=...)` | ✅（schema 默认 `auto`，`auto` 实际=lightgbm） |
| `ml.ensemble` | `[]` | `stages/ml.py:84` | ✅（空=走 auto_ensemble_k） |
| `ml.tune.enabled` | false | `train.py:352` | ✅ |
| `ml.tune.n_trials` | 40 | `train.py:360` | ✅（**仅当 enabled**；实际有 4 个默认值：yaml 40 / schema 20 / 代码 20 / `train.py:359` 的 n_estimators 继承） |
| `ml.lgb_params.n_estimators` | 3000 | `lgb_model.py:238`（pop 后作为 `n_estimators=`） | ⚙️ 生效 |
| `ml.lgb_params.learning_rate` | 0.02 | `lgb_model.py:374-388`：params 剩余键 `**` 直接透传 `LGBMRegressor(**lgb_params)` | ⚙️ 生效（**透传**，改成错拼键会抛 TypeError——唯一会 fail-fast 的配置段） |
| `ml.lgb_params.max_depth` | 6 | 同上（LightGBM 原生参数）；另 `lgb_model.py:133` 用于 XGB 映射 | ⚙️ 生效 |
| `ml.lgb_params.num_leaves` | 63 | 同上 + `lgb_model.py:129` | ⚙️ 生效 |
| `ml.lgb_params.min_child_samples` | 100 | 同上 | ⚙️ |
| `ml.lgb_params.feature_fraction` | 0.8 | 同上 | ⚙️ |
| `ml.lgb_params.bagging_fraction` | 0.8 | 同上 | ⚙️ |
| `ml.lgb_params.bagging_freq` | 1 | 同上 + `lgb_model.py:142` | ⚙️ |
| `ml.lgb_params.lambda_l1` | 10.0 | 同上 | ⚙️ |
| `ml.lgb_params.lambda_l2` | 10.0 | 同上 | ⚙️ |
| `ml.lgb_params.early_stopping_rounds` | 300 | `lgb_model.py:239`（pop → 早停参数） | ⚙️ 生效 |
| `ml.lgb_params.n_jobs` | 8 | 同上（LightGBM 原生参数，透传） | ⚙️ 生效（注意：exe 里 8 线程也是主要 CPU 争用源） |
| `ml.lgb_params.seed` | 42 | `lgb_model.py:240`（pop 作 base_seed，逐 seed 覆盖） | ⚙️ 生效 |

### 3.4 llm（14）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `llm.agent_chain_enabled` | true | `stages/agent.py:44` | ✅（schema 默认 **False** → 删掉即静默关闭 5 角色链，只剩浅层裁定） |
| `llm.enabled` | true | `stages/news.py:53` | ✅ |
| `llm.base_url` | deepseek | `stages/news.py:64` → `DeepSeekClient` | ✅ |
| `llm.model` | deepseek-v4-flash | 同上 | ✅ |
| `llm.thinking_mode` | true | `news.py:65` | ✅ |
| `llm.timeout_s` | 60 | `news.py:66` | ✅ |
| `llm.max_retries` | 3 | `news.py:67` | ✅ |
| `llm.json_mode` | true | **无**（`deepseek_client.chat(json_mode=…)` 是逐调用参数，默认 False；`complete_json` 内部自己传 True） | 💀 死键 |
| `llm.tokens_per_cjk_char` | 0.6 | **无** | 💀 死键（成本估算按真实 token 计数，不再靠字符数估算） |
| `llm.analysis_top_n` | 20 | `stages/news.py:42` | ✅ |
| `llm.deep_dive_top_n` | 5 | `stages/ml.py:173`（top_ensured 长度）、`agent.py:67-78`（深度池） | ✅ |
| `llm.analyze_holdings` | true | **无** | 💀 死键。持仓恒被并入池（`news.py:47`）+ 恒强制重裁（`agent.py:68`），开关无效 |
| `llm.agent_concurrency` | 4 | `news.py:72`、`agent.py:51` | ✅ |
| `llm.daily_budget_rmb` | 20.0 | `llm/cost.py:83`（`over_budget`）← `news.py:58` 熔断 | ✅ |

### 3.5 rl（1）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `rl.enabled` | false | **编排层无消费方**；`rl/*` 模块自身使用 | 💀（对周期而言）。`config_schema.RlConfig.enabled` 默认 **True**，但 `aggregate.py:111-112` 已把 RL 层整段删除，所以该键对生产行为零影响，容易被误读为"打开就有 RL 仓位建议" |

### 3.6 signals（20）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `signals.position_frac` | 0.05 | `signals/regime.py:65` → `regime_params` → `sizing.effective_sizing` → `aggregate.py:144` | ✅ |
| `signals.max_frac` | 0.15 | `regime.py:66` → 同上 | ✅ |
| `signals.regime.bull.*`（3 键） | 0.08 / 10 / 0.15 | `decision.py:71`（`regime_params` 用 `.get(regime,{})` 覆盖） | ✅ |
| `signals.regime.bear.*`（3 键） | 0.03 / 6 / 0.08 | 同上 | ✅ |
| `signals.regime.neutral: {}` | 空 | 空 dict → 全部回退基础值 | ⚠️ 合法但无提示：中性档实际用 `position_frac 0.05 / max_positions risk_rules.max_positions=8` |
| `signals.sell_buy_cooldown_hours` | 24 | `decision.py:228` | ✅ |
| `signals.max_buys_low_breadth` | 3 | `decision.py:372` | ✅ |
| `signals.trend_filter` | true | `decision.py:264` | ✅ |
| `signals.momentum_blend_weight` | 0.0 | `decision.py:185` | ✅（bull 档） |
| `signals.bear_momentum_blend_weight` | 0.0 | `decision.py:187` | ✅ |
| `signals.bear_empty_gate` | false | `decision.py:337` | ✅ |
| `signals.top_k_recommend` | 5 | `decision.py:214,218`；`aggregate.py:95,105,110`；`replay.py:259`；`scan.py:58` | ✅ |
| `signals.neutral_momentum_blend_weight` | 0.0 | `decision.py:189` | ✅ |
| `signals.max_star_frac` | 0.3 | `decision.py:358` | ✅（科创板占比上限——当前**唯一**的显式双轨机制，见第 7 节） |
| `signals.bear_width_halving` | true | `signals/sizing.py:24` | ✅ |
| `signals.rebalance_every_days` | 0 | `aggregate.py:89-92`（0 → 取 `ml.label_h`） | ✅ |
| `signals.max_drop` | 0 | `aggregate.py:96`（→ `holdings_rebalance_sell(max_drop=)`） | ✅ |
| **（schema 默认、yaml 未写）** `signals.buy_threshold` `sell_threshold` `sell_ml_threshold` `sell_ml_raw_threshold` `raw_threshold_quantile` `dynamic_threshold` `news_clamp` `rl_mode` `buy_top_quantile` `sell_bottom_quantile` `max_per_industry_topk` `board_pool_normalize` `weak_extreme_drawdown` `holdings_rebalance`👻 | 默认值 | `buy_top_quantile`→`regime.py:69`✅；`max_per_industry_topk`→`aggregate.py:104`✅；`board_pool_normalize`→`decision.py:211`✅；`weak_extreme_drawdown`→`decision.py:247`✅；**其余 6 个（buy/sell_threshold、sell_ml_*、raw_threshold_quantile、dynamic_threshold、news_clamp、rl_mode）全项目无消费方**（`aggregator.py:94-96` 的注释亲口承认"从未被函数体使用"） | 🅢 + 💀 |

**特别说明（回答问题 4 的"注释自相矛盾"）**：
- `signals` 段第 94-99 行是 **6 行纯空白（含尾随空格）** + 第 102/109/115/116 行同类空白，**不是空 key**（YAML 忽略空行，无语法后果）。但它们是被删除键的墓碑：第 118 行 `max_buys_low_breadth: 3  # 低宽度…  # 卖出→买入冷却（同股 24h 内不反手买）` —— 后半个注释原本属于 `sell_buy_cooldown_hours`（现在孤零零在第 117 行）。`ml.ensemble: []` 那行的对齐也被这样破坏过。这类"注释搬家 + 键消失"说明**曾经有键被删掉且没人发现**，而 schema 默认值会无声接管（见 3.9）。
- `push.include_reasons` 的注释在 `report.py:190-211` 里根本没有对应分支（永远带 reasons）。

### 3.7 backtest（9）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `backtest.walk_forward` | true | `backtest.py:71` | ✅（false → 用当前最新模型打分，样本内） |
| `backtest.initial_capital` | 1e6 | `engine.py:90-92`（`BrokerConfig`）；`paper/account.py:24-28`（模拟盘也读 backtest 段！） | ✅ |
| `backtest.commission_rate` | 0.00025 | `engine.py:90-92`；`train.py:232`（标签成本率）；`paper/account.py:24` | ✅ |
| `backtest.min_commission` | 5.0 | `engine.py:90-92`；`paper/account.py:24` | ✅ |
| `backtest.stamp_tax_rate` | 0.0005 | 同上 + `train.py:232` | ✅ |
| `backtest.transfer_fee_rate` | 0.00001 | 同上 | ✅ |
| `backtest.slippage` | 0.001 | 同上 + `train.py:232` | ✅ |
| `backtest.fill_on` | next_open | **无**（`engine.py:90-92` 的 6 个键白名单里没有它；引擎恒 T+1 开盘成交） | 💀 死键 + ⚠️ 危险：schema 声明 `Literal["next_open","same_close"]`，用户改 `same_close` 会**静默无效** |
| `backtest.benchmark` | **"000300"**（字符串） | `engine` 调用处 `backtest.py:102`/`replay.py:263` 用 `bars_by_symbol.get(cfg["backtest"]["benchmark"])`；`bt_data.py:35-37`；`jobs.py:137` | ✅ 但 ⚠️ **yaml 写法可疑**：`benchmark: "000300"` 被引号包裹，而注释说明原本撞码的是 000688；`_load_bars` 用字符串键，OK |
| **（schema 默认、yaml 未写）** `rebalance_every` `max_drop` | 0 / 0 | `engine.py:198-202` | 🅢 ✅（0 → 取 `ml.label_h`） |

### 3.8 paper / push / schedule / risk_rules / logging（30）

| 键 | 值 | 消费方 | 判定 |
|---|---|---|---|
| `paper.initial_capital` | 1e6 | `paper/account.py:28`；`aggregate.py:135`（**用它算 target_qty，而不是当前权益**） | ✅ + ⚠️（见 P2-5） |
| `paper.account_name` | 模拟盘 | `paper/account.py:23` | ✅ |
| `push.mode` | only_on_signal | `cycle.py:160`：`if cfg["push"]["mode"] != "only_on_signal": return` | ⚠️ **只实现了 only_on_signal**：写 `always` / `summary_only` 会让周期**完全不推送**（不是"总是推"），且无任何日志 |
| `push.close_summary_time` | "15:05" | `specs.py:26-27`（生成 close_summary 作业时刻） | ✅ 但 ⚠️ 跨段耦合：收盘作业时间藏在 `push` 段，`schedule` 段里没有它；改 push 段会移动调度 |
| `push.max_daily_pushes` | 5 | `cycle.py:165`（`push_count_since`） | ✅（只约束 `_maybe_push`，不约束收盘总结/告警） |
| `push.min_new_signals_to_push` | 1 | `cycle.py:174` | ✅ |
| `push.include_reasons` | true | **无** | 💀 死键（`report.build_signal_text` 恒含 reasons，`report.py:211`） |
| `push.alert_drop_pct` | 3.0 | `stages/alert.py:28` | ✅ |
| `push.webhook_url` | "" | `notify/webhook.py:52` ← `cycle.py:206` | ✅（空=不推） |
| `schedule.timezone` | Asia/Shanghai | **只被 APScheduler 版 `jobs.py:262` 读**（生产 `SimpleScheduler` 不读，靠 `aiq.common.timezone.now()` 硬编码 Asia/Shanghai） | ⚠️ 对生产**无效**：改了不生效（同一时区所以无害，但属"读了但没用"） |
| `schedule.intraday_interval_minutes` | 30 | `auto.py:182` → `resolve_intraday_times` | ✅ 生成 `09:35 10:05 10:35 11:05 13:00 13:30 14:00 14:30`（8 个；AM 段到 11:30 截断、PM 段 13:00 起 14:35 截断） |
| `schedule.intraday_times` | `[]` | `auto.py:179`（非空优先） | ✅ |
| `schedule.daily_update` | "15:30" | `specs.py:28-29` | ✅ |
| `schedule.retrain_check` | "sun 20:00" | `specs.py:30-32`（解析在 `simple.parse_spec`；APScheduler 用 `jobs._parse_retrain_time`） | ✅ |
| `schedule.valuation_backfill` | "sun 22:30" | `specs.py:35-37` | ✅ |
| `schedule.snapshot_retention_days` | 5 | `jobs.py:198`（`prune_snapshots`，在 daily_update 里） | ✅ |
| `risk_rules.trend_filter_loose` | **true** | `decision.py:269-272` → `_adaptive_trend_filter(trend_loose=…)` | ✅（schema 默认 **False** → 删掉即恢复 MA20>MA60 双条件，B 方案回滚开关） |
| `risk_rules.enabled` | true | `aggregate.py:65`；`engine.py:125`；`portfolio/rules.py:87` | ✅ |
| `risk_rules.time_stop_days` | 30 | `portfolio/rules.py:32` | ✅ |
| `risk_rules.stop_loss_pct` | 0.08 | `portfolio/rules.py:33` | ✅ |
| `risk_rules.trailing_stop_pct` | 0.10 | `portfolio/rules.py:34`；`regime.py:68`；**`aggregate.py:59` 被 regime 档覆盖** | ✅（实盘用 regime 值：bull 0.15 / bear 0.08 / neutral 基础 0.10——即这行的 0.10 只在 neutral 生效） |
| `risk_rules.ma_stop_period` | 20 | `risk_rules.py:89` | ✅ |
| `risk_rules.event_sell_threshold` | -0.4 | `risk_rules.py` (exit_reasons) + `decision.py:279`（利空硬过滤） | ✅ |
| `risk_rules.max_industry_frac` | 0.25 | `risk_rules.py:234` | ✅ |
| `risk_rules.max_positions` | 8 | `risk_rules.py:235`；`regime.py:67`；**`aggregate.py:60` 被 regime 档覆盖**（bull 10 / bear 6） | ✅（同 trailing 的覆盖语义） |
| `risk_rules.circuit_breaker_drawdown` | 0.0（关） | `risk_rules.py:427` ← `paper.py:78` | ✅ |
| `risk_rules.sell_high_rsi` | false | `portfolio/rules.py:76` | ✅ |
| `risk_rules.sell_high_rsi_threshold` | 75 | `portfolio/rules.py:77` | ✅ |
| `risk_rules.sell_high_bias` | 0.0 | `portfolio/rules.py:80-82` | ✅ |
| `risk_rules.sell_high_mom` | false | `portfolio/rules.py:83` | ✅ |
| `logging.level` | INFO | `cli.py:32` | ✅（只在 CLI 入口生效；面板/测试另建 handler） |
| `logging.file` | logs/aiq.log | `cli.py:36`（拼在 `data_dir` 下） | ✅（生产=`E:/aiq-portable/data/logs/aiq.log`，GBK 历史遗留导致乱码） |

### 3.9 汇总：五类问题清单（**本次最需要用户看的**）

**(A) 完全没人读的键（死配置，改它 100% 无效果）——yaml 内 11 个 + schema-only 9 个**

| 键 | yaml 里的承诺 | 现实 |
|---|---|---|
| `ml.retrain_weekly` | 周度重训 | 由 `schedule.retrain_check` + `should_retrain` 决定 |
| `ml.min_auc` | "质量门 AUC 下限 0.45" | **不存在质量门**；只有 `degenerate`（`lgb_model.py:489`） |
| `ml.min_best_iteration` | "树数门槛" | 代码注释明写已移除（`lgb_model.py:427-429`） |
| `ml.min_bars` | "特征计算最少日线数 100" | 硬编码 `train.py:32`(100)/`bt_data.py:38`(65)/技术面 65 |
| `ml.history_min_bars` | "长历史门槛 800（RL/回放/评估统一）" | 生产代码零引用 |
| `llm.json_mode` | JSON 模式 | `chat(json_mode=)` 逐调用参数，恒由调用点决定 |
| `llm.tokens_per_cjk_char` | 中文 token 估算系数 | 成本按真实 usage 计费 |
| `llm.analyze_holdings` | 是否分析持仓 | 持仓恒并入且恒强制重裁 |
| `backtest.fill_on` | next_open / same_close | 引擎硬编码 T+1 开盘；`same_close` 无效 |
| `push.include_reasons` | 是否附理由 | `build_signal_text` 恒附 |
| `rl.enabled`（对编排层） | 打开 RL 仓位建议 | 编排层已删除 RL 环节 |
| `signals.buy_threshold` / `sell_threshold` / `sell_ml_threshold` / `sell_ml_raw_threshold` / `raw_threshold_quantile` / `dynamic_threshold` / `news_clamp` / `rl_mode` / `signals.ensure_top_k`（schema 有、yaml 无、代码无） | 一对阈值/权重旋钮 | `aggregator.py:94-96` 亲口承认"从未被函数体使用，属屎山残留" |

**(B) 幽灵键：代码读了、schema 不认 → 写进 yaml 也会被丢掉，永远配不了——5 个**

| 键 | 读取点 | 实际行为 |
|---|---|---|
| `ml.icir_retrain_threshold` | `auto.py:168`（`.get(...,0.15)`） | 硬编码 0.15；**放进 yaml 会被 `validate_config` 警告后丢弃**（实测：`{"warnings":["未知配置项 ml.icir_retrain_threshold（已忽略）"]}`，`cfg['ml']` 里没有该键） |
| `signals.holdings_rebalance` | `aggregate.py:80` | 恒 True，无法关闭"持仓替换卖出" |
| `llm.price_per_1m_input` / `llm.price_per_1m_output` | `llm/cost.py:68-69` | 恒 2.0/8.0 元/百万 token，改价改不了（预算熔断因此可能偏离实际账单） |
| `backtest.weight_power` | `engine.py:253` | 仅离线 ML-only 回测的评分加权口径，恒 2.0 |

（另有 `rl/train.py:65-68` 的 `gamma/gae_lambda/n_epochs/batch_size` 同类问题，RL 禁用中，不展开。）

**(C) schema 有默认值、yaml 没写，且默认值与生产意图相反（删一行就静默变脸）——高危 7 个**

| 键 | schema 默认 | 生产 yaml 值 | 被删后的后果 |
|---|---|---|---|
| `ml.label_h` | 5 | 20 | 标签、回测窗口、调仓周期一起变 5 日 |
| `ml.use_ranker` | True | false | 静默切 LambdaRank（需 groups；`binary_median` 组合还会直接抛 ValueError） |
| `ml.monotone_caps` | True | false | 静默加单调约束 |
| `ml.calibrate_prob` | True | false | 静默加 isotonic 校准（打分分布变） |
| `llm.agent_chain_enabled` | False | true | 静默关闭 5 角色辩论链 |
| `rl.enabled` | True | false | （对编排层无害，但会误导人以为 RL 已开） |
| `risk_rules.trend_filter_loose` | False | true | 静默恢复 MA20>MA60 双条件 → 8-26 的"系统性空仓"回归 |

**(D) yaml 写了、schema 也认、但语义只实现了一半——3 个**：`signals.regime.neutral:{}`（合法但无档位覆盖）、`universe.include_main_board`（冗余）、`universe.top_n_candidates`（语义=上限）。

**(E) "yaml 写了但 schema 不认"：0 个**。当前 126 个键全部通过了 pydantic 校验（实测无"未知配置项"警告）。问题反过来：schema 比 yaml 多出 ~40 个键（靠默认值活着），其中 6 个是死键（见 A）。

### 3.10 `config_schema.py` vs `config.yaml` 的校验盲区（回答问题 5）

1. **未知键只警告 1 层**：`validate_config` 只对 12 个顶级 section 的直接子键做 `_warn_unknown`（`config_schema.py:311-316`），**不递归**。实测 `ml.lgb_params.num_leafs`（错拼）→ **零警告、键被 pydantic 丢弃、num_leaves 回到默认 31**。这是一个"改了以为生效、其实回到默认"的静默失效通道，落在最敏感的调参段。
2. **警告本身就看不见**：`cli.py:371-372` 先 `load_config()`（此时 logging 未配置）再 `_setup_logging()`。`load_config` 里的 `logger.warning("配置：…")` 走 `logging.lastResort` → 输出到 **stderr**；而调度器 spawn 的 cycle 子进程 **stderr=DEVNULL**（`simple.py:162`）→ 生产上任何配置警告都是**零可见**。
3. **三个默认值来源仍并存**：schema（`MlConfig`）、代码 `.get(key, default)`（如 `train.py:316` 的 1500、`auto.py:168` 的 0.15）、以及 config.yaml。`config.py:89-91` 的注释声称"单一来源=schema 已删除 _DEFAULTS 层"，但代码里 `.get(k, d)` 的 d 仍然是第三套值，且与 schema 不一致（`train_min_bars`：schema 1200 / 代码 1500 / yaml 1200）。
4. **`_deep_merge` 的方向是对的**（schema 默认 ← yaml 覆盖），但 `validate_config` 返回的是 `model_dump()`，即**未经声明的键一律消失**。这既是安全阀（拼错的键不会带病运行），也是幽灵键的成因。

---

## 4. 缺陷清单

### P0（会导致生产停摆/错账/静默失效，必须最先处理）

**P0-1 特征阶段每周期两次全历史拉取（OOM 主因，9-30 停摆直接原因）**
- 位置：`aiq/pipeline/stages/features.py:142`（`load_valuation_many(list(ctx.universe), dv)`）+ `aiq/data/sqlite_store.py:479-489`（`load_valuation_many` **没有 start/end 参数**）；`features.py:71-77`（`_build_ind_state` 的 `SELECT trade_date,symbol,pb_mrq FROM daily_valuation WHERE pb_mrq IS NOT NULL`，**无日期过滤**）。
- 现象：生产 `daily_valuation` 6,560,728 行 × 8 列，每 30 分钟周期整表读进 `dict[str, list[dict]]` 再转 5,533 个 DataFrame；紧接着 pb 全表再读一遍成 3 列 DataFrame。
- 影响：单这两步就是 GB 级常驻；与 `bars_bulk_map`（600 天窗口 ≈160 万行）叠加后逼近 16GB 机器的 commit limit。9-30 13:02:33 打完 asof 日志后再无一行日志、`cycle_progress` 停在 pct=8，与"下一步就进这两个全表拉取"完全对应（历史同类栈：9-15/9-16 `bars_bulk_map→sqlite_store.query` MemoryError；9-24 `_add_sentiment` 分配 426MiB/形如 `(9, 6206558)` 失败）。
- 修复：给 `load_valuation_many` 加 `start=None` 参数，`FeatureStage` 传 `asof-60d`（`_add_valuation` 只需决策日附近行 + ffill，`features/pipeline.py:509-561` 已确认不需要长历史）；`_build_ind_state` 的 pb 分位改"预计算表"（daily_update 里按 (date, industry) 落一张 `industry_pb_pct`）或至少加 250 日窗口。预计单周期峰值下降 3-4GB。

**P0-2 周期锁无超时/无心跳 → 一个卡死周期让系统永久停摆**
- 位置：`aiq/pipeline/cycle.py:53-71`（`_acquire_cycle_lock`：只有"PID 存活"判据）、`:118-120`（失败即 `skip_overlap` 返回）、`:74-82`（只有内容==自身 PID 才删）。
- 现象：HANDOFF 第 7 节坑 #4 记载的"挂死 cycle 不清锁 → 新 cycle 全部秒退"**依然存在**。生产实锤：`data/cycle.lock` 里 40972、`cycle_progress.json` `status=running pct=8` 停在 9-30 13:01，进程 13:06 后再无心跳，人工在 13:12 写 `.aiq_stopped` 才止血。
- 影响：无告警、无计数、无自愈；面板只看 progress 文件，看到的是"正在跑股票池"，与"其实早就死了"无法区分。
- 修复：①锁文件写 `{pid,cycle_id,started_at,host}` JSON；②`_acquire_cycle_lock` 增加"锁龄 > N 分钟（如 25）且 progress.hb（心跳 mtime）> 5 分钟未更新 → 判死抢占"；③`run_cycle` 每阶段（或每 60s 独立线程）刷新 `cycle_progress.hb`；④`skip_overlap` 必须写 `cycle_log`（status=`skip_overlap`）并在连续 K 次时告警。

**P0-3 调度器子进程 `stdout/stderr=DEVNULL` + 未锚定配置文件**
- 位置：`aiq/scheduler/simple.py:143-162`（`Popen(..., stdout=DEVNULL, stderr=DEVNULL)`；`_cwd = parents[2]`=源码根；**不注入也不校验** `AIQ_CONFIG/AIQ_ENV`）。
- 现象：cycle 子进程任何 import 崩溃/异常退出都无痕（HANDOFF 坑 #3、ADDENDUM §1 都是这个）；ADDENDUM 的根因"venv 直跑读开发库配置"在代码里**没有任何防护**——谁启动调度器时忘了 `AIQ_CONFIG`，整条链路静默写另一个库。
- 影响：故障不可观测 + 数据写错库（已实际发生：成果写进 `D:\ai-quant-data\aiq.db`）。
- 修复：①子进程日志重定向到 `data/logs/cycle_<cycle_id>.log`（或复用 `-X utf8` + 文件 handler），至少保留 stderr；②spawn 时显式传 `AIQ_CONFIG/AIQ_ENV/AIQ_DATA_DIR`（从父进程已解析的 `CONFIG_PATH/DATA_DIR` 派生）并在子进程启动第一行打印 `config=… db=…`；③父进程 `cmd_run` 启动时把解析后的 config/db 绝对路径写进 `scheduler.pid` 旁的 `scheduler.json`，面板/巡检读它。

**P0-4 `MlStage` 未声明 fatal → 任意非预期异常都会退化成"ok + 0 推荐 + 持仓风控失明"**
- 位置：`stages/ml.py:26-27`（类上无 `fatal=True`）；`stages/__init__.py:62-67`（非致命分支只 warning）；`signals/risk_rules.py:92`（`for r in recs`：recs 为空 → 持仓零退出规则）。
- 现象：`ml.py:77-79` 已用 `CycleFatal` 显式封堵"无模型/特征空"，但 `ctx.store.latest_model`、`registry.resolve_model_path`、集成成员查询等**任何一处抛非 CycleFatal 异常**（sqlite 忙、文件锁、磁盘满）都会掉进降级分支。
- 影响：周期报 ok、`recs=0`、不发任何卖出建议；这正是 8-26 "recs=0 查了一天"那类黑盒的复现路径。
- 修复：`MlStage.fatal = True`（或至少在 `run_stages` 里加"ML 阶段后 `ctx.predictions` 为空 → 视为致命"的断言），并补一条 `test_stage_fatal` 用例锁死。

### P1（会造成错误决策/运维误判，尽快修）

**P1-1 `push.mode` 只有 only_on_signal 被实现**
- `cycle.py:160-161`：非 `only_on_signal` 直接 return → `always`/`summary_only` 变成"永不推送信号"，且日志无一字。修复：显式实现三态（always=每次推、summary_only=只推收盘总结、其余 warn 并不推），或把 schema 收窄成 Literal 单值。

**P1-2 启动/周期不打印"我在用哪份配置、哪个库"**
- `cli.py:371-372`、`cycle.py:91-100`、`simple.py:104-106`：日志里没有 `CONFIG_PATH`/`data_dir`/`db_file`。ADDENDUM §1 的教训是"错位无人知"。修复：`cmd_run`/`run_cycle` 首行 `logger.info("[boot] config=%s data_dir=%s db=%s", …)`，并把这三项写进 `scheduler.json`。

**P1-3 分钟级精确匹配 + 当日去重 = 丢作业不补跑**
- `simple.py:54-61`（`now.hour==hh and now.minute==mm`）+ `:32`（`_TICK=20s`）+ `:79-87`（`_fired[job]=day`，触发后无论成败当日不再跑）。任何一次 >40s 的主循环卡顿（例如同进程内 `retrain_check`/`close_summary` 的 GIL 争用、微信轮询阻塞、DB 锁）都会**永久丢掉**该时刻的作业，且无 catch-up。
- 修复：改成"`now >= spec` 且未 fired"允许 N 分钟宽限补跑（如 10 分钟），并把 `_fired` 改成 `{job: fired_at}` 记录实际触发时刻与结果。

**P1-4 `retrain_check` 把训练塞进常驻调度器进程，违反自身设计的"重作业子进程隔离"**
- `simple.py:176-179`（`fn_map` 里 `retrain_check: retrain_check` 就地执行）→ `jobs.py:221-234`（`run_training(cfg)`）→ 2.5GB 特征缓存 + LightGBM 全窗口训练。
- 影响：训练 60-90 分钟内调度器进程内存暴涨，与 `_spawn_cli_subprocess` docstring 里"178MB→4.6GB 打爆内存"是同一个病；且训练结束后 Python 不归还 RSS。
- 修复：`retrain_check` 改为 `_spawn_cli_subprocess("train")`（保留 `should_retrain` 判定在父进程，实跑丢子进程），或引入独立 `train` 子进程 + `train.lock`。

**P1-5 看门狗 `execv` 在 exe 形态下会自杀（argv 重复注入）**
- `simple.py:125`：`os.execv(sys.executable, [sys.executable] + sys.argv)`。
- venv 形态：`sys.argv[0]` 是 `aiq/cli.py`，重启成 `python cli.py run` → 侥幸可用；**exe 形态：`sys.argv[0]` 就是 exe 路径，重启成 `aiq.exe aiq.exe run` → argparse 把 `aiq.exe` 当子命令 → `SystemExit(2)`，调度器直接死**。ADDENDUM 问题 12 说"看门狗未触发"，说明这条路径在生产上从未被验证过。
- 修复：`os.execv(sys.executable, [sys.executable] + [a for a in sys.argv[1:] if not a.endswith('.exe')])`，更稳的是"拉起新进程 + 自己退出"，并保留 `scheduler.pid` 交接。

**P1-6 回放把 sell 与 buy 混成同一份候选列表**
- `replay.py:171-181`：`active = [r for r in recs if r["action"] in ("buy","sell")]`，然后 `"recs": [(r["symbol"], r["final_score"]) for r in active]` —— **action 被丢弃**；`engine.py:249-254` 只按分数取 top-k 当**买入**目标。回放里的卖出意图只能靠引擎自己的换仓/风控钩子表达，`decision` 产出的 sell 理由/置信度全部蒸发。
- 影响：`aiq replay` 的"决策路径与实盘一致"只对买入侧成立；含强利空卖出逻辑的日子会被高估。修复：signals dict 增加 `"sells": [(symbol, score, reasons)]`，引擎在换仓前先执行 sells。

**P1-7 `replay` 进度写进 `task_progress.json`（面板看不到回放进度）**
- `progress.py:18`（`TASKS=("cycle","backtest","train")`）+ `:32-33`（未知 task → 落 `"task"`）+ `replay.py:218`（传 `"replay"`）。生产 `data/task_progress.json`（8-10 的残留）就是证据。修复：`TASKS` 加 `replay`，并在 dashboard 增加对应面板。

**P1-8 未知键警告只覆盖 1 层，嵌套拼错静默回默认**
- `config_schema.py:311-316`。实测 `ml.lgb_params.num_leafs` 零警告。修复：递归 `_warn_unknown`（用 `model_fields` 逐层下钻），或对 `dict[str, Any]` 字段（tune）单独白名单。

**P1-9 `.aiq_stopped` / `.aiq_paused` / `app_state.paused` 三套暂停语义，Python 只认其中一套**
- Python：`auto.py:47-49` 只读 DB；`auto.py:33-44` 写 DB + `.aiq_paused`；**从不读 `.aiq_stopped`**（该文件只被 `check_aiq.ps1:12`、`check_system.ps1:15`、`kill_guards.ps1:13`、`watchdog.ps1:15` 使用）。
- 后果：一键停止（`.aiq_stopped`）只停 shell 守护，**不会阻止 Python 侧周期**；反过来 `menu.ps1:119` 写 `.aiq_paused` 时是否同步 DB 取决于脚本（Python 的 `is_paused` 只认 DB）→ 两边可能不一致。
- 修复：统一为"DB 为真值 + 启动时 sync 两个标记文件"：`is_paused = db or .aiq_paused or .aiq_stopped`（`aiq_stopped` 视为硬停），并在 `set_paused` 里维护三个位置。

**P1-10 模型质量门只存在于注释里**
- `config.yaml:34-35` 声称 `min_auc` / `min_best_iteration` 是门槛；实际 `_register` 只看 `degenerate`（`train.py:423-426` + `lgb_model.py:489`）。后果：一个 IC 为正但极弱、AUC 0.45 的模型会被注册为 active 并用于实盘。修复：要么在 `_register` 里真的读这两个键（schema 已有字段），要么删键删注释，别留假旋钮。

**P1-11 `_maybe_push` 住在 `cycle.py`，`PushStage` 反向 import（循环依赖靠局部 import 兜）**
- `stages/push.py:29`（`from aiq.pipeline.cycle import _maybe_push`）、`cycle.py:157-217`（200 行推送逻辑，包含 webhook/留痕/回退）。后果：`stages` 包无法独立导入（`import aiq.pipeline.stages` 会拉进 cycle），任何"把 stage 抽成独立库"的改造都会撞墙。修复：把 `_maybe_push` 挪进 `stages/push.py` 或 `notify/push_plan.py`，cycle 只保留薄壳。

**P1-12 两份 config 已经漂移**
- 生产 `E:\aiq-portable\config\config.yaml` 缺 `ml.drop_features`、`ml.tree_count_selection`（实测语义 diff）。当前恰好同值，但**没有任何机制阻止下次漂移**。修复：`config.yaml` 用 `<<: *base` 锚点或"生产只写 override 的 overlay 文件"，或至少启动时对 schema 默认值与 yaml 显式值做 diff 并打日志。

### P2（屎山清理/可维护性）

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| P2-1 | 11 个 `stages/*.py` 顶部 1-12 行 | **完全相同的 12 行拷贝粘贴 docstring**，且每个文件都 `import threading`（无一使用）；`validate/snapshot/...` 的注释写着"原 cycle.py 是 400+ 行单函数"，与文件内容无关 | 删除拷贝头，只留 `stages/__init__.py` 一份；清 unused import（`ruff` 一把梭） |
| P2-2 | `stages/__init__.py:7` | 注释称"每阶段可配置跳过（config stages.<name>: false）" —— **`stages` 段在 yaml/schema/代码里都不存在** | 删注释，或真的实现 `cfg["stages"]` 过滤 |
| P2-3 | `_shared.py:26-57` + `features.py:130` + `ml.py:175` + `news.py:51` | `ctx.asof` / `ctx.top_ensured` / `ctx.llm_pool` 是**运行期动态属性**，dataclass 未声明；`features.py:149` 还写了 `getattr(ctx, "asof", ctx.now)` 兜底 | 在 `CycleContext` 显式声明 `asof: Timestamp\|None`、`top_ensured: list[str]`、`llm_pool: list[str]`，删掉 getattr 兜底 |
| P2-4 | `replay.py:132` vs `:178-181` | docstring 说"返回 {date: [(symbol, score)]}"，实际返回 `{date: {"recs":…, "position_frac":…, "max_positions":…, "max_frac":…}}` | 更新 docstring；`build_replay_signals` 的返回类型加 TypedDict |
| P2-5 | `aggregate.py:135` | `paper_capital = cfg["paper"]["initial_capital"]` 用来算 `target_qty`（`aggregate.py:158`），而不是账户当前权益 → 满仓/亏损后目标手数仍按 100 万算 | 用 `PaperAccount` 的 total_asset（或把 target_qty 的计算挪进 paper 层） |
| P2-6 | `replay.py:290-332` | `replay_today_decision` **无任何调用方**（CLI 无子命令、面板无引用）；内部还有无用 import（`cycle._store`、函数中途 `import pandas as pd`）；且 `dry_run=False` 时**会写 signal/recommendation**，与 docstring"只读"矛盾 | 要么接进 CLI（`aiq replay --today`）并强制 dry_run，要么删掉 |
| P2-7 | `jobs.py:108` + `:113` | `acquire_task_lock` 被 import 两次（第一次未用） | 删前者 |
| P2-8 | `aggregate.py:180-182` | `_holdings_meta` 的 `SELECT … FROM paper_position` 不过滤 `qty>0` → 零仓残留进入 `meta`，影响 `enforce_portfolio_caps` 的市值占比 | 加 `WHERE qty>0` |
| P2-9 | `progress.py:52-53` | `write_progress` 整个函数体套 `except: pass` → 进度/心跳永久静默失效（P0-2 的心跳也依赖它） | 至少 `logger.debug` 一次；心跳写失败要能被上层发现 |
| P2-10 | `cycle.py:68-71` | 锁异常分支 `return True`（"宁可并发也不中断"）但同时 `_cycle_thread_lock.release()` → 后续同进程可重入，注释与实现矛盾 | 异常时返回 False（保守跳过）或保留线程锁 |
| P2-11 | `cycle.py:136-152` | 锁释放没有 `try/finally`：`store.log_cycle` 抛错 → 同进程的 `_cycle_thread_lock` 永久占用 | 用 `try/finally` 包住收尾 |
| P2-12 | `cycle.py:157-217` | `_maybe_push` 内 `result = type("PushResult", (), {...})()` 动态造类型、`text_hash` 算两次、`PushResult` 语义丢失 | 直接用 `notify` 的真实返回值 |
| P2-13 | `stages/agent.py:178` | `n_reused = len(by_symbol) - len(fresh_pool)` 不是"缓存命中数"（fresh 失败时也算进去），日志数值不可信 | 单独统计 `len(reused)` |
| P2-14 | `stages/agent.py:89-126` | 深度池整段 `with ThreadPoolExecutor` 缩进包住了后续所有逻辑（含结果收集与 progress），且**没有 try**；事件上下文那段注释缩进错位（`# P2-4.6` 在 8 空格、代码在 16 空格） | 重构为 try/except + 显式 `executor.shutdown(wait=True)`；修正缩进 |
| P2-15 | `stages/features.py:142-148` | 估值加载失败只 warning（列全 NaN）→ 估值因子静默失效；`_build_ind_mom/_build_ind_state` 失败同理 | 失败时把"因子失效"写进 `ctx.degraded` 列表，周期摘要/推送里显性化 |
| P2-16 | `scripts/evaluate_overnight.py:7-12` | 硬编码 `D:/ai-quant-data/aiq.db` + 硬编码基线版本 `lgb_20260823_014535`；模块级执行（import 即跑），无 `main()` | 走 `load_config()` + argparse；基线从 registry 取"上一个 active" |
| P2-17 | `scripts/nightly_pipeline.py:22-24` | 硬编码 `D:/ai-quant-data`、`E:/aiq-portable`；`run_training` 用 `stdout.strip().splitlines()[-1]` 解析版本号（任何一行日志都会让它拿错） | 走 `AIQ_CONFIG`/env；训练入口改成写 `train_progress.json` 或结构化 stdout 标记 |
| P2-18 | `scripts/smoke_test.py:28-30` | 冒烟测试 import `aiq.rl`、`aiq.scheduler.jobs`（APScheduler 死路径）→ 测的不是生产路径 | 改成 import `scheduler.simple`；RL 段加 skipif |
| P2-19 | `tests/test_scheduler.py` | **只测 APScheduler 版**（`jobs.build_scheduler`），而生产是 `SimpleScheduler`：`parse_spec/match/_tick/_fired/_run_job/_spawn_cli_subprocess/看门狗` **零测试** | 补 `test_simple_scheduler.py`：match 边界（11:05、周末、`sun 20:00`）、宽限补跑、防重入、spawn 参数 |
| P2-20 | `aiq.spec:13` | `excludes` 含 `pyarrow`，但 `pandas` 的 parquet 引擎/部分 akshare 路径可能要用；EXCLUDES 是靠人工 grep 维护的 | 每条 exclude 附"依据 + 复核日期"注释（部分已有）；CI 加一条"import akshare 全路径"冒烟 |
| P2-21 | `auto.py:176-195` | `resolve_intraday_times` 的时段硬编码（09:35-11:30 / 13:00-14:35），与 `schedule` 段其他键风格不一致；15:00 收盘前最后一个是 14:30 | 加 `schedule.intraday_window: {am:[09:35,11:30], pm:[13:00,14:35]}` 或至少注释说明 |
| P2-22 | `stages/paper.py:51` | 交易时段门硬编码 `"09:15" <= _hm <= "15:05"`；无配置键 | 提到 `paper.session`/`schedule` 段 |
| P2-23 | `stages/push.py:27` 等 | progress 分档（5/8/15/25/30/45/75/85/92/95）是散落的魔数，跳档（如 30→45 在 agent 里）无统一语义 | 抽 `PROGRESS_WEIGHTS` 常量或按阶段权重计算 |

（P2-21/22 属"配置化不彻底"，与第 3 节的矩阵互补。）

---

## 5. 死代码 / 重复实现 / 双套机制并存

### 5.1 双套/多套机制（同一个语义两处实现）

| 语义 | 实现 A | 实现 B | 实现 C | 风险 |
|---|---|---|---|---|
| 暂停 | `app_state.paused`（`auto.py:34`） | `data/.aiq_paused`（`auto.py:30`，shell 读） | `data/.aiq_stopped`（shell 写，Python 不读） | **三套并存**，Python 只认 A；一键停止拦不住 Python 周期（P1-9） |
| 单任务锁 | `pipeline/cycle.py:53-82`（cycle.lock，自研） | `common/task_lock.py:37-63`（train/backtest/valuation_backfill/daily_update） | `progress.py:38`（`{task}_progress` 锁） | cycle 与 task_lock 两套几乎相同代码；都不防 PID 复用、都无超时、都"异常即放行" |
| PID 判活 | `cycle.py:36-50` | `task_lock.py:20-34` | `manager.py:31-46` | **三份拷贝**，全部只 `OpenProcess` 不校验进程名（ADDENDUM 问题 10 未修） |
| 调度器 | `scheduler/simple.py`（生产） | `scheduler/jobs.build_scheduler`（APScheduler，仅测试与历史） | `scripts/nightly_pipeline.py` 的 `Start-Process` 序列 | 两套调度器共享 `specs.py`（这点做对了），但只有 A 有 `--force` 与子进程隔离；B 在进程内跑 `run_cycle` |
| 推送 | `cycle._maybe_push`（信号） | `jobs.close_summary`（收盘） | `stages/alert.py`（告警）+ `notify/webhook.py` | 三处各自算 hash/留痕/回退，`push.mode` 只作用于 A |
| 决策链 | `AggregateStage`（实盘） | `replay.build_replay_signals`（回放） | — | **已收敛到 `build_decision_chain`**（好事），但 B 丢掉了 action（P1-6） |
| 收盘作业时间 | `push.close_summary_time` | `schedule` 段无对应键 | — | 跨段耦合 |
| 训练入口 | `cli train` | `jobs.retrain_check`→`run_training`（进程内） | `scripts/run_full_retrain.py` / `scripts/nightly_pipeline.py` | **4 个入口**，只有 cli 与 scheduler 走同一 `@exclusive("train")`；两个脚本靠继承环境变量决定读哪个库（ADDENDUM 问题 14“夜间任务分裂”未解） |
| 交易日判断 | `calendar.is_trade_date` | 调度器 `match()` 只判周一到周五 | `close_summary` 自己再判一次 | 节假日：intraday 会触发→validate 跳过（一次空转）；close_summary 有判；daily_update 有判（一致） |

### 5.2 死代码清单

| 位置 | 内容 | 说明 |
|---|---|---|
| `replay.py:290-332` | `replay_today_decision()` | 无调用方（CLI/面板/测试均无）；且非 dry_run 会写库 |
| `scheduler/jobs.py:255-292` | `build_scheduler()`（APScheduler） | 生产 `cmd_run` 不调用；唯一消费者是 `tests/test_scheduler.py` |
| `stages/__init__.py:30,33` | `_breaker_fired_today` / `_SHALLOW_SYSTEM` re-export | 生产无用，仅为 `tests/test_circuit_breaker.py:64` / `tests/test_llm_ml_isolation.py:42` 提供导入路径 |
| `jobs.py:108` | 重复 import | P2-7 |
| `stages/*.py` 的 `import threading`、`_shared.py` 的 `import pandas as pd` | 未使用 | P2-1 |
| `pipeline/cycle.py:157-217` | `_maybe_push` | 位置错误（应在 push 层），非死代码但属"错位代码" |
| `ml.retrain_weekly` / `llm.analyze_holdings` / `llm.tokens_per_cjk_char` / `backtest.fill_on` / `push.include_reasons` / `ml.min_bars` / `ml.history_min_bars` / `ml.min_auc` / `ml.min_best_iteration` | 配置死键 | 见 3.9(A) |
| `signals.buy_threshold` 等 9 个 schema-only 键 | 配置死键 | 见 3.9(A) |

### 5.3 重复实现（同一段逻辑抄多份）

- **11 份相同的 stage 文件头 docstring**（12 行 × 11）。
- **`pid_alive` 三份**（见 5.1）。
- **`resolve_model_path` 的路径兜底**在 `stages/ml.py:104-118`（`_dd / f"lgb_{_ver}.joblib"` 手工拼）与 `registry.resolve_model_path` 两处并存。
- **窗口/成本口径**：`train.py:232`（标签成本率）、`engine.py:90-92`（BrokerConfig）、`paper/account.py:24-28`（模拟盘复用 backtest 段）三处各自组装成本参数 → 改一处漏两处的经典结构。

---

## 6. OOM 与性能瓶颈分析

### 6.1 生产实证（`E:\aiq-portable\data\logs\aiq.log`，只读）

| 时间 | 失败点（栈） | 报错 |
|---|---|---|
| 2026-09-15 13:33 / 09-16 11:02 | `features.py:149 → compute_features → point_in_time.py:64 → load_bars_many → sqlite_store.query` | `MemoryError`（全历史日线，未加窗口） |
| 2026-09-24 09:53 | `features.py:149 → compute_features → compute_features_bulk:1073 → _add_sentiment:111` | `Unable to allocate 426 MiB for array shape (9, 6206558) float64` |
| 2026-09-24 10:55 | 同路径 `_add_sentiment` | `MemoryError` |
| 2026-09-30 13:02:33 → 13:06:43 | **无栈、无异常、无日志**（进程在特征阶段被 commit limit 拖死） | 只有 `asof 回退到数据末日` 一行，`cycle_progress` 停在 pct=8 |

注：9-15/9-16 的栈对应"未加 `lookback_days` 之前"的版本，其后已有修复（`point_in_time.py:58-76` + `tests/test_bars_lookback.py` 锁死）；9-24 的 `(9, 6206558)` 说明当时进入 `compute_features_bulk` 的帧仍是 620 万行——即 `min_date` 切片当时未生效（或当时版本尚无该过滤），而当前版本已由 `_raw_rows_from_fb` 逐行按 `min_date` 过滤。

### 6.2 当前一次周期（`FeatureStage`）的内存账

| 步骤 | 数据量（生产实测） | 说明 | 峰值贡献 |
|---|---|---|---|
| `provider.spot_snapshot` | ~4,000 行 × ~20 列 | 小 | ~10MB |
| `view.bars_bulk_map(universe)` | 4,020 × ~400 交易日 ≈ **160 万行**（600 自然日窗口） | `list[dict]`（13 键）→ 4,020 个 DataFrame；`SELECT *` | **~1.0-1.5GB**（dict 开销为主） |
| **`load_valuation_many(universe)`** | **6,560,728 行 × 8 列**（无窗口！） | `dict[str, list[dict]]` → 4,020 个 DataFrame | **~3-4GB** |
| **`_build_ind_state` 的 pb 全表** | **~6.5M 行 × 3 列**（`WHERE pb_mrq IS NOT NULL`，无日期） | DataFrame(object+float) | **~1.0-1.5GB** |
| `_build_ind_state` 资金流 | 130 天 × 4,000 ≈ 52 万行 | 有窗口 | ~50MB |
| `_build_ind_mom` | 130 天 × 4,000 ≈ 52 万行 | 有窗口 | ~50MB |
| `load_sentiment_by_date` | 12k 新闻 / 9k 情绪 | 小 | <10MB |
| `compute_features_bulk`（`min_date=asof-10d`） | 输出 ~4 万行 × ~250 列 float32 | 已是分块（400 只/块） | ~40MB |
| ML 推理（3 模型集成） | 4 万行 × N 特征 | 小 | <200MB |
| 新闻/智能体 | 20-30 只 × 并发 4 | 小 | <100MB |

结论：**单周期常态峰值 ≈ 6-8GB，全部集中在特征阶段，其中 60-70% 是两张"本不该整表读"的估值表**。这与"16GB 机器、commit limit 打满"的现场一致，也解释了为什么"有时能过有时不能"（取决于当时系统 commit 余量）。

### 6.3 训练侧峰值（周日 20:00，常驻进程内！P1-4）

| 步骤 | 规模 | 备注 |
|---|---|---|
| `_bars_from_store` | 5,478 只 × 1,377 行 = **754 万行** DataFrame | 全历史，一次 `load_bars_many`（`SELECT *`） |
| `compute_features_cached` | 特征缓存 pkl **2.5GB**（`features_c8f2a8c25e22ffdc.pkl`） | 命中也要全量载入 |
| `labeled` | 545 万行 × ~109 列 float32 ≈ **2.4GB** | `train.py:238` 已 `del features` 对冲 |
| walk-forward CV（4 折） | 每折 tr/te 切片（~84 万行 ≈ 0.8GB）+ LightGBM Dataset | 代码已逐折 `del` + `gc`（`train.py:73-78`） |
| refit 全窗口 | `pd.concat([tr, va])` 额外一份全窗口拷贝 | `train.py:484`，已 `del full_df` |
| 3 个模型 × 3 seeds | 每个 art 落盘 joblib（含 scaler/fillers） | 磁盘为主 |

训练峰值 ≈ 6-8GB，但发生在**调度器进程内**（P1-4）→ 与周期争内存。`feature_workers=0`（串行）避免了进程池放大，是正确的取舍。

### 6.4 分块方案（按优先级，逐条可回滚）

1. **估值按窗口取（半天工作量，收益最大）**
   - `sqlite_store.load_valuation_many(symbols, dv, start=None, end=None)` 增参；`FeatureStage` 传 `start=(asof-60d)`。
   - `_build_ind_state` 的 pb 分位：改为读取预计算表 `industry_pb_pct(date, industry, pb_pct)`（在 `daily_update` 里一次算好，5,533 只 × 250 日只需算增量），实盘只 `SELECT … WHERE trade_date>=lo`。
   - 预期：单周期峰值 **-3.5~5GB**，特征阶段耗时预计从 4-6 分钟降到 2-3 分钟（少了 1,300 万行 SQLite→dict 物化）。
2. **`SELECT *` → 列白名单 + 直接进 numpy**
   - `load_bars_many`/`load_valuation_many` 目前 `SELECT *` 再 `dict`。改为 `pd.read_sql_query(..., conn)` 或按列构造 `np.ndarray`，避免每行一个 dict（1,600 万行 × ~600B 的 dict 开销就是 GB 级）。
   - 预期：bar 阶段再 -0.5GB，CPU -20%。
3. **流式分块特征（SLIM_PLAN 第二期）**
   - 现在已是"400 只/块"（`features/pipeline.py:1057-1066`），但 **输入侧**（bars_map/valuation）仍是整份物化。把 `FeatureStage` 改成"按 400 只分块 → load bars/valuation → 算特征 → 只留 asof 截面 → 释放"，峰值变成块级（~300MB）。
   - 这是根治形态，也是双轨改造的前置条件（见第 7 节）。
4. **加内存看门狗（低成本，运维价值高）**
   - 在 `run_stages` 每个 stage 前后用 `psutil` 打点 `rss/commit`，超过阈值（如 9GB）就 `CycleFatal("内存预算超限，主动放弃本周期")` —— 把"随机 OOM 死"变成"确定性跳过 + 告警"，避免整机卡死。
5. **`float32` 已经做了**（`_to_float32`，`pipeline.py:746-753`），不要再动。

### 6.5 其他性能瓶颈（非 OOM）

| 现象 | 位置 | 说明/建议 |
|---|---|---|
| 一次周期 6-8 分钟 | 全链路 | 特征 4-6 分钟是大头；`akshare import` 本身 30-60s（HANDOFF 坑 #11） |
| `_maybe_push` 每次全表扫 `recommendation` | `cycle.py:168-171`（`ts>=今日0点 LIMIT 50`） | 有 `ts` 索引则无碍；否则加索引 |
| `_holdings_meta` 每周期 `iterrows()` 4,000 行快照 | `aggregate.py:183-188`、`paper.py:107-127`、`alert.py:37-48` | 三处 `snapshot.iterrows()`，可改 `zip(df["symbol"], df["price"])`，省 CPU |
| `_build_ind_mom` 与 `_build_ind_state` **分别**再查一次 130 天日线 | `features.py:38-46` / `:63-70` | 同一份 SQL 查两遍（4,000×88 行 ×2）；合并成一次 |
| 训练 `pandas groupby` 的 `keys=["date","board"]` 排序 | `train.py:467-468` | 每次 `.sort_values()` 复制全表；可预先排好 |
| `daily_update` 在 daily_update 内串行做 8 件事（日线/财务/情绪/估值/沪铜/事件/清理/滞后统计） | `jobs.py:124-218` | 单进程可能 30-60 分钟；`fetches` 已限流（ADDENDUM §9.2），不建议再并发 |
| `nightly_pipeline` 重训 + 打包（12 分钟）+ 重启 | `nightly_pipeline.py:118-149` | 与 `restart_portable` 的 `taskkill /IM aiq.exe` 会杀掉正在跑的 cycle，且不检查 `cycle.lock` |

---

## 7. 面向"科创板 / 普通 A 股 双轨拆分"的编排层改造建议

### 7.1 先看现状：编排层已经有的三个"半双轨"设施

1. `universe.boards`（12 前缀）→ 一个池装下所有板块；
2. `signals.board_pool_normalize: true`（`decision.py:211`）→ combine 的截面归一化**按板块分池**（688/300/main），这已经是"分池打分"的一半；
3. `signals.max_star_frac: 0.3`（`decision.py:358`）→ 科创板候选占比上限，这是"配额"式的双轨；
4. `build_decision_chain` 的 `board_map` 参数（实盘自动由 symbol 前缀推导、回放显式传入）——决策链已经**天然支持按板块差异化**。

所以缺的不是"能不能分"，而是：**在哪里分、配置怎么表达、锁与进度怎么共存、模型怎么按板块选**。

### 7.2 方案对比

| 维度 | 方案 A：一个周期跑两次（每板块一次） | 方案 B：一次跑完再分池（推荐） |
|---|---|---|
| 特征计算 | **跑两遍**（4-6 分钟 ×2）→ 8-12 分钟/周期，30 分钟节奏被吃掉一半 | 一遍（共享 95% 的特征：技术面/资金流/行业/市场状态与板块无关） |
| 内存峰值 | 两遍**不叠加**（顺序），但每遍仍 6-8GB → 只要估值问题没修就是双倍风险窗口 | 与现状相同，可分块降到 1GB |
| 模型加载 | 可各加载一套（板块专属模型） | 一套（或一次加载两套常驻） |
| 快照/新闻/LLM | 两套请求 → LLM 成本翻倍（`analysis_top_n` ×2） | 一次（新闻/裁定与板块无关） |
| 模拟盘 | 需两个账户或按前缀分账 | 一个账户，按行业/板块配额约束 |
| 调度/锁/进度 | 需 `intraday_0935_star` + `intraday_0935_main` 两套 job、两把锁、两个 progress → **复制 3 套双轨机制** | 不变 |
| 失败面 | 翻倍（任一板块失败 → 半套推荐） | 不变 |
| 上线成本 | 小（配置/调度层） | 中（决策链参数化 + 配置面） |

**推荐 B**。理由：这套系统的重资产（特征 107 列、LLM、模型）都是"全市场口径"训练出来的，把池拆开跑两遍不会让任何一步变准，只会把已有的 OOM/耗时问题翻倍。真正的"双轨"需求（科创板波动大、涨跌幅 20%、200 股整数倍、需要独立的仓位/持仓数/行业配额）全部发生在**决策与组合层**，而那一层本来就是纯函数。

### 7.3 方案 B 的落地设计

**(1) 决策链分池：一次调用 → 两次决策**

```
MlStage: predictions(全市场) ──> ┐
                                  ├─ build_decision_chain(pool="star", cfg_star, …) → recs_star
AggregateStage:                   └─ build_decision_chain(pool="main", cfg_main, …) → recs_main
                                   → 合并 recs（带 pool 字段） → 风控/配额/模拟盘/推送
```

- `build_decision_chain` 已接受 `board_map`，只需再接受 `pool_filter: set[str] | None`：进入 combine 前把 `ml_scores/features` 过滤成该池，`top_k`/`max_star_frac`/`max_positions`/`position_frac` 从 `signals.pools.<pool>` 段取覆盖值。
- 配置面（新增，向后兼容）：
  ```yaml
  signals:
    pools:
      star:   {boards: ["688","689"], top_k_recommend: 2, max_positions: 3, position_frac: 0.04, max_industry_frac: 0.5}
      main:   {boards: ["600","601","603","605","000","001","002","003"], top_k_recommend: 3, max_positions: 5, position_frac: 0.05}
  ```
  老的 `top_k_recommend`/`max_star_frac` 保留为"不分池"时的默认 → 现有回测/回放结果可复现。
- 风控（`apply_risk_rules`）**不分池**：退出规则对持仓一视同仁；`enforce_portfolio_caps` 用合并后的 meta 算行业/总数上限，但 `max_positions` 按池拆分（star 3 + main 5 = 8，与现状等价）。
- 落库：`signal`/`recommendation` 增加 `pool` 列（或写进 `reasons_json`），面板按池过滤。

**(2) 模型按板块区分（回答"模型加载如何按板块区分"）**

三条路，按代价排序：

1. **不拆模型（先做）**：特征里已有 `f_board_star` 等板块旗标（`pipeline.py:163-176` 的 `_add_board_flags`），模型本身能条件化；分池只在决策层。这是零成本方案，且能立刻验证"分池"到底带来多少收益差异。
2. **分池 rank 标准化（推荐第二步）**：`board_pool_normalize` 已在 combine 内做池内分位；把 `max_star_frac` 的硬配额换成"池内独立 top-k"后，模型无需改动，双轨的效果就已经体现。
3. **分池模型（真需要时）**：`model_registry` 增 `pool` 列（现有 `regime` 列是同构先例），`store.latest_model(kind, regime, pool)` 加参数；`MlStage` 按"池 → 共用模型优先级"选择，`auto_ensemble_k` 在池内取最近 K 个。代价：训练 ×2、注册表/面板/回放（`walk_forward.model_for_date_regime`）都要加维度——**建议等到 1/2 步验证有超额收益后再做**。

**(3) 锁与进度文件如何共存**

- **B 方案（单周期）**：完全沿用现状——`cycle.lock` 一把、`cycle_progress.json` 一个。唯一改动是把 `pool` 写进 phase 名：`聚合[star] 85%` / `聚合[main] 85%`，面板零改动即可看到两段。progress 的 `run_id` 不变，`read_progress` 兼容。
- **A 方案（若最终坚持两次）**：至少要做到
  - 锁名分池：`cycle_star.lock` / `cycle_main.lock`（`task_lock.acquire_task_lock(dir, "cycle_star")`），**并新增一把 `feature.lock` 串行化特征阶段**，避免两个周期同时抢 8GB；
  - 进度分池：`TASKS` 扩为 `("cycle","cycle_star","cycle_main","backtest","train","replay")`，面板 `_task_progress_ui` 并列展示；
  - 调度 job_id 分池（`intraday_0935_star`），`specs.py` 按 `signals.pools` 生成；
  - **代价明确**：8 个盘中时刻 × 2 = 16 个 job，任一失败即半套推荐，且每日 LLM 预算 `daily_budget_rmb` 会被两次池各自熔断判定（需要改成共享计数）。

**(4) 必须先后顺序（否则拆了也是坑）**

1. P0-1 估值窗口（否则每周期 6-8GB，拆两个池就是把 OOM 概率 ×2）；
2. P0-2 锁超时 + 心跳（否则任一池卡死会拖垮整条链）；
3. `board_pool_normalize` 与 `max_star_frac` 的语义梳理（现在一个是池内归一、一个是跨池配额，注释互相矛盾）；
4. 再动 `signals.pools` 配置面与 `build_decision_chain(pool=…)`；
5. 最后才考虑 `model_registry.pool`。

---

## 附录 A：本次审计的取证命令（可复现）

```powershell
# 只读盘点生产库（务必 mode=ro）
D:\ai-quant-data\venv\Scripts\python.exe -c "import sqlite3;c=sqlite3.connect(r'file:E:\aiq-portable\data\aiq.db?mode=ro',uri=True);print(c.execute('select count(*) from daily_valuation').fetchone())"

# 生产日志考古（GBK/UTF-8 混合，用 bytes 解码）
D:\ai-quant-data\venv\Scripts\python.exe -c "raw=open(r'E:\aiq-portable\data\logs\aiq.log','rb').read();t=raw.decode('utf-8','replace');print(t.count('MemoryError'))"

# 配置键 → 消费方矩阵 / 反向矩阵 / 幽灵键
D:\ai-quant-data\venv\Scripts\python.exe E:\ai-quant\research\_audit_E\key_matrix.py
D:\ai-quant-data\venv\Scripts\python.exe E:\ai-quant\research\_audit_E\reverse_matrix.py
D:\ai-quant-data\venv\Scripts\python.exe E:\ai-quant\research\_audit_E\ghost_keys.py

# 周期时刻生成（当前配置 → 8 个时刻）
D:\ai-quant-data\venv\Scripts\python.exe -c "import sys;sys.path.insert(0,r'E:\ai-quant');from aiq.pipeline.auto import resolve_intraday_times;print(resolve_intraday_times({'schedule':{'intraday_interval_minutes':30,'intraday_times':[]}}))"
```

**审计过程中的一次误操作（记录在案）**：为验证 watchdog `execv` 的 argv 行为，我调用了 `aiq.cli.main()`，因 `main(argv=None)` 读取 `sys.argv[1:]` 而**意外启动了一个开发配置的调度器**（23:35:06–23:37:03，dev 库 D 盘，未触发任何作业）。已 `job_kill` 终止，并删除了它写下的 `D:\ai-quant-data\scheduler.pid`（pid 29152，进程已死）。生产目录未被触碰。

## 附录 B：与 HANDOFF/ADDENDUM 记载的对应关系

| HANDOFF 记载 | 本次核验结论 |
|---|---|
| "挂死 cycle 不清锁 → 新 cycle 全部秒退" | **仍存在**（P0-2），并有 9-30 生产实证 |
| "spawn 的 cycle stdout=DEVNULL，崩溃静默" | **仍存在**（P0-3，`simple.py:161-162`） |
| "APScheduler 在冻结 exe 不可靠 → 自研 SimpleScheduler" | 属实；但 APScheduler 版代码未删，且**测试只测它**（P2-19） |
| ADDENDUM "venv 直跑不设 AIQ_CONFIG 读开发库" | **代码层无防护**（P0-3 第二半），只靠 SOP 纪律 |
| ADDENDUM #10 "pid_alive 应校验进程名" | **未修**（三份拷贝都只 OpenProcess） |
| ADDENDUM #12 "aiq.log 断流、看门狗未触发" | 9-30 再次复现；机制上可解释（看门狗只看主循环 tick，不看日志/子进程），且 `execv` 在 exe 形态本身就是坏的（P1-5） |
| ADDENDUM #14 "夜间任务分裂" | **未统一**：4 个训练入口（5.1） |
| SLIM_PLAN "第二期分块计算" | 特征**输出侧**已分块（400 只/块），**输入侧**仍整份物化（6.4-3）；估值表是最大缺口 |
