# P0 修复报告：周期 OOM 与静默失败（特征内存 / ML 静默 / 周期锁 / 窗口语义）

> 项目：`E:\ai-quant`（git `main`，基线 `8b76f4f`，**未 commit**）
> 依据：`docs/audit_20261022/E_pipeline.md` §4（P0-1/P0-2/P0-3/P0-4）+ §6（OOM 实证）
> 环境：`D:\ai-quant-data\venv\Scripts\python.exe`（3.12 / pandas 3.0.5）
> 生产库：只读打开（`file:E:/aiq-portable/data/aiq.db?mode=ro`, uri=True）；未写库、未启停进程、未跑完整周期。

---

## 0. 一页结论

| # | 缺陷 | 修法（落地文件） | 状态 |
|---|---|---|---|
| P0-1 | 特征阶段两次全表拉 `daily_valuation`（6,560,728 行）→ 单周期 6–8GB，9-30 卡死真因 | 两处都加 `[asof-N, asof]` 窗口；PB 分位窗口 = `ml.valuation_window_years`（缺省 3 年）；`load_valuation_many` 新签名 + `TypeError` 兜底 SQL（`stages/features.py`） | ✅ |
| P0-4 | `stages/ml.py` 非致命异常 → predictions 空 → 聚合照跑 → `apply_risk_rules` 持仓失明，而 `cycle_log=ok` | `run_cycle` 在 `run_stages` 之后加不变量：`ctx.features` 空 或 `ctx.predictions` 空 → `status=error` + 明确 phase 写 error（`pipeline/cycle.py`） | ✅ |
| P0-2 | 周期锁只判 PID 存活，无 TTL/无心跳；生产 `cycle.lock`=40972 至今残留；`skip_overlap` 不落库 | 锁改 JSON `{pid,cycle_id,phase,started_at,heartbeat}`，兼容旧纯 pid 文本；TTL `schedule.cycle_lock_ttl_minutes`（缺省 45）判僵尸锁抢占并记 WARNING；每阶段 + 每次进度写入刷新心跳；`skip_overlap` 写 `cycle_log`（`pipeline/cycle.py`） | ✅ |
| P0-1b | `_build_ind_state` 窗口语义：`fund_flow_daily` 有下界无上界、`commodity_daily` 无窗口、`daily_valuation` 无窗口 | 四类查询全部 `trade_date >= lo AND trade_date <= asof`；commodity 无下界（仅 1,391 行）但有 asof 上界并注释确认；**所有上界 = asof，无一处用 wall-clock today** | ✅ |

**实测（生产库只读探针，`research/_impl_mem/probe_valuation_window.py`）**：特征阶段两处估值取数
**6,551,564 + 2,406,396 行 ≈ 2,490 MB/周期 → 387,613 + 1,601,560 行 ≈ 427 MB/周期**
（**少读约 2.06 GB/周期**，主路径 16.9×）。

---

## 1. P0-1 特征阶段内存爆炸

### 1.1 问题（审计 §4 P0-1 / §6）

`aiq/pipeline/stages/features.py` 每个 30 分钟周期两次全表拉 `daily_valuation`
（生产 **6,560,728 行**）：

1. 第 142 行 `ctx.store.load_valuation_many(list(ctx.universe), dv)` —— 无时间窗口；
2. 第 71-79 行 `_build_ind_state` 的 `SELECT ... FROM daily_valuation WHERE pb_mrq IS NOT NULL`
   —— 无时间窗口（第二次全表）。

与 `bars_bulk_map`（600 天窗口 ≈ 160 万行）叠加后逼近 16GB 机器的 commit limit：
9-15 / 9-16 / 9-24 三次 `MemoryError`；9-30 13:02:33 打完 asof 日志后本周期再无一行输出，
`cycle_progress` 停在 `pct=8`。

### 1.2 修法

`aiq/pipeline/stages/features.py`：

- 新增窗口工具 `_asof_hi(asof)` / `_asof_lo(asof, days)` / `_valuation_window_years(cfg)`；
  **上界一律 `asof`**（FeatureStage 已按"数据末日 + 行数<1000 回退"算出 asof，凌晨 force
  周期 / asof 回退时用 today 会引入未来行 = 未来函数）。
- 新增 `_load_valuation_window(ctx, asof)`：
  - 优先 `store.load_valuation_many(syms, dv, start=asof-120d, end=asof)`；
    数据层任务已并行落地该新签名（`aiq/data/sqlite_store.py:479`，
    `start`/`end` 闭区间、可为 None），**生产走首选路径**；
  - `TypeError`（新签名尚未落地）→ `_load_valuation_window_raw` 自拼带窗口 SQL
    （400 只/块，防 SQLite 变量上限），留 `TODO(P0-1)` 注释；这是防御分支，
    测试 `test_valuation_load_falls_back_when_store_has_no_window` 锁住它不腐化。
  - 窗口 120 自然日：`compute_features` 用 `min_date=asof-10d` 计算、再切片到 asof 当日，
    pe/pb 走 `ffill` 只需前置种子；对半月频估值有 ~8 个种子点（余量充分）。
- `_build_ind_state` 的 PB 分位窗口改为 `asof - 365*valuation_window_years`（缺省 3 年
  ≈500 交易日 > `rolling(250, min_periods=120)`，尾部取值与全历史一致——见 §3.4 实测）。

### 1.3 顺带修掉的一个静默坑（pandas 3.0.5）

`pd.DataFrame(list[sqlite3.Row])` 在 pandas 3.0.5 得到的是 **整数列 0/1**（实测），
若数据层把 `load_valuation_many` 改成直接返回 `sqlite3.Row`，`_add_valuation` 的
`v["trade_date"]` 会 KeyError → 整块被吞成"估值特征全 NaN"（静默）。
故 FeatureStage 现在按首行类型判断，非 dict 行先 `dict(r)` 再建 DataFrame。

---

## 2. P0-4 ML 失败必须可区分（`aiq/pipeline/cycle.py`）

`stages/ml.py` 是非致命阶段：`ctx.store.latest_model` / `registry.resolve_model_path` /
集成成员查询等任何非 `CycleFatal` 异常都只 warning 后继续 → `ctx.predictions` 空 →
聚合照跑 → `signals/risk_rules.py:92` 的 `for r in recs` 零迭代 → **持仓止损/止盈整体失明**，
而 `cycle_log` 仍记 `ok`。

`run_stages` 之后新增 `_enforce_stage_invariants(ctx, prog)`：

- `ctx.features` 无行 → `status=error`，`prog("特征", 100, ..., status="error")`；
- `ctx.predictions` 为空 → `status=error`，`prog("ML 推理", 100, ..., status="error")`；
  错误文案明确写"features N 行，predictions 为空——聚合将无候选且持仓风控失明"。

之后走既有的 error 收尾：`cycle_log.status=error` + error 详情。**不再可能静默 ok。**
（`MlStage.fatal = True` 是正解，但 `stages/ml.py` 属他人文件；本校验是编排层兜底，两者不冲突。）

---

## 3. P0-2 周期锁 TTL / 心跳（`aiq/pipeline/cycle.py`）

| 项 | 原实现 | 现实现 |
|---|---|---|
| 锁内容 | 纯 pid 文本 | JSON `{pid, cycle_id, phase, started_at, heartbeat}`（原子写 tmp+replace）；**兼容旧纯 pid 文本**（读不出时间戳则用文件 mtime 作心跳） |
| 判活 | 仅 `_pid_alive(pid)` | PID 存活 **且** 心跳龄 ≤ TTL 才阻塞；否则判僵尸锁抢占（WARNING） |
| TTL | 无 | `cfg.get("schedule", {}).get("cycle_lock_ttl_minutes", 45)`（非法值回退 45） |
| 心跳 | 无 | 每阶段进入/结束（`_HeartbeatStage` 包装 `run_stages`）+ 每次 `prog()` 写入时刷新；只刷新本进程持有的锁 |
| skip_overlap | 只覆盖 progress，不落库 | `store.log_cycle(..., status="skip_overlap")` + WARNING |

抢占分支全部留 WARNING（僵尸/残留/本进程残留/内容不可识别），生产可观测。

---

## 4. 只读探针实测：修复前后从估值表读取的行数

脚本：`research/_impl_mem/probe_valuation_window.py`（`mode=ro`，只 COUNT/抽样测量，不物化大表）
结果：`research/_impl_mem/probe_result.json`

数据库事实：`daily_valuation` **6,560,728 行**（5,917 只 × 1,904 天，`data_version` 仅 `v1`）；
`instrument` 5,533 行（全部有行业）。`asof` 取 `MAX(daily_bar.trade_date)` = **2026-10-22**。

### 4.1 行数对比（核心证据）

| 取数点 | 修复前（无窗口） | 修复后（窗口） | 降幅 |
|---|---|---|---|
| `load_valuation_many`（FeatureStage） | **6,551,564** 行 | **387,613** 行（2026-06-24 ~ asof） | **16.9×** |
| `_build_ind_state` pb 分位 | **2,406,396** 行 | **1,601,560** 行（2023-10-23 ~ asof，3 年） | 1.5× |
| 合计 | 8,957,960 行 | 1,989,173 行 | 4.5× |

事故当日口径（`asof=2026-09-30`）：路径 1 `6,551,564 → 481,965` 行；路径 2 `2,406,396 → 1,625,426` 行。

### 4.2 内存估算（tracemalloc 实测单行字节 × 行数）

| 取数点 | 修复前 | 修复后 | 省 |
|---|---|---|---|
| `load_valuation_many`（list[dict] 280.9 B + 逐 symbol DataFrame 43.7 B = 324.6 B/行） | 2,028.2 MB | 120.0 MB | **1,908.2 MB** |
| `_build_ind_state` pb（list[dict] 192.9 B + DataFrame 8.2 B = 201.1 B/行） | 461.5 MB | 307.2 MB | 154.4 MB |
| **两处合计（峰值口径）** | **2,489.7 MB** | **427.2 MB** | **2,062.6 MB** |

> 口径说明：`store.query()` 先返回 `list[dict]`，随后 `pd.DataFrame(rows)`；转换期两结构共存，
> 故按"和"计。共享字符串只计一次 → 偏保守。审计 §6 的"单周期 6–8GB"是整周期峰值
> （含 bars/特征拼接/模型），本表只覆盖这两处估值取数。

### 4.3 EXPLAIN QUERY PLAN

```
路径 1 旧：SEARCH daily_valuation USING INDEX sqlite_autoindex_daily_valuation_1 (symbol=?)
路径 1 新：SEARCH daily_valuation USING INDEX sqlite_autoindex_daily_valuation_1 (symbol=? AND trade_date>? AND trade_date<?)
路径 2 旧：SCAN daily_valuation
路径 2 新：SCAN daily_valuation          ← 仍全表扫描（无 trade_date 索引，PK=(symbol,trade_date,data_version)）
```

- 路径 1 是 `symbol IN (...) AND data_version=?` 查询，PK 前导列 `symbol` 命中，
  新增 `trade_date` 范围直接在同一索引上收窄 → 只回表 38.8 万行（计数耗时 923 → 106 ms）。
- 路径 2 无 symbol 约束 → 只能 `SCAN`：**行数/memory 降了，扫描量没降**。
  若要再降，建议给 `daily_valuation(trade_date)` 建索引，或按审计建议落一张
  `industry_pb_pct` 预计算表（属数据层/他人文件，见 §6 待办）。

### 4.4 语义一致性（防"修了内存、改了特征"）

`f_ind_pb_pct`：取生产 3 个最大行业（机械设备 / 基础化工 / 汽车），
**全历史口径 351,027 行 vs 3 年窗口 240,576 行**，比对最后 20 个交易日的
`(日期 × 行业)` 共 **60 个单元格**：

- `max |diff| = 0.0`，NaN 错位 **0** → 3 年窗口不改变当日分位值（`rolling(250)` 只用尾部窗口）。

### 4.5 窗口长度敏感度

| 路径 1 窗口 | 行数 | 峰值 |
|---|---|---|
| 30d | 12,642 | 3.9 MB |
| 60d | 130,969 | 40.5 MB |
| **120d（采用）** | **387,613** | **120.0 MB** |

| PB 分位窗口 | 行数 | 峰值 |
|---|---|---|
| 1y | 737,117 | 141.4 MB |
| 2y | 1,207,626 | 231.6 MB |
| **3y（缺省）** | **1,601,560** | **307.2 MB** |
| 5y | 2,320,821 | 445.1 MB |

---

## 5. 测试

```
& 'D:\ai-quant-data\venv\Scripts\python.exe' -m pytest tests -q
```

- 新增 `tests/test_cycle_lock.py`（11 项）：活锁不抢占、僵尸锁（PID 活但心跳停 > TTL）抢占且记
  WARNING、死 PID 抢占、旧格式纯 pid 可读（活 pid 阻塞 / mtime 超 TTL 可抢）、心跳刷新不动
  `started_at`、`_HeartbeatStage` 每阶段两次心跳、`skip_overlap` 落 `cycle_log`、
  P0-4 三条（ML 静默失败 → error、特征空 → error、健康周期仍 ok 且释放锁）。
- 扩充 `tests/test_bars_lookback.py`（+5 项）：估值加载必须传 `[asof-120d, asof]`、
  数据层无 `start/end` 时兜底 SQL 也带两侧窗口、`_build_ind_state` 四条查询上界均为 asof
  且 pb 下界跟 `ml.valuation_window_years`、缺省年数 3 且非法值回退 3、
  **真库**校验兜底 SQL 只回窗口内且 ≤ asof 的行。

结果（2026-10-23 00:15，多人并发改同一工作树时的快照）：

- **我负责的 18 项全绿**：`pytest tests/test_cycle_lock.py tests/test_bars_lookback.py -q`
  → `18 passed`；
- **特征/周期相关既有回归全绿**（43 项）：`test_cycle_lock, test_bars_lookback,
  test_stage_fatal, test_progress, test_valuation_daily, test_feature_contract,
  test_decision_asof, test_industry_momentum, test_flow_features, test_fundamental_asof`
  → `43 passed`；
- **全量 `pytest tests -q`：269 passed / 4 failed**，4 项失败**全部落在我未触碰的文件**
  （并发任务在途修改）：
  - `tests/test_aggregator.py::test_normalize_pool_*`（`aiq/signals/decision.py` 在改）；
  - `tests/test_config_cache.py::test_signals_config_defaults`（单独跑 **headd 通过**，
    是并发改 `config_schema.py` / `config.yaml` 期间的抖动）；
  - `tests/test_walk_forward.py::test_predict_walk_forward_segments`
    （`aiq/ml/walk_forward.py` 的 m1 模型解析，在改）。

> 说明：本工作树同时有多个任务在改 `aiq/ml/**`、`aiq/signals/**`、`aiq/config_schema.py`、
> `config/config.yaml` 等文件，全量测试计数/结果在几分钟内就会变（本次会话中已从
> 214→255→273 项变化）。我的 3 个源码文件 + 3 个测试文件与这些失败无交集。

---

## 6. 需 Lead 跟进（不在我文件范围）

1. **两个新配置键需要 schema 认领，否则 yaml 写了也无效**（`aiq/config_schema.py` 非我文件）：
   - `schedule.cycle_lock_ttl_minutes`（`ScheduleConfig`）
   - `ml.valuation_window_years`（`MlConfig`）

   `validate_config` 只对已声明字段 `model_dump()`，未声明键会被**警告后丢弃** → 代码只能
   走缺省 45/3。**必须同时加 schema 字段 + `config/config.yaml`（及生产
   `E:\aiq-portable\config\config.yaml`）两处**，否则"可配置"是假的。
2. `aiq/pipeline/bt_data.py:54` 仍无窗口调用 `load_valuation_many`（离线回测数据准备，
   非 30 分钟周期路径）；`aiq/pipeline/train.py:277` 已由另一任务加上窗口。
3. 路径 2 仍 `SCAN daily_valuation`：若要再降扫描量，加 `daily_valuation(trade_date)` 索引
   或落 `industry_pb_pct` 预计算表。
4. `MlStage.fatal = True`（`aiq/pipeline/stages/ml.py`）已由另一任务落地，是 P0-4 的正解；
   本次编排层不变量校验是**第二道闸**（覆盖"任何非致命阶段把 predictions 弄空"的场景，
   例如以后新增的 stage），两者不冲突。注意副作用：ML 失败后周期整体 error（无推荐），
   若担心 DB 抖动导致每 30 分钟 error 告警，可另配"连续 K 次 error 才告警"。
5. 单个 stage 若耗时超过 TTL（45 分钟），仍可能被下一次周期判僵尸锁抢占；当前心跳粒度是
   "每阶段 + 每次进度写入"。若特征阶段未来再变长，建议把 TTL 调大或加独立心跳线程。
