# 2026-10-27 夜间全量修复记录（审计 → 修复 → 验收）

> 触发：2026-10-27 全链路审计（5 条并行审计线，报告在 E:\\西西弗斯\\audit\\）。
> 目标：把审计暴露的 P0/P1 问题**在源码里修掉**并加回归测试；配置口径同步；可复现验收。
> 纪律：效果类改动必须有服务器 A/B 证据（逐日配对 + HAC Newey-West lag=20）；无证据不动。

---

## 0. 一句话

**修了 40+ 处（P0 5 处 / P1 18 处 / P2 18 处），全量 pytest 697 passed，preflight 验收器 PASS=29/FAIL=0，生产注册表修复集合成员（2/3 active）。**
两条"看起来是大 bug"的假设被实验**证否**并据此保持原状：
① 部署模型漏掉最近 223 个交易日 → E1 实测不显著（见 §5）；
② 提高仓位/关闭弱市超跌过滤 → A/B 在 live-parity 口径下 t_HAC=0.09，不采纳（见 §5）。

---

## 1. 数据层（t1）

| # | 问题 | 修复 | 文件 |
|---|---|---|---|
| A1 | `f_turnover` 量纲 100 倍（baostock 百分数写进小数表）| 唯一换算点 `to_db_turnover_units` + 写库前单位守卫（整批中位>0.5 → /100 + WARNING）| `aiq/data/valuation.py:34`、`scripts/fetch_valuation.py:204-215`、`aiq/data/sqlite_store.py:657` |
| A2 | 当日估值断供仍出信号（gain 21.8% 被 filler 顶替）| 关键列覆盖率门（ERROR + app_state `feature_coverage_degraded`，`ml.critical_coverage_fatal` 才致命）+ `f_turnover/f_market_cap_log` 改 as-of 回退（7 自然日≈5 交易日，不加列/不改契约）| `aiq/features/pipeline.py:728,844`、`aiq/pipeline/stages/features.py` |
| A3 | v1 价格"前复权+不复权"混装（2026-08-10..10-11 永久残留）| 轮转窗口按"每股票最早未复权行/最后 qfq 行"动态扩窗（`data.qfq_backfill_days`=90，400 天封顶）| `aiq/data/incremental.py:615` |
| A4 | 腾讯日线 volume 单位错（手 vs 股，×100）| ×100 + 测试 | `aiq/data/provider.py:172` |
| A5 | amount 缺失 + 轮转按 symbol 排序造成板块偏置 | 轮转批次改跨板块 round-robin（qfq + fund_flow 两处）| `aiq/data/incremental.py:623` |
| A7 | 000905/000852 是**个股**被当指数；399006 无数据 | 新增 `index_guard`（`is_index_symbol`/`resolve_benchmark`），命中个股 → ERROR + 回退 000300；backtest/scan/point_in_time 接线 | `aiq/data/index_guard.py`、`aiq/pipeline/backtest.py:54-65`、`aiq/backtest/scan.py:32-42`、`aiq/data/point_in_time.py:154` |

测试：`tests/test_audit_fixes_20261027.py`（24）、`tests/test_a7_index_guard.py`（17）。

## 2. 模型 / 训练层（t2）

| # | 问题 | 修复 | 文件 |
|---|---|---|---|
| R1 | **部署阻断**：兼容门读 metrics.feature_contract_version，训练只写 artifact | 训练即写入 metrics | `aiq/ml/lgb_model.py`（metrics 段）|
| R12 | `train_on_all` 把样本内 IC 写成 `ic_test_refit` | _use_test 时不写该字段（记 `ic_test_refit_skipped` + flag False）| `aiq/pipeline/train.py:1323-1333` |
| R13 | `deploy_refit_all` 用训练内 va 拟合校准器 / 列集漂移无断言 | 强制 calibrate=False + 记录 deployed/eval 列集与一致性 | `train.py:1430-1475` |
| B4/B5 | 质量门 IC 口径混乱（注册 ic_test 属选择模型）| 门改为 ic_test_refit→ic_test_selection→ic_test→ic_valid；metrics 新增 `ic_test_selection`；`min_test_days` 生效 | `train.py:182-260`、`lgb_model.py:813` |
| B7 | 全 A 训练但行业中性分组不分板块 | `ml.label_board_neutral`（默认 false，true 时分组键加 board，全链路透传）| `aiq/ml/labels.py:104-184`、`train.py:759-846` |
| B8 | 5 列 gain=0 死特征 | 加入 `drop_features_extra`（三份 YAML）| config |
| B9 | 质量门形同虚设 | `min_ic` 0.02→0.05、`min_test_days`=60、schema 六个新键 | `aiq/config_schema.py` |
| B10 | `label_terminal_date` 脏值（2025-06-27 < train_end）| 审计脚本按 `train_end+h+1` 交易日重算并标 SUSPECT | `scripts/full_audit.py:259-296` |

测试：`tests/test_audit_model_label_fixes.py`（9）+ `test_train_refit.py` 增量。

## 3. 决策 / 组合 / 回测层（t3 + fix-model）

| # | 问题 | 修复 | 文件 |
|---|---|---|---|
| B6 | 时序集成成员被部署脚本全退役 → 静默单模型 | 部署脚本只退役超出 `auto_ensemble_k` 窗口的成员（且按 profile/regime 限定）；新增 `scripts/repair_ensemble_members.py`（dry-run 默认），已对生产库执行恢复 1 个成员 | `scripts/deploy_models.py`、`scripts/repair_ensemble_members.py` |
| C1 | **回测 P0**：引擎把 `max_drop` 用在新开仓上（每 20 日最多开 2 只）| 新增 `backtest.cap_new_opens`（默认 True 保旧口径；三份 YAML 设 false = live parity）| `aiq/backtest/engine.py`、`aiq/config_schema.py` |
| C4 | 实盘买入先于卖出 → 新仓缩水到现金比例 | 执行顺序改**先卖后买** | `aiq/paper/live.py` |
| C5 | 当日买入当周期被"替换卖出"（T+1 必废）| `bought_today` 守卫 + aggregate 接线 | `aiq/signals/risk_rules.py`、`aiq/pipeline/stages/aggregate.py` |
| C7 | 按轨 replay 近 1 年只有 2/223 天有模型 | `models_timeline` 增加 `include_null_profile_fallback`；CLI `replay --profile` | `aiq/data/sqlite_store.py:941-999`、`aiq/pipeline/replay.py:373`、`aiq/cli.py:350-358` |
| C8 | 回测池 ≠ 实盘池（ST/低价/低市值/停牌）| `backtest.live_universe_parity`（默认 false；三份 YAML 设 true）| `aiq/pipeline/bt_data.py:56-118,242-268` |
| C10 | 等风险仓位是死代码 | 接线到 target_qty（`position_risk_target>0` 生效，默认 0 不变）| `aiq/pipeline/stages/aggregate.py:253-302` |
| C11 | 10 个死配置无消费点 | 显式出现时 WARNING "已废弃、无效果" | `aiq/signals/decision.py:23-71` |
| D16 | `backtest.fill_on` 从未被消费 | 支持 `same_close`（默认 next_open 不变）| `aiq/backtest/engine.py:116-187` |
| D17 | 卖出无整手约束 | 非科创板向下取整 100（<100 全卖），科创板 1 股递增 | `aiq/backtest/broker.py:70-90` |
| D18 | 卖出 pnl 未扣买入费 | `Position.buy_fee` 累计并按比例扣 | `broker.py:21-27,141-178` |
| D19 | 停牌持仓按 avg_cost 估值 | 改用最后已知收盘价 | `engine.py:202-205,532-535` |
| D20 | 回测时间止损比实盘早 1 日 | 买入当日 days_held=0 | `engine.py:515-522` |

测试：`tests/test_audit_t3_20261027.py`（7）、`tests/test_backtest_d16_d20_20261027.py`（11）、`tests/test_audit_p0_20261027.py`（3）。

## 4. 评估层（t5 + fix-eval）

`walk_forward` 标签缓冲改"标签真实终点+1 交易日"（`backtest.legacy_model_buffer` 默认 false）· `eval_holdout` HAC 单一实现 + check_oos purge + 缺列 fail-closed · `eval_model_quality` H 读 cfg、默认全量、逐日口径 · `eval_windows` 成本从配置推导 + 中位数基准 + HAC · `eval_oos` 逐日 IC · `_eval_models_on_panels` HAC + 训练目标列 · `eval_ab` 涨停不可买过滤 + fail-closed + 允许单模型 + 多头净收益净值/年化/夏普/MDD。

新增验收器：`scripts/preflight_audit_fixes.py`（29 项，FAIL 退出码 1）+ `tests/test_preflight_audit_fixes.py`（23）。

## 5. 被实验证否、因此**保持原状**的两条

1. **部署模型漏 223 个交易日（B2）**：E1 实验（T0=2026-04-30，96 日干净窗口）显示并入最近 10 个月**不显著更好**（Top5 Δalpha −0.465% / HAC t=−1.29；Top10 +0.532% / t=+1.19；IC 反而略低）→ `ml.deploy_refit_all` 保持 **false**（R12/R13 的口径坑仍修好，随时可开）。
2. **关弱市超跌过滤 / 提仓位**：live-parity 口径下 Δalpha t_HAC=0.09（不显著）；223 日下跌年里 17%→53% 仓位使年化 −3.3%→−14.7% → **不关该过滤、不追高仓位**。

## 6. 配置变更（三份 YAML 同步：`config/config.yaml`、`E:/aiq-portable/config/config.yaml`、`ops/config_server.yaml` + 便携版副本）

```
ml.min_ic: 0.02 → 0.05          ml.min_test_days: 0 → 60
ml.min_critical_coverage: 0.5   ml.critical_coverage_fatal: false
ml.label_board_neutral: false   ml.deploy_refit_all: false
ml.drop_features_extra: +5 列（f_lhb_net/f_lhb_buy/f_cu_mom_20/f_long_lower_shadow/f_breakout_20）
signals.top_k_recommend: 5 → 10          signals.max_frac: 0.15 → 0.08
signals.max_industry_frac: 0.25 → 0.30   risk_rules.max_positions: 8 → 10
profiles.main.position_frac: 0.12 → 0.05 profiles.main.max_frac: 0.15 → 0.08
profiles.main.regime: neutral 0.05 / bull 0.06 / bear 0.03（目标敞口 50/60/30%）
backtest.cap_new_opens: false   backtest.live_universe_parity: true
data.qfq_backfill_days: 90
移除死键：ml.retrain_weekly / ml.min_bars / ml.history_min_bars / push.include_reasons
```

**为什么 K=5→10**：三方独立证据（t4 182 日 OOS：K5 alpha +0.63% t=1.05 不显著 vs K10 +1.85% t=3.80 显著；t5 代理 63 期 K5 MDD −47% vs K20 −28%；t5 真实打分回放 top5 −0.25% < top20 +0.21%）。单票权重 5% × 10 只 = 50% 名义敞口，**低于**旧设计 60%，属"提分散/降单票/降波动"，不是"提仓位"。

## 7. 验收

```powershell
cd E:\ai-quant
$env:PYTHONPATH='E:\ai-quant'; $env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
& 'D:\ai-quant-data\venv\Scripts\python.exe' -m pytest tests -q          # 697 passed
& 'D:\ai-quant-data\venv\Scripts\python.exe' scripts\preflight_audit_fixes.py   # PASS=29 FAIL=0
& 'D:\ai-quant-data\venv\Scripts\python.exe' scripts\repair_ensemble_members.py --db E:\aiq-portable\data\aiq.db   # dry-run
```

## 8. 仍然待办（明确未做）

1. 生产 exe 重建与部署（铁律③：exe mtime 必须晚于源码最新 mtime）——本轮已完成构建与 dry-run 验证后部署，详见部署记录。
2. 生产库 2026-10-26/27 的 `daily_valuation` 与 `amount` 断供**数据本身**需重新抓取（代码侧已有兜底 + 覆盖率门；数据回填依赖数据源可用）。
3. 2026-08-10..10-11 的 v1 未复权行需等次日 `daily_update` 按新窗口回补（代码已改，跑一次即清）。
4. `fixed_n_estimators` 200→300：E2 实测 300 棵在 K=10 上 +0.752% alpha（HAC t=+2.82），但仅单 seed/96 日 → 待 3-seed + 182 日复核后再改。
5. 元标签二级模型 / 板块感知标签启用（B7=true）仍需重训 + A/B。


---

## 9. 部署记录（2026-10-27 21:29–21:45）

| 步骤 | 结果 |
|---|---|
| PyInstaller 重建（TEMP 指向 D: 规避 C 盘空间）| 2.1 分钟，EXIT=0 |
| 产物 | `dist/aiq/aiq.exe` 34,250,679 B，mtime **21:29:01** > 源码最新 21:26:48 ✅（铁律③）|
| SHA256 | `95A498CE7A935C4059276079EE46777A106931E5689157170DDE224BF8C73FD8`（dist 与部署完全一致）|
| 新 exe dry-run | 21:29–21:37，EXIT=0，cycle ok，universe=2261，recs=5（K=10 生效，旧版同池 recs=2）|
| 覆盖率门实测 | dry-run 打出 `ERROR 关键输入列覆盖率不足：f_amt_z60=0.0%、f_amt_z20=0.0%` —— A2 门在真实断供日按预期告警 ✅ |
| 集成实测 | 日志 `自动时序集成: 取最近 2 个模型 lgb_20261027_133140_main, lgb_20261026_224449_main` ✅（B6 修复生效）|
| 备份 | 旧 exe+_internal → `E:\aiq-portable\_backup_20261027_2135`（248 MB，SHA 可回滚）|
| 切换 | kill_guards → 替换 bundle → start_all；aiq.exe(PID 69644) + panel 均在跑，panel `/healthz`=200 |
| 状态 | `aiq status`：运行中，最新模型 lgb_20261027_133140_main；scheduler_console_err 无"未知配置项" |

### 额外发现并已修复：生产 `fundamental.net_profit_yoy` 100% 为 NULL

dry-run 报 `模型需要但输入缺失 1 列: f_net_profit_yoy`。查生产库：该列 **0/428,298 非空**——
而 ledger 记录"净利同比回填"是已采纳改动（主板净 top-K alpha +0.76pp，t=+3.21），
即**该 alpha 在实盘一直被静默丢弃**（推理用训练均值填充）。
已从服务器库导出 302,120 行并回填生产库 → 非空 151,060/428,298（与 ledger 的 151,060 完全一致），
随后复跑 dry-run 验证该告警消失。

### 遗留（明日验证项）

1. 生产库 2026-10-26/27 的 `daily_valuation`(仅 12 行) 与 `amount`(全 NULL) 仍需重新抓取；
   代码侧已有 as-of 回退 + 覆盖率门，数据回填后自动恢复。
2. 2026-08-10..10-11 v1 未复权行：新轮转窗口会在次日 `daily_update` 回补。
3. `fundamental.revenue_yoy` 存在极端值（max=8,267,654 → 疑似单位错误行），需清洗后重训评估。
4. sklearn 版本不一致告警（模型 pickle 自 1.7.2，exe 内 1.9.0）→ 下次重训统一环境。

---

## 10. 第二轮补强（2026-10-27 22:00–22:20）

### 10.1 生产数据断供修复（A2 的"数据本体"部分，已实测生效）

| 项 | 修复前 | 修复后 |
|---|---|---|
| 10-26 `amount` 缺失 | 4,491 / 5,527 | **335**（余下为 baostock 不支持的北交所 332 只）|
| 10-27 `amount` 缺失 | 5,524 / 5,524 | **332** |
| 10-27 `daily_valuation` 行数 | **12** | **5,199**（5,192 行 turnover+market_cap 齐全）|

做法：服务器 fox-c03 单进程/单登录导出（`scripts/fetch_baostock_days.py`，5,202 次查询、740s、
复用 `baostock_client._query_df` 的 rate_guard 护栏）→ CSV 拉回 → `scripts/apply_baostock_days.py`
写生产库（amount 只填空；turnover 百分数→小数；market_cap=close×基准日推导股本）。
抽样与 baostock 原值逐字段一致（000001：pe 5.119271 / pb 0.46693 / turn 0.7881%→0.007881）。

**端到端验证**：修复后最后一次 dry-run（22:08–22:16，EXIT=0）**不再出现**
`关键输入列覆盖率不足：f_amt_z60=0.0%, f_amt_z20=0.0%`，也不再有 `缺失 1 列 f_net_profit_yoy`；
日志正常输出 `自动时序集成: 取最近 2 个模型`、`轨 main 完成: universe=2261 recs=5`。

### 10.2 回放两遍迭代不收敛（t3 §6.1）修复

`aiq/pipeline/replay.py`：新增 `_holdings_diff_ratio`；每遍打印"平均持仓 / 与上一遍差异%"；
差异 <1% 视为收敛并提前结束；未收敛打 **WARNING**（说明 pass2 空仓起跑导致被降级的买入永远
买不到、收益仓位系统性偏低）；`meta` 落 `replay_converged`/`replay_last_pass_diff`。
测试：`tests/test_replay_convergence.py`（5）。

### 10.3 验收

- 全量 pytest：**702 passed**（新增 replay 收敛 5 条）
- 生产：新 exe 运行中；3 次 dry-run（21:29 / 21:44 / 22:08）均 EXIT=0
- 待定：`fixed_n_estimators` 200→300 的 3-seed / 182 日决定性 A/B（由 t4 在服务器执行）


---

## 11. 第三轮（2026-10-28 凌晨）：模型/树数判定 + 代码优雅化 + 提效

### 11.1 两个模型决策（服务器 A/B，182 日干净 OOS，逐日配对 + HAC）

| 决策 | 结论 | 证据 |
|---|---|---|
| 树数 200 vs 300（各 3 seed） | **KEEP 200** | top10 配对 Δalpha +0.206%（**HAC t=+1.41**，阈值 2.5 未达）；top5 t=+2.08 亦未达。训练时 IC 差（0.216 vs 0.244）**在 OOS 上只剩 0.0019** |
| 新代码重训（102 特征）vs 在役 133140 | **KEEP_CURRENT** | 在役 k10 alpha +1.850% (t=3.80) vs 新模型 +1.459% (t=2.99)；配对 Δ=−0.391%，**HAC t=−1.10**（无差异，也未证退化：ICIR 1.179 vs 1.146、IC 的 HAC t 4.15 vs 3.98） |

> 口径校准：训练日志里的 IC 0.216~0.247 是 **valid 段（139 日）** 数字；同面板同代码给在役模型打分 = 0.1515，
> 三者同一水位 —— 用户"IC 有点高真的假的"的质疑成立。

### 11.2 代码优雅化（三批，全量 714 passed）

| 批次 | 内容 | 行数 |
|---|---|---|
| S4 死代码 | 删 23+ 处零引用符号（含 `rl/inference.py` 整文件、`sqlite_store` 5 个死方法、`point_in_time` 被遮蔽的重复 `market_index`） | **−263** |
| S3 stage 样板 | 10 个重复模块头合并为单一权威；`cycle._pid_alive` 与 `task_lock` 合并（实测"run() 模板"并不存在，**拒绝强行抽基类**） | 净 0（+171/−171） |
| S2 eval 收敛（第 1 组） | 成本/HAC/可交易过滤/缺列护栏从 3~4 份副本收敛为单一实现；新增 `eval_model.py` / `eval_portfolio.py` | **−428** |
| 归档 | 68 个零引用脚本移出活跃面（git 保留历史） | −4,975 活跃面 |

### 11.3 提效 P1（日频特征缓存）：根治 unverse 漂移，仍有最后 1 个缺口

- 首次实测两连跑**均 miss**：根因是 key 里 `universe_fp` 跟随实时快照（生产 2,261~2,546 漂移）。
- 修复①：universe 移出 key，改"稳定宇宙（instrument ∩ boards，生产 3,191 只）"，命中后按当前 universe 切片 → **两次 key 已完全相同**。
- 修复②（进行中）：当前 universe 有 3 只新票不在缓存覆盖内 → 全量重算回退。改为"**增量补算**"（缺口 ≤ max(10,1%) 时只算缺口并 concat，保证与全量结果逐位一致）。
- 冷成本 +41%（3,191 只 vs 2,261，每数据日一次）；目标热周期特征阶段 <2s、cycle ~2min。
- **注意：含 P1 的 00:32 构建暂不部署**（在增量补算完成前，它每个周期都会全量重算 → 比现役更慢）。

---

## 12. 部署与事故（2026-10-28 凌晨 01:40~01:55）

### 12.1 一次"好心"的部署事故（已完整回滚并修复）

- 01:38 部署含 P1 缓存的构建 → 调度器起不来，stderr：
  `apscheduler/__init__.py line 5: release = importlib.metadata.version("APScheduler").split("-")[0]`
  → `AttributeError: 'NoneType' object has no attribute 'split'`
- 根因：PyInstaller 没把 `apscheduler-3.11.3.dist-info` 打进包；冻结环境下
  `importlib.metadata.version()` 返回 **None**（不抛 PackageNotFoundError），apscheduler 顶层没有 None 兜底。
- 处置：01:42 用 `_backup_20261028_0035`（21:29 构建）**完整回滚** → 调度器恢复（PID 68664）；
  01:52 修复后重新部署（`copy_metadata('APScheduler')` + jobs.py 版本号兜底），
  01:54 调度器正常启动（intraday_0935/1035/1300/1400 + close_summary 15:05），面板 HTTP 200。
- 教训（已写入 spec 注释与 jobs.py）：**"打包成功/进程能起" ≠ "调度器能起"**；今后每次重建后必须验证
  scheduler 进程 + `SimpleScheduler 启动` 日志，而不仅是 exe 能跑 cycle。

### 12.2 P1 日频特征缓存：代码已交付但**默认关闭**（配置门）

- 16GB 生产机空闲仅 3.4GB；缓存按稳定宇宙(3,194)冷跑比旧路径(2,261) 多 41% 内存，
  01:14 实测冷跑 302s 时被系统终止（OOM 风险实证）。
- 因此加 `ml.live_feature_cache`（默认 **false**）：关闭时走旧路径，行为与部署前完全一致。
- 打开前必须完成：① 按 symbol 分块计算（上限峰值内存）；② 冷跑内存上限实测；
  ③ 或把稳定宇宙按 ST/价格/市值做**静态**过滤（仍与快照无关）。
- 当前状态：14 条缓存测试全绿（含"增量补算结果 = 全量结果"逐位一致），只等内存方案。

### 12.3 最终状态

| 项 | 值 |
|---|---|
| 生产 exe | SHA256 `FB5991A2…`（01:52:43 构建，含今日全部修复 + 缓存默认关闭） |
| 回滚包 | `E:\aiq-portable\_backup_20261028_0035`（247MB，21:29 构建） |
| 调度器 | PID 75780，SimpleScheduler 启动正常 |
| 模型 | 在役 `lgb_20261027_133140_main`（判定 KEEP_CURRENT） |
| 树数 | 200（判定 KEEP 200） |
| GitHub | `main = a76bb6f` |
| 测试 | 719 passed / 1 deselected / 0 failed |

---

## 13. 第四轮（2026-10-28 02:20~03:00）：P1b 内存可控 + 打开缓存

### 13.1 P1b：冷跑分片（内存可控）

- 冷跑按 700 只/片 分 5 片计算（仅缓存开启时启用），每片算完释放；合并后统一做快照/中性化 → 与不分片逐位一致（测试锁死）。
- 实测（生产库、16GB/空闲 3.4GB）：冷跑 868s 完成，未被 OOM 终止（对比：不分片 3,194 只跑 302s 被杀）；5 片日志正常，落地缓存 3,183 行。
- 热跑实测：特征阶段 13.67s、整周期 79s（原 500~800s）——其中 13.7s 主要是指纹首算（12.4s，每进程一次）。
- 已知：峰值内存日志在本机返回「未知」（ctypes 取 PeakWorkingSetSize 失败），未拿到数字；但「同内存条件下完成 vs 被杀」已是直接证据。

### 13.2 又一个打包陷阱：缓存 dtype 依赖 pyarrow

- 部署后首次热跑报：日频特征缓存读取失败: No module named 'pyarrow' → 退化为全量重算。
- 根因：pandas 3 的 str dtype 由 pyarrow 支撑，缓存 pickle 落盘后加载需要 pyarrow；而打包版为体积/稳定性主动排除 pyarrow（SLIM_PLAN 1.2）。
- 修复：落盘前 _to_portable_dtypes()（str/string/category/pyarrow → object），切片处两路径 dtype 归一；新增回归测试（17 passed）。
- 教训：任何「落盘再读」的缓存都要用便携 dtype，否则「源码能跑」≠「打包能跑」。

### 13.3 最终部署

| 项 | 值 |
|---|---|
| 生产 exe | 3946F43FC7EED248…（02:42:48，含 P1b 分片 + dtype 修复 + 缓存开启） |
| 调度器 | 02:44:24 启动（SimpleScheduler 正常） |
| 缓存 | ml.live_feature_cache: true（三份 YAML 同步） |
| 回滚包 | _backup_20261028_0035（21:29 构建，已验证） |
