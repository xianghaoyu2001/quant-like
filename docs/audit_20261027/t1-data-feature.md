# t1-data-feature 审计报告：数据接入 + 特征计算全链路

> 审计者：t1-data-feature（只读审计） · 时间：2026-10-27 19:45–21:35（Asia/Shanghai）
> 范围：`aiq/data/*`（sqlite_store / incremental / provider / point_in_time / valuation / industry / universe / events / sentiment_sources / baostock_client / rate_guard）、`aiq/features/*`（pipeline / technical / extra_factors / fundamental）、`aiq/pipeline/train.py`（特征装配）、`aiq/pipeline/stages/features.py`（实盘装配）
> 数据基线：服务器 `/home/xianghaoyu/aiq-data/aiq.db`（v1: 7,755,655 行 daily_bar，2020-01-02..2026-10-26）＋ 生产机 `E:\aiq-portable\data\aiq.db`（v1: 7,761,210 行，2020-01-02..2026-10-27，mtime 19:37）
> 纪律：未修改 `E:\ai-quant` / `E:\aiq-portable` 任何文件；服务器所有连接均为 `file:...?mode=ro`；复现脚本在 `~/aiq-lab/t1_*.py` 与本机 `E:\西西弗斯\lab\`。

---

## 0. 结论摘要（按严重度）

| # | 结论 | 严重度 |
|---|---|---|
| **1** | **f_turnover 在 2026-08-17–10-27 被写成"百分数"（历史是小数）→ 差 100 倍**。10-25 备份库实测 08/09/10 月均值 1.94/2.90/2.83（现库 0.030/0.029/0.029，已由数据重写修复）。这段时间**实盘推理**该列 ×100 后被 scaler+clip 压成常数，等于废掉全模型 **gain 第 2（11.68%）** 的特征；同期的 IC/alpha 评估结论不可信。**根因代码仍在**（`scripts/fetch_valuation.py --source baostock` 直接把 baostock `turn`（百分数）写进小数口径的表）→ 会复发。 | **P0** |
| **2** | **2026-10-27 当天 `daily_valuation` 只有 12 行（应为 ~5,500）**：东财快照被墙、baostock 兜底未进当时在跑的生产 exe → 19:23 周期里 `f_turnover`/`f_market_cap_log`（两列合计 gain 21.83%）对 2,261 只票**全 NaN → 填训练均值**。这不是历史问题，是**当前实盘正在发生**的输入失效；且无硬门禁，周期仍记 ok 并出信号。 | **P0** |
| **3** | **v1 收盘价仍是"前复权+不复权"混装**：2026-08-07 后主体是 `sina_raw`（不复权），轮转只重写最近 12 自然日 → 08-10..10-11 的未复权行永久残留；生产 10-26/10-27 单日 100% `sina_raw`。以 v2（单源 baostock_qfq）为基准：2026 年 v1 **|日收益|>21% 有 274 行 vs v2 10 行**；v1/v2 比价跳变 >2% 158 次、>10% 41 次；150 只股票累计漂移 >2%。特征（f_ret_*/MA/RSI/波动）与 20 日标签（21% 守卫漏掉 1–20% 跳变）都被污染。 | **P1（接近 P0）** |
| **4** | **腾讯日线 volume 单位错（手 vs 股，差 100 倍）**：`TencentProvider.daily` 未 ×100。v1/v2 volume 比按源分：tencent 中位数 **0.01**（n=3,121），其余源全部 1.0。影响量比/量价相关/OBV 等 8 个在模特征在腾讯行出现 100 倍尖峰。 | **P1** |
| **5** | **`sina_raw` 无 amount → 盘中/收盘推理的 amount 系特征系统性缺失，且轮转按 symbol 排序造成板块偏置**：生产 10-27 **全部 5,524 行 amount=NULL**；10-26 按板块：000/001/002/003/300/301/605/688/920 全 NULL，600/601 已轮转到（大部分有值）。f_amt_z60/f_amt_z20/f_amihud_5/f_ind_flow_5/20/f_main_net_ratio 在实盘对未轮转板块全 NaN → filler = 训练均值；训练（全市场全有值）与推理（仅部分板块有值）人口不一致。 | **P1** |
| **6** | **训练/实盘 universe 不一致 + 幸存者偏差**：训练池 = `instrument` 全部 5,533 只（含 920 北交所 331 只，实盘永不买）；`instrument.status` 恒 active、库内**没有任何退市股**（每只票最后日期都在 2026 年）；2020 年只有 3,410 只（真实约 3,900–4,100）。训练窗口 2020-10 起覆盖这段 → 动量/反转/小市值因子在幸存样本上被高估。 | **P1** |
| **7** | **在役 107 列有 21 列主 seed gain=0（19.6%）**：其中 `f_lhb_net`/`f_lhb_buy`（覆盖率 1.5%）、`f_cu_mom_20/60`（覆盖率 3.3%）是"低覆盖仍被 0.05%/0.1% 门槛放行 + 训练均值填充 → 恒常数"的死特征；其余 17 列为弱/重复列（f_kmid2、f_kup2、f_volume_ratio_10、f_obv_slope 等）。完整 107 列明细见 §3b / 风险清单文件。 | **P2** |
| **8** | **数据时点/契约类小问题**：`_add_snapshot_features` 仍按 symbol 广播盘中快照（跨日污染，当前两列不入模）；`fetch_valuation_akshare` 在"只有 PB 没有 PE"时 KeyError（亏损股 pb 永久缺失）；`events.load_events_asof` 把单侧缺失当 0；`daily_valuation` 仍有 634 个非交易日幻影行；腾讯快照 f44/f45 与东财 f20/f21 语义相反（若走腾讯快照则 market_cap 写总市值）。 | **P2** |

---

## 1. 审计方法与可复现证据

- 代码：逐行读 `aiq/data/`（12 文件）+ `aiq/features/`（4 文件）+ `train.py` 特征装配段 + `stages/features.py`；每条结论都回代码定位。
- 数据（服务器只读）：`sqlite3.connect("file:/home/xianghaoyu/aiq-data/aiq.db?mode=ro", uri=True)`；另有专门读取的**修复前备份** `aiq.db.bak_pre_v2_20261025`（10-25 14:01）用于证明"曾经污染"。
- 生产机（只读）：`file:E:/aiq-portable/data/aiq.db?mode=ro`，检查当日真实在役状态。
- 特征级验证：① 用**干净评测帧** `eval_panel_main_162d`（507,813 行 × 132 列，10-27 17:26 重建于数据修复之后）做 107 列逐列统计（覆盖率/日内截面 std/重复/rank IC/gain）→ §3b 与 `t1-feature-risk-list.md`；② 另写 `~/aiq-lab/t1_feat_audit.py` 从现役缓存（`features_2342629b972690ae.pkl`，2.56GB）按 `train.py` 同序重建了全量特征帧（6,838,387 行 × 123 列）用于列集/上下文一致性校验（训练窗口逐列 IC 计算耗时过长，未纳入交付）；③ 生产库只读复算 asof=2026-10-27 的实盘特征帧（`E:\西西弗斯\lab\live_cov_check.py`）验证 P0-2/P1-3。
- 关键命令见 §5；所有数字都可重跑。

---

## 2. 问题清单（P0 / P1）

### P0-1 `f_turnover` 跨月量纲错 100 倍（08-17–10-27），根因代码未修 → 可复发

| 项 | 内容 |
|---|---|
| 位置 | 根因：`scripts/fetch_valuation.py:201-207`（`--source baostock` 直接写 `baostock_client.fetch_valuation` 的返回值）；`aiq/data/baostock_client.py:190-224`（`turn` 是百分数，docstring 自称"百分数口径"，**未 /100**）；`aiq/data/sqlite_store.py:604-627`（`upsert_valuation` 只做 COALESCE，无单位校验）。正确口径对照：`aiq/data/incremental.py:74-182`（`backfill_valuation_baostock` 显式 `/100`，注释写明"混用两种口径→实盘与训练差 100 倍"） |
| 证据 | ① 修复前备份（10-25 14:01）：`daily_valuation.turnover_rate` 月均值 2026-07 = **0.0322**、2026-08 = **1.9368**（>0.5 的行 56,520/98,931）、2026-09 = **2.9004**（104,183 行）、2026-10 = **2.8293**；2026-08-17 起逐日 avg 2.9–3.4 ⇒ 整月百分数。<br>② 现库（10-27 19:00 后）：同月 0.0305 / 0.0290 / 0.0290 ⇒ 已重写为小数。<br>③ 交叉验证口径：以 2025-11/12 的 `market_cap/close` 锚定流通股本，2025-06..2026-10 逐月 `stored_turnover / implied_turnover` 中位数**全部 = 1.000**（p10 0.87–1.0）⇒ 现在的小数口径是对的，污染确已修复。<br>④ 影响量化：`f_turnover` gain 在主 seed **11.68%**（第 2；seed1 9.55%、seed2 13.15%），`f_market_cap_log` 10.89%（第 3）。污染期 2.9 除以训练 std(≈0.03) 后经 `clip(-3,3)` → **全市场恒定 +3**，等于该特征在实盘被冻结。 |
| 影响链条 | 训练（截止 2025-11-20）**不受影响**；**推理** 08-17～10-27 期间 f_turnover 输入失效（同日所有票同值）；**评估**：08-17 之后基于 feature drift / eval_ab / ic_test_refit 的模型对比与部署决策都在污染帧上做（10-26 22:44 部署的模型正是这批评估的产物）；**回测**：同期特征回放同样受影响。 |
| 修复建议 | ① 在唯一写口归一：`upsert_valuation` 增加"turnover_rate 中位数量级 >0.5 视为百分数 /100"的校验/告警，或 `fetch_valuation` 层统一 /100；② `scripts/fetch_valuation.py --source baostock` 改成 /100 并加单测；③ 给 `daily_valuation` 加月度分布监控（`0.005 < median(turnover_rate) < 0.15`，越界告警）——本次藏了 70 天；④ 评估面板加"特征量纲指纹"，发现量纲突变即作废面板。 |
| 预期收益 | 消除 top-2 特征在实盘/评估中的周期性失效；避免下一轮重训/评估在污染数据上做部署决策。 |

### P0-2 `daily_valuation` 当日断供 → 在役 top-2 特征在实盘被填充值替代（**当前正在发生**）

| 项 | 内容 |
|---|---|
| 位置 | `aiq/scheduler/jobs.py:174-189`（daily_update 顺序：bars→fundamentals→sentiment→**valuation**）；`aiq/data/incremental.py:186-252`（`update_valuation_snapshot` 唯一主源是东财 `EmQuoteProvider().spot_snapshot()`，失败才尝试 baostock 兜底——该兜底是**工作区未提交新代码**，见 §4）；`aiq/features/pipeline.py:737-824`（`f_turnover`/`f_market_cap_log` 走 **exact date merge**，过期/缺失即 NaN，不像 pe/pb 有 merge_asof 回退）；`aiq/pipeline/stages/features.py:294-316`（估值窗口加载失败只 warning，无硬门） |
| 证据 | ① 生产库：`SELECT COUNT(*) FROM daily_valuation WHERE trade_date='2026-10-27'` → **12 行**；当日 `daily_bar` 5,524 行。<br>② 生产日志 2026-10-27 16:35:23 ERROR："估值快照抓取失败…f_turnover/f_market_cap_log 将整列 NaN"；16:37 自检日志"估值更新 **0 行**"；`app_state.valuation_stale` 明确写"最近交易日 2026-10-27 的 daily_valuation 整日 0 行"。<br>③ 19:25:04 日志"估值窗口加载完成：2261 只（2026-06-29 ~ 2026-10-27）"，随后 19:23 周期写入 2,255 条 prediction ⇒ **该批信号是在两列 gain 合计 21.83% 的特征被 filler 替代的情况下产生的**。<br>④ 同一断供在 10-23～10-26 已发生过（docs/AGENTS 记录 + 当前库 10-27 仅 12 行）。<br>⑤ 兜底代码在源码里（`incremental.py:74-182`，工作区 +120 行未提交），但生产 exe 构建于 **19:22**，该文件 mtime 为 **19:37** ⇒ **兜底尚未进入生产 exe**。<br>⑥ **特征层实测**（生产库只读，脚本 `E:\西西弗斯\lab\live_cov_check.py`，250 只采样，asof=2026-10-27）：`f_turnover` 覆盖率 **4.82%（12/249）**、`f_market_cap_log` **4.82%**、`f_amt_z60` **0%**、`f_amt_z20` **0%**；而 `f_pe_ttm`/`f_pb_mrq` 覆盖率 100%（merge_asof 生效）。⇒ 当日实际推理帧里，两列合计 gain **21.83%** 的特征被训练均值替代。 |
| 影响链条 | 推理：f_turnover/f_market_cap_log → NaN → `_fill` 用训练均值 → 特征恒等常数，模型失去 21.8% gain 的输入；评估：当日 IC 无法复现；实盘：信号照常推送（无降级门）。 |
| 修复建议 | ① 在 `FeatureStage` 增加"关键列覆盖率硬门"：`f_turnover`/`f_market_cap_log` 覆盖率 <50% → 记 `CycleFatal` 或至少转空仓/告警（与 `valuation_stale` 联动）；② 重建生产 exe 使 baostock 兜底生效（并加"exe mtime 必须晚于 aiq/ 最新 mtime"的发布检查，AGENTS 铁律③）；③ 兜底改为"先用最近一个已就绪的 daily_bar 日期 + 当天 bar 未就绪时退到上一交易日"，不要依赖当日 bar 先落库；④ `f_turnover` 可像 pe/pb 一样做 merge_asof（换手率变化慢，最多回退 N 个交易日），从数据结构上消除"当日缺失→全 NaN"。 |
| 预期收益 | 恢复两列最高 gain 特征的实盘可用性；把"静默降级"变成"可观测/可阻断"。 |

### P1-1 v1 日线"前复权+不复权"混装且轮转覆盖不完（08-07 之后）

| 项 | 内容 |
|---|---|
| 位置 | `aiq/data/incremental.py:472-578`（`rotate_daily_bars_qfq`：每天 1/5 市场、每次只回补 `lookback_days=12` 自然日 ≈ 8 交易日）；`aiq/data/sqlite_store.py:491-552`（跨源覆盖闸门：qfq 只能覆盖 raw，不能反向）；`aiq/data/provider.py:522-528`（新浪直连标记 `sina_raw` 不复权） |
| 证据（服务器库） | ① v1 源构成：eastmoney 6,254,561 行（~2026-08-07）、sina 1,242,179、**sina_raw 235,065（2020-01-02..10-26）**、baostock_qfq **19,769（仅 10-12..10-23）**、tencent 3,704、baostock 377。2026-08：sina_raw 73,540 / sina 17,613 / eastmoney 23,186；2026-09：sina_raw 95,957；2026-10：sina_raw 52,045 + baostock_qfq 19,769。<br>② 生产库 10-26/10-27 单日 **5,524/5,524 行全部 sina_raw**（新交易日尚未轮转）。<br>③ 与 v2（单源 baostock_qfq）对照（2026 年重叠 981,740 行）：**v1 |日收益|>21% = 274 行，v2 = 10 行**；v1/v2 收盘比价 `dlr` 跳变 >2% = 158 次、>5% = 44、>10% = 41；按股票累计漂移 >2% = 150 只、>10% = 35 只（p90 |漂移| = 0.62%）。<br>④ 跳变集中在源切换/轮转边界：2026-08-06/07/10、09-14、09-23、10-12/16/23 等（逐日明细在 `~/aiq-lab/` 输出 JSON）。 |
| 影响链条 | 特征：f_ret_1/5/20/60、MA/RSI/MACD、f_dist_*、f_volatility_*、以及前向标签（`labels.py:44-83` 只在入场 gap>21% 或持有窗口出现 >21% 单日跳变时剔除，**1%–20% 的复权基准跳变全部进入标签**）。训练窗口（2021-09..2025-11）主体是 eastmoney 单源（较干净），**评估/回放/实盘**落在混装段 → IC 评估与实盘特征口径不一。 |
| 修复建议 | ① 一次性全历史单源重建（v2 已具备；先解决科创轨退化——那是模型侧问题，但数据侧不能永远拿 v1 混装顶）；② 若短期只能保留 v1：把 `lookback_days` 从 12 天扩到"覆盖上次轮转后所有新行"（或维护每股票"最后已 qfq 日期"，只增量补这一段），确保 08-07 之后的未复权行全部被改写；③ 在 `selfcheck` 增加"qfq 覆盖率"指标（按日 source 分布）。 |
| 预期收益 | 假收益/假标签从 ~274 行/年降到 v2 水平（10 行）；消除评估与实盘之间的价格口径差。 |

### P1-2 腾讯日线 volume 单位错（手 vs 股，×100）

| 项 | 内容 |
|---|---|
| 位置 | `aiq/data/provider.py:146-182`（`TencentProvider.daily`：`volume=float(k[5])`，腾讯 ifzq 日线 volume 单位是**手**）；对照 `provider.py:293-312`（akshare 路径显式 `×100`） |
| 证据 | v1/v2 volume 比（2026-06 后重叠行）按源分组：**tencent 中位数 0.01（p10 0.01、p90 1.0，n=3,121）**；eastmoney/sina/sina_raw/baostock/baostock_qfq 全部 1.0。个例：301169 2026-09-10 v1=12,947 vs v2=1,294,748（恰好 100 倍）；001330 同日 986,305 vs 98,630,498。 |
| 影响链条 | 该行为基准，f_volume_ratio_5/10/20、f_vol_z60、f_vol_roc_5、f_obv_slope、f_volprice_corr_10、f_vol_ratio_5、f_breakout_20（8 列在模）出现 100 倍尖峰 → 滚动窗口被污染 5–60 天。训练窗口内也有 2021–2022 的腾讯行（12–23 行/月）。 |
| 修复建议 | `TencentProvider.daily` volume ×100；给 provider 返回加 volume 单位断言/单测（对照组：腾讯 vs baostock 同日 volume 差应在 1 倍附近）；已写入的历史 tencent 行重抓。 |
| 预期收益 | 消除 3,100+ 行量类特征的 100 倍尖峰；跨源 volume 口径统一。 |

### P1-3 `sina_raw` 无 amount → amount 系特征在实盘缺失，轮转覆盖按板块偏置

| 项 | 内容 |
|---|---|
| 位置 | `aiq/data/provider.py:74-79`（`SOURCE_CAPABILITIES`：`sina_raw` 明确"无 amount"）；`provider.py:236-247`（新浪直连 amount=None）；`aiq/data/incremental.py:472-578`（轮转 batch = 按 symbol 排序的 1/5 市场 → 覆盖与板块相关）；消费端 `aiq/features/pipeline.py:59-81`（f_amt_*）、`508-560`（f_ind_flow_*）、`load_sentiment_by_date:126-134`（f_main_net_ratio 用 daily_bar.amount） |
| 证据 | 生产库 10-26：amount NULL **4,491/5,527（81%）**；按板块：000(412/412)、001(120/120)、002(918/918)、003(42/42)、300(936/936)、301(462/462)、605(111/111)、688(610/610)、920(331/331) **全 NULL**；600(231/747 NULL)、601(1/223)、603(316/614) 部分有值。**10-27：5,524/5,524 全 NULL**。v1 `amount IS NULL` 月度：2026-08 16,659/116,116、09 21,038/116,001、10 19,854/77,395。<br>④ 特征层实测（同 ⑥ 脚本）：asof=2026-10-27 的 `f_amt_z60`/`f_amt_z20` 覆盖率 **0%**；`f_amihud_5` 覆盖率 100% 但值是**用之前有量的交易日算出的旧值**（rolling min_periods=3 跳过了当日 NaN）——"缺失变成旧值"比 NaN 更隐蔽。 |
| 影响链条 | 推理当日（asof=最新交易日）amount 全缺 → f_amt_z60/amt_z20/amihud_5 的分子为 NaN → filler；f_main_net_ratio、f_ind_flow_5/20 依赖 amount（共同有效掩码）→ 部分 NaN/部分用旧日数据，且**已轮转的 600/601/603 有值、未轮转板块无值** → 特征分布带板块系统偏置（训练时全市场有值）。这是"缺失被当训练均值正常值进入模型"的最典型命中。 |
| 修复建议 | ① `sina_raw` 补 amount（东财/腾讯日线兜底时优先写 amount 完整源，或 baostock 全量回填 amount——服务器/生产已具备 baostock 通道）；② 特征层：amount 缺失时不要静默 filler，输出覆盖率到日志/app_state，并对 f_amt_*/f_ind_flow_* 做"当日覆盖率 <50% 不产出该列"或周期告警；③ 轮转批次改为按板块交错（round-robin），避免整块板块同时缺失。 |

### P1-4 训练/实盘 universe 不一致 + 幸存者偏差（库内无退市股）

| 项 | 内容 |
|---|---|
| 位置 | 训练池：`aiq/pipeline/train.py:369-401`（`SELECT symbol FROM instrument WHERE status='active'` → 5,533 只全量；`ml.train_boards: []` 未过滤）；实盘池：`aiq/data/universe.py:8-42`（boards 列表，无 920）。`aiq/data/incremental.py:936-957`（instrument 只 UPSERT 快照中活跃股，从不写 delist/status） |
| 证据 | ① `instrument` 5,533 行 100% `status='active'`；`daily_bar` 每只股票 `MAX(trade_date)` 全部在 2026 年（`SUM(mx<'2026-06-01')=0`、`SUM(mx<'2025-01-01')=0`）→ **库内没有任何退市/长期停牌股票**。<br>② 分年 distinct symbol：2020 3,410、2021 4,494、2022 4,921、2023 5,234、2024 5,334、2025 5,450（真实 A 股 2020 约 3,900–4,100、2021 约 4,600）→ 早期年份系统性缺退市股。<br>③ 训练池含 920 北交所 331 只（30% 涨跌幅），实盘 boards 不含 920 → 模型在这批"永不交易"样本上学习。 |
| 影响链条 | 训练：因子（小市值、反转、流动性）在幸存者样本上被高估；标签分布缺少退市股的长尾负收益 → 模型对"可能退市/极端下跌"的定价缺失。实盘：训练分布与候选池分布错位（部分样本永不可买）。 |
| 修复建议 | ① 补退市股历史（baostock 对已退市代码部分可取；至少记录 `delist_date` 并从快照剔除）；② 训练池对齐实盘 boards（config `ml.train_boards` 支持，当前为空）；③ 训练时对"训练期后死亡"的股票样本保留（避免幸存者偏差），但对"决策时已退市/长期停牌"的样本剔除标签。 |

### P1-5 评估链被 P0-1/P0-2/P1-1 污染（时间线可审计）

- 08-17～10-27：`f_turnover` 在 DB 层是百分数 → 特征帧该列被 clip 为常数；
- 10-23～10-27：`daily_valuation` 断供 → `f_turnover`/`f_market_cap_log` 直接 NaN；
- 08-07 起：v1 价格混装 → 评估期（2026-01-20..2026-09-17）的标签/f_ret 有假跳变。
- 影响：`ic_test_refit`（部署判据）与 `eval_ab` 的 162 日评估窗口在 08 月后的部分不可信；`model_registry` 里 10-24/10-26 部署的模型是在这批面板上选出的。
- 建议：修数据后**重跑一次评估面板并重算 ic_test_refit**，再决定是否保留当前在役模型（不必重训，只需重评估）；在评估面板构建时校验关键特征量纲（见 P0-1 建议④）。

---

## 3. 问题清单（P2）

| # | file:line | 问题 | 证据 | 建议 |
|---|---|---|---|---|
| P2-1 | 模型 artifact `lgb_20261027_133140_main`（107 列）；`aiq/ml/lgb_model.py:47-56` | 在役模型含死特征：`f_lhb_net`/`f_lhb_buy`/`f_cu_mom_20`/`f_long_lower_shadow`/`f_breakout_20` main seed gain=**0**；seed1/2 还有 `f_kup2`/`f_klow2`/`f_vol_ratio_5` 等零增益 | `booster_.feature_importance('gain')` 实测（§5 命令4） | 从 `drop_features` 删除零增益列；f_lhb_* 在训练窗口零覆盖，应从特征契约中移除或回填 lhb 历史 |
| P2-2 | `aiq/features/pipeline.py:678-696` | `_add_snapshot_features` 只按 symbol 广播盘中快照、不看 date → 特征行日期=上一交易日而快照是"今天盘中"（跨日污染）；当前两列不入模（训练恒 NaN → `dropna_cols` 剔除） | 代码 + 训练帧覆盖 0 | 要么删列，要么把快照按 date 对齐（`f_change_pct_today` 只给 date==asof 的行） |
| P2-3 | `aiq/data/valuation.py:24-47` | `fetch_valuation_akshare`：若只有 PB 没有 PE（亏损股常见），`out` 无 `pe_ttm` 列 → 选列时 `KeyError: pe_ttm` → 该股永久无 pb | 代码路径（pe.empty & pb 非空 → out=pb，随后 `out[["symbol","trade_date","pe_ttm","pb_mrq"]]`） | 先建好两列再选；把"pe 缺失"与"抓取失败"分开计数 |
| P2-4 | `aiq/data/events.py:205` | `(float(mx or 0)+float(mn or 0))/2` 把单侧缺失当 0 → 预告区间均值错 | 代码 | 单侧缺失时取另一侧或 None |
| P2-5 | `aiq/data/events.py` / DB | 事件面基本僵尸：`reduce_event` 0 行、`forecast_event` 最新 announce 2026-04-28（5 个月前）、`unlock_event` 仅 190 只 | 服务器 DB 计数 | LLM 关闭时事件无消费者；恢复 LLM 前先修数据源或删除特征承诺 |
| P2-6 | `daily_valuation` 历史 | 仍有 **634 个非交易日"幻影行"**（旧回填遗留）；`check_valuation_freshness` 已做交易日回退，`_add_valuation` 的 merge_asof 可能把周日行当周一 as-of 种子（值≈周五，影响小） | `DISTINCT v.trade_date NOT IN daily_bar` = 634 | 清理非交易日行；新写入按 daily_bar 交易日过滤（已有 `fetch_valuation.py:220-222` 过滤，回填历史遗留） |
| P2-7 | `aiq/data/provider.py:28-33,136-142` vs `:343-372` | 腾讯行情 f44/f45 与东财 f20/f21 语义相反：腾讯 `market_cap=f44`（实为流通市值）、`float_cap=f45`（实为总市值）；东财 `market_cap=f20`（总）、`float_cap=f21`（流通）。若走腾讯快照：`update_valuation_snapshot` 的 `market_cap=r.float_cap` 会写**总市值**进 `daily_valuation.market_cap`（f_market_cap_log 整体偏移 log(2~3)）；`universe.min_market_cap` 过滤语义也随源漂移 | 代码 + 历史审计 A_data P1-6；当前库 10 月 `market_cap` 与 `close×shares` 比值中位 1.0 ⇒ 近端由 baostock 兜底写的是流通市值（未被腾讯污染） | 拆 `total_cap`/`float_cap` 两列并统一；腾讯解析改 `market_cap=f45, float_cap=f44`；`universe` 明确用 float |
| P2-8 | `aiq/data/industry.py:16-27` + `pipeline.py:264-287` | 行业分类**无 point-in-time**：`instrument.industry` 只存当前值且永不刷新；训练/回测对全历史用"今天"的行业划分与行业编码（`f_industry_code` 依赖当前行业全集排序） | 代码；无 industry 历史表 | 低频风险；至少记录 `industry_fetched_at`，并在切换行业源时提升 `FEATURE_CONTRACT_VERSION` + 重训 |
| P2-9 | `aiq/features/pipeline.py:1264-1275` | 特征缓存键含"源码 mtime"——frozen exe 形态下 `features/*.py` 不在磁盘 → 4 个 mtime 全 "0" → 代码升级不会失效（现有内容指纹只解决数据修订，不解决代码语义变更） | 代码；生产机 `E:\aiq-portable\data\cache` 当前无 features pkl（未启用缓存）→ 暂未踩到 | 键改为"源码内容哈希/包版本号"（PyInstaller 内可读构建时间戳） |
| P2-10 | `aiq/data/incremental.py:381-429` | 涨跌停参考价用**当前** ST 标记推导历史（ST 前后 5%/10% 档位会变），历史回填/近期窗口都用同一 `st_symbols`；`f_limit_up_flag` 依赖它 | 代码 + 历史审计 P2-6 | 建 ST 生效区间表；参考价推导带日期 |
| P2-11 | `aiq/data/incremental.py:678-772` | 公告日 = 报告期 + 4/2 个月（保守）：**无前视**，但 Q1/Q3 比真实披露晚约 1 个月（少赚信息）；另有每日"合成估值行"写 `fundamental`（announce_date=写入日）— as-of 正确 | 代码；annual +4m/quarter +2m | 可接受（安全方向）；若要用真实披露日需接 baostock pubDate |

---

## 3b. 特征风险清单（在役模型 107 列）

> 完整逐列指标（列名 | 覆盖率 | 日内截面std | rank IC | 主 seed gain% | 风险标记 | 建议）见同目录 **[t1-feature-risk-list.md](t1-feature-risk-list.md)**。

- **评测帧**：`eval_panel_main_162d_h20_lb500_v1_2026-01-20_2026-09-17.pkl`（507,813 行 × 132 列，10-27 17:26 重建于数据修复之后 → 干净帧）。rank IC = 逐日横截面 Spearman 的 162 日均值，target = `ret_fwd_ind_neutral`。
- **无重复列**：107×107 相关矩阵（抽样 25k 行）中 |ρ|>0.999 的对数 = **0**。
- **无前视型特征**：全部 107 列 |IC| 最大为 **f_dist_low_250 = −0.1165**（反转，合理）；无 |IC|>0.15 的列。
- **覆盖率 <95% 的模型列**：`f_lhb_net`/`f_lhb_buy` **1.5%**、`f_cu_mom_20/60` **3.3%**、`f_ind_pb_pct` 86.9%、`f_dividend_yield` 89.8%、**`f_turnover` 93.5%**、`f_market_cap_log` 93.7%（其余 ≥98%）。注意这是**修复后**的干净帧；08-17～10-27 实盘帧的两列是「被污染/全 NaN」（P0-1/P0-2）。
- **主 seed gain=0 的列 21/107（19.6%）**：f_kmid, f_kmid2, f_kup, f_kup2, f_klow2, f_volume_ratio_10, f_volprice_sync, f_vol_roc_5, f_obv_slope, f_kbar5_lower, f_long_lower_shadow, f_amt_z20, f_limit_next, f_volume_ratio_5, f_vol_ratio_5, f_breakout_20, f_super_large_net, f_lhb_net, f_lhb_buy, f_main_net_ratio, f_cu_mom_20。其中 f_lhb_*/f_cu_mom_* 是「覆盖率 1.5%/3.3% 仍被 0.05%/0.1% 低门槛放行 + 训练均值填充 → 恒常数」的直接后果。
- **日内截面常数 7 列**（只能作为状态/交互项）：f_mkt_ret20 / f_mkt_vol20 / f_mkt_breadth / f_mkt_dispersion / f_mkt_regime / f_cu_mom_20 / f_cu_mom_60；它们的 gain 合计 **12.32%**（f_mkt_vol20 单项 6.8%）。
- **39 列训练缺失 → filler（缩放空间训练均值）**：如 f_turnover = −0.0411、f_market_cap_log = −0.00485、f_main_net = −0.0205；执行顺序是 `scaler.transform → clip(±3) → fill`（先缩放再填，语义正确）。
- **未发现的问题（逐条已核查）**：无标签同源列；横截面处理只有 `_neutralize_snapshot_features` 的按日组内去均值（且两列未入模）；行业状态未来函数已修；估值 merge_asof 方向正确。
- 注：近期（08-17 之后）的 v1 价格混装使**少数股票**的特征/标签带 1–20% 假跳变（P1-1），会轻微污染上表 IC（方向随机，不改变结论）。

---

## 4. 已核实「不是 bug / 已修复」的项（避免重复劳动）

1. **估值 as-of**：`_add_valuation` 对 `f_pe_ttm`/`f_pb_mrq`/`f_ps_ttm` 用 `pd.merge_asof(direction="backward")`（`pipeline.py:787-823`）→ 只用 ≤ 当日记录；实测同 (symbol,date) 与全历史重算一致（无需再查前视）。
2. **行业未来函数（f_ind_newhigh_60）已修**：先算有效成分掩码再 `groupby.mean(skipna)`（`pipeline.py:476-501`），未来上市股票不再改变历史占比。
3. **f_ind_flow 分子分母人口已配对**（`pipeline.py:528-560`，common-valid mask）；公式已从"÷收盘价和"改为"÷成交额和"。
4. **train/live 上下文 population 已统一为全市场**：`train.py:403/448/472/517`（bars_by_symbol=全量并集）、`stages/features.py:122-166`（全市场 SQL，且带 `data_version`）——历史 P0-2（分轨 population 漂移）已不成立。
5. **缓存内容指纹**：`_data_fingerprint`（OHLCV 全列字节哈希）+ `_fund_fingerprint` + `_valuation_fingerprint`，sidecar `.datafp` 实测存在且与当前库一致（`5510|7751371|2026-10-26|...|f:...|v:...`）→ 数据修订会让缓存失效（历史 P1-6 已修）。
6. **turnover_rate 当前口径正确**：用 2025-11/12 的 `market_cap/close` 锚定股本交叉验证，2025-06..2026-10 逐月 stored/implied 中位数 = 1.000。
7. **fundamental as-of 按 announce_date**（`point_in_time.py:92-104,122-129`；`incremental.py:721-722`），公告日=报告期末+4/2 月属保守（不泄露）。
8. **停牌/涨跌停推导已收敛到唯一实现** `derive_suspended_series`（`incremental.py:359-378`）+ upsert COALESCE 不明覆盖已知；10-26 全市场 limit_up NULL 仅 22/5,527。
9. **`f_net_profit_yoy` 已回填**（docs/FIXES_20261026：0→151,955 行），as-of 由 announce_date 承担；`growth.pub_date` 是抓取时间，未被当披露日使用（正确）。
10. **f_pe_ttm 实盘覆盖**：因 merge_asof 修复，窗口外的旧估值现在可回带（优于旧 ffill 截断）；实测 2026-09 月 pe 覆盖 96%、10 月 100%。

---

## 5. 关键复现命令

1. 备份库量纲取证：
   `sqlite3 "file:/home/xianghaoyu/aiq-data/aiq.db.bak_pre_v2_20261025?mode=ro" "SELECT substr(trade_date,1,7), AVG(turnover_rate), SUM(turnover_rate>0.5) FROM daily_valuation WHERE data_version='v1' AND trade_date>='2026-07-01' GROUP BY 1;"`
2. 生产当日断供：`SELECT COUNT(*) FROM daily_valuation WHERE trade_date='2026-10-27'`（生产库只读，实测 12；当日 bar 5,524）。
3. v1/v2 复权对照：`~/aiq-lab/t1_probe5.py`（输出 274 vs 10、158 次 >2% 跳变、按源 volume 比等）。
4. 模型 gain：`~/aiq-lab/t1_probe7.py`（top: f_industry_code 12.99%、f_turnover 11.68%、f_market_cap_log 10.89%；zero: f_lhb_net/f_lhb_buy/f_cu_mom_20/f_long_lower_shadow/f_breakout_20）。
5. 特征帧重建与逐列统计：`~/aiq-lab/t1_feat_audit.py`（只读缓存 + 上下文重建，输出 JSON）。

---

## 6. 限制

- 特征级逐列统计基于**服务器库 + 现役缓存**（数据到 10-26）；生产机 10-27 当日特征帧受 P0-2 影响（数据缺失），无法做完整逐列 IC。
- 未直接访问 baostock 官方接口（避免登录/封禁风险），所有"源侧正确性"结论均以库内交叉验证或 v1/v2 对照给出。
- 未评估"修复后的收益变化"——按要求，效果类判断需独立 A/B（本次只给证据链与代码位置）。
