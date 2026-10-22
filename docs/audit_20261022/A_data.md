# A 数据层审计报告（aiq/data + aiq/common + 数据脚本）

> 审计对象：`E:\ai-quant` @ `8b76f4f`（main）
> 生产库：`E:\aiq-portable\data\aiq.db`（2.6 GB，**全程只读 `file:...?mode=ro`，未执行任何写库/进程操作**）
> 采集窗口：2026-10-22 23:29 – 23:47（Asia/Shanghai），所有数字均为该窗口实测
> 覆盖：`aiq/data/` 12 文件（逐行）、`aiq/common/` 6 文件（逐行）、12 个脚本（逐行）
> 说明：审计期间生产库被**并发写入**（见 P0-4），部分数字标注了采集时刻。

---

## 0. 结论摘要（先看这 5 条）

1. **北交所 25.7 万行涨跌停参考价全错**：`price_limit_ratio` 没有 30% 档，920 板块按 10% 落库 —— 撮合/一字板判定对 331 只北交所股票（258,413 行日线）失效。实测 920 板块 255,484/256,861 行 ratio≈10%（P0-1）。
2. **同一只股票的收盘价序列混装两种复权基且永久无法修正**：`sina_raw`(不复权) 与 前复权源逐日交错，`upsert_bars` 的 `WHERE source=excluded.source` 让跨源修正永远不发生。实测 |日收益|>50% 的 664 行中 **619 行(93%)** 落在数据源切换点（P0-2）。
3. **估值表 12% 的行是非交易日的"幻影行"，并且新鲜度自检正靠它判定"新鲜"**：`daily_valuation` 有 632 个非交易日、780,080 行；`check_valuation_freshness` 取 `MAX(trade_date)` → 落在周日 2026-09-27 → 09-22 起换手率/流通市值其实已断供，自检仍报"2 天前，正常"（P0-3）。
4. **数据层是周期 OOM 的直接来源**：`load_sentiment_by_date` 无任何日期/代码过滤，全量 6,214,338 行 LEFT JOIN 7,684,789 行日线 —— 实测该 join 单次 **49.8 秒**、返回 621 万行 Python dict（P0-5）。
5. **停牌标记实际等于没有**：`suspended=1` 全表仅 **27 / 7,678,290** 行；而"无量同价"（真停牌特征）有 7,648 行，其中 7,636 行 `suspended=0`。回测/撮合链里 5 处 `bar.suspended` 判断（`engine.py:304,316,359`、`broker.py:85,128`）事实上从未被触发（P1-1）。

---

## 1. 模块地图

| 文件 | 职责（一句话） | 行数 |
|---|---|---|
| `aiq/data/sqlite_store.py` | 唯一 SQLite 封装：建表/迁移/索引/全部读写原语，WAL + 单连接 + RLock | 755 |
| `aiq/data/provider.py` | 数据源门面：东财直连 → akshare东财 → 新浪直连 → akshare新浪 → 腾讯 → baostock 六级降级 + 熔断/节流 | 485 |
| `aiq/data/incremental.py` | 盘后增量：日线归一化（涨跌停/停牌）、财务、估值快照、情绪、成分股、快照清理 | 523 |
| `aiq/data/point_in_time.py` | `PointInTimeView`：唯一的 as-of 读入口（日线按 15:00 切日、新闻按 publish_time、基本面按 announce_date） | 138 |
| `aiq/data/valuation.py` | 逐日估值 pe_ttm/pb_mrq（akshare 百度源）抓取 + 每周断点续传回补 | 117 |
| `aiq/data/events.py` | 业绩预告/解禁/减持三张事件表的抓取、建表、as-of 读取 | 235 |
| `aiq/data/sentiment_sources.py` | 资金流即时/涨停池/龙虎榜（akshare 同花顺+东财）字段归一化 | 174 |
| `aiq/data/industry.py` | 行业映射：读 `instrument.industry`，为空时东财板块抓取落库 | 79 |
| `aiq/data/universe.py` | 由实时快照构建股票池（板块前缀/ST/价格/市值过滤） | 42 |
| `aiq/data/akshare_client.py` | akshare 薄封装：统一重试 + 连接层错误快速失败 | 86 |
| `aiq/data/baostock_client.py` | baostock 日线/逐日估值/季度财务（带 pubDate 公告日） | 135 |
| `aiq/common/calendar.py` | 交易日历（新浪源，落盘 JSON 缓存 7 天）+ 空缓存回退工作日近似 | 94 |
| `aiq/common/constants.py` | 涨跌停档位/板块名/最小股数/交易时段 | 69 |
| `aiq/common/net.py` | 全局 socket 超时 + deadline 隔离（DNS 挂死不拖住主流程） | 48 |
| `aiq/common/selfcheck.py` | 系统自检：完整性/日线新鲜度/模型 age/磁盘/数据源/情绪覆盖 | 110 |
| `aiq/common/task_lock.py` | 跨进程文件锁（PID 存活检测）+ `@exclusive` 装饰器 | 87 |
| `aiq/common/timezone.py` | Asia/Shanghai 归一（`now()` / `to_tz()`） | 19 |

脚本：

| 脚本 | 职责 | 状态 |
|---|---|---|
| `scripts/backfill_suspension.py` | 全库回填 `suspended` / `limit_up` / `limit_down` | **未在生产库执行过**（见 P1-1/2） |
| `scripts/backfill_fund_flow.py` | 东财 push2his 资金流回填（约 120 交易日） | 硬编码默认库路径 |
| `scripts/backfill_fund_flow_sina.py` | 新浪 `ssl_qsfx_lscjfb` 深历史回填（2011 起） | 硬编码默认库路径 |
| `scripts/fund_flow_backfill.py` | 资金流补漏（gap/all 两模式，单实例锁+节流+熔断） | 陈旧锁检测用 `os.kill(pid,0)`（P2-36） |
| `scripts/backfill_sentiment.py` | 按库内交易日逐日回填涨停池+龙虎榜 | 无 data_version 过滤 |
| `scripts/fetch_daily_baostock.py` | baostock 多进程全市场日线回填（前复权+不复权双取） | 行内价格空间混用（P1-12） |
| `scripts/fetch_valuation.py` | 百度估值 / 新浪换手率+流通市值两类回填 | done_syms 口径缺陷（P2-35）+ 亏损股抓取失败（P1-5） |
| `scripts/migrate_schema.py` | 便携库补齐表/列 | 检查清单不全 + 泄漏连接 |
| `scripts/check_db_tables.py` | 表清单快速检查（面板空白排查） | 检查清单缺 `daily_bar`；读写模式打开 |
| `scripts/reconcile.py` | 回测 vs 模拟盘对账 + 信号归因 | `rl_weight` 近端恒 NULL → 归因失真（P1-13） |
| `scripts/backup_db.py` | sqlite backup API 在线热备（保留 3 份） | 无空间检查；读写模式打开源库 |
| `ops/check_data_gap.py` | Guard2 每分钟调用：最新交易日 <4000 只 → 告警 | 硬编码路径 + 读检查写库 + 去重永久失效（P1-11） |

---

## 2. 数据契约表

> 共 36 张表（35 张业务表 + 僵尸表 `fundamental_old`）。"写入方"列到函数体所在行。

| 表 | 行数 | 写入方 (file:line) | 写入时机 | 主要读取方 | 关键列语义 / 备注 |
|---|---|---|---|---|---|
| `instrument` | 5,533 | `incremental.py:518-522`（UPSERT name/board/is_st/status）；`industry.py:75-77`（只 UPDATE industry）；`dashboard/app.py:115,121`（面板手改仓位，非本表） | 每次 `cli init` / 日更 | `universe` 之外：`incremental.py:273`（is_st）、`paper.py:102`、`valuation.py:64`、`industry.py:18` | `board`=代码前 3 位；**`list_date`/`delist_date` 100% NULL、`status` 100% 'active'（死列）**；`is_st`=名称含 ST；`industry` 全量非空（5,533/5,533） |
| `daily_bar` | 7,678,290 | `sqlite_store.py:376-402 upsert_bars` ← `incremental.py:310`（增量）、`fetch_daily_baostock.py:104`（回填）；`scripts/backfill_suspension.py:55,92`（UPDATE） | 15:30 日更 / 手动回填 | `point_in_time.py:40,76`（唯一 as-of 入口）、`pipeline/auto.py:93`、`bt_data.py`、`ml/registry.py:107`（IC）、`dashboard` | PK(symbol,trade_date,data_version)；`close` 为**混合复权基**（P0-2）；`limit_up/down`=昨收×(1±幅度) 推导值；`suspended` 实际恒 0（P1-1）；`source` 5 种值参与"不同源不覆盖"逻辑 |
| `daily_valuation` | 6,560,728 | `sqlite_store.py:454-477 upsert_valuation` ← `incremental.py:107`（每日快照：pb/换手/流通市值）、`valuation.py:100`（百度：pe/pb）、`fetch_valuation.py:112`（换手/流通市值） | 日更 + 周日回补 + 手动 | `features.py:142`（实盘）、`train.py:203`（pb）、`features.py:76`（行业状态）、`selfcheck`、`dashboard:352` | `pe_ttm`/`pb_mrq`=百度源；`ps_ttm` **全表 100% NULL（死列）**；`market_cap` 语义三处不一致（P1-6）；**632 个非交易日 780,080 行幻影数据（P0-3）** |
| `fund_flow_daily` | 6,214,338 | `incremental.py:450-454`（当日即时，THS「净额」）＋ 3 个回填脚本（新浪 r0+r1） | 15:30 + 手动回填 | `features/pipeline.py:42-48`（全量，P0-5）、`stages/features.py:72`、`train.py:197`、`dashboard:705,714,724` | PK(trade_date,symbol)；`main_net` **双口径**（P1-3）；`super_large_net`/`large_net` 自 2026-09-14 起全 NULL；`turnover_rate`/`amount` 被回填脚本 REPLACE 成 NULL（P1-4） |
| `limit_up_pool` | 3,401 | `incremental.py:465-471` | 15:30（当日）/ 回填 | `features/pipeline.py:49-50`（f_is_zt/f_zt_cont…）、`decision.py:156`（regime 热度）、`stages/ml.py:45`、`dashboard:738` | PK(trade_date,symbol)；仅 47 个交易日（2026-07-20 起），07-20 后仍缺 18 个交易日；`is_zt` 恒 1（死列） |
| `lhb_record` | 47,906 | `incremental.py:489-493` | 15:30（近 7 日窗口，重复回补） | `features/pipeline.py:51`（f_lhb_net/buy）、`dashboard:760` | PK(trade_date,symbol)；665 个交易日（2024-01-02 起），缺 12 日 |
| `commodity_daily` | 1,391 | `scheduler/jobs.py:185-186`（`INSERT OR REPLACE ... VALUES(?,?,?,?)` 无列名） | 15:30 | `train.py:210`、`stages/features.py:82`（f_cu_mom_20/60） | **不在 `_SCHEMA` 内 → 新库/便携版必然缺表**（P1-9）；单品种 CU；按位置插入，列顺序一变即静默写错 |
| `fundamental` | 426,612 | `incremental.py:405-410`（INSERT OR REPLACE） | 15:30（全市场） | `point_in_time.py:95,126`、`features/pipeline._fund_asof`、`bt_data.py:44` | PK(symbol,report_date,data_version)（迁移后才对）；`announce_date`=报告期+2/4 个月推导；`pe/pb` 仅 2026 年行有值；**每日追加 5,533 行"当日估值"合成行 → 无界增长**（P1-8） |
| `fundamental_old` | 323,885 | **无写入方**（迁移残留） | — | **无读取方** | 僵尸表：`sqlite_store.py:286` RENAME 产物，`DROP`(305) 从未执行；占 ~30 MB |
| `signal` | 877,300 | `pipeline/stages/aggregate.py:119-131` | 每周期（dry_run 跳过） | `decision.py:152`、`risk_rules.py:152`、`dashboard:206,224,233,944,1059`、`reconcile.py:63` | **无主键**（实测 0 重复，但无保证）；`ml_score`/`raw_score` 同存（历史包袱）；**`rl_weight` 无写入方 → 恒 NULL**（P1-13） |
| `recommendation` | 355 | `aggregate.py:170-174`（插入，`pushed_flag=0`）+ `cycle.py:200`（推送成功后置 1） | 每周期 / 推送后 | `decision.py:236`（卖出冷却）、`cycle.py:170`（`pushed_flag=1` 过滤）、`cli.py:278`、`dashboard:435` | **无主键**；实测 `pushed_flag`：1/weixin 214 行、0/None 141 行（正常在用） |
| `agent_verdict` | 3,967 | `stages/agent.py:183` → `sqlite_store.py:686` | 每周期 | `stages/agent.py:58`、`replay.py:92`、`dashboard:244` | PK(cycle_id,symbol)；LLM 5 角色裁定留痕 |
| `prediction` | 212,369 | `stages/ml.py:163` → `save_prediction` | 每周期 | `ml/registry.py:78`（逐日 IC）、`pipeline/auto.py:61-71`、`dashboard:562`、`notify/report.py:58` | PK(symbol,date,model_version)；20 个 model_version |
| `news` | 12,075 | `stages/news.py:86` → `upsert_news` | 每周期 | `point_in_time.py:115`（as-of） | `UNIQUE(symbol,url)`；`publish_time` 已统一 ISO 'T'（12,075/12,075）；275 个 (symbol,title) 重复（去重只靠 url） |
| `news_sentiment` | 9,263 | `stages/news.py:104` → `upsert_sentiment` | 每周期 | `replay.py:58`（as-of 复用） | PK(news_id,model_version)；`llm_tokens`/`latency_ms` 无写入方（死列） |
| `realtime_snapshot` | 150,367 | `stages/snapshot.py:51`、`cli.py:57`（ts=""） | 每周期 | `jobs.py:61`、`dashboard:605,630`、`notify/report.py:35` | PK(symbol,ts)；`prune_snapshots` 5 日滚动归档；当前仅 4 个交易日 |
| `snapshot_daily_agg` | 241,320 | `incremental.py:48-54` | 日更（prune） | **无读取方** | 只写不读的归档表；`volume/amount` 取 last（累计值）语义正确 |
| `paper_account` | 1 | `paper/account.py:41` | 首次建账 | `PaperAccount` | 单账户（**双轨改造的关键障碍**） |
| `paper_equity` | 214 | `account.py:146` | 每周期 mark_to_market | `jobs.py:69`、`dashboard:397,844,847,1316`、`risk_rules.py:431` | PK(ts)；熔断基准取 MAX(total_asset) |
| `paper_position` | 8 | `account.py:79`、`dashboard/app.py:115,121`（手工建仓） | 成交后 | `aggregate.py:180`、`paper.py`、`dashboard` | PK(symbol)；`buy_date`/`peak_price`=生命周期规则输入；`last_price` 只在 mark_to_market 时刷新 |
| `paper_trade` | 162 | `account.py:119` | 成交 | `dashboard:1308,1332,1422`、`reconcile.py:32`、`notify/report.py:90` | 逐笔留痕，含 `cycle_id` 便于对账 |
| `position_archive` | 0 | `dashboard/app.py:110-118` | 面板手工平仓 | `dashboard:110` | 0 行 → 峰值存档功能从未生效 |
| `model_registry` | 42 | `sqlite_store.py:620` | 训练完成 | `latest_model`/`models_timeline`、`stages/ml.py:92,107`、`selfcheck.py:57`、`dashboard:370,917,1452` | 42 行**全部 status='active'**（退役机制从未使用）；`regime` 分牛/熊/全量三件套 |
| `backtest_run` | 30 | `sqlite_store.py:662` | 回测 | `dashboard:1134,1469`、研究脚本 | 多出一列 `note`（不在 `_SCHEMA` 内，schema 漂移） |
| `backtest_trade` | 25,783 | `sqlite_store.py:676` | 回测 | `reconcile.py:28`、`dashboard` | 无主键 |
| `backtest_position` | 0 | **无写入方**（`insert_backtest_positions` 不存在） | — | `dashboard/app.py:1202` | 死表：面板读它永远空 |
| `feature_table` | 0 | `sqlite_store.py:578`（**无调用方**） | — | `load_features`（**无调用方**） | 死表：功能已被"2.5GB pkl 特征缓存"取代，但建表/索引仍在 |
| `llm_cost_daily` | 35 | `sqlite_store.py:710` ← `llm/cost.py` | 每次 LLM 调用 | `llm/cost.py:77`（预算熔断）、`dashboard:1436` | PK(date,model)；按日 upsert 累加 |
| `push_log` | 292 | `sqlite_store.py:696` | 每次推送 | `push_count_since:703`、`dashboard:1506` | 每日额度只统计 `status='ok'`（正确） |
| `cycle_log` | 296 | `sqlite_store.py:746` | 每周期 | `dashboard:1493` | 24 error / 272 ok（**错误率 8.1%**）；最后 9 个周期 `n_recs=0` |
| `app_state` | 3 | `pipeline/auto.py:34`、`signals/regime.py:84`、`jobs.py:162,211,214`、`account.py:107` | 按需 | `pipeline/auto.py`（paused）、`dashboard` | 键值表，同时被当作"告警状态位"（`valuation_stale`/`bars_lagging`） |
| `alert_log` | 59 | `sqlite_store.py:730`、`ops/check_data_gap.py:26` | 事件/巡检 | `alert_count_since:736`、`dashboard` | **ts 两种格式混存**（45 行 ISO 'T'、14 行空格分隔）→ 去重失效（P1-11） |
| `forecast_event` | 116 | `events.py:91-98` | 日更（前 200 只） | `events.py:191-200` ← `stages/agent.py:94` | 最新 2026-04-28（**5 个月前**），112/116 条集中在 2026-01 |
| `unlock_event` | 1,228 | `events.py:118-122` | 日更（前 200 只） | `events.py:201-215` | 只覆盖 190 只股票；含 2030 年到期数据 |
| `reduce_event` | **0** | `events.py:143-148` | 日更（前 200 只） | `events.py:216-223` | **写入 0 行**：akshare `stock_share_hold_change_cninfo` 失效，异常被 `logger.debug` 吞掉 |

---

## 3. 缺陷清单

### P0（数据正确性崩塌 / 直接影响交易决策）

#### P0-1 北交所涨跌停参考价按 10% 落库（应为 30%），25.7 万行全错
- **位置**：`aiq/common/constants.py:27-38`（`price_limit_ratio`）；`PRICE_LIMIT_BOARDS` 仅 `constants.py:4-17` 的 12 个前缀；`_with_market` 明知存在北交所（`provider.py:62-63` `("4","8","92")→bj`），`instrument.board` 也有 331 只 `920`
- **现象**：`price_limit_ratio("920000")` → prefix `920` 不在分支里 → 落到 `PRICE_LIMIT_BOARDS.get(prefix, 0.10)` = **0.10**，而北交所是 **30%**（`constants.py:34` 只对 688/689/300/301/302 给 20%）
- **证据**（只读 SQL，按板块 × `limit_up/LAG(close)-1` 分桶）：
  - `920` 板块 256,861 行中 **255,484 行(99.5%) 比例≈10%**，仅 438 行 >28%
  - 北交所日线 **258,413 行**，其中 `limit_up` 非空 257,192 行 → **全部按 10% 推导**
  - 实例：`920001` 2026-09-29 `close=11.16`、`limit_up=12.39`（=昨收×1.10）
- **影响**：回测撮合/一字板/涨停不可买判定（`backtest/broker.py:85,128`、`engine.py:304,316`）对这 331 只股票全错 —— 振幅 10%~30% 的交易日会被误判为"涨停封死不可成交"或"跌停不可卖"。当前 `universe.boards` 未含 920，所以**实盘尚未踩到，但回测/训练池一旦纳入即污染**；且 `instrument` 已经有 331 只北交所股票在册。
- **附带**：`302` 前缀在 `price_limit_ratio` 里是 20%，但实测库里 1,242 行 302 按 10% 落库（`n10=1232`）→ 函数与历史数据互相矛盾，说明历史上改过档位却未回填。ST 顺序也有陷阱：688/300 的 ST 走 20%（符合规则），但 `is_st` 是**当前**标记，被 `_normalize_bars` 施加到 1830 天全历史（P2-6）。
- **修复**：档位表驱动化，`{板块前缀: ratio}` 增 `920/8xx/4xx = 0.30`；`price_limit_ratio` 改为 `profile` 参数；对已有 258,413 行北交所日线重跑 `backfill_suspension.py`（其 bracket 自校验会自动把错的 NULL 掉）。

#### P0-2 收盘价序列混装"不复权 / 前复权"两种价格基，且设计上永久无法修正
- **位置**：`provider.py:400-406`（`sina_raw` 明确标注"不复权"）、`provider.py:410-418`（`sina` 前复权）、`sqlite_store.py:382-395`（`ON CONFLICT ... WHERE daily_bar.source = excluded.source`）
- **现象**：同一 symbol 的健康历史里，不同交易日由不同源的行情写入：
  - `sina_raw`（**不复权**）177,584 行，跨 2020-01-02 ~ 2026-09-29
  - `eastmoney` 6,254,561 行（2021-07-01 ~ 2026-08-07，前复权）、`sina` 1,242,076 行（前复权）、`tencent` 3,704、`baostock` 365
  - **实测 5,535/5,535 只股票全部混了 ≥2 个源**
  - `upsert_bars` 的 `WHERE daily_bar.source = excluded.source` 意味着：一旦某日被 `sina_raw` 写进去，后续任何前复权源（东财/新浪/腾讯/baostock）**永远不会覆盖它**
- **证据**（窗口函数逐股算日收益）：
  - |日收益| > 50%：**664 行，其中 619 行(93%) 发生在数据源切换点**
  - 21%~50%：1,978 行，1,134 行(57%) 在切换点
  - > 21%：2,642 行，1,753 行(66%) 在切换点
  - 源对分布 Top：`eastmoney->sina_raw` 884、`sina_raw->baostock` 270、`baostock->sina` 190、`sina_raw->eastmoney` 175
  - 污染日 Top：2026-09-10(270 行)、2026-09-11(266 行) —— 与"资金流/日线回填"操作日吻合
- **影响**：① `f_ret_1/5/20/60`、`f_dist_high_*`、MA/RSI 等全部技术因子被假跳变污染；② 前向收益标签（h=20）在跳变处产生 ±50% 的假标签；③ README 声称的"除权跳变守卫（T+1 gap>±21% 剔除）"会把大量**真实**样本一起剔除（把源切换误判成除权），样本量与分布双失真；④ `_drop_polluted`（`incremental.py:215-252`）阈值 1000% 对此完全无效
- **修复**：`sina_raw` 必须在前复权口径下换算（或干脆只允许一个复权源写入）；`upsert_bars` 改为"前复权优先"的有序源优先级（eastmoney > sina > baostock > tencent > sina_raw），并允许高优先级源覆盖低优先级；给 `daily_bar` 增 `adj` 列显式标注价格基（README 里"没有 adj 列"的说法本身是历史债）。

#### P0-3 估值表 12% 是非交易日"幻影行"，且新鲜度自检被它骗过
- **位置**：`valuation.py:20-47`（`fetch_valuation_akshare` 两个序列 outer merge on date）、`incremental.py:112-133`（`check_valuation_freshness` 取 `MAX(trade_date) WHERE pe_ttm IS NOT NULL`）、`jobs.py:157-165`
- **现象**：
  - `daily_valuation` 1,904 个不同日期，而 `daily_bar` 只有 1,635 个交易日 → **632 个非交易日、780,080 行**（占全表 11.9%）
  - 每个月 `nd=30/31`（日历日数）而非交易日数；`nd_pe=31`（pe 覆盖所有日历日）、`nd_tr≈20`（换手只覆盖交易日）
  - 最新 `pe_ttm` 非空日期 = **2026-09-27（周日）**
  - 换手率/流通市值最后一天 = **2026-09-21**，之后 09-22/23/24/28/29 五个交易日全部 `turnover_rate IS NULL` → **每日估值增量自 09-22 起静默失效**
- **影响**：① `check_valuation_freshness(max_stale_days=21)` 用 Sunday 行判定 → 09-22 至今 8 天仍报"新鲜"，`valuation_stale` 告警永不触发（正是 HANDOFF 担心的"静默失效场景"）；② `f_turnover`/`f_market_cap_log` 在最近 5 个交易日为 NaN → 训练/推理分布错位；③ 12% 表体积（~150 MB）纯浪费；④ `f_pe_ttm` 的 ffill（`features/pipeline.py:558-560`）跨周末行搬运，掩盖覆盖缺口
- **根因链**：百度源返回含日历日序列（或 pe/pb 两序列日期栅格不同 → `valuation.py:42` outer merge 取并集），写入端未做交易日过滤；`done_syms` 断点续传导致每次运行只补一部分 symbol，于是幻影日呈现"部分覆盖"（09-26:369、09-19:2354、09-13:5533 全量）
- **修复**：`upsert_valuation` 前用 `trade_date IN (SELECT trade_date FROM daily_bar)` 过滤（或直接查交易日历）；`check_valuation_freshness` 改用"最近交易日"比对并区分"pe 新鲜"与"turnover 新鲜"两个独立指标；补一次 09-22 起的 `update_valuation_snapshot`。

#### P0-4 生产库无写隔离：审计期间被并发写入，回测/审计不可复现
- **位置**：`sqlite_store.py:197-212`（仅 `busy_timeout=5000`，无写锁、无"审计/只读"模式）；`task_lock.py` 只保护"任务"，不保护"库"
- **现象**：本次审计（全部只读连接）期间：
  - `daily_bar` 行数 7,678,290 → 7,684,789（**+6,499**），`aiq.db` mtime 23:38:36、`aiq.db-wal` 5.4 MB 活跃 mtime 23:38:53
  - 新增行：2026-09-30 与 2026-10-08~10-22，**543 只/日**，全部 `source='sina_raw'`，板块仅 000(411)/001(120)/002(63)
  - 结果是 `MAX(trade_date)` 从 2026-09-29 跳到 2026-10-22，而当日覆盖率只有 543/5,535 ≈ 9.8%
- **影响**：① 任何"日线末日 = MAX(trade_date)"的判定在此刻都读到 10-22，触发 `stages/features.py:115` 的 `<1000` 回退（543<1000 → 回退 09-29）—— 这恰好是 HANDOFF 6.6「asof 疑点」的机制复现；② `data_version` 设计（PK 含 `data_version`）本意是"数据快照隔离"，但全库只有 `v1` 一个版本、且写入不受控 → **回测/训练结果不可复现**；③ 审计/回归期间无法冻结数据基线
- **修复**：引入 `data_version` 真实滚动（每次全量刷新生成新版本、只读旧版本供回测）；对"审计/回测"提供只读账号或 `PRAGMA query_only`；把 `task_lock` 扩成"库级写锁"（`aiq.db.wlock`），所有写路径（含脚本）必须持锁；本轮已发现 3 个脚本直接 `sqlite3.connect(db)` 绕过 `SqliteStore`。

#### P0-5 情绪特征加载无过滤：6.2M 行 × 7.7M 行 join，单次 49.8 秒
- **位置**：`aiq/features/pipeline.py:35-54 `load_sentiment_by_date``（`SELECT ... FROM fund_flow_daily ff LEFT JOIN daily_bar b ON ...` —— **无 WHERE、无日期下界、无 symbol 过滤**）；调用点 `stages/features.py:132`（每周期）、`train.py`（每训练）
- **证据**（只读计时）：`SELECT COUNT(*) FROM fund_flow_daily ff LEFT JOIN daily_bar b ON b.trade_date=ff.trade_date AND b.symbol=ff.symbol` → **49,805 ms，返回 6,214,338 行**；`COUNT(*) FROM fund_flow_daily` 单表 9,222 ms
- **影响**：每次周期在这一步就要把 621 万行 × 6 列读进 Python（`list[dict]`，按每行 ~300 B 估算即 GB 量级），叠加 `bars_bulk_map` 的 760 万行驻留 → **HANDOFF 记载的"特征阶段 OOM（numpy 分配 512MB 失败）"有明确的直接原因**。且该函数把全历史都装进内存后，实盘只用到最后一个日期。
- **修复**：加 `WHERE ff.trade_date >= ?`（训练用 `train_start`，实盘用"最近 30 个交易日"）；`amount` 改从 `daily_bar` 按 (symbol,date) 精确取或直接在 SQL 里算出 `f_main_net_ratio`；`limit_up_pool`/`lhb_record` 同样加日期下界。批量查询应分批 + 生成器。

---

### P1（错误但尚未立刻致命 / 静默失效 / 契约不一致）

#### P1-1 停牌标记形同虚设：`suspended=1` 全表 27/7,678,290
- **位置**：`incremental.py:206-211`（唯一推导处，且只在 `"suspended" not in g.columns` 时执行）；`fetch_daily_baostock.py:81`（硬编码 `suspended: 0`）；`paper.py:119-121`（第 2 套定义）；`backfill_suspension.py:55-57`（第 3 套定义，从未执行）
- **证据**：
  - `SELECT suspended, COUNT(*)`：`suspended=1` → **27 行**
  - 真正"无量同价"（`volume<=0 AND open=close`）→ **7,648 行，其中 7,636 行 suspended=0**
  - 每日 `susp` 列几乎恒 0（09-29:0、09-28:1、09-10:2）
- **影响**：`backtest/engine.py:304,316,359` 与 `backtest/broker.py:85,128` 共 5 处 `bar.suspended` 分支**从不触发** → 回测把停牌日当正常交易日撮合（用停牌前的价格成交），模拟盘同理；训练标签里停牌期收益为 0 被误当"真收益"。README「停牌推导已统一」与实测相反。
- **修复**：跑一次 `backfill_suspension.py`（可修 7,636 行）；把停牌推导移入 `upsert_bars` 的写路径（唯一实现）；`fetch_daily_baostock` 删掉硬编码 0；`paper.py` 复用同一函数。

#### P1-2 涨跌停参考价历史缺口：2026-08-04~08-13 每日 4,100+ 行 NULL
- **位置**：`incremental.py:161-212`，`sqlite_store.py:391-392`（COALESCE 保守），`backfill_suspension.py`（未执行）
- **证据**（`SUM(limit_up IS NULL)` / 当日行数）：2026-08-04 4,115/5,530、08-05 4,121、08-06 4,118、08-10 4,270、08-12 4,123、08-13 4,212；08-14 起降到 0~90 行（占 0.4%~1.6%）
- **影响**：8-04~8-13 的回测/回放中，涨停不可买/跌停不可卖判定退化为"无限制"；这段时间正是策略变更密集期（行业中性上线前后），回测对比不可信
- **修复**：`backfill_suspension.py --dry-run` 先核对规模，再全库执行；把"参考价缺失率"纳入 `selfcheck`（当前自检完全不看这两列）。

#### P1-3 `fund_flow_daily.main_net` 双口径混存，2026-09-14 发生结构断裂
- **位置**：`sentiment_sources.py:96-104`（THS「净额」→ `main_net`，超大/大单留 NULL）+ `incremental.py:450-454`（当日写入）；vs `backfill_fund_flow.py:51`、`backfill_fund_flow_sina.py:72`、`fund_flow_backfill.py:107`（新浪 `r0_net+r1_net` = 主力净额）
- **证据**（按日 `SUM(super_large_net IS NULL)` / `SUM(turnover_rate IS NOT NULL)`）：
  - 2026-09-01~09-10：`sl_null=0`、`tr_nn=0`（全部新浪主力口径）
  - 2026-09-11：16 行新口径（切换当天）
  - **2026-09-14 起：`sl_null = 全部行`、`tr_nn = 全部行`**（纯 THS 总净额口径）
  - 两种口径的公式不同：主力净额(特大+大单) vs 总净额(全部委托)
- **影响**：`f_main_net`、`f_super_large_net`、`f_large_net`、`f_main_net_ratio` 在最近 12 个交易日发生**语义切换**：模型在 2021-07~2026-09-10 学到的是"主力净流入"，最近 12 天变成"总净流入"，且后两列全 NULL。行业状态特征（`stages/features.py:72`）也吃同一列。
- **修复**：拆列（`main_net_ths` / `main_net_sina`）；或统一到一种口径并整表重刷（`fund_flow_backfill.py --mode all` 已具备能力，但默认 `--start 2026-08-25` 只刷近期）；在 schema 里加 `source` 列标注口径来源（`daily_bar` 已有此设计，资金流表缺）。

#### P1-4 三个回填脚本用 `INSERT OR REPLACE ... NULL` 擦除增量列 + 断点文件先写后落库
- **位置**：`backfill_fund_flow.py:98-101,110-113`、`backfill_fund_flow_sina.py:127-130,142-145`、`fund_flow_backfill.py:187-190,200-203`（全部 `VALUES(?,?,?,?,?,?,NULL,NULL)`）；`backfill_fund_flow.py:91`、`backfill_fund_flow_sina.py:119`（`dfh.write(sym)` 在 `buf` 落库之前）
- **现象/影响**：① `INSERT OR REPLACE` 是整行替换，`turnover_rate`/`amount` 被写成 NULL —— 这正是 `sqlite_store.py:456-460` 对 `daily_valuation` 已经修过的坑（那次用 COALESCE 解决），**资金流表没有同等保护**。实测 2026-09-14 起 `turnover_rate` 全部非空、2026-09-10 之前全部为 NULL，说明增量写入的列随时可能被下一次回填清掉。② 断点文件按 symbol 逐条 flush，但行缓冲到 4 万/10 万行才 commit → 进程被杀时，已标记 done 的 symbol 的数据**永久丢失且不会重抓**。
- **修复**：改 `ON CONFLICT DO UPDATE ... COALESCE(excluded.x, table.x)`；断点文件改为"落库成功后批量写入"（或记录到库里 `app_state`）；给回填脚本加 `--dry-run` 和单实例锁（`fund_flow_backfill.py` 已做）。

#### P1-5 `fetch_valuation_akshare` 对"只有 PB 没有 PE"的股票抛 KeyError → 亏损股永久无估值
- **位置**：`valuation.py:33-47`：若 `pe.empty and not pb.empty`，`out` 只有 `pb_mrq` 列，随后 `return out[["symbol","trade_date","pe_ttm","pb_mrq"]]` → **KeyError: pe_ttm**
- **影响**：百度源对亏损公司不返回市盈率（这是常态，A 股约 15~20% 公司亏损）→ 每次抓取抛异常 → `fetch_valuation.py:103-118` / `valuation.py:94-106` 重试 3 次后放弃并只 print/logger.warning → 这些股票在 `daily_valuation` 里**永远没有 pb**，而 `f_pb_mrq` 是低估值因子的唯一来源（`features/pipeline.py:515` 声称 pb 单因子 IC -0.032、模型级 +5% IC）→ **系统性剔除亏损股，价值因子带幸存者偏差**
- **证据侧写**：`daily_valuation` 每日 `pb` 覆盖 5,568 / `pe` 覆盖 1,100~2,800（差异巨大），说明 pe 缺失是普遍现象；只有 pb-only 的股票本应成功写入却因 KeyError 全丢
- **修复**：`out` 里先建好两列（`pe_ttm`/`pb_mrq` 缺失时置 NaN）；把"pe 缺失"与"抓取失败"区分计数并落 `app_state`。

#### P1-6 `market_cap` 一列三种语义、五处写入
- **位置**：
  - `provider.py:245` EmQuote：`market_cap=f20`（东财 f20=**总市值**）、`float_cap=f21`（流通市值）
  - `provider.py:103-104` Tencent：`market_cap=idx44`、`float_cap=idx45`（qt.gtimg 的 44 是**流通市值**、45 是总市值 → 与 EmQuote 语义相反）
  - `incremental.py:101-106`：`daily_valuation.market_cap = float_cap`（**流通市值**，docstring 明说）
  - `incremental.py:151-157`：`fundamental.market_cap = fundamental.total_cap = f20`（**总市值**，注释"原写 float_cap 是脏数据"）
  - `fetch_valuation.py:52-55`：`market_cap = close × outstanding_share`（流通市值）
  - `config.yaml:15`：`min_market_cap: 2000000000.0  # 最低流通市值（元）`，但 `universe.py:36-40` 过滤的是快照的 `market_cap`（东财路径=总市值、腾讯路径=流通市值）
- **影响**：① 同一阈值在两种数据源下含义不同 → 股票池规模随"哪个源答话"漂移；② `f_market_cap_log`（`features/pipeline.py:535`）在训练集里是流通市值、在部分实盘日是总市值；③ `ml.residual_neutral_size=false` 的注释依据（fundamental.market_cap 全 NULL）已过期 —— 2026 年 109,517 行里有 98,456 行有 pe 且有 market_cap
- **修复**：拆列 `total_mv` / `float_mv`；`universe` 明确用 `float_mv`；给 `daily_valuation`/`fundamental` 加口径注释列或独立表。

#### P1-7 事件数据大面积僵尸
- **位置**：`events.py:129-152`（`fetch_reduce` 用 `ak.stock_share_hold_change_cninfo`，逐股循环，异常 `logger.debug` 吞掉）、`events.py:50-61`（`_recent_report_periods`）、`jobs.py:193`（`update_events(store, symbols[:200])`）
- **证据**：`reduce_event` **0 行**；`forecast_event` 116 行、最新 `announce_date=2026-04-28`（**5 个月未更新**）、112 条集中在 2026-01；`unlock_event` 1,228 行但只覆盖 190 只股票
- **影响**：`load_events_asof`（`events.py:175`）返回的 `f_forecast_change_pct` / `f_reduce_ratio` / `f_unlock_days_away` 基本是常量或空 → LLM 裁定上下文（`stages/agent.py:94`）长期缺事件面信息；且失败只在 DEBUG 级可见，生产日志（INFO）里完全静默
- **修复**：异常改 WARNING 并落 `app_state`；`symbols[:200]` 改为按池全量 + 分日轮转；`reduce_event` 换数据源或直接下架该特征（避免"假特征"）。

#### P1-8 `fundamental_old` 迁移不可重入 → 32 万行僵尸表 + 新表被合成行污染
- **位置**：`sqlite_store.py:277-308`（每次打开库都跑）
- **现象**：`ALTER TABLE fundamental RENAME TO fundamental_old`（286）在 `fundamental_old` 已存在时必然抛 `table fundamental_old already exists` → 被 `except Exception` 吞掉（307-308，只 print）；而 `fundamental` 的 PK 已经是新的 → 判断条件（285）永不再成立 → **迁移永不重试，`fundamental_old` 永久留存**
- **证据**：`fundamental_old` 323,885 行（announce 1990-04-30 ~ 2026-08-30）、`fundamental` 426,612 行（~2026-09-21），两表 5,533 只股票完全重叠 → 数据已靠重抓补齐，僵尸表纯占空间
- **附带**：`incremental.py:390-403` 每天追加一行"request_date=今天"的合成估值行（5,533 行/天）→ `fundamental` 以 **+1.4M 行/年**增长，而 `load_fundamentals_many`（`sqlite_store.py:441`）**不加日期过滤**整只股票全量取 → 单只老股票一次要取 250+ 行无用的合成行
- **修复**：迁移加 `DROP TABLE IF EXISTS fundamental_old` 前置 + 成功后才 DROP；把合成估值行移到 `daily_valuation`（它本来就在写）；`load_fundamentals_many` 加 `start` 参数。

#### P1-9 `commodity_daily` 不在建表脚本内 → 新库/便携版静默缺特征
- **位置**：`sqlite_store.py:12-191` 无 `commodity_daily`；写入 `jobs.py:185-186`；读取 `train.py:210`、`stages/features.py:82`
- **影响**：任何新建库（`aiq init`、便携版首次启动、`migrate_schema.py` 的 `need` 清单也没列它）都没有这张表 → 沪铜增量 `INSERT` 抛异常 → 被 `jobs.py:188` 的 `except` 变成一条 WARNING → `f_cu_mom_20/60` 特征整列消失，且训练侧列集与推理侧不一致（或整列 NaN）。同理 `backtest_run.note` 列也不在 `_SCHEMA`。
- **修复**：把 `commodity_daily` 移入 `_SCHEMA`；`INSERT` 显式列名；建表脚本与代码同源（生成式 schema）并在启动时做"表/列齐全性断言"。

#### P1-10 as-of 末日判定：不带 data_version、全表扫 7.68M 行、阈值与 Guard 脚本不一致
- **位置**：`pipeline/stages/features.py:109-126`（`SELECT MAX(trade_date) FROM daily_bar`、`SELECT COUNT(*) ... WHERE trade_date=?`、行数阈值 `< 1000`）；同样不带 `data_version` 的还有 `jobs.py:203-206`、`train.py:121`、`selfcheck.py:37-38`（这条带了）
- **证据**（EXPLAIN QUERY PLAN + 计时）：
  - `SELECT COUNT(*) FROM daily_bar WHERE trade_date=?` → **`SCAN daily_bar USING COVERING INDEX idx_daily_bar_sym_date`**，实测 **841 ms**
  - `SELECT MAX(trade_date) FROM daily_bar` → 797 ms；`MAX(trade_date) WHERE trade_date<?` → **1,049 ms**
  - 每个周期至少跑 3 次这类查询（约 2.7 s 纯扫描）
- **影响**：① 多 `data_version` 一旦启用，末日/行数会取到**非当前版本**的日期 → as-of 基准错；② 阈值 1000 与 `ops/check_data_gap.py:16` 的 4000 矛盾（4,000 只才是"健康日"，1,000 只就能通过 as-of 门）→ 覆盖率 20%~72% 的残缺日会被当成正常日打分；③ 全表扫在 7.6M 行的库上每周期固定烧 2.7 s
- **修复**：建 `daily_bar(trade_date)` 索引（或维护 `app_state.last_bar_date` 物化值）；所有"末日"查询统一加 `data_version=?`；两个阈值统一为配置项 `data.min_daily_coverage`。

#### P1-11 `ops/check_data_gap.py`：硬编码生产路径 + 读检查里写库 + 告警去重永久失效
- **位置**：`ops/check_data_gap.py:9`（`sqlite3.connect(r"E:\aiq-portable\data\aiq.db")` 读写模式）、`:12-14`（`date('now','localtime')`）、`:23-29`（去重 + INSERT）
- **证据**：SQL 实测 `SELECT ('2026-09-29 12:00:00' >= '2026-09-29T00:00:00')` → **0**（空格 0x20 < 'T' 0x54），而 `alert_log` 里 `data_gap` 8 行全是空格分隔、`drop` 45 行是 ISO 'T' 格式 → 去重查询**永远查不到自己刚插入的行** → 每分钟巡检都会再插一条
- **影响**：① 绕过 `AIQ_CONFIG`（HANDOFF/ADDENDUM 反复强调的坑），库路径变了就静默检查错库；② "只读检查"实际写库，与并发写入者争锁（无 busy_timeout → 可能直接抛 `database is locked` 让 Guard 误判）；③ `localtime` 违反项目"禁止 naive 本地时间"的纪律（机器时区不是 Asia/Shanghai 时"排除今天"逻辑错）；④ 告警风暴风险
- **修复**：路径取自 `load_config()`；写入改由 API（`store.insert_alert`）并统一 ISO 格式；去重用 `substr(ts,1,10)=?`；只读连接 + `busy_timeout`。

#### P1-12 `fetch_daily_baostock.py`：行内价格空间混用 + 绕过统一归一化
- **位置**：`fetch_daily_baostock.py:66-82`
- **现象**：`close` 来自 `adjustflag=2`（**前复权**），而 `limit_up/limit_down` 用 `raw_close`（`adjustflag=3`，**不复权**）计算 → **同一行里 close 与 limit_up 处于不同价格空间**（相差一个复权因子）
- **影响**：broker/engine 用 `close >= limit_up` 判涨停 → 对 baostock 回填的行恒不成立或恒成立（视复权因子正负），365 行已落库（`source='baostock'`，2026-08-07~09-28）；同时 `suspended` 硬编码 0（P1-1）、`_bs_code`（`:32-33`）除 6 开头一律 `sz.`（北交所/沪指数错）、未走 `_normalize_bars`（无污染清洗、无区间 bracket 自校验）；`st_symbols` 用 `name LIKE '%ST%'`（与 `is_st` 第 3 套判定）
- **修复**：统一在 `_normalize_bars` 里用**同一价格空间**推导（或存原始价 + 复权因子）；把该脚本改成 `update_daily_bars` 的一个 provider 后端而不是平行实现。

#### P1-13 `signal.rl_weight` 自 RL 层删除后无写入方 → 归因脚本近端恒 0；`signal`/`recommendation` 无主键
- **位置**：`aggregate.py:119-131` 的 INSERT 列清单**不含 `rl_weight`**（表里有该列，`sqlite_store.py:64`）；`reconcile.py:73-75` 依赖它做"RL 否决"归因；RL 层已于 2026-08-04 删除（`aggregate.py:111` 注释自述）
- **证据**：`signal` 877,300 行中 258,625 行 `rl_weight` 非空，但只分布在 **76/257 个历史周期**；最近 10 个交易日全部为 NULL。`reconcile.py` 用单条 SQL 跨两个时代取数
- **影响**：`reconcile.py` 的 `ml_only`（`rl_weight == 0`）与 `vetoed`（`rl_weight <= -0.05`）在近期周期永远为 0 条，且 NULL 参与比较结果为 NULL → **"ML 独有触发 0%、RL 建议减持 0%"是结构性假结论**（脚本应改为按 `raw_score`/`news_score` 归因）。另外 `signal` 表无 PK（877,300 行实测 0 重复，但重跑/`replay` 会插重复），`recommendation` 同样无 PK
- **修复**：删 `rl_weight` 列（历史值归档）并重写 `reconcile.py` 归因口径；给 `signal`/`recommendation` 建 `(cycle_id,symbol)` 唯一索引。

---

### P2（性能 / 死代码 / 一致性 / 文档）

| # | 位置 | 问题 | 证据 | 建议 |
|---|---|---|---|---|
| P2-1 | `sqlite_store.py:27` | `idx_daily_bar_sym_date(symbol,trade_date)` 是主键 `(symbol,trade_date,data_version)` 的**前缀重复索引** | 两个索引同时存在（`sqlite_autoindex_daily_bar_1` + `idx_daily_bar_sym_date`），7.68M 行 → 估算 ~150 MB 冗余 | 删掉显式索引，靠 PK 自动索引 |
| P2-2 | `fund_flow_daily` 无 `symbol` 索引 | 按股票查资金流全表扫 | `EXPLAIN`: `SCAN fund_flow_daily`；实测 854 ms（单只股票） | 加 `(symbol,trade_date)` 索引 |
| P2-3 | `signal` 无 `ts` 索引 | 面板/对账按时间区间查 → 全表扫 | `EXPLAIN`: `SCAN signal`；实测 221 ms（877k 行） | 加 `idx_signal_ts` |
| P2-4 | `daily_valuation` 按日查全表扫 | `EXPLAIN`: `SCAN ... USING COVERING INDEX sqlite_autoindex`，实测 748 ms | 加 `(trade_date)` 索引（日更/自检都按日查） |
| P2-5 | `sqlite_store.py:546` | `load_news` 用 `REPLACE(publish_time,' ','T')<=?` → 索引 `idx_news_pubtime` 失效 | `EXPLAIN`: `SCAN news` | 入库即规范化（现已是 'T'），比较改直接 `<=` |
| P2-6 | `incremental.py:187` | `price_limit_ratio(..., is_st=sym in st_symbols)` 用**当前** ST 状态推导 1830 天历史 | 208 只 ST × 全历史 | ST 状态应带生效区间表 |
| P2-7 | `incremental.py:289` | `start = mx if (mn and mn <= default_start) else default_start` → 只能补"末端缺口"，**中间断档永不修复** | 13 只 symbol 的末端日期早于全库末日（采集时末日=2026-09-29） | 加"逐日覆盖对账 + 缺口补抓"任务（现只有 `check_data_gap.py` 看全局末日） |
| P2-8 | `incremental.py:286` | `if mx and mx >= end: return 0` —— 当日任何一行入库就跳过后面的补抓 | 与本轮 "543 只 vs 5,523 只" 场景叠加会永久卡住 | 判据改成"当日覆盖率 ≥ 阈值" |
| P2-9 | `universe.py:27-34` | 未排除停牌；`min_market_cap` 过滤的列语义随源变化（P1-6） | README L9 声称"自动排除 ST、停牌、流动性不足" | 用 `suspended`/`volume==0` 排除；明确定义市值口径 |
| P2-10 | `industry.py:18-27` | `load_industry_map` 只要库里有**任意一行**非空就永不刷新；`_fetch_and_store` 部分板块失败也落库 | `instrument.industry` 5,533/5,533 全非空，但无任何刷新路径（`update_instruments` 不写 industry 列） | 加"全量刷新 + 覆盖度阈值 + 时间戳"，低于阈值不覆盖 |
| P2-11 | `industry.py:75-77` | `UPDATE instrument SET industry=? WHERE symbol=?` 对不在 `instrument` 的代码静默 no-op | — | 用 upsert 或统计未命中数 |
| P2-12 | `calendar.py:41-53` | 缓存文件存在但 JSON 损坏时（`dates=None`），7 天内**不会重抓** → `is_trade_date` 回退工作日近似 | 代码路径 | 解析失败即视为过期 |
| P2-13 | `calendar.py:25` | 日历缓存写 `cfg["paths"]["data_dir"]` → 开发/生产两套 config 各存一份，`AIQ_CONFIG` 不一致时行为分叉 | — | 缓存跟随库路径 |
| P2-14 | `selfcheck.py:37-48` | 新鲜度只看 `MAX(trade_date)`，**不看行数/覆盖率** | 本轮 543 行/日 的库会被判"今天很新" | 融合 P1-10 的覆盖率指标 |
| P2-15 | `task_lock.py:20-34` | `_pid_alive` 用裸 `OpenProcess`，Windows PID 复用会误判存活（ADDENDUM #10 已记录） | 代码 | 校验进程名/exe 路径 |
| P2-16 | `task_lock.py:52-54` | 任何异常都 `return True`（继续跑）且**不写 PID** → 锁形同放弃 | 代码注释自称"保守" | 至少写 PID 并 warn |
| P2-17 | `task_lock.py:63` | `release_task_lock` 对未持有锁的 name 会 `release()` → `RuntimeError: release unlocked lock` | 代码 | 用 `locked()` 判断 |
| P2-18 | `provider.py:124-126` | `qfqday` 空列表判真值后回退 `day` —— 指数可用，但**同一接口混用复权与不复权**（`day` 是不复权） | 注释自述 | 显式区分，别在同一字段兜底 |
| P2-19 | `provider.py:283-300` | 东财熔断是**进程级全局变量**，周期子进程各自一份 → 熔断状态不跨进程 | 代码 | 落 `app_state` |
| P2-20 | `provider.py:321-326` | `_backoff_if_rate_limited` 只在异常文本里找 "456"/"501"，`requests` 抛的不是 HTTP 状态时会漏 | 代码 | 用 `resp.status_code` 判定 |
| P2-21 | `sentiment_sources.py:26-35` | `_retry` 对**所有**异常重试 3 次（含 KeyError/列名变更），每次 sleep 2s/4s | 代码 | 只对网络类异常重试 |
| P2-22 | `sentiment_sources.py:106,132` | `df[cols["股票代码"]]` / `df[cols["代码"]]` 硬取列名，akshare 改列名即 KeyError（被上层 `except` 吞掉） | 代码 | 列名缺失时显式报错并落 `app_state` |
| P2-23 | `events.py:40-47` | `ensure_schema` 用 `split(";")` 拆 SQL 建表；`load_events_asof` 每次都调用 → 每周期执行 3 条 DDL | 代码 | 建表统一进 `_SCHEMA` |
| P2-24 | `events.py:200` | `float(mx or 0) + float(mn or 0)` 把"缺失"当 0 → 业绩预告上下限只填一侧时均值错 | 代码 | 单侧缺失时不取均值 |
| P2-25 | `jobs.py:185-186` | `INSERT OR REPLACE INTO commodity_daily VALUES(?,?,?,?)` 无列名 | 代码 | 显式列名 |
| P2-26 | `jobs.py:108,113` | `acquire_task_lock` 重复 import 两次 | 代码 | 删一行 |
| P2-27 | `reconcile.py:54,68,78` | 字符串里 `"\\n"` → 输出字面 `\n`（打印错行） | 代码 | 改 `"\n"` |
| P2-28 | `backfill_suspension.py:18` | `import pandas as pd` 未使用 | 代码 | 删 |
| P2-29 | `backup_db.py:10` | `import shutil` 未使用；`sqlite3.connect(str(db))` 以**读写**打开源库；无剩余空间检查（3×2.7GB≈8GB 落在 E 盘）；无备份完整性校验 | 代码 | 只读 URI 打开源；备份后 `PRAGMA integrity_check`；检查磁盘 |
| P2-30 | `migrate_schema.py:28-35` | `need` 清单缺 `daily_bar`/`daily_valuation`/`commodity_daily`/`position_archive` → 报"表齐全"却缺关键表 | 代码 | 从 `_SCHEMA` 自动生成清单 |
| P2-31 | `migrate_schema.py:37-42` | 重试分支里**新建第二个 `SqliteStore` 且不关闭第一个**（连接泄漏），且该分支逻辑上不可能生效（第一遍已建表） | 代码 | 删除死分支 |
| P2-32 | `check_db_tables.py:21` | 以读写模式 `sqlite3.connect`；`required` 集合**不含 `daily_bar`**（最关键的表） | 代码 | 只读 + 补清单 |
| P2-33 | `backfill_fund_flow.py:60`、`backfill_fund_flow_sina.py:85` | 默认 `--db D:\ai-quant-data\sandbox\aiq.db`（硬编码，绕过 `AIQ_CONFIG`）；断点文件写在库目录（污染生产目录） | 代码 | 默认取 `load_config()` |
| P2-34 | `backfill_sentiment.py:27-29` | `SELECT DISTINCT trade_date FROM daily_bar` 无 `data_version` 过滤、无"已完成"断点 → 重跑重抓全部 | 代码 | 加 `data_version` + 已完成集 |
| P2-35 | `fetch_valuation.py:85-93` | `--turnover` 模式的 `done_syms` 用 `market_cap IS NOT NULL`，而 `update_valuation_snapshot` 每天也在写 `market_cap` → 日更碰过的股票会被永久跳过 | 实测 `val_tr_dates=1262` 天（历史确有换手），故问题当前未暴露，但语义已错 | done 判据按列独立 + 时间窗 |
| P2-36 | `fund_flow_backfill.py:117-132` | 陈旧锁检测用 `os.kill(old, 0)` —— **Windows 上 `os.kill` 会 `TerminateProcess`**（`task_lock.py:21` 的注释正是在躲这个坑），即"检查并发"变成"杀掉并发进程" | 代码 + `task_lock.py:21` 注释自证 | 复用 `task_lock._pid_alive` |
| P2-37 | `fund_flow_backfill.py:9` vs `:80-84` | 模块 docstring 说 `main_net` 用新浪 **netamount（总净额）**"与 THS 对齐"，函数 docstring 与代码用的是 **r0+r1（主力净额）**，并声称 netamount"不可替代" | 同文件两处自相矛盾 | 改 docstring |
| P2-38 | `incremental.py:22` | `prune_snapshots` 注释说"按日聚合归档"，但 `snapshot_daily_agg` **无任何读取方** → 白算白存 241,320 行 | 代码 | 删除该表或补读取方（回测/归因） |
| P2-39 | `sqlite_store.py:34-38,578-606` | `feature_table` + `save_features`/`load_features` 全链无调用方 | 表 0 行 | 删表删码（2.5GB pkl 缓存已取代） |
| P2-40 | `sqlite_store.py:114-117` | `backtest_position` 无写入方（`insert_backtest_positions` 不存在），面板在读 | 表 0 行 + `dashboard:1202` | 补写入或删表 |
| P2-41 | `incremental.py:502-523` | `instrument.list_date/delist_date/status` 从不写入 | 5,533 行全 NULL / 全 'active' | 删列或补 IPO 日抓取（IPO 日期是有效因子） |
| P2-42 | `sqlite_store.py:141-143,50-54` | `limit_up_pool.is_zt` 恒 1；`news_sentiment.llm_tokens/latency_ms` 无写入方；`signal.rl_weight` 为历史遗留 | DB 实测（`is_zt` 3,401 行全 1；`llm_tokens`/`latency_ms` 非空 0） | 清理死列 |
| P2-43 | `cli.py:57` | `upsert_snapshot(snapshot, "")` —— ts 为空串 | 当前 0 行（未触发） | 用 `now().isoformat()` |
| P2-44 | `dashboard/app.py:110-121` | 面板直接 `INSERT INTO paper_position` / 读 `position_archive` —— **UI 绕过数据层写库** | 代码 | 走 `PaperAccount` API |
| P2-45 | `point_in_time.py:37-49` | `bars()` 先 `load_bars(end=None)` 取**全部历史**再在 pandas 里过滤（`bars_many` 同病）；`latest_close` 每调用一次重载全历史 | 代码（`bars_bulk_map` 已修，单只路径未修） | 都传 `start` |
| P2-46 | `point_in_time.py:131-135` | `snapshot()` 不做 as-of 校验，直接返回传入的 DataFrame（调用方给错就是未来函数） | 代码 | 校验 `ts <= up_to` |
| P2-47 | `net.py:24-48` | `run_with_deadline` 超时后线程继续跑（daemon 泄漏、无结果回收）；调用方 3 处（`stages/snapshot.py:37`、`stages/news.py:75`、`stages/agent.py:108`）都是"发出去就不管"的用法 | 代码 | 加取消语义或改成有界队列 |
| P2-48 | `README.md:56,134` vs DB | README/注释多处与实现不符（见 §4） | — | 逐条订正 |

---

## 4. 死代码 / 无效配置 / 文档与实现不符

### 4.1 死表 / 死列 / 死函数

| 对象 | 状态 | 证据 |
|---|---|---|
| `feature_table` + `save_features`/`load_features` | 全链无调用方 | 0 行；`grep save_features` 仅定义处 |
| `backtest_position` | 无写入方，面板在读 | 0 行；`insert_backtest_positions` 不存在 |
| `position_archive` | 只有面板手工平仓写 | 0 行 |
| `reduce_event` | 写入必然失败（异常被 debug 吞） | 0 行 |
| `snapshot_daily_agg` | 只写不读 | 241,320 行无读者 |
| `fundamental_old` | 僵尸表 | 323,885 行，PK 已被新表取代 |
| `daily_valuation.ps_ttm` | 无写入方 | 6,560,728 行全 NULL；`pipeline.py:520` 硬编码 NaN 却仍生成 `f_ps_ttm` 列进入特征集 |
| `signal.rl_weight` | 自 RL 层删除后无写入方（历史 76 周期有值、近端全 NULL） | 见 P1-13 |
| `news_sentiment.llm_tokens/latency_ms` | 无写入方 | 9,263 行，两列非空数均为 **0** |
| `limit_up_pool.is_zt` | 恒 1 | 3,401 行 |
| `instrument.list_date/delist_date/status` | 恒 NULL/'active' | 5,533 行 |
| `daily_bar.amount` 于新浪源 | `SinaProvider.daily` 固定 `amount=None` | 2026-10 新增 543 只的 `amount IS NULL`=543/日 |
| `net.run_with_deadline` | 有调用但超时即弃（线程泄漏），见 P2-47 | `stages/snapshot.py:37` 等 3 处 |
| `selfcheck.check` 的 `#5 数据源` | 每次自检都发 1 次全市场东财请求 | 代码 |

### 4.2 无效 / 误导配置

| 配置 | 问题 |
|---|---|
| `config.yaml:15` `min_market_cap: 2000000000.0  # 最低流通市值（元）` | 实际过滤的列在东财路径是**总市值**（P1-6） |
| `config.yaml:22` `residual_neutral_size: false  # fundamental.market_cap 全 NULL` | 注释依据过期：`fundamental` 2026 年 109,517 行里 98,456 行有 pe/market_cap |
| `config.yaml:12` `universe.boards` 不含 920/4/8 | 但 `instrument` 有 331 只北交所股票、日线有 258,413 行 → 数据在、规则不在（P0-1） |
| `config.yaml:125` `max_star_frac: 0.3` | 单簿设计下的"科创板配额"，与两层架构/双轨改造的语义重叠（见 §6） |
| `config.yaml:165` `valuation_backfill: "sun 22:30"` | 周日 22:30 跑，但估值增量自 09-22 就断了 → 调度存在≠数据存在 |
| `config.yaml:13` `include_main_board: false  # 已在 boards 全量覆盖` | 与 `universe.py:23-24` 的 `if include_main:` 分支重复（该分支成了死代码） |
| `ml.ic_retrain_threshold / min_auc / min_best_iteration` | 数据层无法验证，不在本报告范围（见 B/C 审计） |

### 4.3 文档与实现不符（本层相关）

| 文档声明 | 实际 |
|---|---|
| README L9「自动排除 ST、停牌、流动性不足」 | 停牌不排除（`universe.py` 只看 price）；`suspended` 本身恒 0 |
| README L133「增量写入统一推导停牌（无量同价）与涨跌停参考价」+「`backfill_suspension.py` 可对历史库全量回填」 | 停牌 27/7.68M；参考价 8-04~08-13 每日 4,100+ 行为 NULL；脚本从未在生产库跑过 |
| README L130「行业映射：…5621 只成分股」 | `instrument.industry` 5,533 只全非空，但**没有任何刷新路径**（P2-10）；抓取失败会降级为空映射的路径只在"整库为空"时触发 |
| README L56/L134「daily_bar 无 adj 列，勿按列名 adj 查询」 | 真实的坑：同一列混两种复权基（P0-2），这是比"没有列"严重得多的问题 |
| HANDOFF L57「asof 规则：数据末日行数 <1000 → 回退上一交易日」 | 实现存在（`features.py:109-126`），但①不带 `data_version`、②阈值与 Guard 的 4000 矛盾、③查询全表扫（P1-10） |
| HANDOFF ADDENDUM §1「venv 直跑不设 AIQ_CONFIG 就读开发库」 | 数据层有 4 处硬编码/绕过：`ops/check_data_gap.py:9`、`backfill_fund_flow*.py:60/85`、`check_db_tables.py`（参数传入） |
| `sentiment_sources.py:8-9`「资金流历史接口被封锁，历史只能靠每日累计」 | 实际 `fund_flow_daily` 已有 2021-07 起 1,272 个交易日、621 万行（回填脚本生效）→ 注释过期 |
| `events.py:1-6`「失败不阻塞主流程」 | 结果是 `reduce_event` 永久 0 行、预告 5 个月不动（P1-7） |
| `backfill_suspension.py:5`「停牌=无量同价」 | 与 `incremental._normalize_bars:206-211`、`paper.py:119-121`、`fetch_daily_baostock.py:81` **四套不同实现** |
| `valuation.py:5`「本模块负责 pe_ttm / ps_ttm 回补」 | ps_ttm 从不抓、从不写（全 NULL） |
| `fund_flow_backfill.py:9` vs `:80-84` | 同文件两个相反口径声明（P2-37） |

---

## 5. 数据新鲜度与质量实测（只读 SQL）

> 采集时间 2026-10-22 23:29–23:47。**采集期间库被并发写入**（P0-4），`daily_bar` 由 7,678,290 增至 7,684,789。

### 5.1 各表规模与时间跨度

| 表 | 行数 | min | max | 备注 |
|---|---|---|---|---|
| `daily_bar` | 7,678,290（→7,684,789） | 2020-01-02 | 2026-09-29（→2026-10-22） | 5,535 只 × 1,635 交易日 |
| `daily_valuation` | 6,560,728 | 2021-07-01 | 2026-09-27 | 5,917 只 × 1,904 日期（**含 632 个非交易日**） |
| `fund_flow_daily` | 6,214,338 | 2021-07-01 | 2026-09-29 | 5,223 只 × 1,272 交易日 |
| `fundamental` | 426,612 | 1990-04-30 | 2026-09-21 | 5,533 只；含每日合成估值行 |
| `fundamental_old` | 323,885 | 1990-04-30 | 2026-08-30 | 僵尸 |
| `signal` | 877,300 | 2026-07-31 | 2026-09-30 | 257 个周期；hold 99.96% / buy 219 / sell 147 |
| `cycle_log` | 296 | 2026-07-31 | 2026-09-30 | **ok 272 / error 24（8.1%）** |
| `recommendation` | 355 | 2026-07-31 | 2026-09-29 | — |
| `prediction` | 212,369 | 2026-07-30 | 2026-09-29 | 20 个 model_version |
| `limit_up_pool` | 3,401 | 2026-07-20 | 2026-09-29 | **47 个交易日**；07-20 后有 18 个交易日缺失 |
| `lhb_record` | 47,906 | 2024-01-02 | 2026-09-29 | 665 个交易日；缺 12 日 |
| `commodity_daily` | 1,391 | 2021-01-04 | 2026-09-28 | 单品种 CU |
| `forecast_event` | 116 | 2026-01-13 | **2026-04-28** | 112/116 集中在 2026-01 |
| `unlock_event` | 1,228 | 2010-01-04 | 2030-09-11 | 仅 190 只股票 |
| `reduce_event` | 0 | — | — | P1-7 |
| `news` | 12,075 | 2026-03-20 | 2026-09-29 | 全部 `eastmoney公告` |
| `news_sentiment` | 9,263 | — | — | — |
| `agent_verdict` | 3,967 | 2026-07-31 | 2026-09-28 | — |
| `realtime_snapshot` | 150,367 | 2026-09-24 | 2026-09-30 | 仅 4 个交易日（保留 5 日策略生效） |
| `snapshot_daily_agg` | 241,320 | — | — | 无读取方 |
| `model_registry` | 42 | — | — | **全部 status='active'**（退役从未使用） |

### 5.2 每日覆盖率与断档

- **无"稀疏日"**：`daily_bar` 分组后没有任何一天 < 3,000 行（`HAVING n<3000` 空集）。近年覆盖：2020 年 3,228 只/日 → 2021 3,925 → 2022 4,685 → 2023 5,086 → 2024 5,277 → 2025 5,385 → 2026 5,499。
  → **早期严重幸存者偏差**：2020 年只有 3,228 只（真实 A 股约 3,900–4,100 只），退市股从未回填。训练窗口 5 年（`train_years: 5`）恰好覆盖这段。
- **13 只股票停在 09-29 之前**（采集时全库末日=2026-09-29，`HAVING MAX(trade_date)<'2026-09-29'`）。
- 交易日空洞：`limit_up_pool` 缺 18 个交易日、`lhb_record` 缺 12 个交易日（相对 `daily_bar` 的交易日集合）。
- **末端覆盖断崖（审计期间新增）**：2026-10-08~10-22 每日仅 543 行（000/001/002 三个板块），其余 ~5,000 只没有 10 月数据 → 此刻任何"末日"判定都会落在 10-22，而行数 543 < 1,000 会触发 `features.py:115` 的回退逻辑（P0-4 / P1-10）。

### 5.3 字段缺失率

| 指标 | 数值 |
|---|---|
| `daily_bar.suspended=1` | **27 / 7,678,290**（0.0004%） |
| 无量同价但 `suspended=0` | **7,636 行** → 停牌漏标率 99.8% |
| `daily_bar.limit_up IS NULL`（近 30 交易日） | 0.4%~1.6%/日；**2026-08-04~08-13 为 74%~77%/日** |
| `daily_bar.amount IS NULL`（新浪源） | 新浪 `daily` 固定不取 amount；2026-10 新增 543 只/日全 NULL |
| `daily_valuation.ps_ttm` | **100% NULL** |
| `daily_valuation.turnover_rate` 覆盖 | 1,262/1,904 个日期；**2026-09-22 起 5 个交易日全 NULL** |
| `daily_valuation` 非交易日行 | **632 个日期 / 780,080 行（11.9%）** |
| `fundamental.pe` | 仅 2026 年行有值（98,456/109,517），2015–2025 全部 NULL |
| `fund_flow_daily.super_large_net` | 2026-09-14 起 100% NULL |
| `fund_flow_daily.turnover_rate/amount` | 回填期为 NULL，增量期非空 → 反复互相擦除（P1-4） |

### 5.4 数据源与口径实测

| source | 行数 | 时间跨度 | 复权基 |
|---|---|---|---|
| `eastmoney` | 6,254,561 | 2021-07-01 ~ 2026-08-07 | 前复权 |
| `sina` | 1,242,076 | 2020-01-02 ~ 2026-09-18 | 前复权 |
| `sina_raw` | 177,584 | 2020-01-02 ~ 2026-09-29（+本轮新增到 10-22） | **不复权** |
| `tencent` | 3,704 | 2021-08-16 ~ 2026-09-18 | 前复权 |
| `baostock` | 365 | 2026-08-07 ~ 2026-09-28 | 前复权（但 `limit_up` 是不复权空间，P1-12） |

- 每只股票平均混 **3.6 个源**（19,883 个源-股票对 / 5,535 只）；`mixed_src_syms = 5,535`（全部）。
- 假跳变：|日收益|>50% 664 行中 619 行(93%)、>21% 2,642 行中 1,753 行(66%) 发生在源切换点。
- 北交所：`920` 板块 256,861 行，255,484 行(99.5%) 参考价按 10%。
- 资金流口径切换点：2026-09-11（16 行）→ 2026-09-14（全部换口径）。
- `alert_log.ts` 格式：`drop` 45 行 ISO 'T'、`data_gap`/`cycle_check`/`fetch_failed` 共 13 行空格分隔、`industry_drift` 1 行纯日期（P1-11）。

### 5.5 查询性能实测（只读，含 EXPLAIN QUERY PLAN）

| 查询 | 计划 | 耗时 |
|---|---|---|
| `COUNT(*) FROM daily_bar WHERE trade_date=?`（每周期） | `SCAN … COVERING INDEX idx_daily_bar_sym_date` | **841 ms** |
| `MAX(trade_date) FROM daily_bar`（每周期） | `SEARCH … COVERING INDEX`（min/max 优化） | 797 ms |
| `MAX(trade_date) FROM daily_bar WHERE trade_date<?`（每周期） | `SEARCH` | **1,049 ms** |
| `COUNT(*) FROM daily_valuation WHERE trade_date=?` | `SCAN … COVERING INDEX sqlite_autoindex` | 748 ms |
| `COUNT(*) FROM fund_flow_daily` | `SCAN` | 9,222 ms |
| `fund_flow_daily ⟕ daily_bar`（`load_sentiment_by_date`） | 6.21M 行输出 | **49,805 ms** |
| `COUNT(*) FROM fund_flow_daily WHERE symbol=?` | `SCAN`（无索引） | 854 ms |
| `COUNT(*) FROM signal WHERE ts>=?` | `SCAN`（无索引） | 221 ms |

---

## 6. 面向"科创板 / 普通 A 股 双轨拆分"的改造影响评估

> 目标形态：两个独立 profile（`star` = 688/689，`main` = 600/601/603/605/000/001/002/003 + 300/301；北交所建议单独留口子），各自独立股票池、独立模型、独立账簿、独立决策链，同时共享一份行情底座。

### 6.1 必须加 profile 维度的表

| 表 | 需要的维度 | 理由 / 迁移要点 |
|---|---|---|
| `paper_account` | **`profile` PK（或 `account_id`）** | 现在是单账户（1 行）。双轨必须两本账：`id INTEGER PRIMARY KEY` + `profile TEXT UNIQUE`。`PaperAccount` 所有方法都要带 profile |
| `paper_position` | **`profile` + PK(`profile`,`symbol`)** | 现在 PK 只有 `symbol` → 两簿同持一只股票会互相覆盖。实测 8 只持仓 |
| `paper_trade` | **`profile`** | 成交记录需归属账簿，否则对账/绩效无法按轨拆分 |
| `paper_equity` | **`profile` + PK(`profile`,`ts`)** | 现在是 `PK(ts)` → 两簿同分钟互相覆盖（实测 214 行） |
| `model_registry` | **`profile`**（现已有 `regime`） | 双轨必然两个模型族 × 三 regime = 6 个模型。`latest_model(kind, regime)` 需加 profile 参数；`auto_ensemble_k=3` 的"同 regime 最近 3 个"要按 profile 分组 |
| `prediction` | **`profile`**（或靠 model_version 反查，但会拖慢） | 双轨打分不可混池排序；`ml/registry.py` 的 IC 计算必须按 profile 分段 |
| `signal` | **`profile`** | 每周期两轨各出一份 signal；`decision.py:152` 的"持仓替换"去重、`risk_rules` 的行业/持仓上限都要按 profile 分组。**顺带补主键 (cycle_id, profile, symbol)** |
| `recommendation` | **`profile`** | 同上；`cycle.py:169` 的卖出冷却查询 `cycle_id<>?` 也是跨轨逻辑 |
| `cycle_log` | **`profile`**（或 `cycle_id` 内含 profile） | 双轨可以同一 tick 跑两次，也可并行；`n_universe/n_recs` 需分轨统计 |
| `backtest_run` / `backtest_trade` / `backtest_position` | **`profile`** | 双轨回测是两次独立运行；`initial_capital` 也要分轨 |
| `feature_table`（若保留） | **`feature_version` 已够**，但需 profile 命名空间 | 该表已是死表，建议直接删 |
| `instrument` | **`board_group`（派生列，建议落库）** | `board` 已是 3 位前缀（含 920），双轨需 `board_group ∈ {star, main, bse}` 的稳定映射，供所有查询直接过滤，避免每处都写 `substr(symbol,1,3)` |
| `daily_bar` | **不需要 profile**（symbol 已唯一），但**必须补 `adj`（价格基）列** | 双轨共享行情底座的前提是行情先干净。若双轨各自维护一份 `daily_bar`，7.68M 行会翻倍 → 不推荐 |
| `daily_valuation` / `fund_flow_daily` / `limit_up_pool` / `lhb_record` / `commodity_daily` | **不需要** | 按 symbol 关联；profile 过滤在 SQL 层用 `instrument.board_group` join 或应用层完成 |
| `model_registry.params_json` | **`profile` 写入 params** | 便于审计"这个模型是给哪条轨的" |
| `app_state` | **key 前缀**（`star:regime`、`main:regime`） | regime/paused 现已全局（`regime` = `2026-09-30|neutral`）→ 双轨不可能共用同一 regime 判定 |

### 6.2 必须参数化的代码（按侵入度排序）

| 位置 | 现状 | 双轨改造 |
|---|---|---|
| `common/constants.price_limit_ratio(symbol, is_st)` | 前缀硬编码，缺北交所 30% | 改成 `price_limit_ratio(symbol, profile, is_st, is_new_listing)`，档位表含 `bse=0.30`；**这是双轨的核心分歧点**（科创板 20% vs 主板 10% vs 北交所 30% vs ST 5%） |
| `common/constants.lot_size / lot_increment` | 已按 symbol 判定（688→200 股） | 保留，但改为 profile 驱动（北交所 100 股、科创板 200 股起） |
| `data/universe.build_universe(spot, cfg)` | 读 `cfg["universe"]["boards"]` 单一列表 | `build_universe(spot, cfg, profile)`，profile 的板块列表来自 `cfg["profiles"][p]["boards"]` |
| `signals/sizing.effective_sizing(cfg, regime, breadth)` | 全局 `position_frac/max_frac` | 加 profile 维度（科创板波动大 → 更小仓位；`signals.regime.*.position_frac` 需按 profile 覆盖） |
| `signals/risk_rules`（max_positions / max_industry_frac / topk 行业配额 / max_star_frac） | 全局单簿；`max_star_frac=0.3` 是"单簿里限制科创板占比"的补丁 | 双轨后 `max_star_frac` **语义消失**（每轨天然 100%），改为 profile 内的 `max_positions`/`max_industry_frac`；`enforce_topk_industry_cap` 需按 profile 调用 |
| `signals/decision`（趋势过滤/利空过滤/持仓替换/卖出冷却） | 全局单链 | 按 profile 各自跑；`_adaptive_trend_filter` 的通过率统计要分轨（科创板 MA20 跌破率显著更高） |
| `pipeline/cycle.run_cycle` + `pipeline/stages/*` | 单一 universe/单一 recs | 需要 `profile` 参数贯穿 11 个 Stage，或外层循环两次；`CycleContext` 加 `profile` |
| `pipeline/train.run_training` / `ml/lgb_model` | 单一模型族 | 按 profile 各训一份；`auto_ensemble_k` 的选择池要分 profile；`train_min_bars=1200` 对科创板新股（2019 年后上市）可能过严 → 分轨阈值 |
| `backtest/engine` + `backtest/broker` | 全局费率/滑点/`initial_capital` | 分轨费率（佣金下限 5 元对科创板高价股影响不同）；`initial_capital` 分轨 |
| `paper/account.PaperAccount` | 硬编码 `id=1`/`account_name` | 构造函数加 profile；`reset-paper` 需支持按轨重置 |
| `notify/*`（推送/收盘总结/持仓报告） | 全局一份 | 双轨要么两条推送、要么合并叙事先分节；`jobs.close_summary` 取 `realtime_snapshot MAX(ts)` 的逻辑不分轨但持仓必须分 |
| `dashboard/app.py` | 大量全局查询（`paper_equity`/`paper_position`/`signal`/`recommendation`） | 所有涉及账簿/信号的页面加 profile 选择器；`_holdings_meta` 等聚合要分轨 |
| `common/selfcheck` | 全局新鲜度 | 分轨覆盖率检查（科创板 612 只 vs 主板 ~4,900 只，阈值不能共用） |
| `data/industry` | 行业映射全局共享 | 双轨可共享（行业中性标签跨轨一致），但**行业内行业数**在科创板样本稀疏（`DESIGN_two_layer.md` 风险 2 已提） |
| `ml/train.make_labels`（`label_industry_neutral`） | 全市场按 (日,行业) 去均值 | 双轨后需决定：**跨轨按行业去均值**（保持行业中性语义）还是**分轨去均值**（科创板内相对）。前者更合理，但要求标签生成时两轨数据在同一张表 → 支持"单库双 profile 视图"而非物理拆库 |

### 6.3 数据层的三重阻塞（不先修，双轨会放大错误）

1. **P0-1（北交所/板块档位）**：双轨的第一件事就是把档位表变成 profile 属性。现在连主板 vs 科创板的 20%/10% 都是靠 `constants.py` 里两张手写字典维持，且北交所缺失 → 拆轨后每个 profile 都会继承同一个错误。
2. **P0-2（复权基混装）**：双轨意味着"科创板用一套行情、主板用另一套"，一旦按 profile 分别抓取，源切换点会成倍增加 → 假跳变只会更多。**必须先收敛到单一复权基 + 源优先级，再拆轨**。
3. **P0-4（无写隔离/单 data_version）**：双轨要求"两条轨的数据基线一致"（同一天、同一 `data_version`）。现在全库只有一个 `v1` 且可被任意进程写 → 两轨跑在同一天却读到不同数据是必然。**先落实 data_version 滚动 + 库级写锁，双轨才有可复现性**。

### 6.4 建议的最小改造路径（数据层）

1. **Step 0（前置，1 天）**：`price_limit_ratio` 表驱动 + 北交所 30% + 重跑 `backfill_suspension.py`；`daily_valuation` 过滤非交易日；`fund_flow_daily` 加 `source` 列并统一口径。
2. **Step 1（契约层，1–2 天）**：`instrument.board_group` 落库 + `universe.build_universe(profile)`；`config.yaml` 增 `profiles: {star: {...}, main: {...}}`（boards / position_frac / max_positions / lot / limit_table）。
3. **Step 2（账簿层，2 天）**：`paper_*` 四表加 `profile`（含 PK 调整 + 迁移脚本，幂等）；`PaperAccount(profile)`；`signal`/`recommendation`/`cycle_log`/`prediction`/`model_registry` 加 `profile` 列（先可 NULL，双写过渡）。
4. **Step 3（模型层，2 天）**：训练/推理按 profile 分组；`latest_model(kind, regime, profile)`；IC/评估按 profile 分段；**先灰度只读对比**（同一天两轨各自打分，只落 signal 不落 recommendation）。
5. **Step 4（决策层）**：`decision`/`risk_rules`/`sizing` 参数化；`max_star_frac` 删除。
6. **回滚开关**：`profiles.enabled: false` 时退化为现状单簿（所有 profile 列取默认值 'main'），必须验证这条路径（参考 `ml.two_layer: false` 的设计）。

---

## 附录 A：本次审计的取证脚本（只读，均在 `research/_audit_A/`）

| 脚本 | 内容 |
|---|---|
| `db_probe.py` / `show1.py` | 36 表清单、schema/PK、行数、data_version 分布 |
| `db_probe2.py` | EXPLAIN QUERY PLAN、分区行数、字段缺失率、格式一致性、死表核对 |
| `db_probe3.py` | 源混写、涨跌停档位分桶、口径切换、僵尸表、市值/ST 一致性 |
| `db_probe4.py` | 复权基混写的假跳变归因、估值月度覆盖、事件新鲜度、持仓价格新鲜度 |
| `db_probe5.py` | 并发写入取证（文件 mtime / WAL / 增量行归属） |
| `db_probe6.py` | 热查询耗时（P0-5 / P1-10 的证据） |

全部连接串为 `file:E:/aiq-portable/data/aiq.db?mode=ro`（`db_probe4.py` 例外地写了一张 `TEMP TABLE`，属临时库，不触生产库）。

## 附录 B：与本报告相邻但不在范围内的观察

- `pipeline/stages/features.py:109-126`（as-of 末日判定）与 `features/pipeline.py:35-54`（情绪全量加载）虽在 pipeline 层，但属于**数据读取契约**，已纳入 P0-5 / P1-10 一并评估（归属请与 pipeline 审计员交叉确认）。
- `paper.py:102-127` 存在**第 5 套**涨跌停/停牌推导（用快照 `change_pct` 反推昨收 + `name LIKE '%ST%'`），与 `constants.py`、`incremental._normalize_bars`、`fetch_daily_baostock.py`、`backfill_suspension.py` 共 5 处口径，**双轨改造前应统一为 1 处**。
