# B 审计报告：特征层（features / 特征契约 / 反泄漏测试）

> 审计对象：**task-2**（特征工程）
> 源码：`E:\ai-quant`（git `main`，基线 commit **8b76f4f**）
> 生产：`E:\aiq-portable`（`config\config.yaml`、`data\aiq.db` **2.64GB / 36 表**，全程 `mode=ro` 只读）
> Python：`D:\ai-quant-data\venv\Scripts\python.exe`（3.12.10 / pandas 3.0.5 / numpy 2.5.1 / lightgbm 4.7.0）
> 审计时刻：2026-10-22 23:30 ~ 2026-10-23 00:20
> 实测脚本：`research/_audit_B/{db_profile,measure,probe,unit_checks,mem_sentiment,mem_valuation,coverage_val,snapshot_leak,model_cols,family}.py`

## 0. 一页结论（TL;DR）

1. **特征数值本身是干净的**：119 个 `f_*` 列中，逐点（实盘 `compute_features`）与批量（训练 `compute_features_bulk`）在**同一份上下文输入**下 **118 列逐位一致，只有 `f_pe_ttm` 一列分歧**（实盘覆盖率 55.4% vs 训练 100%，有值处数值完全相同）。窗口/shift/center 层面**没有发现 `center=True`、没有发现 shift 方向错误**——`technical.py` 全部是 `rolling/ewm` 向后看，行业/市场/情绪上下文都是 `≤T` 的 LUT 或 `shift(1)`。
2. **真正的病灶不在特征公式，而在"喂给特征的数据量与口径"**：
   - **P0-1**：`load_sentiment_by_date()` **无任何日期过滤**，每个周期把 `fund_flow_daily` 全表（622 万行）+ `daily_bar` 做 LEFT JOIN，物化成嵌套 dict 再 `pd.DataFrame`——实测 **+5.1 GB / 70 s**，产出的 DataFrame `shape=(6222211, 11)`，与交接文档记录的 OOM `shape=(6102205, 11)` **列数完全吻合**。这是 9-15/9-16/9-24/9-30 停摆的最大单笔内存。**工作区尚未修**（`aiq/features/pipeline.py` 未被任何改动碰过）。
   - **P0-2**（双轨引入的新缺陷）：`train.py` 分轨时先按 `boards` 过滤 `symbols`，再把**本轨** `bars_by_symbol` 传给 `build_industry_momentum / build_industry_state / build_market_state`；而实盘 `_build_ind_mom/_build_ind_state` 查的是**全市场**。→ 8 个在模行业特征 + 宽度类特征在训练/实盘是**两个不同 population 的同名列**。
   - **P0-3**：`build_market_state(asof_date=ctx.now.date())` 与特征行日期（asof=数据末日）**错位一天**，导致 `f_mkt_breadth` / `f_mkt_dispersion` 在**每一次盘中周期恒为 NaN**，而这两列在 active 模型里（107 列）。训练有值、实盘常数 → 等于给模型喂训练均值。
3. **11 个特征在生产里是死的**（结构性/阈值性），其中 4 个还带着"已修复"的注释：`f_cu_mom_20/60`（广播行业名只有 3/6 命中，覆盖 1.59% < 5% 门槛）、`f_is_zt`（前缀 `f_is_` 匹配不到事件列低门槛分支 → 走 50% 门槛）、`f_zt_*`（`limit_up_pool` 只有 47 个交易日）、`f_ps_ttm`（全 NULL）、`f_pe/f_pb/f_market_cap`（基本面估值行只从 2026-08-10 起）、`f_change_pct_today/f_turnover_today`（训练恒 None → 永不入模，但代码里还留着"横跳治本"的注释）。
4. **缓存是 append-only、只按代码 mtime 失效**：3 个历史 cache pkl 共 **9.96 GB** 无任何清理逻辑；缓存键在 frozen(exe) 形态下退化为常量（`.py` 不在磁盘 → `.exists()` False → `"0000"`），即"换版不失效"。

---

## 1. 模块地图

### 1.1 文件与角色

| 文件 | 行数 | 角色 |
|---|---|---|
| `aiq/features/pipeline.py` | 1088 | **唯一特征入口**。技术面→上下文注入→列集收口。含 4 个"上下文构建器"(build_*)、6 个 `_add_*` 注列器、缓存与增量、逐点/批量两个对外函数 |
| `aiq/features/technical.py` | 291 | 纯 rolling 技术面 100 列（`features_bulk`），逐点与批量共用（`features()` 只是取最后一行） |
| `aiq/features/fundamental.py` | 65 | 公告日 as-of 基本面 8 列（`_pack` 逐字段取最近非空） |
| `aiq/pipeline/stages/features.py` | 273（工作区已改） | **实盘唯一调用方**：算 asof → 构建 4 个上下文 → `compute_features` |
| `aiq/pipeline/train.py` | 721（工作区已改） | 训练唯一调用方：`compute_features_cached` + 标签 |
| `aiq/ml/lgb_model.py` | 900+（工作区已改） | `dropna_cols`（列筛选阈值）/ `_fill`（填充）/ `predict`（`reindex(columns=cols)`） |
| `tests/anti_leakage/*` (6) + 9 个特征测试 | — | 见 §4.3 覆盖度评价 |

> ⚠️ **审计期间工作区在变**：`aiq/features/*` 三文件相对 8b76f4f **零改动**（`git diff --stat 8b76f4f -- aiq/features/` 为空），故本报告中 features 的行号可精确复现；`stages/features.py`、`train.py`、`lgb_model.py`、`sqlite_store.py`、`config/config.yaml` **已被并行任务修改**（+2360/-397 行），引用这些文件时标注的是**工作区当前行号**，并单独说明"是否已被在飞改动修掉"。

### 1.2 两条路径的数据流（关键：它们不是同一份上下文）

```
【训练】train.py
  instruments(5533, 含 331 只北交所)            ← 无板块/价格/市值过滤
    └─ [分轨] boards 过滤 → symbols(本轨)        ← 工作区新增 L223-226
    └─ _bars_from_store(symbols)    → bars_by_symbol(本轨)
    industry_map = load_industry_map(store)      ← 全市场 232 行业
    build_market_state(idx, bars_by_symbol=本轨)          → {date:{ret20,vol20,breadth,dispersion,regime}}
    build_industry_momentum(bars_by_symbol=本轨, map)     → {date:{ind:{mom_10/20/60}}}
    build_industry_state(bars_by_symbol=本轨, map, ff, pv, cu) → {date:{ind:{flow,newhigh,rsi,pb_pct,cu_mom}}}
    load_sentiment_by_date(store)   → 全表(622 万行) ★P0-1
    load_valuation_many(symbols, start=start-400d)        ← 工作区已加窗口
    compute_features_cached(...)                          ← 缓存原始特征 + 读取时后处理
      └─ _add_board_flags → _add_sentiment → _add_industry_cs → _add_industry_momentum
         → _add_industry_state → _add_market_state → _add_snapshot_features(None)
         → _add_valuation → _neutralize_snapshot_features → _to_float32

【实盘】stages/features.py  (每个周期 8 次)
  daily_bar MAX(trade_date) + 行数<1000 回退 → _asof (= 上一交易日 15:00)
  PointInTimeView(_asof)  → 盘中 cutoff 严格 < today
  load_sentiment_by_date(store)  → 全表 ★P0-1（每个周期一次）
  build_market_state(idx, snapshot=快照, asof_date=ctx.now.date())   ★P0-3（today ≠ 特征日）
  _build_ind_mom / _build_ind_state → 全市场 130 天 / 全历史 pb   ★P0-2（population 与训练不同）
  load_valuation_many(universe, start=asof-120d, end=asof)  → 5,533 只
  compute_features(_asof, view, universe, ...) → compute_features_bulk(min_date=_asof-10d)
      └─ 同一后处理链 → 再切片 df[df.date == _asof]
```

**结构上的好消息**：`compute_features` 已不是独立实现，而是 `compute_features_bulk` + `min_date` 切片（`pipeline.py:671-699`）。"两套实现漂移"这个历史根因确实被结构性消灭了。

**结构上的坏消息**：**4 个上下文构建器的入参在两条路径上不同源**（训练=本轨 bars / 实盘=全市场 SQL 或快照），所以"同一实现"保证不了"同一数值"。

### 1.3 `f_*` 列的生成分五段（决定失效条件）

| 段 | 位置 | 生成方式 | 无数据时行为 |
|---|---|---|---|
| ① 技术面 | `technical.py:15-282` | 单只 bars 的 rolling | **部分列按"数据覆盖率>0.5"条件生成**（`amount`/`volume`/`limit_up` 缺失 → 整族列不存在）★ |
| ② 基本面 | `_raw_rows_from_fb` → `_fund.features` | 逐行 `searchsorted(announce_date)` | 键缺失→NaN（列仍存在，靠 DataFrame 并集） |
| ③ 指数相对 | `_add_relative` | 同日沪深300 收益差 | 无指数 → 列不存在（非 NaN）★ |
| ④ 上下文 LUT | `_add_industry_cs / _add_industry_momentum / _add_industry_state / _add_market_state / _add_valuation / _add_snapshot_features` | 先 init NaN 再 map/merge | **列恒存在**（注释反复强调的"列集恒一致"） |
| ⑤ 情绪 merge | `_add_sentiment` | 长表 left merge | 快照为空 → **列整个不出现**★ |

★ 标记的三处是列集契约的漏洞，见 P2-1。

---

## 2. 完整特征清单（119 列 · 生产实测覆盖 · 是否入模）

**口径说明**
- **窗口**：滚动窗口长度（交易日），`T` = 该行日线日期。
- **来源**：`daily_bar`（含 limit_up/limit_down/amount/volume）、`daily_valuation`、`fundamental`、`fund_flow_daily`、`limit_up_pool`、`lhb_record`、`commodity_daily`、`instrument.industry`、`realtime_snapshot`。
- **as-of**：`✅` = 只用 ≤T 数据；`✅+sh` = 显式 shift(1)（刻意滞后一天）；`⚠️` = 口径与训练不一致或有条件泄漏；`❌` = 结构性恒空。
- **覆盖**：生产实测，方法见 §4.1（2025-03-01~2026-09-29，250 只随机股票 × 326 交易日 = 81,578 行，含全部 4 个上下文）。
- **入模**：active 全量模型 `lgb_lgb_20260910_202625.joblib`（107 列）；`bull/bear` 桶模型 106 列（少 `f_mkt_regime`）。
- 119 − 107 = **12 列被 `dropna_cols` 剔除**（本次采样重建的列集与生产模型**完全一致**：无缺、无多）。

### A. 技术面-动量（10 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_ret_1/5/10/20/60` | 1/5/10/20/60 | close | ✅ | 1.0000 | Y | `pct_change(n)`，末行用 T 收盘 |
| `f_ret_120` | 120 | close | ✅ | 0.8169 | Y | 需要 120+60=180 根；`_incr` 尾部窗 510 根够用 |
| `f_momentum_20_60` | 20,60 | close | ✅ | 1.0000 | Y | ret20 − ret60 |
| `f_mom_20_5` | 5,20 | close | ✅ | 1.0000 | Y | 短期加速（IC +0.050 论文口径） |
| `f_mom_accel` | 10,20 | close | ✅ | 1.0000 | Y | ret20 − ret10 |
| `f_mom_stability` | 10+30 | close | ✅ | 1.0000 | Y | `1/std(ret10,30)`，除零→NaN |

### B. 技术面-K 线形态（9 列，全入模，抄 qlib kbar）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_kmid/f_klen/f_kup/f_klow/f_ksft` | 1 | O/H/L/C | ✅ | 1.0000 | Y | 分母 `o`，`o=0` → NaN |
| `f_kmid2/f_kup2/f_klow2/f_ksft2` | 1 | O/H/L/C | ✅ | 0.9972 | Y | 分母 `h-l`，一字板 `h==l` → NaN（2.8% 行） |

### C. 技术面-量能/流动性（13 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_volume_ratio_5` | 5(+shift1) | volume | ✅ | 0.9998 | Y | 唯一做了 `.shift(1)` 的量比（2026-08-07 修"多滞一日"） |
| `f_volume_ratio_10/20` | 10/20 | volume | ✅ | 1.0000 | Y | **含当日量**（均线含 T 日），与 `f_volume_ratio_5` 口径不一致（P2-4） |
| `f_vol_ratio_5` | 5 | volume | ✅ | 0.9998 | Y | `vol/ma5 - 1`，含当日 → 与上面三个量比三重冗余 |
| `f_volprice_sync` | 5 | close,volume | ✅ | 0.9998 | Y | ret5 × 量比 |
| `f_volprice_corr_10` | 10 | close,volume | ✅ | 1.0000 | Y | 手写滚动相关系数（`_n*Sxy-Sx*Sy`），分母 clip≥0 |
| `f_vol_z60` | 60 | volume | ✅ | 1.0000 | Y | 量能 z-score |
| `f_vol_roc_5` | 5 | volume | ✅ | 0.9990 | Y | |
| `f_obv_slope` | 5 | close,volume | ✅ | 0.9990 | Y | OBV 累计量斜率（cumsum 后 diff，起始点无影响） |
| `f_obv_slope_5` | 5 | close,volume | ✅ | 1.0000 | Y | 归一化版，与上一列近重复 |
| `f_amt_z60` | 60 | **amount** | ✅ | 0.8413 | Y | amount 缺失行 → 整族条件生成 |
| `f_amt_z20` | 20 | amount | ✅ | 0.8281 | Y | |
| `f_amihud_5` | 5 | close,amount | ✅ | 0.8337 | Y | `log1p(|ret|/amount*1e8)` |

### D. 技术面-波动/分布（9 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_volatility_20/60` | 20/60 | close | ✅ | 1.0000 | Y | 与 `f_logvol_20/60` 高度共线（对数收益 vs 简单收益） |
| `f_logvol_20/60` | 20/60 | close | ✅ | 1.0000 | Y | 与标签 `ret_vol20` 同口径 |
| `f_vol_change` | 20,60 | close | ✅ | 1.0000 | Y | vol20/vol60 |
| `f_vol_skew` | 20,60 | close | ✅ | 1.0000 | Y | 上式 −1（与 `f_vol_change` 完全共线，P2-4） |
| `f_downside_vol` | 20 | close | ✅ | 1.0000 | Y | 半方差×√2 |
| `f_skew_20/f_kurt_20` | 20 | close | ✅ | 1.0000 | Y | `rolling.skew/kurt` |

### E. 技术面-位置/区间/通道（15 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_ma5/20/60_dist` | 5/20/60 | close | ✅ | 1.0000 | Y | `ma/close-1` |
| `f_boll_up_dist/f_boll_low_dist/f_boll_width` | 20 | close | ✅ | 1.0000 | Y | 与 `f_ma20_dist` + `f_volatility_20` 代数等价（三重冗余） |
| `f_atr_14_norm` | 14 | OHLC | ✅ | 1.0000 | Y | |
| `f_atr_slope` | 14+5 | OHLC | ✅ | 1.0000 | Y | `(ATR/close).diff(5)` |
| `f_rsv_60` | 60 | close | ✅ | 1.0000 | Y | 60 日区间位置 |
| `f_rsv_20` | 60→20 | close | ✅ | 1.0000 | Y | **语义可疑**：`(c − max(lo60,20)) / max(hi60−lo60,20)`，是对 60 日区间上下沿再做 20 日滚动 max（≈80 日包络），既非 20 日 RSV 也非 60 日 RSV；与 `f_range_pos_20`/`f_rsv_60` 混叠（P2-5） |
| `f_range_pos_20` | 20 | high,low | ✅ | 1.0000 | Y | 真 20 日 RSV（与上一列重复覆盖同一语义） |
| `f_high_20d_dist/f_low_20d_dist` | 20 | close | ✅ | 1.0000 | Y | 距 20 日高/低 |
| `f_dist_high_250/f_dist_low_250` | 250 | close | ✅ | 0.8200 | Y | **特征最长窗口（250）+60 丢弃 = 310 根**，决定 `bars_bulk_map` 的 600 自然日窗口与增量 250 前置 |

### F. 技术面-跳空/涨跌停/突破（13 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_gap` | 1 | open,close | ✅ | 1.0000 | Y | `(o_t − c_{t-1})/c_{t-1}` |
| `f_gap_1` | 1 | open,close | ✅ | 1.0000 | Y | 与 `f_gap` **完全重复**（两种写法同一量）P2-4 |
| `f_gap_up_ratio` | 5 | f_gap | ✅ | 1.0000 | Y | 5 日跳空上涨占比 |
| `f_limit_up_flag` | 1 | close,limit_up | ✅ | 1.0000 | Y | `c ≥ limit_up*0.995`；`limit_up` 列存在才生成 |
| `f_limit_streak` | 全历史 | f_limit_up_flag | ✅ | 1.0000 | Y | **Python for 循环逐行数连板**（291 行里唯一的 O(n) 纯 Python 循环）P2-6 |
| `f_limit_next` | 1 | flag.shift(1) | ✅+sh | 1.0000 | Y | 涨停次日收益 |
| `f_limit_up_dist/f_limit_down_dist` | 1 | close,limit_* | ✅ | 0.9797 | Y | 距涨跌停价；两列 + 上面的 flag 三重复 |
| `f_kbar5_body/upper/lower` | 5 | OHLC | ✅ | 1.0000 | Y | 5 日聚合形态 |
| `f_long_lower_shadow` | 1 | OHLC | ✅ | 1.0000 | Y | 0/1 标记 |
| `f_breakout_20` | 20,5 | close,volume | ✅ | 1.0000 | Y | `c ≥ max(c,20).shift(1)` 且量比>1（**唯一显式排除当日的突破定义**） |

### G. 技术面-指标（7 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_rsi_14` | 14 | close | ✅ | 1.0000 | Y | SMA 版 RSI（非 Wilder）；`loss=0→100`、`gain=loss=0→50`（`technical.py:192-198`）。⚠️ 与 `build_industry_state` 里的 RSI **公式不同**（那里 loss=0 → NaN，见 P2-7） |
| `f_macd_dif/dea/hist/hist_slope` | 12/26/9 | close | ✅ | 1.0000 | Y | `ewm(adjust=False)` **路径依赖**：窗口截断会影响首部、不影响末行（600 日截断残差 ~4e-14，实测一致） |
| `f_stoch_k/f_stoch_d` | 14 | high,low,close | ✅ | 1.0000 | Y | `ewm(alpha=1/3)` |

### H. 基本面（公告日对齐，8 列 → 5 入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_roe` | 最近一期财报 | fundamental.roe | ✅ 公告日 | 1.0000 | Y | `_fund_lookup` 逐字段 ffill 修"估值行遮蔽"后 right |
| `f_revenue_yoy` | 最近一期财报 | fundamental.revenue_yoy | ✅ | 1.0000 | Y | |
| `f_net_profit_yoy` | — | fundamental.net_profit_yoy | ❌ | 0 | - | **生产 0 行非空**（`SELECT COUNT(net_profit_yoy)=0`）→ 结构性恒空 |
| `f_dividend_yield` | — | fundamental.dividend_yield | ❌ | 0 | - | 同上，0 行非空 |
| `f_pe/f_pb/f_market_cap` | — | fundamental.pe/pb/market_cap | ⚠️ | 0.1219 | - | 只有 2026-08-10 起的"每日估值行"写入 fundamental（98,456 行），5 年窗口内覆盖 2% → 剔除；且口径与 `daily_valuation` 双源并存 |

### I. 指数相对（3 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_rel_ret_5/20/60` | 5/20/60 | 个股 ret − 沪深300 同期 ret | ✅ | 0.9879 | Y | 指数取自 `daily_bar` 的 `000300` 伪行；**指数被修正/回溯补齐后缓存不失效**（见 §5.3） |

### J–K. 板块/行业身份（3 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_is_688` | — | 代码前缀 | ✅ 静态 | 1.0000 | Y | 688/689 → 1 |
| `f_is_300` | — | 代码前缀 | ✅ 静态 | 1.0000 | Y | 300/301/302 → 1 |
| `f_industry_code` | — | `instrument.industry` | ⚠️ 静态 | 1.0000 | Y（categorical） | 编码 = `sorted(set(map.values()))` 的下标 → **行业集合变化会让全体编码平移**；`predict` 用 artifact 内的 map 重算（`lgb_model.py:847-856`）做了兜底，回测/评估路径没有 |

### L. 行业动量（3 列，全入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_ind_mom_10/20/60` | 10/20/60 | 全行业等权 close 收益 | ✅（`ret = close/close.shift(k)-1`） | 1.0000 | Y | 行业均值 = 当日**样本内**等权；训练=本轨 bars（工作区），实盘=全市场 → ★P0-2 |

### M. 行业状态（7 列 → 5 入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_ind_newhigh_60` | 60(min40) | close | ✅ | 1.0000 | Y | 行业内创 60 日新高个股占比 |
| `f_ind_rsi14` | 14 | close | ✅ | 1.0000 | Y | `_ind_med(rsi)`（行业内中位数）；⚠️ RSI 公式与 `f_rsi_14` 不同（P2-7） |
| `f_ind_flow_5/20` | 5/20 | fund_flow_daily.main_net ÷ 行业收盘价和 | ✅+sh（`.shift(1)`） | 0.9818 | Y | 量纲是"股数级"，非严格比率；分母用 close 和替代成交额（`amount` 99% 空）已在 `pipeline.py:360-362` 记录 |
| `f_ind_pb_pct` | 250(min120) | daily_valuation.pb_mrq 行业中位数 | ✅ | 0.9492 | Y | `rolling(250).apply(lambda s:(s.iloc[-1]>=s).mean(), raw=False)` → 437k 次 Python 级窗口调用，实测 `build_industry_state` 耗时 **129 s** |
| `f_cu_mom_20/60` | 20/60 | commodity_daily(CU) | ✅+sh（`.shift(1)`） | **0.0200** | **-** | **死特征**：广播到 6 个硬编码行业名（`pipeline.py:313-314`），生产 industry_map 只有 3 个命中（有色金属 57 / 工业金属 28 / 能源金属 3 = **88/5533 = 1.59%**），低于 `dropna_cols` 为它特意设的 0.05 门槛 → 剔除。P1-2 |

### N. 市场状态（6 列 → 5 入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_mkt_ret20/f_mkt_vol20` | 20 | 沪深300 | ✅ | 0.9879 | Y | 指数级，两条路径同源 ✅ |
| `f_mkt_breadth` | 1 | 快照(实盘)/全市场日线(训练) | ⚠️ | 训练 1.0000 / **实盘 NaN** | Y | ★P0-3 |
| `f_mkt_dispersion` | 1 | 同上 | ⚠️ | 训练 1.0000 / **实盘 NaN** | Y | ★P0-3 |
| `f_mkt_zt_count` | 1 | limit_up_pool 家数 | ✅ | 0.1372 | - | `limit_up_pool` 只有 **47 个交易日**（2026-07-20 起）→ 剔除 |
| `f_mkt_regime` | 20/60/20 | detect_regime | ⚠️ | 0.9879 | Y（仅全量模型） | 3 条腿：趋势+宽度+涨停热度。实盘宽度腿缺失 → **同一日期训练/实盘的 regime 标签可能不同**（P0-3 的次生影响）。bull/bear 桶模型训练时显式 drop 该列（`train.py:520-522`） |

### O. 快照列（2 列，0 入模 · 死代码）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_change_pct_today` | 当日 | realtime_snapshot | ❌ | 0.0000 | - | 训练恒 None → NaN → 剔除。**且实现是跨日污染**：`_add_snapshot_features` 只按 symbol map、不分日期（`pipeline.py:502-505`），实测把 09-29 的盘中涨幅写到了 09-25/09-28 的行上（P1-5） |
| `f_turnover_today` | 当日 | realtime_snapshot | ❌ | 0.0000 | - | 同上；`_neutralize_snapshot_features`（`pipeline.py:702-714`）因此是**纯死代码**，且其"当日均值"依赖传入的 universe 构成（实测同一只股票值随 universe 变化） |

### P. 逐日估值（5 列 → 3 入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_pe_ttm` | — | daily_valuation.pe_ttm + **ffill** | ⚠️ | 0.9751（训练）/ **0.554（实盘）** | Y | ★P1-1：`ffill` 只在特征帧内生效，实盘帧只有 6-8 行 |
| `f_pb_mrq` | — | daily_valuation.pb_mrq + ffill | ✅ | 0.9752 | Y | 逐日覆盖 94%+ → 8 行窗口足够 |
| `f_ps_ttm` | — | daily_valuation.ps_ttm | ❌ | 0.0000 | - | 生产近端 `SUM(ps_ttm NOT NULL)=0` → 恒空 |
| `f_turnover` | — | daily_valuation.turnover_rate | ✅ | 0.7875 | Y | 21% 缺失源自 baostock 批次 |
| `f_market_cap_log` | — | log(daily_valuation.market_cap) | ✅ | 0.7875 | Y | `_add_valuation:522` 无条件 `df["f_market_cap_log"]=np.nan` 会**清掉 fundamental 同名列**（P1-4） |

### Q. 资金流/情绪快照（9 列 → 6 入模）

| 列名 | 窗口 | 来源 | as-of | 覆盖 | 入模 | 备注 |
|---|---|---|---|---|---|---|
| `f_main_net` | 1 | fund_flow_daily.main_net | ✅ 当日 | 0.9122 | Y | 绝对金额（跨股不可比，已在 `pipeline.py:63-65` 承认） |
| `f_super_large_net/f_large_net` | 1 | 同上 | ✅ | 0.8840 | Y | 与 `f_main_net` 强共线（超大+大单≈主力） |
| `f_main_net_ratio` | 1 | main_net/amount | ✅ | 0.7985 | Y | amount 99% 空 → 只在少数行有值 |
| `f_lhb_net/f_lhb_buy` | 1 | lhb_record | ✅ | 0.0119 | Y | 事件列：0.05% 低门槛 + fill=0 |
| `f_is_zt` | 1 | limit_up_pool | ✅ | 0.0019 | **-** | ★P1-3：前缀 `f_is_` 匹配不到 `("f_zt_","f_lhb_")` 低门槛分支 → 走 50% 门槛 → 永世不入模；`fillers` 同理拿不到 0 |
| `f_zt_open_times/f_zt_cont` | 1 | limit_up_pool | ✅ | 0.0019 | - | 走 0.05% 低门槛**通过**了筛选，但 5 年窗口下覆盖率更低 → 生产模型里没有（本次 15 月采样保留、5 年训练剔除，属预期差异） |

---

## 3. 缺陷清单

### P0（生产停摆 / 特征语义被破坏）

#### P0-1 `load_sentiment_by_date` 无日期过滤：每个周期 5.1GB / 70s，历史 OOM 的真凶

| 项 | 内容 |
|---|---|
| 位置 | `aiq/features/pipeline.py:35-87`（`load_sentiment_by_date`）、`pipeline.py:104-111`（`recs`→`pd.DataFrame`）、`pipeline.py:970`（调用点）；实盘入口 `aiq/pipeline/stages/features.py:224`；训练入口 `aiq/pipeline/train.py:268` 与 `319`（**各调一次**） |
| 现象 | 三条 SQL 全部无 `WHERE trade_date`：`SELECT … FROM fund_flow_daily ff LEFT JOIN daily_bar b ON …`（无过滤）拉 **6,214,338 行**；Python 侧逐行构嵌套 dict；再 `pd.DataFrame(recs)`。**生产 `_add_sentiment` 只需要 asof 当日一个截面的几百行**（`compute_features` 的帧只有 ~4.4 万行、8 个日期） |
| 影响 | ① 周期内存 +5.1GB（等于每天 8 次、每次 5.1GB 峰值），叠加估值块后逼近 16GB commit limit；② +70s 纯浪费；③ 训练侧同一函数被调 2 次（`train.py:268` 与 `319`）→ 训练额外 +3.2GB×1 |
| 证据（实测，`research/_audit_B/mem_sentiment.py`）| `load_sentiment_by_date(只读生产库)`：**53.4 s / RSS +3185 MB / 1,275 个日期**；`pd.DataFrame(recs)`：**+1907 MB，`shape=(6222211, 11)`**，与交接文档记录的 OOM `shape=(6102205, 11)` **列数精确吻合**（11 = 9 个情绪特征 + date + symbol）。又：`aiq.log` 中 15 次 `Unable to allocate` 的行维度均为 6.1M–6.2M（`(6107833,)`、`(9, 6206558)`），与特征帧（~4.4 万行）差两个数量级 → 停摆的主因是"全表物化"，不是"特征计算" |
| 修复建议 | ① `load_sentiment_by_date(store, dates: set[str] \| None = None)`，SQL 加 `WHERE ff.trade_date >= ? AND ff.trade_date <= ?`，实盘只传 `{asof}`（或 asof-10d），训练传窗口下界；② `_add_sentiment` 改为"只取 df 里出现过的日期"再物化，避免 "词典比需求大 3 个数量级"；③ 训练侧把两次调用合并成一次（顺手省 3.2GB）；④ 加一个 `assert len(sent) <= 2*len(df.date.unique())` 之类的护栏 |
| 状态 | **工作区仍未修**（`aiq/features/pipeline.py` 相对 8b76f4f 零改动；E 报告 §6.2 把这一行估成 "<10MB 小"，实测差 500 倍，需更正） |

#### P0-2 双轨把"行业/市场上下文"切成两套 population（训练本轨 vs 实盘全市场）

| 项 | 内容 |
|---|---|
| 位置 | 训练：`aiq/pipeline/train.py:223-233`（按 `boards` 过滤 symbols → `bars_by_symbol` 只含本轨）→ `train.py:266`（`build_market_state(bars_by_symbol=…)`）、`train.py:290`（`build_industry_momentum(bars_by_symbol, …)`）、`train.py:314`（`build_industry_state(bars_by_symbol, …)`）。实盘：`aiq/pipeline/stages/features.py:112-115`（`WHERE trade_date>=? AND trade_date<=? AND symbol != '000300'` → **全市场**）、`features.py:158-160`（pb 全市场）、`features.py:227-229`（`build_market_state(snapshot=…)` 用**全市场快照**） |
| 现象 | 同一个 `f_ind_mom_20` 列，科创板轨训练时是"612 只科创板股票的行业等权收益"，实盘推理时是"5,533 只全市场的行业等权收益"。`f_ind_*` 8 列（全部在模）+ `f_mkt_breadth/dispersion/regime` 都受影响 |
| 影响 | ① 分轨模型的行业特征**在训练与实盘之间系统性错位**（不是噪声，是 population 换了一个），推断时等于输入了未见过的分布；② 科创板轨的行业内样本量骤降（config 注释自述"行业内中位仅 4 只"）→ `f_ind_rsi14`（中位数）、`f_ind_newhigh_60`（占比）、`f_ind_flow_*`（均值）在 2-4 只股票上退化；③ `f_is_688`/`f_is_300` 在单轨内变成常量（浪费 2 个特征位） |
| 证据 | 代码级：`train.py:223-226` 过滤发生在 `_bars_from_store`（L233）之前，三个 `build_*` 全部吃 `bars_by_symbol`；实盘三个构建器是独立 SQL、无 board 条件。契约级：`test_industry_momentum.py::test_bulk_wires_industry_momentum` 只验"字典→列"的查表正确，**没有任何测试比较两条路径的上下文 population** |
| 修复建议 | ① **上下文构建与轨道解耦**：`build_*` 永远喂全市场 bars（训练也不过滤），轨道只决定"训练样本行"和"模型注册 profile"；② 或者反方向统一——实盘也按轨过滤（`WHERE symbol LIKE '688%' OR '689%'`），但那会让两个轨的 `f_ind_*` 语义完全不同、且分轨后无法互相比较，不推荐；③ 加一条回归测试：同一 asof 日，"全市场构建的 `f_ind_mom_20`"与"STAR-子集构建的 `f_ind_mom_20`"必须相等（锁死"上下文用全市场"这一约定） |
| 状态 | 分轨代码在飞（`aiq/profiles.py`、`aiq/pipeline/profile_runner.py` 均为未提交新文件；`run_profiles` 目前**尚未被 cycle.py 调用**），缺陷在 `train.py` 侧已成立 |

#### P0-3 `f_mkt_breadth`/`f_mkt_dispersion` 盘中恒 NaN（`asof_date` 用 wall-clock，特征行用数据末日）

| 项 | 内容 |
|---|---|
| 位置 | `aiq/pipeline/stages/features.py:227-229`：`build_market_state(…, snapshot=ctx.snapshot, asof_date=ctx.now.date().isoformat())`；`aiq/features/pipeline.py:588-601`：`d0 = dts(snapshot.ts) or asof_date; out[d0] = {breadth, dispersion}`；消费侧 `_add_market_state`（`pipeline.py:480-484`）按 `df["date"]` map |
| 现象 | 盘中周期里 `_asof` 被回退成**上一交易日 15:00**（`features.py:236-249`：`MAX(trade_date)` 是昨天，`ctx.now.date() > max_date` → `_asof = max_date 15:00`），特征行日期 = 昨天；但 `asof_date` 传的是 `ctx.now.date()` = **今天**，且 `provider.spot_snapshot` 输出**无 `ts` 列**（实测列 = symbol/name/price/change_pct/turnover_rate/pe/pb/market_cap/float_cap）→ `d0 = 今天`。`out[今天]` 有 breadth，`out[昨天]` 没有 → 特征行匹配不到 |
| 影响 | ① `f_mkt_breadth`、`f_mkt_dispersion` 在 **8 个盘中周期 100% NaN**，而两者都在 active 全量模型（107 列）里且训练覆盖 1.0 → 推理时被 `fillers` 填成训练均值，等于**把一个真实市场状态特征钉死成常数**；② `detect_regime` 在实盘拿到 `breadth=None`、训练拿到真实宽度 → 同一天的 `f_mkt_regime` 可能不同（宽度腿 ±1 分），而 `f_mkt_regime` 又是"全量模型/子模型"的选择依据之一（`stages/ml.py:34-54` 另算一遍，与这里不同源） |
| 证据（实测，`research/_audit_B/probe.py` 探针 1、`unit_checks.py` E 段）| 快照口径（`asof_date=今天`）→ `f_mkt_breadth=nan, f_mkt_dispersion=nan`；日线口径（训练）→ `f_mkt_breadth=1.0, f_mkt_dispersion=0.0`。二者在同一份指数数据上复现 |
| 修复建议 | `build_market_state(..., asof_date=_asof.date().isoformat())`（**一行**）。并顺手在 `build_market_state` 里加"`asof_date` 必须 ∈ index_bars 日期集合"的断言，让这类错位直接炸而不是静默 NaN |
| 状态 | 工作区未修 |

### P1（实质偏斜 / 大量浪费 / 静默失效）

#### P1-1 `f_pe_ttm` 实盘覆盖率 55% vs 训练 100%：`min_date=10d` 截断了 `_add_valuation` 的 ffill

| 项 | 内容 |
|---|---|
| 位置 | `pipeline.py:695`（`min_date=asof-10d`）、`pipeline.py:699`（再切片到当日）、`pipeline.py:547-560`（merge + `sort_values + groupby.ffill`） |
| 现象 | `_add_valuation` 的 `ffill` 作用对象是**已经和特征帧 merge 过的结果**，而实盘特征帧只有 `[asof-10d, asof]` 内的 6-8 个交易日。当某股最近一次 `pe_ttm` 观测落在窗口外，实盘就是 NaN；训练（全历史帧）则能一路 ffill 出值。`pe_ttm` 的逐交易日覆盖率实测 p10=20.1% / p50=46.7% / p90=100%（百度半月频回补），所以窗口外的概率不低 |
| 影响 | 模型的一个输入特征在实盘 44.6% 的行缺失 → 被填成训练均值；训练时它 100% 有值。这是"训练-推理分布错位"的典型形态，且**只影响 pe_ttm 一列**（pb 逐日覆盖 94%，不受影响） |
| 证据（实测）| 同一 asof（2026-09-29）同 249 只股票：`compute_features_bulk` 覆盖 1.0000，`compute_features` 覆盖 **0.5542**，`agree=0.5542`、**有值处 `maxdiff=0`**（见 §4.1）。合成复现（`mem_valuation.py` C'）：半月频估值 + 末 10 行窗口 → 训练 10/10 有值、实盘 10/10 NaN |
| 修复建议 | 估值合并前先把 `valuation_by_symbol` 按 `date` **扩充到特征帧的每个日期**（或直接对估值长表做 `reindex(dates, method='ffill')`，而不是对 merge 后的结果 ffill）；或把 `min_date` 从 10 天扩到 ≥ 最长估值观测间隔（实测 p99=18 天、max=22 天 → 建议 30 天，代价是后处理行数 ×3，仍只有 ~13 万行）|
| 状态 | 工作区把估值**加载**窗口改成了 120 天（`features.py:51`），但**没有改变 merge 后的帧长度**，所以本缺陷仍然存在（这一点很重要：改动看起来修了，实际没修到） |

#### P1-2 `f_cu_mom_20/60` 是死特征：广播行业名与生产行业体系不匹配

| 项 | 内容 |
|---|---|
| 位置 | `pipeline.py:312-314`（`_CU_INDUSTRIES` 六个硬编码名）、`pipeline.py:404-418`（仅对这些行业 `_put`）、`lgb_model.py:42-46`（为它特设 0.05 门槛） |
| 现象 | 生产 `instrument.industry` 是**申万 232 个行业**（`有色金属` 57 / `工业金属` 28 / `能源金属` 3 / `小金属` 0 / `有色冶炼` 0 / `金属新材料` 0）→ 只有 88/5533 = **1.59%** 的行拿到值 |
| 影响 | `dropna_cols` 的 5% 门槛判死 → `f_cu_mom_20/60` 两个特征（含"铜→有色"这条商品驱动逻辑、IC 验证 +0.242 的结论）**从未进入任何生产模型**。active 模型 107 列里确实没有 `f_cu_mom_*` ✓ |
| 证据 | `probe.py` 探针 6；`model_cols.py` 输出 `f_cu_mom: []`（全量/bull/bear 三个 artifact 都没有）；`coverage_bulk.csv` 中 `f_cu_mom_*=0.0200` |
| 修复建议 | ① 把硬编码名换成"申万一级/二级有色系名称集合"并从 `instrument.industry` 实际取值校验（启动期 assert）；② 或改成"按行业代码前缀/行业组映射表"配置化；③ 顺带把门槛判定改成"对设计性稀疏列用白名单"而不是靠覆盖率猜 |
| 状态 | 未修（`pipeline.py` 未改） |

#### P1-3 `f_is_zt` 因前缀写错而被 50% 门槛判死（且拿不到 fill=0）

| 项 | 内容 |
|---|---|
| 位置 | `lgb_model.py:39`（`c.startswith(("f_zt_", "f_lhb_"))`）、`lgb_model.py:355`（同前缀决定 `fillers[c]=0.0`）；列名在 `pipeline.py:75`（`rec["f_is_zt"]=1.0`） |
| 现象 | `f_is_zt` 的前缀是 `f_is_`，两个低门槛分支（`f_zt_*` / `f_lhb_*`）都匹配不到 → 走 `cov >= 0.5` |
| 影响 | "是否涨停"这个事件特征覆盖率天然 ~0.06%，永远进不了模型；即使侥幸入模也拿不到 `fill=0`（会被填成缩放后均值 → 语义从"未涨停"变成"平均状态"）。同理 `f_limit_up_flag` 不受影响（它由日线派生、覆盖 1.0） |
| 证据 | `unit_checks.py` B 段输出：`f_is_zt → 常规 50%`；`coverage_bulk.csv` 中 `f_is_zt=0.0019, kept=False`；模型 107 列无 `f_is_zt` |
| 修复建议 | 前缀集合改为 `("f_zt_", "f_lhb_", "f_is_zt")`，或更稳的写法：单独维护 `_EVENT_COLS = {"f_is_zt","f_zt_open_times","f_zt_cont","f_lhb_net","f_lhb_buy"}` 白名单，`dropna_cols` 与 `fillers` 共用 |
| 状态 | 未修 |

#### P1-4 `_add_valuation` 无条件清空 `f_market_cap_log`（基本面同名列被静默丢弃）

| 项 | 内容 |
|---|---|
| 位置 | `pipeline.py:522`（`df["f_market_cap_log"] = np.nan`）与 `fundamental.py:35-36`（`_pack` 产出 `market_cap_log`）→ `_raw_rows_from_fb:804` 写进 `f_market_cap_log` |
| 现象 | `_add_valuation` 第一件事是把 5 个估值列无条件置 NaN，其中 `f_market_cap_log` 与基本面派生列同名 → 基本面来源被覆盖；随后 merge 只按**精确日期**匹配 `daily_valuation`，匹配不到就永久 NaN |
| 影响 | ① 基本面的 market_cap（经公告日 ffill、可 as-of 跨日延续）被更脆弱的"逐日精确匹配"取代；② 实盘 21% 行因此缺失（实测 `f_market_cap_log=0.7875`，且是模型特征）|
| 证据 | `probe.py` 探针 4：给一行 `f_market_cap_log=22.5` + 无估值数据 → 输出 `nan`（覆盖=True）|
| 修复建议 | 估值列初始化改成 `df[_c] = df.get(_c, np.nan)`（保留已有值），或先 rename 基本面列为 `f_market_cap_log_fund` 明确分工 |
| 状态 | 未修 |

#### P1-5 `_add_snapshot_features` 跨日污染（潜在未来函数，当前靠"该列永不入模"掩盖）

| 项 | 内容 |
|---|---|
| 位置 | `pipeline.py:488-506`（`df["symbol"].map(dict(zip(syms, chg)))` — 只按 symbol，不看 date）、`pipeline.py:702-714` |
| 现象 | 快照只有"今天"一份，却对所有日期的行按 symbol 广播 → 09-25/09-28 的行拿到了 09-29 盘中的 `change_pct`。中性化后变成"当日截面常数"（实测 5.5 / −5.5）|
| 影响 | ① 今天没影响（训练恒 None → 列被 `dropna_cols` 剔除）；② 一旦有人给训练路径传 `snapshot`（看起来是"让训练也看到快照特征"的自然诉求），会立刻构造出**跨期泄漏**：T-1 的样本携带 T 日的盘中信息；③ 该列在实盘每天被计算却永远不用，白付成本 |
| 证据 | `snapshot_leak.py` F 段（3 个日期全部拿到 09-29 的值）|
| 修复建议 | ① 立刻在 `_add_snapshot_features` 加 `date` 约束（只给 `date == asof` 的行赋值），或直接把该列从管线移除；② 若确实要用盘中特征，需在训练侧构造"as-of 快照历史"（`realtime_snapshot` 表已有 150,367 行可用），并让训练/实盘同口径 |
| 状态 | 未修 |

#### P1-6 缓存：只按代码 mtime 失效 + 永不回收 + frozen 形态键退化

| 项 | 内容 |
|---|---|
| 位置 | `pipeline.py:824`（`_FEATURE_SRC_FILES`）、`pipeline.py:827-839`（键 = `md5(data_version|4 个 mtime)`）、`pipeline.py:953-960`（写盘）；无任何清理调用（全仓 grep `unlink/cache clean` 无命中于 cache 目录） |
| 现象 | ① `DATA_VERSION="v1"` 是常量 → **数据修正不会让缓存失效**（`upsert_bars` 对同源行是 UPDATE 覆盖，历史值会被重写；`_drop_polluted` 之外的修正一律不反映）；② 代码改动 → 生成**新键新文件**，旧的 2.5GB 文件永留；③ frozen(exe) 形态下 `aiq/features/*.py` 不在磁盘（打包进 PYZ）→ `.exists()` False → 4 个 mtime 全为 `"0"` → 键退化成 `md5("v1|0000")`，**换版不失效**；④ 键不含 `index_bars` → 指数修正后 `f_rel_ret_*` 不刷新 |
| 影响 | ① 磁盘：现存 `features_a9d90fb7219e930d.pkl` 2.32GB + `features_c300cc1a288f9a44.pkl` 2.70GB + `features_c8f2a8c25e22ffdc.pkl` 2.68GB + `.bak_0810` 2.26GB = **9.96 GB** 常驻 E 盘；② 正确性：任何"历史数据修正"都进不了已缓存的日期（append-only），而修正恰恰是 A 股数据源的常态（`daily_bar.source` 有 5 种来源）；③ 回到 exe 形态后，"改了特征代码但缓存不失效"会直接产出**特征-模型版本错配**的静默错误 |
| 证据 | `Get-ChildItem E:\aiq-portable\data\cache` 7 个文件（含 3 个不同 key 的 pkl）；`git diff --stat 8b76f4f -- aiq/features/` 为空 → 说明最近三次键变化来自别处 |
| 修复建议 | ① 键加入"数据指纹"（`daily_bar`/`daily_valuation` 的 `MAX(trade_date)` + 行数 + `fundamental` 最新 `announce_date`），或 `DATA_VERSION` 真正随修正 bump；② frozen 形态用 `importlib.metadata` 版本号 / 源码哈希代替 mtime；③ 启动时清理同目录下不等于当前键的 `features_*.pkl`（保留 1 份）——一条 `for p in cache.glob("features_*.pkl"): if p != current: p.unlink()`；④ 把 `index_bars` 的最大日期纳入键 |
| 状态 | 未修 |

#### P1-7 增量追加会**静默丢行**（新增 bar > 450 根时）

| 项 | 内容 |
|---|---|
| 位置 | `pipeline.py:842-869`（`_incr_worker_payload`）、`pipeline.py:857`（`bars.tail(min_new+250)`，`min_new=260` → 510 根）、`pipeline.py:861`（`out.extend(r for r in rows if r["date"] > last_date)`）|
| 现象 | `features_bulk` 末尾 `out.iloc[60:]` 丢掉前 60 行 → 实际可产出的行是 510−60 = **450 行**。若缓存中该股票的 `last_date` 之后新增了 >450 根 bar（长时间停牌复牌、缓存跨年未更新、远程机器换盘），中间那段日期的行**既不重算也不报错** |
| 影响 | 特征表出现"中间空洞"，训练集静默少样本；无任何日志/断言 |
| 证据 | 代码推导 + 注释里已记录过一次"缺口 100 根时 50-79 行与全历史重算分歧"的历史（`pipeline.py:853-856`），说明这类偏差真实发生过 |
| 修复建议 | 把 `min_new` 动态算出来：`n_new = len(bars) - 已缓存行数`；若 `n_new + 250 > len(bars.tail(...))` 就对该股票走全量重算；并断言 `new_rows` 的日期集合 == `(last_date, 最新日期]` 的全部交易日 |
| 状态 | 未修 |

#### P1-8 训练/实盘 universe 不一致（训练多 331 只北交所 + 未做价格/市值/ST 过滤）

| 项 | 内容 |
|---|---|
| 位置 | `train.py:214-218`（`SELECT symbol FROM instrument WHERE status='active'`）vs `aiq/data/universe.py:25-40`（实盘按 boards + ST 名 + price 5~500 + 流通市值 ≥20 亿过滤）|
| 现象 | 训练池 5,533 只（含 `920` 北交所 **331 只**，且 `universe.boards` 里没有 920）；实盘池剔除 ST 名、剔除 <5 元、<20 亿 |
| 影响 | 模型在"实盘永远不会买"的样本上学习（小市值/低价/北交所 30% 涨跌幅），与实盘候选分布错位；`f_market_cap_log` 这类"小市值效应"特征因此被训练端放大 |
| 证据 | `db_profile.py`：`instrument` 5,533 只 / boards 分布 `920:331`；`universe.boards` 列表无 920 |
| 修复建议 | 训练池复用 `build_universe` 的过滤条件（至少 boards + 剔除 is_st + 剔除上市不足 N 日）；把"训练/推理股票池一致"做成一条断言式测试 |
| 状态 | 未修 |

#### P1-9 分轨的行业中性标签缺少最小样本保护（`ml.label_min_group` 配了但没实现）

| 项 | 内容 |
|---|---|
| 位置 | `train.py:389-398`（`groupby(["date","f_industry_code"]).transform("mean")`）；`config/config.yaml` 的 `profiles.*.ml.label_min_group: 10/5` |
| 现象 | 全仓 grep `label_min_group` → **只有配置文件里出现，无任何代码读取**。科创轨 612 只 / 66 个行业 → 中位 4 只/组，`mean` 由 2-4 个样本决定 |
| 影响 | 科创板轨的训练标签噪声极大（`DESIGN_two_layer.md` 风险 #2 预言的正是这一点："行业内股票数 < 5 → 标签恒 0.5 附近"）；模型可能学到"组内谁跳得高"而非 alpha |
| 修复建议 | 实现 `label_min_group`：组内样本 < N 时回退为"当日全板块去均值"；同时把"组内样本数分布"打进训练日志 |
| 状态 | 配置已加、实现缺失（在飞） |

### P2（屎山清理 / 可维护性 / 潜在风险）

| # | 位置 | 现象 | 影响 / 建议 |
|---|---|---|---|
| P2-1 | `technical.py:59-71,75-84,107-119,175-180,253-257`；`pipeline.py:90-121` | **列集契约有三处漏洞**：技术面 `f_amt_*`/`f_volume_ratio_*`/`f_volprice_*`/`f_limit_*` 按"amount/volume/limit_up 覆盖率>0.5 且列存在"条件生成；`_add_relative` 在无指数时不产列；`_add_sentiment` 在快照为空时整族不产列 | 与"列集恒一致"的设计宗旨矛盾。`predict` 的 `reindex` 兜住了推理，但**训练侧 `dropna_cols` 看到的是另一套列**，且 `_add_sentiment` 空/非空会让列序与列集变化。建议：所有条件分支改为"恒生成 NaN 占位列" |
| P2-2 | `pipeline.py:275-284`、`422-452`、`455-485` | 列**顺序**随上下文数据有无而变（实测：本次两跑在 index 82 处 `f_ind_flow_5` vs `f_ind_rsi14` 换位），因为 `drop → merge(lut)` 后列序取决于 LUT 首条记录的键集合 | `predict` 用 `reindex(columns=cols)` → 推理安全；但任何"取 `X.to_numpy()` 按位置喂模型"的下游（研究脚本、外部工具）会静默错列。建议 merge 后 `df = df[base_cols + ctx_cols]` 显式重排 |
| P2-3 | `pipeline.py:102`（`astype(str)`）、`480`（`astype(str)`）vs `277/445`（`.str[:10]`） | 日期键归一化**三处两种写法**。2026-08-22 就因为 `" 00:00:00"` 尾巴让 `f_ind_mom_*` 全 NaN（注释 `pipeline.py:230-234` 有血泪记录），但 `_add_sentiment` / `_add_market_state` 没跟着改 | 建议统一一个 `_dk(series)` 工具函数（`.astype(str).str[:10]`），全部 LUT/merge 都用它 |
| P2-4 | `technical.py` | **大量近重复/代数等价特征**：`f_vol_change` 与 `f_vol_skew`（=前者−1）；`f_gap` 与 `f_gap_1`（同一量两种写法）；`f_boll_up_dist`+`f_boll_low_dist`+`f_boll_width`+`f_ma20_dist`+`f_volatility_20` 五列代数相关；`f_volume_ratio_5`/`f_vol_ratio_5`/`f_vol_ratio_5` 三重；`f_logvol_*` 与 `f_volatility_*`；`f_limit_up_flag`/`f_limit_up_dist`/`f_limit_next` 同源 | 107 列里约 10-13 列是冗余，稀释 `feature_fraction=0.8` 的有效采样并抬高共线性。建议做一次"列内相关性矩阵 + gain 归零"合并 |
| P2-5 | `technical.py:164-166` | `f_rsv_20` 公式是 `(c − max(lo60,20)) / max(hi60−lo60,20)`，既不是 20 日 RSV 也不是 60 日；`fillna(_lo60)`/`fillna(_hi60-_lo60)` 让 NaN 语义含糊 | 与 `f_range_pos_20`（真 20 日 RSV）、`f_rsv_60` 语义重叠。建议重命名为 `f_rsv_env80` 或直接删除 |
| P2-6 | `technical.py:111-119` | `f_limit_streak` 用**纯 Python for 循环**逐行数连板（每股票 1,300 次迭代 × 5,533 只） | 可向量化（`groupby(cumsum(!flag)).cumcount()`）；也是"特征 25 分钟"里可观测的一部分 |
| P2-7 | `technical.py:192-198` vs `pipeline.py:347-351` | 同一个 RSI 定义**两套边界处理**：`f_rsi_14` 把 `loss=0` 判成 100、`gain=loss=0` 判成 50；`build_industry_state` 的 RSI 用 `loss.where(loss>0)` → `loss=0` 得 NaN（该股被排除在行业中位数之外） | 同一份数据在"个股 RSI"和"行业 RSI"里语义不同；建议抽一个 `_rsi(close, n)` 共用 |
| P2-8 | `pipeline.py:124-131`（`_fund_asof`）、`718-743`（`_add_legacy_cross_sectional`）、`27-28`（`_INDUSTRY_NEUTRAL_COLS`）、`702-714`（`_neutralize_snapshot_features`） | ① **真死代码**：`_fund_asof` 全仓无调用方（已被 `_fund_asof_fast` 取代）；`_neutralize_snapshot_features` 唯一作用是给两列"永不入模"的列做中性化（P1-5）。② **半死代码**：`_add_legacy_cross_sectional` + `_INDUSTRY_NEUTRAL_COLS` 只在 `include_legacy_cs=True` 时生效，而该开关**只有两条离线路径传 True**（`aiq/pipeline/bt_data.py:74`、`scripts/eval_model_quality.py:274`，都是为了让 2026-08-12 前的老模型能补 `f_cs_*` 列）；训练/实盘永不生效 | 建议：`_fund_asof` 直接删；`_neutralize_snapshot_features` 随 `f_*_today` 两列一起删（或至少注释"该列不入模，仅历史兼容"）；`_add_legacy_cross_sectional` 保留但把 docstring 的"已弃用"写清楚（现在读起来像活逻辑） |
| P2-9 | `pipeline.py:782-807` | `_fund_asof_fast` 被**逐行**调用（`_raw_rows_from_fb:804`），每行做一次 `Series.to_frame().T` + 7 列 `pd.to_numeric`；而基本面只在 `announce_date` 变化，理论上可整段广播 | 实测 `compute_features_bulk` 250 只 × 326 天 = **219.8 s**（约 2.7ms/行）→ 全市场 ≈ 80 min。建议先把「每股票的特征行 × 公告日边界」做成 `merge_asof` |
| P2-10 | `pipeline.py:509-561`、`564-659`、`287-419` | **反复整帧重建**：`_add_valuation` 里 `sort_values(["symbol","date"])` + merge 各产一份全帧；`build_industry_*` 的 `for d in close.index: for ind: _put(...)` 逐格写字典（`pipeline.py:353-357,379-381,396-398`），`f_ind_pb_pct` 的 `rolling(250).apply` 触发 437k 次 Python 回调 → 实测 `build_industry_state` 129 s | 这是"特征慢"的主因之一。建议 `_put` 改 `melt`+`dict(zip(...))`；`pb_pct` 改 `rolling.rank(pct=True)`（pandas 3 已支持）或先算分位再 join |
| P2-11 | `pipeline.py:543-552` | 估值 merge 时先 init 占位列、右表同名 → pandas 生成 `f_*_val` 后缀，再手工搬回；这是 2026-08-13 "训练学后缀名/实盘无后缀"事故的补丁 | 补丁本身对，但脆弱（suffix 依赖对侧列是否存在）。建议 merge 前 `val = val.rename(columns={...})` 或 `on` 后 `drop` 掉左侧占位列再 merge |
| P2-12 | `tests/test_feature_contract.py:21` | 契约测试硬编码 `E:/aiq-portable/data/models/lgb_lgb_20260804_193622.joblib`（一个 8 月的老模型），文件不在 → `pytest.skip` | **契约测试形同虚设**。应改为 `store.latest_model("lgb")` 动态取 active 模型 |
| P2-13 | `pipeline.py:583-584` | `build_market_state` 里 `zt_avg` 用"最近 20 个**有数据的** zt 日期"（`searchsorted` 取 `zt_arr[max(0,pos-19):pos+1]`），不是"最近 20 个交易日" | 涨停数据断档（`limit_up_pool` 只有 47 天）时会把很久以前的涨停家数当"近期热度"喂给 `detect_regime` |
| P2-14 | `pipeline.py:559-560` | `pe/pb/ps` 的 ffill **无最大陈旧期** | 一只股票两年没更新估值也会被当成"当前估值"。建议 `ffill(limit=N)`（如 20 个交易日）|

---

## 4. 实测结果

### 4.1 逐点 vs 批量等价性（119 列逐列比对）

**方法**：生产库只读加载 2025-03-01~2026-09-29 全市场日线 + 全历史基本面/估值 + 三张情绪表（本脚本给情绪查询**加了日期下界**，仅为跑得完；生产无此下界）+ 全市场口径的 4 个上下文。抽 250 只股票（种子 20261022）。<br>
① `compute_features_bulk(...)`（训练口径，无快照）；② `compute_features(asof=2026-09-29 15:00, view, 同 250 只)`（实盘口径，`min_date=asof−10d`，上下文**字典完全相同**）。逐列比较当日截面 249 只交集股票。

| 指标 | 结果 |
|---|---|
| 被比较的 `f_*` 列 | **119** |
| 完全一致（含"两处同为 NaN"） | **118 (99.2%)** |
| 分歧列 | **1 —— `f_pe_ttm`** |
| `f_pe_ttm` 分歧性质 | 覆盖率 1.0000 → **0.5542**；有值处 `maxdiff = 0`（**数值完全相同，纯粹是"实盘少了 44.6% 的行"**） |
| 结论 | 特征**公式**层面逐点≡批量（`MACD` 的 ewm 路径依赖在 600 日截断下残差 ~4e-14，实测无差异）；分歧只来自 `min_date` 对 `_add_valuation` ffill 的截断（P1-1） |

> ⚠️ **这个"一致"掩盖了一个更大的不一致**：本实验给两条路径喂了**同一份** `market_state_by_dict`。真实生产里实盘是 `build_market_state(snapshot=…, asof_date=today)`，训练是 `build_market_state(bars_by_symbol=…)` → `f_mkt_breadth/dispersion/regime` 不同（P0-3），`f_ind_*` 的 population 也不同（P0-2）。**等价性测试的"上下文同源"前提本身就是生产不成立的地方**。

### 4.2 覆盖率（生产实测，81,578 行）

| 覆盖区间 | 列数 | 其中入模 | 代表列 |
|---|---|---|---|
| [99.9%, 100%] | 74 | 74 | 全部动量/K线/指标/行业动量/板块 |
| [95%, 99.9%) | 18 | 18 | `f_volume_ratio_5` `f_ind_flow_*` `f_ind_pb_pct` `f_pe_ttm` `f_pb_mrq` `f_limit_*_dist` `f_rel_ret_*` |
| [50%, 95%) | 13 | 13 | `f_amt_z60/20` `f_amihud_5` `f_dist_high/low_250` `f_ret_120` `f_main_net` `f_turnover` `f_market_cap_log` |
| [5%, 50%) | 4 | **0** | `f_mkt_zt_count`(0.137) `f_pe/f_pb/f_market_cap`(0.122) |
| [0.05%, 5%) | 7 | 4 | `f_cu_mom_20/60`(0.020) `f_lhb_net/buy`(0.0119) `f_is_zt`(0.0019) `f_zt_open_times/cont`(0.0019) |
| [0, 0.05%) | 3 | **0** | `f_change_pct_today` `f_turnover_today` `f_ps_ttm` |

`dropna_cols` 的三档门槛（`lgb_model.py:39-48`）：`f_zt_*/f_lhb_*` → 0.05%，`f_cu_mom_*` → 5%，其余 → 50%。**被剔除的 12 列**：`f_mkt_zt_count, f_pe, f_pb, f_market_cap, f_cu_mom_20, f_cu_mom_60, f_is_zt, f_change_pct_today, f_turnover_today, f_ps_ttm`（10 列）+ 采样本窗口内被保留但 5 年窗口会被剔的 `f_zt_open_times, f_zt_cont`。

**填充语义**（`lgb_model.py:352-358, 52-58`）：事件列 `f_zt_*/f_lhb_*` → `fill=0`（缺失=无事件 ✅ 语义正确）；**其余所有列** → `fill = 缩放后训练均值`。因此 `f_pe_ttm` 实盘缺 44.6% 时被填成均值、`f_mkt_breadth` 全 NaN 时被填成均值——这是"缺失退化"，不是"缺失=某语义"，与事件列的处理方式**在语义上必须区别对待**，而代码只按前缀区分。

### 4.3 现有测试的盲区（逐条评价 6 + 9 个测试）

| 测试 | 覆盖了什么 | **没覆盖什么（本次发现的洞）** |
|---|---|---|
| `anti_leakage/test_feature_consistency.py` | ✅ 单点 vs bulk 的**技术面**逐列比对（且显式豁免 `f_change_pct_today/f_turnover_today`）；✅ 截断重算不变（真·as-of 检查，很扎实） | ❌ 上下文**全部不传**（`industry_map=None, market_state=None, valuation=None`）→ 80+ 列恒 NaN，"一致"是空对空；❌ 单股逐点 → 横截面退化；❌ 没有用生产的 `min_date` 切片路径（`compute_features` 走的是 `asof=date+15:30` 的单日切片）→ **P1-1 打了 4 个月没被发现** |
| `test_point_in_time.py` | ✅ 盘中/收盘 cutoff、新闻同日不泄漏、公告日 as-of、同日 14:00 新闻在 10:00 不可见（细节到位） | ❌ 不覆盖 `bars_bulk_map` 的 `lookback_days` 截断；❌ 不覆盖"asof 回退上一交易日"时的快照/上下文日期对齐（P0-3） |
| `test_label_window.py` | ✅ 前向窗口逐条手算（T+1 开盘入场/T+1+h 收盘出场）；✅ 标签列不进特征 | ❌ 不覆盖行业中性标签的 `groupby(["date","f_industry_code"])`、不覆盖小样本组（P1-9） |
| `test_sentiment_data.py` | ✅ 三表写入→读取；✅ 空快照不产列；✅ 历史日期不拿未来快照 | ❌ 不覆盖**规模**：`FakeStore` 只有 3 条假数据，**永远测不出 P0-1**；❌ 不覆盖 `_add_sentiment` 与 44 万行帧 merge 的成本；❌ 不覆盖 `f_is_zt` 的门槛归类（P1-3） |
| `test_split_leak.py` | ✅ Purged 切分边界/purge/embargo | ❌ purged 的 `purge=h` 是否 ≥ 特征最长窗口（250 日前瞻？特征只看过去，故不必要）——但**没锁死"标签 h 与 purge 的关系"**，靠调用方自觉 |
| `test_trade_timing.py` | ✅ T+1、整数股 200/100、涨跌停、停牌 | —（不属特征层） |
| `test_feature_contract.py` | ✅ 列集 ⊇ 模型 cols（含情绪/市场/快照/行业全接线） | ❌ **硬编码一个 2026-08-04 的老模型路径，文件不存在 → skip**（P2-12）→ 实际生产里这条"="永远不跑"；❌ 只验"列存在"，不验"列有值"→ P0-3（列存在但恒 NaN）完美通过 |
| `test_feature_incremental.py` | ✅ 增量 == 全量重算（逐列 `isclose`），额外 20 根 bar 的场景 | ❌ 只测 `extra=20`，**没测 >450 根的丢行区间**（P1-7）；❌ `extra=0` 时不测"零新增"以外的路径 |
| `test_industry.py` | ✅ `f_industry_code` 的稳定编码（按 map 全集排序） | ❌ 不测"map 变化后编码平移"（P2 风险）；❌ 不测 `_add_industry_cs` 在 map 为空时不产列（列集漏洞 P2-1） |
| `test_industry_momentum.py` | ✅ 手算行业均值；✅ 截断不变（防泄漏）；✅ 键归一化（2026-08-22 事故回归）；✅ 列恒生成 | ❌ **不比较"本轨 vs 全市场"两种 population**（P0-2）；❌ 不覆盖 `build_industry_state` 的 7 列（`f_ind_flow/pb_pct/cu_mom` 无任何测试） |
| `test_flow_features.py` | ✅ 比率计算 + amount=0/None 守卫 | ❌ 不覆盖 `f_main_net` 的绝对金额无意义（跨股不可比）这条已知问题 |
| `test_valuation_daily.py` | ✅ 快照只写口径一致的列、COALESCE 不擦除、pe 新鲜度告警 | ❌ 不覆盖 `_add_valuation` 的 **ffill** 语义（那是 pipeline 的事，形成断层：数据层有测试、特征层没有） |
| `test_breakout_features.py` | ✅ `f_breakout_20` 四态（新高+放量/下跌/缩量新高/列存在） | —（这个测试质量很好，可作为其它特征的模板） |
| `test_labels_risk.py` | ✅ `ret_vol20`/`ret_fwd_risk_adj`/`y_buy_q` 截面 top20% | ❌ 不覆盖 `y_buy_q` 的 `groupby("date").rank` 在**单日单股**时退化 |
| `test_fundamental_asof.py` | ✅ roe 不被估值行遮蔽（逐字段 ffill 的回归）；✅ 无未来函数 | ❌ 不覆盖 `f_market_cap_log` 被 `_add_valuation` 清空（P1-4） |

**一句话**：现有 15 个测试把"公式正确性"钉得很死，**但整个测试套件没有一条用例接近生产的规模/上下文接线**——所以本报告里 3 个 P0 全部"测试全绿"。

### 4.4 其它针对性实测

| 检查项 | 结果 | 结论 |
|---|---|---|
| `rolling(center=True)` / 负向 shift | `grep` 全仓 `features/` 无 `center=`，无 `shift(-` | ✅ 无经典未来函数 |
| `f_breakout_20` 是否含当日 | `hi20.shift(1)`（`technical.py:268`） | ✅ 显式排除当日 |
| `f_volume_ratio_5` 基准是否滞两日 | `vol.rolling(5).mean().shift(1)`（`technical.py:230`） | ✅ 正确（2026-08-07 修过） |
| MACD ewm 在 600 日截断下是否漂移 | bulk 全历史 vs 实盘 600 日窗口 | ✅ 无差异（`(1-2/27)^400 ≈ 4e-14`） |
| `asof` 当日无 bar | `compute_features` 返回 **0 行**（`pipeline.py:699`） | ⚠️ 依赖调用方保证 `asof == 数据末日`（`FeatureStage` 用"MAX(trade_date) + 行数<1000 回退"做了，且注释清晰）|
| 行业编码跨路径一致 | artifact 内 `industry_map` = 5,533 条 / 232 行业；当前库 = 232 行业 → 今天一致 | ⚠️ 行业集合一变就整体平移（`predict` 用 artifact map 重算兜住了推理，回测/评估没兜） |
| `f_industry_code` 的 categorical 全集 | artifact `cat_categories = 233`（232 行业 + unknown） | ✅ 与 `_add_industry_cs` 的 `len(uniq)+1` 口径一致 |

---

## 5. 缓存与内存风险

### 5.1 单周期内存账（实测，本次审计重新标定，修正 E 报告 §6.2）

| 步骤 | 量 | 实测峰值贡献 | 备注 |
|---|---|---|---|
| `load_sentiment_by_date` | fund_flow 全表 6,214,338 行 + join daily_bar | **+3,185 MB**（`dict` 嵌套）**53 s** | ★P0-1，E 报告估 "<10MB"，差 ~500 倍 |
| `pd.DataFrame(recs)` in `_add_sentiment` | **6,222,211 × 11** | **+1,907 MB / 17 s** | 与 8-26 OOM 的 `(6102205, 11)` 同形 |
| `load_valuation_many(universe=5533)` | 6,551,564 行 × 8 列 | **+4,315 MB**（dict）**+843 MB**（DataFrame）**37 s** | 只用得到 ~4.4 万行（0.67%）|
| `_build_ind_state` 的 pb 长表 | `pb_mrq IS NOT NULL` → **2,406,396 行** | +1,136 MB + pivot(1884×5568) → **1,339 MB / 129 s** | 其中 `rolling(250).apply` 是主要耗时 |
| `bars_bulk_map(universe)` | 4,020 × ~400 日 ≈ 160 万行 | ~1.0–1.5 GB（`list[dict]`） | 600 自然日窗口已是最优 |
| `compute_features_bulk(min_date=asof−10d)` | 输出 ~4.4 万行 × 121 列 | ~40 MB | 已是 400 只/块 |
| **合计（同一进程内同时驻留）** | | **≈ 10–12 GB** | 与交接文档"特征计算峰值 ~10GB"精确吻合（`_build_ind_state` 的 1.3GB 峰值与估值块叠加时更高） |

> **工作区现状**：估值块（P0-1 的一半）已被并行任务加了 `[asof−120d, asof]` 窗口 + pb 改 3 年窗口（`stages/features.py:31-171`），预计省 4-5GB；**但 `load_sentiment_by_date` 的 5.1GB 一分未省**——它现在是特征阶段最大的单笔。修完 P0-1 后单周期峰值预期 ≈ 4-5GB。

### 5.2 训练侧内存

| 步骤 | 量 | 备注 |
|---|---|---|
| `read_pickle(cache)` | **2.68 GB 文件** → 内存 5.5M × 121 列 float32 ≈ **2.6 GB** | `compute_features_cached:907` |
| `raw` 不被释放 | `df = raw` 后每次 `_add_x` 产新帧，`raw` 仍持有原帧 | **两份 2.6GB 并存**（`_add_sentiment` 的 merge 之后）|
| `sent` DataFrame | 1.9 GB | 同上 P0-1 |
| `_add_valuation` 的 `val` concat | 6.5M × 7 → ~1.5 GB | `train.py` 已按窗口取（`_val_start = start−400d`），实盘口径仍有 |
| `_to_float32(df)` | 对 5.5M × 121 全数值列 `astype` | 一次全列拷贝 ≈ +2.6GB 瞬时 |
| 训练后处理合计 | **≈ 9-11 GB 峰值** | 与 `train.py` 里"16GB 机器临界"的历史注释一致 |

**可立即降峰的三处（不改语义）**：① `compute_features_cached` 里 `del raw`（在 `df = raw` 之后立刻 `raw = None`，靠引用计数释放）——省 2.6GB；② `_add_sentiment` 只物化 df 里出现的日期——省 1.9GB；③ `del features` 前的 `_to_float32` 改成 `df.astype({c:'float32'})` 分块。合计可省 **4-5GB**。

### 5.3 缓存失效矩阵（现状 vs 应有）

| 变更类型 | 现在会失效吗 | 应该失效吗 | 结论 |
|---|---|---|---|
| 改 `pipeline.py/technical.py/fundamental.py/incremental.py`（venv 直跑）| ✅（mtime）| ✅ | 正确 |
| 同上，但 frozen(exe) 形态 | ❌（mtime 全 "0"，键退化常量）| ✅ | **P1-6 风险** |
| 改其它影响特征的代码（`point_in_time._bars_cutoff_date`、`signals/regime.detect_regime`、`data/incremental` 之外的清洗） | ❌ | 视情况 | `detect_regime` 只影响后处理（不进缓存）→ 可接受；`_bars_cutoff_date` 影响输入 → **应纳入** |
| `daily_bar` 历史修正（同源 UPDATE 覆盖）| ❌ | ✅ | **P1-6**：append-only 缓存永久保留旧值 |
| `000300` 指数补齐/修正 | ❌ | ✅ | `f_rel_ret_*` 不刷新 |
| `DATA_VERSION` bump | ✅（进键）| ✅ | 但常量 `"v1"` 从不 bump |
| `fundamental` 回填（roe 等）| ❌ | ⚠️ | 基本面特征在缓存里（`_raw_rows_from_fb` 阶段已固化）→ 回填不生效，需删缓存 |
| 情绪表回填 | ✅（后处理，不入缓存）| ✅ | 设计正确 |
| 行业 map 变化 | ✅（后处理）| ✅ | 设计正确 |
| 估值回填 | ✅（后处理）| ✅ | 设计正确 |

**结论**：把"技术面+基本面+相对指数"放进缓存，而把"情绪/行业/市场/估值/快照"放后处理——这个切分是**对的**。但它把"基本面回填"和"价格修正"这两个真实存在的数据事件挡在门外，且没有版本号兜底。建议的缓存键：`md5(f"{DATA_VERSION}|{src_hash}|{bars_fingerprint}|{fund_fingerprint}")`，其中 `bars_fingerprint = MAX(trade_date)+COUNT(*)`（一行 SQL，成本可忽略）。

---

## 6. 面向"科创板 / 普通A股 双轨拆分"的特征层影响

**现状**（工作区，未提交）：`aiq/profiles.py` 定义 `STAR_BOARDS=["688","689"]`，`config.yaml` 新增 `profiles.star`（boards 688/689）与 `profiles.main`（其余 11 个前缀）；`train.py` 已支持 `profile`/`boards`；`profile_runner.py` 已写好"前段共享、后段分轨"的骨架（**尚未接入 `cycle.py`**，`run_profiles` 全仓无调用方）。

### 6.1 依赖全市场截面的特征（拆开后**分母会变**）

| 特征 | 现状口径 | 拆开后（若照当前 train.py 的写法） | 严重度 |
|---|---|---|---|
| `f_mkt_breadth`、`f_mkt_dispersion` | 训练：全市场日线；实盘：全市场快照 | 训练变成"**本轨宽度**"（科创轨 = 612 只里上涨占比），实盘仍是全市场快照 | **P0**：阈值语义整体平移（`detect_regime` 的 0.55/0.40 是**全市场**标定的）|
| `f_mkt_regime` | 1（趋势±1）+ 宽度±1 + 涨停热度±1 | 宽度腿换成"本轨宽度" → 科创轨更容易被判 bull/bear（20cm 板波动大、宽度极性更强）| **P0** |
| `f_ind_mom_10/20/60` | 行业等权收益（全市场样本） | 行业样本数从 5,533 → 612（科创轨 66 个行业，中位 4 只）→ 行业均值变成"2-4 只股票的均值" | **P0**（P0-2）|
| `f_ind_newhigh_60`、`f_ind_rsi14`、`f_ind_flow_5/20`、`f_ind_pb_pct` | 行业内均值/中位数（全市场样本） | 同上，且中位数在 n=3 时几乎无意义 | **P0** |
| `f_industry_code` | 232 行业编码（静态） | 不变 ✅；但**标签**的行业中性组内样本骤降 → 需 `label_min_group`（P1-9）| P1 |
| `f_cu_mom_*` | 已死（P1-2） | 依旧死；拆轨后覆盖更低 | — |
| `f_rel_ret_*`、`f_mkt_ret20/vol20` | 沪深300（市场级） | **不受影响** ✅ | — |

**建议的统一原则**：**上下文构建器（`build_market_state` / `build_industry_momentum` / `build_industry_state`）永远吃"全市场"数据，与轨道正交**。轨道只决定两件事：① 训练样本行（`labeled["symbol"]` 过滤）；② 模型注册 `profile`。这样 107 列特征在两条轨上**数值完全相同**，只是各自用的模型不同——这也是 `profile_runner.py` 已经在实盘侧遵循的设计（前段共享、后段分轨），只要把 `train.py` 的 `build_*` 调用改回全市场即可。

### 6.2 拆开后**失效或退化**的特征

> 分母实测（`instrument where status='active'`，共 5,533）：科创轨 **612**（688:611 + 689:1）、普通轨 **4,590**（600/601/603/605/000/001/002/003/300/301/302），另有 **331 只北交所（920）不属于任何一轨**（`universe.boards` 本来也不含 → 实盘不受影响，但训练池若不过滤就会混进去，见 P1-8）。

| 特征 | 原因 | 处置建议 |
|---|---|---|
| `f_is_688` | 科创轨内恒 1 → 零方差 | 分轨训练时显式 `drop_features: ["f_is_688"]`（或让 `dropna_cols` 增加"零方差剔除"）|
| `f_is_300` | 科创轨内恒 0；普通轨内 300/301/302 = 1,399/4,590 → 仍有方差 | 科创轨 drop |
| `f_mkt_zt_count` | 已被剔除；拆轨后若按轨统计更无意义 | 保持"全市场"口径 |
| `f_industry_code`（作为 categorical） | 科创轨只出现 66/232 个行业 → `cat_categories` 用 `len(industry_map.values())+1 = 233` 仍安全（训练代码已按全 map 而非样本唯一值，见 `lgb_model.py` 注释）| ✅ 无需改，但要在 `artifact.industry_map` 里**始终存全市场 map**，否则 `predict` 重算编码会错位 |
| 行业内中性标签 | 组内 n≈4 → 标签近似"自己减自己"→ 恒 0.5 附近（`DESIGN_two_layer.md` 风险 #2 的原话）| 实现 `label_min_group`（n<N 时回退"本轨去均值"）|

### 6.3 拆开后需要**重构**的特征（建议新增，不是现有缺陷）

1. **板块内截面（board-relative）特征**：拆轨后"轨道内 rank"是天然可用的强特征——`f_br_ret_20` = 个股 20 日收益在本轨内的百分位。现有代码里 `_add_legacy_cross_sectional` 已经写好了 `groupby(date).rank(pct=True)` 的模板（`pipeline.py:731-733`），只需把分组键换成 `(date, board)`。⚠️ 注意：**只能用当日截面**（当日截面本身是"用 T 日全市场信息"，与标签 T+1 入场不冲突），**不能跨期**。
2. **轨道级 regime**：`f_mkt_regime` 之外再加一列 `f_board_regime`（本轨宽度 + 本轨涨停热度），与全市场 regime 并列，让模型自己学"轨 vs 市场"的相对强弱。这需要把 `build_market_state` 改成"可针对任意 symbol 子集构建一次"，即**显式增加一个 `board_breadth` 字典入参**，而不是让调用方去改 `bars_by_symbol`。
3. **科创板特有的可得性特征**：20cm 涨跌停（`f_limit_up_dist` 的分母口径已由 `daily_bar.limit_up` 提供，天然适配 ✅）、`f_turnover`（科创板换手率显著更高，分轨后 `z-score` 由 `StandardScaler` 全局 fit 会跨轨混用统计量 → 若两轨分别训练则各自 fit ✅）。
4. **样本量护栏**：科创轨 ~61 万行（config 注释）→ `label_h=20` + `cv_folds=4` + `train_min_bars=1200` 的组合下，每折 OOS 只有 ~12 万行、122 个交易日；建议科创轨降低 `num_leaves`/提高 `min_child_samples`，否则 107 列 × 61 万行过拟合风险显著高于全市场。

---

## 7. 附录

### 7.1 复现命令（全部只读）

```powershell
$py = 'D:\ai-quant-data\venv\Scripts\python.exe'
$env:PYTHONPATH = 'E:\ai-quant'
cd E:\ai-quant\research\_audit_B

& $py -X utf8 db_profile.py      # 生产库 36 表画像 / 字段覆盖 / 行业分布
& $py -X utf8 probe.py           # 上下文对齐、估值观测间隔、f_cu_mom 行业命中、f_market_cap_log 覆盖
& $py -X utf8 unit_checks.py     # 列序/列集、dropna 门槛归类、ffill 截断、asof 依赖、breadth NaN
& $py -X utf8 mem_sentiment.py   # P0-1：load_sentiment_by_date 实测 5.1GB / 70s
& $py -X utf8 mem_valuation.py   # 估值 5.2GB + ffill 截断合成复现
& $py -X utf8 coverage_val.py    # 估值/情绪逐日覆盖、source 分布、北交所
& $py -X utf8 snapshot_leak.py   # 快照跨日污染 + pb 长表内存
& $py -X utf8 model_cols.py      # active 模型 artifact 的 cols/fillers/cat_categories
& $py -X utf8 measure.py         # 覆盖率 + 119 列逐点/批量等价性（~11 分钟）
```

产物：`coverage_bulk.csv`（119 列覆盖/是否保留）、`equiv.csv`（逐列等价性）、`family.csv`（按族归类）。

### 7.2 与其它审计报告的关系

- **修正 `E_pipeline.md:538`**：`load_sentiment_by_date` 不是 "<10MB / 小"，实测 **+3,185 MB / 53 s**，再加 `pd.DataFrame` 的 1,907 MB → **5.1 GB**，与 `load_valuation_many`（5.2 GB）同一量级，且**它是 9-15/9-16/9-24/9-30 停摆的最直接候选**（OOM 的 shape 列数 = 11 = 情绪特征数）。
- **修正 `E_pipeline.md:526`** 的推断："9-24 的 `(9, 6206558)` 说明进入 `compute_features_bulk` 的帧仍是 620 万行" —— 特征帧只有 ~4.4 万行，620 万行只可能来自 `fund_flow_daily`/`daily_valuation` 的全表物化；`min_date` 切片自 `_raw_rows_from_fb` 起就是逐行过滤的，不需要"当时未生效"来解释。
- `E_pipeline.md` §6.4 的分块方案 1（估值按窗口取）已被并行任务落地（`stages/features.py:31-171`），但**方案里面没有情绪表的条目**——本报告 P0-1 补齐了这块，且它是剩下最大的一笔。
- `A_data.md`（数据层）如需引用：`fund_flow_daily.amount` 空值率 **99.0%**（6,151,755/6,214,338）、`fundamental.net_profit_yoy`/`dividend_yield` **0 行非空**、`limit_up_pool` 只有 **47 个交易日**（2026-07-20 起）、`daily_valuation` 有大量**非交易日行**（如 2026-09-27 周日 5,533 行）——后者正是"精确日期 merge 会丢弃这些行"的成因之一。

### 7.3 一页修复优先级

| 序 | 动作 | 收益 | 成本 |
|---|---|---|---|
| 1 | `load_sentiment_by_date` 加日期窗口 + `_add_sentiment` 只取所需日期 | 省 5.1GB/周期、70s；直接对准停摆根因 | 0.5 天 |
| 2 | `build_market_state(asof_date=_asof.date())`（一行） | 让 2 个在模特征从"恒 NaN"恢复 | 10 分钟 |
| 3 | `train.py` 的 3 个 `build_*` 改回全市场入参 | 消除分轨训练/实盘 population 错位 | 0.5 天 |
| 4 | `_add_valuation` 的 ffill 改在"长表按日期 reindex"上做，或 `min_date` 扩到 30 天 | `f_pe_ttm` 实盘覆盖 55%→~100% | 0.5 天 |
| 5 | `dropna_cols`/`fillers` 的事件列白名单 + `f_cu_mom` 行业名配置化 | 复活 3 列（`f_is_zt`、`f_cu_mom_20/60`）或明确宣告它们下线 | 0.5 天 |
| 6 | 缓存键加数据指纹 + 启动清理旧 pkl | 释放 7.3GB 磁盘；消除"数据修正不生效" | 0.5 天 |
| 7 | 契约测试改成"动态取 active 模型 + 断言覆盖率 > 0.9" | 让 P0-3 这类"列存在但恒 NaN"能被测试抓住 | 0.5 天 |
