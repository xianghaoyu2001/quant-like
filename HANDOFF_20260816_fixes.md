# HANDOFF：2026-08-16 P0 止血 + 模型强化（M1/M2/M3）

> 承接 2026-08-15 两份 HANDOFF。本轮按评估报告顺序执行：
> 第 1 步止血（P0 正确性）→ 模型变强（M1/M2/M3）。
> 状态：**pytest 174 passed**（原 153 + 新增 21）；compileall 通过；
> **开发库真实重训完成**（lgb_20260816_142952 三件套，refit 生效，见下）；
> eval_model_quality 已跑。**尚未执行：生产打包部署、replay 新基线、git commit。**

## 〇、真实重训结果（2026-08-16 14:29 训练，M1 实证）

| 模型 | train_end | refit | 树数 | ic_valid（选择模型验证集） | cv_ic |
|---|---|---|---|---|---|
| lgb_20260816_142952（全量） | **2026-08-05** | ✓ | 5 | 0.0551 | 0.0723 |
| lgb_20260816_142952_bull | **2026-07-01** | ✓ | 20 | 0.0941 | 0.0723 |
| lgb_20260816_142952_bear | **2026-07-22** | ✓ | 17 | 0.0763 | 0.0723 |

对比上一版（lgb_20260815_015808 全量 train_end=**2025-08-06**）：滞后一年的
数据缺口消除；bear 模型首次见过 2026 年熊市样本（原 train_end=2025-04-24）。
cv_ic 0.0723 vs 上版 0.0689。

**eval_model_quality 注意事项**：
1. refit 模型 OOS 窗口"样本不足"是**回灌的固有属性**（训练到数据末端，
   无留出段）——诚实 OOS 指标看注册表 metrics（选择模型验证集 IC + cv），
   不要误判为退化。
2. `f_turnover_val`/`f_market_cap_log_val` 缺列警告来自 **08-13 遗留 neutral
   模型**（列名修复前训练，实证 lgb_20260813_165538_neutral 带后缀、
   lgb_20260816_* 全部干净）——已在 dev 库标记 retired，不再参与评估/选择。

---

## 一、P0 正确性修复（第 1 步止血）

| # | 问题 | 修复 | 测试 |
|---|---|---|---|
| P0-1 | `decision.py` 卖出冷却与利空硬过滤两条 SQL 无时间上界——回放历史日期时把"未来直到今天"的实盘卖出/公告拉进来，**replay 全部结果含未来函数** | 两查询加 `ts<=?` / `publish_time<=?` 上界（新 helper `_asof_upper`：实盘用精确时刻，回放日期粒度用当日 23:59:59，与回放新闻缓存闭区间语义一致）；利空查询下界同步改 T 分隔格式 | `tests/test_decision_asof.py`（4 项） |
| P0-2 | 涨跌停参考价：① 增量窗口首根 prev=NaN → upsert 把库内正确值覆盖成 NULL（每次盘后更新后最新交易日全 NULL）；② 前复权价推导在除权日失真 | ① `_normalize_bars(prev_close=...)` 窗口首根昨收从库内取（`trade_date<窗口首日` 的最后 close）；② 推导后**区间自校验**：参考价必须 bracket 当日 [low,high]，可证伪（复权失真/新股无限制期）→ 置 NaN 不下发错误值；③ `upsert_bars` 的 ON CONFLICT 改 `COALESCE(excluded, old)`——NULL=未知永不覆盖已知（结构性双保险） | `tests/test_limit_price_derivation.py`（8 项） |
| P0-3 | `_drop_polluted` 阈值 100% 误删复牌真实暴涨（+488%），且垃圾 prev 连锁误删后续好行 | 阈值放宽到 1000%（指数覆盖级才物理删除）；收益参照改为"最近一个未污染收盘"（ffill+shift 迭代收敛）——垃圾行不再连锁；`_normalize_bars` 改为先清洗再推导（污染 close 不作次日 prev） | 同上 |
| P0-4 | 涨跌停幅度无 ST 档 | `price_limit_ratio(symbol, is_st=False)`：主板 ST 5%，创业板/科创板（含 ST）20%；`_normalize_bars`/`paper.py`/`fetch_daily_baostock.py`/`backfill_suspension.py` 统一传 is_st（消除两处 `0.05 if st` 重复） | 同上 |
| P1-5 | 无发布时间新闻（publish_time=""）恒 ≤ 任意 as-of 上界 → 回测新闻泄漏 | `load_news` as-of 模式追加 `AND publish_time!=''` | — |

**涨跌停推导现在单一实现**：`sina_daily` 的重复推导已删除（provider 只出价格，推导统一走 `incremental._normalize_bars`）。

## 二、模型强化

### M1 全量回灌重训（`ml.refit_full: true`，默认开）
- **缺陷**：旧流程最终注册 80% 窗口的选择模型——最近 20%（一整年、sample_decay 权重最高的样本）只用于早停选树数，从未参与训练。`lgb_20260815` 三件套 train_end=2025-08-06（部署于 2026-08-15）实证。
- **修复**：`train.py` 抽取 `_train_register`：选择模型（80% 早停）确定 `best_iteration` → 固定树数、无早停在 train+valid 全窗口重训最终模型 → 注册。**metrics 沿用选择模型的验证集口径（诚实 OOS）**，标记 `refit=true / refit_n_estimators`，`train_end_date` 为全窗口末日。全量/bull/bear 三件套同路径。best_iteration 缺失时回退注册选择模型（warn）。
- 内存对冲：cv 后 `del labeled`（回灌 concat 的额外拷贝由释放原表对冲）。

### M2 自动时序集成（`ml.auto_ensemble_k: 3`，默认开）
- **动机**：相邻重训 IC 0.055↔0.117 跳动 = 重训噪声。
- **实现**：`MlStage` 显式 `ml.ensemble` 列表为空且 k>1 时，取最近 k 个**同 regime** 注册模型（过滤 retired）`predict_ensemble`（rank-平均）；不足 2 个回退单模型。walk-forward/replay 保持单模型演进语义不变。

### M3 估值数据自动化
- `update_valuation_snapshot`：盘后（daily_update 15:30 作业）用全市场快照增量写当日 `daily_valuation`——**只写口径一致列**：pb_mrq(f23)/turnover_rate(f8)/market_cap(f21 流通市值)；pe_ttm/ps_ttm 不写（快照 f9 是动态市盈率，混写漂移特征分布）。
- `check_valuation_freshness`：pe_ttm 超 21 天未回补 → ERROR 日志 + `app_state.valuation_stale`（面板可见），提示跑 `fetch_valuation.py`。

## 三、新增测试（12 项）

- `tests/test_decision_asof.py`：回放未来函数回归（4）
- `tests/test_limit_price_derivation.py`：涨跌停推导/清洗（8）
- `tests/test_train_refit.py`：refit 集成（真跑 run_training）+ 固定树数训练形态（2）
- `tests/test_auto_ensemble.py`：自动集成/回退/retired 过滤（3）
- `tests/test_valuation_daily.py`：估值增量口径/合并/新鲜度（4）
- 合计 21 个新测试函数 → 全量 **174 passed**

## 四、未做 / 下一步（按优先级）

1. **replay 新基线**：P0-1 修复后旧 replay 数字全部作废，需重跑 `aiq replay --start 2026-01-01 --end 2026-07-31` 建立新基线（决策路径变了：未来的卖出冷却/利空不再误杀历史买入）。
2. **eval_model_quality**：重训完成后必跑（HANDOFF 惯例，过拟合检查 train_IC vs OOS_IC）。
3. **生产部署**：按 HANDOLD 第六节流程（重打包 exe + deploy_portable + 同步 config 新键 refit_full/auto_ensemble_k + 模型三件套）。**部署前生产仍在跑旧代码**。
4. git commit（本轮全部改动未提交）。
5. P1 遗留（未在本轮）：回测引擎敞口语义与实盘分叉（regime max_positions/bear_width_halving/按候选数缩放）、持有天数 off-by-one、pending 卖单跌停失败不重试、"不卖高买低"分数刻度 raw vs 归一化、`_EM_BLOCKED` 无恢复、增量缺口永不回补、stages 40 行复制 import、RL 死配置、nightly_pipeline 模型同步漏 regime 列。

## 五、验证清单

- [x] `pytest -q` **174 passed**（含 21 项新增回归）
- [x] `compileall` 通过
- [x] `test_train_refit.py::test_run_training_refits_on_full_window`：真实 run_training 全链路（合成数据）refit 注册成功、train_end 落在验证段、模型文件存在、predict 可用
- [x] 开发库真实数据重训完成：lgb_20260816_142952 三件套 refit=true、train_end 刷新到 2026-07/08（见第〇节）
- [x] eval_model_quality 已跑（refit 模型无留出 OOS 属预期；遗留 neutral 模型已 retired）
- [ ] replay 新基线（P0-1 修复后旧数字作废，需重跑）
- [ ] 部署 + 便携版验证（含 config 新键 refit_full/auto_ensemble_k 同步）
- [ ] git commit（本轮全部改动未提交）
