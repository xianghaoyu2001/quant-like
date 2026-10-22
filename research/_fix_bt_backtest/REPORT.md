# 回测引擎 / 绩效指标口径修复报告（审计 D · 2026-10-22）

- 项目 / 分支：`E:\ai-quant` @ `main`，基线 `8b76f4f`（**未 git commit**）
- 环境：`D:\ai-quant-data\venv\Scripts\python.exe`（3.12 / pandas 3.0.5）
- 生产库：**全程只读、零写入**；未启停任何进程；未跑全量多年回测（全部用构造数据）
- 复跑脚本：`research/_fix_bt_backtest/compare_metrics.py`（`before` / `after` → `before.json` / `after.json`）

## 1. 六条修法

| # | 缺陷 | 修法（落点） | 回归测试 |
|---|---|---|---|
| 1 | 熊市永不建仓（P0-3 死区） | `engine.py` 买入腿阈值改相对量 `min(abs_threshold, 0.5×目标金额)`；减仓腿保留绝对阈值 | `test_backtest_engine.py::test_bear_position_frac_builds_position`（pf=0.03 / 0.015 各 2 笔） |
| 2 | 满仓 + 候选全新 → 清仓且一笔不买（P1-3） | `engine.py` 先算目标集/名额，再按"卖出释放的名额"成对换仓：淘汰分数低于新买最低分的持仓、其余持仓本期不动；卖出腿成交后再核名额 | `test_full_book_rotation_keeps_target_positions`（换仓日 8 卖 + 8 买、持仓恒 8） |
| 3 | 开盘决策用当日收盘总资产定仓位（P1-4 前视） | `engine.py` 仓位基数改 **T-1 收盘总资产**（cash 含今日开盘卖出回款） | `test_open_decision_uses_prev_close_not_exec_day_close`（B 只买 8000 股，前视口径为 9900） |
| 4 | 绩效口径（P1-5 / P1-6） | `metrics.py` 剔除 warmup（`warmup_days` 自动=首个成交日之前）、报 `effective_start/effective_end/effective_days`；夏普改 `mean(日超额)/std(ddof=1)×√252`；年化几何单算；`max_drawdown_date` 存 ISO 日期；<60 交易日不出年化/波动/夏普 | `tests/test_metrics.py`（重写）、`tests/test_backtest_no_warmup.py`（新） |
| 5 | 回放丢失卖出语义 | `replay.py` 按 `action` 分流：`recs` 只含 buy，`sells` 单独承载；引擎消费 `sells` 强制卖出并排除在买入候选外 | `test_replay_signals_split_buy_and_sell` |
| 6 | 回放缺组合层约束（P1-11） | `replay.py` 新增 `_apply_portfolio_caps`：caps → 行业 TOP-K 配额（与实盘同序），持仓市值用上一遍 qty × as-of 收盘；`risk_rules` 签名变化时 try/except 降级并告警 | `test_replay_applies_portfolio_caps` |
| + | 换仓参数双键漂移（P1-10） | `engine.py` 优先 `signals.rebalance_every_days` / `signals.max_drop`，缺失回退 `backtest.*`，日志打印实际来源 | `test_rebalance_params_read_signals_first_then_backtest`（两种来源分别命中 2/3 日节拍） |

## 2. 修复前后指标对比（构造 300 天日线，前 200 天无信号 = warmup）

数据：24 只标的（日波动 ~1.2% 确定性伪随机路径）+ 000300 基准；信号自第 201 个交易日起。
"修复前"= 用 `git show 8b76f4f:aiq/backtest/engine.py` 加载基线引擎（不改工作树）+ 旧指标公式。

### A. 熊市档 `position_frac=0.03`（每 5 日决策）

| 口径 | 成交 | 净持仓归零日 | 年化 | 波动 | 夏普 | 回撤 |
|---|---|---|---|---|---|---|
| **修复前**（基线引擎 + 旧公式） | **0**（买 0/卖 0） | **300/300** | 0.00% | 0.00% | 0.00 | 0.00% |
| 修复后 | 312（买 160/卖 152） | 201/300（**全在 warmup**） | -0.05% | 1.64% | -1.24 | -1.01% |
| 对照：旧公式·剔除 warmup | 312 | 201/300 | -0.05% | 1.64% | -1.25 | -1.01% |
| 对照：旧公式·含 warmup | 312 | — | **-0.02%** | **0.94%** | **-2.15** | -1.01% |

→ warmup 稀释：年化 **2.5×**（-0.02% → -0.05%）、波动 **0.57×**（0.94% → 1.64%）。
→ 基线引擎 0 笔成交 = 审计 P0-3 的"熊市零成交"在真实引擎上的复现；修复后同一数据 160 笔买入。

### B. 满仓 8 只 + 每期候选全新（每日决策，最坏情形）

| 口径 | 成交 | 净持仓归零日 | 年化 | 波动 | 夏普 | 回撤 |
|---|---|---|---|---|---|---|
| **修复前**（基线引擎 + 旧公式） | 792（买 400/卖 392） | **250/300** | -7.93% | 1.97% | -5.03 | -9.63% |
| 修复后 | 1576（买 792/卖 784） | 201/300（全在 warmup） | -35.53% | 4.20% | -10.89 | -15.84% |
| 对照：旧公式·剔除 warmup | 1576 | 201/300 | -35.53% | 4.20% | -8.93 | -15.84% |
| 对照：旧公式·含 warmup | 1576 | — | -13.53% | **2.74%** | -5.67 | -15.84% |

→ warmup 稀释：年化 **2.6×**、波动 **0.65×**（与审计实测的 ~1.4×/0.6× 同向，构造数据 active 窗口更短故倍数更大）。
→ 夏普口径差（同为剔除 warmup 的有效窗口）：-8.93 → -10.89（**+22%**；审计在 `bt_20260809_105718` 上实测到 **符号翻转** -0.13 → +0.03，同一根因）。
→ 修复后成交翻倍、年化更差：该构造信号**每日 100% 换仓**，基线"省下"的费用是靠在 250/300 天**满现金空仓**（即缺陷本身）换来的，不是策略优势。修复后恢复"目标组合保真"，费用是构造信号的属性。

## 3. 需 Lead 补进 `config/config.yaml` 的键（均有代码默认值，不补也能跑）

| 键 | 建议值 | 说明 |
|---|---|---|
| `signals.max_per_industry_topk` | `2` | 实盘/回放共用；当前只靠 `AggregateStage` 与 `replay._apply_portfolio_caps` 的代码默认值 `2`，不显式写死无法做 A/B |
| `backtest.warmup_days` | `0` | `0`/缺省 = 按"首个成交日"自动识别；自定义预热窗口时才填 |
| `backtest.min_annualize_days` | `60` | 有效窗口 < 该交易日数时不出年化/波动/夏普（防 4 天外推 252 天爆炸） |
| `signals.rebalance_every_days` / `signals.max_drop` | 已有（0/0） | **无需新增**，但请注意：回测现在真的读它们了（`0` → 回退 `ml.label_h=20`），改这两个键会同时改变实盘与回测 |

## 4. 测试

- 本人文件：`tests/test_backtest_engine.py`（13 项）、`tests/test_metrics.py`（6 项）、
  `tests/test_backtest_no_warmup.py`（3 项）→ **22 passed**（连同 `test_sizing_parity` /
  `test_broker` / `test_regime_controls` 共 47 passed）。
- 全量 `pytest tests -q`（收尾时点）：**274 passed / 1 failed**。唯一失败
  `test_walk_forward.py::test_predict_walk_forward_segments` **不在本人文件范围**：该测试只
  import `aiq.ml.walk_forward`，失败来自 `aiq/ml/registry.py` + `sqlite_store.models_timeline`
  的分轨（profile）过滤改动（他人并行修改，`models_timeline` 现在把 `m1` 过滤掉），
  与我改的 `engine/metrics/replay/scan/pipeline.backtest` **无任何 import 关系**。
  （过程中 `test_aggregator.py` 曾有 2 项失败——`aggregator._normalize_pool` 池外分 0.5→0.0
  未同步测试；已在本人收尾前由他人自行修好。）

## 5. 已知外部影响 / 后续

- `scripts/smoke_test.py:78` 用 `metrics.get('sharpe'):.2f`（无默认值）——短窗口（<60 交易日）
  现在不出 `sharpe` 键，该脚本会 `TypeError`；改 `| 0` 即可（不在本人可改文件范围）。
- `aiq/cli.py:317` 用 `m.get('annual_return', 0)`，键缺失时打印 `0.00%`，不受影响。
- 存量 30 条 `backtest_run` 仍是旧口径（含 warmup / CAGR 夏普 / 下标回撤日），
  与修复后新 run **不可比**（审计 P1-5 建议标注"不可比"，未改库）。
