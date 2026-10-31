# Qlib 全量借鉴与改造计划

> 目标：把 microsoft/qlib 中我们能用的代码（数据、处理器、模型、回测、策略、工作流、滚动、RL、报告）系统性地移植/改造到本项目；
> 判断依据：逐模块阅读源码（已 clone 至 `E:\西西弗斯\qlib-src`，commit 深度 1，MIT License）。
> 本文件记录：模块清单、可用性判断、映射到我们的系统、分阶段实施计划、风险。

## 0. 为什么现在做

昨夜实验结果（2026-10-30）：
- 102008 在 survivorship-complete（含 185 只退市股）+ 长 OOS 上 **k4 原始 −4.53pp(t−3.11)**，旧 alpha 消失；
- clean 重训 λRank 5日 k8 +1.36pp(t2.35) 不达门槛；3因子组合只在最近窗口正、早窗口负；
- 用"近似 Qlib 流程"（RobustZScore + L2 + early stopping）临时复现时 **best_iter=1**，模型学不到东西 → 说明不能只抄参数，必须**完整移植 Qlib 的数据层/处理器/工作流**。

## 1. Qlib 模块清单与判断（已阅读源码）

| 模块 | 关键文件/类 | 判断 | 用途 |
|---|---|---|---|
| 数据存储 | `qlib/data/storage/file_storage.py`（FileCalendarStorage/FileInstrumentStorage/FileFeatureStorage） | **必用** | 把我们的 SQLite 转成 qlib .bin（calendar/instruments/features） |
| 数据 Provider | `qlib/data/data.py`（Calendar/Instrument/Feature/PIT/Expression Provider） | **必用** | qlib 原生查询入口；PITProvider 支持财报 as-of |
| 表达式引擎 | `qlib/data/ops.py` 1,325 行（Ref/Rolling/Mean/Std/Corr/Slope/Rsquare/Resi/Quantile/Rank/EMA/WMA…） | **必用** | Alpha158 特征、标签表达式（Ref($close,-2)/Ref($close,-1)-1） |
| 数据集/Handler | `qlib/data/dataset/handler.py`（DataHandler, DataHandlerLP）、`dataset/__init__.py`（DatasetH/TSDatasetH/TSDataSampler） | **必用** | 训练样本组织（含 TSDataSampler 时序采样） |
| 处理器 | `dataset/processor.py`：DropnaLabel, DropnaProcessor, ProcessInf, Fillna, RobustZScoreNorm, CSZScoreNorm, CSRankNorm, CSZFillna, MinMaxNorm, ZScoreNorm, HashStockFormat, TimeRangeFlt | **必用** | 训练/推理特征处理，fit 只在训练窗 |
| 数据脚本 | `scripts/dump_bin.py`, `dump_pit.py`, `check_dump_bin.py` | **参考/改造** | 需要适配我们 SQLite 的数据导出 |
| Alpha158/360 | `contrib/data/handler.py` + `loader.py`（158 特征表达式；默认处理器：DropnaLabel/CSZScoreNorm + ProcessInf/Fillna） | **必用** | 标准化特征集，避免我们自造特征漏 PIT |
| 模型 | `contrib/model/gbdt.py`（LGBModel, mse, early_stopping 50, num_boost 1000）、xgboost.py、catboost_model.py、linear.py、double_ensemble.py、pytorch_*（数十种） | **先用 LGBM/XGB/CatBoost/Linear**；NN 后置 | 模型层可直接复用 |
| 模型集成/滚动 | `model/ens/group.py`（RollingGroup）、`contrib/rolling/base.py`（Rolling：滚动训练/集成/记录）、`ddgda.py`（DDG-DA） | **必用/试验** | 解决我们"一次训练用 11 个月"的硬伤；DDG-DA 应对 regime |
| 回测 | `backtest/exchange.py` 882 行（limit_threshold、deal_price、open/close cost、min_cost、trade_unit、suspension）、account/position/executor/decision/backtest | **必用/参考** | 我们 engine 已参考过它；移植它的撮合/成本/涨跌停细节 |
| 策略 | `strategy/base.py`（BaseStrategy/RLStrategy）、`contrib/strategy/signal_strategy.py`（TopkDropoutStrategy: topk/n_drop/hold_thresh/only_tradable）、order_generator.py、cost_control.py、rule_strategy.py | **必用** | 替代我们 naive top-4 每日换仓 |
| 组合优化/风险模型 | `contrib/strategy/optimizer/optimizer.py`（PortfolioOptimizer）、`model/riskmodel/`（POET/Shrink/Structured） | **P2 用** | 行业/风格约束下选股，而非直接 top-k |
| 工作流/记录 | `workflow/recorder.py`（Recorder/MLflowRecorder）、`record_temp.py`（SignalRecord, SigAnaRecord（IC/ICIR/RankIC）, PortAnaRecord, MultiPassPortAnaRecord） | **必用** | 标准化实验记录、IC/回测分析 |
| 报告/分析 | `contrib/report/`（analysis_position 等） | **P1 用** | 净值/回撤/持仓归因 |
| RL | `qlib/rl/`：interpreter/simulator/reward/aux_info/seed；`rl/order_execution/`（10 文件：state/policy/simulator/strategy/reward/network/utils）；`rl/strategy/single_order.py`；`rl/trainer/`；`examples/rl_order_execution` | **P4 试验** | 订单执行 RL 面向大单（我们的 3 万资金意义有限）；组合 RL 属研究级 |
| Meta/数据选择 | `contrib/meta/data_selection/`（DDG-DA 实现） | P3 试验 | 概念漂移自适应 |
| Online serving | `contrib/online/`、`workflow/online/` | P5 参考 | 生产在线推理路径 |
| Tuner | `contrib/tuner/` | 可选 | 超参搜索 |

## 2. 映射到我们的系统：需要改造的点

1. **数据导出**：SQLite `daily_bar`（含退市回补）、`daily_valuation`、`fundamental`、`instrument_life` → qlib:
   - `calendars/day.txt`（交易日）；
   - `instruments/all.txt`（PIT：每 symbol 的上市~退市区间，qlib instr 文件格式 `symbol\tstart\tend`）；
   - `features/<symbol>/<field>.bin`：至少 OHLCV + factor（复权因子）；Alpha158 需要 $open/$high/$low/$close/$volume/$factor；
   - 我们自造的 126 个 f_* 字段可作为额外 field 导出（用我们的特征表，或直接用 qlib 表达式重算）；
   - PIT：`dump_pit.py` 支持财报字段按公告日生效（fundamental.announce_date）。
2. **成本/交易约束**：qlib exchange 的 `open_cost/close_cost/min_cost/trade_unit/limit_threshold` 改成 A 股 + 万0.86 + 最低 5 元 + 印花税 0.05%（卖出）+ 100 股整手 + 涨跌停 10%/ST 5%/创业板 20%。
3. **标签/执行对齐**：qlib 默认 Ref($close,-2)/Ref($close,-1)-1（T+1 收盘买入）；我们的执行是 T+1 开盘买入。需要自定义 label 表达式：`Ref($open,-1)/Ref($close,0)-1` 之类（在 qlib 表达式下写自定义 label）。生产验证以我们的执行口径为准。
4. **小资金约束**：qlib topk=50 不适配 3 万本金；需要 **k=4~8 + 整手/最低佣金约束**，并改 TopkDropout 的 n_drop/hold_thresh（k=4 时 n_drop 1）。
5. **复权/数据版本**：qlib 使用 $factor 调整；我们的 v1 数据需要确认复权口径（baostock qfq 与 qlib factor 的差异），否则 Alpha158 的 Ref/Pct 会算错。
6. **行业/风险**：qlib risk model 用行业/风格暴露；我们只有当前 industry（无历史），P2 需补 PIT 行业或用指数成分近似。

## 3. 分阶段实施计划

### P0（本周末）Qlib 跑通 + 数据适配
- [ ] server 安装 qlib（`pip install pyqlib` 或源码安装），验证 import；
- [ ] 写 `scripts/dump_qlib_from_sqlite.py`：calendar/instruments/OHLCV+factor → qlib bin；
- [ ] 用 qlib 原生 LightGBM Alpha158 跑通：train 2019-2023 / valid 2024 / test 2025-2026，qlib backtest（topk=50）→ 基准指标（IC/RankIC/ICIR/年化/回撤）；
- [ ] 用同一数据跑我们的 102008 口径，对照 qlib 结果，验证数据导出正确性；
- [ ] 关键验证：qlib 的 label/执行与我们的差异量化。

### P1 评估与工作流
- [ ] 采用 qlib `Recorder/SignalRecord/SigAnaRecord/PortAnaRecord` 做实验记录；
- [ ] 用 `contrib/rolling/base.py: Rolling` 做月度/季度滚动重训，替代"一次训练用一年"；
- [ ] 采用 TopkDropout（参数在 3 万资金下网格 k=4/8, n_drop=1/2, hold_thresh）；
- [ ] 报告：IC/RankIC/ICIR、年化/IR/最大回撤/换手。

### P2 组合与风险
- [ ] qlib risk model（POET/Shrink）+ PortfolioOptimizer，做行业/风格约束下的选股（替代 naive top-k）；
- [ ] 小资金约束：整手、最低佣金、印花税、涨跌停不可成交（qlib exchange 已支持）；
- [ ] 与 k=4 直接选股对比，看风险约束是否提升净收益/回撤。

### P3 模型与漂移
- [ ] LGBM/XGB/CatBoost/Linear/DoubleEnsemble 基准对比（qlib 参数 + early stopping）；
- [ ] `contrib/rolling/ddgda.py`（DDG-DA）概念漂移实验；
- [ ] 多 seed/多模型 ensemble（qlib RollingGroup）。

### P4 RL（研究性，非立即上线）
- [ ] 阅读 `qlib/rl/order_execution/*`：单标的执行调度（state/policy/reward/simulator），仅对未来大资金有意义；
- [ ] `qlib/rl/strategy/single_order.py` + `contrib/backtest.py` 跑通示例；
- [ ] 组合 RL（TopkDropout + PPO 类）作为研究分支，必须过与监督模型相同的验证门槛（预登记 + 向前纸面），否则不采用。

### P5 生产接入
- [ ] 用 qlib 数据层/处理器/模型替换我们训练管线中的对应部分，保持现有生产可回滚；
- [ ] 在线推理参照 `contrib/online/`（每日增量特征 + 模型加载）。

## 4. 风险与注意
1. **MIT 许可**：可以直接 copy/修改，但保留版权声明（LICENSE/NOTICE 加入 third_party 说明）。
2. **qlib 依赖**：pyqlib 对 numpy/pandas 版本敏感；在 server 用独立 venv 安装，避免污染现有 aiq 环境。
3. **复权口径**：qlib $factor 与 baostock qfq 不同，必须验证 Ref/Pct 结果一致，否则特征全错。
4. **照搬配置的风险**：qlib 基准市场是 csi300、topk=50、资金 1 亿；我们 3 万、主板全市场、k=4，参数必须重调；但**流程与评估标准**应严格照搬。
5. **多重检验**：每跑一个配置都登记到 trials 表；最终以向前纸面 + deflated Sharpe 判定。

## 5. 立即执行（本次会话）
1. kill 掉近似实验（best_iter=1，证明必须完整移植）；
2. server 安装 qlib（独立 venv/--user，后台）；
3. 把 qlib-src 同步到 server，开始写 dump 脚本；
4. 本周末目标：qlib 原生 LightGBM Alpha158 在我们的数据上跑通，并与我方口径对照。
