# 用回测对比模型性能：正确做法（2026-10-28）

> 起源：今天用回测对比 133140 / 020803 / 102008 时踩了一串坑（混合时间线被当成单模型、
> 改 status/改名无效、两次窗口起点不同却直接比年化…）。本文给出**唯一正确的操作配方**。

## 0. 先搞清楚回测到底怎么选模型

`aiq/pipeline/backtest.py`：

```
models = store.models_timeline("lgb", include_retired=True)   # 全部模型，不看 status
predict_walk_forward(): 对每个决策日 D
    可用 = { m | label_terminal(m)+1交易日 <= D }
    选可用里 trained_at 最新的
```

- 默认回测 = **模型轮换组合**（每天自动换"当时可用最新模型"），**不是**单模型成绩；
- 改 `status=active/retired`、改 `model_version` 名字，对回测**零影响**；
- `--allow-future-trained` 只放开"trained_at <= 决策日"，**不放开** label_terminal 的可用性约束；
- 两个模型的可用起点可能不同（由各自 label_terminal 决定）→ 年化/夏普不可直接比。

## 1. 单模型回测（模型性能对比的正确入口）

```powershell
cd E:\ai-quant
$env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
python -m aiq.cli backtest --start 2026-01-07 --end 2026-09-17 --top-k 10 `
  --only-model lgb_20261028_102008_main --allow-future-trained
# 或直接给文件路径： --only-model E:\aiq-portable\data\models\lgb_lgb_xxx.joblib
```

输出 metrics 里新增两个字段，用来防混淆：
- `prediction_mode`: `single_model` / `walk_forward`
- `pinned_model`: 单模型模式下用的是哪只模型（文件名）

另外看 `effective_start` / `effective_days`：**有效窗口**可能晚于 `--start`（模型可用性/数据 warmup）。

## 2. 两模型对比：同窗口是硬前提

1. 查两只模型的可用日：`label_terminal_date + 1 交易日`（缺失/脏值 → `train_end + h + embargo`）。
2. `--start` 取两者中**较晚**的那个可用日，`--end` 相同。
3. 两只模型各跑一次单模型回测，**只对比同一 effective_start 之后的数字**。
4. 若 `effective_start` 仍不同 → 说明模型可用性不同，改用**预测层配对**（见 §4）或把窗口再收窄。

## 3. 回测指标的正确读法

- `total_return`/`annual_return`/`sharpe` 是**单条路径**，34~40 笔交易时噪声极大，不能用来判定"哪只模型更好"；
- 必须同时看：`excess_return`（对基准）、`max_drawdown`、`turnover`（成本敏感度）、`win_rate`/`profit_factor`；
- 注意 `regime_split` 的分段天数（今天有一份回测 bull/bear/neutral 各段的 1 日收益相加=总收益，说明有效成交日极少）。

## 4. 模型优劣的判定标准（回测 ≠ 裁判）

- 主判据：**同一批决策日、同一目标、同一成本**的**逐日配对 alpha + Newey-West HAC**；
- 回测只做端到端 sanity check（成本/涨跌停/成交约束下是否还能活）；
- 判定阈值沿用项目标准：|HAC t| ≥ 2.5 才算"有差异"；|t| < 2.5 = 没有证据，不是"略好"。

## 5. 防前视检查清单

- [ ] 模型 `label_terminal_date` 不早于 `train_end_date`（脏值会被 walk-forward 忽略并回退保守口径）
- [ ] 回测窗口起点 ≥ 每只模型 `label_terminal + 1 交易日`
- [ ] 单模型对比用 `--only-model`，不要用"删注册表行/改 status/改名"
- [ ] 不要把混合时间线（轮换）结果当成单模型成绩
- [ ] 特征/标签口径变更后，旧模型与新模型**不可直接配对**（如 020803 用了错误目标 ret_fwd_excess）

## 6. 已做的数据修正（2026-10-28）

- `lgb_20261027_133140_main` 的注册指标 `label_terminal_date` 原为 **2025-06-27**
  （比 train_end 2025-11-20 早 5 个月，旧代码拿 CV 子集算的脏值）→ 已改为 `unknown`，
  并在 metrics 里保留 `label_terminal_dirty_value=2025-06-27` 与来源说明。
  下游 walk-forward 现在按 `train_end + h + embargo`（≈2025-12-19）兜底，不会再提前可用。
- 代码层已加两道校验：注册时拒绝 `label_terminal <= train_end`；walk-forward 读到这类
  脏值直接忽略并 WARNING。

## 7. 第一轮结果（2026-10-28，同窗口单模型回测）

口径：`--start 2026-01-07 --end 2026-09-17 --top-k 10 --allow-future-trained --only-model`，
同一份配置（K=10、30bp、T+1 next_open、涨跌停/停牌约束），16 进程特征；effective_days=170。

| 指标 | 133140（在役） | 102008（修正目标的新模型） |
|---|---|---|
| total_return | **−13.28%** | **+0.76%** |
| annual_return | −19.04% | +1.12% |
| annual_vol | 17.59% | 20.13% |
| sharpe | −1.23 | 0.057 |
| max_drawdown | **−21.34%** | **−14.82%** |
| n_trades | 130 | 126 |
| win_rate | 42.86% | 44.26% |
| profit_factor | 0.607 | 1.046 |
| excess_return | **−6.66%** | **+7.38%** |

**读法**：该窗口基准下跌（约 −6.6%）；两只模型都谈不上赚钱，但 102008 **保住了本金且跑赢基准 7.4pp**，
而 133140 亏 13.3%（超额 −6.7pp）。同时 102008 回撤更小（−14.8% vs −21.3%）。
两模型偏好差异明显：102008 的 top10 偏大盘/价值（招行/工行/兴业/交行/茅台等），133140 偏中小盘。

**与预测层检验的关系**：预测层逐日配对 alpha 的差异不显著（k10 Δ+0.29pp/20d，HAC t=+0.63），
但**组合层（含成本/复利/回撤路径）差异很大**。说明"排序小幅改善"在组合层会被放大，
也说明**只看预测层 IC 会漏掉真正的盈亏差异** —— 这正是用户要求"用回测看模型性能"的价值。

**注意**：单窗口、单路径；131 天后市场转为下跌，结论需在更长窗口复验后再做常驻决策。

## 8. 口径事故：回测股票池泄漏（2026-10-28 18:00 发现并修复）

**现象**：133140 的 170 天单模型回测（−13.28%）逐笔对账发现：
- 130 笔交易里含 **300413（−3.68 万）、300979（−3.06 万）、688051、301106…** 等创业板/科创板标的；
- 按板块汇总：300 板块 **−7.45 万**、301 −0.43 万，688 +1.60 万；非主板合计约 **−6.3 万，占总亏损（−12.7 万）近一半**；
- 而这些板块在实盘 `universe.boards`（主板 8 前缀）之外，**生产根本买不了**。

**根因**：`backtest.py` 调 `prepare_bt_data` 时没传 `boards` → 加载全部 active 股票；
`live_universe_parity` 只过滤 ST/价格/市值，**不过滤板块**。replay 路径传了 boards，backtest 漏了。

**修复**：`_bt_boards(cfg)` 从 `universe.boards` 取前缀传给 prepare_bt_data + 回归测试（`8e7eb9f`）。

**影响**：此前所有回测数字（含另一会话的 +11.89% / +1.24% / −16.8%）都含此泄漏，
不能当实盘代理；修复后需重跑基线。18:00 起在服务器顺序重跑 6 组：
基线对（133140 / 102008）+ P 组（加仓位暴露 / 5 日再平衡 / 3 倍滑点）。

**教训**：回测口径三件套必须一起验——① target / 标签成熟期；② 模型可用时间线；
③ **股票池与实盘同源**。少一项，结论就可能是幻觉。
