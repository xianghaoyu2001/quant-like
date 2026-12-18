# AIQ / quant-like — Reset v2

> 状态：**重置阶段（2026-12-18，Round 20/20）**。这不是一个可直接实盘的系统。
> 最终报告：[docs/FINAL_REPORT_20261218.md](docs/FINAL_REPORT_20261218.md)

## 现在真实的状态

- 旧线全部淘汰：30 分钟、5 日 LambdaRank、首板/连板、648 factor_blend、2024 vintage LGBM、涨停 ML；
- 根因已确认：v1/v2 混用、survivor-only universe、模型/特征契约漂移、因子 IC 不稳定；
- 当前唯一候选 **v2**：股东增持 ratio>=0.02% + ROE>0 + 净利同比>0 + 营收同比>0，每日按 ratio Top3，20 日持有；
  - 事件级 2026 +2.95%（ratio-only 为 -1.05%）；2020-2026 全正；
  - 20k 组合年化 +15.8%，Sharpe 0.64，MDD -27.0%，2026 +21.6%，仅 2022 -1.9%；
  - 仍是 post-hoc paper_candidate；已于 12-21 起纸面（20k 现金，待信号）；
- v1 纸面 12-18：20k 19,130.71（-4.35%），1M 990,655.88（-0.93%）；
- preflight 当前仍 FAIL：survivor-only metadata 缺失 + 5 个未知配置键；
- 模拟盘/实盘已暂停；项目目标只做**股票稳定 alpha** 或**追涨停**；ETF 仅作现金管理。



## 小资金与打板（2025-01 ~ 2026-12，v1 数据，33,479 个涨停事件）

| 方式 | 平均 | 胜率 | 扣 0.3% 后 |
|---|---:|---:|---:|
| T 收盘涨停价买 → T+1 开盘卖 | +1.80% | 60.1% | +1.50% |
| T+1 开盘追买 → T+2 收盘卖 | +0.10% | 46.7% | -0.20% |
| 盘中开板/未封 → T+1 开盘 | -0.49% | 34.8% | -0.79% |

结论：打板的钱在“T 日封板前排队买到”，不在 T+1 追买。没有 Level-2 队列/成交明细，
无法证明能稳定买到；小资金不等于必须打板。

## 活跃代码

- aiq/data, aiq/features, aiq/ml, aiq/signals, aiq/backtest, aiq/paper：主链路；
- aiq/llm：仅保留智能体辩论展示，不参与选股决策；
- aiq/rl：已删除（停用模块，git 历史可查）；
- frontend：React + Vite 只读操作台（http://127.0.0.1:5173，代理到 8600）；
- scripts/preflight_data_integrity.py：数据版本与配置完整性只读预检；
- docs/RESET_20261214.md：本轮重置诊断与路线；
- docs/EXPERIMENT_20261214.md：648 / 涨停 ML 实验；
- docs/BASELINE_20261214.md：旧模型基线（17 天，无效）；
- docs/SURVIVORSHIP_20261214.md：退市股审计与初步补齐；
- docs/HOLDER_ALPHA_20261214.md：股东增持候选；
- docs/HOLDER_PREREG_20261215.md：冻结规则；
- docs/HOLDER_PAPER_20261215.md：20k/1M 纸面启动（12-14 仅 1 个信号，20k 买不起 1 手）；
- docs/HOLDER_PAPER_20261218.md：纸面跟踪至 12-18（20k -4.35%，1M -0.93%）；
- docs/MULTIFACTOR_20261218.md：增持 + 质量/低波/反转多因子尝试；
- docs/QUALITY_FILTER_20261218.md：增持 + ROE/净利/营收质量硬过滤（2026 转正）；
- docs/HOLDER_QUALITY_PREREG_20261221.md：v2 质量过滤预登记；
- docs/HOLDER_QUALITY_PAPER_20261221.md：v2 纸面启动（12-21）；
- docs/PREREGISTRATION_PROTOCOL.md：实验预登记门槛；
- docs/frontend-redesign.md：前端设计规范。

## 数据纪律（必须先读）

daily_bar 同时存有 v1（东财/新浪原始）与 v2（baostock 前复权），按 (symbol, trade_date)
天然重叠 736 万组。任何不写 data_version 的查询都会把同一天算两遍。

- 配置已显式固定 paths.data_version: v1；
- 所有研究/回测必须显式传 data_version；
- 动数前先跑：

    python scripts/preflight_data_integrity.py

- 当前已知：5 个配置键（ml.rank_target_col / rank_group_cols / train_universe /
  exec_min_amount、signals.filter_unbuyable）在仓库 schema 中尚不存在，会被静默忽略。
  在这些键同步前，不要把当前生产 config 当作已生效的 ranker/exec 配置。

## 常用命令

    # 预检（只读）
    python scripts/preflight_data_integrity.py

    # 回测（重量级，放到 fox-c03，不在本机跑）
    ssh fox-c03
    cd /home/xianghaoyu/ai-quant
    AIQ_CONFIG=/home/xianghaoyu/config_server.yaml PYTHONPATH=. python3 -m aiq.cli backtest --start 2025-01-01 --end 2026-11-20 --top-k 4

    # 前端
    cd frontend && pnpm install && pnpm dev

    # 测试
    python -m pytest tests -q

## 当前实验结论（摘要）

| 线 | 结果 | 状态 |
|---|---|---|
| 旧 5 日 k4 模型 | clean OOS 原始超额约 -4.58pp（t -3.15） | 淘汰 |
| 2024 vintage LGBM → 2025 OOS | 年化 +6.79% vs 基准 +21.19%，超额 -14.68pp | 淘汰（无选股 alpha） |
| 30 分钟日内 LGBM | top-k 净 alpha 全负 | 淘汰 |
| 首板/连板 | 持续负超额；T+1 开盘后负 | 淘汰 |
| 20 日 factor_blend（648 筛选） | 全区间 +10.45%，但 2024 alpha +16.2% / 2025 -1.0% / 2026 +0.8% | 仅 2024 有效，不稳 |
| 小资金打板 | 仅 T 日可成交时有溢价 | 不做主线 |
| **股东增持 ratio>=0.02%, 20 日** | 2020-2026 连续 7 年正超额；但样本为 survivor-only，退市股 0 事件 | **候选；待补退市样本/预登记** |

## 本轮清理

- 删除 research/_audit_B 的 92MB pkl 审计数据；
- 删除旧 research/、docs/archive/、dashboard/、aiq/rl/ 与旧 HANDOFF；历史仍在 git 中；
- 旧 README 保留为 docs/README_LEGACY_20261030.md；
- 活跃文件从 694 降到 369；新增 docs/HOLDER_ALPHA_20261214.md 与 experiments/holder_*.py。
- 下一步目标：活跃文件 < 200（继续收敛 scripts/ 与旧审计测试）。

## 风险提示

本仓库处于重置期，历史回测/研究结论多数带偏差；不构成投资建议。
在数据版本门、配置未知键、20 日 factor_blend 复现三项完成前，不要用任何信号下单。
