# 多因子尝试：股东增持 + 质量/低波/反转（2026-12-18）

## 0. 先修正一个单位错误

shareholder_action.ratio 是**百分数**（0.0611 = 0.0611%），不是小数分数。之前文档写 ratio>=2%，
实际代码阈值一直是 ratio>=0.02，即 **0.02%**。数值/回测未变，但标签已全部修正。

## 1. 单因子不够

在 ratio>=0.02% 的增持事件里，按 ratio 取每日 Top3、T+1 开盘买、20 日后收盘卖（扣 0.3%）：

- 2020-2025 六年为正；
- 2026 年 Top3 平均 -1.05%（20k 可买子集 -0.85%）；
- 全样本平均 +2.93%/20 日。

这确实太孱弱：单一事件因子在 2026 失效，且整体只有约 +3% 的 20 日毛超额。

## 2. 多因子打分（没有改选股宇宙，只改排序）

在 3,896 个 ratio>=0.02% 增持事件里，对每个信号日做截面 rank pct（缺失=0.5）：

- ratio：高好
- roe / net_profit_yoy / revenue_yoy：高好（fundamental，announce_date <= T 的最近值）
- vol20：低好
- ret20：低好（20 日反转）
- 等权平均得到 score；每日按 score 取 Top3，交易口径同上（T+1 开盘、20 日、0.3% 成本）。

### 结果（平均每笔扣费后收益）

| 打分 | 平均 | 2026 |
|---|---:|---:|
| ratio only | +2.93% | -1.05% |
| ratio + quality + lowvol + reversal | **+3.09%** | **+0.36%** |
| ratio + quality2 + lowvol + reversal | +3.18% | +0.26% |
| ratio + quality + lowvol | +2.94% | +0.15% |
| quality only（在增持事件内，不含 ratio） | +3.06% | +0.29% |
| ratio + lowvol + reversal | +3.03% | -0.35% |

2020-2025 各年仍全部为正；多因子把 2026 从 -1.05% 拉到 +0.36%，但只是 **从负转微正**，
无法改变“20 日约 3%、2026 几乎为零”的本质。

## 3. 判断

- 多因子确实比单 ratio 好一点点，但**没有把它变成强策略**；
- quality-only（不含 ratio）也有 +3.06%，说明增持事件里混着质量因子，不是纯事件 alpha；
- 以上是**看完全样本后的打分设计**，有数据窥探；不能直接上线；
- PB 只有 26% 覆盖（daily_valuation 缺失严重），暂未纳入；
- 下一步应该做 2020-2023 设计 / 2024-2026 验证的严格切分；在多因子验证前，pre-reg 冻结的 ratio-only 候选仍按原规则纸面。

代码：experiments/holder_multifactor_prep.py、experiments/holder_multifactor_score.py
