# D · 决策链 / 组合规则 / 模拟盘 / 回测引擎 审计

> 审计范围：`aiq/signals/{decision,aggregator,regime,risk_rules,sizing}.py`、`aiq/portfolio/rules.py`、
> `aiq/paper/{account,live}.py`、`aiq/backtest/{engine,broker,metrics,scan}.py` + 16 个相关测试
> 基线：`E:\ai-quant` @ `8b76f4f`（main，工作树干净）｜生产库：`E:\aiq-portable\data\aiq.db`（**全程只读** `mode=ro`）
> 实测脚本：`E:\ai-quant\research\_audit_D\`（00~11，可复跑）
> 本文只回答一个问题：**系统在跑，为什么不出信号；以及它算出来的收益/指标能不能信。**

---

## 0. 结论先行（三句话）

1. **不是"没信号"，是"有信号但被最后三层吃掉"。** 792 个 combine 候选（190 个周期）里，
   `已持仓不加仓` 杀掉 48.0%、`持仓数已达上限 8` 杀掉 10.5%、`趋势过滤` 杀掉 13.6%；
   每 100 个候选只剩 **13.8 个 buy 信号**，再经执行层只剩 **5.7 笔实际成交**。
   当前状态更糟：最后 6 个周期 30 个候选里 **24 个是已有持仓、6 个被 8/8 满仓挡住 → 0 买入**。
2. **满仓即锁死是代码级缺陷，不是市场原因。** `enforce_portfolio_caps` 把待卖出的仓位
   **记成占用名额**（`slots = n_hold + n_sell`，应为 `-`），而 `holdings_rebalance_sell`
   在没有新买候选时直接 `return`——两条规则互为前提，形成闭环死锁。
   生产实证：**21 个周期里同周期已有卖出、替补买入仍被判"持仓数已达上限"**（共 35 只候选）。
3. **回测数字不能信。** 30 条 `backtest_run` 里：12 条是重复运行、1 条"0 成交却 +31.15%"、
   1 条 +1021%/夏普 7.56；估值曲线含 **200 日 warmup 平盘段（占 35%）** 而直接进了年化/波动；
   更致命的是 `rebalance_threshold=0.05 ≥ bear 档 position_frac=0.03`，**熊市在回测里从不建仓**
   （已用真实引擎复现：0 笔成交）。`rebalance_every_days=0→20` 的 ±20% 结论建立在这个引擎上。

---

## 1. 模块地图

| 文件 | 行数 | 职责 | 关键函数 / 落库副作用 |
|---|---|---|---|
| `aiq/signals/decision.py` | 381 | **决策链单一来源**（实盘 + 回放共用）：regime → 动量加成 → combine → 已持仓降级 → 24h 冷却 → 弱市超跌 → 趋势过滤 → 利空硬过滤 → LLM 否决 → 空仓门 → 科创板上限 → 低宽度平滑 | `build_decision_chain()`；写 `app_state.regime` |
| `aiq/signals/aggregator.py` | 129 | ML 合并通道权（否决制：`final_score` 恒等于 ML 池内分位） | `combine()` → 返回**全市场 recs**，仅 top-K 标 `buy` |
| `aiq/signals/regime.py` | 98 | 三档市场状态（趋势±1 宽度±1 热度±1） | `detect_regime()` / `regime_params()` |
| `aiq/signals/risk_rules.py` | 435 | 持仓生命周期 + 组合约束 + 替换 + 行业配额 + 熔断 | `apply_risk_rules()` / `holdings_rebalance_sell()` / `enforce_portfolio_caps()` / `enforce_topk_industry_cap()` / `rebalance_due()` |
| `aiq/portfolio/rules.py` | 102 | **退出规则唯一实现**（实盘与回测引擎共用） | `exit_reasons()`（时间/成本/移动止盈/MA/事件/高位抛售） |
| `aiq/signals/sizing.py` | 29 | 仓位语义唯一实现（regime 覆盖 + 熊市宽度减半） | `effective_sizing()` |
| `aiq/paper/account.py` | 157 | 虚拟账户持久化（T+1 结算、峰值维护、净值曲线） | 写 `paper_account/paper_position/paper_equity/paper_trade/app_state` |
| `aiq/paper/live.py` | 70 | 推荐 → 撮合（差额买入、清仓/部分卖出） | 调 `BrokerAccount.buy/sell` |
| `aiq/backtest/engine.py` | 407 | 事件驱动回测（T 收盘决策 / T+1 开盘成交 / 每日估值 / 风控钩子） | `run_backtest()`；结果由 replay 落 `backtest_run` |
| `aiq/backtest/broker.py` | 162 | 撮合：T+1、整手、涨跌停、停牌、费用、滑点 | `BrokerAccount`（回测与模拟盘共用） |
| `aiq/backtest/metrics.py` | 48 | 收益/夏普/回撤/胜率 | `compute_metrics()` |
| `aiq/backtest/scan.py` | 73 | 参数扫描（牛/熊仓位 × 分数加权幂） | 复用 replay 管道 |

**调用链（实盘）**：`pipeline/stages/aggregate.py:43` → `build_decision_chain()`
→ `apply_risk_rules()`(73) → `holdings_rebalance_sell()`(93，受 `rebalance_due()`(92) 门控)
→ `enforce_portfolio_caps()`(97) → `enforce_topk_industry_cap()`(102) → 落 `signal`/`recommendation`
→ `pipeline/stages/paper.py` → `paper/live.execute_recommendations()`。

**调用链（回放回测）**：`pipeline/replay.build_replay_signals()` → `build_decision_chain()`
→ `backtest.engine.run_backtest()`（风控卖出由引擎钩子复调 `exit_reasons()`）。
**注意：回放路径不经过 `apply_risk_rules / holdings_rebalance_sell / enforce_portfolio_caps /
enforce_topk_industry_cap`** —— 见 P1-11。

---

## 2. 决策漏斗实测表

### 2.1 方法

`signal` 表每周期写入**全部 recs 行**（~4001 行/周期，257 个周期共 877,300 行），
`reasons` 按决策链**代码顺序**追加（`aggregate.py:130` 截断 500 字符；792 个候选行中 **0 行触顶**）。
因此对每个 combine 候选（`reasons` 含 `ML 排名前 K`）可以精确复原它被**哪一层**拦下：

- 候选总量 **792** 个，覆盖 **190** 个周期（每周期 4.17 个，分布 `1:15 2:11 3:19 4:27 5:118`）；
- 每个候选只计入其**第一个** kill 层（层序 = `decision.py` 行号顺序）；
- `action='buy'` 记为存活；`action='hold'` 且无 kill 标签记为 UNKNOWN（实测 **0 个**，归因完整）。

### 2.2 分层通过率（生产库 2026-07-31 ~ 2026-09-30）

| # | 层 | 代码位置 | 拦截数 | 占候选 | 剩余 | 每 100 个候选 |
|---|---|---|---|---|---|---|
| L1 | **combine top-K 起点** | `aggregator.py:124` | — | — | 792 | 100.0 |
| L2 | **已持仓，不加仓** | `decision.py:222-225` | **380** | **48.0%** | 412 | 52.0 |
| L3 | 卖出→买入 24h 冷却 | `decision.py:235-242` | 32 | 4.0% | 380 | 48.0 |
| L4 | 弱市极端超跌（<-25%） | `decision.py:248-259` | 51 | 6.4% | 329 | 41.6 |
| L5 | **趋势过滤（loose）** | `decision.py:82-97` | **108** | **13.6%** | 221 | 27.9 |
| L6 | 利空硬过滤 | `decision.py:292-308` | 1 | 0.1% | 220 | 27.8 |
| L7 | LLM 高确信否决 | `decision.py:325-329` | 14 | 1.8% | 206 | 26.0 |
| L8 | 择时空仓门（默认关） | `decision.py:347-355` | 0 | 0.0% | 206 | 26.0 |
| L9 | 科创板候选上限 30% | `decision.py:359-368` | 4 | 0.5% | 202 | 25.5 |
| L10 | 低宽度建仓平滑（≤3） | `decision.py:373-379` | 10 | 1.3% | 192 | 24.2 |
| L11 | **持仓数已达上限 8** | `risk_rules.py:265-273` | **83** | **10.5%** | 109 | 13.8 |
| L12 | 单行业市值占比 25% | `risk_rules.py:284-294` | 0 | 0.0% | 109 | 13.8 |
| L13 | 行业 TOP-K 配额（≤2） | `risk_rules.py:340-346` | 0 | 0.0% | 109 | 13.8 |
| — | **存活 = buy 信号** | — | — | — | **109** | **13.8** |
| L14 | 执行层（时段门/无报价/目标已达/涨停） | `paper/live.py` + `stages/paper.py:51` | 105 | — | **89 笔成交** | **5.7** |

> 交叉核对：`signal` 表 buy=219（含 2026-07-31 系统冷启动的 32 只建仓），`recommendation` buy=214，
> `paper_trade` 买 89 笔 → **buy 信号→实际成交 41.6%**。其中 **36/214 条 buy 推荐发生在
> 09:15-15:05 之外**（`stages/paper.py:51` 时段门直接 return），结构性不可成交。

### 2.3 归因结论：主要杀伤点只有三个，且两个是 bug

| 杀伤点 | 占比 | 是否合理 | 判定 |
|---|---|---|---|
| L2 已持仓不加仓 | 48.0% | **设计合理、执行错误** | 「不加仓」本身正确，但它与 L11、`holdings_rebalance_sell` 的 `if not new_buys: return` 共同构成死锁（P0-2） |
| L11 持仓数已达上限 | 10.5% | **判定错误** | 名额把待卖出仓位算成占用（P0-1）；21 个周期同周期有卖出仍拒买 |
| L5 趋势过滤 | 13.6% | **部分合理** | 但通过率语义错（下面 2.5），过滤在"全部不及格"时被自动关闭（P1-2） |
| 其余 9 层合计 | 10.1% | 合理 | 利空/LLM/科创/低宽度都是偶发触发，属正常风控 |

**时间序列退化（死锁在加深）**：

| 窗口 | 候选 | 其中已持仓 | 买入 | 候选→buy |
|---|---|---|---|---|
| 前半段（2026-08） | 350 | 40.7% | 73 | 20.9% |
| 后半段（2026-09） | 442 | **52.5%** | 36 | 8.1% |
| 最后 6 个周期（09-29~09-30） | 30 | **80.0%（24/30）** | **0** | **0%** |

最后 6 个周期的完整形态（每周期都一样）：

```
combine top5 → 3 只主板/创业板/科创板各板块第 1 名（final=1.0）
            → 其中 4 只=已持仓 → 降级
            → 剩 1 只新标的 → "持仓数已达上限 8" → 降级
            → buy=0 → holdings_rebalance_sell 因 "无新买候选" 直接 return
            → 卖出=0 → 持仓仍是 8 只 → 下一周期完全重复
```

`paper_position` 8 只、`available_qty=qty`、`buy_date` 全在 2026-09-11~09-29（持有 1~14 交易日）
——账户确实是"满仓 + 全部低分持仓占位"，与 ADDENDUM §10.1 的描述完全一致，且**修复后依然复发**。

### 2.4 归属未知的 17 个周期

`cycle_log` 296 条中 **40 条无 signal 行**，其中 **17 条 status='ok'**（如
`2026-07-31T19:35 n_recs=5`、`2026-08-26T03:05 n_recs=8`）——周期自称成功、`n_recs>0`，
但 `signal` 表无对应行。属可观测性漏洞（无法事后归因），非决策链缺陷。

### 2.5 日志交叉验证（发现打点本身有错）

生产日志（`E:\aiq-portable\data\logs\aiq.log`，267,490 行，UTF-8）按 cycle_id 拆 live / replay：

| 打点 | live（243 周期） | replay | 问题 |
|---|---|---|---|
| `combine: ml_scores=4001 -> recs=4001` | 116 次 | — | **打点错**：打印的是 `len(recs)`=全市场行数，不是 top-K。日志读起来像"combine 没削任何东西"，实际只有 5 个 buy（P1-9） |
| `趋势过滤(mode=loose): 候选 N -> 通过 M` | 41 次，109→55（50.5%） | **0 次** | 回放里趋势过滤一次都没生效 |
| `趋势过滤跳过（通过率 0%）` | **133 次（76%）** | 4,358 次 | 通过率是**候选池**（≤5 只）通过率，不是"全市场"（P1-2） |
| `利空硬过滤: 拦截 N` | **0 次** | 0 | 该层在生产里从未生效（仅 1 只候选命中过文案） |
| `regime` | neutral 224 / bull 13 / bear 6；pf 0.05/0.08/0.03 | trend/breadth 同源 | breadth 中位 0.51，<0.50 达 119/243（49%）→ 低宽度平滑常年半开 |

---

## 3. 缺陷清单

### P0（直接导致"不出信号"或"结果不可信"）

#### P0-1 `enforce_portfolio_caps` 名额记账方向错——满仓后替补买入被永久拒绝
- **file:line** `aiq/signals/risk_rules.py:256-257`、`:265`
  ```python
  n_sell = sum(1 for r in recs if r["action"] == "sell")
  slots  = n_hold + n_sell          # ← 待卖出仓位被记成"占用名额"
  ...
  if max_pos > 0 and slots >= max_pos:   # 本批卖出释放的名额永远用不上
  ```
  上方注释（`:254-255`）写的是"本批卖出释放的名额可被新买占用"，**代码语义与注释相反**。
- **现象**：只要 `n_hold + n_sell >= max_pos`，本批所有买入一律降级 `hold`。
  满仓 8 只 + 卖出 1 只 → `9 >= 8` → 0 买入；卖出 8 只 → `16 >= 8` → 0 买入。
- **影响**：换仓链路"卖 → 买"永远断在买入腿。账户一旦到 8 只，只有等某个持仓被风控
  独立卖掉、且**下一个周期**才会出现名额（`n_hold=7,n_sell=0`）。
- **证据**：
  - 复现（`research/_audit_D/09_repro_defects.py`）：`n_hold=8,n_sell=1` 期望放行 1 只，实际 **0 只**；
    `n_hold=7,n_sell=1` 期望 2 只，实际 **0 只**；`n_hold=5,n_sell=3` 期望 5 只，实际 **0 只**。
  - 生产库：**62 个周期**出现"持仓数已达上限"拦截，其中 **21 个周期同周期存在卖出**、
    共 **35 只候选**在被释放名额的同周期内仍被拒（例 `515_96dd827b`：4 笔卖出、1 只候选、0 买入）。
- **修复**：`slots = n_hold - n_sell`（并保证 `slots = max(0, ...)`）；或直接改用
  `portfolio/rules.free_slots(n_hold, n_sell, max_pos)`（该函数已存在且**语义正确**，
  `aiq/portfolio/rules.py:98-102`，生产零调用——又一个"写好了没接线"）。

#### P0-2 满仓死锁：`holdings_rebalance_sell` 的前置条件与 P0-1 互锁
- **file:line** `aiq/signals/risk_rules.py:187-189`
  ```python
  new_buys = [r for r in recs if r["action"] == "buy"]
  if not new_buys:
      return recs          # 无新买候选 → 不主动卖（防空仓漂移）
  ```
- **现象**：满仓时 L2 把 top-5 全部降级（因为 top-5 就是现有持仓）→ `new_buys=0`
  → 不做任何替换卖出 → 持仓不变 → 下周期 top-5 仍是它们。**闭环。**
- **影响**：唯一的逃逸通道只剩四条硬风控，而它们在生产里几乎全哑：
  `时间止损 0 次`、`移动止盈 0 次`、`成本止损 3 次(2 周期)`、`MA 止损 22 次(16 周期)`、
  `事件止损(强利空) 5 次(5 周期)`——**257 个周期累计仅 ~30 次退出**，
  而设计意图是每 20 交易日周转 8 只（应约 100 次）。
- **证据**：`signal` 表 `持仓替换` 文案仅 70 行/21 周期；末 6 周期买入 0。
- **修复**：把"不主动卖"改成"无新买候选时按 ML 原始分做最低分淘汰"
  （`max_drop` 限定每次 1-2 只，避免一次性清仓）；或允许 `holdings_rebalance_sell`
  在 `top_k` 之外比较持仓分与全市场高分位阈值。
  **注意**：修 P0-1 不会自动解开 P0-2（此时 `new_buys` 仍为 0），两条必须一起修。

#### P0-3 回测引擎 `rebalance_threshold` 死区——熊市永不建仓
- **file:line** `aiq/backtest/engine.py:286`、`:326-328`
  ```python
  threshold_v = rebalance_threshold * total        # 默认 0.05
  diff_val = total * min(w, max_position) - cur_val
  if abs(diff_val) < threshold_v: continue         # w=0.03 → 0.03*total < 0.05*total → 永不买入
  ```
- **现象**：凡 `position_frac < rebalance_threshold`，买入指令恒被吞掉。
  配置里 bear 档 `position_frac=0.03`、熊市+宽度减半 `0.015`，**都低于 0.05**。
  neutral 档 `0.05` 与阈值**恰好相等**，仅靠 `abs(x) < x` 为 False 才成交（浮点走钢丝）。
- **影响**：① 回测中熊市/低宽度期只能持币，**bear 参数组（0.03/0.05）根本没有被测过**；
  ② `scan.py` 的 `bear_pfs=(0.03, 0.05)` 扫描维度实际是常数，`bull_pf × bear_pf` 网格结果失真；
  ③ `rebalance_every_days=0→20`（"每日 -19.7% vs 20 日 +11.3%"）的对照窗口若含熊市段，
     该段两侧都是空仓，结论被稀释。
- **证据**（`research/_audit_D/11_engine_deadband.py`，真实引擎）：
  `pf=0.08 → 2 笔买入`；`pf=0.05 → 2 笔`；**`pf=0.03 → 0 笔`**；`pf=0.015 → 0 笔`；
  `pf=0.03, threshold=0.01 → 2 笔`。
- **修复**：阈值改为相对**目标与当前差额的最小交易单位**判断
  （如 `abs(diff_val) < max(threshold_v, 1 手市值)`），或在 `_pos_frac is not None` 路径
  直接跳过 `rebalance_threshold`（该路径本身就是"按信号满额建仓"语义）。

#### P0-4 行业分散"补位"复活已被风控否决的候选（绕过整条决策链）
- **file:line** `aiq/signals/risk_rules.py:327-339`（补位 `r["action"] = "buy"`），
  调用点 `aiq/pipeline/stages/aggregate.py:102`（在 `enforce_portfolio_caps`:97 **之后**）。
- **现象**：补位只检查"行业配额未满"，不检查 `max_positions`、不检查该候选是否已被
  上游任何一层 kill。而 `combine` 之后所有过滤层都只在**当时** `action=="buy"` 的行上生效，
  被 kill 后 `action` 变 `hold`，补位就把它原样捞回来。
- **影响**：① 组合可以突破 `max_positions`（复现：`n_hold=6 → 11 只`，上限 8）；
  ② 24h 冷却、趋势过滤、弱市超跌、LLM 高确信否决、低宽度平滑**全部可被绕过**。
- **证据**（生产库 25 条 `行业分散补位` 行，**23 条在补位前已被上游 kill**）：
  | 周期 | 标的 | 补位前已被哪层 kill | 备注 |
  |---|---|---|---|
  | `00525_0d2547af` | 600363 | 弱市极端超跌 -31% | 同时带 `新闻(-0.42)`、`裁定:sell/0.9 …立案调查` |
  | `10140_8ba479f7` | 001896 / 301590 / 600927 | 趋势过滤（3 只全拦） | 3 只全部复活 |
  | `00511_970e0b29` | 300274 | **低宽度建仓平滑（仅保留前 3 只）** | 平滑上限 3 被绕过至 5 |
  | `00516_11df5aad` | 688339 | **24h 内卖出过，买入冷却** | 冷却被绕过 |
  | `10506_23af6bf2` | 000060/000530/000612 | 已持仓，不加仓 | 反向变相加仓 |
  | `33020_0f683000` | 002064/300979/000729 | 趋势过滤 | — |
- **修复**：给 rec 增加不可逆 `blocked` 标记（`r["blocked"]=True` + 保留 reason），
  补位候选必须 `not blocked`；`enforce_topk_industry_cap` 补位后必须再跑
  `enforce_portfolio_caps`（顺序应为 caps → ind，且 ind 补位 → 再过 caps）。

---

### P1（严重失真 / 语义错误）

#### P1-1 `board_pool_normalize` 分池归一化：强制每板块 1 席 + 池大小随持仓数漂移
- **file:line** `aiq/signals/aggregator.py:61-66`（按板块递归）、`:67-81`（池内 average-rank / len(pool)）
- **机制**：`pool = set(ranked[:top_k]) | holdings`，`norm = (below + (eq+1)/2) / len(pool)`。
  每个板块的**第 1 名恒为 1.0000**；第 k 名 = `(pool-k)/pool`，而
  `pool = 5 ∪ {该板块持仓}` —— **板块内持仓越多，第 2/3 名的归一化分越高**。
- **影响**：
  1. 强制代表：3 个板块的第 1 名恒占 top-5 的 3 席（60%），与"全市场择优"无关；
  2. 池越小的板块不吃亏（611 只的 688 与 3000 只的 main 同权 1.0），**与"防止板块垄断"的初衷反向**；
  3. 正反馈：已被重仓的板块更容易再送人进来 —— 与"分散"目标相反。
- **证据**（生产库 2026-09-30 11:05 周期，`research/_audit_D/03_structure.py`）：
  | 板块 | 全市场只数 | 当前持仓 | pool | 板块第 2 名 | raw | 归一化 | 结果 |
  |---|---|---|---|---|---|---|---|
  | main | 2380 | 1（且是第 1 名） | 5 | 000089 | **0.998667** | 0.8000 | **落选** |
  | 688 | 546 | 3 | 6 | 688249 | 0.986170 | 0.8333 | 入选 |
  | 300 | 1075 | 4 | 9 | 300413 | 0.999500 | 0.8889 | 入选 |

  → **raw 0.9987 的主板第 2 名被 raw 0.9862 的科创板第 2 名挤掉**，差距完全来自池大小。
  合成复现（`09_repro_defects.py` B）：同一只 600001，在 main 有 0 只持仓时落选、有 3 只持仓时入选。
  `final_score` 在 792 个候选里只有 **19 个唯一取值**（0.2/0.4/0.6/0.8/0.8333/0.875/1.0…），
  即"分位"已被量化成 5~9 档。
- **修复**：短期 `signals.board_pool_normalize: false`（全市场单池）做 A/B；
  中期见 §6——双轨拆分后每轨内部单池，天然不需要分池归一化。

#### P1-2 趋势过滤的"全市场通过率"实为"候选池通过率"——过滤器在最该拦时自动关闭
- **file:line** `aiq/signals/decision.py:67-81`
  ```python
  for _s, _b in bars_map.items():      # bars_map 只含本批 buy 候选（≤ top_k=5 只）
      ...
  if (regime or "") == "bear" or pass_rate < pass_rate_threshold:   # 0.15
      return recs                     # 跳过过滤 → 全部放行
  ```
  调用方 `:268` 只传入 `{r["symbol"] for r in _buys}`，所以 `trend_n ≤ 5`。
- **影响**：top_k=5 时 `1/5=20% > 15%`，因此"跳过"**恰好等价于"全部候选都不及格"**：
  唯一跌破 MA20 的候选会被买入；5 只全跌破 → 5 只全买。**越弱越不拦。**
  日志侧 docstring 与 `全市场通过率` 文案都是错的。
- **证据**：复现 `09_repro_defects.py` C：
  1 只候选跌破 → **放行 1/1**；5 只全跌破 → **放行 5/5**；5 只中 1 只站上 → 放行 1/5。
  生产 live 日志：跳过 133 次 / 应用 41 次（76% 的决策周期被跳过），且 41 次里 109→55（50.5%）。
  测试 `tests/test_regime_controls.py:252` **把这个行为写成了断言**（"防死锁"），需要同步改。
- **修复**：通过率改用可得的全市场代理（`features` 全池 close/MA20 或 `breadth`），
  或把阈值改成"候选池全灭时按分数保留前 1 只"的显式规则，别用同一个开关。

#### P1-3 引擎满仓 + 全候选更新时清仓（卖出腿无"不卖低分"保护）
- **file:line** `aiq/backtest/engine.py:259-271`（满仓裁剪 + `target = {s:w for s,w in target.items() if s in broker.positions}`）
  → `:287-301`（`_sell_candidates = 持仓 ∉ target` 全部卖出；`_new_buys` 被裁空后
  "不卖高买低"过滤器 `:296-301` 自动失效）
- **影响**：满仓且 top-K 全部为新标的时，`target` 被裁成空集 → **当日全部清仓、一笔不买**；
  下个周期再全量重建。费用/换手被大幅虚增，`rebalance_every=20` 下一年触发约 13 次。
- **修复**：裁剪前先算卖出集合，按"卖腾出的名额"补回新候选（与实盘 `free_slots` 同构）；
  `_new_buys` 为空时不得让 `不卖高买低` 过滤器退化为真空。

#### P1-4 引擎在开盘决策时用当日**收盘**总资产定仓位（前视）
- **file:line** `aiq/backtest/engine.py:284-286`
  ```python
  closes = _closes_by_date(broker.positions, bars_lookup, exec_date)   # exec_date 的收盘价
  total  = broker.total_asset(closes)
  ```
  `exec_date` 当日的 `close` 在开盘时刻不可知。仓位权重 `w` 因此含未来信息。
- **影响**：温和但系统性的前视（尤其对当日大涨/大跌的持仓）；也会让"当日先卖后买"的现金约束失真。
- **修复**：`total` 用**上一交易日收盘**估值（`trade_dates[i-1]` 的 closes），或直接用 `broker.cash + Σ qty×open`。

#### P1-5 净值曲线含 200 日 warmup 平盘段，直接进了年化/波动/夏普
- **file:line** `aiq/pipeline/bt_data.py:32`（`warmup_start = start - 200 天`）+
  `aiq/backtest/engine.py:203-207,349`（`trade_dates` 取全部 bar 日期，逐日 append 净值）+
  `aiq/backtest/metrics.py:25-29`（按 `len(equity)` 年化）
- **证据**：全部 `feature_version='replay'` 的 run 都是 **380 点曲线、前 133 点为平盘（35%）**；
  同时 `backtest_run.start/end` 与曲线窗口不一致（如 `bt_20260807_191238` 标 2026-08-01~08-07，
  曲线实际 2026-01-13~2026-08-07，138 点）。
  剔除平盘段后（`research/_audit_D/06_warmup_bias.py`）：

  | run | 年化(现行) | 年化(剔除平盘) | 夏普(现行) | 夏普(剔除) |
  |---|---|---|---|---|
  | bt_20260809_105718 | -1.45% | -2.22% | -0.13 | -0.13 |
  | bt_20260809_123230 | -24.36% | -34.96% | -0.93 | -1.04 |
  | bt_20260809_003958 | -10.55% | -15.79% | -0.39 | -0.45 |
  | bt_20260810_141010 | 11.51% | 18.28% | 0.40 | 0.55 |
- **影响**：年化收益被系统性低估 ~1.4 倍、波动被低估 ~0.6 倍；**任何 run 之间、参数之间的比较都不可靠**。
- **修复**：`run_backtest` 增加 `trade_start` 参数，曲线/指标只在 `[start, end]` 内记录；
  `backtest_run.start/end` 写曲线真实首末日；对存量 30 条记录标注"不可比"。

#### P1-6 夏普口径：用 CAGR 而非算术均值；252 硬编码；回撤"日期"是索引
- **file:line** `aiq/backtest/metrics.py:25-29`
  `sharpe = (annual_return - rf) / annual_vol`，其中 `annual_return` 是几何 CAGR。
  标准口径应为 `mean(rets - rf_daily)/std(rets)*sqrt(252)`。
- **证据**（同一批曲线，active 段）：

  | run | 夏普(CAGR 口径) | 夏普(算术口径) | 偏差 |
  |---|---|---|---|
  | bt_20260810_141010 | 0.55 | 0.64 | +18% |
  | bt_20260809_105718 | **-0.13** | **+0.03** | **符号翻转** |
  | bt_20260809_123230 | -1.04 | -1.10 | -5% |
- 另：`max_drawdown_date` 返回的是**数组下标**（`:34`），不是日期，写进 `metrics_json` 后无法解读
  （如最后一 run 的 `"max_drawdown_date": 134`）；
  `annual_return` 在窗口 <1 月时爆炸（`test_metrics.py` 用 4 天数据断言 `1.02**(252/4)-1` 锁定了这个行为）。
- **影响**：`backtest_run` 里"夏普 <0 所以策略不行"的结论可能反过来。
- **修复**：改用算术日收益均值；`rf` 折算日频；`max_drawdown_date` 存日期字符串；
  窗口 < 60 交易日时不出年化/夏普（返回 `None` 并在 `status` 标记）。

#### P1-7 模拟盘现金与 `paper_trade` 不勾稽：+200,004.00 元账外调整
- **file:line** `aiq/paper/account.py`（账户全量重写 `_persist_positions`，无对账）
- **证据**：按 `paper_trade` 复算现金 =

  `1,000,000 − Σ买入额 4,534,070.60 + Σ卖出额 3,908,575.72 − Σ费用 4,163.65 = 370,341.47`
  库内实际 `cash = 570,345.47` → **差额 = +200,004.00**，恰好等于 ADDENDUM §11.1
  "手动减仓回笼 200,004 元"。该笔减仓未写 `paper_trade`、`realized_pnl` 未计入
  （`paper_position.realized_pnl` 全为 0，`paper_trade` 已实现合计 -35,349.43）。
- **影响**：① 净值曲线含一笔账外注资/回笼，任何"从成交重算净值"的校验都会失败；
  ② 已实现盈亏被低估 4 笔卖出的真实损益；③ 面板"浮动盈亏"与"已实现"无法相加对账。
- **修复**：任何持仓变更必须走 `broker.sell()` + `record_trade()`；补一条
  `paper_trade(cycle_id='manual_reduce_20260826')` 冲正 + `paper_account` 备注；
  增加周期级对账断言（`cash == 复算值`，超差 0.01 元告警）。

#### P1-8 `paper_equity` 是盘中快照序列，直接喂 metrics 会把 1 天当 9 天
- **file:line** `aiq/paper/account.py:145-148`（`INSERT OR REPLACE ... VALUES(ts,...)`，`ts` 为完整时间戳）
- **证据**：214 行 / **35 个交易日**（每天 9 行，30 分钟一周期）。当日行内
  `cash+mv == total_asset` 全部成立（0 行异常），但按"等间隔净值序列"理解会把 214 点当 214 天。
- **影响**：任何用 `paper_equity` 算年化/夏普/回撤的地方，频次错 9 倍；
  `circuit_breaker_drawdown` 用 `WHERE ts < today` 才侥幸没被盘中行污染。
- **修复**：`paper_equity` 主键改 `(ts_date)`，日内只更新不追加；另设 `paper_equity_intraday` 表。

#### P1-9 `combine` 漏斗打点打印全市场行数，可观测性失效
- **file:line** `aiq/signals/decision.py:216-218`
  `logger.info("combine: ml_scores=%d -> recs=%d (top_k=%d)", len(ml_scores_adj), len(recs), ...)`
  `combine()` 返回**全市场 recs**，所以日志恒为 `4001 -> 4001`。
- **影响**：ADDENDUM §10.3 为"防黑盒复发"加的打点，实际让排查者误判"combine 没做筛选"。
  应打印 `sum(action=='buy')`。
- **修复**：`n_buy = sum(1 for r in recs if r["action"]=="buy")` 一起打；顺带打
  `board_pool_normalize` 开关与三板块代表名单。

#### P1-10 换仓参数双键漂移：实盘读 `signals.*`，回测读 `backtest.*`
- **file:line** 实盘 `aiq/pipeline/stages/aggregate.py:89-96`
  （`signals.rebalance_every_days` → 缺省回落 `ml.label_h`；`signals.max_drop`）；
  回测 `aiq/backtest/engine.py:198-202`（`backtest.rebalance_every`、`backtest.max_drop`）。
  **`config.yaml` 只定义了 `signals.*` 两个键**，`backtest.rebalance_every` 不存在
  → 回测完全忽略实盘配置，靠 `label_h=20` 巧合对齐。
- **影响**：把 `rebalance_every_days` 从 0 改成 10 做实验时，**回测结果不变**，A/B 结论无效。
- **修复**：统一为一个键（建议 `signals.rebalance_every_days` / `signals.max_drop`），
  引擎侧 `_bt.get("rebalance_every") or cfg["signals"].get("rebalance_every_days")`。

#### P1-11 walk-forward 回放缺两层实盘约束（回测组合 ≠ 实盘组合）
- `build_replay_signals()`（`aiq/pipeline/replay.py:165-181`）只调 `build_decision_chain`，
  **不调** `enforce_portfolio_caps` / `enforce_topk_industry_cap` / `holdings_rebalance_sell`。
- 后果：① 回测没有"每行业 ≤2 只"的硬配额（实盘有）→ 回测可以 5 只全压一个行业；
  ② 行业 25% 市值上限在回测中不存在；
  ③ 回测的卖出只有"不在 top-K"与风控钩子，**没有实盘的 `rebalance_due` 20 日门**（引擎用 `label_h` 巧合对齐）。
- **影响**："walk-forward 回放与实盘同源"这个前提**只对决策链前半段成立**，组合构造不同源。
- **修复**：把两个 caps 函数下沉进 `build_decision_chain`（或作为可选 `caps_hook`），
  回放侧同步调用；否则回测收益不可用于实盘参数决策。

#### P1-12 时间止损 30 交易日 → 规则空转（与 `label_h=20` 及实际持有期都不匹配）
- **file:line** `aiq/portfolio/rules.py:39-40`；配置 `risk_rules.time_stop_days: 30`
  （注释写"与 label_h=20 匹配的持有期风控"，**30 ≠ 20**）。
- **证据**：`signal` 表 `强制复核` 文案 **0 行**（257 周期从未触发）；
  当前 8 只持仓的持有交易日为 1~14 天，按 20 日周期周转根本到不了 30。
- **修复**：`time_stop_days = label_h`（20）或 `label_h + 5`；并在测试中断言
  "持有 label_h 个交易日后必然复核"。

#### P1-13 `ma_stop` 的均线方向条件使下跌趋势中止损永不触发
- **file:line** `aiq/portfolio/rules.py:64-67`
  ```python
  and close < ma20 and ma20 >= ma20_prev * 0.995
  ```
  只有均线**走平或向上**（≥ 前值 99.5%）时才认跌破。持续下跌中 `ma20 < ma20_prev` 恒成立
  → **条件恒假 → 均线止损在最该起作用时完全失效**（这正是"下跌不止损"的经典缺陷）。
- **证据**：`跌破 MA` 文案仅 22 行 / 16 周期（257 周期）；而同期 `跌破成本` 3 行、
  `峰值回撤` **0 行**。
- **设计意图是"防均线下行时被反复假信号洗出"**，但代价是放弃趋势止损。
- **修复**：拆成两条独立规则——`close < ma20` 且 `ma20` 斜率 > -0.5%/日 → 洗出；
  `close < ma20` 且斜率 ≤ -0.5%/日 → 交给成本止损/移动止盈（并把 `stop_loss_pct` 收紧）。
  否则就在文档里明确"MA 止损不是趋势止损"。

#### P1-14 仓位按**初始资金常量**算，不随净值复合 / 不随亏损收缩
- **file:line** `aiq/pipeline/stages/aggregate.py:135,158`
  `paper_capital = cfg["paper"]["initial_capital"]`（恒 1,000,000）；
  `tq = round_buy_qty(sym, paper_capital * frac / price)`。
- 回测引擎用 `total = broker.total_asset(...)`（当前总资产）→ **实盘与回测的仓位基期不同源**。
- **影响**：账户跌到 968k 时实际单只权重已是 5.16%；若跌到 600k 会变成 8.3%，
  越亏越重仓（与风险平价相反）。也与 `max_frac`/"熊市缩仓"的设计语义冲突。
- **修复**：改用 `total_asset`（`paper.broker.cash + market_value(px)`），与引擎一致；
  `max_frac` 一并按总资产解释。

---

### P2（数据质量 / 边角语义）

| # | 问题 | 位置 | 证据 / 影响 |
|---|---|---|---|
| P2-1 | 卖出无整手约束：熔断减半对 100 股持仓发 50 股卖单（A 股不允许零股部分卖出） | `broker.py:63-67` + `paper/live.py:60` + `stages/paper.py:89` | `test_circuit_breaker.py:125` 断言 `target_qty=50`。真实市场会拒单，模拟盘却能成交 |
| P2-2 | 停牌持仓按 `avg_cost` 估值（净值冻结在成本价） | `engine.py:158-159`（`prices.get(s, p.avg_cost)`） | 长期停牌股会使回测净值丢失真实浮亏 |
| P2-3 | `suspended` 标记形同虚设 | `daily_bar` | 7,678,290 行中仅 **27 行** `suspended=1`；停牌实际靠"缺行"隐式表达 |
| P2-4 | `daily_bar` 价格非有效 tick | `daily_bar` | 2021-2025 年 **45%~73%** 的个股行 `close` 为 3 位小数（如 `000691@2023-01-04 close=3.974`，`300376@2024-09-27 open=2.55740186`），2020/2026 年为 0%；疑为混合复权/合成价，直接影响回测成交价与涨跌停推导 |
| P2-5 | `raw_score` 饱和，top-K 边界近乎随机 | `signal`，源于模型输出 | 2026-09-30 周期：4001 只中 **36 只 ≥0.990、19 只 ≥0.995**；第 1−第 5 名差 **0.0011**。选 5 只等于在 19 只统计等价的名字里挑 5 只 |
| P2-6 | `combine` 并列分靠 dict 插入序稳定排序 | `aggregator.py:122` | 插入序 = `board_map` 板块首次出现序 = 特征帧行序。3 板块时影响有限（3 个 1.0 都进得去），但特征帧一旦重排就会改写 top-5，不可复现 |
| P2-7 | 池外 `final_score=0.5` 与池内低名次倒挂 | `aggregator.py:75` | 池内第 4/5 名得 0.2/0.4，**低于池外统一 0.5**。任何"按 final_score 排序取下一名"的逻辑（如 P0-4 补位）都在拿池外随机股与池内末位比较 |
| P2-8 | `risk_rules.enabled=false` 时同时失去 `max_positions` | `engine.py:131` | `_max_positions = ... if rr_enabled else 0`（0=不限）→ 关风控=关持仓上限。语义耦合 |
| P2-9 | `enforce_portfolio_caps` 行业占比的 `nominal` 与真实下单价脱钩 | `risk_rules.py:252` | `nominal = min(max(0.05, max_ind/3), 0.2)`=0.0833，而实际单只 5% → 行业占比估算系统性偏高 67% |
| P2-10 | 30 条 `backtest_run` 混了 3 代引擎 / 3 类 feature_version | `backtest_run` | `bt`(老引擎)/`replay`/`train` 三种；12 条为重复运行（metrics 完全一致）；`bt_20260811_081224` metrics 写 `n_trades=268` 但 `backtest_trade` 0 行、曲线空；`bt_20260803_230837` metrics 含 `NaN` |
| P2-11 | `scan.py` 的 `weight_powers` 维度对 replay dict 路径无效 | `scan.py:49,55` | dict 路径忽略 `weight_power`（引擎只在 list 路径读 `_bt["weight_power"]`），扫描网格有 1/3 维度是空转 |

---

## 4. 结构性设计问题

### 4.1 资金效率：设计上只用 40%，实际 41.1%

| 量 | 值 | 来源 |
|---|---|---|
| `max_positions` × `position_frac` | 8 × 5% = **40%** | `config.yaml:100,178` |
| `top_k_recommend` × `position_frac` | 5 × 5% = **25%** | `config.yaml:123` |
| 实际持仓占比 | **41.1%**（398,043.95 / 968,389.42） | `paper_account` |
| 实际现金占比 | **58.9%** | 570,345.47 |

- 每周期最多只发 `top_k=5` 个 buy，而 `max_positions=8` —— **`max_positions` 永远填不满**，
  除非多周期累积（生产上靠 8-25/8-26 的畸形持仓凑到 8 只）。
- 结果：一个"每周期选 5 只"的策略，把 60% 资金永久闲置；净值的波动与收益被稀释 ~2.4 倍。
  **任何"回测 +11% / 实盘 -3%"的对比，首先要把仓位差（25% vs 41%）折算掉。**

### 4.2 换仓频率：`rebalance_every_days=0→20` + 满仓死锁 = 完全静止

- 设计：20 交易日周转一次（与 `label_h=20` 对齐）→ 年度周转约 12.6 轮。
- 实际：257 个周期（约 43 交易日）内 `持仓替换` 仅 70 行/21 周期，`信号触发退出` 约 30 次。
- 根因链：`top_k=5` 恒定 → 满仓时 top-5 与持仓高度重合（48% 直接命中"已持仓"）
  → `new_buys=0` → P0-2 死锁 → 20 日门形同虚设（因为根本走不到替换那一步）。
- **`rebalance_every_days=20` 这个"唯一两窗口均为正"的结论，在 P0-1/P0-2/P0-3/P1-3 修好之前不可用于实盘决策。**

### 4.3 持仓数：`top_k(5)` vs `max_positions(8)` 的语义冲突

- `combine` 的 `top_k_recommend` 同时被用作：① 买入名额；② `_normalize_pool` 的池大小；
  ③ 行业配额的 `top_k`；④ `holdings_rebalance_sell` 的 `top_k`；⑤ replay 的引擎 `top_k`。
- 一个参数承担 5 个语义（名额 / 归一化窗口 / 配额基数 / 替换基准 / 回测目标数），
  所以"改 top_k"会同时改变评分口径与组合口径——**没有任何单参数实验能干净地做**。
- 建议拆成三个：`selection_pool_n`（归一化池）、`n_buy_per_cycle`（买几只）、
  `max_positions`（持仓上限，应 ≥ `n_buy` 的整数倍关系明确化）。

### 4.4 分池归一化：双轨拆分后应当删除

- 现行为：每板块强制送 1 个代表，且"池大小 = 5 ∪ 该板块持仓"带来正反馈。
- 双轨拆分后，科创板轨与主板轨各自是**独立选股池 + 独立资金 + 独立持仓**，
  归一化自然发生在每轨内部 → `board_pool_normalize` 的"防板块垄断"目标已被架构满足，
  保留只会**再次引入**"轨内再分池"的二级扭曲。
- 短期（未拆分前）：`board_pool_normalize: false` + 显式 `max_star_frac` 控制科创板暴露，
  这是语义更清晰的做法（一个显式配额 vs 一个隐式名额）。

### 4.5 结构性重构建议（按投入产出排序）

1. **解死锁（1 天）**：P0-1 `slots = n_hold - n_sell` + P0-2 允许"无新买也淘汰最低分"
   （`max_drop=1` 起）。验收：满仓 8 只 + 1 只卖出 → 下周期必有 1 只替补买入。
2. **合并组合约束单点（1 天）**：`enforce_portfolio_caps` 与 `enforce_topk_industry_cap`
   合并成一个"名额 + 行业 + 板块"三重约束函数，**一次性**判定，禁止任何后置补位改
   `action`；被 kill 的候选打 `blocked` 不可逆标记。
3. **参数解耦（1 天）**：§4.3 的三个参数 + P1-10 双键归一。
4. **资金效率（半天，需回测验证）**：`position_frac 0.05→0.0625` 或 `top_k 5→8`，
   先修 P0-3/P1-3/P1-5 再跑参数。
5. **双轨拆分**（§6，1~2 周）。

---

## 5. 回测保真度核对表

| 项 | 配置/实现 | 核对结果 | 证据 |
|---|---|---|---|
| T+1 成交 | `fill_on: next_open`；`signal_of_exec` 映射到下一交易日 | ✅ 正确 | `test_backtest_engine.py` 3 例 + 引擎 `:203-206` |
| 末日信号不成交 | `trade_dates[:-1]` | ✅ 正确 | `test_last_day_signal_not_executed` |
| T+1 可卖 | `broker.next_day()` 在**收盘**调用 | ✅ 正确 | `engine.py:387` |
| 一字涨停拒买（含容差 1e-3 / 0.999） | `broker.py:87`、`engine.py:322` | ✅ 正确 | `test_broker.py` |
| 一字跌停拒卖 | `broker.py:130`、`engine.py:307` | ✅ 正确 | `test_broker.py` |
| 停牌 | 缺 bar 视为停牌 | ⚠️ 部分 | `suspended` 字段全库仅 27 行；缺行路径正确但估值按 `avg_cost`（P2-2） |
| 科创板 200 股起 / 1 股递增 | `round_buy_qty` `max(200,int(qty))` | ✅ 正确 | `broker.py:53-60` + `constants.lot_size/increment` |
| 主板整手 100 | `int(qty//100)*100` | ✅ 买入正确 | — |
| 卖出整手 | 无约束 | ❌ 缺陷 | 熔断 50 股零股（P2-1） |
| 佣金/最低 5 元 | `max(amount*0.00025, 5)` | ✅ 正确 | `broker.py:77-82` |
| 印花税（仅卖）/过户费 | `0.0005` / `0.00001` | ✅ 正确 | 同上 |
| 滑点 | 买 +0.1% / 卖 −0.1%，且被涨跌停夹住 | ✅ 正确 | `broker.py:92-94,136-138` |
| 涨跌停价来源 | `daily_bar.limit_up/down`（由昨收×板块幅度推导） | ✅ 机制正确 | `data/incremental._normalize_bars` + `test_limit_price_derivation` |
| 价格数据本身 | `daily_bar` | ❌ 可疑 | 2021-2025 有 45~73% 个股行 `close` 为 3 位小数（P2-4） |
| 仓位口径 | 引擎用 `total_asset`，实盘用 `initial_capital` 常量 | ❌ 不同源 | P1-14 |
| 开盘决策用收盘估值 | `engine.py:284-285` | ❌ 前视 | P1-4 |
| 再平衡死区 | `rebalance_threshold(0.05)` vs `pf(bear 0.03)` | ❌ 熊市零成交 | P0-3（已复现） |
| 满仓清仓 | `engine.py:259-271,287-301` | ❌ 保真度事故 | P1-3 |
| 风控退出与实盘同源 | 引擎钩子复调 `exit_reasons()` | ✅ 同源 | `engine.py:373-381` vs `risk_rules.py:117-124` |
| 风控退出时点 | T 收盘触发 → T+1 开盘成交 | ✅ 正确 | `pending_sells` + `test_risk_sell_executes_next_trade_day` |
| 组合约束同源 | 回放不调 caps/行业配额 | ❌ 不同源 | P1-11 |
| 换仓参数同源 | `signals.*` vs `backtest.*` | ❌ 双键漂移 | P1-10 |
| 净值曲线口径 | 含 200 日 warmup 平盘段 | ❌ 35% 假样本 | P1-5 |
| 夏普/年化口径 | CAGR 而非算术；252 硬编码 | ❌ 偏差至 119%（可翻符号） | P1-6 |
| `backtest_run` 可信度 | 30 条 | ❌ 不可比 | 12 条重复；1 条 0 成交 +31.15%；1 条 +1021%/夏普 7.56（2024-07→2026-08，446 点，日收益 std 2.42%）；1 条曲线空；1 条 metrics 含 NaN（P2-10） |
| 实盘/回放"真同源" | — | ⚠️ **前半段同源、后半段不同源** | 见 P1-11 + 上表 |

**给出结论**：`backtest_run` 现有 30 条记录**不能用于任何参数选择**。
在 P0-3 / P1-3 / P1-4 / P1-5 / P1-6 / P1-11 修好并重跑之前，
"20 交易日换仓 +11.3%"、"每日换仓 -19.7%"、"top_k=5 优于 40 只"这三个已上线的结论
都建立在有缺陷的引擎上，需要重新验证（其中 top_k 结论还额外受 §4.1 仓位稀释影响）。

---

## 6. 面向「科创板 / 普通 A 股」双轨拆分的决策层改造建议

### 6.1 为什么必须在决策层拆（而不只是加个配额）

科创板与主板在**四个维度**上参数不可共用，现在却共用同一套：

| 维度 | 主板/创业板 | 科创板 | 现配置的问题 |
|---|---|---|---|
| 最小买入单位 | 100 股整手 | **200 股起，之后 1 股** | `round_buy_qty` 已区分 ✅，但仓位上限共用 |
| 涨跌停幅度 | 10% / 20% | **20%** | `limit_up/down` 已区分 ✅，但 `stop_loss_pct=0.08` 共用 |
| 波动率 | 基准 1.0 | **≈1.4~1.6×** | 8% 止损 = 科创板半个跌停；一天就能击穿 |
| 一字板/流动性 | 常见一字板 | 20cm 下较少一字，但**跌停更难卖** | 同为 1 只票占 5% 名义权重 |

**当前后果**：`max_star_frac=0.3` 只限制"候选占比"，不限制**资金与风险**。
生产持仓 8 只里 **3 只是 688**（688249/688339/688717，占市值 154,820/398,044 = **38.9%**），
已超 30% 的名义上限——因为上限是"候选只数占比"，不是"持仓占比"。

### 6.2 目标架构：两条独立轨（Sleeve），共享数据与模型框架，不共享额度

```
                     ┌──────────── 共享层（不变）────────────┐
                     │ universe / 特征 / LightGBM / 新闻 / LLM │
                     └───────┬───────────────────┬───────────┘
                             │ 主板+创业板轨        │ 科创板轨
                     ┌───────▼────────┐   ┌──────▼─────────┐
                     │ pool = 非 688/689│   │ pool = 688/689 │  ← 各自**单池**归一化
                     │ top_k ∈ [3,5]    │   │ top_k ∈ [1,3]   │     (删掉 board_pool_normalize)
                     │ 资金 70%         │   │ 资金 30%        │
                     │ max_positions 6  │   │ max_positions 3 │
                     │ 独立退出规则     │   │ 独立退出规则    │
                     │ 独立推送         │   │ 独立推送        │
                     └──────────────────┘   └────────────────┘
```

**关键：两轨各自维护 `holdings` / `cash` / `max_positions` / `rebalance_due` / `exit_reasons` 输入。**
`build_decision_chain` 增加 `sleeve` 参数，从 `cfg.signals.sleeves.<name>` 取参数；
`enforce_portfolio_caps` 按 sleeve 的 `holdings_meta` 与 `max_positions` 分别判定
（这自然规避了 P0-1/P0-4 的跨轨名额污染）。

### 6.3 参数建议（含推导）

| 参数 | 主板/创业板轨 | 科创板轨 | 依据 |
|---|---|---|---|
| `top_k_recommend` | 4 | 2 | 688 候选池 546 只、日均成交额低，5 只无法保证都有流动性 |
| `position_frac` | 0.0625（=1/16） | 0.030 | 主板单只 6.25% × 8 只 ≈ 50% 仓；科创 3% × 3 只 = 9% 风险预算 |
| `max_positions` | 6 | 3 | 科创板 3 只已等于 9% 名义仓，20cm 下日内 VaR ≈ 1.8% |
| 总资金分配 | **70%**（70 万） | **30%**（30 万） | 现 `max_star_frac` 实为"候选只数"，改为资金口径后必须显式给 30% |
| `stop_loss_pct` | 0.08（保持） | **0.12** | 主板 8% ≈ 0.8 个跌停；科创 20cm 下 8% 只是半个跌停，噪声级。1.5× 波动 → 1.5× 止损 = 12% |
| `trailing_stop_pct` | 0.10 | **0.15** | 同上比例；配合 `trailing_fixed` 选项应做 A/B |
| 动态止盈公式 | 保持 `max(0.05, trailing×(1-min(pnl,0.4)))` | 同公式但 `floor=0.08` | 科创板 5% 的地板过紧：一次 20cm 日内回抽即触发 |
| `ma_stop_period` | 20 | **10** | 科创波动大，MA20 斜率钝化；MA10 + 斜率条件（见 P1-13） |
| `time_stop_days` | **20**（= `label_h`） | **20** | 与模型预测周期对齐；科创板区间震荡更久，可用 25 |
| `max_star_frac` | — | **删除** | 由 sleeve 资金上限替代（P1-1 的板块配额在拆分后失去意义） |
| `board_pool_normalize` | **false**（单池） | **false**（单池） | 拆分后每轨内部单池归一化即可（§4.4） |
| `sell_buy_cooldown_hours` | 24 | 24 | 保持 |
| `max_buys_low_breadth` | 3 → **2** | 1 | 低宽度时科创板更不该出手（20cm 双向） |
| 涨跌停处理 | 一字涨停不买（现有） | 同 + **跌停挂单排队**：科创板跌停成交概率更低，`pending_sells` 需允许多日顺延（现状已顺延，但 `days_held` 会继续累加，注意 `time_stop` 叠加） |
| 板块特定过滤 | ST 排除 | **剔除上市 < 60 交易日**（无涨跌幅限制期 `limit_up=NULL` 已排除 21~36 只/日）、**剔除 `成交额 < 5000 万`** |
| 模型 | 行业中性标签（现状） | **单独标签**：科创板内部行业中位数样本稀疏（部分行业 <5 只），按 `DESIGN_two_layer.md` 风险 #2 应回退为"科创板池内相对"标签 | |

### 6.4 推送与风控的隔离

- **推送**：两条独立消息（"主板轨：买入 300xxx" / "科创板轨：买入 688xxx"），
  各自 `max_daily_pushes`；避免现在 5 只混推导致"看不出哪条轨在动作"。
- **熔断**：`circuit_breaker_drawdown` 应**分轨判**（科创板轨 -15% 不该触发主板轨减半），
  组合级熔断作为外层第二道（阈值 0.15）。
- **告警**：`alert_drop_pct=3.0` 对 20cm 品种过密（一天可以 -20%），科创板轨设 6%。

### 6.5 落地顺序（可直接排期）

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| S0（先决）| 修 P0-1/P0-2/P0-3/P0-4 + P1-5/P1-6 后重跑回测 | 满仓 8 只 + 1 卖出 → 下一周期有替补买入；熊市回测有成交；`backtest_run` 曲线窗口 = 标称窗口 |
| S1 | 参数解耦（§4.3 三参数 + P1-10 单键） | 改 `rebalance_every_days` 时回测结果随之变化 |
| S2 | `build_decision_chain(sleeve=...)` + 双池 | 单测：主板轨持仓不影响科创轨 `max_positions` 判定 |
| S3 | 分轨资金/持仓/退出/推送 + 删除 `max_star_frac` 与 `board_pool_normalize` | 两轨各自 `paper_account` 独立，净值可分别对账 |
| S4 | 分轨回测（科创板轨独立 walk-forward，样本从 2019-07 起） | 科创板轨 OOS 夏普 > 主板轨 - 0.3 才给 30% 资金，否则降到 15% |

---

## 附录 A：可复跑脚本

| 脚本 | 作用 |
|---|---|
| `research/_audit_D/00_schema.py` | 生产库结构/行数（只读） |
| `research/_audit_D/02_funnel.py` | **漏斗归因主脚本**（reason 词表 + 逐层归因 + 月度退化） |
| `research/_audit_D/03_structure.py` | 资金效率 / 净值自洽 / raw_score 饱和 / 分池实证 / 退出规则计数 |
| `research/_audit_D/04_backtest_runs.py` | 30 条 `backtest_run` 汇总 + signal 覆盖缺口 |
| `research/_audit_D/05_bt_window.py` | 曲线窗口 vs 标称窗口、异常 run 取证 |
| `research/_audit_D/06_warmup_bias.py` | warmup 平盘段对年化/波动/夏普的量化偏差 |
| `research/_audit_D/07_log_funnel.py`、`08_log_split.py` | 生产日志漏斗打点（live / replay 分离） |
| `research/_audit_D/09_repro_defects.py` | **P0-1 / P1-1 / P1-2 复现**（真实函数，无库依赖） |
| `research/_audit_D/10_bypass_maxpos.py` | **P0-4 复现**（行业补位突破 max_positions） |
| `research/_audit_D/11_engine_deadband.py` | **P0-3 复现**（熊市零成交） |

运行环境：`D:\ai-quant-data\venv\Scripts\python.exe -X utf8`，需 `PYTHONPATH=E:\ai-quant`（09/10/11）。
生产库连接串固定 `file:E:/aiq-portable/data/aiq.db?mode=ro`，**全程无写操作、无进程操作**。

## 附录 B：测试覆盖缺口

16 个指定测试文件 **96 项全部通过**（`pytest -q` 13.6s），但下列缺陷**无一被覆盖**，
其中 3 条被测试**反向锁定为期望行为**：

| 缺陷 | 相关测试 | 状态 |
|---|---|---|
| P0-1 名额记账 | 无 | 无覆盖 |
| P0-2 满仓死锁 | 无 | 无覆盖 |
| P0-3 熊市零成交 | `test_sizing_parity.py` 只用 pf=0.05（恰好等于阈值） | **巧合通过** |
| P0-4 补位绕过 | 无 | 无覆盖（生产 25 例） |
| P1-2 候选池通过率 | `test_regime_controls.py:252` "持续下跌池 → 跳过过滤，全部买入放行" | **锁定为期望** |
| P1-1 分池强制代表 | `test_aggregator.py:102` "两板块各自头名都 = 1.0" | **锁定为期望** |
| P1-3 满仓清仓 | 无 | 无覆盖 |
| P1-4 收盘估值前视 | 无 | 无覆盖 |
| P1-5 warmup 平盘 | 无 | 无覆盖 |
| P1-6 夏普口径 | `test_metrics.py` 用 4 天数据断言年化 = `1.02**(252/4)-1` | **锁定为期望** |
| P1-7 账实不符 | 无 | 无覆盖（缺口 200,004 元） |
| P1-13 MA 止损失效 | `test_high_sell.py` 不测 ma_stop | 无覆盖 |

建议：修复 P0/P1 时**同步改这 5 个测试**，否则回归网会阻止正确修复。
