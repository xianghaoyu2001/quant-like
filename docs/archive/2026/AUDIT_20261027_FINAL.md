# AIQ LightGBM 量化系统 · 全链路审计与优化 最终报告（2026-10-27）

> 触发：用户要求"熟读并找出错误与可优化点，用第一性原理把 IC/准确率与可交易收益做到尽可能高，审计荐股算法并结合真实市况优化，逐条给出影响范围与严重度"。
> 方法：5 条并行审计线（数据/特征、标签/训练、荐股/组合/回测、评估台、市况）+ 服务器 fox-c03 重计算 A/B（逐日配对 + Newey-West HAC）+ 落地修复与回归测试 + 生产重建部署。
> 详细证据：`E:\\西西弗斯\\audit\\{t1-data-feature,t1-feature-risk-list,t2-model-label,t3-signal-portfolio,t4-server-lab,t5-market-context}.md`（6 篇、约 1,800 行）
> 修复记录：`docs/FIXES_20261027_night.md`（含部署与验收）

---

## 0. 一页结论

| 问题 | 结论 |
|---|---|
| 系统有没有真 bug？ | **有，41 条**（P0 5 / P1 18 / P2 18），其中 5 条会导致资金或系统性错误结论 |
| 模型准不准？ | 严格 OOS 182 日：**IC 0.1515 / ICIR 1.146 / IC HAC t=3.98 / 十分位单调 1.000 / 多空 +3.36%** |
| 为什么收益低？ | **不是选股不行，是仓位没花出去 + 集中度选错角落**（见 §3） |
| 修完了吗？ | 代码 41/41 修完，**pytest 702 passed**，验收器 **PASS=29/FAIL=0**，生产 exe 已重建部署并 3 次 dry-run 通过 |
| 有被实验否掉的假设吗？ | **有 2 条**：① 部署模型漏 223 个交易日（E1 证否）；② 关弱市超跌过滤/提仓位（live-parity 证否）。均保持原状 |

---

## 1. 审计方法与纪律

- **只读审计 + 服务器复算**：数据/特征/标签/回测全部在 fox-c03 上用只读连接复算；生产库只读。
- **判定口径固定**：纯逻辑/口径错误可直接判定；凡"效果好坏"一律服务器 A/B，**逐日配对 + HAC(Newey-West, lag=20)**，|t|≥2.5 视为显著（参照 `docs/OPTIMIZATION_LEDGER_20261024.md` 的既定纪律）。
- **不重复踩坑**：先读优化账本（20+ 变体已测），只测账本没覆盖的假设。

## 2. 问题清单（按严重度）

### P0（5 条，会导致错误交易/系统性错误结论）

| # | 问题 | 影响范围 | 修复 |
|---|---|---|---|
| 1 | **兼容门读 `metrics.feature_contract_version`，训练只写进 artifact** → 用当前源码重建 exe，所有模型被判不兼容 → MlStage CycleFatal | 部署阻断 | 训练即写入 metrics（`lgb_model.py`）|
| 2 | **回测引擎把 `max_drop` 用在新开仓** → 每 20 日最多开 2 只，所有 replay 回测仓位/收益被系统性压低 | 回测/评估 | 新增 `backtest.cap_new_opens`（生产设 false = live parity）|
| 3 | **`f_turnover` 量纲 100 倍**（baostock 百分数写进小数表，2026-08-17~10-27）| 推理/评估 | 唯一换算点 + 写库单位守卫（防复发）|
| 4 | **当日估值/成交额断供仍照常出信号**（gain 21.8% 的特征被训练均值填充）| 实盘 | 关键列覆盖率门 + as-of 回退 + 生产数据回填（见 §5）|
| 5 | **实盘买入先于卖出** → 满仓换仓时新仓只建成现金比例 | 实盘 | 执行顺序改先卖后买 |

### P1（18 条，摘要）

- **模型/训练**：部署模型漏 223 个交易日（E1 实测不显著→不改）；回测/回放标签前视 28.9%；valid 三重使用（IC 虚高 +0.019）；注册 IC 属选择模型（deploy 与 selection 差 +0.027）；时序集成成员被部署脚本全退役（实测只剩 1 个）；全 A 训练但行业中性分组不分板块。
- **数据**：v1 复权混装（2026 年 |日收益|>21% 274 行 vs v2 的 10 行）；腾讯 volume 单位错（手中位 0.01）；amount 缺失+轮转板块偏置；幸存者偏差（库内 0 只退市股）；指数撞码（000905=厦门港务）；`net_profit_yoy` 生产库 100% NULL（adopted alpha 被静默丢弃）。
- **决策/组合**：资金利用率 21.3%（设计上限 60%）；弱市超跌过滤吃掉 41% 买入名额；`max_frac` 静默截断；按轨 replay 近 1 年只有 2/223 天有模型；回测池≠实盘池。
- **评估**：`H=5` 硬编码评 20 日模型（IC 报低 ~50%）；朴素 t 做 ACCEPT/REJECT（会被放大 1.8~3.8 倍）；成本硬编码 0.0016（生产 0.003）；缺列护栏 fail-open。

### P2（18 条，摘要）

死特征 21/107（gain=0）、死配置 10 个（`buy_top_quantile` 等无消费点）、`backtest.fill_on` 从未被消费、卖出无整手约束、买入费未计入 pnl、停牌按成本估值、时间止损 off-by-one、回放两遍迭代不收敛、`label_terminal_date` 脏值、`revenue_yoy` 极端值等。

## 3. 第一性原理：收益的瓶颈在哪

净收益 ≈ **IC × 截面分散度 × 实际仓位 × (1−成本) ÷ 集中度惩罚**

| 因子 | 实测 | 判断 |
|---|---|---|
| IC | 0.1515（182 日 OOS，HAC t=3.98）| 已接近该数据/特征集的 SNR 上限 |
| 截面分散度 | 全市场 20 日截面 std | 已用尽 |
| **实际仓位** | main 轨平均 **21.3%**，稳态上限 60% | **最大空间** |
| **集中度** | **K=5 是最差角落** | **第二大空间** |

**集中度三方独立证据**

| 来源 | K=5 | K=10 | K=20 | K=40 |
|---|---|---|---|---|
| 生产模型 182 日 OOS alpha | +0.63%（t=1.05，**不显著**）| **+1.85%（t=3.80，显著）** | — | — |
| t5 行业中性代理 63 期 alpha / MDD | +6.4% / **−47.0%** | — | +14.3% / −28.1% | **+19.6% / −20.7%** |
| t5 生产模型真实打分回放（43 日，20 日前向）| **−0.25%** | +0.10% | +0.21% | **+0.50%** |

→ 落地：`top_k_recommend 5→10`、`position_frac 0.12→0.05`、`max_positions 8→10`（50% 名义敞口，**低于**旧设计 60%，属"提分散/降单票/降波动"，不是"提仓位"）。

## 4. 被实验证否、因此保持原状的两条

1. **部署模型漏 223 个交易日**（E1，T0=2026-04-30，96 日干净窗口）：并入最近 10 个月**不显著更好**（Top5 Δalpha −0.465% / HAC t=−1.29；Top10 +0.532% / t=+1.19；IC 略降）→ `deploy_refit_all` 保持 false（口径坑已修，随时可开）。
2. **关弱市超跌过滤 / 提仓位**（live-parity 口径）：Δalpha **t_HAC=0.09**；223 日下跌年里 17%→53% 仓位使年化 −3.3%→−14.7% → 不关、不追高仓位。
3. （附）**时序集成**：2 成员 rank 平均 vs 单成员 Δalpha t=−0.76（Top5）/−1.23（Top10）→ 无可测增量（成员同数据同 seed，ρ≈0.99）。保留配置一致性，不指望收益。

## 5. 落地修复与验收

- **代码**：41 条全部修复（详见 `docs/FIXES_20261027_night.md` §1-4），新增/修改测试 12 个文件。
- **测试**：全量 **702 passed**（原基线 585）。
- **验收器**：`scripts/preflight_audit_fixes.py` → **PASS=29 / PENDING=0 / FAIL=0**（配置 17 项 + 代码 12 项）。
- **生产部署**：PyInstaller 2.1 分钟重建；SHA256 `95A498CE…73FD8`；旧 bundle 备份 `E:\aiq-portable\_backup_20261027_2135`；3 次 dry-run 全 EXIT=0；集成为 2 成员、recs 由 2 升到 5。
- **生产数据修复**：10-26 amount 缺失 4,491→335、10-27 5,524→332；10-27 估值 12→5,199 行；`fundamental.net_profit_yoy` 0→151,060 行（恢复账本已采纳的 +0.76pp alpha 特征）。

## 6. 复现命令

```powershell
cd E:\ai-quant
$env:PYTHONPATH='E:\ai-quant'; $env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
& 'D:\ai-quant-data\venv\Scripts\python.exe' -m pytest tests -q                 # 702 passed
& 'D:\ai-quant-data\venv\Scripts\python.exe' scripts\preflight_audit_fixes.py     # PASS=29
& 'D:\ai-quant-data\venv\Scripts\python.exe' scripts\repair_ensemble_members.py --db E:\aiq-portable\data\aiq.db

# 服务器 A/B（逐日配对 + HAC）
ssh fox-c03 "cd /home/xianghaoyu/ai-quant && PYTHONPATH=. AIQ_CONFIG=/home/xianghaoyu/config_server.yaml python3 scripts/eval_ab.py ..."
```

## 7. 遗留（下一步）

1. **正式重训**：明日 15:30 数据回补（v1 未复权行）完成后，用完整数据 + 300 棵结论做 182 日配对 A/B，通过才部署。
2. **`fixed_n_estimators` 200→300**：E2 单 seed/96 日显示 300 棵 k10 +0.752%（HAC t=+2.82），需 3-seed/182 日复核（正在跑）。
3. **`label_board_neutral`**：板块感知行业中性（默认关，需重训+A/B）。
4. **元标签二级模型**：代码完整、从未评估；需先回填多年历史预测。
5. 环境一致性：模型 pickle 自 sklearn 1.7.2、exe 内 1.9.0 → 下次重训统一环境。
6. `revenue_yoy` 极端值清洗、北交所数据源缺失（baostock 不支持 920xxx）。

---

## 8. 最终验收（2026-10-28 02:10，第二轮部署后）

### 8.1 目标四要素 × 交付证据

| 目标 | 交付 | 证据位置 |
|---|---|---|
| ① 找错 + 影响范围/严重度 | 41 条（P0 5 / P1 18 / P2 18），每条含影响/严重度/证据 | 本文件 §2；6 篇分线报告 `docs/audit_20261027/` |
| ② 第一性原理 + 服务器 A/B（逐日配对 HAC） | K=10 三源证据；树数 200 vs 300（KEEP 200，t=+1.41）；新代码重训 vs 在役（KEEP_CURRENT，Δ−0.39%，t=−1.10）；E1 模型老化证否 | 本文件 §3/§4；t4 §3.5/§3.6 |
| ③ 荐股/决策算法 + 真实市况 | K=10、仓位 0.05/0.08/10 只、regime 门、weak_extreme_drawdown 保留（实证更优）、卖先于买、bought_today 防重复买 | 本文件 §2/§5；配置三份同步 |
| ④ 修复+单测+可复现+报告 | 41 条修复落地；**719 passed / 1 deselected / 0 failed**；preflight PASS=29；两次生产部署（21:29、01:52）；GitHub `main` 全程推送 | 本文件 §5/§6；`docs/FIXES_20261027_night.md` |

### 8.2 生产最终状态（可复核）

```powershell
# exe 指纹与运行进程
(Get-FileHash 'E:\aiq-portable\aiq.exe' -Algorithm SHA256).Hash   # FB5991A2A60F5DC5…
Get-CimInstance Win32_Process | ? { $_.ExecutablePath -like '*aiq*' }
# 调度器日志（应看到 SimpleScheduler 启动 + 作业表）
Get-Content 'E:\aiq-portable\data\logs\scheduler_console.log' -Tail 5
# 生效配置
& 'E:\aiq-portable\aiq.exe' status
# 数据新鲜度
& 'D:\ai-quant-data\venv\Scripts\python.exe' -c "import sqlite3;c=sqlite3.connect('file:E:/aiq-portable/data/aiq.db?mode=ro',uri=True);print(c.execute('select max(trade_date) from daily_bar').fetchone())"
```

### 8.3 已知限制（有意保留 / 待办）

1. **P1 日频特征缓存默认关闭**：16GB 生产机冷跑 +41% 内存会 OOM（实测被终止）；内存可控版（分片）在研，验证通过前不开。
2. **新代码重训模型未替换在役**：182 日功效不足（|t|=1.10），需 400 日窗口再判；在役 133140 目前各项指标最优。
3. **注释瘦身未做**：aiq/ 30% 行数是事故注释，属资产；迁移到 docs/LESSONS.md 需逐文件 review，排后续。
4. **S2 第 2 组**（5 个无测试覆盖的 eval 脚本）未合并：先补冒烟测试再动。
5. **未评估方向**：meta-labeling、`label_board_neutral=true`、分钟级因子（无分钟数据）。
6. **打包陷阱已记录**：apscheduler 元数据必须 copy_metadata，否则调度器起不来（01:41 事故）。

### 8.4 第四轮补充（2026-10-28 03:00）

| 项 | 最终值 |
|---|---|
| 测试 | **724 passed / 0 code-failed**；唯一失败 `test_rl_env::test_ppo_learns_high_score_heavyweight` 是环境缺 `optree`（stable_baselines3 可选依赖），与本次改动无关 |
| 生产 exe | `3946F43FC7EED248…`（02:42:48，含 P1b 分片 + dtype 便携化 + 缓存开启） |
| 周期耗时 | 冷跑 744s（分片 5×700，未被 OOM 终止）；**热跑 79s**（特征 13.5s，原 500~800s） |
| 缓存 | `ml.live_feature_cache: true`；热跑日志确认 `特征缓存命中 2255 只` |
| 调度器 | 02:44:24 启动；面板 HTTP 200 |
| GitHub | `main = 5083363`（同步） |

**未关闭项（有意的技术债，已记录 §8.3）**：S2 第 2 组、注释瘦身、400 日窗口 A/B、meta-labeling、`label_board_neutral` A/B。
