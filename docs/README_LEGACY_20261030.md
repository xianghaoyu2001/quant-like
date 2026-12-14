# AI 量化交易工具（A 股 / 科创板聚焦）

个人 AI 量化交易工具：**LightGBM 选股 + DeepSeek 多智能体新闻解读 + 强化学习仓位建议**，
30 分钟一个周期，买卖推荐推送到微信（官方 iLink 通道），人工下单。自带回测与模拟盘。

## 特性

- **股票池**：科创板（688/689）为主，可扩展主板/创业板；自动排除 ST、停牌、流动性不足
- **ML 选股**：LightGBM 预测未来 5 日前向收益（可配），Purged 时序切分，周度滚动重训；
  多 seed bagging 集成、样本时间衰减、单调约束、OOS 概率校准（均可配置）
- **LLM 解读**：DeepSeek 新闻情绪打分 + 5 角色多智能体辩论链（深度池）+ 浅层单次裁定
  （成本分级）；**每日预算熔断**（超预算自动降级纯 ML）；成本按日落库、面板可查
- **RL 仓位**：stable-baselines3 PPO 输出目标权重 → 整数股规则调仓建议（只建议不下单）；
  滚动窗口回撤 + CVaR 尾部惩罚 + 跟踪误差奖励；**OOS 回放评估门槛**（不达标不覆盖旧模型）
- **回测**：自研事件驱动引擎，T+1 / 整数股（科创板 200 股）/ 涨跌停 / 停牌 / 费用滑点；
  **walk-forward 模型回放**（每个决策日用当时已训练完成的模型，杜绝样本内偏差）；
  **全链路回放回测**（`aiq replay`：决策路径与实盘一致——ML×新闻×智能体×风险规则）
- **持仓生命周期**：时间止损 / 成本止损 / 移动止盈 / 跌破均线 / 事件利空五类退出规则
  （config → risk_rules，纯规则层不依赖模型）
- **组合约束**：单行业持仓上限、持仓数上限、动态分位买入阈值（弱市不硬凑信号）
- **模拟盘**：虚拟账户跟踪推荐质量与盈亏（含建仓日期/峰值价，驱动止损规则）
- **推送**：微信官方 iLink 通道 + 可选 Webhook 双通道；新信号推送 + 15:05 收盘总结 +
  持仓盘中异动告警（跌 ≥3% 即时推送）
- **订单导出**：`aiq orders` 把当日推荐导出为标准委托单 CSV（人工核对后下单）
- **面板**：Streamlit 查看信号 / 回测 / 模拟盘 / 智能体裁定 / LLM 成本 / 模型时间线 / 自检
- **防未来函数**：as-of 数据视图 + 单一特征管线 + Purged 切分 + 独立测试套件
  `tests/anti_leakage/`（含 walk-forward 分段、RL 环境观测无未来数据等 108 项测试）

## 前端预览

React + Vite 新版（frontend/）总览：

![AIQ Terminal v2](assets/screenshots/aiq-terminal-v2.png)

- 启动：cd frontend && pnpm install && pnpm dev（默认 http://127.0.0.1:5173）
- 数据：Vite 将 /api 与 /static 代理到现有 AIQ Terminal（127.0.0.1:8600）
- 页面：总览 / 信号 / 持仓 / 智能体 / 系统；点击任意标的打开右侧详情与五角色辩论

旧版单文件终端（仅保留作对照）：

![AIQ Terminal 旧版](assets/screenshots/aiq-terminal-debate.png)


## 环境

- Windows 11，Python 3.12 venv：`D:\ai-quant-data\venv`
- 数据目录：`D:\ai-quant-data`（SQLite `aiq.db`、模型、日志、备份）
- 密钥：`.env`（`DEEPSEEK_API_KEY`、`WEIXIN_TOKEN`/`WEIXIN_CHAT_ID`，见 `.env.example`）

> 注意：命令行 `python` 在本机不可用，请用 `py -3.12` 或 venv 路径
> （`D:\ai-quant-data\venv\Scripts\python.exe`）。

## 使用

```bash
# 初始化（建表 + 成分股）
python -m aiq.cli init

# 盘后抓取日线/财务（先跑一次，之后调度器每日自动）
python -m aiq.cli fetch

# 训练 LightGBM（可选：ml.tune.enabled=true 时先 Optuna 调参）
python -m aiq.cli train

# 跑一个周期（dry-run 不推送不模拟成交；--force 忽略时段校验）
python -m aiq.cli cycle --dry-run

# 离线回测（默认 walk-forward 模型回放，防样本内偏差）
python -m aiq.cli backtest --start 2025-01-01 --end 2026-07-31 --top-k 5

# 全链路回放回测（决策路径=实盘：ML+新闻+智能体+风险规则）
python -m aiq.cli replay --start 2026-01-01 --end 2026-07-31

# 导出当日推荐为委托单 CSV（半自动下单）
python -m aiq.cli orders [--date 2026-08-01]

# 手动更新事件数据（业绩预告/解禁/减持）
python -m aiq.cli events

# 微信扫码登录（会话过期时；面板控制台也可内嵌扫码）
python -m aiq.cli login

# 暂停 / 恢复 / 状态
python -m aiq.cli pause
python -m aiq.cli resume
python -m aiq.cli status

# 启动调度器（前台常驻：主周期/收盘总结/盘后更新/自训练）
python -m aiq.cli run

# 面板
streamlit run dashboard/app.py

# 便携版（PyInstaller 构建后）
dist\aiq.exe run        # exe 同目录放 config/ 与 .env 即可
```

## 调度与自动化

| 作业 | 时间（周一至五） | 内容 |
|---|---|---|
| 主周期 | 按 `schedule.intraday_interval_minutes`（默认 30 分钟）自动生成 | 抓快照→特征→ML→LLM→聚合→风险规则→模拟盘→推送→告警 |
| 收盘总结 | 15:05 | 推送当日总结（资产/推荐数） |
| 盘后更新 | 15:30 | 增量日线 / 财务 / 成分股 / 事件数据 / 快照归档清理 |
| 自训练 | 周日 20:00 + IC 漂移触发 | LightGBM（多 seed/时间衰减/校准）+ RL 顺带重训（OOS 门槛） |

- **LLM 预算熔断**：`llm.daily_budget_rmb`（默认 20 元/日），超出后周期自动降级纯 ML；
  花费明细在面板"成本与状态"页。
- **暂停/恢复**：`aiq pause` / `aiq resume`，或面板控制台按钮。
- **频率可调**：`config.yaml → schedule.intraday_interval_minutes`；也可用 `intraday_times` 显式指定。
- **自训练监控**：`aiq status` 查看 IC 与是否需要重训；面板展示模型时间线与 IC 序列。

## 回测与实盘一致性（P0-1/P0-2）

1. **walk-forward 模型回放**：回测中每个决策日 T 只允许使用 `train_end_date + 缓冲 <= T`
   的模型（"当时已训练完成"），与实盘模型演进一致；`backtest.walk_forward=false` 可退回
   旧行为（用当前模型，仅用于对比，结果会虚高）。
2. **全链路回放（`aiq replay`）**：决策路径与实盘完全一致——ML 分（walk-forward）+
   新闻情绪（`news_sentiment` 缓存 as-of 聚合）+ 智能体裁定（`agent_verdict` 按决策日
   缓存）+ 动态阈值 + 持仓风控 + 风险规则，撮合复用回测引擎；LLM 未命中缓存的日子
   降级（不回放调用 LLM，省钱）。两遍迭代让持仓集收敛。
3. 回测记录里 `model_version` 字段存模型时间线 JSON，可追溯每个日期段用的模型。

## 持仓生命周期规则（P0-4）

`config.yaml → risk_rules`（默认开启）：

| 规则 | 参数 | 触发 |
|---|---|---|
| 时间止损 | `time_stop_days: 15` | 持有 ≥15 交易日强制复核卖出 |
| 成本止损 | `stop_loss_pct: 0.08` | 收盘跌破成本 -8% |
| 移动止盈 | `trailing_stop_pct: 0.10` | 峰值回撤 ≥10%（仅浮盈时） |
| 均线止损 | `ma_stop_period: 20` | 收盘跌破 MA20 |
| 事件止损 | `event_sell_threshold: -0.4` | 新闻情绪强利空 |
| 行业上限 | `max_industry_frac: 0.25` | 单行业持仓超限抑制新买入 |
| 持仓上限 | `max_positions: 8` | 持仓数达上限抑制新买入 |

## 数据源

- 首选：东财直连（push2delay / np-anotice / emweb / search-api-web 节点，个人网络实测可达）
- akshare 东财节点（如 17.push2 / push2his）：在本机被 DNS fake-IP 劫持（198.18.x 保留段，
  常见于代理软件 TUN 模式）时自动跳过（连接错误快速失败不重试），降级链路不受影响
- 兜底：腾讯行情（实时 `qt.gtimg.cn` / 日线 `web.ifzq.gtimg.cn`）+ 新浪（`hq.sinajs.cn` 带 Referer、
  `finance.sina.com.cn` 财务摘要）——均已实测可用，自动降级
- 行业映射：push2delay 直连（496 个东财行业板块，5621 只成分股），行业内截面特征
  f_cs_ind_* 依赖它；抓取失败时降级为空映射（特征列不生成）
- 事件数据：业绩预告 / 限售解禁 / 股东减持（akshare，容错：网络受限时自动跳过）
- 数据质量（P0-3）：增量写入统一推导停牌（无量同价）与涨跌停参考价（昨收×幅度）；
  `scripts/backfill_suspension.py` 可对历史库全量回填；标签生成带除权跳变守卫
  （T+1 开盘 gap 超 ±21% 的样本剔除）

## 数据版本纪律（2026-12-14）

- daily_bar 里 v1（东财/新浪原始）与 v2（baostock 前复权）**共存**，二者按
  (symbol, trade_date) 天然重叠；任何不写 data_version 的查询都会把同一天算两遍。
- 配置已显式固定 paths.data_version: v1；研究/回测脚本必须显式传版本。
- 动数前先跑只读检查：

  ```bash
  python scripts/preflight_data_integrity.py
  ```

  它检查：未知配置键、data_version 是否显式、各版本行数与版本内重复。
- 当前已知：5 个配置键（ml.rank_target_col / rank_group_cols / train_universe /
  exec_min_amount、signals.filter_unbuyable）在仓库 schema 中尚不存在，会被静默忽略；
  在这些键同步前，不要把当前生产 config 当作已生效的 ranker/exec 配置。
- 重量级训练/回测统一放 fox-c03，本地只做预检、前端与轻量分析。

## 防未来函数（lookahead bias）

1. `PointInTimeView(up_to)` 是唯一数据读取入口：日线 `trade_date<=T`（盘中不含当日）、
   新闻 `publish_time<=T`、基本面按 `announce_date<=T`
2. 特征管线唯一实现：`compute_features`（逐点）与 `compute_features_bulk`（批量）共用
   `technical.features_bulk`，回测与实盘同代码
3. 训练切分：PurgedGroupTimeSeriesSplit（purge=标签窗口+embargo），禁止 shuffle，缩放器只 fit 训练集
4. 成交时序：T 收盘出信号 → T+1 开盘成交；涨跌停/停牌/一字板约束在 broker 统一实现
5. RL：状态≤T、动作影响 T+1 起、奖励用已实现收益
6. 版本可复现：data/feature/model 三版本贯穿，回测记录模型时间线可重放
7. 自动化守护：`pytest tests/anti_leakage/`，任何破坏 as-of 纪律的改动立即红灯
   （当前全量 108 项测试全绿）

## 工程与运维

- 配置 schema 校验（pydantic）：未知 key 警告、类型/值错误启动即报错（`aiq/config_schema.py`）
- 周期阶段化：`aiq/pipeline/stages.py` 把主循环拆为 11 个独立 Stage，每阶段可跳过/降级/测试
- LLM 成本：按日落库 `llm_cost_daily`，预算熔断 + 面板展示
- 对账归因：`scripts/reconcile.py` 回测 vs 模拟盘逐笔对账 + 信号归因（ML 独有/LLM 修正/RL 否决）
- 热备份：`scripts/backup_db.py`（sqlite backup API 在线备份，保留 3 份）
- 便携自检：`scripts/portable_check.py`（完整性/新鲜度/磁盘/模型 age，面板可触发）
- 代码风格：`ruff` 配置见 `pyproject.toml`；`requirements.txt` 版本已固定

## 目录

```
aiq/           主包
  data/        数据源 + SQLite + as-of 视图 + 股票池 + 事件数据
  features/    特征管线（技术面 + 基本面公告日对齐）
  ml/          LightGBM / Purged CV / 标签 / walk-forward / 调参 / 模型注册
  llm/         DeepSeek 客户端 / 新闻情绪 / 多智能体链 / 成本追踪
  signals/     信号聚合（ML×新闻×agent）+ 风险规则
  rl/          PPO 仓位建议（env/训练/OOS 门槛）
  backtest/    事件驱动回测 + 撮合 + 绩效
  paper/       模拟盘
  notify/      微信 iLink 推送 + 扫码登录 + Webhook
  scheduler/   APScheduler 作业
  pipeline/    周期编排（阶段化）/ 训练 / 回测 / 回放
config/        主配置（config.yaml，无密钥）
scripts/       init / fetch / train / 回放 / 对账 / 备份 / 自检
tests/         防泄漏测试套件（108 项）
dashboard/     Streamlit 面板
```

## 风险提示

本工具仅供个人研究与参考，不构成投资建议。模型存在过拟合/漂移风险，请以回测与模拟盘
为准绳，人工确认后下单。回测请优先使用 walk-forward 与全链路回放结果（旧版单模型
回测为样本内估计，仅作参考）。

## CUDA 加速（可选）

本机为 RTX 3060（6GB）。CUDA 只能加速训练中的部分环节（特征计算为 pandas，不支持 GPU）：

- **RL（PPO）**：`pip install torch --index-url https://download.pytorch.org/whl/cu121` 安装 CUDA 版
  torch 后自动生效（stable-baselines3 device=auto），无需改代码；训练日志会打印设备。
- **LightGBM**：官方 PyPI wheel 为 CPU 版；GPU 版需自行编译（cmake USE_GPU=ON + CUDA
  toolkit + OpenCL），Windows 上维护成本高，不建议。训练总时长约 60-90 分钟（特征 ~25 分钟
  为 pandas CPU 瓶颈），周度一次可接受。
