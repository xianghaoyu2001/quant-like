# AI 量化交易工具（A 股 / 科创板聚焦）

个人 AI 量化交易工具：**LightGBM 选股 + DeepSeek 多智能体新闻解读 + 强化学习仓位建议**，
30 分钟一个周期，买卖推荐推送到微信（官方 iLink 通道），人工下单。自带回测与模拟盘。

## 特性

- **股票池**：科创板（688/689）为主，可扩展主板/创业板；自动排除 ST、停牌、流动性不足
- **ML 选股**：LightGBM 预测未来 5 日前向收益（可配），Purged 时序切分，周度滚动重训
- **LLM 解读**：DeepSeek `deepseek-v4-flash`（思考模式）新闻情绪打分 + 5 角色多智能体
  辩论链（分析师→研究员→交易员→风控→组合经理），TradingAgents-CN 已 vendored 参考
- **RL 仓位**：stable-baselines3 PPO 输出目标权重 → 符合整数股规则的调仓建议（只建议不下单）
- **回测**：自研事件驱动引擎，T+1 / 整数股（科创板 200 股）/ 涨跌停 / 停牌 / 费用滑点
- **模拟盘**：虚拟账户跟踪推荐质量与盈亏
- **推送**：微信官方 iLink 通道（免第三方），有新信号才推 + 15:05 收盘总结
- **面板**：Streamlit 查看信号 / 回测绩效 / 模拟盘 / 日志
- **防未来函数**：as-of 数据视图 + 单一特征管线 + Purged 切分 + 独立测试套件
  `tests/anti_leakage/`（20 项全绿）

## 环境

- Windows 11，Python 3.12 venv：`D:\ai-quant-data\venv`
- 数据目录：`D:\ai-quant-data`（SQLite `aiq.db`、模型、日志）
- 密钥：`.env`（`DEEPSEEK_API_KEY`、`WEIXIN_TOKEN`/`WEIXIN_CHAT_ID`，见 `.env.example`）

> 注意：命令行 `python` 在本机不可用，请用 `py -3.12` 或 venv 路径
> （`D:\ai-quant-data\venv\Scripts\python.exe`）。

## 使用

```bash
# 初始化（建表 + 成分股）
python -m aiq.cli init

# 盘后抓取日线/财务（先跑一次，之后调度器每日自动）
python -m aiq.cli fetch

# 训练 LightGBM
python -m aiq.cli train

# 跑一个周期（dry-run 不推送不模拟成交；--force 忽略时段校验）
python -m aiq.cli cycle --dry-run

# 离线回测
python -m aiq.cli backtest --start 2025-01-01 --end 2026-07-31 --top-k 5

# 微信扫码登录（会话过期时；面板控制台也可内嵌扫码）
python -m aiq.cli login

# 暂停 / 恢复 / 状态（暂停后调度器跳过周期，进程保持运行）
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
| 主周期 | 按 `schedule.intraday_interval_minutes`（默认 30 分钟）自动生成 | 抓快照→特征→ML→LLM→聚合→模拟盘→推送 |
| 收盘总结 | 15:05 | 推送当日总结（资产/推荐数） |
| 盘后更新 | 15:30 | 增量日线 / 财务 / 成分股（只拉缺的窗口） |
| 自训练 | 周日 20:00 + IC 漂移触发 | IC（预测分 vs 已实现收益秩相关）低于阈值或模型超 7 天即自动重训 |

- **全自动**：数据/新闻/训练/迭代全自动（`aiq run` 常驻即可）；仅下单手动。
- **暂停/恢复**：`aiq pause` / `aiq resume`，或面板控制台按钮。
- **频率可调**：`config.yaml → schedule.intraday_interval_minutes`；也可用 `intraday_times` 显式指定。
- **自训练监控**：`aiq status` 查看 IC 与是否需要重训。

## 数据源

- 首选：akshare 东方财富（全功能）——本机校园网暂被封锁，规则已备好，放开后自动生效
- 兜底：腾讯行情（实时 `qt.gtimg.cn` / 日线 `web.ifzq.gtimg.cn`）+ 新浪（`hq.sinajs.cn` 带 Referer、
  代码表 `stock_info_a_code_name`）——均已实测可用，自动降级

## 防未来函数（lookahead bias）

1. `PointInTimeView(up_to)` 是唯一数据读取入口：日线 `trade_date<=T`（盘中不含当日）、
   新闻 `publish_time<=T`、基本面按 `announce_date<=T`
2. 特征管线唯一实现：`compute_features`（逐点）与 `compute_features_bulk`（批量）共用
   `technical.features_bulk`，回测与实盘同代码
3. 训练切分：PurgedGroupTimeSeriesSplit（purge=标签窗口+embargo），禁止 shuffle，缩放器只 fit 训练集
4. 成交时序：T 收盘出信号 → T+1 开盘成交；涨跌停/停牌/一字板约束在 broker 统一实现
5. RL：状态≤T、动作影响 T+1 起、奖励用已实现收益
6. 版本可复现：data/feature/model 三版本贯穿，回测记录四版本可重放
7. 自动化守护：`pytest tests/anti_leakage/`，任何破坏 as-of 纪律的改动立即红灯

## 目录

```
aiq/           主包
  data/        数据源 + SQLite + as-of 视图 + 股票池
  features/    特征管线（技术面 + 基本面公告日对齐）
  ml/          LightGBM / Purged CV / 标签 / 模型注册
  llm/         DeepSeek 客户端 / 新闻情绪 / AgentPort 多智能体
  signals/     信号聚合（ML×新闻×agent）
  rl/          PPO 仓位建议
  backtest/    事件驱动回测 + 撮合 + 绩效
  paper/       模拟盘
  notify/      微信 iLink 推送 + 扫码登录
  scheduler/   APScheduler 作业
  pipeline/    周期编排 / 训练 / 离线回测
config/        主配置（config.yaml，无密钥）
scripts/       init / fetch / train / 连通性探测 / 冒烟测试
tests/         防泄漏测试套件
dashboard/     Streamlit 面板
```

## 风险提示

本工具仅供个人研究与参考，不构成投资建议。模型存在过拟合/漂移风险，请以回测与模拟盘
为准绳，人工确认后下单。
