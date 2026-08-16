# HANDOFF：2026-08-16 第二轮（面板空白排查 + 死代码清理 + 打包部署）

> 承接同日第一轮（HANDOFF_20260816_fixes.md）。
> git：`54cf37a`（第一轮）→ `7479375`（本轮清理）。

---

## 一、"部署版面板五个 tab 空白"根因（已修复）

**症状**：回测/模拟盘/手动交易/成本与状态/运行日志（第 5-9 个 tab）空白。

**根因链**（非代码 bug，是运维缺口）：
1. `aiq-dashboard.exe` 于 **8-15 23:11 渲染中途死亡**（stderr 无 Python 异常，
   仅弃用警告——进程级死亡：原生崩溃或被杀，无法事后定罪）。
   Streamlit 页面渲染到哪死到哪：tab 1-4 已渲染留残影，5-9 永远空白。
2. **守卫只守护 aiq.exe 不守护面板**（check_aiq.ps1 / check_aiq2.ps1 只查
   Get-Process aiq）→ 面板死了整个周末无人拉起。
3. check_system.ps1 每 30 分钟检测到 "panel 8501 unreachable" 只发邮件不重启。

**修复**：
- `E:\aiq-portable\check_aiq.ps1` + `check_aiq2.ps1` v2：新增面板健康检查
  （`http://127.0.0.1:8501/_stcore/health` 8 秒超时）——不通则强杀残留进程并
  拉起（进程挂死也算死）。1 分钟粒度自动恢复。原文件备份 `.bak_20260816`。
- 面板已手动重启并验证 200；守卫脚本空跑验证无误杀。

**附带加固（代码层，7479375）**：`dashboard/app.py` 新增 `_TabSafe` 上下文
管理器包裹全部 9 个 tab——单个 tab 渲染异常只在自身显示错误框（含堆栈），
不再有能力把后面的 tab 全部拖空白。

## 二、死代码清理（-911 行，168 passed）

| 项 | 内容 |
|---|---|
| stages 11 文件 | AST 瘦身复制粘贴的 48 行 import 块：**530 个未用符号**移除；`_stage_thread_lock`（全项目无 acquire）删除 |
| holding_risk_sell | 死函数删除（否决制后被 holdings_rebalance_sell/TopkDropout 取代，生产零调用）；test_holding_risk.py 删除；test_regime_controls.py 剥离 3 个死测试、保留分布平移稳定性教训（改名 test_rank_normalize_unstable_under_market_shift） |
| engine.py | `_ma()`（零调用）、`_legacy_risk_block` 38 行字符串残骸、日终重复 pending 卖单块删除（滚动交接行保留，次日成交语义由 test_backtest_engine 锁定） |
| provider.py | set_primary / index_daily / financial_indicators 删除；akshare_client.get_financial_indicators 删除 |
| incremental.py | update_fundamentals（akshare 版）/ update_fundamentals_baostock 删除（调度用 update_fundamentals_sina） |
| email_report.py | 整文件删除（build_holdings_html 零调用，止盈线逻辑与 report.py 重复） |

清理中发现并修正一个理解：`prediction` 表 8-14 后无新行不是 bug——
8-15/8-16 是周末（最后交易日 8-14 周五 14:30 周期），调度器微信长轮询线程
活跃即健康。

## 三、部署状态（本轮完成）

1. **config 已同步**：E: config = 开发版基座（新键 refit_full/auto_ensemble_k、
   sell_high_* 进驻；死参数 ensure_top_k/sell_threshold/rl_mode/news_clamp/
   regime.buy_top_quantile 清除——buy_top_quantile 确认零消费）+ data_dir=E:。
   原文件备份 `config.yaml.bak_20260816`。
2. **C 盘清理**：删除 12 个孤儿 _MEI 目录（~9GB），打包空间 4.4→13GB。
3. **打包**：build_portable.py 全量重打包（含 _TabSafe 面板 + 全部修复代码）。
4. **模型**：lgb_20260816_142952 三件套（18 文件含 _sel/seed）待同步 E:——
   用修复后的 nightly_pipeline.sync_model_to_portable（补 regime 列 + 三件套）。
5. **部署序列**：kill_guards → deploy_portable → sync models → start_all →
   验证（4 进程 / 8501 / aiq.exe status 读到新模型）。

## 四、遗留（按优先级，未做）

1. **replay 新基线**：P0-1 修复后旧回放数字全部作废，需重跑
   `aiq replay --start 2026-01-01 --end 2026-07-31`。
2. **regime 单源化**：训练侧 f_mkt_regime（sentiment zt 腿，≥5 日生效）与
   决策侧 detect_regime（limit_up_pool，≥10 日）双源——统一为单一实现，
   需配合重训与回放 A/B 验证后切换。
3. **回测-实盘 parity**（agent 审查 P1-1/3/4/5/6）：持有天数 off-by-one、
   引擎敞口未接 regime 参数、候选稀疏日回测投满 vs 实盘按候选数缩放、
   替换卖出分数刻度 raw vs 归一化、pending 卖单跌停失败不重试。
4. 面板 `use_container_width` 弃用警告（2025-12-31 后移除）：改 `width=`
   参数（纯装饰性，批量替换）。
5. RL 段死配置与 aiq/rl 包归档（代码已禁用，维护税）。
