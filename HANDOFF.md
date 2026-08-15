# AI 量化项目交接文档（HANDOFF）

> 交接时间：2026-08-15。接收方：接手该项目的 AI/工程师。
> 本文件是**第一手事实**，接手后请通读 README.md + 本文件，再动任何代码。

---

## 一、两个环境的定位（先分清，别混淆）

| | 源码/开发 | 便携版/生产 |
|---|---|---|
| **路径** | `C:\Users\Administrator\ai-quant` | `E:\aiq-portable` |
| **数据目录** | `D:\ai-quant-data\`（SQLite `aiq.db`） | `E:\aiq-portable\data\`（SQLite `aiq.db`） |
| **Python** | `D:\ai-quant-data\venv\Scripts\python.exe`（py3.12） | 冻结 exe，无 Python |
| **运行方式** | `python -m aiq.cli ...` / 脚本 | `aiq.exe` / `aiq-dashboard.exe` |
| **作用** | 训练/回测/调参/研究 | 实盘周期/调度/推送/面板（**用户真正在用的**） |

**两库数据独立**：开发库的模型/估值表不会自动同步到生产库。部署新模型要手动同步（见第六节）。

---

## 二、当前运行状态（2026-08-15 快照）

- ✅ 生产服务运行中：4 进程（aiq×2 + aiq-dashboard×2）+ SimpleScheduler 8 作业
- ✅ 生产库与开发库 latest 模型一致：`lgb_20260815_015808`（全量 + `_bull` + `_bear` 三件套）
- ✅ 模型为**分 regime 口径统一版**：训练侧 build_market_state 与推理侧 detect_regime 用同一判法（一致率 99.7%）
- ✅ 全量 pytest 149 passed（新增 test_high_sell.py 等）
- ⚠️ **源码有大量未提交改动**（git 停在 8-12 的 commit 23ce0c4）——接手后**优先 `git commit`**，防止丢失本轮全部工作

---

## 三、必读代码入口（读懂结构再动手）

- `aiq/pipeline/train.py`：训练管线（分 regime：全量保底 + bull/bear 增强）
- `aiq/features/pipeline.py`：特征管线（唯一入口，`build_market_state` 产 `f_mkt_regime`）
- `aiq/ml/lgb_model.py`：训练/推理（`predict` 的 P0 bug 已在历史修复，别回退）
- `aiq/signals/decision.py`：实盘决策链（否决制：ML 池内分位唯一决策量）
- `aiq/portfolio/rules.py`：**退出规则单一实现**（回测/实盘同构，改这里两边生效）
- `aiq/backtest/engine.py`：回测引擎（风控钩子调 exit_reasons）
- `aiq/signals/regime.py`：regime 判法（detect_regime，训练/推理共用）

---

## 四、关键决策历史（别重复踩坑，也别盲目推翻）

1. **RL（PPO）已禁用**：`rl.enabled=false`。代码已恢复修复（时序 bug + _mkt_series + market_ret 签名），OOS 回测仍劣于等权 top-k（-12.7pp），无决策价值。**不要再启用**，除非有强证据。
2. **分 regime 训练**：全量保底（neutral 用）+ bull/bear 专门模型。之前 neutral 单独训练会退化（IC 0.000），已废弃该做法。
3. **高位抛售（RSI/乖离/动量）**：已实现但**默认关**。walk-forward 回测 4 变体全更差（-5~-17pp），与主流库（backtrader/vnpy 移动止损、qlib 排名轮换）对比后确认——现有"动态止盈 + TopkDropout 排名轮换"已对标主流最佳实践。
4. **估值数据**：akshare 百度接口（pe/pb 半月频，需 ffill）+ 新浪接口（换手率/流通市值，outstanding_share 反推）已全市场抓取，`daily_valuation` 表 605 万行。训练/推理特征列名已统一（历史有 `f_*_val` 后缀 bug 已修）。
5. **择时教训**：`bear_empty_gate` 整年回测 D4 否决（阴跌空仓错过反弹 -8.8 点）——**主动择时在 A 股体系里负贡献**，加任何择时类规则前先回测。
6. **过拟合诊断**：`scripts/eval_model_quality.py` 已加 train_IC vs OOS_IC 对比（ratio<0.5 或衰减>0.05 标记过拟合）。重训后**必须跑**，不能只看验证集 IC（历史上 neutral 退化 IC 0.000 曾被误报）。

---

## 五、已知坑（务必注意）

1. **C 盘空间**：打包 PyInstaller exe 需要 ~8GB 临时空间，C 盘满会解压失败（退出码 127）。打包前清理 `C:\Users\Administrator\AppData\Local\Temp\_MEI*`。
2. **`build/*.spec` 不在 git**：`build/` 是产物目录（被误删重建过一次）。**不要删 build/ 里除 aiq/ 外的文件**，spec 重建很麻烦。
3. **微信推送**：iLink 通道需要 context_token（用户给机器人发消息激活，调度器长轮询自动捕获）。微信失败**自动邮件兜底**（`push_with_fallback`，MAIL_* 已配置在生产 .env）。开发库 .env 无 MAIL_*。
4. **GitHub 网络被墙**：无法 curl GitHub。拉开源库源码用 pip 清华镜像（`pip download --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple`）。
5. **16GB 内存**：禁止并发跑训练/回测/抓数据，会 OOM。全市场特征计算约 25-30 分钟是常态。
6. **`latest_model(regime=None)`**：优先返回全量单模型（regime IS NULL），不误取 bull/bear。
7. **定时任务**：会话内不能创建新定时任务（系统限制），需用户新开会话。

---

## 六、部署新模型到生产的流程（唯一正确姿势）

生产库 `E:/aiq-portable/data/aiq.db` 与开发库独立，模型不会自动同步。流程：
1. 开发库重训 → `scripts/eval_model_quality.py` 过拟合检查（**必须**）
2. 停生产：`powershell -NoProfile -ExecutionPolicy Bypass -File 'E:/aiq-portable/kill_guards.ps1'`
3. 同步模型文件 + 注册（参考历史做法：复制 joblib+seed 到 `E:/aiq-portable/data/models/`，生产库 register_model 带 regime）
4. 重打包 exe（若源码改了）：`python scripts/build_portable.py`（需先清 C 盘临时）
5. `python scripts/deploy_portable.py` 覆盖 exe
6. `cd E:/aiq-portable && cmd //c start_all.cmd` 重启
7. 验证：4 进程、调度器日志、`aiq.exe status` 读到新模型

---

## 七、常用命令速查

```bash
# 开发
python -m aiq.cli cycle --dry-run --force    # 试跑周期
python -m aiq.cli backtest --start 2025-01-01 --end 2026-07-31 --top-k 5  # 回测
python scripts/run_full_retrain.py           # 全量重训
python scripts/eval_model_quality.py --max-symbols 400  # 质量评估+过拟合
python -m pytest                             # 149 tests

# 数据
python scripts/fetch_valuation.py            # 估值/换手/市值增量
python -m aiq.cli fetch                       # 盘后全套更新

# 研究（都在 research/ 下，不污染生产）
python research/eval_high_sell.py            # 高位抛售回测
python research/eval_trailing.py             # 移动止损 A/B
python research/eval_model_knobs.py          # 模型 knob A/B
python research/factor_analysis.py           # 因子相关/暴露度
```

---

## 八、交接时待办/悬而未决

- **源码未提交 git**（本轮全部改动 + 新增 research/ 脚本）——优先处理
- **模拟盘改 2 万资金**：用户提出但未实施。已分析（改 `paper.initial_capital` + 调高 position_frac + 回测同步 + 可选 universe 价格过滤），改动清单见对话记录
- **C 盘空间 93%**：建议定期清理 `AppData\Local\Temp`
- 高位抛售/移动止损的 A/B 结论应择机写入 README 存档



## 九、2026-08-15 代码清理与 P0 修复记录

- 清空 dev/prod `ml.ensemble`：实盘恢复使用最新分 regime 三件套（旧三模型 ensemble 退役）。
- `walk_forward` 按 `f_mkt_regime` 选择模型，修复“三件套注册后回测恒用 bear”的问题。
- 修复阶段编排 `run_stages` 的致命错误丢失/不停止问题，并补齐 `CycleFatal` 导入。
- 修复回测风控卖出时序：收盘触发 → 下一交易日开盘成交；`broker.next_day()` 移到日终。
- 修复 `aiq backtest` 未传递完整 `risk_rules` 配置的问题。
- `prepare_bt_data` / `eval_model_quality` / `eval_oos` 统一接入估值、行业、情绪与市场状态特征。
- 修复交易日历缓存缺失时 `logger` 未定义的 NameError。
- 修复行业上限拒绝时持仓名额 `slots` 未回退的问题。
- 回放回测不再把历史 regime 写入 `app_state`；LLM 缓存 end 日期改为闭区间并取最新情绪版本。
- 修复 `eval_oos.py` 调用了不存在的 `_dropna_cols`。
- 新增回归测试：`tests/test_stage_fatal.py`、`test_backtest_engine` 风控次日成交、`test_walk_forward` regime 选择。
- 配置清理：移除 signals/llm 中已不参与决策的死参数（schema 仍保留默认值以兼容旧测试）。
