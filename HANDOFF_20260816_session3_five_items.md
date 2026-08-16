# HANDOFF：2026-08-16 第三轮（用户选定五项优化）

> 承接同日前两轮。git：`c1bffe5`（本轮，175 passed）。
> 生产已部署本轮全部改动（含瘦身 exe）。

## A. pe_ttm/ps_ttm 每周自动回补（无人化收尾）

- 新模块 `aiq/data/valuation.py`：`fetch_valuation_akshare`（从 scripts/fetch_valuation.py 移入，单一实现）+ `backfill_recent`（断点续传：周内已更新的 symbol 跳过；新上市股只回补 400 天）。
- 调度接线四处：specs.py（`valuation_backfill: sun 22:30`，train executor 防并发）、jobs.py（APScheduler 映射 + 任务锁）、simple.py（fn_map）、config/schema 键。
- 生产调度器日志实证：`valuation_backfill(sun 22:30)` 已注册。
- scripts/fetch_valuation.py 改为复用包内函数（不再有第二份实现）。

## B. 工程清理 + config 收敛

- 删除 12 个死文件：3 个转发 stub（fetch_daily/init_db/train_models）、3 份重复 verify_fixes（其中 .cmd 带字面 \r\n 转义 bug）、2 个一次性审计脚本、train_rl/eval_rl_oos（RL 结论已归档）、factor_ic2/ic3（批次快照，git 历史可查）、bt_compare_result.json。
- **config 三层默认值 → 单层**：删除 `config.py` 的 `_DEFAULTS` 字典层（原 _DEFAULTS→yaml→schema 三层打架，死键 buy/sell_threshold 靠它借尸还魂）。现在 schema（pydantic）是唯一默认层，yaml 只覆盖显式值。test_config_cache 同步改为断言活键。

## C. exe 瘦身（-35%）

- `build/*.spec`：torch/torchvision/torchaudio/stable_baselines3/gymnasium/gym/shimmy 全链排除；删除 stable_baselines3 收集块、CUDA DLL 过滤块、torch CPU wheel 替换块（共 ~90 行 spec 手术）。
- 前提验证：`aiq.rl` 无任何活路径 import（cli/aggregate/stages 均不引用）。
- **产物：aiq-dashboard 433→279MB，aiq 414→256MB**。部署后 `aiq.exe status`/面板/调度器全部正常。

## D. 引擎敞口 parity（回测-实盘同构）

- 新模块 `aiq/signals/sizing.py`：`effective_sizing(cfg, regime, breadth)` 单一实现（regime position_frac/max_positions/max_frac + 熊市宽度 <40% 减半）。三处消费：AggregateStage（替换内联公式）、replay（随信号传引擎）、engine（新 dict 路径）。
- 引擎 dict 信号路径重写：**每只扁平 position_frac（非评分加权归一）、单只 max_frac 上限、总敞口=候选数×pf（候选稀疏日不再 pf×N 投满）、max_positions 用当日 regime 档（牛 10/熊 6）**。list 路径（ML-only 快速回测）保留旧口径（注释声明）。
- 测试 `tests/test_sizing_parity.py`（5 项）：helper 三档语义、稀疏日敞口 ≤ 候选数×pf、regime 档上限、pf=0 空仓门。
- **注意：replay 基线数字将因此变化（更保守、更接近实盘），旧数字不可比。**

## E. 特征增量计算（结论修正 + 真实收获）

- **修正认知**：按日期的增量计算早已存在（compute_features_cached = 缓存已算日期 + 新日期尾部 260+250 根窗口重算），每日重训路径一直受益。我此前路线图该项的描述有误。
- 真实收获 1：`tests/test_feature_incremental.py`（2 项）锁定"**增量追加 == 全量重算逐列一致**"——调试过程实证特征管线完全确定性且无前视（三轮"分歧"全部定位为测试数据生成器自身的随机流前缀不稳定，已修）。
- 真实收获 2：**nightly_pipeline 不再每周删特征缓存**——缓存 redesign 后存原始特征、情绪读取时后处理，删缓存是过时行为，每周白省 ~25 分钟全量重算。
- 负结果归档：进程池 workers=2 复现 `BrokenProcessPool`（worker 携带整块 bars payload 经 spawn 管道，本机 16GB 不可靠）——`feature_workers: 0` 维持正确；若未来要并行，需把任务粒度从"块"降到"小批 symbol"。
- 注意：缓存键含 incremental.py mtime——本轮改过污染清洗，下次训练将自然触发一次全量重算（正确行为）。

## 验证与部署

- pytest **175 passed**（+7：sizing 5 + feature_incremental 2）。
- 部署：瘦身双 exe + 新 config（含 valuation_backfill 键）+ 守卫 v2 沿用；`aiq.exe status`/面板 200/调度器作业清单（含新作业）验证通过。
- 建议周一观察：估值回补首个运行日为下周日 22:30；replay 新基线仍待跑（D 项后数字不可比）。
