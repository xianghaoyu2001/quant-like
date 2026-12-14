# AIQ 瘦身 + 提效方案（2026-10-27 夜间版 · 基于本人全程审计与实测）

> 与旧方案的区别：旧 `SLIM_PLAN_20260826.md` 只讲**打包体积/内存**；本方案基于今天全链路审计、
> 真实 cycle 日志、训练/评估计时、代码构成统计，给**代码瘦身 + 运行提效**两套清单，并标注每项风险与验收。
> 红线：① 不做大重写（本项目"看起来是 bug 却被回测证否"的案例 >10 次）；② 不删事故注释，只迁移到 docs。

---

## 1. 我的判断（先看这三句）

1. **代码大不是因为死代码多**——真·零引用符号只有 23 个 / 216 行（0.8%）。大在：**30% 是历史注释/docstring**、**近半数行数在 scripts+tests+research**。
2. **最贵的不是文件大小，是每次 cycle 的 6 分钟特征计算**：单次周期 8 分钟里 **6 分钟耗在特征阶段**，一天 4 次 ≈ 24 分钟纯 CPU；而日频特征当天算一次就够。
3. **最该先做的是"缓存 + 去重"，不是"删文件"**：提效（cycle 8min→2min、训练特征 34min 可复用、测试 315s→约 200s）+ 瘦身（评估脚本 8→2、注释迁 docs）两条线并行。

---

## 2. 实测基线（今天的数据，不是估计）

| 项 | 实测 | 来源 |
|---|---|---|
| 单次 cycle 总耗时 | **~8 分钟**（22:07:58 → 22:15:57） | dry-run3 日志 |
| ├ 快照+股票池 | 57s | 同上 |
| ├ 估值窗口加载 | 7s | 同上 |
| ├ 行业资金流 | 49s | 同上 |
| └ **特征计算**（行业动量/状态/逐股/估值合并） | **362s（占 75%）** | 22:09:51→22:15:53 |
| 训练：5 年特征表构建 | **2,048s（34 分钟）** | train_val.log |
| 训练：数据加载 | 82s | 同上 |
| 训练：CV+refit 拟合 | ~800s/次 × 5 次 | 服务器 load 60+ |
| 评估面板构建（5 年） | ~12 分钟 | t4 run |
| 全量测试 | **315s**（702 passed） | 本机 |
| 生产 DB | daily_bar 15.3M 行 / daily_valuation 6.7M / fund_flow 6.3M / fundamental 42.8万 | PRAGMA |
| DB 索引 | daily_bar/daily_valuation 有复合索引；**fundamental、fund_flow_daily 只有 autoindex** | PRAGMA |
| 代码构成 | aiq 25,558 行（代码 60% / 注释 12% / docstring 18% / 空行 11%）| AST 统计 |
| 脚本构成 | scripts 14,219 行(89) + research 6,126(77) + tests 11,234(101) | 统计 |

---

## 3. 提效清单（按收益排序）

### P1 ★★★ 日频特征快照缓存 —— cycle 8min → ~2min（最大收益）

- **问题**：日内 4 个周期（09:35/10:35/13:00/14:00）每天都把同一份"截至昨日收盘"的特征重算 4 次；盘中只有快照类特征会变。
- **做法**：`FeatureStage` 计算完成后落地 `cache/features_live_<asof>_<dv>_<contract>.pkl`（含列集指纹）；
  下一周期命中则直接读，只重算 `_add_snapshot_features`（盘中快照）+ 覆盖率门。
  失效条件：asof 变化 / data_version 变化 / FEATURE_CONTRACT_VERSION 变化 / daily_bar 最大日期变化 / 源指纹变化。
- **收益**：单次周期 6min→<1min（后 3 个周期），单日省 **~18 分钟 CPU**，且盘中改代码/重启后不必重算。
- **风险**：中低。缓存错了会喂旧特征 → 必须用"源数据指纹 + 契约版本 + asof"三重键，且命中时打 INFO 日志。
- **验收**：同一 asof 连跑 2 次 cycle，第 2 次日志出现 `特征缓存命中`、时长 <90s；两次的 recs 完全一致。

### P2 ★★ 训练特征缓存"按区间+按源指纹"分片 —— 34min 全量重算 → 增量

- **问题**：`compute_features_cached` 的指纹命中任何源变化（含 daily_valuation）就全量重算 34 分钟；
  今天修了 `f_turnover` 单位，就等于把 34 分钟重跑一次。
- **做法**：缓存拆成"历史段（≤上月最后交易日）"+"增量段（本月）"两级；只有增量段随新数据重算，
  历史段用内容指纹（每源一行 hash）校验，未变则复用。
- **收益**：日常重训特征阶段 34min → 3~5min（约 **-30 分钟/次**），周日自动重训更稳。
- **风险**：中。需保证拼接后与全量结果逐位一致（加一致性断言/测试）。
- **验收**：修复前后同一窗口特征矩阵 `np.array_equal`（float32 逐元素相等）+ 训练 ic 一致。

### P3 ★★ 测试网络隔离 —— 315s → 约 200s

- **问题**：`aiq/data/industry.py` 无外网时每次抓取要等超时（实测单测 15s），测试套件里多处触发。
- **做法**：conftest 注入 `AIQ_OFFLINE=1` 环境变量 → industry/provider 在 offline 下直接读库/返回空并 WARNING（生产不受影响）。
- **收益**：全量测试约 -35% 时间；CI/夜间回归更快，改动反馈更及时。
- **风险**：低（只影响测试路径）。
- **验收**：pytest 总时长下降且 702 passed。

### P4 ★ DB 索引补齐 —— 训练数据装配 82s 里的扫描部分

- **做法**：给 `fundamental(symbol, announce_date)`、`fund_flow_daily(symbol, trade_date)` 建覆盖索引；
  `paper_trade(profile, ts)`（小表，顺手）。
- **收益**：训练/回放的 data loading 更快（预计 -10~20s/次），评估面板构建也受益。
- **风险**：低（加索引不改语义；DB 增大约 100~200MB）。

### P5 ★ 评估面板持久化 + harness 固化

- **问题**：t4 的 `eval_lab.py` 是临时脚本（不在 repo），每次重建面板 12 分钟。
- **做法**：把 harness 收编为 `scripts/eval_model.py`（单模型/多模型/集成/配对 HAC 一体），面板缓存键含
  (日期区间, universe, 特征契约, 目标列) 指纹；已有 `panel_*.pkl` 复用。
- **收益**：同一面板的 A/B 从 12min → 15s（只推理）；新实验也统一口径。

### P6 ★ 周期内"估值/行业"只算一次

- **问题**：`_build_ind_mom`/`_build_ind_state` 每周期都查全市场 130 天数据（合计约 1 分钟）。
- **做法**：与 P1 同一份快照缓存一起落地（它们只依赖日线，日内不变）。

---

## 4. 瘦身清单（按"行数收益/风险"排序）

| # | 项 | 预计减少 | 风险 | 说明 |
|---|---|---|---|---|
| S1 | **注释史书迁移**：把函数内 5~30 行的"事故历史"压成 ≤3 行"为什么"，完整历史迁 `docs/LESSONS.md`（按模块索引）| **-3,500~5,000 行（aiq 的 14~20%）** | 中（需逐文件 review + 全量测试）| 只迁移不删除；优先 5 个大文件 |
| S2 | **评估脚本 8→2**：eval_ab/eval_oos/eval_windows/eval_model_quality/eval_single_model/eval_model_knobs/eval_meta/eval_mh_weighted → `eval_model.py` + `eval_portfolio.py`（旧名留薄 CLI 兼容）| -1,200 行 | 中 | 顺带统一成本/HAC/口径（今天已修过一部分） |
| S3 | **Stage 样板合并**：14 个 stage 的 `run()` 模板抽到 `_shared` 执行器 | -300 行 | 低 | |
| S4 | **删 23 个零引用符号** | -216 行 | 低 | 已在 `lab/deadcode.json` 列清单 |
| S5 | **归档零引用脚本**（已完成）| 68 文件 / -4,975 行活跃面 | 已做 | `scripts/archive/`、`research/archive/` + MANIFEST |
| S6 | **config_schema 死键删除**（10 个 signals 死键）+ 文档同步 | -60 行 | 低 | 今天已加"显式设置即 WARNING"，下一步直接删 |
| S7 | **删过期兼容分支**：`include_legacy_cs`/`_add_legacy_cross_sectional`（旧模型已全部退役）、`legacy_compat_models` 空清单 | -150 行 | 中低 | 需确认注册表无 2026-08 前模型在用 |

**合计**：aiq 减少 **4,000~5,500 行（16~22%）**，脚本减少 1,200 行，活跃文件再减 ~10%。

---

## 5. 执行批次

| 批次 | 内容 | 预计工时 | 验收 |
|---|---|---|---|
| **今晚（可立即做）** | P3 测试网络隔离；S4 删 23 个死符号；S6 删 10 个死键 | 1~1.5h | pytest 702 passed、preflight PASS、测试时长下降 |
| **明天** | P1 日频特征缓存（最大提效）；P4 DB 索引 | 2~3h | 两次 cycle 结果一致、第 2 次 <90s |
| **明天夜间** | S1 注释迁移第 1 批（features/pipeline.py、ml/lgb_model.py）| 2~3h | 逐文件 diff review + 全量测试 |
| **本周** | P2 训练缓存分片；S2 评估脚本合并；S3 Stage 样板；P5 harness 收编 | 各 1~2h | 各自验收 |
| **暂不做** | 大重写/换框架、删 llm/rl 模块 | — | — |

---

## 6. 验收命令（每批改动后必跑）

```powershell
cd E:\ai-quant
$env:PYTHONPATH='E:\ai-quant'; $env:AIQ_CONFIG='E:\aiq-portable\config\config.yaml'
& 'D:\ai-quant-data\venv\Scripts\python.exe' -m pytest tests -q              # 必须 702 passed
& 'D:\ai-quant-data\venv\Scripts\python.exe' scripts\preflight_audit_fixes.py --strict
# 提效基线对比（cycle 时长）
Measure-Command { & 'E:\aiq-portable\aiq.exe' cycle --dry-run --force }
# 行数看板
(Get-ChildItem aiq -Recurse -Filter *.py | Get-Content | Measure-Object -Line).Lines
```
