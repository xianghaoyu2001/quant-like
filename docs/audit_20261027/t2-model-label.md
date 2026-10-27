# t2-model-label 审计报告：标签构造 + 训练/验证/评估科学性

> 审计对象（只读）：`E:\ai-quant` @ 工作区（md5 与服务器 /home/xianghaoyu/ai-quant 的 `aiq/ml/labels.py`、`aiq/ml/lgb_model.py`、`aiq/pipeline/train.py` 完全一致）
> 生产：`E:\aiq-portable`（exe mtime 2026-10-27 19:22；DB `E:\aiq-portable\data\aiq.db`）
> 服务器：fox-c03，DB /home/xianghaoyu/aiq-data/aiq.db（v1 日线 2020-01-02..2026-10-26，7,755,655 行）
> 在役模型：`lgb_20261027_133140_main`（107 特征 / 3 seed / 各 200 棵 / auto_ensemble_k=3）
> 复现脚本：服务器 `/home/xianghaoyu/aiq-lab/t2_*.py`（只读 DB + 只写 ~/aiq-lab），本机 `E:\西西弗斯\lab\t2_*.py`
> 时间：2026-10-27 19:45–20:30（服务器 load 28→42）

---

## 0. TL;DR（先看这 6 条）

1. **【P0·部署阻断】** 新兼容门读 `metrics.feature_contract_version`，但训练只把该字段写进 **artifact**、**从未写进 metrics**（`lgb_model.py:935` vs `stages/ml.py:92-100`）。实测 `model_compat(生产模型 metrics) = (False, ['缺 feature_contract_version'])`。若用当前源码重建 exe → 所有模型被判不兼容 → MlStage `CycleFatal` 每周期失败。**而 19:33 的实盘日志仍成功用模型 → 正在跑的 exe 与 repo 源码不一致**（2026-10-27 的兼容门修复未生效）。这条需要立刻由 Lead 处置（要么补 metrics 字段，要么确认 exe 回滚）。
2. **【P1·alpha 最大杠杆】** 在役模型 `train_end_date=2025-11-20`，库内数据到 2026-10-26 → **223 个交易日（约 11 个月，含 sample_decay 权重最高的窗口）从未进入任何部署模型**。原因是 `refit_full` 排除 test 段（`train.py:1166-1281`），而 `train_on_all`/`deploy_refit_all` 默认 false（`config_schema.py:154,175`）。这不是 bug，是当前评测/部署分离协议的代价，也是"准确率能否更高"最直接的杠杆。
3. **【P1·回测/回放高估】** `walk_forward._buffer_available` 只要求 `train_end_date+1 交易日`（`walk_forward.py:33-47`，注释明确"不再等 h 日"），但 `train_end_date` 是**特征日**，最后一批训练样本的标签要到 `train_end+h+1` 交易日才成熟。实测：2026-01-01..2026-10-26 回放窗 194 个交易日中 **56 天（28.9%）** 使用的模型其训练标签尚未成熟（最多提前 20 日）——回测/回放存在结构性 look-ahead，alpha 被高估。
4. **【P1·评估失真】** valid 集三重使用（早停 argmax / `ic_valid` 报告 / `auc_fit` 质量门）。50 个模型实测：`ic_valid − ic_test` 均值 **+0.0191**、中位 **+0.0314**；CV 的 `ic_mean − ic_test_mean` 均值 **+0.0409**、中位 +0.0297。即注册 IC 里约 1/5~1/4 是"选择+窗口"乐观值。且注册的 `ic_test` 属于**选择模型**（早停 19~50 棵），部署的是固定 200 棵 → `ic_test_refit − ic_test` 均值 **+0.0269**（n=22）。
5. **【P2·元数据】** 在役模型 `label_terminal_date=2025-06-27`，正确值应为 **2025-12-19**（train_end 2025-11-20 + 21 根 bar）。根因**不是 no-op fix**：train.py 的 full_df 版本 mtime=**19:08**，而模型训练于 **12:58–14:33**（旧版代码用了子集 tr）；当前代码实测输出 2025-12-19。但这条脏数据仍在 DB 里，`scripts/full_audit.py:291` 会当"训练标签终点"报告。
6. **【结论·目标函数】** 二分类 logloss **不是**理论最优排序代理，但**是已被生产管线实测验证的最优目标**：同切分/特征/树数下 continuous(winsorized MSE) `ic_test=0.0982` vs binary `0.1107`（−11%）；星轨历史 `raw_cont` −41%（t=−3.75）、`rank_cont` −0.0032（t=−1.50）。**LambdaRank 从未在生产管线实测**（results/ 无 ranker 变体；唯一证据来自 `research/eval_objectives.py` 这个不 replica 生产的简化 harness），`use_ranker=false` 的"被判负"只有简化 harness + 代码互斥（`lgb_model.py:472-473` 对 binary_median 直接 raise），**口径不公平**。真正没对齐的不是损失函数，而是**标签阈值（50% 中位）与实际决策（全市场 top-5/4000=0.12%）错位**。

---

## 1. 问题表

> 严重度：P0=错误交易/系统性错误结论；P1=显著降低 alpha 或让评估失真；P2=局部/低概率/代码质量。
> 影响链条写法：训练 → 推理 → 回测/回放 → 实盘。

| # | file:line | 严重度 | 影响链条 | 证据（命令 + 数字） | 修复建议 | 预期收益 |
|---|---|---|---|---|---|---|
| R1 | `aiq/ml/lgb_model.py:935`（只写 artifact）+ `aiq/pipeline/train.py:783-812`（metrics 无此键）+ `aiq/pipeline/stages/ml.py:92-100`（读 metrics） | **P0（部署阻断）** | 训练→推理：当前源码重建 exe 后，MlStage 对每个模型返回 `缺 feature_contract_version` → `_screen_latest` 回退扫描 12 条也全不合格 → `CycleFatal`，ML 每周期失败（fail-closed）。**现状 exe 未含该检查才没炸** → "改代码≠生效"的又一例 | 服务器 `t2_compat.py`：`model_compat(prod metrics, cfg,'v1') = (False, ['缺 feature_contract_version'])`；`has fcv in metrics: False`（56 个 metrics 键）。生产日志 19:33:54 成功推理 `lgb_20261027_133140_main` | 在 `lgb_model.train` 的 metrics 里加 `feature_contract_version=_contract_ver()`（一行），或 `model_compat` 回退读 artifact；并加回归测试（"注册 metrics 必含 compat 字段"）。同时核对 exe 构建 SHA/源码 mtime（AGENTS.md 铁律③） | 修复前不可重建 exe；修复后恢复 2026-10-27 的"不兼容模型不得入实盘"保护 |
| R2 | `aiq/pipeline/train.py:891-900`（三段切分）、`:1121-1283`（refit 排除 test）、`config_schema.py:172-175`（train_on_all 默认 false） | **P1** | 训练→推理→实盘：部署模型只见过 2021-09-27..2025-11-20；2025-11-21..2026-10-26 的 223 个交易日（8.7% 日历、**权重最高的近端样本**）不进模型。每周重训只是换同一份老数据的不同噪声 | 服务器 `t2_probe2.py/t2_probe5.py`：DB max=2026-10-26，prod `train_end_date=2025-11-20`，`td_between(train_end,callmax)=223`；test 段（2026-01-20..2026-09-17，162 日）只评分后丢弃 | 生产更新走 `train_on_all=true`（研究评估另走 `deploy_refit_all` 的 `_eval` 产物）；见 §2 候选 1 的**可验证**模拟 A/B 方案（先用数据截止 2026-07-31 训、在 2026-08..10 上 OOS 对比） | 近端 8 个月样本 + decay 权重 100% 段入模；历史账本 (OPTIMIZATION_LEDGER) 已实测 decay365 比 decay180 高 +23%（star），延长窗口方向正确 |
| R3 | `aiq/ml/walk_forward.py:33-47`（`_buffer_available` 只看 next_trade_date）、`:50-69`；`aiq/pipeline/backtest.py:77`、`aiq/pipeline/replay.py:373`（`models_timeline(include_retired=True)`） | **P1** | 回测/回放：评估语义 `allow_future_trained=True` 时，模型从 train_end+1 起被使用，但其训练标签到 train_end+h+1 才成熟 → 每个模型切换点前 h=20 个交易日的决策"见过"该窗口结果。实测 2026 回放窗 194 日 → **56 日(28.9%)** 受影响（by model: lgb_20260910_202625 21d、lgb_20261026_212514_main 20d、…） | `t2_probe6.py`：按 `model_for_date` 语义逐日选模型并比较 `label_exit=train_end+21` | `_buffer_available` 改用 `max(train_end+1, label_terminal)`（或 train_end+(h+1) 交易日）；`label_terminal` 依据 `metrics.label_terminal_date`（先修 R5）；对 `deploy_has_independent_oos=False` 的模型（212514 是 trained_on_test=True）直接禁止进入回放 | 回测/回放 alpha 去偏；replay 结论将更接近实盘。预计把当前虚高部分挤掉（量级需 A/B 前后各跑一次 replay） |
| R4 | `aiq/pipeline/train.py:52-71`（valid/test 内部切分）、`:895-900`、`lgb_model.py:679-680`（早停）、`:753-757`（ic_valid 报告）、`:839-874`（auc_fit 质量门）；`train.py:157-235`（质量门） | **P1** | 训练→评估→模型选择：valid 只 141 日，同时做 ①3000 棵里 argmax 早停 ②注册 `ic_valid` ③`auc_fit`/min_auc 门 ④（若开）校准器拟合 → 报告 IC 上偏 | `t2_probe5.py`（n=50）：`ic_valid−ic_test` mean **+0.0191**/median **+0.0314**；`cv.ic_mean−cv.ic_test_mean` mean **+0.0409**；prod model：ic_valid 0.1370(141d) vs ic_test 0.1157(162d)。`ic_test_refit−ic_test` mean **+0.0269**（部署 200 棵 > 选择模型 19~50 棵） | ① 报告/决策一律以 `ic_test_refit`（部署文件真实 OOS）为准，`ic_valid` 只作"选择后乐观值"；② valid 只做早停，另留 final holdout 或 nested CV；③ 质量门 IC 改看 `ic_test_refit`，`min_test_days` 设 60；④ metrics 增加显式 `eval_protocol` 语义说明 | 消除代际比较的分辨力损失（历史上"IC 0.118 vs 0.1224"类结论不可靠）；让"选模型"与"部署模型"口径一致 |
| R5 | `aiq/pipeline/train.py:1217-1235`（label_terminal 计算）、注册值在 `model_registry.metrics_json`；消费方 `scripts/full_audit.py:291` | **P2**（元数据可信度） | 训练→审计/运维：在役模型记 `label_terminal_date=2025-06-27`，比 train_end 还早 5 个月，物理不可能；任何"标签是否成熟/OOS 起点"审计都会被误导 | `ls -la --time-style=full-iso`：train.py mtime **19:08**，labels.py 12:39；训练日志 mtime **14:33**（datafix_v3 用时 5700s → 12:58 启动）。`t2_probe3.py` 用当前代码对真实 bars 复现同一段逻辑 → `_mx=2025-12-19`（=train_end 2025-11-20 + 21 bar），正确 | 无需改代码（当前版本已正确）；**重训一次即修正**。短期：把 `label_terminal_date` 标为 "generated_by: code@>=19:08"，DB 里旧值在审计脚本里按 `train_end+h+1 交易日` 重算而非信任；补一条回归测试（label_terminal > train_end + h 交易日） | 元数据可信；R3 的修复依赖它 |
| R6 | `aiq/ml/lgb_model.py:753-771`（ic_valid/ic_test 均来自同一 art）+ `train.py:1236-1277`（回灌后 metrics 继承 + ic_test_refit） | **P1（口径）** | 训练→注册→模型选择：DB 里 `ic_test` 是"选择模型"（3000 棵早停 19~50 棵）的成绩，不是部署文件（固定 200 棵）的；两者实测差 +0.027（部署更好）。任何拿 `ic_test` 比"部署树数"的结论都是错的（AGENTS.md §4① 已记录同一坑，但字段名仍具误导性） | prod：`best_iteration_by_seed=[46,103,50]`、`refit_n_estimators=200`、`selection_best_iteration=50`、`ic_test=0.1157`、`ic_test_refit=0.1349`；`t2_probe5.py` 22 模型均值 +0.0269 | 注册时以 `ic_test_refit` 为准并改键名（如 `ic_test_deployed`）；`ic_test` 改名 `ic_test_selection_model`；quality gate 改看 deployed 指标；加契约测试 | 模型对比不再张冠李戴；质量门将评估真实部署文件 |
| R7 | `aiq/pipeline/train.py:74-118`（`_walk_forward_metrics` 调 `lgb_model.train` 未传 `sample_halflife_days/calibrate/monotone_caps/median_group_min_size`） | **P2** | 训练→评估：CV 报告（写进 metrics.cv）是"无时间衰减、n_seeds=1、median_group=5"的模型成绩，而生产 main 轨用 decay=365 → 两者不是同一个模型（5 年窗口首尾权重差 32 倍）。star 轨 `label_min_group=3` 也未进 CV | 代码：`train.py:110-118` 参数列表 vs `lgb_model.train:326-347` 默认值；`train.py:992-1000` 调用处 | CV 调用透传 `sample_halflife_days=_label_min_group` 等全部 `_fit_kw`（抽公共 kwargs dict）；或明确把 cv 标为"辅助口径" | 让 CV IC 与部署模型同源（配合 R4 后所有 A/B 可信） |
| R8 | `aiq/ml/lgb_model.py:826-837`（`auc_y_buy` 用 label_col=`y_buy_q`，绝对收益 top20%） | **P2** | 训练→诊断：行业中性模型的 `auc_y_buy` 实测 **0.4616（<0.5）**，字段名却像"买入 AUC"，下游/面板若展示会误判模型"反向" | prod metrics：`auc_fit=0.5657`, `auc_y_buy=0.4616`, `auc_label_col=y_buy_q` | 改名 `auc_absolute_top20` 并加 `diagnostic_only: true`；或直接不再注册该字段 | 防止把异源诊断当质量指标（2026-10-23 已因此误拒 6 小时重训一次） |
| R9 | `train.py:157-235`（`_quality_gate`）、`config.yaml:48-52` | **P2** | 训练→注册：min_ic=0.02 / min_auc=0.50 / min_best=1 都远低于实测（ic_test 0.10-0.14、auc_fit 0.56），门只在"完全崩坏"时拦；`min_test_days` 默认 0 且 config 未设 → 5 天 IC 的模型也能上线 | 代码 + prod metrics；`t2_probe5.py` test_days ∈ {99,162} | 设 `ml.min_test_days: 60`；min_ic 提到 0.05；门用 deployed 指标（见 R6） | 防止"小样本偶发高 IC"进生产 |
| R10 | `config.yaml:39`（drop_features_extra 含 f_is_688/f_is_300）+ `train.py:719-730`（(date,industry) 行业中性）+ `config.yaml:27`（train_boards=[] 全A训练） | **P2**（潜在 P1） | 训练→推理：2026-10-26 改为"全 A 股训练、主板交易"后，`f_is_688/f_is_300` 不再是"轨内常数"（dedup 的原始理由失效）；且行业中性均值把 20cm（科创/创业）与 10cm（主板）混在同一 (date,industry) 组，主板样本的标签含 20cm 股票的行业均值污染 | `t2_probe3.py`：train 窗口样本池 4397 只 = 主板 3141 + 科创 584 + 创业 1360 + 北交所 262（主板行占 67.6%）；prod artifact cols 里 `has f_is_688: False / f_is_300: False`；训练行数 3,441,627 = 全 A 口径（主板独占口径约 2.45M） | ① 恢复 f_is_688/f_is_300（或加 `board` 类别列），② 行业中性分组键改 `["date","board","f_industry_code"]`（C_ml.md §6.3 方案 C），③ 二值化分组键同步改 | 标签噪声下降；模型能区分 20cm/10cm 制度；预期 IC +0.002~0.005（需 A/B 验证） |
| R11 | `aiq/ml/lgb_model.py:202-240`（`_daily_ic_stats` 默认 min_group=10）vs `:672-674`（早停 feval min_group=30） | **P2** | 训练→评估：注册 IC 与早停 IC 的"有效日"口径不同（10 vs 30 只），注册 IC 会包含截面极小日 | 代码 | 统一 min_group=30（或全部 10）并写进 metrics | 口径一致，避免 R4 之外的第二个"两个都叫 IC"问题 |
| R12 | `aiq/pipeline/train.py:1186-1209`（train_on_all） | **P2（latent，启用前必修）** | 训练→注册：`full_df=tr+va+tst` 后仍对 `tst` 计算 `_cross_label_ic` 并写 `ic_test_refit` + `ic_test_is_for_deployed_file=True` → **test 已在训练集**，该 IC 是样本内，两个 flag 会让人误读 | 代码 `train.py:1259-1277`；同条 metrics 有 `trained_on_test=True`、`deploy_has_independent_oos=False` 可对冲但不够 | 当 `_use_test=True` 时：不写 `ic_test_refit`，或改键 `ic_test_insample` 并置 flag False；加测试 | 防止启用后出现假 OOS 数字（AGENTS.md 明示该分支有口径 bug） |
| R13 | `aiq/pipeline/train.py:1305-1376`（deploy_refit_all） | **P2（latent）** | 训练→部署：`_all_df=tr+va+tst` 后 `lgb_model.train(_all_df, va, ...)`：va 在训练集内 → ①`early_stopping_rounds=None` 所以无早停污染；②`calibrate_prob=true` 时 isotonic 在 va（训练内）拟合 → 校准器过拟合并随部署 artifact 保存；③`cols=dropna_cols(_all_df)` 与评估产物（tr+va）**可能列集不同**，部署文件 n_features 与注册 metrics 的 n_features 可能不一致且无断言 | 代码：`train.py:1345-1353`（_all_df, va）；`lgb_model.py:339,886-912`；无任何运行时断言 | ① 若 calibrate，拟合集用独立段或禁用；② 部署产物注册时记录 `deployed_n_features` 并断言 == cols 数；③ 强制部署 cols = eval artifact cols；④ 加测试（当前 tests/test_train_refit.py:483 只测产物数量） | 启用前消除 3 个口径陷阱 |
| R14 | `aiq/ml/cv.py:27-37`、`train.py:895-900` | **P3（无需改）** | 训练：purge 被扣两次，实际间隔 = 41 个"缺日"（index 差 41）> 需要 22（h+2）→ 多让出约 19 天/边界（2 边界 + CV 折 ≈ 浪费 3~4% 样本） | `t2_probe2.py`：train 2021-09-27..2025-02-25(824d)/valid 2025-04-24..2025-11-20(141d)/test 2026-01-20..2026-09-17(162d)，`gap=40 缺日`；CV(2 折) 每折 gap=41 | 保持现状（安全）；若为省样本改，必须按 `h+1` 且只扣一次（C_ml.md P1-5），否则回退成泄漏 | 无需 |
| R15 | `aiq/ml/labels.py:354-514,521-652`（triple-barrier 已实现）+ `train.py:626-649`（label_mode 接线）+ config `label_mode` 未设=forward | **P3（已被否证，勿重复）** | 训练：标签假设"持有 20 日不动"，实盘有 stop_loss 8%/trailing 20%/time_stop 20 → 分布错配；但 ledger 2026-10-24 已实测 tb 变体 IC −0.010 退化 → 否决 | `OPTIMIZATION_LEDGER_20261024.md` §二（tb 行） | 不再单独做 tb；若要再做，屏障参数必须对齐实盘（up=trailing 20% 动态、dn=8% 收盘口径），并用 eval_ab 净 alpha 判定 | — |
| R16 | `aiq/ml/lgb_model.py:582-717`（n_seeds 循环）+ 生产 artifact | **P3（说明）** | 训练→推理：3 seed 是**真实不同**的模型（seed 42/43/44），但预测相关极高：seed0-1 **0.9957**、seed0-2 **0.9961**、seed1-2 **0.9878**（162 天面板 507,813 行）→ 集成分散噪声能力有限；ledger 实测减到 1 seed 更差（t=−2.92），故保留合理，但"3 倍训练换 ~0.4% 预测差异"性价比低 | `t2_seed_gain.py` | 保留 3 seed（有实测支撑）；若要省算力，优先砍 CV 重复训练而不是 seed | 训练时间 |
| R17 | `aiq/ml/tuning.py:113-118`（LGBMRegressor + 混池 spearman 早停）+ 简化数据（800 只、compute_features_bulk 无 industry/population、target=ret_fwd_excess） | **P3（dead config）** | 训练：若有人打开 `ml.tune.enabled`，调参目标（混池 spearman）与生产（逐日 rank IC + 二值中位数标签 + 行业中性 + 时间衰减）完全不同 → 搜出的参数不可移植 | `config.yaml:72-74` enabled=false | 保持关闭；若开启，先把 objective 改成生产同口径（daily rank IC on industry-neutral binary label） | — |

### 已核对为正确 / 不要再改的点（本轮复核）

- **P0-1 行业中性二值化已真正落地**：`labels.binary_median_label`（`labels.py:96-189`）分组键 `["date","f_industry_code"]`，组内 <5 回退当日全市场中位数（prod `median_group.fallback_share=3.2%`），并且 train/valid 用同一函数（`lgb_model.py:517-534`）；并列样本用 (symbol,date) 确定性哈希均分（可复现）。旧审计的"n=1→97.6% 正例"偏差已消除。
- **标签口径与成交时序一致**：`close[t+1+h]/open[t+1]-1-cost`（`labels.py:20-90`），入场日 volume>0 可交易性过滤已加（`:49-53`）；除权双守卫（gap>21%、持有窗 |日收益|>21%）与核宽 h 对齐；`ret_fwd_excess`/`ret_fwd_ind_neutral` 均为**逐日截面**统计，无跨期泄漏；test 段用独立段内中位数二值化（不学参数）。
- **主切分与 CV 都有 purge + embargo**，且实际比需要更保守（R14）；**test 段从不参与 fit/早停/校准**（`train.py:1152-1154` 传 test_df 只预测一次；`lgb_model.py:762-771`）。受控实验（§4）实测"去掉 purge 会让验证窗 IC 虚高 +0.038"——现行 purge 是**必要且不算过度**的。
- **"主切分内部再切 valid/test"没有泄漏**：`_split_valid_test` 两侧各让 h 日，valid 标签终点（最后一次 valid 决策 2025-11-20 → 2025-12-19）早于 test 起点 2026-01-20（差 20+ 交易日）；这也是 R3 必须修回测门的同一个物理约束。
- **早停指标正确**：`metric="None"` + `first_metric_only=True` + 自定义逐日 rank IC feval（`lgb_model.py:640-680`），避免 binary_logloss 抢早停。
- **类别列编码训练/推理同源**（`cat_categories` 固化 + `industry_map` 重算，`lgb_model.py:556-570,1107-1120`）；scaler 只在 train fit、排除 f_industry_code、clip±3 双侧一致。
- **样本时间衰减实现正确**：`_time_decay_weights`（`lgb_model.py:171-178`）按自然日 `dt=(t_max-date).days`、`w=exp(-ln2·dt/365)`，训练集 5 年窗首尾权重 0.031:1.0；ledger 已实测 365 为甜点（180 −23% / 730 −11%，star）。
- **HAC 评估已实现且正确**（`eval_holdout.py:96-115,226-288,432-458`）：Newey-West lag=20、逐日配对、topk_alpha 先排序后查收益（不因未来缺失让位）——A/B 工具链是可信的，问题在**训练侧指标**（R4/R6）。
- **多 seed 抽样是真实随机的**（seed 42/43/44；R16 给出相关度），不是重复同一模型；"同配置同数据重跑完全相同"指的是**单次重跑**，两者不矛盾。
- **特征重要性/类别正则确实压住了行业码记忆**：在役 200 棵模型 `f_industry_code` gain **12.99%**（旧审计 30~44%），行业类 9 列合计 21.58%；`cat_smooth=100/max_cat_threshold=8/min_data_per_group=200` 经 `**lgb_params` splat 真实生效（非死键）。
- **prediction 表只有 2026-07-30..2026-10-23（231,563 行/28 版本）** → 只有 ~22 个 h=20 可用决策日；`meta_label.py` 的诚实 walk-forward 需要 ≥ h+min_train_days+1 天，当前**不可能**产出结论（这是它"从未评估"的客观原因，不是没做）。

---

## 2. 「提准确率」候选改造清单（按 预期增益/实施风险 排序）

> 判定口径（沿用 `eval_holdout.py` 与 ledger，先定好防事后挑数据）：
> ① 同一面板、0 缺列、`check_oos` 通过；② 主判据 = 净 top-K alpha 逐日配对 **HAC t ≥ 2.5**（Bonferroni 后）；③ 三段（各 ~54 天）Δalpha **全部同向**；④ IC 作为辅判据；⑤ 预测逐日相关 >0.95 视为等价、不做结论。

### 候选 1（第一优先，预期 alpha 最大、风险最低）：把近端 8~11 个月数据纳入部署模型
- 做法：生产更新启用 `ml.train_on_all=true`（test 并入 refit），研究评估单独用 `deploy_refit_all=true` 产 `_eval` 产物（诚实 OOS 保留给 A/B）；或折中：refit 用 train+valid+test 的**后 60%**，前 40% test 留作每代诚实 OOS。
- 预期：把 223 个交易日（其中 2026 年 1-10 月的行情风格与训练窗截然不同）与 sample_decay 权重 100% 段带入模型；这是唯一"不改变模型假设、只补信息"的改动。
- 怎么验证（无需等待未来数据）：
  1. 模拟 A/B：用同一代码，把数据 end 设为 **2026-07-31**，分别训 A（现状 refit 排除 test）与 B（train_on_all），然后在 **2026-08-01..2026-10-26**（两者都没见过的未来 60 个交易日）上用 `eval_ab` 比较净 top-K alpha（HAC t）+ IC。
  2. 用现成 162 天面板验证"数据量→alpha"单调性（若 B 在模拟 OOS 更好，再上线）。
  3. 上线后前 4 周用 prediction 表逐日 IC 监控。
- 风险：低（1 个配置开关 + 指标口径；必须先修 R12 的假 OOS flag）。

### 候选 2（第二优先，直接对齐决策）：Top-K 分位标签替代 50% 中位标签
- 诊断：logloss 在"是否高于中位数"这个 50/50 阈值上等权优化，而实盘只买全市场 top-5/4000（0.12%）；REVIEW_20261023 已实测"完整口径 IC 0.17、十分位单调 1.00、top-K 净 alpha 只有 +2.36%"——**模型排得对方向但挑不出大赢家**，正是阈值/幅度信息缺失。
- 做法：新增 `fit_labels=quantile`，阈值 = 当日截面（或 (date,industry)）**top q%**（建议 q=5~10%，正例 17~34 万仍充足）；其余管线不动（二值化分组、早停 feval、auc_fit 同源保持不变）。注意：不要用 `y_buy_q`（绝对收益 top20%）直接训练——那是市场/行业 beta 标签，2026-10-23 已因此误拒模型。
- 预期：IC 可能降（正例更偏尾部、噪声更大），但**净 top-K alpha 与胜率上升**——以 alpha 为判据。
- 怎么验证：`server_grid.py --set ml.fit_labels=quantile --set ml.label_quantile=0.05`（2 个 q 值 ≈ 2×95 分钟）→ `eval_ab`（净 alpha paired HAC t、三段同向、缺列 0、与基线预测相关 <0.95）→ 取 alpha t 最大且三段同向者。

### 候选 3（第三优先，代码已就绪但从未评估）：meta-labeling 二级模型
- 做法：一级模型只做候选生成（top 5-10%，或前 K×3），二级模型在候选池内预测"这笔是否跑赢当池基准"（`aiq/ml/meta_label.py` 已完整实现：`expanding_group_folds` 带 purge、`evaluate_walk_forward` 报净 alpha + 配对检验、`paired_compare`）；训练/评估按**决策日**分组做 purged walk-forward。
- 前置（关键）：prediction 表历史不够（只有 22 个 h=20 可用日），**必须先回填 5 年 walk-forward 预测**——用历史模型在 2021-09..2026-09 全历史上逐日打分（全市场 ~5,000 只 × 1,200 日 ≈ 6M 行，`lgb_model.predict` 很快，可用 eval_panel 同款缓存特征省时间）。
- 预期：直接优化"下不下注"，理论上对最终收益贡献 > 任何 IC 提升；但二级样本高度相关/易过拟合，必须严格 purged OOS。
- 怎么验证：`meta_label.evaluate_walk_forward` 报的净 top-K alpha 配对 HAC t ≥ 2.5 且三段同向；同时要求"二级不降低入选数/换手"（与生产风控兼容）。

### 候选 4（低成本 A/B，先补口径再测）：LambdaRank 生产管线对照
- 说明：`use_ranker` 与 `fit_labels=binary_median` 互斥（`lgb_model.py:472-473` 直接 raise），所以历史上从未在生产管线上公平比较过 ranker；唯一证据是 `research/eval_objectives.py`（无 scaler/clip/category、标签=date 中位数、无 purge 的简化 harness）。
- 做法：`--set ml.use_ranker=true --set ml.fit_labels=continuous --set ml.label_transform=raw`（label=`ret_fwd_ind_neutral`，group=date，5 档 label_gain，树数固定 200），训 1 版 ≈95 分钟。
- 判据：IC 持平或 +，**且**净 top-K alpha HAC t > 0 才考虑；否则维持 binary。预期：小、方向不确定。
- 风险：低（配置级）；但 `use_ranker` 路径长期未在产线跑，需先跑测试（`tests/` 有 ranker 相关单测）。

### 候选 5（标签噪声，配套 R10）：行业×板块双层中性化 + 恢复板块哑变量
- 做法：`(date, board, f_industry_code)` 组内去均值（C_ml.md §6.3 方案 C），并恢复 `f_is_688/f_is_300`（全 A 训练下不再常数）。
- 预期：主板标签不再被 20cm 股票行业均值污染；IC +0.002~0.005（估）。
- 验证：`--set ml.drop_features_extra=[]` + 分组键改动（需 1 行代码）→ 2 版 ×95 分钟 + eval_ab。

### 候选 6（不产生 alpha，但防止继续选错模型）：评估协议升级
- 注册/比较一律用 `ic_test_refit`（部署文件真实 OOS）；`min_test_days=60`；`min_ic` 0.05；metrics 键改名区分 selection/deployed；`ic_valid` 只作诊断。配套修 R4/R6/R7。
- 这是所有 A/B 结论可信的前置（历史多个"看起来有效"的结论都建立在 `ic_valid` 或被污染口径上）。

### 明确不建议再走（已被数据否证）
- LambdaRank 之外的换目标族：continuous regression (−11% IC)、rank_pct+continuous（−0.0032, t=−1.50）、raw_cont 星轨 −41%；
- 多周期集成（h=5/10/20 稀释：combo 0.0704 < h20 单独 0.0779，ledger 已测）；
- 删 f_industry_code / 再删高相关列（dedup2 主板 −3.7%、星 −21%）；
- 两融/北向/新高因子族（两轨均否决，ledger §二）；
- 主动择时/高位抛售/RL（历史多轮否证）。

---

## 3. 逐条回答任务清单（a–g + Lead 三线索）

**a. 目标函数（logloss vs 排序）**：见 §0-6 与候选 2/4。补充：二值化本身是**listwise 相对标签**（按当日/行业横截面中位数），不是逐样本绝对收益，所以"pointwise vs listwise"的错配比字面上小；真正的错配是**阈值分位**（50% vs top-0.12% 决策）。证据：`t2_probe5.py` 与 server results `main__raw_cont.json`（ic_test 0.0982 vs base_bin 0.1107）。

**b. 标签重叠与 CV 泄漏**：**有 purge+embargo，且比需要更保守**。主切分：train 2021-09-27..2025-02-25 / valid 2025-04-24..2025-11-20 / test 2026-01-20..2026-09-17，两处边界各缺 40 个交易日（index 差 41，需要 ≥ h+2=22）→ 训练标签终点（最后一次决策 2025-02-25 → 2025-03-26）远早于 valid 起点；CV 2 折/4 折每折 gap 同样 41。**当前 CV IC 没有 purge 不足导致的泄漏**；R3 的泄漏在**回测/回放的模型可用性门**（另一处，28.9% 回放日），不是 CV。**"去掉 purge 会高估多少"已实测**（§4 受控实验）：同训练天数、B 窗口后移 h 使标签覆盖测试前 h 日，DiD 干净窗控制 → 去 purge 的验证窗 IC 虚高 **+0.0381**（W1 +0.0189 − W2(−0.0192)），相对生产 IC 0.10~0.14 是 27%~38%。
**c. valid 三重使用**：见 R4。数字：ic_valid−ic_test ≈ +0.019~+0.031；部署模型（200 棵）在 test 上反而比选择模型高 +0.027（说明选择模型的树数被早停压到 19~50 棵）。refit 后最终模型**没有见过 test**（`train.py:1119-1121,1196-1198`：默认 `train_on_all=False` → full_df=tr+va；test 只做一次预测）。
**d. 多 seed 多样性**：seed 42/43/44 是真实不同的模型；预测 pairwise Spearman 0.9957/0.9961/0.9878（162 天、507,813 行实测）→ 多样性很小但非零；ledger 实测 nseed1 更差（t=−2.92），保留 3 seed 有据。不存在"重复同一模型"。
**e. 样本权重**：实现正确（自然日、t_max 相对、halflife=365；5 年窗首尾权重 0.031:1.0）。截面正例率问题已被 P0-1 修复（按 (date,industry) 中位数后组内正例率≈50%，fallback 3.2%）；无需再加正例率权重。小瑕疵：CV 未使用 sample_weight（R7）。
**f. 指标口径**：IC = **逐日截面 Spearman**（`_daily_ic_series`）；ic_test 是选择模型口径、ic_test_refit 是部署文件口径（R6）；min_auc=0.50 现在作用于同源 `auc_fit`（prod 0.5657）→ 语义正确但无鉴别力（R9）；停牌/不可交易：标签侧已过滤入场日 volume=0（`:49-53`），但**退出日不可交易/一字涨停买不进**未过滤（alpha 评估在 eval_ab/tradable 池做，训练标签不管——P3）。min_group 两处不一致（R11）。
**g. 特征重要性/类别记忆**：已压住。prod 200 棵树 gain：f_industry_code **12.99%**（旧 30~44%）、行业类 9 列 21.58%；top gain 依次 f_industry_code 12.99 / f_turnover 11.68 / f_market_cap_log 10.89 / f_mkt_vol20 6.80 / f_ind_mom_60 5.24 / f_roe 3.67%。`cat_smooth=100/max_cat_threshold=8/min_data_per_group=200` 是真生效键。

**Lead 线索 1（label_terminal_date）**：根因已定位——**代码修复时间晚于模型训练时间**（train.py mtime 19:08 vs 模型 12:58–14:33），不是 no-op；当前代码对真实 bars 复现得 2025-12-19（正确）。DB 旧值需重训修复；消费方 `full_audit.py:291`。详见 R5。
**Lead 线索 2（deploy_refit_all/train_on_all）**：见 R12/R13。补充结论：①deploy_refit_all 的预测路径本身**不会错**（部署文件用自己的 cols/scaler/predict），错的是"注册指标/资产一致性"——①cols 可能漂移（dropna_cols 用含 test 的更大帧）②calibrate 时校准器在训练内 va 上拟合 ③已有 `metrics_provenance` 标注继承来源；②train_on_all 的 `ic_test_refit` 是样本内却被标 `ic_test_is_for_deployed_file=True`，**启用前必修**。
**Lead 线索 3（目标函数）**：见 §0-6 + 候选 2/4。一句话：**logloss 不是排序最优代理，但实测优于 tested 的回归/秩目标；要提准确率，优先把"标签阈值/决策边界"和"二级下注模型"补上，而不是换损失函数。**

---

## 4. 服务器实证记录（可复现）

> 全部只读生产 DB（sqlite ?mode=ro），只写 `~/aiq-lab/`；cpu 用 `nice -n 10 taskset -c 0-7`（≤8 核）。
> 脚本：`/home/xianghaoyu/aiq-lab/t2_probe1..6.py`、`t2_seed_gain.py`、`t2_leak_exp.py`、`t2_cacheinfo.py`、`t2_compat.py`；本机同源副本在 `E:\西西弗斯\lab\`。

```bash
# 0) 环境
ssh fox-c03 "uptime"     # load 28→42
# 1) 切分/日期重建（t2_probe2.py）
ssh fox-c03 "cd /home/xianghaoyu/ai-quant && PYTHONPATH=. AIQ_CONFIG=/home/xianghaoyu/config_server.yaml AIQ_DATA_VERSION=v1   nice -n 10 /usr/bin/python3 /home/xianghaoyu/aiq-lab/t2_probe2.py"
# 输出：train 2021-09-27..2025-02-25(824) / valid 2025-04-24..2025-11-20(141) / test 2026-01-20..2026-09-17(162)
#       gap=40 缺日（index 差 41 ≥ h+2=22）；CV 2 折 gap=41；prod metrics 全字段
# 2) 训练池构成 + label_terminal 根因 + artifact 列（t2_probe3.py）
#    输出：train 窗口行 all=3,621,355 / main=2,449,594；池 4397 只(主板3141/科创584/创业1360/北交262)
#          label_exit(2025-11-20)=2025-12-19；prod artifact cols=107、无 f_is_688/f_is_300
# 3) 选择偏差聚合 + 回放泄漏窗口（t2_probe5.py / t2_probe6.py）
#    ic_valid−ic_test mean +0.0191 median +0.0314 (n=50)
#    cv.ic_mean−cv.ic_test_mean mean +0.0409；ic_test_refit−ic_test mean +0.0269 (n=22)
#    2026-01-01..2026-10-26 回放 194 日中 56 日(28.9%)模型训练标签未成熟
# 4) 多 seed 相关性 + gain（t2_seed_gain.py）
#    spearman s0-s1 0.995676 / s0-s2 0.996068 / s1-s2 0.987776；f_industry_code gain 12.99%
# 5) 兼容门（t2_compat.py）
#    model_compat(prod metrics) = (False, ['缺 feature_contract_version'])
# 6) purged vs unpurged 受控实验（t2_leak_exp.py，后台）
#    设计：A 训练窗 = [start, S-h-1)，B = [start+h, S)（同天数，B 的标签覆盖 S+1..S+h=测试前 h 日）；
#          评估 W1=S+1..S+h（对 B 泄漏、对 A 不泄漏）与 W2=S+2h+10..3h+10（两者都干净）；
#          指标 = 逐日 rank IC，效应 = (IC_B−IC_A)|W1 − (IC_B−IC_A)|W2（DiD 控制模型质量差异）。
```

**结果**（`t2_leak_result.json`，2026-10-27 20:23 完成，8 核 904s）：

| 窗口 | 设计 | A（purged，训练止于 S−h−1） | B（unpurged，训练止于 S，标签覆盖 S+1..S+h） | B−A |
|---|---|---|---|---|
| W1 = 2024-07-01..07-26 | **重叠**（B 的标签用到 7 月底价格，A 没有） | IC +0.1901（ICIR 2.09） | IC **+0.2090**（ICIR 2.45） | **+0.0189** |
| W2 ≈ 2024-09-09..10-11 | 干净对照（两者训练标签都已成熟） | IC −0.2043 | IC −0.2235 | −0.0192 |
| **DiD** | (B−A)|W1 − (B−A)|W2 | | | **+0.0381** |

**结论：在受控配对设计下，去掉 h=20 的 purge 会让"验证窗 IC"虚高约 +0.038（DiD）**——相对生产 IC 0.10~0.14 是 **27%~38%** 的虚高。这从实证上支持"主切分与 CV 必须保留 purge，且当前 41 个交易日间隔不算多"。
**口径声明**：这是简化 harness（86 个原始缓存特征，无 f_industry_code/估值/行业状态等 20+ 上下文列；标签=当日截面中位数二值；150 棵树；2024 年窗口含 9·24 行情风格剧变，故绝对 IC 水平（W1 +0.19 / W2 −0.20）不代表生产值）。**配对/DiD 设计**消除模型质量与时段差异，只保留"标签重叠"这一变量；W1 与 W2 的符号差异恰好复现了账本里"模型做空动量、风格切换期反转"的现象。

---

## 5. 影响面小结（给 Lead 的决策排序）

1. **今天必须处理**：R1（exe 若重建会阻断 ML；且当前 exe 与源码不一致，AGENTS.md 铁律③）。
2. **本周内可做、ROI 最高**：R2（train_on_all，先模拟 A/B）+ R4/R6（评估口径改 deployed）+ R3（walk-forward 门加 h）。
3. **下一次重训前**：R12/R13（若启用标注分支）、R10（行业×板块中性化 + 板块哑变量）、R7（CV 透传 decay）。
4. **研究侧**：候选 2（top-q 标签）→ 候选 3（meta-labeling 回填预测）→ 候选 4（ranker 生产 A/B）。
5. **不要再做**：见 §2 末"明确不建议再走"。

*报告结束。所有数字均来自本轮服务器/本机只读实测；file:line 对应本机与服务器 md5 一致的源码（labels/train/lgb_model 三文件 md5 已核对相同）。*
