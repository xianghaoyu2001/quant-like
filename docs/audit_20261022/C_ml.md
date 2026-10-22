# C_ml.md — 模型/标签链路深度审计（task-3）

> 审计对象：`E:\ai-quant` @ `main`（基线 `8b76f4f`，工作区另有未提交改动）
> 生产运行目录：`E:\aiq-portable`（`config\config.yaml` / `data\aiq.db` 2.6 GB / `data\models\`）
> 审计方式：逐行通读 + 只读跑通库内数据核对（`sqlite ... ?mode=ro`）+ 反序列化已注册模型做增益诊断
> 审计脚本：`research/_audit_C/a1_labels_check.py` … `a5_gain.py`（**只读**，未写库、未训练、未启停进程）
> 覆盖范围：`aiq/ml/*`（lgb_model 852 行逐行）、`aiq/rl/*`、`research/*` 全 18 个在册脚本、`scripts/eval_model_quality|eval_model_knobs|eval_oos|run_full_retrain`，并顺链核对 `aiq/pipeline/train.py`、`stages/ml.py`、`auto.py`、`features/pipeline.py`、`signals/regime.py`、`data/sqlite_store.py`、`data/industry.py`、`config_schema.py`

---

## 0. 结论先行（TL;DR）

| # | 结论 | 级别 |
|---|---|---|
| **1** | **`fit_labels=binary_median` 与行业中性化"不冲突但互相拆台"**：去均值本身没被抵消（已用代数恒等证明，误差 2.2e-16），但**二值化的阈值取的是"全市场当日中位数"而不是"同行业当日中位数"**，导致 (a) 阈值系统性为负（均值 −0.0031）、(b) 正例率随行业规模单调崩塌（n=1→97.6%，n=2→60.1%，n=3-4→57.2%，n≥50→48.0%）、(c) **标签单独的"行业先验"预测力 AUC=0.5352**。 | **P0** |
| **2** | 上述机制在已注册模型上完全成立：`f_industry_code` gain **中性化前 29.83% → 中性化后 30.11%/34.09%/31.44%**（不降反升，仍是第 1 特征）；行业类 9 列合计 35.5%→37.8%。**"行业中性标签"没有削弱行业身份的增益，只是把它的作用路径从"行业 beta"换成了"标签的行业类别先验"。** | **P0** |
| **3** | 仓库内**不存在真正的 held-out 测试集**。4 折 CV 的 test 折既是早停机又是评估集（`train.py:57-70` 把 `te` 传给 `lgb_model.train` 当 `valid_df`）；主切分的 `valid_df` 同时承担早停 / IC 报告 / AUC / 校准器拟合四职。所有注册 `ic_valid`/`icir_valid`/`cv.ic_mean` 都是选择后的乐观值。 | **P0** |
| **4** | 分 regime 模型的注册 IC 建立在 **bear=13 个交易日 / bull=37 个交易日**上（`ic_days` 实查），且**从未做过按 regime 分层的交叉验证**；三个模型共用同一个混池 CV 树数 `361`，而各自终端早停树数是 564/188/233。 | **P0** |
| **5** | `min_auc: 0.45` / `min_best_iteration: 1` 是**死配置**——全仓库仅出现在 `config_schema.py`，训练/注册/调度三处均不消费；唯一生效的质量门是 `degenerate`（IC≤0 或输出近常数）。实测 `auc_y_buy`=0.526~0.536，即使接上也拦不住任何模型。 | **P1** |
| 6 | `np.convolve` 除权守卫**索引对齐正确**（暴力逐 p 窗口比对 120 只 × 全历史，0 错位）；但该守卫在当前 qfq 数据上**从不触发**（688 板块命中率 0.014%，600 板块 0.0000%）——是死逻辑而非 bug。 | 已核对 ✓ |
| 7 | `ret_fwd_excess` 双重去均值 = 单次行业去均值（**代数恒等**）；`research/eval_ic_boost.py` 里"双重中性"与"行业中性"两行输入完全相同，等于把同一实验跑了两次、当成两个证据。 | 已核对 ✓ |
| 8 | `refit_full` 部署的模型（361 树 / 全窗口）**从未被任何指标评估过**；注册表里的 `ic_valid` 属于另一个模型（564 树 / 80% 窗口）。`tree_count_selection=walk_forward_median` 时 `selection_best_iteration` 是死字段。 | **P1** |
| 9 | 注册表**不记录标签定义**（无 `target_col` / `label_h` / `label_industry_neutral`），2026-08-26 的标签口径切换在 DB 层不可追溯；`status` 从不置 retired（42 条 lgb 记录里 **36 条 active**），任何 `WHERE status='active'` 的消费者拿到任意模型。 | **P1** |
| 10 | RL：`rl.enabled=false` 生效（`rl_target_weights` 首行即返回 `{}`），无 import 期副作用；但 `rl/train.py` 的"OOS 门槛"不是 OOS（随机起点 0.5T 可跑满到 T），且 `evaluate_policy(start_frac=0)` 使"5 seed 中位数"退化为单次确定性回测。 | **P1** |
| 11 | `research/factor_analysis.py` import 不存在的 `research.factor_ic3` → 必崩死代码；`research/backtest_compare.py` 用 12 个特征喂 107 维模型（其余 95 列常量填 0）、对二分类模型用 `model.predict()`（返回 0/1 类标签）、把 `sym[:3]` 当"行业"（其实是板块前缀）→ 其 A/B/C/D 结论不可用。 | **P1** |

---

## 1. 模块地图

### 1.1 本次范围

```
aiq/ml/                                  ← 训练/推理核心
├─ lgb_model.py   852 行  ★核心：dropna_cols→scaler→clip→winsorize→
│                          binary_median 二值化→LGBM fit→rank_IC 早停→
│                          多 seed→退化守卫→AUC→isotonic 校准→joblib 落盘
│                          + predict（列容错/行业码重算/多 seed/blend/校准）
├─ labels.py      124 行  forward_returns(单点口径) + make_labels
│                          (ret_fwd / y_buy / ret_fwd_excess /
│                           ret_fwd_risk_adj / y_buy_q / board)
├─ cv.py           40 行  PurgedGroupTimeSeriesSplit（expanding，purge/embargo）
├─ walk_forward.py 186 行 model_for_date(_regime) / predict_walk_forward /
│                          _group_regime / signals_from_scores
├─ tuning.py      157 行  Ray Tune + Optuna（enabled=false，当前不跑）
└─ registry.py    143 行  gen_*_version / resolve_model_path / recent_ic_weights

aiq/rl/                                  ← PPO 仓位建议（enabled=false）
├─ env.py         181 行  PortfolioEnv(obs=2n+5) / evaluate_policy
├─ train.py       112 行  PPO + "OOS 门槛"（实际非 OOS）
├─ inference.py   134 行  load_rl_model / build_obs / rl_target_weights
└─ position_adjust.py 72 行 decode_target_weights / advise

research/                                ← 18 个在册脚本（+5 个 _audit_* 历史脚本）
├─ eval_objectives.py      目标函数 A/B（reg/binary/lambdarank）
├─ eval_algo.py            目标函数×标签目标×新因子
├─ eval_label_h.py         label_h 敏感性（3/5/10/20）
├─ eval_ic_boost.py        行业中性标签 × 大票池收窄
├─ eval_ablation.py        新因子族消融
├─ eval_factors_final.py   6 个候选因子逐族增量
├─ eval_forward_sel.py     前向贪心选因子（验证集贪心，结论上偏）
├─ eval_regime.py          牛/熊/震荡分桶 vs 单模型
├─ eval_valuation.py       估值因子（baostock 逐日 pe/pb）
├─ eval_high_sell.py       高位抛售 walk-forward 回测
├─ eval_trailing.py        移动止损 A/B
├─ factor_ic.py            16 个候选单因子 IC harness
├─ factor_analysis.py      ★import research.factor_ic3 → 不存在，必崩
├─ backtest_compare.py     A/B/C/D 策略对照原型（评分链路已坏）
└─ diag_rl_timing.py       RL 时序 bug 可证伪诊断（合成数据）

scripts/
├─ eval_model_quality.py   "重训后强制运行"的质量关卡（真 OOS，口径有坑）
├─ eval_model_knobs.py     ranker/monotone/calibrate A/B（唯一用生产 train() 的）
├─ eval_oos.py             OOS 走前验证（不复现生产管线）
└─ run_full_retrain.py     全市场重训入口（18 行）
```

### 1.2 上下游（不在本 task 范围但强耦合，已顺链核对）

| 模块 | 与本 task 的关系 |
|---|---|
| `aiq/pipeline/train.py` (531 行) | **真正的训练编排**：标签口径决策（`_target_col`）、切分、CV 调用、regime 分桶、`refit_full`、注册。`lgb_model.train` 只是被调用的执行器。 |
| `aiq/pipeline/stages/ml.py` (180 行) | 推理侧模型选择：`detect_regime` → `latest_model(regime=...)` → `auto_ensemble_k` → `predict_ensemble` → `save_prediction` |
| `aiq/pipeline/auto.py` (195 行) | `compute_ic`（IC 漂移）+ `should_retrain` → 被 `scheduler/jobs.retrain_check`（周日 20:00）消费 |
| `aiq/features/pipeline.py` (1088 行) | `_add_industry_cs`（`f_industry_code` 编码）、`build_market_state`（`f_mkt_regime`）、`build_industry_momentum/state` |
| `aiq/signals/regime.py` (98 行) | `detect_regime` 三腿判法（训练/推理单一来源） |
| `aiq/signals/decision.py` + `aggregator.py` | `board_pool_normalize`（板块分池归一）→ **已存在**，见 §6 |
| `aiq/data/sqlite_store.py` | `register_model` / `latest_model` / `models_timeline` / `save_prediction` |

---

## 2. 训练全链路数据流图

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [0] 配置（两份 config 需手工同步：E:\ai-quant\config + E:\aiq-portable\config）      │
│     label_h=20  fit_labels=binary_median  label_industry_neutral=true            │
│     train_years=5  train_min_bars=1200  cv_folds=4  n_seeds=3                    │
│     tree_count_selection=walk_forward_median  refit_full=true                    │
│     min_auc=0.45(死)  min_best_iteration=1(死)  ic_retrain_threshold=0.02         │
│     ⚠ load_config() 经 pydantic model_dump → 未写的键全部落默认值                  │
│        （rl.enabled 默认 True！信号层 board_pool_normalize 默认 True）             │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [1] 取数（train.py:110-234）                                                       │
│   daily_bar(5533 只) → bars_by_symbol ; 000300 → index_bars                       │
│   fundamental(全 NULL 市值) ; daily_valuation(pe/pb/ps/turnover/market_cap)        │
│   fund_flow_daily ; commodity_daily ; sentiment_by_date ; instrument.industry      │
│   → build_market_state → {date: {ret20,vol20,breadth,zt,dispersion,regime}}       │
│   → build_industry_momentum / build_industry_state                                │
│   → compute_features_cached（.pkl 2.5 GB，键含 mtime）                             │
│   输出列：107 个 f_*（含 f_industry_code 类别码、f_is_688/f_is_300、f_mkt_regime）  │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [2] 标签（labels.py）★ 数学口径核心                                                 │
│                                                                                  │
│   ret_fwd[p] = close[p+1+h] / open[p+1] − 1 − cost_rate        cost=0.003         │
│   ├ 入场守卫：|open[p+1]/close[p] − 1| ≤ 0.21                                      │
│   ├ 出场守卫：|ret_fwd| ≤ 1.0                                                      │
│   └ 持有期守卫：win[p+h] = Σ_{j=p+1..p+h} 1[|close[j+1]/close[j]−1| > 0.21]        │
│       ↑ 已用暴力逐 p 窗口比对 120 只 × 全历史 → **0 错位**（见 §3.V1）              │
│                                                                                  │
│   y_buy        = 1[ret_fwd > label_threshold(0.03)]        ← 只给 AUC 用           │
│   ret_fwd_excess   = ret_fwd − mean_date(ret_fwd)                                │
│   ret_fwd_ind_neutral = ret_fwd_excess − mean_(date,f_industry_code)(ret_fwd_excess)│
│                       ≡ ret_fwd − mean_(date,ind)(ret_fwd)   ← 代数恒等（§3.V2）    │
│   ret_fwd_risk_adj = ret_fwd / vol20(daily σ)   ← 未落地为 rank 目标               │
│   y_buy_q      = 1[rank_pct_date(ret_fwd) > 0.8]   ← 生成后从未使用（死标签）        │
│   board        = 688 / 300 / main（按 symbol 前缀，静态）                          │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [3] 样本过滤（train.py:241-333，顺序重要）                                          │
│   ret_fwd_excess.notna() → drop_features(空) → [可选市值中性] → 行业中性化          │
│   → 剔 ST → 剔 <train_min_bars(1200) 只 → 限定 [end−5y, end]                      │
│   ⚠ 行业中性化之后**不再 dropna(target)** —— industry_map 为空时 target 全 NaN，   │
│     二分类把 NaN>NaN=False 全标 0，模型退化为常数（degenerate 能拦但失败模式隐晦）    │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ├──────────────────────────────┬──────────────────────────────────────┐
│ [4a] 主切分（80/20）           │ [4b] 4 折 Purged CV                    │
│   train = dates[:cut−h]        │   cv = PurgedGroupTimeSeriesSplit(      │
│   valid = dates[cut+h:]        │        n_splits=4, purge=h, embargo=1)  │
│   ⚠ 间隔 2h+1 = 41 交易日      │   ⚠ 间隔同样是 2h+1（purge 被扣两次）    │
│   （真正需要 h+2 = 22 天）      │   每折 test ≈ 220 日，第 0 折 train     │
│                                │   只有 ~219 日（< 1 年）                │
        │                              │
        ▼                              ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [5] lgb_model.train（执行器；两次调用/模型：_sel 选择模型 + 回灌模型）               │
│  a) sort_values(["date","board"])  ← 行序与 groups 对齐                           │
│  b) dropna_cols：覆盖率 ≥0.5（f_zt_*/f_lhb_* 0.05%；f_cu_mom_* 0.05%）           │
│  c) StandardScaler **分块 partial_fit**（1e6 行/块）；**排除 f_industry_code**     │
│  d) transform + clip(±3)                                                          │
│  e) target: 连续 → winsorize ±3σ（用训练集统计）                                    │
│  f) ★ fit_labels=binary_median（lgb_model.py:274-279）                            │
│        med_tr = train_df.groupby("date")[target].transform("median")   ← 只有 date │
│        y_train = (target > med_tr)                                                │
│        y_valid_cont_for_feval = 连续版（早停/IC 用）                                │
│        y_valid = (target > med_valid)                                             │
│  g) 缺失填充：f_zt_*/f_lhb_* → 0；其余 → train_x[c].mean()（**缩放后空间**）         │
│  h) 类别列：category dtype + 显式 categories（industry_map 全集 0..n，unknown=n）   │
│  i) sample_weight = exp(−ln2·days/halflife)，halflife=365                          │
│  j) metric="None" + first_metric_only=True + 自定义 feval=_daily_ic_score          │
│     → LGBMClassifier(objective=binary)；n_estimators=3000 lr=0.02 es=300           │
│  k) n_seeds=3 个独立训练 → 概率均值                                                │
│  l) 计算 mae（⚠ binary 下=概率vs0/1 的 MAE≈0.487）、ic_valid、icir_valid、         │
│     n_distinct、std_pred、degenerate、best_iteration_by_seed（中位数）             │
│  m) auc_y_buy = ROCAUC(y_buy, pred)     ← 与训练目标不同源                         │
│  n) isotonic 校准（calibrate_prob=false，跳过）                                    │
│  o) joblib 落盘：{model, cols, scaler, scaler_cols, fillers, cat_cols,             │
│     cat_categories, industry_map, fit_labels, n_seeds, calibrator} + _seed1/2      │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [6] 回灌（train.py:451-507）                                                      │
│   terminal_it = art_sel.best_iteration        (564)  ← 记录但**被覆盖**            │
│   cv_it      = cv_report.best_iteration       (361)  ← 实际使用                    │
│   full_df = concat([tr, va]) ; n_estimators=cv_it ; early_stopping=None            │
│   art = train(full_df, valid_df=va, ...)   ← 训练集里含 va，不打 early stop        │
│   art.metrics = {**art_sel.metrics, refit=True, ...}  ← 指标沿用选择模型            │
│   ⚠ 部署的是 361 树全窗模型，被报告的是 564 树 80% 窗模型 → **零测量**               │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [7] 三个模型：全量(regime=NULL) → bull → bear（桶内剔除 f_mkt_regime）             │
│   桶门槛：tr≥8000 且 va≥2000；regime 由 f_mkt_regime==±1 精确匹配                  │
│   三个模型共用同一个 cv_report（混池），所以 refit_n_est 全 = 361                   │
│   质量门：只有 `degenerate`（ic_valid ≤ 0 或 n_distinct/std 退化）                 │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [8] 注册 model_registry（metrics_json + params_json + regime + train_end_date）    │
│   ⚠ 不含 target_col / label_h / label_industry_neutral / fit_labels               │
│   ⚠ status 恒 'active'（42 条 lgb 记录 36 active / 6 retired）                     │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [9] 推理（每 30 分钟盘中周期，stages/ml.py）                                        │
│   detect_regime(000300, 快照宽度, limit_up_pool 20 日均) → bull/bear/neutral      │
│   neutral → latest_model(regime IS NULL)；bull/bear → latest_model(regime=X)      │
│   auto_ensemble_k=3 → 最近 3 个同 regime 版本 → predict_ensemble（rank 平均）      │
│   每模型：reindex(cols) → 行业码按 artifact.industry_map 重算 → scaler.transform   │
│          → clip±3 → fillers → category cast → predict_proba[:,1] × 3 seed 均值    │
│          → (blend) rank 平均 → (calibrator) isotonic                              │
│   → save_prediction(model_version=**1 个**版本号，但分数是集成均值)                 │
│   → Aggregate._normalize_pool（板块分池 rank 归一）→ combine（配额/趋势/利空）      │
└──────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ [10] 监控闭环                                                                     │
│   compute_ic(近 30 日预测 vs ret_fwd_excess) → should_retrain(IC<0.02 或 ICIR<0.15 │
│   或 age>7 天) → retrain_check（周日 20:00）→ run_training                        │
│   eval_model_quality.py（train_end+10 自然日之后算"真 OOS"）                        │
│   walk_forward.predict_walk_forward（回测用，"当时最新模型"）                        │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 算法缺陷清单

> 每条格式：`file:line` → 数学推导 → 影响量化 → 修复方案。
> 【实测】= 本次审计脚本在只读库上跑出来的数；【推导】= 纯代码/数学推理；【引用】= 仓库内已有注释/文档。

---

### P0 级（会让上线判断整体失真）

#### P0-1 `binary_median` 用全市场中位数做阈值 → 行业身份经"标签类别先验"回流

**位置**：`aiq/ml/lgb_model.py:274-279`

```python
if fit_labels == "binary_median":
    med_tr = train_df.groupby("date")[target_col].transform("median")   # ← 分组键只有 date
    med_va = valid_df.groupby("date")[target_col].transform("median")
    y_train = (train_df[target_col] > med_tr).astype(int).to_numpy()
    y_valid_cont_for_feval = y_valid.copy()
    y_valid = (valid_df[target_col] > med_va).astype(int).to_numpy()
```

**推导**。设 $r_i$ 为个股 20 日前向收益，$g(i)$ 为 $i$ 所属（日,行业）组（组大小 $n$）。

1. 行业中性目标：$\tilde r_i = r_i - \bar r_{g(i)}$，构造上 $\sum_{i\in g}\tilde r_i = 0$。
2. 二值化阈值：$m_d = \mathrm{median}_{i\in \text{date }d}(\tilde r_i)$，是**全市场**单日一个标量。
3. 标签：$y_i = \mathbb 1[\tilde r_i > m_d]$。

关键事实：$m_d$ **不是 0**。因为 $\{\tilde r_i\}$ 的混合分布左偏（各行业内部被减掉均值后，跨行业的池化分布尾部形态不同），实测 $m_d$ 的均值 **−0.00313**、标准差 0.00322、范围 [−0.0176, +0.0015]，仅 46.2% 的交易日 $|m_d|<0.002$。【实测 a1】

进一步，$\operatorname{Var}(\tilde r_i) = (1-1/n)\sigma^2$ 随 $n$ 单调增。小行业残差**收缩在 0 附近**，而 0 恒大于 $m_d$（$m_d$ 多为负）→ 小行业股票被系统性标 1。

实测正例率 vs 组规模【实测 a3，4,165,786 行 / 788 日 / 5533 只 / 232 行行业】：

| (日,行业) 组内股票数 | 行数 | 占比 | 正例率 | 校准后 tgt 均值 |
|---|---|---|---|---|
| 1 | 3,171 | 0.1% | **97.6%** | 0.00000 |
| 2 | 18,230 | 0.4% | **60.1%** | 0.00000 |
| 3–4 | 70,343 | 1.7% | **57.2%** | 0.00000 |
| 5–9 | 304,757 | 7.3% | **54.6%** | 0.00000 |
| 10–19 | 634,873 | 15.2% | 51.8% | 0.00000 |
| 20–49 | 1,161,055 | 27.9% | 50.4% | 0.00000 |
| ≥50 | 1,973,357 | 47.4% | **48.0%** | 0.00000 |

（$n=1$ 时 $\tilde r_i \equiv 0$，实测 $\max|\tilde r_i| = 0.000$；0 恒大于负的 $m_d$ → 97.6% 标 1。）

**"行业先验"可单独预测标签**：用"该行业历史上 $y$ 的正例率"作为唯一预测子，$y$ 的 AUC = **0.5352**（全样本）/ 0.5351（逐日截面均值，788 日）。作为对照，全部特征、3 seed bagging 的生产模型对 `y_buy` 的 AUC 是 **0.526~0.536**（registry 实查）。也就是说**"行业是哪一行"这一条信息，其区分力与整个模型对 y_buy 的区分力同量级**。

**影响量化（已注册模型实查，`a5_gain.py`）**：

| 模型 | 训练目标 | `f_industry_code` gain | 行业类 9 列合计 | n_features |
|---|---|---|---|---|
| `lgb_20260825_214717` | `ret_fwd_excess`（中性化**前**） | **29.83%**（第 1） | 35.48% | 107 |
| `lgb_20260826_014104` | `ret_fwd_ind_neutral`（首次中性化） | **30.11%**（第 1） | 36.20% | 107 |
| `lgb_20260908_120801` | 同上 | **34.09%**（第 1） | 40.42% | 107 |
| `lgb_20260910_202625` | 同上（当前生产） | **31.44%**（第 1） | 37.78% | 107 |
| `…_bull` | 同上（牛桶） | **33.85%**（第 1） | 37.63% | 106 |
| `…_bear` | 同上（熊桶） | **35.33%**（第 1） | 41.29% | 106 |

**行业中性化前后 `f_industry_code` 增益 29.83% → 30.11%：净变化 +0.28pp，等于零。** 中性化没有削弱行业身份，因为行业身份不再需要预测行业 beta —— 它改去预测标签的类别先验（已被 AUC 0.5352 量化）。这解释了 `docs/MORNING_REPORT_20260825.md` 第二节期望的"行业编码保留作行业内交互钥匙"为何落空。

**为什么这不是"抵消了中性化"**（对 lead 最重要问题的精确回答）：

- ✅ **没有抵消**：二值化是对**已中性化目标**的单调阈值变换，$y_i$ 的排序与 $\tilde r_i$ 的排序一致；去均值的那一步被保留。反证：如果按 (date, industry) 取中位数，行业先验 AUC 恒等于 0.5（每个行业内正例率 ≤50% 且与行业无关）。
- ❌ **但拆了台**：单一全局阈值把"各行业残差分布的位置差异（偏度差异）"变成了可学习的**行业类别先验**，且该先验与**行业规模**强单调相关（48.0%→97.6%），而行业规模是 A 股最强风格因子之一 —— 正是 `ml.residual_neutral_size` 那条注释里写的、团队极力想避免的隐式暴露（"原模型市值中性 IC=0.0000——全部预测力来自小市值暴露"）。
- ⚠️ 后果不是"模型学会了行业 beta"，而是"模型学会了**小行业 = 更容易出现正例**"，在下游 `combine` 的**跨行业** top-K 排序里等价于给整个行业加分。这恰好是 `max_per_industry_topk=2` 配额想压住、但压不住的东西（配额限制单一行业占比，限制不了"一堆小行业同时抬分"）。

**修复方案**：
1. **一行改**（首选）：`med = df.groupby(["date", "f_industry_code"])[target_col].transform("median")`，即"行业内中位数"。此时行业内正例率 ≤50%、行业先验 AUC ≡ 0.5、组规模偏置消失。
2. 必须同时补上 `DESIGN_two_layer.md` 风险 2 已写明但**从未实现**的回退：组内股票数 < 5 时回退为 `date` 中位数（否则小行业标签恒 0：median == 自身值，`>` 严格不等 → 全 0）。
3. 更彻底：直接放弃 `binary_median`，回到 `continuous` + 行业内去均值（`use_ranker=false` 的 mse 目标），排序语义交给 `combine` 的池内 rank。二值化唯一的收益是"极端收益不主导损失"，而这一诉求已由 `winsorize ±3σ`（`lgb_model.py:263-270`）部分满足。
4. 过渡期缓解（不改标签时）：给样本权重乘 $n_{g}^{-1}$ 或 $\mathbb 1[n_g \ge 10]$，把组规模偏置压掉。

**验收口径**（做完必须报的 3 个数）：行业内正例率的行业间 sd（应从 2.97pp 降到 <0.5pp）、行业先验 AUC（应 = 0.500）、`f_industry_code` gain（应显著下降；若不降，说明行业身份还有别的路子，需继续查）。

---

#### P0-2 早停集 = 报告集 = AUC 集 = 校准集：仓库内没有 held-out 测试集

**位置**：`aiq/pipeline/train.py:57-70`、`aiq/ml/lgb_model.py:400-432, 470-484, 519-526, 537-562`

```python
# train.py:57-70（4 折 CV 内）
for tr_idx, te_idx in cv.split(labeled):
    art = lgb_model.train(tr, te, ...)     # ← te 同时是 early-stopping 的 eval set
    if art.metrics.get("ic_valid") is not None:
        out.append(art.metrics)            # ← 又是报告的 IC 来源
```

`lgb_model.train` 内部：
- `_va_dates` 来自 `valid_df`（`lgb_model.py:400`）→ 自定义 `rank_ic` feval 在 `valid_df` 上算（`:402-404`）；
- `lgb.early_stopping(early_stop, first_metric_only=True)` 用同一 `valid_df`（`:409-410`）；
- `ic_valid` / `icir_valid` 又用同一 `valid_df` 算（`:470-484`）；
- `auc_y_buy` 又用同一 `valid_df`（`:519-526`）；
- isotonic 校准器若开启也是在 `valid_df` 上拟合（`:542-545`）。

**影响量化**：整条链路只有一次"选 1 个标量"的机会（树数），但早停在 lr=0.02/300 轮 patience 下会在 3000 棵里挑一个 argmax，而 IC 指标本身日均噪声 sd≈0.07-0.15（由 ICIR≈0.7-1.2、IC≈0.10-0.15 反推）。在 $T\approx220$ 个验证日上，argmax 一个带噪目标的一阶增益约 $\sigma_{IC}\sqrt{2\ln K}/ \sqrt{T}$ —— 用 $K$=早停候选轮数（实际有效独立候选 ~几十）、$\sigma\approx0.10$、$T=220$ 估算，**报告 IC 的上偏量级在 +0.005 ~ +0.015**，占报告值（0.10~0.15）的 3~10%。这足以让"IC 0.118 vs 0.1224"这类三代模型对比（`MORNING_REPORT_20260825.md`）失去分辨力。

**更麻烦的是结构性后果**：`cv_report["ic_mean"]`（4 折均值，0.129）与注册 `ic_valid`（终端 80/20 的单一验证折，0.1475）是两个不同数，都被叫"IC"；`min_auc`/`min_best_iteration` 若将来接上，接的也是被污染的那个。

**修复方案**：
1. 切 **三段**：`train / valid / test`。`valid` 只做早停与树数选择，`test` 只做一次报告。`test` 段在 `refit_full` 之后可以并入训练（让部署模型看到更多数据），但报告必须用 refit 前的 `test` 指标。
2. 或者用 **nested CV**：外层 4 折出无偏指标，内层切 valid 做早停。代价是机器时 ×1.6。
3. 修掉之后，`metrics` 里必须新增 `eval_protocol` 字段（`"terminal_holdout"` / `"nested_cv"`），让下游知道这个 IC 是什么口径。

---

#### P0-3 regime 桶模型的 IC 建立在 13 / 37 个交易日上，且从未分桶 CV

**位置**：`aiq/pipeline/train.py:382-388`（CV 不分桶）、`:469-500`（树数不分桶）、`:509-523`（分桶训练）

```python
# 382-388：CV 用全量 labeled，没有任何 regime 分层
cv_report = _walk_forward_metrics(labeled, params, h, model_dir, ...)
# 476-478：三件套共用同一个 cv_it
if tree_count_selection == "walk_forward_median" and cv_it >= 1:
    best_it = cv_it               # = 361，对全量/bull/bear 都一样
# 515-516：桶内只用 f_mkt_regime 精确匹配 ±1.0
tr = train_df[train_df["f_mkt_regime"] == r_val].reset_index(drop=True)
va = valid_df[valid_df["f_mkt_regime"] == r_val].reset_index(drop=True)
```

**实测 registry**【实测 a2】：

| 模型 | `ic_days` | `ic_valid` | `icir_valid` | 终端 `best_iteration`（seed 中位数） | 回灌树数 |
|---|---|---|---|---|---|
| `lgb_20260910_202625`（全量） | **223** | 0.1475 | 1.206 | 564（[564,570,478]） | **361** |
| `…_bull` | **37** | 0.1645 | **2.243** | 188（[188,133,211]） | **361** |
| `…_bear` | **13** | 0.1003 | 0.679 | 233（[219,377,233]） | **361** |
| 三者共用 `cv.ic_mean` | — | 0.1291 | 1.122 | `by_fold=[290,333,389,573]` | `cv.best_iteration=361` |

**推导与影响**：

- 熊桶 13 个交易日、IC 0.1003、日均 IC 的 sd = 0.1003/0.679 = 0.1477 → 均值标准误 $=0.1477/\sqrt{13}=0.041$，95% 区间 **[0.020, 0.181]**。这种区间无法支持"熊市模型 IC 提升 31%"这类结论。
- 牛桶 ICIR = **2.243**。A 股 20 日截面 rank IC 的日频 ICIR 在 0.3~0.8 之间属正常，2.24 只可能来自"37 天恰好是一段单边行情 + 模型含未被中性化的暴露"。这个数被写进 registry 并作为部署依据。
- 三个模型的回灌树数都是 361（混池 CV 中位数），而各自终端早停是 564 / 188 / 233 —— bull 模型的部署复杂度是它自己最优值的 **1.92 倍**，bear 是 **1.55 倍**。这不是"树数稳健聚合"，是**用别人的树数训自己的模型**。
- regime 日占比【实测 a3，`detect_regime` 全历史重放 1204 日】：neutral **81.1%**（977 日）、bear 10.3%（124 日）、bull 8.6%（103 日）。带标签样本按桶：neutral 3.02M 行 / bear 60.0 万 / bull 54.9 万。**验证集（末 20%）里的熊市日天然只有 ~10 个**，这是结构性的，不是这次训练运气差。

**附带发现**：`refit_full` 注释（`train.py:445-450`）说"验证集选定树数后……以固定树数回灌"，但在 `tree_count_selection=walk_forward_median`（生产配置）下 `terminal_it` 永远被覆盖 → `selection_best_iteration` 是死字段，注释与实际行为不符。

**修复方案**：
1. 分桶做 walk-forward：对每个 regime 桶内的日期单独切折（`cv.split(labeled[labeled.f_mkt_regime==r])`），得到桶内 `best_iteration` 与桶内 `ic_mean`。
2. `ic_days < 60` 时**拒绝注册该 regime 模型**，退回全量模型（bull 8.6% 的日子用全量模型的代价远小于用一个 37 天验证过的模型）。
3. 或者把 bull/bear 从"独立模型"降级为"全量模型 + regime 交互特征 / 分段样本权重"（见 §4 第 8 条）。
4. 若坚持三件套，至少把 `n_days_valid` 写进 metrics 并在 `_register` 里做门槛。

---

### P1 级

#### P1-1 `min_auc` / `min_best_iteration` 是死配置

`grep -rn "min_auc|min_best_iteration" --include=*.py` 只命中 `aiq/config_schema.py:65,67`（字段声明）与 `config/config.yaml:34,35`（值）。`pipeline/train.py`、`ml/lgb_model.py`、`ml/registry.py`、`scheduler/*`、`pipeline/stages/ml.py` **全部不读**。

`train.py:421-426` 的 `_register()` 唯一质量门：
```python
if art.metrics.get("degenerate"):
    return False          # degenerate = n_distinct 过少 或 std_pred≈0 或 ic_valid<=0
```

实测 `auc_y_buy` 全部 0.526~0.536，`config.yaml` 的门槛是 **0.45** —— 即使接上，任何模型都过。`min_best_iteration=1` 更彻底：`_best_iteration` 返回的 1-based 值最小就是 1。

**修复**：要么实现门（且把 `min_auc` 改到 **0.48**，并对**训练目标**算 AUC 而非 `y_buy`，见 P1-2），要么删掉这两行配置——现在这种"看起来有门"的状态比没有门更危险。

#### P1-2 `auc_y_buy` 的 y 与训练目标不同源，且行业中性化后失配加剧

`lgb_model.py:157` 默认 `label_col="y_buy"`；`:520-526` 用它算 AUC；`labels.py:108` 定义 `y_buy = 1[ret_fwd > 0.03]`（**绝对收益**，含市场 beta + 行业 beta + 0.003 成本）。

模型学的是 `ret_fwd_ind_neutral` 的二值化（行业相对）。用"绝对收益 > 3%"去给"行业相对 alpha 模型"打分，AUC 会被结构性压低，且**随验证窗口的市场方向漂移**（牛市里 y_buy 正例率可以 60%+，熊市 20%−，AUC 的基率依赖直接变）。这就是为什么 `config.yaml:34` 注释写"回归目标 IC 而非二分类——实证 cv3 IC 0.039 但 auc 0.455"：不是模型弱，是 AUC 用错了标签。

**顺带**：`labels.py:117-118` 生成了 `y_buy_q`（当日 ret_fwd 截面 top 20%），这是本该用于 AUC 的标签，但 **`train.py`/`lgb_model.py` 从未引用它**（全仓库 grep 只有生成处）。

**修复**：`label_col` 改为 `y_buy_q`（截面分位标签，无基率漂移）或直接把 AUC 改成对训练目标二值标签的 AUC。

#### P1-3 `compute_ic` 的 IC 漂移监控与模型目标错配

`aiq/pipeline/auto.py:122-133`：
```python
rr = pd.Series(realized)
rr = rr - rr.mean()            # ← ret_fwd_excess 口径（市场去均值）
```
而不是 `ret_fwd_ind_neutral`（行业内去均值）。2026-08-26 标签切换后，这个监控测的是"一个不含行业赌注的模型在含行业 beta 的标签上的排序力"，IC 被行业 beta 当作噪声稀释，稀释比约 $\sqrt{\text{Var}(\text{ind alpha})/\text{Var}(\text{ind alpha}+\text{ind beta})}$ —— 按 `DESIGN_two_layer.md` 自己的说法"行业间方差占目标方差 ~22%"，即约 $\sqrt{0.78}=0.88$，**系统性低估 12% 左右**。

配上 `ic_retrain_threshold: 0.02`（config）与 `icir_retrain_threshold: 0.15`（`auto.py:168` 的 `.get` 默认值，**config.yaml 与 config_schema 都没有这个键**），阈值卡在一个被低估的量上 → 假触发。

另：`should_retrain` 的第一道门是 `age_days > 7`（`auto.py:151`），而 job 是周日 20:00 每周一次 → 实际节奏由"age>7 是否成立"（取决于上次训练时刻）与 IC 门共同决定，IC 门在 age≤7 时才生效。这层逻辑没有任何注释说明，属隐式行为。

**修复**：`compute_ic` 的 `rr` 改为按行业去均值（与 `train.py` 的 `ret_fwd_ind_neutral` 完全同式，复用同一个 helper），`icir_retrain_threshold` 显式写进 config.yaml。

#### P1-4 `refit_full`：部署的模型从未被评估；`mae` 语义跨代漂移

`train.py:484-500`：
```python
art = lgb_model.train(full_df, va, final_params, version, model_dir, ...)
art.metrics = {**art_sel.metrics, "refit": True, "refit_n_estimators": best_it, ...}
```
`full_df = concat([tr, va])` 且 `valid_df=va` → 回灌模型的 eval set 是它自己的训练子集（`early_stopping_rounds=None`，故 eval 只影响日志）。**回灌模型自身的 IC 一次都没算过。** 落盘的是它（`lgb_<ver>.joblib`），注册的 `ic_valid` 是 `art_sel`（`lgb_<ver>_sel.joblib`）的。

实测文件大小印证：`lgb_lgb_20260910_202625.joblib` 2.70 MB（361 树 × 3 seed 里的 seed0）vs `lgb_lgb_20260910_202625_sel.joblib` 4.10 MB（564 树）。

`metrics["mae"]`（`lgb_model.py:467`）在 `binary_median` 下变成 `mean_absolute_error(y_binary, pred_prob)` —— 实测 **0.4873**，对常数 0.5 预测的 MAE 是 0.5，即"几乎没超过无信息基线"。这个数在历史上曾表示"收益 MAE（百分点）"，现在含义完全不同但键名未变，跨代对比会误导。

**修复**：(a) 回灌后在同一 `va` 上补算一次 IC/AUC 并单独记为 `refit_ic_insample`（并在文档里明确它不可引用）；(b) `mae` 改名 `mae_prob_vs_label` 或按 objective 分键。

#### P1-5 CV 的 purge 被扣两次：现在安全，改对就泄漏 1 天

`cv.py:27-35`：
```python
test_size = n // (self.n_splits + 1)
test_start = (i + 1) * test_size
train_end = test_start - (self.purge + self.embargo)      # 第一次扣 purge
train_dates = set(dates[:max(train_end, 1)])
test_dates = set(dates[test_start + self.purge:test_end]) # 第二次扣 purge
```
`train.py:340-341` 的主切分同理（`dates[:cut-h]` + `dates[cut+h:]`）。

实际间隔 = $(test\_start+purge) - (test\_start-purge-embargo-1) = 2h+1 = 41$ 交易日。

**真正需要多少？** 决策日 $p$ 的标签用 `close[p+1+h]`，即比 $p$ 晚 $h+1$ 根 bar。要保证训练标签不与测试特征重叠，需 $p+1+h < q$（$q$ 为首个测试日），即间隔 $\ge h+2$ = **22 交易日**。所以：
- 现状 41 天 **够用**（超扣 19 天/边界）；
- 但若有人发现"purge 扣两次"并改成只扣一次，间隔变成 $h+1 = 21 < 22$ → **泄漏 1 天**。

数据代价：4 折 CV 有 3 个边界 × 41 天 ≈ 123 天（5 年窗口 ≈ 1215 天的 10%）既不在 train 也不在 test；主切分丢 41 天（3.4%）。

另：`test_size = n//5` 使**第 0 折的训练集只有 ~219 个交易日（不足 1 年）**，它的树数（290）与后三折（333/389/573）不可比，等权进中位数会把树数往下拉。这只是一种"更保守"的偏置，不是正确性 bug，但会与 P0-3 的树数问题叠加。

**修复**：`PurgedGroupTimeSeriesSplit(purge=h+1, embargo=1)` 且**只扣一次**（`train_dates = dates[:test_start-purge]`，`test_dates = dates[test_start:test_end]`），并把"为什么是 h+1 而不是 h"写进 docstring。第 0 折改用固定最小训练窗（例如 ≥500 日）后再开始出折。

#### P1-6 `eval_oos.py` / `eval_model_knobs.py` / 全部 research 脚本都不复现生产管线

| 环节 | 生产（`lgb_model.train`） | `eval_oos.py` | `research/eval_*.py` |
|---|---|---|---|
| 特征列筛选 | `dropna_cols`（覆盖率门） | ✅ 同 | ✅ 同 |
| scaler | **分块 partial_fit**，排除 `f_industry_code` | ❌ 全表 `fit_transform`，**含 f_industry_code** | ❌ 完全不做 scaling |
| clip ±3 | ✅ | ❌ | ❌ |
| 类别 dtype | ✅ `category` + 显式 categories | ❌ 当数值列 | ❌ 当数值列 |
| 目标 | `ret_fwd_ind_neutral` | `ret_fwd_excess` | `ret_fwd_excess`（或绝对） |
| 标签形态 | `binary_median`（LGBMClassifier） | LambdaRank 5 档 | LGBMRegressor |
| label_h | **20** | 20（读 config） | **H=5 硬编码** |
| 树数 | 早停→回灌 | **固定 400，无早停** | 固定 400~800，无早停 |
| ST/`train_min_bars` 过滤 | ✅ | ❌ | ❌ |
| `industry_map` → `cat_categories` | ✅ | ❌ | ❌ |

**后果**：`scripts/eval_oos.py` 若报 "OOS AUC > 0.55 / 无过拟合"，**不能用来证明生产模型没过拟合**，因为它算的是另一个模型；反之 FAIL 也不能定罪。`eval_model_knobs.py` 是唯一调用生产 `train()` 的脚本（`:38-44`），但它不传 `industry_map`（`:37` 只传 `categorical_feature`）→ `cat_categories` 退化为"训练集唯一值"，与生产 artifact 的编码域不同，产出的模型**不能被生产 `predict` 正常加载**。

**修复**：把"构建 (features, labeled) + 切分 + 调用 `lgb_model.train`"抽成一个 `aiq/ml/experiment.py`，所有研究脚本只准调用它。这是本次审计里**投入产出比最高的一条工程改造**。

#### P1-7 `research/backtest_compare.py` 的评分链路已坏 → 四组策略结论不可用

`research/backtest_compare.py`：
- `:102-121` `ml_score()` 只用 `feats` 里的 **12 列**（`precompute_features` 只造 12 个 `f_*`），其余 ~95 列用 `fillers.get(c, 0.0)` 填 **常量 0** → 分数不是生产模型的分数；
- `:121` `model.predict(x)` —— **实测 `LGBMClassifier.predict()` 返回 int 类标签 0/1**（`a4_lgb_api.py`）。生产模型 `objective=binary` → 全市场只有 2 个不同分数，top-K ≈ 在前 50% 里抽签；
- `:231` `ind = sym[:3]` 当"行业"用于 `行业≤2` 配额 —— 这是**板块前缀**（`688`/`600`/`000`），不是行业；
- 不 `clip(±3)`、不做 category cast、`scaler` 用了但 `scaler_cols` 与 `industry_map` 没处理；
- `:318` `SELECT path FROM model_registry WHERE status='active'` + `fetchone()` → 36 条 active 里任意一条。

**结论**：`backtest_compare` 产出的"A 基线 / B 择时 / C 结合 / D 折中"对照数（策略选择的依据之一）**不成立**。`eval_high_sell.py` / `eval_trailing.py` 走的是 `pipeline.replay.build_replay_signals` + `predict_walk_forward`（正常链路），不受此影响。

#### P1-8 `research/factor_analysis.py` 是必崩死代码

`:35` `from research.factor_ic3 import FACTORS, H, _c, _ret, _amt, _vol, load_bars` —— `research/` 目录下**不存在** `factor_ic3.py`（只有 `factor_ic.py`，且导出的是 `FACTORS`/`H`/`load_bars`，没有 `_c`）。该脚本一导入即 `ModuleNotFoundError`。文件头却写着完整的 A/B/C 分析设计（IC 排序 / 相关矩阵 / 风格中性化 IC）—— 这三件正是本系统**最缺的诊断**（见 §4 第 6 条）。**建议直接修好并纳入重训后常规检查**，而不是让它继续躺着。

#### P1-9 模型文件双重前缀 + `status` 从不 retired

- `registry.gen_model_version()` 返回 `lgb_20260910_202625`，`lgb_model.train` 又拼一次 `f"lgb_{model_version}.joblib"` → 文件名 `lgb_lgb_20260910_202625.joblib`。功能上自洽（`_load_runtime` 的 `base.stem + "_seed{i}"` 与 `stages/ml.py:114` 的 `lgb_{_ver}.joblib` 兜底路径一致），但让 `resolve_model_path` 的名字匹配更脆。
- `status` 分布【实测 a2】：`active` **36** / `retired` **6**。仓库里没有任何代码把 `status` 置为 `retired`。`latest_model()` 靠 `ORDER BY trained_at DESC` 侥幸取对；但 `models_timeline()`（`sqlite_store.py:652-659`）**不过滤 status** → `predict_walk_forward` 会把退役模型排进时间线；`backtest_compare.py:318` 的 `fetchone()` 会拿到任意一条。
- 数据卫生：`lgb_20260809_174743` 的 `trained_at = 2025-07-31`（早于其版本号里的 2026-08-09 一年），会污染 `ORDER BY trained_at`、`should_retrain` 的 `age_days`、`walk_forward` 的 `tr_at <= date` 判断。

**修复**：`gen_model_version()` 去掉 `lgb_` 前缀（或 `train` 侧不拼）；`register_model` 时把同 kind+regime 的旧记录批量置 `retired`；`models_timeline` 加 status 参数。

#### P1-10 注册表不记录标签定义 → 无法审计"这个模型当时学的是什么"

实查 `lgb_20260910_202625_bear` 的 `metrics_json` 键：
```
auc_y_buy, best_iteration, best_iteration_by_seed, best_iteration_spread, cv,
cv_best_iteration, degenerate, engine, ic_days, ic_valid, icir_valid, mae,
n_distinct_pred, n_features, n_seeds, objective, refit, refit_n_estimators,
refit_tree_count_source, selection_best_iteration, std_pred, train_end_date
```
**没有** `target_col` / `label_h` / `label_industry_neutral` / `fit_labels` / `cost_rate` / `n_train_rows` / `n_valid_rows` / `regime_bucket_rows`。`params_json` 只有 13 个 `lgb_params`。

后果：2026-08-26 的标签口径切换（`ret_fwd_excess` → `ret_fwd_ind_neutral`）在 DB 层**完全不可追溯**；`_target_col` 只存在于 `train.py` 的局部变量里。任何"回滚到切换前模型"或"哪个模型学的是哪种标签"的审计，只能靠翻日志。

**修复**：`metrics_json` 增 `label` 子字典（`target_col/label_h/cost_rate/industry_neutral/fit_labels/n_train/n_valid/n_regime_rows`），`params_json` 增 `ml_cfg` 快照。成本 0.5 人时，价值极高。

#### P1-11 `eval_model_quality.py`（重训后强制关卡）的"真 OOS"其实含标签期泄漏

`:108`：
```python
oos_start = (pd.Timestamp(train_end) + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
```
注释（`:107`）写"train_end + 缓冲（label_h+embargo 交易日）之后"，但代码是 **10 个自然日 ≈ 7 个交易日**。$h=20$ 时训练标签的真实实现点在 $p+21$ 交易日 ≈ +30 自然日。→ **OOS 窗口的前 ~14 个交易日仍落在训练标签的持有窗内**。

另外 `:141,145` 的 IC 对 `ret_fwd_excess` 算，不是行业中性目标（同 P1-3 的错配）。`:199` 的 `--days` 参数从未被使用。

**修复**：`oos_start` 改用交易日历推进 `h+1+embargo` 个交易日（复用 `walk_forward._buffer_available`），IC 目标改为 `ret_fwd_ind_neutral`（并在目标列不存在时回退 + 显式标注）。

#### P1-12 RL 的"OOS 门槛"不是 OOS，"5 seed 中位数"是单次回测

`aiq/rl/train.py:73-92`：
```python
split = int(n * 0.8)
annuals = [evaluate_policy(model, returns[split:], ...) for s in range(5)]
med = median(annuals)
if med < gate: return None
```
两个问题：
1. PPO 的 env 用 `start_frac=0.5`（`env.py:74-79`，`reset` 从 $[0,0.5T)$ 随机起点）→ 训练轨迹可以走到 $T$，**尾部 20% 完全在训练可达范围内**。这不是 OOS，是"训练集内后段"。
2. `evaluate_policy` 显式 `start_frac=0.0`（`env.py:162`）→ `reset()` 里 `rng.integers` 那支不执行 → **5 个 seed 完全等价**，5 次评估的输出逐比特相同，"中位数比单点稳"（`train.py:9-10`）不成立。

**当前风险为零**（`rl.enabled=false`，`rl_target_weights` 首行 `return {}`），但这条注释会让人误以为 RL 经历过 OOS 检验。

**修复**：OOS 段在训练时**物理隔离**（只训练 `[0, split)` 区间，或训练时把 `start_frac` 上界设为 `split/T`），评估段加真随机扰动（例如滑点/成交价抖动）才能让多 seed 有意义。

---

### P2 级（不立即致命，但会持续制造误判）

| # | 位置 | 问题 | 影响 / 修复 |
|---|---|---|---|
| P2-1 | `lgb_model.py:238-239` + `config.yaml:56-66` | `n_estimators=3000` + `early_stopping_rounds=300` + `lr=0.02`：实测 `best_iteration_by_seed` 极差最大 158 树（`[219,377,233]`，中位数 233 → 相对离散 68%）；`[33,38,63]` 也曾出现。早停面在 rank_IC 这个噪声指标上极不平坦 | 多 seed 中位数掩盖了"每个 seed 都是不同复杂度模型"。建议 `min_delta` 或对 IC 做 EMA 平滑后再早停；或直接固定树数（用 CV 选一次，别每个 seed 各选一次） |
| P2-2 | `lgb_model.py:467` | `mae` 语义跨 objective 漂移（0.487 = 概率 vs 0/1 的 MAE） | 改名/分键（同 P1-4） |
| P2-3 | `lgb_model.py:483-484`；`train.py:85` | `icir_valid = mean(IC)/std(IC)` **未年化**（不是 mean/std×√252）；`cv.icir_mean` 是"各折 ICIR 的**算术平均**"，统计上错误的聚合 | 正确做法：把所有折的逐日 IC 拼起来算 pooled mean/std。当前 `cv.icir_mean=1.12` 与 `icir_valid=1.21` 无法互相校验 |
| P2-4 | `lgb_model.py:475`（min 10）、`:403`（min 30）、`auto.py:108`（min 20）、研究脚本 20/30/15 | 逐日 IC 的最小截面股票数口径**五处不一致** | 统一到 ≥30（A 股单日 5000 只，30 只是极低门槛；真问题是**小票日**） |
| P2-5 | `lgb_model.py:281-290` | `fillers` 只对训练集有 NaN 的列建立；验证/推理新出现的 NaN 保持 NaN → 与"fill 0/mean"语义不一致 | LGB 原生处理 NaN，不会崩，但训练/推理分布不同。建议 fillers 覆盖全部 cols（训练无 NaN 的列填该列均值即可，等价 no-op） |
| P2-6 | `lgb_model.py:787` 与 `:803` | `out = pd.Series(pred, index=...)` 赋值两次，第一次是死代码 | 删除 |
| P2-7 | `lgb_model.py:36-48` | `dropna_cols` docstring 说"按样本量>阈值"，实际是 `notna().mean()` 覆盖率 | 注释修正 |
| P2-8 | `labels.py:52-59` | 除权守卫在当前数据上**从不触发**（实测 688: 7/49,952=0.014%；300: 4/119,510；600: 0）。说明 `daily_bar.close` 已是 qfq | 守卫无害但属死逻辑；注释里"label_h=20 时 ~5-8% 标签跨除权"已过期。若将来切回不复权源，这个守卫是**唯一防线**，必须保留并加单测 |
| P2-9 | `lgb_model.py:69-76` | 时间衰减用**自然日**、halflife=365；回灌重训的 `t_max` 与选择模型不同 → 权重基准略有差异 | 影响极小；建议统一用交易日序号 |
| P2-10 | `lgb_model.py:307` vs `features/pipeline.py:194-198` vs `lgb_model.py:733-738` | 三处行业编码算法 | **已核对一致 ✓**：train 侧 `categories=range(n+1)`；feature 侧 `sorted(set(values))` + unknown=n；predict 侧 `sorted(set(values))` + unknown=n。三处同源，无错位 |
| P2-11 | 模型文件反序列化 | `InconsistentVersionWarning`：artifact 用 sklearn **1.4.2** 序列化，当前 venv 是 **1.9.0**（`StandardScaler`、`LabelEncoder`） | 升级依赖后**必须重训**，或把 sklearn 钉进 requirements 并禁止跨版本加载。当前运行未报错，但 scaler 内部状态跨 5 个大版本，属隐雷 |
| P2-12 | `train.py:289-298` | 行业中性化后不 `dropna(target)`；`industry_map` 为空时 `target` 全 NaN → 二分类把 `NaN > NaN = False` 全标 0 → 常数模型 | `degenerate` 能兜住，但失败模式隐晦。建议加 `assert target.notna().mean() > 0.9` |
| P2-13 | `research/eval_regime.py:48-52` vs `:135` | 打印"单模型（现状，regime=特征）"，但 `_train_predict` **无条件 drop 了 `f_mkt_regime`** → 基线与实验臂都少了同一个特征，"分 regime +31% IC"的归因被污染 | 若要复用该结论，必须重跑：基线 = 全量 + 带 `f_mkt_regime`。另 `:155` 的"加权平均"用的是 `np.mean` 不是样本量加权 |
| P2-14 | `research/eval_factors_final.py:171-172` | 打印"基线（生产特征+amihud_5）"，但 `_train_eval(..., extra_cols=[])` 且 `cols` 里剔除了 `ALL_NEW` → **基线不含 amihud_5** | 仅标签错，不影响增量方向；但报表会被误读 |
| P2-15 | `research/eval_forward_sel.py:144-157` | 用**验证集**贪心选因子，无 held-out → 最终"最优组合 IC"必然上偏 | 该脚本产出的因子组合不能直接进生产；须用独立 test 段复核 |
| P2-16 | `research/factor_ic.py:207-219`、`factor_analysis.py:53-64` | 各自复制了一份 `forward_returns`，**缺持有期除权守卫**，且 `H=5`（生产 h=20） | 单因子 IC 筛选的标签与生产不同源 → 排序可能不同。修复：改为 `from aiq.ml.labels import forward_returns`（`auto.py:100-104` 已经这么做了，是正例） |
| P2-17 | `research/eval_objectives.py:103` | `labeled["y_buy"] = 0.0` —— 把 `y_buy` 整列清成 0；`:124` grades 用 `(pct*4).round()`，生产用 `(pct*5).astype(int).clip(0,4)` | 该脚本不做 AUC 所以 y_buy 清零未爆，但属定时炸弹；grades 分档与生产不一致 |
| P2-18 | `stages/ml.py:163-168` | 集成模式下 `save_prediction(model_version=ctx.model_version)`（单个版本号）保存的是**集成均值分** | `compute_ic`/`recent_ic_weights` 会把这个分数当成该单模型的分。建议加 `model_version="ens3"` 之类的合成标识 |
| P2-19 | `lgb_model.py:52-58` `_fill` | 只 fill 有 filler 的列；`fillers` 的键来自训练集 → 与 P2-5 同一件事 | 合并处理 |
| P2-20 | `train.py:374` + `lgb_model.py:242-247` | `fit_labels=binary_median` 时静默把 `engine` 强制成 `lightgbm`（即便 config 写 `blend`） | 若有人把 `engine: blend` 打开，会以为在做双引擎集成，实际只训了 LGB。建议 raise 或显式 warning |

---

### 3.x 已核对为"正确"的关键点（不要在这上面再花时间）

| 项 | 核对方式 | 结论 |
|---|---|---|
| **V1 `np.convolve` 除权守卫索引** | `a1_labels_check.py:v1_align_check`：120 只 × 全历史，用暴力逐 $p$ 窗口（$dr[p+1..p+h]$）比对 `win[h:n-1]>0` | **0 错位**。推导：`dr[j]` = close[j]→close[j+1]；`win[k]` = $\sum_{j=k-h+1}^{k} m_j$；标签 $p$ 的持有窗是 $dr[p+1..p+h]$，取 $k=p+h$ 正好覆盖 → 代码的 `win[h:n-1]` 对应 $p=0..n-h-2$，长度 $n-h-1$ 与 `r` 数组对齐 ✓ |
| **V2 双重去均值** | `a1:a2_v3`：900 只 × 1128 日，`|double − single|` 的 max=2.220e-16 | **代数恒等**：$r-\bar r_{all}-(\bar r_{ind}-\bar r_{all}) = r-\bar r_{ind}$。`ret_fwd_excess` 那一步是**无操作**（不是 bug，是冗余） |
| **`metric="None"` + `first_metric_only=True`** | `a4_lgb_api.py`：`m.booster_.params["metric"] == ['None']` | ✅ 默认 `binary_logloss` 确实被抑制，早停只看自定义 `rank_ic`。2026-08-25 的根因修复是真的 |
| **lightgbm 4.7 `eval_X`/`eval_y`** | `a4`：`inspect.signature(LGBMClassifier.fit)` 含 `eval_X`/`eval_y`（`eval_set` 已 deprecated） | ✅ 生产用法正确 |
| **训练/推理行业码一致性** | 代码三点比对（见 P2-10） | ✅ 一致 |
| **scaler 排除 `f_industry_code`** | `lgb_model.py:216` + predict `:743-747` 用同一 `scaler_cols` | ✅ 训练/推理同口径 |
| **分块 `partial_fit`** | `:221-227`，1e6 行/块 | ✅ 与整表 fit 数学等价（Welford 累积），且是 16GB 机器的必需 |
| **clip ±3 训练/推理双侧** | `:231-232` 与 `:746-747` | ✅ 一致 |
| **推理列序 / 缺列容错** | `:726` `reindex(columns=cols)` | ✅ 语义正确（旧 `features[cols]` 会 KeyError 的历史 bug 已修） |
| **多 seed 平均除数** | `:770-772` 按 `1+len(seed_models)` 除 | ✅ 缺文件时不会静默缩放 |
| **校准器只在通过门槛时保存** | `:537-562`（唯一值≥50 且单调 Spearman≥0.95） | ✅ `calibrate_prob=false` 当前不触发，但机制正确 |
| **regime 判法训练/推理同源** | `build_market_state:578-585, 656` 调用 `detect_regime`；`stages/ml.py:51` 同函数 | ✅ 2026-08-14 已修（此前一致率仅 65.8%，`tr_bull 311 天里只有 130 天推理判 bull`） |
| **`walk_forward` 双缓冲** | `_buffer_available` 用交易日历只推进 `embargo` 天 | ✅ 注释里 2026-08-04 的修复正确（训练到 `train_end` 收盘即可对 `train_end+1` 决策） |
| **`rl.enabled=false` 生效** | `rl/inference.py:74-75` 首行 `if not cfg["rl"].get("enabled", True): return {}`；`grep "from aiq.rl"` 仅 `rl/train.py`、`rl/inference.py`、`tests/`、`scripts/smoke_test.py`、`research/diag_rl_timing.py` | ✅ 不参与决策、无 import 副作用（`gymnasium` 只在 `env.py` 顶层，而 `env.py` 只被 `rl/train.py` 与测试导入） |

---

## 4. 可替代 / 更强算法评估（成本–收益表）

> **前置说明（诚实标注）**：本表"预期 IC 增益"是**工程经验区间**，不是本机实测。唯一可信的判据是做完 P0-1/P0-2/P0-3 之后在同一套**无泄漏 CV** 上重跑 A/B。当前仓库所有历史 A/B（§5）都建立在被污染的评估协议上，**任何一个数都不能直接当基线用**。
> 成本口径：人时 = 编码+测试+一次 A/B 实验的人力；机器时 = 单次完整重训墙钟（当前约 3~5 小时 / 三件套，`lgb_20260910` 从 20:26 到 22:28）。

| # | 方向 | 实现成本（人时 / 机器时） | 预期 IC 增益（估算） | 主要风险 | **建议** |
|---|---|---|---|---|---|
| 1 | **修 P0-1：行业内中位数阈值** | 0.5~1 h / 不变（0 增加） | 不是"增益"，是**去偏**：`f_industry_code` gain 应从 31% 显著下降，行业先验 AUC 从 0.535 → 0.500 | 小行业（STAR 内 median 4 只）标签退化 → 必须配 `<5 只回退全市场中位数`；改完 IC 可能**下降** 0.01~0.02（因为去掉了部分真实可预测性），别把下降当坏消息 | **立刻做（P0）** |
| 2 | **修 P0-2/P0-3：三折切分 + 分桶 CV** | 4~6 h / ×1.5 | 无直接增益，但**让后面所有 A/B 可信**；同时会把当前报告的 IC（0.147）打回 0.12~0.13 量级 | 需要改 `train.py` 编排 + registry 增字段；短期内"指标变丑"会引发误判 | **立刻做（P0）** |
| 3 | **triple-barrier / 止损一致标签** | 2~3 人日 / +10%（路径扫描） | IC 增益不确定（0~+0.01），但**标签-执行一致性**收益大：现行标签假设持有满 20 天不动，而实盘有 `stop_loss_pct=0.08` + `trailing_stop_pct=0.10` + `ma_20 止损` + `time_stop_days=30` → 训练目标的收益分布与真实持仓分布**系统性不同**（真实组合右尾被截断、左尾被截） | 实现复杂度（需实现"首个障碍触发即终止"的路径扫描，并定 barrier 宽度 $\propto$ 个股 $\sigma_{20}$）；改变标签分布后所有阈值（`top_k`/`buy_top_quantile`）需重标 | **推荐做（最高性价比的结构性改进）** |
| 4 | **meta-labeling（二级模型判"要不要下注"）** | 3~5 人日 / ×1.3 | **对最终收益的贡献可能大于任何 IC 提升**：现在的模型按"全截面排序"训练，而下游只要 top 5~8 只 + 行业配额 + 趋势过滤；meta 层可以直接优化"top-K 命中率/胜率" | 二级样本少（只保留 top 20% 候选 ≈ 80 万行）、极易过拟合；需要严格 OOS 与概率校准；与 `combine` 的现有分数融合逻辑冲突（要新增一层分数） | **推荐做（第二优先）** |
| 5 | **特征截面 rank 归一（CSRankNorm）** | 1~2 h / 不变 | +0.005~0.015（qlib 实践对 A 股截面模型稳定有益）；同时压低 `f_market_cap_log`(6~7%) / `f_turnover`(7.5%) 这类"风格 beta 伪装 alpha"的 gain | 对**全部** 107 列做 rank 会丢水平信息（如 `f_ret_20` 的绝对幅度）。只对"截面可比"的相对类特征做；且必须与 P0-1 一起做，否则 rank 后的特征又会被行业先验吃掉 | **推荐做（低成本高确定）** |
| 6 | **修 `factor_analysis.py` + 常规化风格中性化诊断** | 2~3 h / 每次 +15 min | 无直接增益；**防止继续在"伪 alpha"上做决策**（该脚本设计的"市值/换手中性化后 IC"正是识别风格 beta 的唯一手段） | 无（纯诊断） | **推荐做（diagnostics 缺口）** |
| 7 | LambdaRank / 排序目标 | 1 h（改 config，代码已支持）/ 不变 | `config.yaml:32` 说"排序语义在 combine 池内 rank"，`eval_objectives` 里 binary 已在同预算下胜出（逐日 IC 0.0881 vs 回归 0.0693）。**P0-1 修完后必须重跑一次** A/B（因为标签变了） | 与 `fit_labels=binary_median` 互斥（`lgb_model.py:242-243` 显式 raise）；grade 分档在生产 `(pct*5)` 与研究 `(pct*4).round()` 两套；XGB ranker 分支早停指标是 rank IC 但 `label_gain` 是线性 `range(5)` | **P0 修完后重跑 A/B 再定；不单独做** |
| 8 | 多模型 stacking（LGB + XGB + CatBoost + ElasticNet） | 2~3 人日 / ×2.5（CatBoost 慢） | rank-blend LGB+XGB：+0.003~0.008（同族 GBDT、同特征同标签，相关性极高）。加 CatBoost：+0.002~0.005。加 ElasticNet：**要么是 0（线性模型在这种弱信号+非线特征下 IC 0.02 级）**，要么需要重做特征 | 16GB 机器已因训练 OOM 两次（`lgb_model.py:195-198, 217-220` 均为此加固）；`engine=blend` 与 `fit_labels=binary_median` 互斥 → 打开 blend 就自动丢掉当前最好的目标函数 | **低成本版做**：只把 `engine: blend`（LGB+XGB rank-mean，代码已就绪）在**全量模型**上跑一次 A/B；**不做** CatBoost / ElasticNet |
| 9 | 神经网络（MLP / GRU / Transformer） | 10~20 人日 / ×5~×10，GRU 需内存 ×50 | 在 5M×107、信噪比 ~0.5%、非平稳、无 GPU 训练管线的条件下：MLP 大概率 ≈ GBDT 或更差；GRU/Transformer 本机内存不可行 | 本机 16GB + 无 GPU（`_gpu_available()` 探测的是 XGBoost CUDA，不是 torch）；调参与正则成本极高；一旦上线，可解释性/回滚能力归零 | **明确不做**（除非 P0 全部修完 + 拿到 GPU + 数据量/中性化都到位） |
| 10 | 样本权重方案扩展 | 0.5 人日 / 不变 | 主要是稳健性：① $w\propto 1/n_{g}$ 或 $\mathbb 1[n_g\ge10]$ 抵消 P0-1 的组规模偏置（**P0-1 的过渡缓解**）；② 低波动日权重高（截面 $\sigma^{-1}$）；③ focal-style 对"边缘样本"降权 | 时间衰减权重（halflife=365）已在用，叠加多种权重容易互相抵消；需逐一 A/B | **做 ① 作为 P0-1 的临时缓解**（如果 P0-1 的完整修复要排队）；②③ 观察 |
| 11 | 分板块建模 | 见 §6 | 见 §6 | 见 §6 | **不拆模型**（见 §6） |
| 12 | IC 加权集成（`ensemble_weighting: ic`） | 0 h（代码已就绪，改 config）/ 不变 | `registry.recent_ic_weights` 用近 20 日已实现 IC 加权。但：近 20 日的 IC 估计噪声 sd≈0.10/√20≈0.022，而成员间真实 IC 差 ≈0.02 → **信噪比 ≈1**，权重基本是噪声 | 权重噪声会放大回撤；且 `recent_ic_weights` 用的是 `prediction` 表里被集成污染过的分数（P2-18） | **不做**（等成员数 ≥5 且 lookback ≥60 日再说） |

**优先级建议（按 ROI 排序）**：
```
P0-1（行业内中位数） → P0-2/P0-3（评估协议） → #5（CSRankNorm）+ #6（诊断修复）
→ #3（triple-barrier） → #4（meta-labeling） → 重跑 #7 A/B → 视情况 #8 blend
```

---

## 5. 历史实验结论汇总（`research/*.py` 与 config 注释里的实证，避免重复走弯路）

> 每条给：**结论** / **出处** / **可信度**（✅ 可复用 / ⚠️ 有条件 / ❌ 不可用）

### 5.1 已落地并被生产采纳

| 结论 | 出处 | 可信度 |
|---|---|---|
| `label_h=20` 优于 5：ICIR 0.748 vs 0.469 | `config.yaml:21`；`research/eval_label_h.py` 的实测脚本 | ⚠️ 该脚本用 `ret_fwd_excess` + 无 scaler/clip + 固定 600 树，不复现生产；但 h=20 与 `time_stop_days=30`/`rebalance_every_days=0` 的一致性是对的 |
| `fit_labels=binary_median` 优于回归：全量实验逐日 IC 0.0881 vs 0.0693 | `config.yaml:27`；`research/eval_objectives.py` | ⚠️ 结论方向可信（二值化对极端收益稳健），但 **P0-1 说明这个"优"里混了行业先验的成分**；修完 P0-1 必须重跑 |
| `learning_rate=0.02` 最优（0.05→12 树；0.02→136 树 ic_valid +9%、ICIR 0.64；0.01→221 树 IC 略降） | `config.yaml:57` | ⚠️ 单变量扫描，且树数被早停噪声主导（P2-1） |
| **早停根因**：`first_metric_only=False` 使 `binary_logloss` 与 `rank_ic` 竞争触发早停 → 多 seed 树数 [3,42,2] 式分叉。修复 = `metric:"None"` + `first_metric_only=True` + 多 seed 中位数 + `walk_forward_median` 回灌 | `HANDOFF_20260826.md` L64；`lgb_model.py:370-413` 注释 | ✅ **已核准**（`a4` 实证 `params['metric']=['None']`），这是本仓库质量最高的一次根因调查 |
| 早停指标从"混池 spearman"改"逐日 spearman 均值"：混池第 ~75 轮见顶 +0.1025 后阴跌，逐日均值上行至 ~500 轮 +0.1216 | `lgb_model.py:394-399` 注释 | ✅ 方向正确（早停指标必须与注册指标同定义），已实现于 `_daily_ic_score` |
| `drop_features=[]`（保留 `f_industry_code`）：去掉后早停 3-6 棵、输出概率挤在 0.50±0.7%、无区分度 | `config.yaml:28`；`MORNING_REPORT_20260825.md` §3 | ✅ 现象可信；**但注意这正是 P0-1 的可利用性来源**——去掉行业码模型就学不动，说明它的预测力大量来自行业类别先验 |
| 市值中性标签不可行：`fundamental.market_cap` 全 NULL；且原模型市值中性化后 IC=0.0000（全部预测力来自小市值暴露） | `config.yaml:22`；`train.py:251-254` | ✅ 结论成立；`f_market_cap_log` 已由 `daily_valuation` 补齐（`pipeline.py:532-535`），所以现在**可以做**了 —— 而 P0-1 恰好又引入了"行业规模"这个 size 代理 |
| 训练限定"行情完整的股票"（`train_min_bars=1200`）：全量 5533 只 cv IC≈0，800 只大票 valid IC +0.056 | `train.py:312-327`；`config.yaml:29` | ⚠️ 用的是"历史长度"而非"流动性"筛选（`eval_ic_boost.py` 的 amount 中位数法未落地）。两者不等价：历史长度剔掉次新，流动性剔掉小票 |
| `use_ranker=false`、`monotone_caps=false`、`calibrate_prob=false` | `config.yaml:32,48,49` | ⚠️ `calibrate_prob=false` 的理由（isotonic 在弱信号下退化为常数映射，`lgb_model.py:528-536`）✅ 成立；ranker/monotone 的"反向证据"记录不完整，且 `eval_model_knobs.py` 是唯一可信的复评入口（但它不传 `industry_map`） |
| 行业动量特征（`f_ind_mom_10/20/60`）：$\rho(\text{score}, mom_{20})=-0.203$，模型看不见"行业正在走强" | `pipeline.py:206-213`；`M4 2026-08-21` | ✅ 诊断可信 |
| 估值因子：`pb_mrq` 低市净率单因子 IC **−0.032**、模型级 +5% IC | `pipeline.py:513-516`；`research/eval_valuation.py` | ✅ 已落地 `f_pe_ttm/f_pb_mrq/f_ps_ttm/f_turnover/f_market_cap_log` |
| `amihud_5` 已落地为生产特征 | `features/technical.py:71` | ✅ 其余候选（`mom_20_5`/`min_ret_5`/`max_ret_5`/`zero_ret_days`/`amount_cv`/`overnight`/`range_pct`/`close_loc`/`streak`）**均未落地** |
| `top_k_recommend=5`（40 只分散 -8.83% vs 5 只 +10.58%） | `config.yaml:123` | ⚠️ 回测口径（见 P1-7 对 `backtest_compare` 的质疑；此项出自更早的回测，未知是否同源） |
| 换仓频率：每日换仓 -19.7%、20 交易日 +11.3%（唯一两窗口均为正的频率） | `config.yaml:127-130` | ⚠️ `rebalance_every_days=0`（取 `label_h`）与 h=20 对齐 ✅ 逻辑自洽 |
| 动量 blend 冗余：`momentum_blend_weight=0.0` | `config.yaml:120` | ✅ A/B 结论，成本为零，保留即可 |
| 分 regime 训练 IC +31%（0.0645→0.0848，熊市 0.14 是单模型两倍） | `train.py:416-417` 注释；`research/eval_regime.py` | ❌ **归因被污染**（P2-13：基线臂也 drop 了 `f_mkt_regime`）+ P0-3（13/37 天）。**若要保留三件套，必须重跑** |
| RL 无决策价值：OOS 回测 RL 58.6% vs 等权 top-k 71.2%（-12.7pp，夏普 0.73 vs 0.96） | `config.yaml:87-90` | ⚠️ 结论方向与 `diag_rl_timing.py` 实证的时序 bug（`returns[t+1]` → `returns[t]`）一致：修完 bug 后仍不行 → 禁用是合理决定。但 P1-12 说明"OOS 门槛"从未真正生效 |

### 5.2 已尝试但**明确不该再走**的弯路

| 弯路 | 出处 | 为什么别再走 |
|---|---|---|
| 堆因子（加第 N 个因子提升 IC） | `eval_ic_boost.py:3-4`："IC 0.0597→0.0741 后再加因子不升反降" | 共线性稀释；且 107 列 × 5 年 × 5500 只的有效自由度已被榨干 |
| 双重中性（市场 + 行业）当成两个实验 | `eval_ic_boost.py:127-128` | **代数恒等**（§V2），两行结果必然相同 |
| 前向贪心选因子（`eval_forward_sel`） | `eval_forward_sel.py` | 验证集贪心 → 上偏；且未落地任何因子 |
| 超低 lr（0.0067）+ 极小 `min_child_samples` 的 TPE 搜索 | `tuning.py:123-127` 注释："首轮搜索结果在全量训练退化（cv IC≈0）" | 子样本过拟合 + 边界偏好；`tune.enabled=false` 是正确决定 |
| 用 MAE 做早停 | `lgb_model.py:411-413`："MAE 在第 1 棵最小，best_iteration=1 是单日模型" | 已修 |
| `min_best` 强制多树（防止树太少） | `lgb_model.py:427-429`："实证（161913/153108 整年回测 -19.5%~-23.7%）" | 已删，正确 |
| 强制 `f_industry_code` 数值单调约束 / 用 `categorical_feature` 列名参数 | `lgb_model.py:292-296`："lightgbm 4.7 sklearn API 传列名被静默忽略" | 已修（改 category dtype） |
| 用 `fundamental.market_cap` 做市值中性 | `config.yaml:22` | 全 NULL，曾用**硬断言**防止"假中性化"——这个断言是好实践，别删 |

---

## 6. 面向"科创板 / 普通A股 双轨拆分"的建模方案建议

### 6.1 先把事实摆清（本次实测）

| 板块 | 只数 | 日线中位长度 | 总行数 | 行业数 | 行业内股票数（中位/最小/最大） | 行业内 <10 只的行业 |
|---|---|---|---|---|---|---|
| 科创板 688/689 | **612** | 1242 | 715,427（9.3%） | **66** | **4** / 1 / 100 | 49/66（74%） |
| 创业板 300/301/302 | 1,400 | 1465 | 1,867,684（24.3%） | — | — | — |
| 主板 600/601/603/605/000/001/002/003 | 3,523 | 1635 | 5,095,179（66.4%） | 228 | 9 / 1 / 154 | 118/228（52%） |
| 全市场 | 5,533 | — | 7,678,290 | **232** | 12 / 1 / 154 | 94/232（41%） |

（`DESIGN_two_layer.md` 假设的是"~496 行业 × 1200 交易日"；实际 232 行业 —— 设计文档的行业粒度假设偏乐观一倍。）

`detect_regime` 全历史重放：neutral 81.1% / bear 10.3% / bull 8.6%。

**关键推导：如果完全分板块 + 分 regime 建模（3 板块 × 3 regime = 9 个模型）**

科创板 bull 桶的验证集行数 ≈ $612 \times 1242/1200 \times 8.6\% \times 20\% \approx$ **1.3 万行**，对应验证日数 ≈ $1242 \times 8.6\% \times 20\% \approx$ **21 个交易日**。
对照 P0-3 的现状：**37 天就已经让 bull 模型的 ICIR 变成 2.24（不可信）**。21 天比 37 天更糟。

→ **完全拆 9 个模型的方案，样本量不够。否决。**

### 6.2 三个候选方案对比

| 方案 | 做法 | 样本量要求 | 优点 | 缺点 | 判定 |
|---|---|---|---|---|---|
| **A. 单模型 + board 特征**（现状近似） | 现有 107 列 + `f_is_688`/`f_is_300`；`rank_group_cols=["date","board"]`（仅 LambdaRank 用）；`board_pool_normalize=true`（已在 `decision.py`/`aggregator.py` 实现） | 无 | 零改动、样本量最大 | ① `f_is_688` 只占 9.3% 样本，GBDT 很难长出有效分裂；② **行业内去均值把 20cm 与 10cm 混成一组**（同一"行业"里既有 688 又有 600）→ 行业均值被 20cm 的高波动污染；③ 标签的板块差异完全没处理 | ⚠️ 作为**兜底**可以，但它连"板块识别"这层都没真做 |
| **B. 完全分板块建模**（3 模型 × 3 regime = 9） | 每板块独立特征/标签/训练/注册/CV | 科创板 bull 桶验证 21 天 | 制度差异（20% vs 10% 涨跌停、最小 200 股 vs 100 股）建模最彻底 | 样本量严重不足（见上）；9 个模型 × 每次重训 3~5h → 机器时 ×3；9 套 metrics 的审计成本；回滚复杂度 ×3 | **否决** |
| **C. 分层（板块内截面归一）** | 单模型，但标签/特征/打分三处都按板块归一 | 无（不拆样本） | 拿到 B 的 90% 收益，样本量不变 | 需要在 3 个位置改代码；`f_industry_code` 的语义变成"板块×行业" | ✅ **推荐** |
| **D. 按"涨跌幅制度"拆两轨**（10cm 轨 = 主板+中小板；20cm 轨 = 创业板+科创板） | 2 模型 × 3 regime = 6（或 2 模型 × 1 = 2） | 20cm 轨：2012 只 / 2.58M 行 / 占比 33.6% → bull 桶验证 ≈ **4.4 万行 / 70 日** | ① 制度差异的**真实来源**是涨跌幅限制，不是"科创 vs 主板"；② 20cm 轨样本量是科创板的 3.3 倍，足以独立建模 + 独立 CV；③ 用户诉求（科创板不要被主板模型压住）同样被满足 | 与用户原话"科创板 vs 普通 A 股"不完全一致（创业板会被划到 20cm 轨） | ✅ **推荐（若一定要拆模型，按这个拆）** |

### 6.3 推荐方案：C 为主 + D 的元数据 + 保留 A 的兜底

**第一步（0.5~1 人日，无样本量代价）——把"分层"补到标签和特征层**

1. **标签**：`train.py:289-298` 的分组键从 `["date", "f_industry_code"]` 改为 `["date", "board", "f_industry_code"]`。
   理由：现在同一个 `f_industry_code` 组里混着 20cm 和 10cm 股票，行业均值 $\bar r_g$ 被两种波动制度混合污染；分组后每个板内行业各自居中，$y$ 的板块尺度差异被消掉。
   ⚠️ 与 P0-1 必须**一起**改（否则行业内中位数在小板块组里退化更严重）。
2. **特征**：对"截面可比"的比值/分位类特征做 **板块内** rank 归一（`groupby(["date","board"])` 的 pct rank），而不是全市场 rank。这等价于把 `board_pool_normalize` 从"打分层"上移到"特征层"。
3. **打分**：`board_pool_normalize=true` 已在 `decision.py:211` + `aggregator.py:61-64` 实现 —— **保持开启**（注意 `config.yaml` 里没有这一项，走的是 `config_schema.py:191` 的默认 True，建议显式写进 config.yaml，避免"读了开发库配置"之类的错位事故重演）。
4. **`f_industry_code` 改语义**：由 `_add_industry_cs`（`pipeline.py:194-198`）输出 `board × industry` 组合码（232 行业 × 3 板块 ≈ 400 档）。这样"行业身份"与"制度身份"用一个类别列表达，GBDT 可以自己决定要不要拆。

**第二步（判断是否需要拆模型）——用第一步之后的 A/B 决定**

- 若第一步之后 `f_industry_code` / `f_is_688` 的 gain 仍高、且**分板块计算的分层利差（top20% − 板块内均值）在两个板块都为正** → 不需要拆模型。
- 若某一板块的分层利差显著为负（典型症状：科创板高分股系统性跑输）→ 再考虑方案 D（20cm/10cm 两轨），**不要**按 688 vs 主板拆。

**为什么坚持"不按科创板单独拆模型"（三条硬理由）**

1. **样本量**：612 只 × 1242 日中位日线 = 71.5 万行，占全样本 9.3%；乘 bull 8.6% × 验证 20% → **约 1.3 万行 / 21 个交易日**。而 P0-3 已证明 **37 个交易日的验证样本会让 ICIR 失真到 2.24**。
2. **行业中性化在科创板内失效**：科创板 66 个行业、行业内股票数**中位数 4 只**、74% 的行业 <10 只。P0-1 的修复方案（行业内中位数）在 $n\le4$ 的组里几乎不可用（$n=1$ 标签恒等于 0，$n=2$ 时 60.1% 被标 1）。**科创板单独建模 = 强制把标签质量再降一档。**
3. **制度差异可以被特征吸收**：20% vs 10% 涨跌停的真实影响是"波动率、跳空幅度、日内极值分布"的尺度差异 —— 而这些在现有 107 列里已有表达（`f_volatility_20/60`、`f_logvol_20`、`f_amp_*`、`f_is_688`/`f_is_300`），加上 §6.3 第一步的板块内归一后，剩余差异应该很小。**用类别列 + 截面归一吸收，比用独立模型吸收的样本效率高一个数量级。**

**第三步（可选，1~2 人日）——板块感知的组合层**

如果最终还是要"科创板不受主板模型压制"，**最省的做法不在模型层，而在组合层**：
- `signals.max_star_frac=0.3` 已有（科创板候选占比上限）；
- 补一个 `signals.min_star_frac`（下限，例如 0.1）作为"双轨"的显式表达；
- 板内 rank 后各自取 top-M 再合并（`aggregator._normalize_pool` 的 `board_map` 分支已经在按板块分池，只需在 `combine` 的 top-K 选择里加一条"每板块至少 N 只"）。

这样"双轨"是**组合决策**，而不是"用 21 天验证样本训出来的第二个模型"。这与 `DESIGN_two_layer.md` 的核心哲学一致（"行业/板块暴露应该被显式管理，而不是被选股模型隐式学习"）。

---

## 7. 附录：复核命令与脚本

所有脚本位于 `E:\ai-quant\research\_audit_C\`，**全部只读**（sqlite `?mode=ro`、`joblib.load` 不覆盖）。

```powershell
$env:PYTHONPATH = 'E:\ai-quant'
$env:AIQ_CONFIG = 'E:\aiq-portable\config\config.yaml'
$py = 'D:\ai-quant-data\venv\Scripts\python.exe'

& $py -X utf8 E:\ai-quant\research\_audit_C\a1_labels_check.py       # V1 守卫对齐 / V2 双重去均值 / V3 阈值语义 / V4 板块样本
& $py -X utf8 E:\ai-quant\research\_audit_C\a2_group_registry.py     # 行业规模 / 守卫活跃度 / 全universe标签+行业先验AUC / registry
& $py -X utf8 E:\ai-quant\research\_audit_C\a3_bias_regime_registry.py  # 组规模→正例率 / regime桶样本量 / registry可审计性
& $py -X utf8 E:\ai-quant\research\_audit_C\a4_lgb_api.py            # lightgbm 4.7 签名 / metric=None / predict 返回类标签
& $py -X utf8 E:\ai-quant\research\_audit_C\a5_gain.py               # 6 个已注册模型的特征增益（中性化前后对照）
```

本次审计的关键实测数字（供交叉复核）：

```
V1 守卫对齐        120 只 × 全历史，错位 0
V2 双重去均值      max|double − single| = 2.220e-16
V3 逐日阈值         mean −0.003130  sd 0.003217  range [−0.017613, +0.001497]
                    |阈值|<0.002 的日期占 46.2%
                   全市场阈值正例率 48.96% ；行业内中位数阈值 43.82% ；一致率 86.71%
                   行业正例率（全市场阈值）42.7%~56.0%  sd 2.97pp
E  组规模→正例率    n=1 97.6% / n=2 60.1% / 3-4 57.2% / 5-9 54.6% / 10-19 51.8% / 20-49 50.4% / ≥50 48.0%
   行业先验 AUC     0.5352（全样本）/ 0.5351（逐日截面均值，788 日）
F  regime 分布     neutral 81.1%(977d) / bear 10.3%(124d) / bull 8.6%(103d)
   带标签行数      neutral 3,016,343 / bear 600,497 / bull 548,946
G  registry        42 条 lgb：active 36 / retired 6
                   metrics 键无 target_col/label_h/label_industry_neutral/fit_labels
   生产三件套       ic_days 223/37/13 ；refit_n_est 全=361 ；终端树数 564/188/233
                   auc_y_buy 0.5358/0.5298/0.5260 ；mae 0.4873/0.4860/0.4934
H  特征增益         f_industry_code 29.83%(中性化前) → 30.11% → 34.09% → 31.44%(当前)
                   行业类 9 列合计 35.48% → 36.20% → 40.42% → 37.78%
```

---

*报告结束。所有 `file:line` 对应基线 commit `8b76f4f` + 工作区未提交改动（`aiq/ml/*`、`aiq/pipeline/train.py` 与基线一致，无本地改动）。*
