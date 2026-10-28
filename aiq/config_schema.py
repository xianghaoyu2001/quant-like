"""配置 schema（pydantic 校验 + 类型化访问）。

load_config() 保留返回 dict（兼容旧调用方），但加载时经过本模块校验：
未知 key 给出警告、类型/值错误在启动时即报错（带明确字段路径），
杜绝"拼错 key 静默用默认值"与"类型错误运行时才炸"两类问题。

新代码推荐用 load_app_config() 获得类型化 AppConfig。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class PathsConfig(BaseModel):
    data_dir: str = "./data"
    db_file: str = "aiq.db"
    # 日线数据版本（2026-10-23）：v1 = 原始混装复权基；v2 = baostock 统一前复权
    # 影子版本（scripts/rebuild_bars_v2.py 生成）。留空 = 用 registry.DATA_VERSION。
    # 切换前请先跑校验：两版本日收益相关性、|收益|>21% 行数、2026-08 源切换点连续性。
    data_version: str | None = None


class DataConfig(BaseModel):
    """数据层配置（2026-10-27 t2 审计/config 组：新键集中进 schema 才受校验）。

    旧行为：这些旋钮只写在脚本/环境变量里，拼错键名会被静默忽略；
    进 schema 后由 `validate_config` 对未知键告警、对类型错误启动即报错。
    """

    # 前复权价格「回补窗口」（自然日）：增量写库时对最近 N 天的 qfq 价格做
    # 整段重算，修正除权/源切换造成的价格跳变。90 天覆盖大多数分红送转窗口。
    qfq_backfill_days: int = 90


class UniverseConfig(BaseModel):
    boards: list[str] = ["688", "689", "300", "301", "600", "601", "603", "605",
                         "000", "001", "002", "003"]
    include_main_board: bool = False
    exclude_st: bool = True
    min_market_cap: float = 20e8
    min_price: float = 5.0
    max_price: float = 500.0
    top_n_candidates: int = 20

    @field_validator("min_price", "max_price", "min_market_cap")
    @classmethod
    def _nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError("股票池过滤阈值不能为负")
        return v

    @field_validator("top_n_candidates")
    @classmethod
    def _topn(cls, v: int) -> int:
        if not 1 <= v <= 200:
            raise ValueError("top_n_candidates 应在 1~200")
        return v


class LgbParams(BaseModel):
    n_estimators: int = 1000
    n_jobs: int = 8          # 多线程训练（默认单线程是训练慢主因，8 核机器）
    learning_rate: float = 0.05
    max_depth: int = 6          # 与 config.yaml 一致；缺失会导致 load_app_config() 丢字段
    num_leaves: int = 31
    min_child_samples: int = 20
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    lambda_l1: float = 0.1
    lambda_l2: float = 0.1
    early_stopping_rounds: int = 100
    seed: int = 42
    # P0（2026-10-23 实验实证）：高基数类别特征的正则化。f_industry_code 有 66~231 个
    # 取值，配噪声很大的二值标签时 LightGBM 会用它**记忆训练残差**——实测 gain
    # 占 40%，但把它压住后测试 IC 从 0.1166 → 0.1239（+6.3%）、ICIR 1.52 → 1.60；
    # 完全去掉则 IC 持平（0.1161）而 ICIR 升到 1.80。即该特征对预测力零贡献、
    # 只带来不稳定。以下三个参数是抑制手段（比直接删列保守，保留行业内交互）。
    cat_smooth: int = 100          # 类别平滑（默认 10 → 100）；越大越不信任少样本类别
    max_cat_threshold: int = 8     # 单个类别分裂最多考虑的取值数（默认 32 → 8）
    min_data_per_group: int = 200  # 每个类别取值的最小样本数（默认 100 → 200）


class MlConfig(BaseModel):
    label_h: int = 5
    # 多周期标签集成（2026-10-23）：每个元素训一个独立模型，推理取各模型分数的
    # **横截面 rank 平均**（复用 lgb_model.predict_ensemble）。长度=1 即现行单周期。
    # 动机：h=20 单周期看不到短周期反转信息；多周期 rank 平均是降单周期噪声的
    # 标准做法，且几乎不增加特征构建成本（特征只建一次）。
    horizons: list[int] = [20]
    # 标签口径开关（2026-10-23）：forward=现行"T+1 开盘入场、T+1+h 收盘出场"的
    # 收益标签；triple_barrier=三屏障（先触止盈/止损者平仓，否则期末平仓）。
    # 后者让标签与真实退出规则（止损 8%/12%、移动止盈 10%/15%）对齐——
    # 现在模型在优化一个和风控不同的目标。A/B 通过后再切换。
    label_mode: Literal["forward", "triple_barrier"] = "forward"
    triple_barrier_up: float = 0.10    # 上轨（止盈）
    triple_barrier_dn: float = 0.08    # 下轨（止损）
    # 标签数值变换（2026-10-23 第一性原理）：
    #   raw      → 原样（现行行为，逐字节不变）
    #   rank_pct → 逐组(日期[,行业]) 截面秩百分位，居中到 [-0.5, +0.5]
    #
    # 动机（顺序很重要，这是本轮最核心的一个判断）：
    #   `fit_labels=binary_median` 把 20 日收益压成"是否高于组内中位数"——
    #   一只 +30% 与一只 +1.01%（刚好过中位）拿到**同一个标签**。而 top-K 选择
    #   恰恰依赖幅度（决定谁排第一）。这解释了一个长期矛盾：完整口径 IC 0.17、
    #   十分位单调性 1.000，但 top-K 净 alpha 只有 +2.36%、胜率 57~66%——
    #   **模型排得对方向，挑不出大赢家**。
    #   当初选 binary 的理由是"MSE 被肥尾劫持（binary 逐日 IC +27%）"——那是
    #   **稳健性问题**，正确药方是稳健损失/秩变换，而不是扔掉幅度。
    #   rank_pct 后目标分布是均匀有界（无肥尾），MSE 回归即可稳健，且**完全保留
    #   排序信息**（秩是排序的充分统计量）。
    # ⚠️ 仅在 `fit_labels=continuous` 下有意义：若仍用 binary_median，对秩再做
    #   中位数二值化等于只取符号，与 raw 二值化近乎等价（会在日志里告警）。
    label_transform: Literal["raw", "rank_pct"] = "raw"
    # 缓存后置的额外因子（2026-10-23）：由 aiq/features/extra_factors.py 计算，
    # **不改 features/pipeline.py**（那会让特征缓存指纹失效、已建缓存作废）。
    # 空列表 = 关闭（默认，行为逐字节不变）。
    # 现有可用因子：
    #   float_ratio —— 流通市值/总市值（A 股"解禁压力"代理）。实测跨股票 0.736~0.997，
    #                  与现有 107 列不共线（现有只有 f_market_cap_log 这个绝对水平）。
    # 注意：dividend_yield / net_profit_yoy 两列在库里覆盖率 **0.00%**（空列），
    #      不能靠现有数据补，需先抓取——不要把它们加进这里。
    extra_factors: list[str] = []
    # 额外裁剪的特征（2026-10-23）：与 `drop_features` 分开，因为**轨级配置会覆盖**
    # `ml.drop_features`（科创轨已配 [f_cu_mom_20, f_cu_mom_60]），而这里需要
    # "在轨配置之上再裁几列"。两者在训练前合并生效，作用于**缓存之后**，
    # 因此不改变缓存指纹、可对同一份缓存做 A/B。
    #
    # 2026-10-23 实测（109 列模型，逐日截面秩相关，|ρ|>0.9999 且比较 gain）：
    #   轨内常数（零信息）：f_is_688（主板恒 0 / 科创恒 1）、科创轨 f_is_300（恒 0）
    #                      —— 它们是"并集单模型"时代的板块哑变量，分轨后无意义
    #   真重复：f_gap_1（≡f_gap，gain 0.00）、f_vol_skew（≡f_vol_change，0.08%）、
    #           f_limit_streak（≡f_limit_up_flag，0.11%）
    # 建议值（两轨通用）：
    #   [f_is_688, f_is_300, f_gap_1, f_vol_skew, f_limit_streak]
    # 在 SNR≈1% 的截面问题上，减少无信息维度比增加容量更重要。
    drop_features_extra: list[str] = []
    # ===== 评估口径 / 部署口径分离（2026-10-23 第一性原理，最高优先级架构改动）=====
    #
    # 问题：`refit_excludes_test=True` 让**部署模型永远不看最近 15%（约 11 个月）**——
    # 而那一年的样本恰恰是 sample_decay 权重最高的。实测后果：新模型 train_end
    # = 2025-11-19，而旧模型 `deployed_from=full_window_refit`（train_end=2026-10-22）。
    #
    # 更糟的是它让**任何模型 A/B 都失效**：拿"全窗口 refit（样本内）"和"排除 test
    # （样本外）"两个模型在同一窗口比 alpha，必然偏向样本内那个。
    # 2026-10-23 实测：主板旧模型净 alpha +2.34% vs 新模型 +0.75%（配对 t=3.04，
    # 朴素读法"A_WINS 旧模型"）——但旧模型 `deployed_from=full_window_refit`，
    # 它**训练时就见过评估窗口**。这个比较是无效的。
    #
    # 正解：**一次训练产两个产物**，各司其职——
    #   ① 评估产物 `<version>_eval`：refit 只用 train+valid（test 完全不可见）
    #      → 它身上的 ic_test/icir_test 是诚实 OOS，A/B 与质量门都看它；
    #   ② 部署产物 `<version>`：refit 用 train+valid+**test**（全部数据）
    #      → 实盘性能最好；metrics 继承自①并标注
    #        `metrics_source=selection_model_terminal_holdout`（**不可当 OOS 引用**）。
    #
    # 默认 False（保持现有行为）。打开后：
    #   - `run_training` 返回的 model_version 是部署产物（实盘用）；
    #   - 评估产物以 `_eval` 后缀留在 registry（status 可能被同桶退役覆盖，但
    #     metrics_json 完整保留，供 `scripts/eval_ab.py` 与审计追溯）。
    # ⚠️ 打开后 `train_end_date` = 数据末日 → eval_ab 的"样本内"护栏会正确报警：
    #    要比模型就用 `_eval` 产物比，不要拿部署产物比。
    deploy_refit_all: bool = False
    min_best_iteration: int = 1      # 树数门槛只拦完全退化——退化看 n_distinct_pred/std（degenerate 标志），best_iteration 小不退化（lgb_20260810_233655: 1 棵 IC 0.037 有效）
    ensemble: list[str] = []  # 实盘周期多模型 rank-平均（版本号列表；空=单模型）
    min_auc: float = 0.50     # 质量门 AUC 下限——P0（2026-10-23）改用 auc_fit（模型真正
                              # 拟合的那个二值标签），不再用绝对收益标签的 auc_y_buy
    # 2026-10-27（t2 审计 B9）：默认 0.02 → 0.05。实测生产模型 ic_test 0.10~0.14、
    # 回灌部署文件 ic_test_refit 更高；0.02 的门等于没有门（只有完全崩坏才拦）。
    # 注意：YAML 显式写 min_ic 时以 YAML 为准（LIVE/SERVER 配置由 Lead 同步）。
    min_ic: float = 0.05      # 质量门 IC 下限（主门）：
                              # 优先级 ic_test_refit → ic_test_selection → ic_test → ic_valid
    # 2026-10-27（t2 审计 B4/B5）：评估样本量下限（交易日）。
    # 旧默认 0 = 关闭，一个只用 5 天算出的 IC=0.3 也能过门；60 日 ≈ 生产
    # test 段（162 日）的 37%，合成数据/短窗口单测可显式设 0 关闭。
    min_test_days: int = 60
    recent_ic_60d_tolerance: float = -0.005  # 近60日IC容忍下限（持续下跌市允许微负）
    # 2026-10-26：对**任意特征列**做逐日截面残差化（泛化自 residual_neutral_size）。
    # 用于剥离风格暴露（如 [f_ret_60] 剥动量、[f_market_cap,f_ret_60] 剥市值+动量），
    # 检验模型的"纯 alpha"。空列表 = 不启用（旧行为）。
    # 2026-10-26 用户决策：**训练板块**与**交易池**解耦。
    # 空列表 = 全 A 股训练（默认）；非空 = 只在这些代码前缀上训练。
    # 背景：用户只能买普通 A 股（无创业板/科创板权限），交易池收窄到主板后，
    # 若训练池跟着收窄会少 40% 样本、25% 的行业组不足 5 只 → 行业中性标签退化。
    # 用户明确要求"全 A 股训练然后分出来"，故训练默认全市场、交易只主板。
    train_boards: list[str] = Field(default_factory=list)

    # 2026-10-26：**研究评估 / 生产更新分离**（审计：生产阶段应用截至训练时标签
    # 已成熟的全部数据重训）。false = 研究模式，最后 ~160 日留作 test（可算诚实
    # ic_test_refit）；true = 生产模式，test 并入训练，部署文件无独立 OOS 成绩。
    train_on_all: bool = False

    # 2026-10-26：标签极值上限（|20 日前向收益| 超过即置 NaN）。0 = 用 h 自适应
    # 公式（h=20 时约 171，只拦数据损坏）。显式给 1.0 等价于旧的"删掉 20 日翻倍
    # 以上样本"口径，用于 A/B 验证极端样本对 rank IC 的影响。
    label_max_abs_ret: float = 0.0

    # 2026-10-27：特征契约版本不一致时是否硬失败。
    # False（默认）= ERROR 日志继续预测（不中断交易）；
    # True = 抛异常（CI / 上线前校验用）。
    strict_feature_contract: bool = False

    # 2026-10-27（Codex 验收 §二.1）：旧模型缺 data_version/label_h/
    # label_mode/契约版本时，**默认视为不兼容**（不再自动放行）。
    # 迁移期如需继续使用某些旧模型，在这里显式列出其 model_version
    # —— "由经过核验的迁移清单明确授权"。
    legacy_compat_models: list[str] = Field(default_factory=list)
    residual_neutral_cols: list[str] = Field(default_factory=list)
    residual_neutral_size: bool = False      # Alpha v2 Exp1：市值中性标签（实证原模型市值中性 IC=0——全部预测力来自小市值）
    label_industry_neutral: bool = False     # 两层架构 P1（2026-08-25 用户拍板）：训练标签按(日,行业)去均值，
                                             # 模型只学"个股相对行业的 alpha"——行业间方差(~22%)不再进目标，
                                             # 根治静态 f_industry_code 的行业贝塔外推（电子滞涨霸榜实证）。
                                             # 行业轮动暴露交给配额层+偏离监控；f_industry_code 保留作行业内交互钥匙。
    # 2026-10-27（t2 审计 B7）：板块感知的行业中性化。默认 false = 逐字节保持
    # 旧行为（(date, industry) 去均值 / 二值化分组）。
    # true 时分组键变为 (date, board, industry)，board = symbol 前缀映射
    # main/star/gem——避免 20cm（科创/创业）与 10cm（主板）混在同一行业均值里，
    # 使主板样本的标签被 20cm 股票的行业均值污染。仅在 label_industry_neutral
    # 为 true 时生效（否则没有行业组可加 board）。
    label_board_neutral: bool = False
    drop_features: list[str] = []    # P（2026-08-24 行业编码实验）：训练前剔除的
                                     # 特征列（如 f_industry_code——静态行业身份
                                     # 17% gain 不可外推，对照实验验证）。推理侧
                                     # predict 按模型 cols 容错，无需配套改动。
    label_threshold: float = 0.03
    fit_labels: Literal["continuous", "binary_median"] = "continuous"
    # M6b（2026-08-22）：拟合标签形态。continuous=回归（现行）；
    # binary_median=按当日截面中位数二分类拟合、概率打分——极端收益不再
    # 主导损失，ICIR 更稳。早停/注册指标仍以连续收益逐日 IC 同定义计算。
    # 仅支持 engine=lightgbm；与 use_ranker 互斥。
    train_years: int = 5
    train_min_bars: int = 1200        # 训练限定完整行情股（全历史>=1200 根；
                                      # 1500 超数据上限 1233 恒空=静默全量回退）
    retrain_weekly: bool = True
    use_ranker: bool = True
    ic_retrain_threshold: float = 0.02
    min_bars: int = 100
    history_min_bars: int = 800             # 长历史门槛（RL 池/回放/评估统一）
    feature_workers: int = 0                # 特征并行进程数（0=串行；远程大内存启用）
    # 2026-10-27（t2 审计/config 组：特征层关键列覆盖率门）：训练前对"关键特征列"
    # 的最低非空覆盖率要求；低于该值 → 记 ERROR，critical_coverage_fatal=true 时
    # 抛 CycleFatal（默认 false 保持旧行为：只告警不中断）。
    min_critical_coverage: float = 0.5
    critical_coverage_fatal: bool = False
    # 2026-10-28：日频特征缓存开关（默认**关闭**——16GB 生产机空闲仅 3.4GB，
    # 缓存按稳定宇宙(3,194)冷跑比旧路径(2,261)多 41% 内存，实测冷跑被系统终止；
    # 打开后同日第 2~4 周期特征阶段 <1.5s。需先在服务器完成分块/内存上限验证）
    live_feature_cache: bool = False
    # P（2026-10-22 审计 E P0-1）：估值/行业 PB 分位的取数窗口（年）。旧实现
    # 无窗口一次拉 656 万行 ≈2GB，是 9-30 停摆的真因；3 年与全历史的
    # f_ind_pb_pct 实测 max|diff|=0.0（语义无损），内存降 16.9×
    valuation_window_years: int = 3
    # P（2026-10-22 审计 B P1-9）：行业中性标签的组内最小样本数。组内不足时
    # 回退该日中位数（否则去均值后恒为 0，二值化恒 False → 小行业全负例）
    label_min_group: int = 5
    # P（2026-10-22 审计 C）：牛熊分桶模型默认关闭。实测 bear 桶 IC 只建立在
    # 13 个交易日、bull 桶 37 天（bull ICIR=2.24 不可信），且三件套共用混池
    # 树数 361 而各自终端早停是 564/188/233（bull 部署复杂度 = 自身最优 1.92 倍）。
    # 关闭后只训全量单模型，推理走 regime=None 回退（stages/ml.py 已有该路径）。
    regime_models: bool = False
    lgb_params: LgbParams = Field(default_factory=LgbParams)
    cv_folds: int = 4
    # 2026-10-25：新增 "fixed"。实测根因：早停的 best_iteration 是"验证集逐日 IC
    # 曲线的 argmax"，在 ~500 只的小验证集上该位置基本由噪声决定（科创轨两折
    # [66, 6] → 中位数 36 棵 = 严重欠拟合，十分位单调性 -0.103；主轨 [630, 45] →
    # 338 棵）。容量是超参数，应在验证集上**标定后锁死**，不能让噪声每次重新决定。
    # 标定结论（2026-10-25，85 缓存特征，验证集 IC）：
    #   main: 100→0.1194 / 200→0.1205(最优) / 300→0.1196 / 500→0.1191
    #   star: 100→0.0919(最优) / 200→0.0895 / 300→0.0866 / 500→0.0854
    tree_count_selection: Literal["walk_forward_median", "seed_median_terminal",
                                  "terminal", "fixed"] = "walk_forward_median"
    fixed_n_estimators: int = 0      # >0 且 selection="fixed" 时用它作为回灌树数
    # 2026-10-27 04:00（Codex 指令 D1）：**MlConfig 原先没有顶层 seed 字段**，
    # 于是 YAML 里的 `ml.seed: 43` 会被当成"未知配置项（已忽略）"丢弃，
    # 只剩嵌套 `ml.lgb_params.seed: 42` 生效。
    # 现在声明为**显式可空**字段：None = 不覆盖（用 lgb_params.seed）；
    # 给定值 = 覆盖（train.py 里已实现优先级）。
    # 注意：`server_grid --set` 是在 load_config **之后**注入 dict，
    # 那条路径本来就有效 —— 两条路径不应混为一谈。
    seed: int | None = None          # 顶层 base seed（覆盖 lgb_params.seed）

    n_seeds: int = 3                 # 多 seed bagging 集成数（1 = 单模型）
    sample_decay_halflife_days: int = 365  # 样本时间衰减半衰期（0 = 不衰减）
    refit_full: bool = True          # M1：验证集选定树数后在 train+valid 全窗口
                                     # 回灌重训最终模型（否则注册 80% 选择模型，
                                     # 最新一年数据从未参与训练）
    auto_ensemble_k: int = 3         # M2：实盘推理取最近 K 个同 regime 模型
                                     # rank-平均（1 = 单模型；平滑重训方差）
    ensemble_weighting: Literal["equal", "ic"] = "equal"
    # M3（2026-08-21）：集成成员加权方式。equal=等权 rank 平均（旧行为）；
    # ic=按各成员近期已实现 OOS 截面 rank IC 正向加权（registry.recent_ic_weights，
    # 负 IC 成员压到 eps 地板保留多样性），历史不足/异常自动回退 equal。
    # 仅 auto_ensemble_k>1 或显式 ml.ensemble 列表时生效。
    monotone_caps: bool = True       # 对市值/价格列启用单调约束
    calibrate_prob: bool = True      # OOS 概率校准（isotonic）
    tune: dict[str, Any] = Field(default_factory=lambda: {"enabled": False, "n_trials": 20})
    engine: Literal["auto", "lightgbm", "xgboost", "xgboost_gpu", "blend"] = "auto"
    # auto=lightgbm；xgboost_gpu=XGBoost GPU 训练；blend=双引擎集成（LGB+XGB，推理取均值）

    @field_validator("label_h")
    @classmethod
    def _h(cls, v: int) -> int:
        if not 1 <= v <= 60:
            raise ValueError("label_h 应在 1~60（交易日）")
        return v

    @field_validator("seed")
    @classmethod
    def _seed_range(cls, v: int | None) -> int | None:
        if v is not None and not (0 <= int(v) <= 10_000_000):
            raise ValueError("ml.seed 应在 0~1e7")
        return v

    @field_validator("n_seeds")
    @classmethod
    def _seeds(cls, v: int) -> int:
        if not 1 <= v <= 10:
            raise ValueError("n_seeds 应在 1~10")
        return v


class LlmConfig(BaseModel):
    enabled: bool = True
    agent_chain_enabled: bool = False   # 5 角色辩论链（2026-08-04 重写默认关：与 ML 负相关噪声否决器）
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    thinking_mode: bool = True
    timeout_s: int = 60
    max_retries: int = 3
    json_mode: bool = True
    tokens_per_cjk_char: float = 0.6
    analysis_top_n: int = 20
    ensure_top_k: int = 5
    deep_dive_top_n: int = 5
    analyze_holdings: bool = True
    agent_concurrency: int = 4
    daily_budget_rmb: float = 20.0    # 每日 LLM 预算（元），超出降级浅层/纯 ML


class RlConfig(BaseModel):
    enabled: bool = True
    train_window_years: int = 2
    max_weight: float = 0.3
    lambda_drawdown: float = 1.0
    lambda_turnover: float = 0.05  # 换手惩罚（与 fee_rate 同量纲，0.3 会把隐性成本放大两个数量级）
    lambda_cvar: float = 0.2       # CVaR 尾部损失惩罚（P1-2.8）
    lambda_tracking: float = 0.0   # 跟踪误差惩罚（0=关闭）
    fee_rate: float = 0.0013
    adjust_threshold: float = 0.05
    seed: int = 42
    train_top_n: int = 20
    train_timesteps: int = 300_000
    oos_min_annual_return: float = 0.0  # OOS 回放评估门槛（5 seed 中位数）：不达标不覆盖旧模型
    n_envs: int = 8                     # 并行环境数（向量化训练）
    n_steps: int = 1024                 # 每环境 rollout 步数
    start_frac: float = 0.5             # 训练环境随机起点比例（评估从 0 确定性回放）


class IndustrySelectionConfig(BaseModel):
    """行业感知选股（名额补位式，T4 2026-10-23）。

    P2-15（2026-10-25 审查）：**默认关闭**。研究侧净 alpha t=1.50 未达采纳线
    （≥2.5），且生产库 0 条"行业补位"理由 = 部署版从未真正走过这条路径。
    能力保留，需显式 `enabled: true` 才生效。
    """

    enabled: bool = False
    max_per_industry: int = 2


class IndustryBetaConfig(BaseModel):
    """行业贝塔闸门（默认关闭）。

    实测方向相反（行业动量弱 → 后续 alpha 反而更高，Spearman -0.408），
    仅锁定开关语义，不锁定收益方向。
    """

    enabled: bool = False
    action: Literal["skip", "downsize"] = "downsize"
    min_rel_momentum: float = -0.05


class SignalsConfig(BaseModel):
    buy_threshold: float = 0.65
    sell_threshold: float = 0.35
    sell_ml_threshold: float = 0.25
    sell_ml_raw_threshold: float = 0.15   # 绝对分守卫（未校准空头输出时失效，用 quantile 替代）
    raw_threshold_quantile: float | None = 0.3  # 持仓风控 raw 守卫改用全市场分布分位（2026-08-04：模型输出漂移自适应）   # 持仓风控绝对分守卫（8-3 双条件）
    position_frac: float = 0.05
    max_frac: float = 0.15
    dynamic_threshold: bool = True      # 动态分位阈值（top_p 分位 → buy）
    buy_top_quantile: float = 0.95      # final_score 高于当日 p95 → 买入候选
    sell_bottom_quantile: float = 0.05
    rl_mode: Literal["veto", "blend", "ignore"] = "veto"  # RL 与信号融合策略
    # ---- P：牛熊 regime 参数表与聚合护栏 ----
    regime: dict[str, dict] = Field(default_factory=dict)  # bull/neutral/bear 覆盖
    news_clamp: float = 0.3             # 新闻分对最终分贡献 clamp（防一票否决）
    sell_buy_cooldown_hours: float = 24  # 卖出→买入冷却
    trend_filter: bool = True           # 买入趋势过滤（close>MA20 且 MA20>MA60）
    momentum_blend_weight: float = 0.3  # 牛市档：模型分与 f_momentum_20_60 rank 平均权重（扫描最优 0.3，0=关）
    bear_empty_gate: bool = False       # bear+宽度<50% 时买入候选全部转 hold（择时硬门，检测通过才开）
    top_k_recommend: int = 5            # 买入候选数（分散化：检测通过后调 40）
    bear_momentum_blend_weight: float = 0.5  # 熊市档：模型主导（2024 熊市模型 IC 0.047 vs 动量 0.005）
    neutral_momentum_blend_weight: float = 0.4  # 中性档：折中
    max_star_frac: float = 0.3          # 科创板候选占比上限
    bear_width_halving: bool = True     # 熊市宽度 <40% 时基础仓位减半
    board_pool_normalize: bool = True   # 板块分池归一化（main/300/688；false=全市场单池）
    weak_extreme_drawdown: float = -0.25  # 弱市极端超跌候选过滤（f_ret_20 < 此值 → 剔除）
    max_buys_low_breadth: int = 3       # 低宽度（<50%）每周期最多买入数——平滑建仓
    # P2-32（2026-10-25 审查）：这两段**生产在用却从未进 schema**——拼错键会静默丢弃，
    # 类型错则盘中崩而非启动报错。现正式声明（嵌套模型同时做类型校验）。
    industry_selection: "IndustrySelectionConfig" = Field(
        default_factory=lambda: IndustrySelectionConfig())
    industry_beta: "IndustryBetaConfig" = Field(
        default_factory=lambda: IndustryBetaConfig())
    max_per_industry_topk: int = 2      # P（2026-08-24 行业分散）：TOP-K buy 每行业
                                        # 硬配额——模型行业编码 17% gain 致 TOP5 全挤
                                        # 同一行业，组合波动被单一行业贝塔主导
    # ---- P（2026-09-10 换仓频率收敛）：与回测引擎 backtest.max_drop/
    # rebalance_every 同源语义。回测两窗口实证：每日换仓 -19.7%，20 交易日
    # +11.3%（唯一两窗口均为正）；中间频率全噪声。实盘原"每日至多一次"仍
    # 允许单日换多只，与 label_h=20 日预测周期结构性错配。
    rebalance_every_days: int = 0       # 持仓替换最小间隔（交易日；0=取 ml.label_h）
    max_drop: int = 0                   # 单次最多替换持仓数（0=不限；对齐 qlib TopkDropout）


class RiskRulesConfig(BaseModel):
    """持仓生命周期规则（纯规则层，不依赖模型）。"""
    enabled: bool = True
    time_stop_days: int = 15        # 持有 N 交易日强制复核
    stop_loss_pct: float = 0.08     # 收盘跌破成本 -8% → 卖出建议
    trailing_stop_pct: float = 0.10 # 峰值回撤 ≥10% → 卖出建议
    ma_stop_period: int = 20        # 收盘跌破 MA20 → 卖出建议
    event_sell_threshold: float = -0.4  # 新闻情绪 ≤ -0.4 → 立即卖出
    trend_filter_loose: bool = False    # 买入趋势过滤放宽（2026-08-26 用户拍板）：
    # 2026-10-26 新增：趋势过滤模式 strict/loose/cliff/off（优先于 trend_filter_loose）。
    # 实证：loose 把 Top-K 净 alpha 从 +1.21% 拉到 -1.19%（t_HAC=-4.22）；cliff +1.74%。
    trend_mode: str | None = None
                                        # true=仅 close>MA20（不要求 MA20>MA60 多头排列）。
                                        # 行业中性模型高分股富含超跌行业内龙头，双条件
                                        # 与其结构性冲突致系统性空仓（093522 TOP5 全拦实证）。
    max_industry_frac: float = 0.25 # 单行业持仓上限（0 = 不限制）
    max_positions: int = 8          # 持仓数上限
    # 高位抛售（进攻型退出，P 2026-08-15；默认关，回测验证后开启）
    sell_high_rsi: bool = False     # RSI(14) 超买抛售（浮盈时）
    sell_high_rsi_threshold: float = 75.0
    sell_high_bias: float = 0.0     # 乖离率 |close/MA20-1| 超阈值抛售（0=关）
    sell_high_mom: bool = False     # 动量衰竭：5日收益<0 且 20日收益>10% 抛售
    circuit_breaker_drawdown: float = 0.10  # 组合峰值回撤 >10% → 减半仓（0=关闭）
    # ---- T1（2026-10-23 波动率归一化）：σ 止损 + 仓位∝1/σ，**默认全关** ----
    # 依据（225 笔历史买入实测）：固定 -8%/-12% ≈ 0.46σ（20 日持有期波动），
    # 89.8% 的持仓止损距离 <1σ、0% 超过 2σ；零漂移下 0.46σ 的噪声触发概率
    # ≈32%，与实测主板止损触发率 29% 吻合；个股年化波动跨度 7.8 倍（17%~134%）。
    # 止损 = k·σ_h，σ_h = σ_daily·√h，σ 由 bars 现算（不依赖 f_volatility_20）。
    # stop_loss_sigma=0 → 走原 stop_loss_pct（行为逐字不变，防止静默改实盘）。
    # T5 生产面板复算（2026-10-23，164/124 笔）：σ_h 中位 main 21% / star 27%，
    # 所以 k=1.5~2.5 的止损线是 31%~68%——几乎永不触发（2σ 实测 0~1 次）；
    # k=1.0 也会弱于固定 8%（−1.0pp，WEAK_WORSE）。**两项均不启用**。
    # 若将来要试 σ 止损，k 应在 0.3~0.6（与固定 8%/12% 同风险量级），不是 1.5~2.5。
    stop_loss_sigma: float = 0.0    # k（0=关；实测 1.5~2.5 基本不触发，保持关）
    stop_sigma_horizon: int = 20    # σ_h 的持有期（交易日；默认对齐 ml.label_h）
    sigma_window_days: int = 60     # σ_daily 估计窗口（交易日）
    # 等风险仓位：position_frac_i = position_risk_target / σ_ann_i，上下限截断。
    # 0=关闭（走 signals.position_frac）。σ 不可用 → 该只用基础仓位（保守）。
    # T5 生产面板（h=20，生产退出语义）：逆波动率 vs 等权 Δ=+0.22pp（main，
    # t=0.48）/ +0.05pp（star，t=0.30），均 SAME——**不启用**。
    position_risk_target: float = 0.0    # 每只年化风险预算（0=关；实测不显著）
    position_sigma_floor_mult: float = 0.5  # 单只仓位下限 = 基础仓位 × 此倍率
    position_sigma_cap_mult: float = 2.0    # 单只仓位上限 = 基础仓位 × 此倍率


class BacktestConfig(BaseModel):
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.00025
    min_commission: float = 5.0
    stamp_tax_rate: float = 0.0005
    transfer_fee_rate: float = 0.00001
    slippage: float = 0.001
    fill_on: Literal["next_open", "same_close"] = "next_open"
    benchmark: str = "000300"        # 基准指数（原 000688 是国城矿业个股——代码撞车，P 修复）
    walk_forward: bool = True   # 回测用当时最新模型（防样本内偏差）
    # P（2026-09-10 换仓频率收敛）：回测侧换仓周期/换手上限的显式配置——
    # 引擎缺省 rebalance_every=0 时取 ml.label_h（20 交易日），与实盘
    # signals.rebalance_every_days 同源语义（单一事实来源）。
    rebalance_every: int = 0    # 每 N 交易日再平衡（0=取 ml.label_h）
    max_drop: int = 0           # 每期最多替换持仓数（0=不限；qlib TopkDropout）
    # 2026-10-27（审计 P0）：引擎把 max_drop 同时用在新开仓上（engine.py 原
    # `_new = _new[:_max_drop]`），而实盘 signals.max_drop 只约束"替换卖出"。
    # 后果：每个调仓日（默认 20 交易日）最多开 2 只新仓，空仓→5 只需 ~60 日，
    # 期间现金闲置 → 所有 replay 回测的仓位/收益被系统性压低。
    # 默认 True 保持历史行为可比；做仓位/集中度实验与 live-parity 时必须设 False。
    cap_new_opens: bool = True
    # 2026-10-27（t2 审计/config 组）：回测-实盘一致性旋钮。
    # live_universe_parity=true 时回测股票池与实盘同源过滤（ST/价格/市值/板块）；
    # legacy_model_buffer=true 时 walk_forward 模型可用性沿用旧"自然日 buffer"
    # 口径（默认 false = 修正后的标签成熟期口径，见 walk_forward）。
    live_universe_parity: bool = False
    legacy_model_buffer: bool = False
    # 2026-10-28（口径缺口 ②）：离线回测 list 信号默认 top-k 等权满仓（~100% 敞口），
    # 而生产是每只 position_frac（K=10×5%≈50%）。true 时按实盘 signals 折算敞口系数，
    # 剩余留现金 —— 回测收益/回撤不再被满仓放大。默认 false 保持历史回测可比。
    apply_live_sizing: bool = False
    # P（2026-10-22 审计 D §5）：绩效口径修复后新增的两个口径旋钮
    warmup_days: int = 0        # 净值曲线热身期剔除天数（0=自动：以首个成交日为界）
    min_annualize_days: int = 60  # 有效交易日少于此值不出年化/夏普（防小样本外推）


class PaperConfig(BaseModel):
    initial_capital: float = 1_000_000.0
    account_name: str = "模拟盘"


class PushConfig(BaseModel):
    mode: Literal["only_on_signal", "always", "summary_only"] = "only_on_signal"
    close_summary_time: str = "15:05"
    max_daily_pushes: int = 5
    min_new_signals_to_push: int = 1
    include_reasons: bool = True
    alert_drop_pct: float = 3.0      # 持仓盘中跌幅 ≥ 此值（%）即时告警
    webhook_url: str = ""           # 可选：钉钉/企业微信/Server酱 webhook（双通道）
    # 2026-10-24：微信通道开关。实测 168 次推送微信失败 140 次（84%）、
    # 邮件成功 133/134（99.3%），故可关闭微信直接走邮件（省一次白等 + 少堆 failed 噪音）。
    weixin_enabled: bool = True     # 默认 true 保持旧行为；生产配置已设为 false

    # 2026-10-25 用户要求"明早必须收到邮件"：only_on_signal 模式下无信号就零推送，
    # 用户无法区分"今天没信号"和"系统挂了"。每日**首个周期**无条件发一封心跳，
    # 含状态/股票池/信号数/模型版本/数据版本——这是运维可观测性，不是营销推送。
    heartbeat_enabled: bool = True

class ScheduleConfig(BaseModel):
    timezone: str = "Asia/Shanghai"
    intraday_interval_minutes: int = 30
    intraday_times: list[str] = []
    daily_update: str = "15:30"
    retrain_check: str = "sun 20:00"
    valuation_backfill: str = "sun 22:30"  # pe_ttm/ps_ttm 百度源每周自动回补
    snapshot_retention_days: int = 5      # 盘中快照保留（最近 N 天全量，更早聚合归档）
    # P（2026-10-22 审计 E P0-2）：周期锁最大持有时长。超过即判僵尸锁并抢占
    # （旧实现只判 PID 存活，生产 cycle.lock=40972 挂了 3 周仍在阻塞新周期）
    cycle_lock_ttl_minutes: int = 45


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "logs/aiq.log"


class ProfileConfig(BaseModel):
    """板块双轨之一（2026-10-22）：配置文件里允许覆盖基础配置的分段。

    只需声明 tracks 的最小信息（boards + label + account）；signals /
    risk_rules / ml / llm / paper / push 段可选，覆盖后由
    `aiq.profiles.profile_cfg` 深合并到基础配置上。
    """
    enabled: bool = True
    label: str = ""
    boards: list[str] = []
    account_name: str = ""
    initial_capital: float | None = None
    signals: dict[str, Any] = {}
    risk_rules: dict[str, Any] = {}
    ml: dict[str, Any] = {}
    llm: dict[str, Any] = {}
    paper: dict[str, Any] = {}
    push: dict[str, Any] = {}

    @field_validator("boards")
    @classmethod
    def _boards(cls, v: list[str]) -> list[str]:
        """代码前缀必须是 3 位数字字符串（6 位代码用前缀匹配）。"""
        out = []
        for b in v:
            b = str(b)
            if len(b) != 3 or not b.isdigit():
                raise ValueError(f"profiles.*.boards 必须是 3 位数字前缀，收到 {b!r}")
            out.append(b)
        return out


class AppConfig(BaseModel):
    """全部配置的类型化视图。"""
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    ml: MlConfig = Field(default_factory=MlConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    rl: RlConfig = Field(default_factory=RlConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    risk_rules: RiskRulesConfig = Field(default_factory=RiskRulesConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    push: PushConfig = Field(default_factory=PushConfig)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    # 板块双轨（2026-10-22）：缺省为空 → 单轨兼容模式，行为与改造前一致
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_abs(self) -> "AppConfig":
        """相对 data_dir 解析为绝对路径（与 load_config 一致）。"""
        import sys
        from pathlib import Path
        if getattr(sys, "frozen", False):
            root = Path(sys.executable).resolve().parent
        else:
            root = Path(__file__).resolve().parent.parent
        d = self.paths.data_dir
        if d and not Path(d).is_absolute():
            self.paths.data_dir = str((root / d).resolve())
        return self


# profile 段允许的元字段 + 可覆盖的子段（与 profiles.profile_cfg 的可覆盖段一致）
_PROFILE_META_KEYS = frozenset({
    "enabled", "label", "boards", "account_name", "initial_capital",
})
_PROFILE_SECTION_MODELS = {
    "signals": "SignalsConfig",
    "risk_rules": "RiskRulesConfig",
    "ml": "MlConfig",
    "llm": "LlmConfig",
    "paper": "PaperConfig",
    "universe": "UniverseConfig",
    "push": "PushConfig",
}


def _warn_profile_unknown(profiles: dict, warnings: list[str], warn_fn) -> None:
    """逐个 profile 检查未知键与各子段的未知键（P2-32）。"""
    import sys as _sys

    _mod = _sys.modules[__name__]
    for _name, _spec in (profiles or {}).items():
        if not isinstance(_spec, dict):
            continue
        for _k in _spec:
            if _k not in _PROFILE_META_KEYS and _k not in _PROFILE_SECTION_MODELS:
                warnings.append(f"未知配置项 profiles.{_name}.{_k}（已忽略）")
        for _sec, _model_name in _PROFILE_SECTION_MODELS.items():
            _d = _spec.get(_sec)
            if not isinstance(_d, dict):
                continue
            _model = getattr(_mod, _model_name, None)
            if _model is not None:
                warn_fn(_model, _d, f"profiles.{_name}.{_sec}.")


def validate_config(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """校验原始 dict 配置，返回 (规范化的 dict, 警告列表)。

    未知 key 只警告（向前兼容）；已知 key 类型/值错误抛 ValueError。
    """
    warnings: list[str] = []

    def _warn_unknown(model: type[BaseModel], data: dict, prefix: str) -> None:
        known = set(model.model_fields)
        for k in data:
            if k not in known:
                warnings.append(f"未知配置项 {prefix}{k}（已忽略）")

    try:
        _warn_unknown(PathsConfig, raw.get("paths", {}), "paths.")
        _warn_unknown(DataConfig, raw.get("data", {}), "data.")
        _warn_unknown(UniverseConfig, raw.get("universe", {}), "universe.")
        _warn_unknown(MlConfig, raw.get("ml", {}), "ml.")
        _warn_unknown(LlmConfig, raw.get("llm", {}), "llm.")
        _warn_unknown(RlConfig, raw.get("rl", {}), "rl.")
        _warn_unknown(SignalsConfig, raw.get("signals", {}), "signals.")
        _warn_unknown(RiskRulesConfig, raw.get("risk_rules", {}), "risk_rules.")
        _warn_unknown(BacktestConfig, raw.get("backtest", {}), "backtest.")
        _warn_unknown(PaperConfig, raw.get("paper", {}), "paper.")
        _warn_unknown(PushConfig, raw.get("push", {}), "push.")
        _warn_unknown(ScheduleConfig, raw.get("schedule", {}), "schedule.")
        _warn_unknown(LoggingConfig, raw.get("logging", {}), "logging.")
        # P2-32（2026-10-25 审查）：**profiles 段此前完全绕过校验**——`_warn_unknown`
        # 只查上面 12 个基础段，而生产实际生效的恰恰是 profiles 里的覆盖
        # （label_industry_neutral / industry_selection / drop_features …）。
        # 拼错一个键会**静默丢弃**，类型错则盘中崩而非启动报错。
        _warn_profile_unknown(raw.get("profiles") or {}, warnings, _warn_unknown)
        cfg = AppConfig(**raw)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"配置校验失败：{e}") from e
    return cfg.model_dump(), warnings
