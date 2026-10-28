"""LightGBM 模型：训练/推理/注册。

推理输入必须来自同一 feature_version；标准化只在训练集 fit。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)

FEATURE_PREFIX = "f_"


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(FEATURE_PREFIX) and c != "f_date"]


# ---------------------------------------------------------------------------
# 覆盖率门槛：按"缺失语义"分三档（P0，2026-10-23 审计 B 修复）
# ---------------------------------------------------------------------------
# 旧实现只有两条判断：前缀 ("f_zt_", "f_lhb_") → 0.05%，f_cu_mom_ → 5%，
# 其余 50%。三处缺陷：
#   ① `f_is_zt` 的名字以 `f_is_` 开头 → 两条低门槛分支都匹配不到 → 走 50%
#      门槛 → 覆盖率 0.06% 的事件列永世不入模（且拿不到 fill=0）；
#   ② `f_cu_mom_*` 的门槛 5% 与"设计上只覆盖有色系"自相矛盾——生产实测
#      主板轨行覆盖 1.87%、科创轨 0.29%（科创只有 1 只有色成分股）→ 恒被剔除，
#      该族自 2026-08-24 上线起从未进入任何模型；
#   ③ 门槛只按前缀字面量判断，新增同类列必然重犯 ①。
# 现改为"显式语义集合 + 每档独立阈值"，并抽成 is_event_col/is_design_sparse_col
# 供 `dropna_cols` 与 `fillers` 共用（fillers 侧原本也要靠前缀判断，同样漏了
# `f_is_zt`）。
#
# 阈值依据（生产实测，2026-10-23，train_df 口径 = 前 80% 减去 purge）：
#   f_lhb_*           主板 0.499% / 科创 0.205%  → 0.05% 门槛下已稳定通过
#   f_is_zt / f_zt_*  主板 0.063% / 科创 0.010%  → 见 dropna_cols 文档（数据史问题）
#   f_cu_mom_*        主板 2.87% / 科创 0.29%    → 门槛必须 ≤0.29%，取 0.1%
_EVENT_COV_MIN = 0.0005          # 事件列：缺失 = 无事件（fill 0）
_DESIGN_SPARSE_COV_MIN = 0.001   # 设计性稀疏：只覆盖特定行业（fill = 训练均值）
_DEFAULT_COV_MIN = 0.5           # 常规列：缺失 = 无观测（fill = 训练均值）

# 事件列前缀（缺失语义 = 该日没有这个事件）
_EVENT_COL_PREFIXES: tuple[str, ...] = ("f_zt_", "f_lhb_")
# 语义同属事件列、但名字不在上面的前缀里——显式列出，避免再靠"碰巧前缀一致"
_EVENT_COLS_EXTRA: frozenset[str] = frozenset({"f_is_zt"})
# 设计性稀疏列前缀（值只在特定行业存在，不是数据缺失）
_DESIGN_SPARSE_PREFIXES: tuple[str, ...] = ("f_cu_mom_",)


def is_event_col(name: str) -> bool:
    """是否"缺失 = 无事件"类特征（低覆盖门槛 + fill 0）。"""
    return name.startswith(_EVENT_COL_PREFIXES) or name in _EVENT_COLS_EXTRA


def is_design_sparse_col(name: str) -> bool:
    """是否"设计上只覆盖部分标的"类特征（低覆盖门槛，fill 用训练均值）。"""
    return name.startswith(_DESIGN_SPARSE_PREFIXES)


def coverage_gate(name: str) -> float:
    """该列进入模型所需的最低非空覆盖率（供 dropna_cols 与测试共用）。"""
    if is_event_col(name):
        return _EVENT_COV_MIN
    if is_design_sparse_col(name):
        return _DESIGN_SPARSE_COV_MIN
    return _DEFAULT_COV_MIN


def dropna_cols(df: pd.DataFrame) -> list[str]:
    """按覆盖率门槛筛选特征列（避免全空列 / 单点哑变量）。

    三档门槛见模块级常量：事件列 0.05%（缺失=无事件）、设计性稀疏 0.1%
    （只覆盖特定行业）、常规 50%。分档语义与 fill 策略必须一致——事件列
    缺失填 0（缩放空间），其它列填训练均值。

    已知数据史限制（不是门槛问题，调门槛解决不了）：`limit_up_pool` 只有
    2026-07-20 起的 47 个交易日，而 `train_df` 是训练窗口**前 80%** 段
    （当前 ≈ 2021-09 ~ 2025-08）→ 涨停族在该段**零行**、覆盖率恒 0。
    因此本次前缀修复只保证"门槛判定正确 + fill 语义正确"，该族要真正入模
    还需涨停池历史回填（数据层，另有人负责）。
    """
    keep = []
    for c in feature_columns(df):
        if df[c].notna().mean() >= coverage_gate(c):
            keep.append(c)
    return keep


def _fill(df: pd.DataFrame, cols: list[str], fillers: dict) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        fv = fillers.get(c)
        if fv is not None:
            out[c] = out[c].fillna(fv)
    return out


@dataclass
class ModelArtifact:
    model_version: str
    path: str
    kind: str = "lgb"
    metrics: dict | None = None


def check_contract(art_cv, cur_cv: str, strict: bool = False) -> str:
    """特征契约版本检查（可单测，2026-10-27）。

    返回 "ok" / "missing" / "mismatch"。mismatch 且 strict=True 时抛异常。

    为什么单独抽出来：审计验收指出"即使发现不一致，也只记日志、继续预测"，
    而日志没有牙齿。抽出后既能被 predict 调用，也能被验收脚本/CI 直接断言。
    """
    if art_cv is None:
        return "missing"
    if not cur_cv:
        return "ok"
    if str(art_cv) != str(cur_cv):
        _msg = (f"特征契约版本不一致：模型={art_cv} 当前={cur_cv} —— "
                f"该模型用旧特征定义训练，新公式改变了输入语义")
        if strict:
            raise RuntimeError(_msg)
        return "mismatch"
    return "ok"


def _contract_ver() -> str:
    """当前特征契约版本（延迟导入，避免环依赖）。"""
    try:
        from aiq.features.pipeline import FEATURE_CONTRACT_VERSION
        return str(FEATURE_CONTRACT_VERSION)
    except Exception:  # noqa: BLE001
        return ""


def _sanitize_scaler(scaler, cols: list[str]) -> list[str]:
    """把缩放器里**无效**（非有限或零方差）的列置为 identity。

    2026-10-26（Codex 特征审计：稀疏列 partial_fit 失效）：
    sklearn 的 StandardScaler 对全 NaN 列会产出 mean_=nan、var_=nan；对零方差列
    则 scale_=0。之后 transform 恒 NaN（或除零），事件列填 0 后变成常数，
    树分裂 gain 恒 0 —— 在役 artifact 实测 f_lhb_net / f_lhb_buy 两列
    mean=nan、var=nan、gain=0，等于从未参与模型。

    返回被修正的列名列表（空表示全都有效）。
    """
    import numpy as _np
    _m = _np.asarray(scaler.mean_, dtype="float64").copy()
    _v = _np.asarray(scaler.var_, dtype="float64").copy()
    _bad = (~_np.isfinite(_m)) | (~_np.isfinite(_v)) | (_v <= 0)
    if not _bad.any():
        return []
    _names = [cols[i] for i in _np.flatnonzero(_bad) if i < len(cols)]
    _m[_bad] = 0.0
    _v[_bad] = 1.0
    scaler.mean_ = _m
    scaler.var_ = _v
    scaler.scale_ = _np.sqrt(_v)
    return _names


def _time_decay_weights(df: pd.DataFrame, halflife_days: int) -> np.ndarray | None:
    """样本时间衰减权重：越近的样本权重越高（半衰期 halflife_days）。"""
    if halflife_days <= 0 or "date" not in df.columns:
        return None
    dates = pd.to_datetime(df["date"])
    t_max = dates.max()
    days = (t_max - dates).dt.total_seconds() / 86400.0
    return np.exp(-np.log(2) * days / halflife_days).astype(np.float32)


def _best_iteration(model) -> int | None:
    """读取不同 GBDT 后端的最佳树数，并统一为 1-based。"""
    # LightGBM sklearn API: best_iteration_ 已经是 1-based。
    value = getattr(model, "best_iteration_", None)
    if value is not None:
        try:
            value = int(value)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None
    # XGBoost sklearn API: best_iteration 是 0-based。
    value = getattr(model, "best_iteration", None)
    if value is not None:
        try:
            value = int(value) + 1
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None
    return None


def _daily_ic_series(dates, pred, target, min_group: int = 10) -> list[tuple[str, float]]:
    """逐日截面 spearman IC 序列 [(date, ic), ...]（2026-10-23）。

    为什么要单独暴露"序列"：多组实验（不同标签/损失/早停）只有在**同一个评估
    窗口上逐日配对**才能做检验；只存均值/ICIR 无法做配对 t（不同变体的日 IC
    高度相关，忽略相关性会严重高估差异的显著性）。
    """
    df = pd.DataFrame({
        "date": np.asarray(dates),
        "pred": np.asarray(pred, dtype=float),
        "tgt": pd.to_numeric(pd.Series(np.asarray(target)), errors="coerce").to_numpy(),
    }).dropna()
    if df.empty:
        return []
    out: list[tuple[str, float]] = []
    for d, g in df.groupby("date"):
        if len(g) < min_group:
            continue
        ic, _ = spearmanr(g["pred"], g["tgt"])
        if not np.isnan(ic):
            out.append((str(d), float(ic)))
    return out


def _daily_ic_stats(dates, pred, target, min_group: int = 10):
    """逐日截面 spearman 均值 / ICIR / IC 天数（注册指标与诚实样本外共用口径）。

    返回 (ic_mean, icir, n_days)；无任何日满足 min_group 时返回 (None, None, 0)。
    与早停 feval（_daily_ic_score）同定义：都是"逐日截面 rank IC 的均值"，
    避免混池 spearman 与逐日均值系统性分化（M5b 实证）。
    """
    series = _daily_ic_series(dates, pred, target, min_group)
    if not series:
        return None, None, 0
    ics = [v for _, v in series]
    ic_mean = float(np.mean(ics))
    std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    icir = ic_mean / std if std > 1e-12 else 0.0
    return ic_mean, icir, len(ics)


def _monotone_constraints(cols: list[str], caps: bool, monotone_cols: list[str] | None) -> dict | None:
    """单调约束：monotone_cols 中每列方向（1 递增 / -1 递减）；caps=True 时
    对市值列施加 -1（A 股实证小市值效应，可配置关闭）。"""
    mc: dict[str, int] = {}
    for c in (monotone_cols or []):
        if c in cols:
            mc[c] = -1 if c.startswith("f_market_cap") else 1
    if caps:
        for c in cols:
            if c.startswith("f_market_cap") and c not in mc:
                mc[c] = -1
    return mc or None


def _gpu_available() -> bool:
    """XGBoost GPU 是否可用（wheel 带 CUDA 编译即可，device=cuda 运行时再兜底）。"""
    try:
        import xgboost as _xgb
        return bool(_xgb.build_info().get("USE_CUDA", False))
    except Exception:  # noqa: BLE001
        return False


def _xgb_params_from_lgb(params: dict, cols: list[str]) -> dict:
    """LightGBM 参数 → XGBoost 参数映射（引擎切换/集成的桥梁）。

    num_leaves→max_depth（log2 近似）、min_child_samples→min_child_weight、
    feature_fraction→colsample_bytree、bagging→subsample；device 由调用方注入。
    """
    nl = int(params.get("num_leaves", 31))
    p = {
        "n_estimators": int(params.get("n_estimators", 1000)),
        "learning_rate": float(params.get("learning_rate", 0.05)),
        "max_depth": max(3, int(round(np.log2(nl)))),
        "min_child_weight": float(params.get("min_child_samples", 20)),
        "colsample_bytree": float(params.get("feature_fraction", 0.8)),
        "subsample": float(params.get("bagging_fraction", 0.8)),
        "reg_alpha": float(params.get("lambda_l1", 0.1)),
        "reg_lambda": float(params.get("lambda_l2", 0.1)),
        "tree_method": "hist",
        "verbosity": 0,
    }
    if params.get("bagging_freq", 1) and p["subsample"] < 1:
        p["subsample_freq"] = 1
    return p


def _make_xgb_model(use_ranker: bool, xgb_params: dict, seed: int):
    """构建 XGBoost 模型（sklearn API；GPU 时 device='cuda'）。"""
    import xgboost as xgb
    if use_ranker:
        return xgb.XGBRanker(objective="rank:ndcg", seed=seed, **xgb_params)
    return xgb.XGBRegressor(objective="reg:squarederror", seed=seed, **xgb_params)


def _matching_label_auc(yv, pv):
    """同源二值标签的 AUC，**同时屏蔽标签与预测分的 NaN**。

    `roc_auc_score` 的 y_true 与 y_score 只要有一个含 NaN 就抛
    `ValueError: Input contains NaN`。2026-10-23 两次踩到：
      ① 只屏蔽标签 → 预测分 NaN 仍会崩（实测 main/rank_cont 整条训练失败）；
      ② 回归/秩目标根本不产出 auc_fit → 质量门误用异构指标 auc_y_buy。
    返回 None 表示"不可判定"（样本太少/单类/长度不匹配）——调用方应**跳过
    这道门**，而不是拿别的指标顶替。
    """
    try:
        _y = np.asarray(yv, dtype=float)
        _p = np.asarray(pv, dtype=float)
    except Exception:  # noqa: BLE001
        return None
    if _y.size == 0 or _y.size != _p.size:
        return None
    _m = np.isfinite(_y) & np.isfinite(_p)
    if int(_m.sum()) <= 10:
        return None
    if len(np.unique(_y[_m])) <= 1:
        return None
    try:
        return float(roc_auc_score(_y[_m], _p[_m]))
    except Exception:  # noqa: BLE001
        return None


def train(train_df: pd.DataFrame, valid_df: pd.DataFrame,
          params: dict, model_version: str, model_dir: Path,
          target_col: str = "ret_fwd_excess", label_col: str = "y_buy",
          use_ranker: bool = False,
          fit_labels: str = "continuous",
          groups_train: list[int] | None = None,
          groups_valid: list[int] | None = None,
          rank_group_cols: list[str] | None = None,
          save_artifact: bool = True,
          categorical_feature: list[str] | None = None,
          rank_target_col: str | None = None,
          n_seeds: int = 1,
          sample_halflife_days: int = 0,
          calibrate: bool = False,
          monotone_cols: list[str] | None = None,
          monotone_caps: bool = False,
          engine: str = "auto",
          industry_map: dict[str, str] | None = None,
          test_df: pd.DataFrame | None = None,
          median_group_min_size: int = 5,
          label_h: int | None = None,
          label_industry_neutral: bool | None = None,
          label_board_neutral: bool = False,
          feature_exclude: list[str] | None = None) -> ModelArtifact:
    """训练 LGBM（回归或排序目标）预测前向收益，输出模型文件并注册元信息。

    use_ranker=True 时用 LGBMRanker（LambdaRank），groups 为按 (日期[,板块]) 排序的组大小，
    直接优化"候选池排序"这一目标。

    target_col 默认 ret_fwd_excess（超额收益，剥离市场 beta）；排序目标同样用
    超额收益的组内百分位，与"横截面选股"目标一致。
    rank_group_cols: 组内排名用的列（默认 ["date"]；传 ["date","board"] 实现板块内排名）。
    n_seeds: 多 seed bagging 集成数（P1）：训练 n_seeds 个模型，推理取均值，
      降低单模型输出方差；>1 时额外保存 lgb_<ver>_seed<i>.joblib。
    sample_halflife_days: 样本时间衰减半衰期（P1）：>0 时近期样本权重更高。
    calibrate: OOS 概率校准（P1，isotonic）：把排序/回归分数映射为"买入正收益
      概率"，使阈值语义可解释；校准器随 artifact 保存。
    monotone_cols/monotone_caps: 单调约束（见 _monotone_constraints）。
    test_df: **held-out 测试段**（P0-2，2026-10-22）。与 valid_df 严格互斥：
      valid 只做早停/树数选择/校准器拟合（"选择集"），test 不参与任何训练、早停、
      校准——只在训练结束后预测一次并写 ic_test/icir_test/test_days 到 metrics。
      缺省 None 时行为与旧版一致（无诚实样本外指标，metrics 标记 eval_protocol）。
    median_group_min_size: binary_median 二值化的组内最小样本数，见 labels.binary_median_label。
    label_h / label_industry_neutral: 标签定义参数（注册 metrics 用，DB 层可追溯
      08-26 标签口径切换）——本函数不据此改变训练行为，只记录。
    label_board_neutral: 2026-10-27（t2 审计 B7）：板块感知行业中性化。true 时
      二值化分组键变为 (date, board, industry)（真行为改变，默认 false 保持旧口径）；
      仅在 label_industry_neutral=True 时生效（否则无行业组可加 board）。
    """
    if target_col not in train_df.columns:
        raise ValueError(f"训练目标列 {target_col} 不存在（需 make_labels 生成）")
    rank_group_cols = rank_group_cols or ["date"]
    # 统一按 (日期[,板块]) 排序：X 行序必须与 groups（按相同键分组的组大小）一致，
    # 否则 LambdaRank 分组错位（audit HIGH bug：features 按 symbol 循环生成，
    # 而 groups 按 date 排序，行序不一致导致分组错误）
    sort_keys = [c for c in rank_group_cols if c in train_df.columns]
    # P（2026-08-12 训练 OOM 修复）：defrag 在 sort 之前——碎片化帧（make_labels
    # 逐列 insert）的 sort_values 本身触发 _consolidate_inplace（实测 69 万×186
    # 的 492MB vstack 失败）。copy 一次性整理列块，sort/astype 不再反复
    # consolidate；cat 列 category dtype 经 copy 保留。
    train_df = train_df.copy()
    valid_df = valid_df.copy()
    # 统一按 (日期[,板块]) 排序：X 行序必须与 groups（按相同键分组的组大小）一致，
    # 否则 LambdaRank 分组错位（audit HIGH bug：features 按 symbol 循环生成，
    # 而 groups 按 date 排序，行序不一致导致分组错误）
    train_df = train_df.sort_values(sort_keys).reset_index(drop=True)
    valid_df = valid_df.sort_values(sort_keys).reset_index(drop=True)
    # P0-2（2026-10-22）：held-out test 段——与 valid 同样排序以保证行序一致，
    # 但不进任何训练/早停/校准路径（只用于最后的诚实样本外指标）
    if test_df is not None:
        test_df = test_df.copy().sort_values(sort_keys).reset_index(drop=True)
    cols = dropna_cols(train_df)
    # 2026-10-28（020803 事故配套）：有些列必须留在**样本表**里供标签分组
    # （f_industry_code 是行业中性化 / binary_median 的分组键），但不能当特征
    # 喂给模型。这类列通过 feature_exclude 从特征列里剔除；样本表保留，
    # 因此二值化分组、neutalization 都不受影响，模型 cols 里也不含它。
    if feature_exclude:
        _excl = {str(c) for c in feature_exclude}
        _cols_before = set(cols)
        cols = [c for c in cols if c not in _excl]
        _hit = sorted(_cols_before & _excl)
        if _hit:
            logger.info("feature_exclude 生效：%s 保留在样本表（供标签分组），"
                        "但不作为模型特征", ",".join(_hit))
    # P：入口强制 float32——上游任一列升成 float64 时，sklearn 会把整表升为
    # float64（420 万行 × 90 列 = 2.8GB 一次分配），大表直接 OOM（8-3 重训事故）
    train_x = train_df[cols].astype("float32")
    valid_x = valid_df[cols].astype("float32")
    # held-out test 特征：与 train/valid 同列集、同缩放（scaler 只在 train 上 fit）
    test_x = None
    if test_df is not None:
        test_x = test_df.reindex(columns=cols).astype("float32")

    # 2026-10-26 复核（第一性原理评估第 3 条）：**事件列的缺失填充必须在缩放之前**。
    #
    # 旧顺序：先 StandardScaler（均值/方差只来自**有事件**的样本）→ 再把 NaN 填 0
    # （缩放空间）。缩放空间的 0 等于"有事件样本的均值"，于是"完全没有龙虎榜记录"
    # 的股票被赋成"平均有事件股"的取值 —— 缺失语义被反转成"平均事件"。
    # 现役模型含 f_lhb_net / f_lhb_buy 两列，正是这条路径。
    #
    # 正确语义：无事件 = **原始空间**的 0（净买入 0 元）。缩放前填 0 后，缩放完成时
    # 它自然落到 (0-mean)/std，与"均值"区分开。
    _event_cols = [c for c in (c for c in cols if c != "f_industry_code")
                   if is_event_col(c)]
    if _event_cols:
        _n_ev = 0
        for _df in (train_x, valid_x, test_x):
            if _df is None:
                continue
            _n_ev += int(_df[_event_cols].isna().sum().sum())
            _df[_event_cols] = _df[_event_cols].fillna(0.0)
        if _n_ev:
            logger.info("事件列缩放前填 0（无事件语义）：%d 列 / %d 个缺失单元：%s",
                        len(_event_cols), _n_ev, ",".join(_event_cols[:6]))
    # 缩放器只在训练集 fit（防泄漏）
    # P（2026-08-04 三路审计 H3）：类别列 f_industry_code 不进 scaler——中心化
    # 产生负值，LGB categorical 收到负值转 NaN（训练日志反复出现
    # "Met negative value in categorical features"），行业特征被静默丢弃。
    scaler_cols = [c for c in cols if c != "f_industry_code"]
    # P（2026-08-07 性能）：分块 partial_fit——StandardScaler.fit 内部把全矩阵
    # 转 float64 副本（4.6M×89 = 3GB），本机 16GB 训练 OOM 的直接崩溃点
    # （两次重训均死在 sklearn _incremental_mean_and_var）。分块后单块峰值
    # ~0.7GB，统计结果与整表 fit 一致（incremental Welford 累积）。
    scaler = StandardScaler()
    _CHUNK = 1_000_000
    _sc = train_x[scaler_cols]
    for _i in range(0, len(_sc), _CHUNK):
        scaler.partial_fit(_sc.iloc[_i:_i + _CHUNK])
    # 2026-10-26 修复（Codex 特征审计：稀疏列 partial_fit 失效）：
    # sklearn 的 StandardScaler 对**全 NaN 列**会产出 mean_=nan、var_=nan
    # （对零方差列则 scale_=0）。之后 transform 恒 NaN → 事件列填 0 后变常数
    # → 树分裂 gain 恒 0。在役 artifact 实测 f_lhb_net / f_lhb_buy 两列
    # mean=nan、var=nan、gain=0 —— 等于该特征从未参与模型。
    # 修法：把无效列（非有限或零方差）置为 identity（mean=0, scale=1），
    # 使"原始空间填 0"的事件列变成有意义的常数基准，而不是 NaN 传染源。
    _bad_names = _sanitize_scaler(scaler, scaler_cols)
    if _bad_names:
        logger.warning("缩放器 %d/%d 列无效（全 NaN 或零方差），已置 identity：%s",
                       len(_bad_names), len(scaler_cols),
                       ",".join(_bad_names[:8])
                       + ("..." if len(_bad_names) > 8 else ""))
    train_x[scaler_cols] = scaler.transform(_sc)
    valid_x[scaler_cols] = scaler.transform(valid_x[scaler_cols])
    if test_x is not None:
        test_x[scaler_cols] = scaler.transform(test_x[scaler_cols])
    # P（2026-08-09 参照 qlib robust_zscore）：zscore 后 clip ±3——污染/除权
    # 残留在特征里仍产生 ±30000% 极端值，GBDT 分裂被极端值主导（早停 1-4 棵的
    # 特征侧根因之一）。qlib 标准：CSZScoreNorm/ZScoreNorm 均 clip [-3,3]。
    train_x[scaler_cols] = train_x[scaler_cols].clip(-3.0, 3.0)
    valid_x[scaler_cols] = valid_x[scaler_cols].clip(-3.0, 3.0)
    if test_x is not None:
        test_x[scaler_cols] = test_x[scaler_cols].clip(-3.0, 3.0)
    # 大表内存：float32（特征已 float32，scaler 输出 float64 会翻倍）
    train_x = train_x.astype("float32")
    valid_x = valid_x.astype("float32")
    if test_x is not None:
        test_x = test_x.astype("float32")

    params = dict(params)
    n_estimators = params.pop("n_estimators", 1000)
    early_stop = params.pop("early_stopping_rounds", 100)
    base_seed = int(params.pop("seed", 42))
    # P（2026-08-22 M6b）：组合约束——二分类拟合暂不支持 ranker 与 XGB 引擎
    if fit_labels != "continuous" and use_ranker:
        raise ValueError("fit_labels=binary_median 暂不支持与 use_ranker 组合")
    if fit_labels == "binary_median":
        if engine in ("xgboost_gpu",):
            raise ValueError("binary_median 暂不支持 xgboost_gpu")
        engine = "lightgbm"   # 二分类走 LGBMClassifier 路径（auto 亦强制收敛）

    import lightgbm as lgb
    if use_ranker:
        if not groups_train or not groups_valid:
            raise ValueError("排序目标需要提供 groups_train/groups_valid（按日期分组）")
        # LambdaRank 需要整数相关度标签：组内（按日/板块）超额收益百分位 → 0-4 级
        rank_col = rank_target_col or target_col   # P1-8：可改用风险调整收益
        def _grades(df: pd.DataFrame) -> pd.Series:
            pct = df.groupby(sort_keys)[rank_col].rank(pct=True)
            # 风险调整收益可能含 NaN（波动率缺失）→ 组内无分位时给中性 0.5，
            # 否则 (NaN*5).astype(int) 抛 IntCastingNaNError
            return (pct.fillna(0.5) * 5).astype(int).clip(0, 4).reset_index(drop=True)
        y_train = _grades(train_df)
        y_valid = _grades(valid_df)
    else:
        # P（2026-08-09 参照 qlib CSZScoreNorm）：回归目标 winsorize ±3σ
        # （用训练集统计——除权/污染极端标签不扭曲回归损失）
        y_train = train_df[target_col].astype(float).to_numpy()
        y_valid = valid_df[target_col].astype(float).to_numpy()
        _mu = float(np.nanmean(y_train))
        _sd = float(np.nanstd(y_train)) or 1.0
        y_train = np.clip(y_train, _mu - 3 * _sd, _mu + 3 * _sd)
        y_valid = np.clip(y_valid, _mu - 3 * _sd, _mu + 3 * _sd)
    # P（2026-08-22 M6b）：二分类拟合标签——按截面中位数生成 0/1。
    # 极端收益不再主导训练损失（全量实验实证 binary 逐日IC +27%）；早停 feval
    # 与注册指标 ic_valid 仍以连续收益逐日 IC 计算（eval_y 传连续值，同定义）。
    #
    # P0-1（2026-10-22 修复，本次最高优先）：分组键**不能只有 date**。
    # 旧实现 `groupby("date")[target_col].transform("median")` 在 target_col 已按
    # (date, industry) 去均值（ret_fwd_ind_neutral）时，使阈值变成全市场单日标量，
    # 而全市场阈值均值实测 -0.00313（负）；n=1 行业残差恒为 0 → 0 恒大于负阈值 →
    # 该行业 100% 正例。正例率随行业规模单调崩塌 97.6%→48.0%，等价于把"行业规模"
    # 这一个风格因子直接写进标签（审计 P0-1，AUC 0.5352 的行业先验）。
    # 修法：①分组键 ["date", "f_industry_code"]（列存在时）——行业内正例率 ≤50%、
    # 行业先验 AUC≡0.5；②组内样本 < median_group_min_size（5）时回退当日全市场中位
    # 数——否则 n=1 时 median==自身值、严格 `>` 恒 False，该行业样本全负例（负例
    # 偏置同样有害）；③train/valid（以及 test 报告）调用同一函数 = 同一套分组口径。
    # 实现见 aiq/ml/labels.py::binary_median_label（向量化 transform，非逐组循环）。
    median_group_meta = None
    if fit_labels == "binary_median":
        from aiq.ml.labels import binary_median_label
        # P0（2026-10-23）：二值化的分组键必须**跟随标签口径**。
        # 旧实现恒按 ["date","f_industry_code"] 分组（只要该列存在），于是当目标
        # 是**市场中性**的 ret_fwd_excess 时，阈值变成"该股所在行业的中位数"——
        # 等于在二值化这一步又把标签拉回行业相对，市场中性实验被静默抵消。
        # 现在：行业中性标签 → (日,行业) 分组；市场中性标签 → 只按日分组。
        _ind_col = ("f_industry_code" if label_industry_neutral
                    else "__no_industry_group__")
        # B7（2026-10-27）：板块感知分组只在行业中性标签下有意义——目标已按
        # (date,industry) 去均值时才需要再把 board 拆开；否则 (date) 分组没有行业
        # 组可加 board。
        _board_neutral = bool(label_board_neutral and label_industry_neutral)
        y_train, _thr_tr, median_group_meta = binary_median_label(
            train_df, target_col, industry_col=_ind_col,
            min_group_size=median_group_min_size,
            board_neutral=_board_neutral)
        y_valid_cont_for_feval = y_valid.copy()   # 连续版仅供早停/评估
        y_valid, _thr_va, _meta_va = binary_median_label(
            valid_df, target_col, industry_col=_ind_col,
            min_group_size=median_group_min_size,
            board_neutral=_board_neutral)
        median_group_meta = {**median_group_meta,
                             "valid_fallback_share": _meta_va["fallback_share"]}

    # 事件类列缺失=无事件：fill 0（缩放空间）；与 dropna_cols 的 _EVENT_COV_MIN
    # 配套。判断走 is_event_col()——旧实现直接写前缀元组，漏了 f_is_zt（P0，
    # 2026-10-23 审计 B），导致它即使入模也会被填成"涨停"对应的缩放值。
    fillers = {}
    for c in cols:
        if train_x[c].isna().any():
            if is_event_col(c):
                fillers[c] = 0.0
            else:
                fillers[c] = float(train_x[c].mean())
    train_x = _fill(train_x, cols, fillers)
    valid_x = _fill(valid_x, cols, fillers)
    if test_x is not None:
        test_x = _fill(test_x, cols, fillers)

    # P（2026-08-07 融合重写）：类别列不再用 categorical_feature 列名/索引参数——
    # lightgbm 4.7 sklearn API 传列名被静默忽略（实证 booster.categorical_feature=None）
    # → f_industry_code 整数值编码被当数值列学（行业名排序伪信号，新模型 13.3% 第一
    # 重要性、OOS 失效的根因）。改用 category dtype + 显式 categories（训练全集编码），
    # LGB 自动识别；推理侧同口径 cast（见 predict），codes 恒与训练一致。
    cat_cols_ = [c for c in (categorical_feature or []) if c in cols]
    cat_categories: dict[str, list] = {}
    if cat_cols_:
        for _c in cat_cols_:
            if _c == "f_industry_code" and industry_map:
                # P（2026-08-08）：类别全集 = 行业映射全集编码（0..n 含 unknown）
                # ——不是训练样本唯一值！推理侧用固化 map 重算编码（见 predict），
                # 值域覆盖训练窗口未出现的行业（新上市行业）；若 categories 只取
                # 训练样本唯一值，推理出现训练未见类别 → LGB 报
                # 'categorical_feature do not match'（140553 实证）。
                _uniq = list(range(len(set(industry_map.values())) + 1))
            else:
                _uniq = sorted(set(train_x[_c].dropna().astype(int).tolist()))
            if _uniq:
                cat_categories[_c] = _uniq

    fit_extra = {}
    # P1 单调约束
    mc = _monotone_constraints(cols, monotone_caps, monotone_cols)
    if mc:
        fit_extra["monotone_constraints"] = mc
    # P1 样本时间衰减
    sw = _time_decay_weights(train_df, sample_halflife_days)
    if sw is not None:
        fit_extra["sample_weight"] = sw

    # P1 多 seed bagging：每个 seed 独立训练，输出文件 lgb_<ver>_seed<i>.joblib
    n_seeds = max(1, int(n_seeds))
    # ---- 引擎选择（GPU 路径，P：lightgbm / xgboost_gpu / blend 双引擎集成）----
    use_xgb = engine in ("xgboost", "xgboost_gpu", "blend")
    xgb_device = "cuda" if (engine == "xgboost_gpu" or engine == "blend" and _gpu_available()) else "cpu"
    if use_xgb:
        import xgboost as _xgb
        logger.info("ML 引擎: XGBoost (device=%s, ranker=%s)", xgb_device, use_ranker)

    def _fit_one(p: dict, seed: int, force_lgb: bool = False):
        """训练单个模型（lgb 或 xgb），返回 (model, pred_valid, pred_test)。

        pred_test 仅在传入 held-out test_df 时非 None（P0-2：test 只在这一步被
        "看一次"用于预测，从不参与 fit/早停/校准）。

        force_lgb=True 时强制走 LightGBM 分支（blend 模式主循环用）：
        blend 应集成 LGB+XGB 两个异质引擎，此前 use_xgb 对 blend 也为真，
        主循环与集成分支各训了一组 XGB，实际是 XGB+XGB（无多样性、耗时双倍）。
        """
        p = dict(p)
        p["seed"] = seed
        if use_xgb and not force_lgb:
            xp = _xgb_params_from_lgb(p, cols)
            if xgb_device == "cuda":
                xp["device"] = "cuda"
            # P（2026-08-07）：xgboost 3.x 移除 fit() 的 early_stopping_rounds/
            # callbacks 参数（此前每折报 TypeError → blend 永远回退纯 LGB，
            # 双引擎失效）；早停只能走构造函数（XGBModel.__init__ 保留该参数）
            xp["early_stopping_rounds"] = early_stop
            model = _make_xgb_model(use_ranker, xp, seed)
            # P（审计 M1/M3）：XGB 补早停——旧实现 1000 棵全量训练（过拟合），
            # 且早停用 NDCG@1（弱区分下噪声度量）；改为 rank IC 选模
            if use_ranker:
                model.fit(train_x, y_train, group=groups_train,
                          eval_set=[(valid_x, y_valid)], eval_group=[groups_valid],
                          verbose=False)
            else:
                model.fit(train_x, y_train,
                          eval_set=[(valid_x, y_valid)], verbose=False)
            return (model, model.predict(valid_x),
                    model.predict(test_x) if test_x is not None else None)
        # LightGBM（类别列 category dtype；XGB 分支在上方用 float train_x 不变）
        tl, vl = train_x, valid_x
        if cat_cols_:
            tl = train_x.copy()
            vl = valid_x.copy()
            for _c in cat_cols_:
                _cats = cat_categories.get(_c)
                if _cats:
                    tl[_c] = tl[_c].astype(pd.CategoricalDtype(categories=_cats))
                    vl[_c] = vl[_c].astype(pd.CategoricalDtype(categories=_cats))
        # test 特征同样 cast（原地，test_x 是本函数私有副本）；不参与 fit
        tt = test_x
        if tt is not None and cat_cols_:
            for _c in cat_cols_:
                _cats = cat_categories.get(_c)
                if _cats:
                    tt[_c] = tt[_c].astype(pd.CategoricalDtype(categories=_cats))
        # 早停必须只看选股目标 rank_ic。若不显式关闭 LightGBM 默认 metric，
        # LGBMClassifier 会同时评估 binary_logloss；4.x 默认
        # first_metric_only=False，任一指标停滞都会触发早停，best_iteration
        # 也可能来自 logloss 而不是 rank_ic。
        lgb_params = dict(p)
        lgb_params["metric"] = "None"
        if use_ranker:
            model = lgb.LGBMRanker(
                n_estimators=n_estimators, objective="lambdarank", verbose=-1,
                label_gain=list(range(5)), **lgb_params)
        elif fit_labels == "binary_median":
            # P（2026-08-22 M6b）：二分类目标——LGBMClassifier 概率打分
            model = lgb.LGBMClassifier(
                n_estimators=n_estimators, objective="binary", verbose=-1,
                **lgb_params)
        else:
            model = lgb.LGBMRegressor(
                n_estimators=n_estimators, objective="regression", verbose=-1,
                **lgb_params)
        # P（审计 M1）：早停/选模指标改截面 rank IC——NDCG@1 在按
        # (date,board) 分组、组内 ~1700 只的弱区分下只关心"当日第一名是否
        # 排对"，纯噪声度量（193622 best_iteration=4 实证）；IC 与优化
        # 目标同向且可解释。sklearn 包装器 eval_metric callable 签名
        # (y_true, y_pred)。
        # P（2026-08-22 树数根因修复 M5b）：旧实现用**混池** spearman（全部验
        # 证日拍平一起算秩）做早停——探针实证（子样本 600 轮全轨迹）：混池 IC
        # 第 ~75 轮即见顶后阴跌，而逐日 IC 均值持续上行至 ~500 轮（+0.1216 vs
        # +0.1025）。两者错位导致早停把树数系统性掐死在早期（生产实证 best_
        # iteration 5~22，用户质疑"树太少不正常"成立）。改为**逐日 spearman 均
        # 值**——与注册指标 ic_valid 同定义，早停真正优化选股目标。
        _va_dates = valid_df["date"].astype(str).to_numpy()

        def _ic_feval(y_true, y_pred):
            return "rank_ic", _daily_ic_score(
                y_true, y_pred, _va_dates, min_group=30), True
        callbacks = [lgb.log_evaluation(period=200)]
        if early_stop is not None and int(early_stop) > 0:
            # 显式 first_metric_only=True 与 metric=None 双保险：只有自定义
            # rank_ic 能触发早停，且行为不依赖 LightGBM 默认 metric 顺序。
            callbacks.append(lgb.early_stopping(
                int(early_stop), first_metric_only=True, verbose=False))
        # P（2026-08-11 用户指出）：回归分支同样必须用 rank_IC 早停——MAE
        # 在第 1 棵最小（预测逼近均值），best_iteration=1 的"单树模型"是
        # 指标错位事故（lgb_20260811_005737 实证）；排序目标才是选股用途。
        if use_ranker:
            model.fit(tl, y_train, group=groups_train,
                      eval_X=vl, eval_y=y_valid, eval_group=[groups_valid],
                      eval_metric=_ic_feval,
                      callbacks=callbacks, **fit_extra)
        else:
            # P（2026-08-22 M6b）：binary 模式下 eval_y 传连续收益——早停逐日 IC
            # 与注册指标 ic_valid 保持同一定义（拟合标签才是二分类）
            model.fit(tl, y_train, eval_X=vl,
                      eval_y=(y_valid_cont_for_feval
                              if fit_labels == "binary_median" else y_valid),
                      eval_metric=_ic_feval,
                      callbacks=callbacks, **fit_extra)
        # P（2026-08-09）：min_best fallback 已移除——实证（161913/153108 整年
        # 回测 -19.5%~-23.7%）强制多树过拟合训练集（ic_valid 0.010 vs 早停 0.018），
        # 早停的 best_iteration=验证 IC 最优树数=信号容量，纯早停（min_best=1）。
        if fit_labels == "binary_median":
            pv = model.predict_proba(vl)[:, 1]
            pt = model.predict_proba(tt)[:, 1] if tt is not None else None
            return model, pv, pt
        pv = model.predict(vl)
        pt = model.predict(tt) if tt is not None else None
        return model, pv, pt

    models: list = []
    pred_avg: np.ndarray | None = None
    pred_test_avg: np.ndarray | None = None
    # blend 模式主循环训 LightGBM（force_lgb），XGB 由 blend 分支单独训一组
    _force_lgb = engine == "blend"
    for si in range(n_seeds):
        model, pred, pred_t = _fit_one(params, base_seed + si, force_lgb=_force_lgb)
        models.append(model)
        pred_avg = pred if pred_avg is None else pred_avg + pred
        if pred_t is not None:
            pred_test_avg = pred_t if pred_test_avg is None else pred_test_avg + pred_t
    # blend 模式：主循环已训 LightGBM，此处训一组 XGBoost（GPU 若可用），
    # 推理取两引擎均值（LGB+XGB 异质集成）
    xgb_model = None
    _lgb_avg = pred_avg / n_seeds
    _lgb_test_avg = (pred_test_avg / n_seeds) if pred_test_avg is not None else None
    if engine == "blend":
        try:
            # P（审计 M3）：①XGB 固定单 seed——旧实现 n_seeds 个 XGB 验证取
            # 均值但只保存最后一颗（部署组成≠验证组成，注册 IC 高估线上）；
            # 单 seed 使验证/部署一致且省 2/3 算力；②两引擎分数各自 rank-
            # normalize 再平均——裸分尺度语义不同（LGB 线性 gain vs XGB 指数
            # gain），算术平均被大尺度引擎主导（08-04 全市场 median -0.46 负偏伪影）。
            from scipy.stats import rankdata as _rankdata
            xm, xp, xt = _fit_one({**params, "seed": base_seed}, base_seed)
            xgb_model = xm
            _lgb_n = _rankdata(_lgb_avg) / len(_lgb_avg)
            _xgb_n = _rankdata(xp) / len(xp)
            pred_avg = (_lgb_n + _xgb_n) / 2.0
            # test 段同样按两引擎 rank-normalize 后平均（与 valid 同口径）
            if xt is not None and _lgb_test_avg is not None:
                pred_test_avg = (
                    _rankdata(_lgb_test_avg) / len(_lgb_test_avg)
                    + _rankdata(xt) / len(xt)) / 2.0
            logger.info("blend: LightGBM + XGBoost 集成完成（rank-normalize, XGB 单 seed）")
        except Exception as e:  # noqa: BLE001
            logger.warning("blend XGBoost 训练失败（回退纯 LGB）: %s", e)
            xgb_model = None
            pred_avg = _lgb_avg
            pred_test_avg = _lgb_test_avg
    else:
        pred_avg = _lgb_avg
        pred_test_avg = _lgb_test_avg

    mae = float(mean_absolute_error(y_valid, pred_avg))
    # 验证集（选择集）逐日 rank IC / ICIR（用训练目标，P1-5）
    ic_valid = icir_valid = ic_days = None
    if target_col in valid_df.columns:
        ic_valid, icir_valid, ic_days = _daily_ic_stats(
            valid_df["date"], pred_avg, valid_df[target_col].to_numpy())
    # P0-2（2026-10-22）：**诚实样本外**指标——test 段从未进入 fit/早停/校准，
    # 只在此处预测一次。ic_test/icir_test/test_days 是注册模型唯一的无偏 IC 口径；
    # ic_valid 因被早停 argmax 选择过而系统性上偏（审计估计 +0.005~+0.015），
    # 只能作"选择后乐观值"参考。
    ic_test = icir_test = test_days = None
    _ic_test_series: list[tuple[str, float]] = []
    if test_df is not None and pred_test_avg is not None \
            and target_col in test_df.columns:
        ic_test, icir_test, test_days = _daily_ic_stats(
            test_df["date"], pred_test_avg, test_df[target_col].to_numpy())
        # 2026-10-23：同时落**逐日序列**——多实验配对检验的唯一依据（只存均值
        # 无法控制日 IC 之间的相关性，会严重高估差异显著性）。
        _ic_test_series = _daily_ic_series(
            test_df["date"], pred_test_avg, test_df[target_col].to_numpy())
        # 退化守卫只看 valid（选择集）——避免用 test 做任何训练侧决策
    # 退化模型守卫：验证集预测近乎常数（<0.5% 不同值或 std≈0）或 IC≤0，
    # 训练方据此拒绝注册，保留上一个健康模型（防"全市场同分/反向分"污染实盘排序）
    n_distinct = int(pd.Series(pred_avg).nunique())
    std_pred = float(np.std(pred_avg))
    degenerate = (n_distinct < max(10, int(len(pred_avg) * 0.005)) or std_pred < 1e-12
                  or (ic_valid is not None and ic_valid <= 0))
    if degenerate:
        logger.warning("模型 %s 输出退化: 不同预测分 %d/%d, std=%.2e, IC=%.3f",
                       model_version, n_distinct, len(pred_avg), std_pred,
                       ic_valid if ic_valid is not None else float("nan"))
    metrics: dict = {"mae": mae, "n_features": len(cols),
                     "train_end_date": str(train_df["date"].max()),
                     # 2026-10-27（审计 P0）：兼容门（stages/ml.model_compat）读的是
                     # **DB metrics**，而该字段此前只写进 artifact → 新训练模型被判
                     # "缺 feature_contract_version" → fail-closed → MlStage CycleFatal。
                     # 现在训练即写入 metrics，不再依赖事后 stamp 脚本。
                     "feature_contract_version": _contract_ver(),
                     "objective": ("lambdarank" if use_ranker
                                   else "binary" if fit_labels == "binary_median"
                                   else "regression"),
                     "degenerate": degenerate, "n_distinct_pred": n_distinct,
                     "std_pred": std_pred, "ic_valid": ic_valid,
                     "icir_valid": icir_valid, "ic_days": ic_days,
                     # P0-2：诚实样本外（test 段只在训练后预测一次）
                     "ic_test": ic_test, "icir_test": icir_test,
                     "test_days": test_days,
                     # 2026-10-27（t2 审计 B4/B5）：**ic_test 的语义是"选择模型
                     # （早停树数）的 test 成绩"**，不是部署文件（refit 全窗/固定
                     # 树数）的。新增显式别名 ic_test_selection 供质量门/报告引用；
                     # 保留 ic_test 键以兼容 DB 历史记录与既有面板/脚本。
                     "ic_test_selection": ic_test,
                     "icir_test_selection": icir_test,
                     # 2026-10-23：逐日 IC 序列（多实验配对检验的唯一依据）。
                     # 只保留日期与 IC 两列，约 162 天 ≈ 3~5KB，可接受。
                     "ic_test_series": [[d, round(float(v), 6)]
                                        for d, v in _ic_test_series],
                     "eval_protocol": ("terminal_holdout" if test_df is not None
                                       else "valid_only"),
                     # P1-10 / P0-5（2026-10-22）：注册表必须记录标签定义——
                     # 08-26 口径切换（ret_fwd_excess → ret_fwd_ind_neutral）
                     # 在 DB 层曾经不可追溯（只能说"这是 lgb 模型"）。
                     "target_col": target_col,
                     "fit_labels": fit_labels,
                     "label_col": label_col,
                     "label_h": label_h,
                     "label_industry_neutral": label_industry_neutral,
                     # B7（2026-10-27）：板块感知中性化的显式口径标记（默认 false）
                     "label_board_neutral": bool(label_board_neutral),
                     # 二值化分组口径（P0-1 新增：date+industry, min_size 回退；
                     # B7 后 board_neutral=true 时 keys 含 board）
                     "median_group": median_group_meta,
                     "n_seeds": n_seeds,
                     "engine": "blend" if xgb_model is not None else (
                         "xgboost" if use_xgb else "lightgbm")}
    # 多 seed 的最佳树数可能因随机子采样而显著分叉；不能只拿 seed0，
    # 否则一次随机轨迹就会决定最终回灌树数。用中位数作为稳健聚合，保留
    # 每个 seed 的原始值供审计。
    _best_by_seed = [_best_iteration(m) for m in models]
    _best_by_seed = [int(v) for v in _best_by_seed if v is not None]
    if _best_by_seed:
        metrics["best_iteration_by_seed"] = _best_by_seed
        metrics["best_iteration"] = int(np.ceil(np.median(_best_by_seed)))
        metrics["best_iteration_spread"] = max(_best_by_seed) - min(_best_by_seed)
        if len(set(_best_by_seed)) > 1:
            logger.info("模型 %s 多 seed 早停树数=%s，采用中位数=%d",
                        model_version, _best_by_seed, metrics["best_iteration"])

    # 二分类 AUC（在标签可用时）。P1-2（2026-10-22）：默认 label_col 由调用方
    # 传 y_buy_q（当日 ret_fwd 截面 top 20%），不再用绝对收益 >3% 的 y_buy——
    # y_buy 含市场/行业 beta，与行业中性训练目标不同源，AUC 会随市场方向漂移。
    if label_col in valid_df.columns:
        mask = valid_df[label_col].notna()
        if mask.sum() > 10:
            try:
                metrics["auc_y_buy"] = float(roc_auc_score(
                    valid_df.loc[mask, label_col], pred_avg[mask]))
                metrics["auc_label_col"] = label_col
            except ValueError as e:
                logger.warning("AUC 计算失败（可能单类）: %s", e)

    # P0（2026-10-23）：**匹配标签 AUC**——质量门必须用与训练目标同源的标签。
    # 背景：2026-10-23 两轨重训被质量门拒（auc 0.4651/0.4955 < 0.50），但同一批
    # 模型逐日 rank_ic 是 0.08~0.15（完全健康）。原因是 `y_buy_q` 也是
    # **绝对收益**的截面 top 20%，而模型被要求只学 (日,行业) 去均值后的相对
    # alpha——"会不会进全市场涨幅前 20%"主要由市场/行业 beta 决定，模型被
    # 训练成**故意不看 beta**，所以这个 AUC 恒在 0.5 附近，与模型好坏无关。
    # 正确做法：拿模型真正拟合的那个二值标签（binary_median 的 0/1）算 AUC。
    try:
        _yv = None
        if fit_labels == "binary_median":
            _yv = np.asarray(y_valid, dtype=float)
            _lbl = "binary_median(训练用二值标签)"
        elif target_col in valid_df.columns:
            # 2026-10-23 修复：**连续/秩目标也必须产出 auc_fit**。
            # 旧实现只在 binary_median 下计算 → 回归模型没有 auc_fit →
            # `_quality_gate` 回退到 auc_y_buy（对行业中性模型恒≈0.5，与好坏
            # 无关）→ 任何回归标签的模型永远被拒（实测 star/rank_cont 被
            # auc=0.4595 拒绝，而它的 valid rank_ic 是 0.11~0.13）。
            # 口径：按**与训练同源的方式**——逐日截面中位数二值化——再算 AUC，
            # 这样"模型能不能把它被要求排序的样本排对"在各标签模式下可比。
            from aiq.ml.labels import binary_median_label
            _b, _thr, _meta = binary_median_label(
                valid_df, target_col, min_group_size=median_group_min_size,
                board_neutral=bool(label_board_neutral and label_industry_neutral))
            _yv = np.asarray(_b, dtype=float)
            _lbl = (f"{fit_labels}→逐日截面中位数二值化"
                    f"（分组={'+'.join((_meta or {}).get('keys') or ['?'])}）")
        if _yv is not None:
            # NaN 屏蔽（**标签与预测分都要**）与退化判定统一收进
            # _matching_label_auc，便于单测锁住——这条路径已因"只屏蔽标签"
            # 崩过一次（main/rank_cont: ValueError: Input contains NaN）。
            _auc = _matching_label_auc(_yv, pred_avg)
            if _auc is not None:
                metrics["auc_fit"] = _auc
                metrics["auc_fit_label"] = _lbl
    except Exception as e:  # noqa: BLE001
        logger.warning("匹配标签 AUC 计算失败: %s", e)

    # ---- P1 OOS 概率校准（重写，P）：校准器有效性由训练侧结构性保证 ----
    # 旧实现（已废弃）：拟合后无条件保存、推理侧无条件应用 + 运行时退化检测
    # 回退——坏校准器照样进 artifact，推理每次都要"检测兜底"，是补丁式演化。
    # 根因：isotonic 在弱信号/标签不平衡下退化为常数映射（212932 模型实测
    # 全市场同分 0.253=正样本率），区分度被抹平。
    # 重写：拟合后必须同时通过两个门槛才保存 calibrator：
    #   ① 输出非退化（唯一值 >= 50）
    #   ② 与原始分高度单调（Spearman >= 0.95，保证"分数越高概率越高"语义）
    # 不通过 → 不保存（artifact 里 calibrator=None），推理侧直接应用、零兜底。
    calibrator = None
    if calibrate:
        try:
            from sklearn.isotonic import IsotonicRegression
            from scipy.stats import spearmanr as _sp
            if label_col not in valid_df.columns:
                raise ValueError(f"校准标签列 {label_col} 不存在")
            cmask = valid_df[label_col].notna()
            if int(cmask.sum()) >= 50:
                cal = IsotonicRegression(out_of_bounds="clip")
                cal.fit(pred_avg[cmask], valid_df.loc[cmask, label_col].astype(float))
                _c = cal.predict(pred_avg[cmask])
                _uniq = int(len(np.unique(np.round(_c, 6))))
                _mono, _ = _sp(_c, pred_avg[cmask])
                if _uniq >= 50 and (not np.isnan(_mono)) and _mono >= 0.95:
                    calibrator = cal
                    metrics["calibrated"] = True
                else:
                    metrics["calibrated"] = False
                    metrics["calibrate_reject_reason"] = (
                        f"未通过有效性门槛：唯一值{_uniq}(<50) 或 "
                        f"单调性Spearman={float(_mono):.3f}(<0.95)")
                    logger.warning("校准器不保存（%s）", metrics["calibrate_reject_reason"])
            else:
                metrics["calibrated"] = False
        except Exception as e:  # noqa: BLE001
            logger.warning("概率校准失败（跳过）: %s", e)
            metrics["calibrated"] = False

    if save_artifact:
        model_dir.mkdir(parents=True, exist_ok=True)
        # P：XGB 模型与主模型分离存储（lgb_<ver>_xgb.joblib）——推理端
        # xgboost 库/DLL 缺失时只丢失 blend 增强，回退纯 LGB 而非整体瘫痪
        # （部署验收发现：内嵌 XGBRanker 的 artifact 反序列化失败=ML 全链路降级）
        _xgb_path = None
        if xgb_model is not None:
            _xgb_path = model_dir / f"lgb_{model_version}_xgb.joblib"
            try:
                joblib.dump(xgb_model, _xgb_path)
            except Exception as e:  # noqa: BLE001
                logger.warning("XGB 模型分离保存失败（回退内嵌）: %s", e)
                _xgb_path = None
        for si, model in enumerate(models):
            path = model_dir / (f"lgb_{model_version}.joblib" if si == 0
                                else f"lgb_{model_version}_seed{si}.joblib")
            joblib.dump({"model": model, "cols": cols, "scaler": scaler,
                         "scaler_cols": scaler_cols,
                         "fillers": fillers,
    # 2026-10-26（Codex P1-3）：持久化训练时的特征契约版本。推理侧比对，
    # 不一致的旧模型不应在新公式下使用（会改变树分裂条件的语义）。
    "feature_contract_version": _contract_ver(),
                         "feature_version": train_df.attrs.get("feature_version", ""),
                         "seed": si, "calibrator": calibrator if si == 0 else None,
                         "n_seeds": n_seeds,
                         "engine": "blend" if xgb_model is not None else (
                             "xgboost" if use_xgb else "lightgbm"),
                         "cat_cols": cat_cols_,
                         "cat_categories": cat_categories,
                         # P（2026-08-07 HuntMlFeat #3）：industry_map 随 artifact 固化——
                         # f_industry_code 编码按"当期 map 全集排序"生成，若训练后
                         # instrument.industry 更新（新增行业/改名），推理侧编码整体
                         # 错位（类别 NaN 或数值指错行业）。推理时用固化 map 重算。
                         "industry_map": dict(industry_map) if industry_map else None,
                         "fit_labels": fit_labels,
                         "xgb_model": None,   # 不再内嵌（分离文件 lgb_<ver>_xgb.joblib）
                         "xgb_path": str(_xgb_path) if (si == 0 and _xgb_path) else None,
                         } , path)
        path = model_dir / f"lgb_{model_version}.joblib"
    else:
        path = ""

    logger.info("模型 %s 训练完成: MAE=%.4f n_seeds=%d metrics=%s",
                model_version, mae, n_seeds, metrics)
    return ModelArtifact(model_version=model_version, path=str(path), metrics=metrics)


_PRED_CACHE: dict[str, tuple[float, dict]] = {}


def _load_runtime(model_path: str) -> dict:
    """加载/缓存模型运行时件（主模型+多 seed+双引擎+校准器）。

    键 = 模型文件路径 + mtime：重训后路径不变但 mtime 变 → 自动失效。
    walk-forward 回放每个决策日调一次 predict，无缓存时每次 joblib.load
    （~1-3s × seed 数），480 个决策日累计可达分钟级。
    """
    try:
        mtime = Path(model_path).stat().st_mtime
    except OSError:
        mtime = 0.0
    cached = _PRED_CACHE.get(model_path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    art = joblib.load(model_path)
    # P：blend XGB 模型优先读分离文件（lgb_<ver>_xgb.joblib）；旧格式内嵌
    # xgb_model 兼容；分离文件缺失/加载失败 → 回退纯 LGB（不整体瘫痪）
    xgb_model = art.get("xgb_model")
    xgb_path = art.get("xgb_path")
    if xgb_model is None and xgb_path:
        try:
            xgb_model = joblib.load(xgb_path)
        except Exception as e:  # noqa: BLE001
            logger.warning("blend XGB 模型加载失败（回退纯 LGB）: %s", e)
            xgb_model = None
    rt: dict = {
        "model": art["model"], "cols": art["cols"], "scaler": art["scaler"],
        # P（2026-08-04 H3）：scaler 只作用于数值列（旧 artifact 无此字段 → 全列，向后兼容）
        "scaler_cols": art.get("scaler_cols") or list(art["cols"]),
        "fillers": art["fillers"], "calibrator": art.get("calibrator"),
        "engine": str(art.get("engine", "lightgbm")),
        "xgb_model": xgb_model, "n_seeds": int(art.get("n_seeds", 1) or 1),
        "seed_models": [],
        # P（2026-08-12 ReviewModelTrain P1）：industry_map 透传——此前 rt
        # 丢弃该键，predict 的"固化 map 重算"成死代码，行业码静默错位
        "industry_map": art.get("industry_map"),
        # P（2026-08-23 M6b）：fit_labels 透传——predict 据此切换 proba 打分；
        # 旧 artifact 无此键 → 回退 continuous（向后兼容）
        "fit_labels": str(art.get("fit_labels", "continuous")),
        # P（2026-08-07）：类别列元数据（旧 artifact 无 → 空，保持数值行为兼容）
        "cat_cols": list(art.get("cat_cols") or []),
        "cat_categories": art.get("cat_categories") or {},
        # 2026-10-27 修复（Codex 验收：**版本字段加载时丢失**）：
        # _load_runtime 用显式键列表构建 rt，feature_contract_version 此前
        # **没有透传** → predict 里 rt.get() 恒 None → 版本门变空操作
        # （永远走"旧 artifact"警告，真正的 mismatch 分支永不触发）。
        "feature_contract_version": art.get("feature_contract_version"),
    }
    base = Path(model_path)
    for si in range(1, rt["n_seeds"]):
        sp = base.with_name(f"{base.stem}_seed{si}.joblib")
        if not sp.exists():
            continue
        try:
            rt["seed_models"].append(joblib.load(sp)["model"])
        except Exception as e:  # noqa: BLE001
            logger.warning("seed %d 模型加载失败（跳过该 seed）: %s", si, e)
    if len(_PRED_CACHE) >= 8:
        _PRED_CACHE.clear()
    _PRED_CACHE[model_path] = (mtime, rt)
    return rt


def _daily_ic_score(y_true, y_pred, dates, min_group: int = 30) -> float:
    """逐日截面 spearman 均值——与注册指标 ic_valid 同定义（M5b，2026-08-22）。

    早停指标必须与本指标同定义：混池 spearman 与逐日均值从 ~75 轮起系统性
    分化（探针实证：混池第 75 轮见顶 +0.1025 后阴跌，逐日均值上行至 ~500 轮
    +0.1216），导致早停把树数掐死在早期（生产实证 best_iteration 5~22）。
    无任何日期满足 min_group（迷你数据/单测）时回退混池 spearman，保证信号
    不退化为常数。
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    d = np.asarray(dates).astype(str)
    if len(p) < min_group or np.std(p) < 1e-12:
        return 0.0
    dfv = pd.DataFrame({"y": y, "p": p, "d": d})
    ics = []
    for _, g in dfv.groupby("d"):
        if len(g) < min_group:
            continue
        pv = g["p"].to_numpy()
        if np.std(pv) < 1e-12:
            continue
        r = spearmanr(pv, g["y"].to_numpy())[0]
        if np.isfinite(r):
            ics.append(float(r))
    if not ics:
        return float(spearmanr(p, y)[0])
    return float(np.mean(ics))


def predict(model_path: str | Path, features: pd.DataFrame) -> pd.Series:
    """推理：特征 → 前向收益预测分。

    多 seed 集成（P1）：主 artifact 同目录存在 lgb_<ver>_seed*.joblib 时
    加载全部取均值；artifact 带校准器时输出映射为买入概率。
    列容错：模型训练列集与输入列集取交集，缺失列警告跳过。
    模型文件缓存：_load_runtime 按 (path, mtime) 缓存，重训自动失效。
    """
    model_path = str(model_path)
    rt = _load_runtime(model_path)
    # 2026-10-26 修复（Codex 选股专项复核 P1-3，**新预处理缺版本判断**）：
    # 事件填充顺序、多个公式都在 2026-10-26 改过，而在役模型是用旧定义训练的
    # （实测这些列占其总 gain 5.86%）。直接把新特征喂旧模型会改变树分裂条件的
    # 语义，且这种偏移不会报错。这里显式比对 artifact 里持久化的契约版本。
    _art_cv = rt.get("feature_contract_version")
    _cur_cv = _contract_ver()
    _strict = False
    try:
        from aiq.config import load_config as _lc
        _strict = bool(((_lc().get("ml") or {})
                        ).get("strict_feature_contract", False))
    except Exception:  # noqa: BLE001
        _strict = False
    _cv_status = check_contract(_art_cv, _cur_cv, strict=_strict)
    if _cv_status == "missing":
        logger.warning("模型 %s 未记录特征契约版本（旧 artifact）——"
                       "若近期改过特征公式/填充顺序，其输入语义已不可确认；"
                       "当前契约=%s", Path(model_path).name, _cur_cv)
    elif _cv_status == "mismatch":
        logger.error("特征契约版本不一致：模型=%s 当前=%s —— 该模型用旧特征"
                     "定义训练；设 ml.strict_feature_contract=true 可让其硬失败",
                     _art_cv, _cur_cv)
    # P（2026-08-13 架构重写修复 P0）：predict 曾直接引用 cols/scaler/fillers/model
    # 四个名字，但从未定义（它们只在 _load_runtime 返回的 rt 字典里）——每次推理
    # 都抛 NameError，ML 全链路在服务端即死（训练可跑、周期/回测/回放/评估全挂）。
    # 统一从 rt 解包，与 _load_runtime 的返回结构一一对应，根治而非打补丁。
    cols = rt["cols"]
    scaler = rt["scaler"]
    fillers = rt["fillers"]
    model = rt["model"]
    missing = [c for c in cols if c not in features.columns]
    if missing:
        # P：缺失列先以 NaN 建列，缩放后按训练填充值补全（HuntMlFeat：填充值
        # 是缩放后空间统计量，先填会被 scaler 二次标准化 → 全行系统偏移）
        logger.warning("模型需要但输入缺失 %d 列（缩放后用训练填充值补全）: %s",
                       len(missing), ",".join(missing[:10]))
    # P（2026-08-13 修复）：reindex 一次性按训练列序选列、缺失列补 NaN——
    # 旧实现 features[cols].copy() 在存在缺失列时先抛 KeyError（"补列"循环
    # 在其后、从未真正生效），缺列容错名存实亡；reindex 语义正确且不污染调用方帧。
    x = features.reindex(columns=cols).astype("float32")
    # P（2026-08-07 HuntMlFeat #3）：推理用 artifact 固化的 industry_map 重算
    # f_industry_code——当期 map 可能已变化（新增行业/改名），编码错位会让
    # 行业特征静默失效（H3 修复的残留风险）。旧 artifact 无 map → 保持输入值。
    _im = rt.get("industry_map")
    if _im and "symbol" in features.columns and "f_industry_code" in x.columns:
        try:
            _uniq = sorted(set(_im.values()))
            _codes = {n: i for i, n in enumerate(_uniq)}
            _unk = len(_uniq)
            _ind = features["symbol"].astype(str).map(_im).fillna("未知")
            x["f_industry_code"] = _ind.map(
                lambda s: _codes.get(s, _unk)).astype("float32")
        except Exception as _e:  # noqa: BLE001
            logger.warning("行业编码重算失败（保留输入值）: %s", _e)
    # P（2026-08-04 H3）：scaler 只 transform 数值列——类别列（f_industry_code）
    # 原样进模型（LGB categorical 需要非负整数 code；中心化负值会被转 NaN）
    _sc = rt["scaler_cols"]
    # 2026-10-26 复核：事件列必须与**训练侧同口径**——缩放前在原始空间填 0。
    # 训练侧已改为"先填 0（无事件语义）再 scale"，但 predict 这里此前仍是
    # "先 scale 再 _fill(0)"，两边输入分布不一致（比不修更糟）。
    # 用模块级 is_event_col 重算事件列集，不依赖 artifact 持久化，旧模型也能受益。
    if _sc:
        _ecols = [c for c in _sc if is_event_col(c)]
        if _ecols:
            x[_ecols] = x[_ecols].fillna(0.0)
    if _sc:
        x[_sc] = scaler.transform(x[_sc]).astype("float32")
        # P（2026-08-09）：推理侧与训练侧一致的 winsorize（clip ±3）
        x[_sc] = x[_sc].clip(-3.0, 3.0)
    x = _fill(x, cols, fillers)

    n_seeds = rt["n_seeds"]
    # 类别列 cast 成与训练相同的 category dtype（显式 categories → codes 恒一致）；
    # XGB 副引擎不用 category（保持 float x 原样）。
    x_cat = x
    if rt["cat_cols"]:
        x_cat = x.copy()
        for _c in rt["cat_cols"]:
            _cats = rt["cat_categories"].get(_c)
            if _c in x_cat.columns and _cats:
                x_cat[_c] = x_cat[_c].astype(pd.CategoricalDtype(categories=_cats))
    # P（2026-08-22 M6b）：binary 模式打分 = P(跑赢当日中位数)，概率单调可排序
    _fl_bin = rt.get("fit_labels") == "binary_median"

    def _model_score(m):
        return m.predict_proba(x_cat)[:, 1] if _fl_bin else m.predict(x_cat)

    pred = _model_score(model)
    if rt["seed_models"]:
        for sm in rt["seed_models"]:
            pred = pred + _model_score(sm)
        # P（2026-08-12 ReviewModelTrain P2）：按实际参与平均的模型数除——
        # 原按 n_seeds 除，seed 文件缺失时全部分数静默缩放（calibrator/阈值失真）
        pred = pred / (1 + len(rt["seed_models"]))
    # 双引擎集成（blend）：XGBoost 分数与 LightGBM 平均（修复后=真 LGB+XGB）
    xm = rt["xgb_model"]
    _blend_ok = False
    if xm is not None:
        try:
            # P（审计 M3）：两引擎分数各自 rank-normalize 再平均（与训练一致）——
            # 裸分尺度语义不同（LGB 线性 vs XGB 指数 gain），算术平均被主导
            from scipy.stats import rankdata as _rd
            _l = _rd(pred) / len(pred)
            _x = _rd(xm.predict(x)) / len(x)
            pred = (_l + _x) / 2.0
            _blend_ok = True
        except Exception as e:  # noqa: BLE001
            logger.warning("blend XGBoost 推理失败（回退纯 LGB）: %s", e)
    out = pd.Series(pred, index=features.index)
    # P1 概率校准（isotonic）——校准器有效性由训练侧结构性保证
    # （不通过门槛则不保存，见 train 校准段），此处直接应用、零运行时兜底。
    # P（2026-08-07 HuntMlFeat）：blend 双引擎推理失败回退纯 LGB 时跳过校准——
    # 校准器拟合于 rank-normalize 双引擎均值（量纲 [0,1]），对 LGB 原始分
    # （±0.05）裁剪会把输出退化为近似常数。注意：判断基于"blend artifact 且
    # 副引擎存在"而非 engine 标签——回退时 artifact engine 被标为 xgboost，
    # 用标签判断会漏放；训练时 XGB 腿就失败的 blend artifact（xgb_model=None）
    # 校准器拟合于 LGB 分，推理回退同样适用（保持校准）。
    cal = rt["calibrator"]
    _blend_artifact = (rt["engine"] == "blend" and rt["xgb_model"] is not None)
    if cal is not None and (not _blend_artifact or _blend_ok):
        try:
            pred = cal.predict(pred)
        except Exception as e:  # noqa: BLE001
            logger.warning("校准器应用失败（回退原始分）: %s", e)
    out = pd.Series(pred, index=features.index)
    return out


def _weighted_rank_avg(score_list: list, weights: list[float] | None = None) -> np.ndarray:
    """各模型横截面 rank-normalize 后（加权）平均——纯函数，便于单测。

    P（2026-08-21 IC 加权集成 M3）：等权隐含"成员同等可信"，但重训间 OOS IC
    0.055↔0.117 跳动（M2 注）意味着成员近期兑现率差异显著。weights=None 时
    等权，与旧行为逐字节一致；权重非有限或全 ≤0 时兜底回等权。
    """
    from scipy.stats import rankdata as _rd
    if not score_list:
        return np.array([])
    # 2026-10-26 修复（Codex 选股模型专项复核 P0-3，**一个 NaN 污染整个集成**）：
    # 旧实现对含 NaN 的数组直接 rankdata —— 一个 NaN 会让该成员的**整列秩**
    # 变成 NaN（审计：两成员四只股票，其中一个成员只有一个 NaN，秩平均输出
    # 四个 NaN → 单点异常扩大成全池失效，再接到 P0-2 的顺序选股路径）。
    # 修法：每个成员先在**有限值内部**定秩，NaN 保持 NaN；加权平均时用
    # nansum/有效权重，全部无效才返回 NaN。
    ranks = []
    for _s in score_list:
        _a = np.asarray(_s, dtype=float)
        _r = np.full(len(_a), np.nan, dtype=float)
        _fin = np.isfinite(_a)
        if _fin.any():
            _r[_fin] = _rd(_a[_fin]) / max(int(_fin.sum()), 1)
        ranks.append(_r)
    w = None
    if weights is not None and len(weights) == len(ranks):
        _w = np.asarray(weights, dtype=float)
        if np.all(np.isfinite(_w)) and _w.sum() > 0:
            _w = np.clip(_w, 0.0, None)
            if _w.sum() > 0:
                w = _w
    if w is None:
        # 2026-10-26（P0-3 后半）：等权聚合必须**忽略无效成员**，否则一个
        # 成员的 NaN 会把该股票的组合分也变 NaN（单点污染全池）。
        _R = np.vstack(ranks)
        _v = np.isfinite(_R)
        _num = np.where(_v, _R, 0.0).sum(axis=0)
        _den = _v.sum(axis=0)
        out = np.full(_R.shape[1], np.nan, dtype=float)
        _ok = _den > 0
        out[_ok] = _num[_ok] / _den[_ok]
        return out
    # 加权：分子分母都只用有限成员
    _R = np.vstack(ranks)
    _W = np.broadcast_to(np.asarray(w, dtype=float)[:, None], _R.shape)
    _v = np.isfinite(_R)
    _num = (np.where(_v, _R, 0.0) * _W).sum(axis=0)
    _den = np.where(_v, _W, 0.0).sum(axis=0)
    out = np.full(_R.shape[1], np.nan, dtype=float)
    _ok = _den > 0
    out[_ok] = _num[_ok] / _den[_ok]
    return out



def predict_ensemble(model_paths: list[str], features: pd.DataFrame,
                     weights: list[float] | None = None) -> pd.Series:
    """多模型集成预测：各模型输出横截面 rank-normalize 后平均。

    P（2026-08-07 混合推理）：不同模型（训练窗口/特征状态不同）裸分尺度不同，
    直接平均会被大尺度模型主导——与 blend 双引擎同款 rankdata 处理（与训练侧
    M3 审计一致的语义）。单模型时直接走 predict。
    P（2026-08-21 IC 加权集成 M3）：weights 与 model_paths 一一对应；None=等权
    （旧行为）。权重来源见 registry.recent_ic_weights。
    """
    if not model_paths:
        return pd.Series(dtype=float)
    if len(model_paths) == 1:
        # 单模型不做 rank 平均（逐行推理），多日帧合法 → 守卫放在这之后。
        return predict(model_paths[0], features)
    # 2026-10-27 审计 D10：多模型 rank-normalize 是**全局**的（跨全部行），
    # 只有"单决策日"的输入才等于横截面排名。任何评估脚本把多日帧喂进来，
    # 秩会被跨日混池污染、结果作废（历史上埋着的雷）。这里显式挡住。
    _dates = features["date"].unique() if "date" in features.columns else []
    if len(_dates) > 1:
        raise ValueError(
            f"predict_ensemble 只接受单决策日特征（收到 {len(_dates)} 个日期，"
            f"{_dates[0]}..{_dates[-1]}）：rank-normalize 会跨日混池，结果无效。"
            "请按日期分组逐日调用。")
    score_list = [predict(_p, features) for _p in model_paths]
    avg = _weighted_rank_avg(score_list, weights)
    return pd.Series(avg, index=features.index)
