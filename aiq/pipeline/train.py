"""训练管线：离线特征 → 标签 → Purged 时序切分 → LightGBM → 注册模型。"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from aiq.common.timezone import now
from aiq.common.task_lock import exclusive
from aiq.config import load_config
from aiq.data.provider import DataProvider
from aiq.data.sqlite_store import SqliteStore
from aiq.features.pipeline import compute_features_bulk
from aiq.ml import lgb_model, registry
from aiq.ml.lgb_model import ModelArtifact
from aiq.ml.cv import PurgedGroupTimeSeriesSplit
from aiq.ml.labels import make_labels

logger = logging.getLogger(__name__)


def _bars_from_store(store: SqliteStore, symbols: list[str], data_version: str,
                     start: str | None = None, end: str | None = None) -> dict[str, pd.DataFrame]:
    """批量加载日线（一次 SQL IN 查询，替代逐只往返——5533 只训练的关键提速）。
    P：start/end 可空——增量特征缓存需要全历史日线。"""
    out: dict[str, pd.DataFrame] = {}
    raw = store.load_bars_many(symbols, data_version, start=start, end=end)
    for sym, rows in raw.items():
        if len(rows) < 100:
            continue
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").reset_index(drop=True)
        out[sym] = df
    return out


def _label_min_group(cfg: dict) -> int:
    """二值化组内最小样本数（P0-1）：读 `ml.label_min_group`，回退旧键，默认 5。

    profile 可按轨覆盖（科创板行业内股票少 → star=10 更保守；主板 main=5）：
    组内样本 < 该值时该组回退"当日全市场中位数"（见 aiq/ml/labels.binary_median_label）。
    """
    ml = (cfg or {}).get("ml", {}) or {}
    return int(ml.get("label_min_group", ml.get("median_group_min_size", 5)) or 5)


def _feature_drop_list(cfg: dict, columns) -> list[str]:
    """训练前要剔除的特征列（ml.drop_features + ml.drop_features_extra）。

    2026-10-27（t2 审计 B8）：把"配置读取 + 列存在性过滤"抽成纯函数，便于
    单测锁住 **profile 覆盖后仍然生效** 的行为：

      - `ml.drop_features`：轨级配置**整体覆盖**基础值（profiles.main.ml 里
        写了就以 profile 为准，不做合并）；
      - `ml.drop_features_extra`：在轨配置之上再裁（独立键，profile 也可覆盖）。
      - 只返回**真实存在于当前样本表**的列（避免配置里写了已下线列导致 KeyError）。

    调用点：`_run_training_impl` 在 make_labels 之后、切分之前执行。
    """
    ml = (cfg or {}).get("ml", {}) or {}
    # 注意：columns 可能是 pandas Index（真实调用传 labeled.columns）——
    # 不能用 `columns or []` 判断真值（Index.__bool__ 会抛 ValueError）。
    cols = set(columns) if columns is not None else set()
    drop = [c for c in (ml.get("drop_features") or []) if c in cols]
    extra = [c for c in (ml.get("drop_features_extra") or [])
             if c in cols and c not in drop]
    return drop + extra


# 标签分组键：不能当普通特征一样提前物理删除（2026-10-28 事故，见下）。
_LABEL_GROUP_COLS = ("f_industry_code",)


def _validated_label_terminal(label_terminal: str, train_end: str) -> str:
    """注册前校验标签终点：必须晚于特征终点（train_end）。

    2026-10-28：生产实证 133140 记的 label_terminal=2025-06-27 比 train_end
    2025-11-20 早 5 个月（旧代码拿 CV 折子集算的）——物理不可能，且会让
    walk-forward 误判"模型早已可用"（回测前视泄漏）。
    返回 "unknown"（下游按 train_end+h+embargo 保守兜底）。
    """
    lt = str(label_terminal or "")[:10]
    te = str(train_end or "")[:10]
    if not lt or lt == "unknown" or len(te) != 10:
        return lt or "unknown"
    try:
        pd.Timestamp(lt)
        pd.Timestamp(te)
    except Exception:  # noqa: BLE001
        return "unknown"
    return "unknown" if lt <= te else lt


def _split_late_drop(drop: list[str]) -> tuple[list[str], list[str]]:
    """把待删特征拆成（立即删除, 延后到切分前删除）。

    2026-10-28（020803 事故根因）：f_industry_code 有**两个身份**——
    「喂给模型的特征」和「标签分组键」。行业中性化与秩标签都按
    (date, f_industry_code) 分组。旧实现把 drop 放在标签生成之前，一旦配置
    里写了 f_industry_code，中性化块就因「列不存在」**静默跳过**：
    目标从 ret_fwd_ind_neutral 退回 ret_fwd_excess，二值化分组也退化成全市场
    （注册指标 target_col=ret_fwd_excess / label_industry_neutral=False），
    而日志里没有任何 error —— 训练"成功"但语义完全变了。

    修法：分组键延后删除——标签全部生成完、切分之前再删，既保证分组键可用，
    又保证它不会作为特征进模型。
    """
    late = [c for c in drop if c in _LABEL_GROUP_COLS]
    return [c for c in drop if c not in _LABEL_GROUP_COLS], late


def _split_valid_test(dates, h: int, valid_frac: float = 0.45) -> tuple[set, set]:
    """把一段连续交易日切成 valid（早停/选树数）与 test（只报告）两段。

    P0-2（2026-10-22）：旧实现把 CV 的 `te` 折直接当 valid 传给 lgb_model.train
    ——同一份数据既做早停（选树数）、又报 ic_valid、又算 AUC、又拟合校准器，
    早停集 = 报告集，报告 IC 系统性上偏（审计估计 +0.005~+0.015，恰好吃掉
    "IC 0.118 vs 0.1224" 这类代际对比的分辨力）。

    切法：前 ~45% 交易日做 valid（早停），后 ~55% 做 test（只报告），
    边界各让出 h 个交易日（purge，对齐 label_h 前向窗口，防标签跨段泄漏）。
    数据太少导致一侧为空时由调用方决定跳过该折（不静默退回"早停集=报告集"）。
    """
    d = sorted(str(x) for x in dates)
    n = len(d)
    if n < 3:
        return set(d[:1]), set(d[1:])
    cut = min(max(int(round(n * valid_frac)), 1), n - 2)
    valid = set(d[:max(cut - h, 1)])
    test = set(d[min(cut + h, n - 1):])
    return valid, test


def _walk_forward_metrics(labeled: pd.DataFrame, params: dict, h: int,
                          model_dir: Path, folds: int = 4,
                          categorical_feature: list[str] | None = None,
                          rank_target_col: str | None = None,
                          target_col: str = "ret_fwd_excess",
                          use_ranker: bool = False,
                          fit_labels: str = "continuous",
                          engine: str = "lightgbm",
                          industry_map: dict[str, str] | None = None,
                          label_col: str = "y_buy",
                          label_industry_neutral: bool | None = None,
                          label_board_neutral: bool = False,
                          feature_exclude: list[str] | None = None) -> dict | None:
    """Purged 时序 walk-forward：每折训练并汇总 OOS IC/ICIR/AUC（P1-6）。

    不落盘模型文件（save_artifact=False）；结果供注册模型的 metrics 附加。

    P0-2（2026-10-22）：每折的 `te` 再切 valid/test——valid 只做早停，test 只报
    ic_test/icir_test。`ic_mean/icir_mean` 保留（= 各折 valid 均值），但在报告里
    明确标注为"选择后乐观值"，与 `ic_test_mean/icir_test_mean`（诚实样本外）并列。
    """
    from aiq.ml.cv import PurgedGroupTimeSeriesSplit
    cv = PurgedGroupTimeSeriesSplit(n_splits=folds, purge=h, embargo=1)
    out = []
    for tr_idx, te_idx in cv.split(labeled):
        tr, te = labeled.iloc[tr_idx], labeled.iloc[te_idx]
        if len(te) < 100:
            continue
        keys = ["date", "board"] if "board" in tr.columns else ["date"]
        va_dates, test_dates = _split_valid_test(te["date"].unique(), h)
        va = te[te["date"].isin(va_dates)]
        tst = te[te["date"].isin(test_dates)]
        if va.empty or tst.empty:
            logger.warning("CV 折 %d valid/test 切分为空（te 交易日 %d），跳过该折",
                           len(out), len(te["date"].unique()))
            continue
        groups_tr = tr.sort_values(keys).groupby(keys).size().tolist()
        groups_va = va.sort_values(keys).groupby(keys).size().tolist()
        art = lgb_model.train(tr, va, dict(params), f"cv{len(out)}", model_dir,
                              use_ranker=use_ranker, groups_train=groups_tr,
                              groups_valid=groups_va, rank_group_cols=keys,
                              save_artifact=False, categorical_feature=categorical_feature,
                              rank_target_col=rank_target_col, target_col=target_col,
                              fit_labels=fit_labels,
                              n_seeds=1, engine=engine, industry_map=industry_map,
                              test_df=tst, label_col=label_col, label_h=h,
                              label_industry_neutral=label_industry_neutral,
                              label_board_neutral=label_board_neutral,
                              feature_exclude=feature_exclude)
        if art.metrics.get("ic_valid") is not None:
            out.append(art.metrics)
        # P（2026-08-07）：逐折释放该折切片（~840k 行 ≈ 0.8GB）——cv 阶段
        # labeled 全量驻留 + 每折 tr/te/va/tst + 双引擎 dataset 在 16GB 机器上叠加
        # OOM（final3 崩在 vstack 1.13GB 分配，机器负载时临界）
        del tr, te, va, tst
        import gc as _gc_cv
        _gc_cv.collect()
    if not out:
        return None
    aucs = [m["auc_y_buy"] for m in out if m.get("auc_y_buy") is not None]
    _t = [m for m in out if m.get("ic_test") is not None]
    report = {
        "folds": len(out),
        # 选择后乐观值：valid 同时用于早停选树数，IC 上偏（保留以与历史口径可比）
        "ic_mean": float(np.mean([m["ic_valid"] for m in out])),
        "icir_mean": float(np.mean([m.get("icir_valid") or 0.0 for m in out])),
        "auc_mean": float(np.mean(aucs)) if aucs else None,
        # 诚实样本外：test 段不参与早停/校准，各折均值
        "ic_test_mean": float(np.mean([m["ic_test"] for m in _t])) if _t else None,
        "icir_test_mean": (float(np.mean([m.get("icir_test") or 0.0 for m in _t]))
                           if _t else None),
        "test_days_mean": (float(np.mean([m.get("test_days") or 0 for m in _t]))
                           if _t else None),
        "eval_protocol": "nested_cv",
        "note": ("ic_mean/icir_mean 为选择后乐观值（valid 折用于早停选树数）；"
                 "ic_test_mean/icir_test_mean 为诚实样本外（test 折不参与训练/早停/校准）"),
    }
    # 用 walk-forward 各折的稳健树数中位数做最终回灌的默认树数。
    # 终端 20% 窗口只用于诚实 OOS 评分，不再单独决定最终复杂度。
    fold_best = [int(m["best_iteration"]) for m in out
                 if int(m.get("best_iteration") or 0) > 0]
    if fold_best:
        report["best_iteration_by_fold"] = fold_best
        report["best_iteration"] = int(np.ceil(np.median(fold_best)))
    return report


def _quality_gate(metrics: dict, cfg: dict) -> str | None:
    """注册质量门（P1-1，2026-10-22；P0 重写 2026-10-23）。

    ## 2026-10-23 事故与修复

    第一次分轨重训（6.1 小时）两轨都被拒：`auc_y_buy=0.4651/0.4955 < 0.50`。
    但同一批模型逐日 rank_ic 是 **0.08~0.15**（完全健康）。根因是**门的指标与
    训练目标不同源**：模型被要求只学 (日,行业) 去均值后的相对 alpha，而
    `y_buy`（绝对收益>3%）与 `y_buy_q`（绝对收益截面 top20%）都由**绝对收益**
    决定——主要由市场/行业 beta 驱动，而模型恰恰被训练成不看 beta。所以这个
    AUC 恒在 0.5 附近，**与模型好坏无关**，门等于在随机拒绝。

    ## 2026-10-27 修复（t2 审计 B4/B5/B9）：IC 口径 + 样本量下限 + 阈值

    ① **IC 优先看部署口径**：`ic_test_refit`（回灌/部署文件在 held-out test 上
       的真实预测）→ `ic_test_selection`（选择模型口径，等价旧 `ic_test`）
       → `ic_test`（旧键兼容）→ `ic_valid`（选择集，最后兜底）。
       旧实现直接看 `ic_test`：那是**选择模型**（早停 19~50 棵）的成绩，而部署
       的是固定 200 棵全窗模型，实测两者差 +0.027（部署更好）——用选择模型 IC
       当门槛会误拒/误放。
    ② 新增 `min_test_days`（默认 60）：IC 只用几天算出来同样不可信；天数按
       **所用指标**对应的天数取（refit→ic_test_refit_days，其余→test_days /
       valid_days）。
    ③ `min_ic` 默认 0.02 → 0.05（0.02 比生产实测 IC 0.10~0.14 低一个量级）。

    ## 原判据（三条，全部与训练目标同源）

    1. `min_ic`：IC 才是真正的优化目标，这是主门。
    2. `min_auc`（默认 0.50）：用 `auc_fit`——模型真正拟合的那个二值标签
       （binary_median 的 0/1）算出的 AUC。同源，有区分度；`auc_y_buy` 只作
       诊断字段保留，不再参与判定。
    3. `min_best_iteration`（默认 1）：早停树数，只拦完全退化。

    任一指标算不出来时**不拦**（无法判定）；但"所有质量指标全缺"→ fail-closed。
    """
    ml = (cfg or {}).get("ml", {}) or {}
    min_auc = float(ml.get("min_auc", 0.50))
    min_ic = float(ml.get("min_ic", 0.05))
    min_test_days = int(ml.get("min_test_days", 60) or 0)
    min_best = int(ml.get("min_best_iteration", 1))
    reasons = []

    def _usable(v):
        try:
            return v is not None and not math.isnan(float(v))
        except (TypeError, ValueError):
            return False

    # ① IC 门（主门，与 eval/早停同定义）
    # B4/B5（2026-10-27）：按"部署文件 → 选择模型 → 选择集"优先级取第一个可用 IC；
    # 天数与所用指标配套（否则会出现"用 refit 的 IC 配选择模型的 test_days"）。
    ic = ic_src = ic_days = None
    for _key, _days_key in (("ic_test_refit", "ic_test_refit_days"),
                            ("ic_test_selection", "test_days"),
                            ("ic_test", "test_days"),
                            ("ic_valid", "valid_days")):
        if _usable(metrics.get(_key)):
            ic, ic_src = metrics.get(_key), _key
            ic_days = metrics.get(_days_key)
            break
    if ic is None:
        # 2026-10-26 复核 P1-8：**任何有效质量指标都没有** → 拒绝上线（fail-closed）。
        # 旧实现是 fail-open（"无法判定就不拦"）→ 空指标模型能进生产。
        # 但保留"IC 缺失、同源 AUC 可用"的旧路径（秩/回归目标可能不产出 IC），
        # 否则会误拒健康模型（历史上已踩过一次）。
        if not _usable(metrics.get("auc_fit")):
            reasons.append("ic_test_refit/ic_test_selection/ic_test/ic_valid/"
                           "auc_fit 均不可用（无任何有效质量指标，拒绝上线）")
    elif float(ic) < min_ic:
        reasons.append(f"{ic_src}={float(ic):.4f} < min_ic={min_ic:.2f}")
    # B9（2026-10-27）：默认 0 → 60。IC 只用极少数几天算出来同样不可信；
    # 合成数据/短窗口单测可显式设 ml.min_test_days=0 关闭。
    if min_test_days > 0 and ic is not None and _usable(ic_days):
        if int(ic_days) < min_test_days:
            reasons.append(f"{ic_src} 评估天数={int(ic_days)} "
                           f"< min_test_days={min_test_days}")

    # ② 匹配标签 AUC（同源；auc_y_buy 不再参与判定）
    auc = metrics.get("auc_fit")
    if auc is None:
        # 2026-10-23 修复：**不再回退到 auc_y_buy**。该字段是"绝对收益截面
        # top20% 的 AUC"，对行业中性/秩目标恒≈0.5，与模型好坏无关——正是
        # P0 修复要摆脱的指标。缺失 auc_fit 时**跳过 AUC 门**，只由 IC 主门把关：
        # 宁可少一道门，也不要一道判错的门（旧回退曾把 star/rank_cont 的
        # valid rank_ic 0.11~0.13 的健康模型按 auc=0.4595 拒掉）。
        auc = None
    if auc is not None and float(auc) < min_auc:
        reasons.append(f"auc={float(auc):.4f} < min_auc={min_auc:.2f}")

    # ③ 树数只拦完全退化
    best_it = metrics.get("best_iteration")
    if best_it is not None and int(best_it) < min_best:
        reasons.append(f"best_iteration={int(best_it)} < min_best_iteration={min_best}")
    return "；".join(reasons) if reasons else None


def run_training(cfg: dict | None = None, start: str | None = None,
                 end: str | None = None, profile: str | None = None,
                 boards: list[str] | None = None,
                 horizon: int | None = None,
                 base_version: str | None = None,
                 version_suffix: str | None = None,
                 collect: dict | None = None) -> str:
    """执行训练，返回 model_version。

    P0-6（2026-10-22，分轨模型注册）：
    - `profile`：轨道标识（如 "star"）——**只用于注册标记**（model_registry.profile
      + model_version 后缀），不引入任何 `aiq.profiles` 依赖（该模块由另一任务
      创建，import 会造成循环依赖/启动顺序耦合）。
    - `boards`：股票池前缀过滤（`symbol[:3] in boards`，如 ["688","689"] 训科创板
      轨）。非空时训练股票池只保留这些板块前缀。

    多周期标签集成（2026-10-23，任务 A）新增四个参数，全部有默认值 → 旧调用
    方（cli.py / scheduler/jobs.py）行为逐字节不变：
    - `horizon`：覆盖 `cfg["ml"]["label_h"]` 作为本次训练的标签周期 h。用于让
      同一个 `cfg` 依次训出 h=5/10/20 三个模型；缺省 None = 用配置值。
    - `base_version`：复用同一个基础版本号（多周期三个模型共享一个时间戳前缀，
      注册为 `<base>_h5/_h10/_h20`）；缺省 None = 每次新生成。
    - `version_suffix`：追加在版本号尾部（如 "_h5"）。
    - `collect`：可选字典，训练成功后写入该周期在 **held-out test 段**上的打分
      （`{version: {horizon, test, target, metrics}}`），供 multi_horizon 组合
      评估用。缺省 None = 不收集、零额外开销。
    """
    from aiq.common.task_lock import exclusive
    return _run_training_impl(cfg, start=start, end=end, profile=profile,
                              boards=boards, horizon=horizon,
                              base_version=base_version,
                              version_suffix=version_suffix, collect=collect)


def _predict_on(art: ModelArtifact | None, frame: pd.DataFrame | None) -> np.ndarray | None:
    """用**已落盘的部署模型**对任意帧重打分，返回与 frame 逐行对齐的分数数组。

    为什么重新 predict 而不是向 lgb_model.train 要内部数组：① 不改 lgb_model 的
    私有返回结构；② 拿到的是**线上真正会用的分数**（多 seed 平均 / blend /
    校准都在 predict 里），下游评估与实盘口径完全一致。代价是这段时间多一次
    前向（test 段 ≈ 15% 交易日 / collect 场景），可忽略。
    """
    if art is None or not getattr(art, "path", "") or frame is None or frame.empty:
        return None
    try:
        scores = lgb_model.predict(art.path, frame)
    except Exception as e:  # noqa: BLE001
        logger.warning("重打分失败（%s）: %s", art.path, e)
        return None
    return pd.to_numeric(pd.Series(np.asarray(scores)), errors="coerce").to_numpy()


def _cross_label_ic(art: ModelArtifact | None, frame: pd.DataFrame | None,
                    target_col: str) -> tuple:
    """同一批 test 样本上，用**另一套标签**算 IC/ICIR/天数（口径可比用）。

    task-13 要点 2：`ic_test` 在两种模式里各自对**自己的**目标算，跨模式不可直接
    比较（目标分布不同：TB 的左右尾被屏障截断）。因此 TB 模型额外报一份"对**前向**
    标签"的 IC —— 前向模型自己的 ic_test 就是这个口径，两者可以直接并列。
    """
    pred = _predict_on(art, frame)
    if pred is None or target_col not in frame.columns:
        return (None, None, 0)
    return lgb_model._daily_ic_stats(  # noqa: SLF001（同包内的注册指标口径单点）
        frame["date"], pred, frame[target_col].to_numpy())


def _collect_test_predictions(collect: dict, version: str, art: ModelArtifact,
                              test_df: pd.DataFrame, h: int,
                              target_col: str) -> None:
    """把 held-out test 段的打分收集进 `collect`（多周期组合评估用）。"""
    scores = _predict_on(art, test_df)
    if scores is None:
        logger.warning("多周期：%s 的 test 段重打分失败（该周期不参与组合评估）",
                       version)
        return
    frame = test_df[["symbol", "date"]].reset_index(drop=True).copy()
    frame["date"] = frame["date"].astype(str)
    frame["symbol"] = frame["symbol"].astype(str)
    frame["score"] = scores
    tgt = (pd.to_numeric(test_df[target_col], errors="coerce").to_numpy()
           if target_col in test_df.columns else None)
    collect[version] = {"version": version, "horizon": int(h),
                        "test": frame, "target": tgt,
                        "metrics": dict(art.metrics or {})}


@exclusive("train")
def _run_training_impl(cfg: dict | None, start: str | None, end: str | None,
                       profile: str | None = None,
                       boards: list[str] | None = None,
                       horizon: int | None = None,
                       base_version: str | None = None,
                       version_suffix: str | None = None,
                       collect: dict | None = None) -> str:
    """执行训练，返回 model_version。"""
    from aiq.pipeline.progress import write_progress as _wp
    cfg = cfg or load_config()
    # P0（2026-10-23）：分轨训练必须应用该轨的配置覆盖——否则 profiles.<track>.ml
    # 里的 label_industry_neutral / label_min_group / drop_features 全部不生效，
    # 两轨会用同一套基础配置训练（实验被静默抹平，且注册的 metrics 会谎报口径）。
    # 与实盘一致：实盘的子上下文 cfg 就是 profile_cfg(基础, 轨) 的结果。
    if profile:
        try:
            from aiq.profiles import is_legacy, profile_cfg
            if not is_legacy(cfg):
                cfg = profile_cfg(cfg, profile)
                logger.info("分轨配置已合并：profile=%s label_industry_neutral=%s "
                            "label_min_group=%s drop_features=%s",
                            profile,
                            cfg.get("ml", {}).get("label_industry_neutral"),
                            cfg.get("ml", {}).get("label_min_group"),
                            cfg.get("ml", {}).get("drop_features"))
        except Exception as _e:  # noqa: BLE001
            logger.warning("分轨配置合并失败（用基础配置训练）: %s", _e)
    store = SqliteStore(Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()

    def prog(phase: str, pct: int, msg: str, status: str = "running", error: str | None = None):
        _wp(cfg, "train", phase, pct, msg, status=status, error=error)

    prog("准备", 5, "加载训练数据")
    # end 用库内日线的最大交易日（而非 wall-clock 今天）：周末/节假日/盘中
    # 训练窗口自动截止到最近真实数据，避免 train_end_date 声称到"今天"但实际
    # 无当日数据（audit HIGH 同款：freshness 用 wall-clock 会误判）。
    if end is None:
        r = store.query_one("SELECT MAX(trade_date) AS mx FROM daily_bar")
        end = r["mx"] if r and r["mx"] else now().strftime("%Y-%m-%d")
    years = cfg["ml"]["train_years"]
    start = start or (pd.Timestamp(end) - pd.Timedelta(days=365 * years + 30)).strftime("%Y-%m-%d")

    # universe：取库内 instrument（无则用快照代码）
    # 2026-10-30 根治 P0：训练 universe 必须包含**退市股**（按 list_date/delist_date
    # 动态生效），否则训练/验证/回测全部存在幸存者偏差（生产 DB 曾 0 只退市）。
    # 特征按 bars 自然截止到退市日；make_labels 对缺未来 bar 的样本置 NaN（下轮再
    # 加"退市收益"假设）。实盘 universe 仍只取 active（见 stages/universe.py）。
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM instrument WHERE status IN ('active','delisted')")]
    if not symbols:
        try:
            provider = DataProvider()
            symbols = provider.all_symbols()
        except Exception as e:  # noqa: BLE001
            logger.warning("代码表获取失败: %s", e)
    if not symbols:
        raise RuntimeError("无股票池，请先运行 init/抓取脚本")
    # P0（2026-10-22，分轨训练缓存串味）：**特征始终在并集上算，训前再按轨过滤**。
    # 根因：feature_cache_path 只键到 data_version（不含 profile/boards），而
    # compute_features_cached 的输入原本是本轨 bars_by_symbol → 先训 star 写出
    # 只含 534 只的缓存，再训 main 时命中同一缓存 → main 在 star 的特征表上训练，
    # 且没有任何报错。修法：并集算特征（两轨共用一份缓存，只建一次）；下游
    # make_labels/训练只用本轨样本。特征逐股 + 全市场聚合 population，本就与轨
    # 无关（aiq/profiles 设计前提），因此并集口径不改变本轨特征值。
    symbols_all = [str(s) for s in symbols]
    symbols_track = list(symbols_all)          # 本轨（无 boards 时 = 全部）
    # P0-6（2026-10-22 分轨训练）：boards 非空时**训练样本**只保留这些前缀的
    # symbol（688/689=科创板，300/301/302=创业板，其余=主板）。
    if boards:
        _boards = tuple(str(b) for b in boards)
        symbols_track = [s for s in symbols_all if s[:3] in _boards]
        logger.info("分轨训练 boards=%s：训练样本池 %d → %d 只"
                    "（特征仍在 %d 只并集上算，缓存两轨共用）",
                    list(_boards), len(symbols_all), len(symbols_track),
                    len(symbols_all))
        if not symbols_track:
            raise RuntimeError(f"boards={list(_boards)} 过滤后股票池为空")
    _track_set = set(symbols_track)
    logger.info("训练股票池 %d 只（并集 %d 只），窗口 %s ~ %s",
                len(symbols_track), len(symbols_all), start, end)

    bars_by_symbol = _bars_from_store(store, symbols_all, dv)
    if not bars_by_symbol:
        raise RuntimeError("库内无日线数据，请先 scripts/fetch_daily.py 补数")
    # 本轨 bars（只给 make_labels 算前向收益）；并集 bars 保留给行业/市场状态 builder
    track_bars = ({s: b for s, b in bars_by_symbol.items() if s in _track_set}
                  if boards else bars_by_symbol)
    logger.info("有日线的股票 %d 只（本轨 %d 只）", len(bars_by_symbol), len(track_bars))
    prog("数据", 15, f"行情加载完成（并集 {len(bars_by_symbol)} 只 / 本轨 {len(track_bars)} 只）")

    fund_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in bars_by_symbol:
        f = pd.DataFrame(store.query(
            "SELECT * FROM fundamental WHERE symbol=? AND data_version=?",
            (sym, dv)))
        if not f.empty:
            f["announce_date"] = f["announce_date"].astype(str)
            fund_by_symbol[sym] = f.sort_values("announce_date")

    # 指数相对特征（沪深300，as-of，全历史供增量缓存）
    idx_rows = store.load_bars("000300", dv)
    index_bars = None
    if len(idx_rows) >= 100:
        index_bars = pd.DataFrame(idx_rows)
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    # 行业映射（P1-7；数据源不可用时为空，特征管线自动降级）
    from aiq.data.industry import load_industry_map
    industry_map = load_industry_map(store)
    # 情绪快照（P1-10）：历史回填后训练特征含情绪列，与实盘列集一致
    # P（2026-10-22，E 报告 §6 OOM/耗时）：全表加载一次即可（单次 ≈53s / +5GB 量级），
    # 旧实现 build_market_state 与 compute_features_cached 各调一次 = 双倍成本。
    from aiq.features.pipeline import load_sentiment_by_date
    sentiment_by_date = load_sentiment_by_date(store)
    # 特征增量缓存（P：全历史原始特征 + 每日增量追加；情绪/横截面读取时后处理，
    # 情绪回填无需删缓存；改特征代码自动失效（缓存键含 mtime））
    from aiq.features.pipeline import (build_market_state, compute_features_cached,
                                       feature_cache_path)
    cache_file = feature_cache_path(cfg["paths"]["data_dir"], dv)
    # 审计 B P0-2：行业/市场状态类特征必须用**全市场** population（实盘同口径）。
    # 并集算特征后 bars_by_symbol 本身就是全市场（active instrument 全量），
    # 三处 builder 直接吃它——不再额外做 slim 重建（并集 bars 已在内存，
    # 复制一份只会把峰值再抬数 GB）。
    logger.info("特征 population：%d 只（全市场并集，与实盘 stages/features.py 同口径）",
                len(bars_by_symbol))
    # P：市场状态表（牛熊 regime 特征；训练用全市场日线宽度，as-of）
    market_state = build_market_state(index_bars, bars_by_symbol=bars_by_symbol,
                                      sentiment_by_date=sentiment_by_date)
    # P（2026-08-13 补估值数据）：逐日估值（pe/pb/ps/换手率）接入特征——
    # fundamental 表 pe/pb 历史全 NULL，估值维度缺失；baostock 免费补。
    # P（2026-10-22，E 报告 §6 OOM）：无窗口的 load_valuation_many 对全市场返回
    # 656 万行，是生产 OOM 的直接原因——训练只用到 start 之后（+400 自然日回看，
    # 覆盖估值 ffill/分位的前置窗口），故按窗口取数；end 之后的行也用不到。
    valuation_by_symbol: dict[str, pd.DataFrame] = {}
    try:
        _val_start = (pd.Timestamp(start) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
        val_rows = store.load_valuation_many(list(bars_by_symbol.keys()), dv,
                                             start=_val_start, end=end)
        for sym, rows in val_rows.items():
            if rows:
                valuation_by_symbol[sym] = pd.DataFrame(rows)
    except Exception as _e:  # noqa: BLE001
        logger.warning("估值数据加载失败（估值特征全 NaN）: %s", _e)
    logger.info("估值数据覆盖 %d 只（共 %d 只）", len(valuation_by_symbol),
                len(bars_by_symbol))
    # P：特征并行（ml.feature_workers>1 时进程池；本机 0=串行，远程大内存启用）
    _fw = int(cfg["ml"].get("feature_workers", 0) or 0)
    # P（2026-08-21 M4 行业动量）：审计 B P0-2——population 必须是全市场并集，
    # 与实盘 FeatureStage 的 store 全市场查询同口径；分轨训练不得只用本轨 bars。
    from aiq.features.pipeline import build_industry_momentum
    ind_mom = build_industry_momentum(bars_by_symbol, industry_map)
    logger.info("行业动量字典: %d 个交易日", len(ind_mom))
    # P（2026-08-24 行业状态特征）：资金流（E 盘深历史 2021-07 起）+ 估值长表
    # → 行业聚合状态（flow 强度/NEWHIGH 占比/RSI 中位/PB 分位）。全市场同口径。
    from aiq.features.pipeline import build_industry_state
    import time as _tm2; _T0 = _tm2.perf_counter()  # 分段计时起点

    try:
        _ff = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, main_net, amount FROM fund_flow_daily"))
    except Exception as _e:  # noqa: BLE001
        logger.warning("资金流长表加载失败（flow 特征全 NaN）: %s", _e)
        _ff = None
    try:
        # 2026-10-25：**必须按 data_version 过滤**。切 v2 时把 daily_valuation
        # 从 v1 复制到 v2（两张表内容与复权基准无关），此后同一 (trade_date,
        # symbol) 会有 v1/v2 两条 → build_industry_state 的 pivot 直接报
        # "Index contains duplicate entries, cannot reshape"（实测训练崩溃）。
        _pv = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, pb_mrq FROM daily_valuation "
            "WHERE pb_mrq IS NOT NULL AND data_version=?",
            (registry.current_data_version(),)))
    except Exception as _e:  # noqa: BLE001
        logger.warning("估值长表加载失败（pb 分位特征全 NaN）: %s", _e)
        _pv = None
    try:
        _cu = pd.DataFrame(store.query(
            "SELECT trade_date, symbol, close FROM commodity_daily"))
    except Exception as _e:  # noqa: BLE001
        logger.warning("商品期货表加载失败（铜动量特征全 NaN）: %s", _e)
        _cu = None
    # ===================================================================
    # 2026-10-27：**分段计时**。训练全流程 ~85 分钟，但不知道花在哪一段：
    # 数据加载（串行）/ build_industry_state（串行）/ 特征计算（可并行）/ 训练本身。
    # 在优化任何东西之前先测量 —— 避免"凭直觉改并行"（而串行是当初为
    # Windows 16GB 本机防 OOM 特意设的，见 pipeline.py:1497）。
    # 纯日志，不改变任何行为。
    # ===================================================================
    import time as _tm
    _t_stage = {"start": _tm.perf_counter()}
    logger.info("[耗时] 数据加载完成: %.1fs（bars=%d 只, fund=%d, val=%d, sent=%d 日）",
                _t_stage["start"] - _T0,
                len(bars_by_symbol), len(fund_by_symbol),
                len(valuation_by_symbol or {}), len(sentiment_by_date or {}))
    _t1 = _tm.perf_counter()
    ind_state = build_industry_state(bars_by_symbol, industry_map, _ff, _pv, _cu)
    logger.info("[耗时] build_industry_state: %.1fs（%d 个交易日）",
                _tm.perf_counter() - _t1, len(ind_state))
    logger.info("行业状态字典: %d 个交易日", len(ind_state))
    features = compute_features_cached(bars_by_symbol, fund_by_symbol, cache_file,
                                       index_bars=index_bars, industry_map=industry_map,
                                       sentiment_by_date=sentiment_by_date,
                                       market_state_by_date=market_state,
                                       valuation_by_symbol=valuation_by_symbol,
                                       industry_momentum_by_date=ind_mom,
                                       industry_state_by_date=ind_state,
                                       feature_version="train", workers=_fw or None)
    logger.info("[耗时] 特征表构建: %.1fs（%d 行 x %d 列，缓存 %s）",
                _tm.perf_counter() - _t1 - 0, len(features),
                len(features.columns),
                "命中" if Path(cache_file).exists() else "新建")
    logger.info("特征表 %d 行 x %d 列（缓存 %s）", len(features),
                len(lgb_model.feature_columns(features)),
                "命中" if Path(cache_file).exists() else "新建")
    if features.empty:
        raise RuntimeError("特征表为空")
    # =====================================================================
    # 额外因子（2026-10-23）：**缓存后置**增强，不改变缓存指纹
    # =====================================================================
    # 为什么不写进 features/pipeline.py：`feature_cache_path()` 的键含 pipeline.py
    # 等源文件的 mtime，任何编辑都会让已建缓存（服务器上 ~1 小时）立刻作废。
    # 放在这里可以由 `ml.extra_factors` 逐因子开关，在同一份缓存上做 A/B；
    # 未配置时该函数**原样返回**（零成本、行为逐字节不变）。
    _extra = (cfg.get("ml") or {}).get("extra_factors") or []
    if _extra:
        from aiq.features.extra_factors import add_extra_factors
        _ncol_before = features.shape[1]
        features = add_extra_factors(features, cfg, store)
        logger.info("额外因子生效 %s：列数 %d → %d", _extra, _ncol_before,
                    features.shape[1])
    # P0（2026-10-22，分轨训练缓存串味）：并集特征表只用于建缓存；**训练样本**
    # 在这里按轨过滤（含标签窗口外的行也一并裁掉），之后 make_labels/切分/训练
    # 全部只见本轨股票。
    if boards:
        _before = len(features)
        features = features[features["symbol"].astype(str).isin(_track_set)]\
            .reset_index(drop=True)
        logger.info("按轨过滤训练样本：%d → %d 行（profile=%s）",
                    _before, len(features), profile or "-")
        if features.empty:
            raise RuntimeError(f"按轨 {profile or boards} 过滤后特征表为空")
    prog("特征", 30, f"特征表 {len(features)} 行 x {len(lgb_model.feature_columns(features))} 列")

    bt = cfg["backtest"]
    cost_rate = 2 * bt["commission_rate"] + bt["stamp_tax_rate"] + 2 * bt["slippage"]
    # P1（2026-10-23 修复，多周期 wire 的一个真实缺陷）：标签周期必须与切分/
    # purge/注册用的周期**同一个 h**。旧实现 `make_labels(..., cfg["ml"]["label_h"])`
    # 恒用配置值，而切分用的是 `int(horizon or cfg["ml"]["label_h"])` —— 于是
    # `run_training(horizon=5)` 训出来的 `_h5` 模型，标签其实还是 h=20 的
    # （只有 purge 边界和注册 metrics.label_h 变成了 5）。后果：多周期
    # [5,10,20] 实际是"同一个 20 日标签训三遍，只是切分边界不同"，且注册的
    # label_h 会**谎报**周期。现在 h 只在这里算一次，下游全部复用它。
    _cfg_h = int(cfg["ml"]["label_h"])
    h = int(horizon or _cfg_h)
    if h != _cfg_h:
        logger.info("多周期训练：h=%d（覆盖配置 ml.label_h=%d）", h, _cfg_h)
    # 2026-10-26：max_abs_ret 可配置（ml.label_max_abs_ret），用于 A/B 验证
    # "保留极端收益样本是否伤害 rank IC"。缺省 0/None = h 自适应公式。
    labeled = make_labels(features, track_bars, h,
                          cfg["ml"]["label_threshold"], cost_rate=cost_rate,
                          max_abs_ret=(cfg.get("ml", {}) or {}).get(
                              "label_max_abs_ret"))
    # P（2026-08-07 性能 + HuntPipeline 修复）：训练前释放特征大帧（5.9M×109
    # float32 ≈ 2.5GB）——训练峰值由分块 scaler + 后处理原地化控制后，features
    # 驻留仍是 16GB 机器 OOM 的边际压力。
    del features
    import gc as _gc
    _gc.collect()
    # =====================================================================
    # 标签模式（2026-10-23，task-13）：模型优化的目标必须与真实退出规则一致
    # =====================================================================
    # 现状错配：标签是"持有满 h 天不动"的收益，而实盘退出是"止损 + 20% 移动
    # 止盈 + time_stop_days 时间止损"——真实持仓的右尾被止盈截断、左尾被止损
    # 截断，模型在优化一个与可实现收益分布不同的目标。
    #
    # `ml.label_mode`：
    #   forward（默认）→ 现行前向收益标签，**逐字节不变**（回归锁见
    #                    tests/test_label_mode.py::test_forward_mode_byte_identical）；
    #   triple_barrier → `labels.triple_barrier_target` 生成的三屏障实现收益。
    #
    # ## 二值化 vs 三分类：选择继续用 binary_median 二值化，三个理由
    # ① **一次只改一个变量**（A/B 可归因）。fit_labels=binary_median 是生产已
    #    验证形态（逐日 IC +27% vs 回归）。改用三类要同时改 lgb_model 的
    #    objective / predict_proba / 早停 feval / 质量门 auc_fit 四处，届时无法
    #    判断 IC 变化来自"退出规则"还是"目标形态"。
    # ② **auc_fit 的同源约束自动成立**（今天刚踩过的坑：用绝对收益 AUC 去判
    #    行业中性模型，误拒 6 小时重训）。保持二值化 → 质量门拿到的仍是"模型
    #    真正拟合的那个二值标签"的 AUC；三分类则要换成多分类 AUC，门的语义要
    #    重定，风险与收益不成比例。
    # ③ **三类信息已被二值标签部分编码**：ret_tb 左右尾被屏障截断，二值化阈值
    #    落在分布中位附近 → "先触下轨"的样本几乎不可能高于同(行业)中位数。
    # 三类标签 label_tb / barrier_tb 仍照常产出并写入注册 metrics 的分布，留给
    # meta-labeling（task-14）与将来的三分类实验复用，不必重算路径。
    #
    # ## 按轨屏障参数（在哪个键上覆盖）
    # 屏障参数**只从 cfg["ml"] 读**——而 `_run_training_impl` 开头已经用
    # `aiq.profiles.profile_cfg` 把 `profiles.<轨>.ml` 深合并进来了，所以按轨
    # 覆盖的落点就是 config.yaml 里：
    #     profiles:
    #       star: {ml: {triple_barrier_up: 0.20, triple_barrier_dn: 0.12}}
    #       main: {ml: {triple_barrier_up: 0.20, triple_barrier_dn: 0.08}}
    # 与两轨风控的 stop_loss_pct（科创 12% / 主板 8%）对齐；上轨 20% 对应
    # 移动止盈的幅度（注意：真实规则是**移动**止盈，三屏障是**固定**价位，属于
    # 一阶近似——路径依赖的移动止盈不在本次范围内，已在报告里标注）。
    _label_mode = str(cfg.get("ml", {}).get("label_mode", "forward") or "forward")
    if _label_mode not in ("forward", "triple_barrier"):
        logger.warning("未知 ml.label_mode=%r（回退 forward）", _label_mode)
        _label_mode = "forward"
    _tb_target_col: str | None = None
    _tb_meta: dict | None = None
    if _label_mode == "triple_barrier":
        from aiq.ml.labels import triple_barrier_target
        _tb_up = float(cfg["ml"].get("triple_barrier_up", 0.10))
        _tb_dn = float(cfg["ml"].get("triple_barrier_dn", 0.08))
        _tb_target_col, _tb_meta = triple_barrier_target(
            labeled, track_bars, h=h, up=_tb_up, dn=_tb_dn,
            cost_rate=cost_rate,
            industry_neutral=bool(cfg["ml"].get("label_industry_neutral", False)))
        logger.info(
            "三屏障标签接线：up=%.2f dn=%.2f cost=%.4f h=%d → 目标列 %s"
            "｜有效 %.1f%%（up/dn/both/time = %.1f%%/%.1f%%/%.2f%%/%.1f%%）"
            "｜三类 label 分布 %s",
            _tb_up, _tb_dn, cost_rate, h, _tb_target_col,
            _tb_meta["valid_share"] * 100,
            *[_tb_meta["barrier_share"].get(k, 0.0) * 100
              for k in ("up", "dn", "both", "time")],
            _tb_meta["label_share"])
    # 行过滤：两种模式都要求"该模式的收益标签非空"。TB 模式额外会丢入场 bar
    # 停牌、窗口内跳变的样本（与前向口径的丢弃集合只在"停牌入场"上不同）。
    _row_filter_col = ("ret_tb_excess" if _label_mode == "triple_barrier"
                       else "ret_fwd_excess")
    labeled = labeled[labeled[_row_filter_col].notna()].reset_index(drop=True)
    # P（2026-08-24 行业编码实验）：ml.drop_features——训练前剔除指定特征列。
    # 背景：f_industry_code 以 17% gain 排第一，学到的是"训练窗口行业贝塔的
    # 过去式"（不可外推，主线切换期系统性看反）。cat_cols/scaler_cols 均按
    # "列存在才生效"自适应，推理 predict 按模型 cols 容错——无需配套改动。
    # 2026-10-27（t2 审计 B8）：读取逻辑抽到 _feature_drop_list（纯函数，可单测
    # profile 覆盖）；这里只负责日志与真实删列。drop_features_extra 的语义：
    # 在轨级 drop_features 之上再裁（作用于缓存之后 → 不改缓存指纹，可同缓存 A/B）。
    _drop = _feature_drop_list(cfg, labeled.columns)
    _extra_n = len([c for c in (cfg.get("ml", {}).get("drop_features_extra") or [])
                    if c in labeled.columns])
    if _extra_n:
        logger.info("drop_features_extra 生效（%d 列，profile 覆盖后）", _extra_n)
    # 2026-10-28：f_industry_code 是标签分组键，**不能**在这里物理删除
    # （否则行业中性化/秩标签静默退化，见 _split_late_drop 文档与 020803 事故）。
    _drop, _late_drop = _split_late_drop(_drop)
    if _drop:
        labeled = labeled.drop(columns=_drop)
        logger.info("drop_features 生效，剔除 %d 列: %s", len(_drop), ",".join(_drop))
    if _late_drop:
        logger.info("drop_features 含标签分组键 %s：保留到标签生成完毕、切分前再剔除",
                    ",".join(_late_drop))
    # P（2026-08-10 Alpha v2 路线 Experiment 1）：市值中性标签——每日截面
    # OLS（ret_fwd_excess ~ market_cap）残差作为训练目标。实证：原模型
    # 市值中性 IC=0.0000（全部预测力来自小市值暴露）——残差化后模型只能
    # 学市值外信息（真正 alpha 候选）。配置 ml.residual_neutral_size=true 启用。
    # task-13：TB 模式下 base 是 ret_tb_excess（不是 ret_fwd_excess），这条实验
    # 是**前向标签**的伴随项——在 TB 模式下跳过并告警，避免把 TB 的收益分布
    # 混进一个按前向收益标定的残差化里（两件事叠加会让 A/B 无法归因）。
    _target_col = _tb_target_col or "ret_fwd_excess"
    if _label_mode != "forward" and bool(
            cfg.get("ml", {}).get("residual_neutral_size", False)):
        logger.warning("label_mode=%s：residual_neutral_size 是前向标签的伴随实验，"
                       "本模式跳过（避免两个变量叠加）", _label_mode)
    # 2026-10-26：`_neutral_cols` 需在旧 residual_neutral_size 块之前定义
    # （旧块的守卫引用了它；此前移动代码块导致 UnboundLocalError）。
    # 2026-10-26 复核（第 3 轮）：记录"是否做过行业中性化"的**显式标记**。
    # 旧实现靠目标列名反推（ret_fwd_ind_neutral），而残差中性化后目标列叫
    # ret_fwd_neutral → 被判成"非行业中性"，两个后果：
    #   ① 注册指标 label_industry_neutral 谎报 False；
    #   ② **二值化分组退化成全市场**（本该按 (date, 行业) 分组）——功能性错误。
    _did_ind_neutral = False
    _neutral_cols = [str(c) for c in (cfg.get("ml", {}).get("residual_neutral_cols") or [])]
    _neutral_cols = [c for c in _neutral_cols if c in labeled.columns]

    # 2026-10-26 复核（第 2 轮）：旧的 residual_neutral_size 分支与
    # residual_neutral_cols 重复，且整块位置在行业中性块**之前** —— 它写出的
    # ret_fwd_neutral 会被行业中性无条件覆盖（与上一轮修掉的动量分支同一个
    # 目标覆盖 bug，只是发生在另一条分支上）。审计明确指出"旧市值分支仍有遗漏"。
    # 现在统一：开关为真时等价于 residual_neutral_cols=["f_market_cap_log"]，
    # 交由**行业中性之后**的统一块处理，保证市值中性作用在行业中性残差之上，
    # 而不是被丢弃。旧分支的"同时删市值特征"也由统一块负责。
    if not _neutral_cols and bool(
            (cfg.get("ml") or {}).get("residual_neutral_size", False)):
        _neutral_cols = [c for c in ("f_market_cap_log",) if c in labeled.columns]
        if _neutral_cols:
            logger.info("residual_neutral_size=true → 转为 residual_neutral_cols=%s"
                        "（在行业中性之后执行）", _neutral_cols)

    # P（2026-08-25 行业中性标签·两层架构 P1）：按 (日期, 行业) 对超额收益去均值，
    # 训练目标变为"个股相对行业的 alpha"。根因链（Codex 第一性原理诊断实证）：
    # 行业间方差占目标方差 ~22%，静态 f_industry_code 因此成为标签代理
    # （电子滞涨霸榜/有色+19%被压制实锤）——行业轮动期系统性看反。中性化后：
    #   - f_industry_code 保留（不再能拟合行业涨跌，只学行业内因子交互）
    #   - 行业轮动的暴露交给配额层（每行业≤2）+ 偏离监控，不写进标签
    # 单股行业 alpha≡0（无行业内信息，自然退化）；下游 top_k+配额零改动。
    # task-13：TB 模式的中性化已在 `labels.triple_barrier_target` 内完成（同一个
    # `label_industry_neutral` 开关、同一套 (date, 行业) 去均值口径），此处**必须
    # 跳过**——否则会用 ret_fwd_excess 覆盖掉 TB 的目标（变成"TB 却没学 TB"）。
    # B7（2026-10-27 t2 审计）：板块感知行业中性化开关（默认 false = 旧口径）。
    # 全 A 股训练下同一 f_industry_code 组混着 20cm(star/gem) 与 10cm(main)；
    # true 时分组键升级为 (date, board, industry)，board 由 symbol 前缀静态映射。
    _board_neutral = bool((cfg.get("ml") or {}).get("label_board_neutral", False))
    _want_ind_neutral = bool(
        (cfg.get("ml") or {}).get("label_industry_neutral", False))
    if (_label_mode == "forward" and _want_ind_neutral
            and "f_industry_code" not in labeled.columns):
        # 2026-10-28：拒绝静默降级。旧行为是"条件不满足 → 直接跳过"，日志无
        # error，指标却记 target=ret_fwd_excess —— 020803 就是这么被当成
        # "行业中性模型"记进注册表的。这里明确告警，并在指标里如实标 False。
        logger.error("label_industry_neutral=true 但 f_industry_code 不在样本表"
                     "（分组键丢失，可能被 drop_features 提前删除/行业数据缺失）"
                     " → 行业中性化被跳过，目标将退回 ret_fwd_excess！")
    if _label_mode == "forward" and _want_ind_neutral \
            and "f_industry_code" in labeled.columns:
        _ind_grp = ["date", "f_industry_code"]
        if _board_neutral and "symbol" in labeled.columns:
            from aiq.ml.labels import board_values as _board_values
            labeled["_board_grp"] = _board_values(labeled["symbol"].to_numpy())
            _ind_grp = ["date", "_board_grp", "f_industry_code"]
            logger.info("板块感知行业中性化：分组键 = %s", "+".join(_ind_grp))
        labeled["ret_fwd_ind_neutral"] = (
            labeled["ret_fwd_excess"]
            - labeled.groupby(_ind_grp)["ret_fwd_excess"].transform("mean"))
        _n_valid = int(labeled["ret_fwd_ind_neutral"].notna().sum())
        logger.info("行业中性标签生成: %d 行（占比 %.1f%%，目标列 ret_fwd_ind_neutral）",
                    _n_valid, _n_valid / max(len(labeled), 1) * 100)
        _target_col = "ret_fwd_ind_neutral"
        _did_ind_neutral = True
    # ⚠️ 本块**必须在行业中性之后**执行。
    # 2026-10-26 复核发现的真实 bug：初版放在行业中性块之前，
    # 而生产 label_industry_neutral=True 使 L761 无条件把 _target_col 覆盖成
    # ret_fwd_ind_neutral —— 中性化目标被丢弃，但特征删除保留下来。
    # 于是 mom_neutral/sz_mom_neutral 实验实际只测了"删特征"，
    # 结论（动量中性化更差）**无效**。现在改为在行业中性目标上再残差化。
    # 2026-10-26 扩展：`ml.residual_neutral_cols` —— 对**任意特征列**做逐日截面
    # 残差化（泛化自原 residual_neutral_size 的"只对市值"）。
    # 动机（当日重大发现）：模型与近 60 日涨跌相关 −0.434（学反转），而 2026-08
    # 之后市场切换到强势股抱团 → 模型系统性做空动量（34 日统计：涨停股的模型分位
    # 中位仅 29.7%，38.4% 落在最低 20% 档，p=0.0000）。把动量成分从标签里剥离，
    # 才能知道模型的"纯 alpha"还剩多少、以及风格切换时会不会反向亏损。
    # 兼容：未配置时（空列表）行为与旧实现完全一致。
    if _label_mode == "forward" and _neutral_cols:
        try:
            labeled["ret_fwd_neutral"] = np.nan
            _resid_ok = 0
            for _dt, _g in labeled.groupby("date"):
                _sub = {"y": pd.to_numeric(_g[_target_col], errors="coerce")}
                _bad = False
                for _nc in _neutral_cols:
                    _v = pd.to_numeric(_g[_nc], errors="coerce")
                    if _nc.startswith("f_market_cap"):
                        _v = np.log1p(_v)
                    _sub[_nc] = _v
                    if _v.notna().sum() < 30:
                        _bad = True
                if _bad:
                    continue
                _df = pd.DataFrame(_sub).dropna()
                if len(_df) < 30:
                    continue
                _X = np.column_stack([np.ones(len(_df))] +
                                     [_df[c].to_numpy() for c in _neutral_cols])
                _y = _df["y"].to_numpy()
                _beta, *_ = np.linalg.lstsq(_X, _y, rcond=None)
                labeled.loc[_df.index, "ret_fwd_neutral"] = _y - _X @ _beta
                _resid_ok += 1
            _n = int(labeled["ret_fwd_neutral"].notna().sum())
            logger.info("中性化标签生成（中性列=%s）: %d 行（%.1f%%），覆盖 %d 天",
                        _neutral_cols, _n, _n / len(labeled) * 100, _resid_ok)
            if _n > len(labeled) * 0.5:
                _target_col = "ret_fwd_neutral"
                # 删掉被中性化的特征列（与残差标签双保险，防模型再学回去）
                _drop_nc = [c for c in labeled.columns
                            if c in _neutral_cols and c not in ("f_market_cap",)]
                if _drop_nc:
                    labeled = labeled.drop(columns=_drop_nc)
                    logger.info("中性化后删除特征列: %s", _drop_nc)
        except Exception as _e:  # noqa: BLE001
            logger.warning("中性化标签失败（回退 ret_fwd_excess）: %s", _e)
    if _label_mode == "triple_barrier":
        assert _target_col in labeled.columns, (
            f"TB 目标列 {_target_col} 不在样本表中（labels.triple_barrier_target 未生效）")
        assert _target_col.startswith("ret_tb"), _target_col
    # =====================================================================
    # A 方案（2026-10-23 第一性原理）：label_transform —— 保留幅度的秩变换
    # =====================================================================
    # 放在"目标列已确定"之后，因此对 forward / triple_barrier / 行业中性 /
    # 市值中性 全部口径统一生效，A/B 时只变这一个变量。
    #
    # 分组键**跟随标签口径**（与 2026-10-23 修的 binary_median 分组键同一原则）：
    #   - 行业中性标签 → 按 (date, f_industry_code) 组内取秩（只比同行业对手）
    #   - 市场中性标签 → 按 date 组内取秩（比全市场对手）
    # 秩百分位再居中到 [-0.5, +0.5]：分布均匀有界 → MSE 回归不再被肥尾劫持，
    # 同时完整保留排序信息（秩是排序的充分统计量）。
    _label_transform = str(cfg.get("ml", {}).get("label_transform", "raw") or "raw")
    # 变换前的目标列名：`_label_ind_neutral`（指标上报）必须看它，否则 rank_pct
    # 把目标改名成 ret_rank_pct 后，行业中性会被误报成 False。
    _pre_transform_target_col = _target_col
    if _label_transform not in ("raw", "rank_pct"):
        logger.warning("未知 ml.label_transform=%r（回退 raw）", _label_transform)
        _label_transform = "raw"
    if _label_transform == "rank_pct":
        _fit_labels_now = str(cfg["ml"].get("fit_labels", "continuous"))
        if _fit_labels_now != "continuous":
            logger.warning(
                "label_transform=rank_pct 但 fit_labels=%s：对秩再做中位数二值化等价于"
                "只取符号，与 raw 二值化近乎等价（本次改动可能几乎无效果）", _fit_labels_now)
        _ind_neutral_now = bool(cfg.get("ml", {}).get("label_industry_neutral", False))
        _grp = (["date", "f_industry_code"]
                if (_ind_neutral_now and "f_industry_code" in labeled.columns) else ["date"])
        # B7（2026-10-27 t2 审计）：板块感知中性化时秩变换也要用同一分组键，
        # 否则"行业中性标签 + 全市场秩"会把板块/行业尺度混回去（口径不一致）。
        if (_board_neutral and _ind_neutral_now
                and "_board_grp" in labeled.columns):
            _grp = ["date", "_board_grp", "f_industry_code"]
        _src = pd.to_numeric(labeled[_target_col], errors="coerce")
        # 组内最小样本：**必须复用 ml.label_min_group**（主板 5 / 科创 3），
        # 不能硬编码。原因：科创轨按 (日期, 行业) 分组时行业内中位仅 **4 只**，
        # 若门槛设 20 会把几乎全部样本变 NaN → 该变体静默废掉（2026-10-23
        # 由 test_label_transform_rank_pct_runs_end_to_end 抓到）。
        # 下限取 3：组内 1~2 只时秩百分位只取 {1.0, 0.5} 两个值，等于常数，无信息。
        _min_grp = max(3, int(cfg.get("ml", {}).get("label_min_group", 5) or 5))
        _rank = labeled.groupby(_grp)[_target_col].rank(pct=True, method="average")
        _cnt = labeled.groupby(_grp)[_target_col].transform("count")
        _rank = _rank.where(_cnt >= _min_grp)     # 组内不足 → NaN，由下游 dropna
        labeled["ret_rank_pct"] = _rank - 0.5
        _n_rk = int(labeled["ret_rank_pct"].notna().sum())
        logger.info("秩标签生成: %d 行（占比 %.1f%%，分组=%s，组内最小 %d，"
                    "目标列 ret_rank_pct，范围 [-0.5,+0.5]）", _n_rk,
                    _n_rk / max(len(labeled), 1) * 100, "+".join(_grp), _min_grp)
        _drop_share = 1 - _n_rk / max(len(labeled), 1)
        if _drop_share > 0.30:
            logger.warning("秩标签丢弃 %.1f%% 的样本（组内 < %d 只）——若这是科创轨，"
                           "检查 label_min_group 是否设得过高", _drop_share * 100, _min_grp)
        _target_col = "ret_rank_pct"
        del _src, _rank, _cnt
    # B7：临时板块列用完即丢（lgb_model 的二值化会按 symbol 前缀自行推导 board，
    # 不需要它进特征/样本表；避免 object 列在 500 万行样本表上白占内存）。
    if "_board_grp" in labeled.columns:
        labeled = labeled.drop(columns=["_board_grp"])
    # P（2026-08-09 参照 qlib instruments）：训练剔除 ST——实盘 universe
    # exclude_st=true，训练含 ST 造成训练-推理分布不匹配（ST 涨跌停 5%、
    # 不可交易）；instrument.is_st 为历史静态标记（近似）。
    try:
        _st = {str(r["symbol"]) for r in store.query(
            "SELECT symbol FROM instrument WHERE is_st=1")}
        if _st:
            _before = len(labeled)
            labeled = labeled[~labeled["symbol"].astype(str).isin(_st)]\
                .reset_index(drop=True)
            logger.info("训练剔除 ST 样本 %d 行（剩 %d）", _before - len(labeled), len(labeled))
    except Exception as _e:  # noqa: BLE001
        logger.warning("ST 过滤失败（继续全量）: %s", _e)
    # P（2026-08-09）：训练数据限定"数据全的股票"（上市久/行情完整）——实证：
    # 全量 5533 只（含次新/北交所/小票）cv IC≈0（信号被噪声稀释），同参数
    # 子样本（800 只大票）valid IC +0.056——训练-实盘 universe 分布匹配。
    try:
        _min_rows = int(cfg.get("ml", {}).get("train_min_bars", 1500))
        # 2026-10-26 审计 P1-1 修复：旧查询有三处缺陷
        #   ① 缺 data_version 过滤 —— v1/v2 同一份行情被**重复计数**。
        #      实证：001222 的 v1/v2 各 1011 行，合计 2022 通过 1500 门槛，
        #      而任何单一版本都不足；复制一份数据成第二版本就能改变训练股票池。
        #   ② 缺截至日过滤 —— 用"今天累计历史"决定"过去是否入样"，
        #      产生回溯资格（未来数据参与历史入样筛选）。
        #   ③ 显式绑定当前 data_version，与训练实际读取的版本一致。
        _long = {str(r["symbol"]) for r in store.query(
            "SELECT symbol FROM daily_bar "
            "WHERE data_version=? AND trade_date<=? GROUP BY symbol "
            f"HAVING COUNT(*) >= {_min_rows}", (dv, end))}
        if _long:
            _before = len(labeled)
            labeled = labeled[labeled["symbol"].astype(str).isin(_long)]\
                .reset_index(drop=True)
            logger.info("训练限定完整行情股票: %d → %d 行（>=%d 根）",
                        _before, len(labeled), _min_rows)
    except Exception as _e:  # noqa: BLE001
        logger.warning("行数过滤失败（继续全量）: %s", _e)
    # 增量缓存覆盖全历史 → 按训练窗口切分（旧逻辑由取数窗口隐式完成）
    _all_dates = sorted(labeled["date"].unique())
    _win = [d for d in _all_dates if start <= str(d) <= end]
    if len(_win) < len(_all_dates):
        labeled = labeled[labeled["date"].isin(_win)].reset_index(drop=True)
    logger.info("带标签样本 %d 行（窗口 %s ~ %s）", len(labeled), start, end)
    prog("标签", 40, f"带标签样本 {len(labeled)} 行")

    # P0-2（2026-10-22）：**三段切分 train / valid / test**。
    # 旧实现只有 train(80%)/valid(20%)，且这份 valid 同时承担：早停选树数、
    # 报 ic_valid、算 AUC、拟合校准器——"早停集 = 报告集"，报告 IC 系统性上偏。
    # 新口径：valid 只做早停/树数选择/校准（"选择集"）；test 段不参与任何训练、
    # 早停、校准，只在训练结束后预测一次，写 ic_test/icir_test/test_days。
    # 比例 70/15/15（5 年窗口 ≈ valid/test 各 ~9 个月），边界各 purge h 日。
    # 多周期（2026-10-23）：h 由调用方 `horizon` 覆盖——每个 h 走**完整**的一套
    # 切分/训练/注册（标签、purge 边界、test 段起止都随 h 变），不做跨 h 共享。
    _cfg_h = int(cfg["ml"]["label_h"])
    h = int(horizon or _cfg_h)
    if h != _cfg_h:
        logger.info("多周期训练：h=%d（覆盖配置 ml.label_h=%d）", h, _cfg_h)
    dates = sorted(labeled["date"].unique())
    _n_dates = len(dates)
    _cut1 = max(int(_n_dates * 0.70), 1)
    _cut2 = max(int(_n_dates * 0.85), _cut1 + 2)
    train_dates = set(dates[:max(_cut1 - h, 1)])
    valid_dates = set(dates[_cut1 + h:max(_cut2 - h, _cut1 + h + 1)])
    test_dates = set(dates[_cut2 + h:])
    # 2026-10-28：标签分组键（f_industry_code）**不在这里删**——它还要给
    # lgb_model.train 内部的 binary_median 分组用（train_df 里保留样本表列）。
    # 通过 feature_exclude=_late_drop 只把它从"模型特征列"里剔掉，
    # 既满足 drop_features 意图，又不会把标签分组键弄丢（见 _split_late_drop）。
    train_df = labeled[labeled["date"].isin(train_dates)]
    valid_df = labeled[labeled["date"].isin(valid_dates)]
    test_df = labeled[labeled["date"].isin(test_dates)]
    if valid_df.empty or train_df.empty:
        raise RuntimeError("切分后训练/验证集为空")
    if test_df.empty:
        logger.warning("test 段为空（交易日 %d，窗口过短），ic_test 不可用", _n_dates)
    prog("训练", 50, f"时序切分完成（训练 {len(train_df)} / 验证 {len(valid_df)} "
                     f"/ 测试 {len(test_df)} 行）")
    logger.info("三段切分：train %d 行(%d 日) / valid %d 行(%d 日) / test %d 行(%d 日)"
                "——valid 只做早停选树数与校准，test 只报诚实样本外",
                len(train_df), len(train_dates), len(valid_df), len(valid_dates),
                len(test_df), len(test_dates))

    import json as _json
    params = dict(cfg["ml"]["lgb_params"])
    # 2026-10-27 修复（**第 5 个 no-op**）：`cfg["ml"]["seed"]` 此前**从未被使用**
    # —— lgb_model.train 里 `base_seed = params.pop("seed", 42)`，而 params 只来自
    # `lgb_params`，于是所有训练固定 seed=42。
    # 后果：同一份数据 + 同一份配置的多次训练**完全确定性**
    # （实测 fixed_base/fixed_b/fixed_c 的 ic/icir/auc/best_iter 全等，
    #   用 `--set ml.seed=43` 重训的 fixed_s43 也完全一致）。
    # 这使得"多次重跑凑三版本集成"无效 —— 三个成员是同一个模型。
    # 修法：把 `ml.seed` 注入 lgb_params（已显式给出 seed 时以 lgb_params 为准）。
    # 2026-10-27 修复（Codex 联合验收 P1-4）：上一版用 `setdefault`，但生产
    # 配置里 `ml.lgb_params.seed=42` **已存在** → 顶层 `ml.seed` 永远不生效
    # （`--set ml.seed=43` 实测最终仍是 42，训练空跑）。
    # 新语义：**显式设置的顶层 ml.seed 覆盖 lgb_params.seed**；未设置则用
    # lgb_params.seed（再退 42）。这样"换 seed 产生新成员"的意图才成立。
    _top_seed = (cfg.get("ml") or {}).get("seed")
    if _top_seed is not None:
        params["seed"] = int(_top_seed)
    else:
        params.setdefault("seed", 42)
    # P1 Optuna 调参（可选，ml.tune.enabled=true 时训练前搜索最优参数）
    tune_cfg = cfg["ml"].get("tune", {}) or {}
    if tune_cfg.get("enabled", False):
        from aiq.ml.tuning import tune_params as _tune
        prog("调参", 48, "Optuna 超参搜索中（可配置 ml.tune.enabled=false 关闭）")
        try:
            # P（2026-08-13 参数漂移修复）：传生产树数——调参 objective 与生产
            # 训练同 n_estimators（早停收敛），旧实现默认 300 树与生产 3000 树
            # 不匹配，lr 偏大导致全量训练退化
            _prod_n_est = int(params.get("n_estimators", 1000))
            best = _tune(cfg, store, n_trials=int(tune_cfg.get("n_trials", 20)),
                         n_estimators=_prod_n_est)
        except Exception as _te:  # noqa: BLE001
            best = None
            logger.warning("调参失败（降级用配置默认参数）: %s", _te)
        if best:
            params.update(best)
            logger.info("调参合并: %s", best)
        else:
            logger.warning("调参未产出参数，使用配置默认值")
    # P0-6（2026-10-22）：分轨模型版本号后缀 `_<profile>`（如 lgb_20261023_star）。
    # profile 只用于注册标记，**不 import aiq.profiles**（该模块由另一任务创建，
    # 避免循环依赖/启动顺序耦合）。
    # 多周期（2026-10-23）：base_version 让 h=5/10/20 共享同一时间戳前缀，
    # version_suffix 追加 "_h5" 之类 → 三个模型在 DB/文件名上互为兄弟，可人读检索。
    model_version = base_version or registry.gen_model_version(profile, store=store)
    if version_suffix:
        model_version = f"{model_version}{version_suffix}"
    model_dir = Path(cfg["paths"]["data_dir"]) / "models"

    # Purged 时序 walk-forward 评估（不落盘；结果附加到注册 metrics，P1-6）
    cat_cols = ["f_industry_code"] if "f_industry_code" in labeled.columns else None
    use_ranker = bool(cfg["ml"].get("use_ranker", False))
    fit_labels = str(cfg["ml"].get("fit_labels", "continuous"))
    # 标签定义快照（写入注册 metrics，DB 层可追溯 08-26 口径切换，P0-5）
    # task-13：TB 模式的行业中性化目标是 ret_tb_ind_neutral，同样要标 True。
    # 2026-10-23：必须用**变换前**的目标列名——label_transform=rank_pct 会把
    # `_target_col` 改成 ret_rank_pct，直接比它会把这轨误标成"非行业中性"。
    # 2026-10-26 复核（第 3 轮）：不能只靠列名反推。残差中性化的目标列叫
    # ret_fwd_neutral，虽在行业中性之后生成、语义上仍属"行业中性"（只是又多剥
    # 一层风格），按列名判断会判 False → 二值化分组退化为全市场（功能性错误）。
    # 现在以显式标记为准，列名判断只作 TB 模式的兜底。
    _label_ind_neutral = bool(
        _did_ind_neutral
        or _pre_transform_target_col in ("ret_fwd_ind_neutral", "ret_tb_ind_neutral"))
    # P1-2（2026-10-22）：AUC 的 y 必须与训练目标同源——y_buy_q = 当日 ret_fwd
    # 截面 top 20%（无牛熊基率漂移）；旧 label_col=y_buy（绝对收益>3%）含市场/
    # 行业 beta，与行业中性目标不同源，min_auc 质量门对它无效。
    # task-13：TB 模式下改用 y_buy_q_tb（由 ret_tb 而非 ret_fwd 决定的截面 top
    # 20%）——否则 `auc_y_buy` 这个诊断字段在两种模式间不可比。**质量门不依赖
    # 它**：门的主 AUC 是 lgb_model 内部用"模型真正拟合的二值标签"算的 auc_fit。
    if _label_mode == "triple_barrier" and "y_buy_q_tb" in labeled.columns:
        _auc_label_col = "y_buy_q_tb"
    else:
        _auc_label_col = "y_buy_q" if "y_buy_q" in labeled.columns else "y_buy"
    rank_tgt = "ret_fwd_risk_adj" if "ret_fwd_risk_adj" in labeled.columns else None
    # P（审查 P1 修复）：中性标签启用时 rank 目标与回归目标一致（原恒用
    # risk_adj——中性残差从未进入 LambdaRank 优化目标）
    if _target_col != "ret_fwd_excess" and _target_col in labeled.columns:
        rank_tgt = _target_col
    cv_report = _walk_forward_metrics(
        labeled, params, h, model_dir, int(cfg["ml"].get("cv_folds", 4)),
        categorical_feature=cat_cols, rank_target_col=rank_tgt,
        target_col=_target_col, use_ranker=use_ranker,
        fit_labels=fit_labels,
        engine=str(cfg["ml"].get("engine", "auto")),
        industry_map=industry_map,
        label_col=_auc_label_col,
        label_industry_neutral=_label_ind_neutral,
        label_board_neutral=_board_neutral,
         feature_exclude=list(_late_drop) or None)
    if cv_report:
        logger.info("Walk-forward %d 折: IC=%.3f ICIR=%.2f AUC=%s",
                    cv_report["folds"], cv_report["ic_mean"],
                    cv_report["icir_mean"], cv_report["auc_mean"])
        prog("验证", 55, f"Walk-forward {cv_report['folds']} 折: "
                         f"IC={cv_report['ic_mean']:.3f}")
    tree_count_selection = str(
        cfg["ml"].get("tree_count_selection", "walk_forward_median"))
    # P（2026-08-16 内存）：cv 后释放 labeled 全表——train/valid/regime 子集均已
    # 物化；回灌重训的 concat 需要额外一份全窗口拷贝，先释放原表对冲（16GB 机器）
    del labeled
    _gc.collect()

    # 排序目标：按 (日期, 板块) 分组（LambdaRank，板块内排名避免科创板高波动被压制）
    # P（2026-08-12 ReviewModelTrain P3）：默认值与 cv 侧统一（False）——
    # 键缺失时两处不再分叉
    use_ranker = cfg["ml"].get("use_ranker", False)
    fit_labels_final = str(cfg["ml"].get("fit_labels", "continuous"))
    group_cols = ["date", "board"] if "board" in train_df.columns else ["date"]
    # P（2026-08-13 修复）：sort 键与 groupby 键统一用 group_cols——旧实现
    # sort_values(["date","board"]) 硬编码 board，当 board 列缺失时会 KeyError
    # （当前 make_labels 恒生成 board 所以未爆，但属隐患）
    prog("训练", 70, "LightGBM 训练中（三段切分：valid 早停 / test 只报告）...")
    # P（2026-08-13 分 regime 训练重构）：结构 = **全量单模型（保底） + 牛/熊专门模型（增强）**
    #   - 全量单模型（regime=NULL）：全样本训练，含 f_mkt_regime 特征（能感知市场状态）。
    #     neutral（震荡市）推理用它——震荡市样本少 + f_mkt_regime 剔除后数据同质，
    #     单独训 neutral 会早停 1 棵树退化（IC=0.0003 实测），全量模型有 0.068 IC 基线。
    #   - bull/bear 专门模型：实证 IC +31%（0.0645→0.0848，熊市 0.14 是单模型两倍）。
    #     因子权重在牛熊市方向反转，单模型被迫折中；分桶后各学各的。
    # 注册顺序：全量 → bull → bear。推理侧：neutral 用全量，bull/bear 用专门。
    trained: list[str] = []
    rejected: list[str] = []      # 质量门/退化拒绝原因（全拒时用于运维定位）

    def _register(v: str, art: ModelArtifact, regime: str | None,
                  skip_cv_note: bool = True) -> bool:
        if art.metrics.get("degenerate"):
            logger.warning("模型 %s 训练退化（IC=%.3f），放弃注册",
                           v, art.metrics.get("ic_valid") or 0.0)
            rejected.append(f"{v}: degenerate(ic_valid="
                            f"{art.metrics.get('ic_valid')})")
            return False
        # P1-1（2026-10-22）：质量门接上真实消费——旧实现 ml.min_auc /
        # ml.min_best_iteration 全仓库无消费方（"看起来有门"比没有门更危险）。
        _gate = _quality_gate(art.metrics, cfg)
        if _gate:
            logger.warning("模型 %s 未通过质量门（%s），拒绝注册", v, _gate)
            rejected.append(f"{v}: {_gate}")
            return False
        metrics_json = dict(art.metrics)
        # 2026-10-25：**必须记录训练用的 data_version**。切 v2 时实测：
        # `switch_to_data_version.py` 的模型检查因 metrics 里没有这个字段而
        # 对"用 v1 训的模型"误判为可用（假通过）——数据与模型错配是最难事后
        # 发现的一类问题，必须让模型自证它的数据来源。
        metrics_json.setdefault("data_version", dv)
        # P0-5（2026-10-22）：标签定义必须进注册 metrics——否则 08-26 的
        # ret_fwd_excess → ret_fwd_ind_neutral 口径切换在 DB 层不可追溯。
        metrics_json.setdefault("target_col", _target_col)
        metrics_json.setdefault("label_h", h)
        metrics_json.setdefault("fit_labels", fit_labels_final)
        metrics_json.setdefault("label_col", _auc_label_col)
        metrics_json["label_industry_neutral"] = bool(_label_ind_neutral)
        # 2026-10-23：标签数值变换（raw / rank_pct）必须落库——否则事后无法
        # 区分"IC 变了"是模型变了还是标签口径变了（今天已因此误判过一次）。
        metrics_json["label_transform"] = _label_transform
        metrics_json["label_transform_source_col"] = _pre_transform_target_col
        # task-13（要点 2/3）：**一眼看出这个模型是用哪种标签训的**。
        # `label_mode` 是判别键（forward / triple_barrier），`triple_barrier`
        # 子字典带全屏障参数与标签分布（up/dn/hold_bars/valid_share/barrier_share），
        # 于是"回滚/对比/复现"都不需要翻日志。两个模式的 target_col 也不同名
        # （ret_fwd_* vs ret_tb_*），跨模式比较 IC 时必须先看这个键。
        metrics_json["label_mode"] = _label_mode
        if _tb_meta:
            metrics_json["triple_barrier"] = dict(_tb_meta)
        # 多周期（2026-10-23）：horizon = 本模型学的前向周期；horizons = 本次配置
        # 的完整周期集合。推理侧 multi_horizon.latest_horizon_models 就是靠
        # metrics.label_h / horizon 把模型归到各自周期的（DB 层可判定，不解析文件名）。
        metrics_json.setdefault("horizon", h)
        _hs_cfg = []
        for _x in (cfg.get("ml", {}).get("horizons") or []):
            try:
                _v = int(_x)
            except (TypeError, ValueError):
                continue
            if _v > 0 and _v not in _hs_cfg:
                _hs_cfg.append(_v)
        if _hs_cfg:
            metrics_json.setdefault("horizons", sorted(_hs_cfg))
        if cv_report:
            metrics_json["cv"] = {**cv_report, "label_mode": _label_mode}
        # 2026-10-28（开盘前自检假告警根因）：注册表必须存**能解析到的绝对路径**。
        # 事故：训练进程 cwd=data_dir 时 art.path 是相对路径 "models/xxx.joblib"，
        # 运行链路靠 resolve_model_path 兜底能加载，但所有 Path(path).exists() 的
        # 检查（premarket_check）会判成"缺失文件"并每天发告警邮件。入库前归一。
        _reg_path = (registry.resolve_model_path(
            art.path, (cfg.get("paths") or {}).get("data_dir")) or art.path)
        store.register_model({
            "model_version": v, "kind": "lgb",
            "path": str(Path(str(_reg_path)).resolve()) if _reg_path else art.path,
            "trained_at": now().isoformat(),
            "params_json": _json.dumps(params, ensure_ascii=False),
            "metrics_json": _json.dumps(metrics_json, ensure_ascii=False),
            "train_end_date": art.metrics.get("train_end_date", end),
            "regime": regime,
            # P0-5/P0-6：分轨标记（None=普通 A 股轨；写入 model_registry.profile）
            "profile": profile,
        }, keep_active=int(cfg.get("ml", {}).get("auto_ensemble_k", 1) or 1))
        trained.append(f"{regime or 'full'}{'@' + profile if profile else ''}")
        logger.info("模型注册: %s（regime=%s profile=%s label_mode=%s，IC_valid=%.3f "
                    "IC_test=%s ICIR_test=%s%s）", v, regime or "全量",
                    profile or "-", _label_mode,
                    art.metrics.get("ic_valid") or 0.0,
                    ("%.3f" % art.metrics["ic_test"]
                     if art.metrics.get("ic_test") is not None else "NA"),
                    ("%.2f" % art.metrics["icir_test"]
                     if art.metrics.get("icir_test") is not None else "NA"),
                    " 回灌重训" if art.metrics.get("refit") else "")
        return True

    # P（2026-08-16 M1 全量回灌重训）：旧流程最终注册的是 80% 窗口的"选择模型"——
    # 最近 20%（一整年，且是 sample_decay 权重最高的样本）只用来早停选树数，
    # 从未参与训练。lgb_20260815 三件套 train_end_date=2025-08-06（部署于
    # 2026-08-15）实证。现改为标准做法：验证集确定 best_iteration 后，以固定
    # 树数在 train+valid 全窗口重训最终模型；注册的 metrics 仍是选择模型在
    # **held-out test 段**上的诚实样本外指标（标 refit=true），回灌模型的指标
    # 不可作 OOS 引用。
    # P0-2（2026-10-22）：test 段**不并入回灌训练**——即使 refit 也不让测试集信息
    # 进入部署模型（审计允许并入，但"任何训练中都不可见"是本次验收的硬口径）。
    refit_full = bool(cfg["ml"].get("refit_full", True))
    # 2026-10-23：评估口径 / 部署口径分离（详见 config_schema.MlConfig 的说明）
    _deploy_all = bool(cfg["ml"].get("deploy_refit_all", False))
    _best_it = 0          # 供 refit 与 deploy_refit_all 共用（原来只在 refit 块内可见）
    _tree_src = "unavailable"
    _fit_kw = {
        "use_ranker": use_ranker, "rank_group_cols": group_cols,
        "target_col": _target_col, "categorical_feature": cat_cols,
        "rank_target_col": rank_tgt,
        "fit_labels": fit_labels_final,
        # P1-2：AUC 用与训练目标同源的 y_buy_q（不是绝对收益>3% 的 y_buy）
        "label_col": _auc_label_col,
        # P0-1：二值化组内最小样本数（<5 回退当日全市场中位数）；profile 可按轨覆盖
        "median_group_min_size": _label_min_group(cfg),
        # P0-5：标签定义参数（写进 metrics，DB 层可追溯）
        "label_h": h,
        "label_industry_neutral": bool(_label_ind_neutral),
        # B7（2026-10-27 t2 审计）：训练/推理共用同一口径标记；默认 false。
        "label_board_neutral": bool(_board_neutral),
        "n_seeds": int(cfg["ml"].get("n_seeds", 1)),
        "sample_halflife_days": int(cfg["ml"].get("sample_decay_halflife_days", 0)),
        "calibrate": bool(cfg["ml"].get("calibrate_prob", False)),
        "monotone_caps": bool(cfg["ml"].get("monotone_caps", False)),
        "engine": str(cfg["ml"].get("engine", "auto")),
        "industry_map": industry_map,
        # 2026-10-28：标签分组键（如 f_industry_code）只从特征列剔除，
        # 不删样本表列（binary_median 分组仍需要它）。
        "feature_exclude": list(_late_drop) or None,
    }

    def _train_register(tr: pd.DataFrame, va: pd.DataFrame,
                        tst: pd.DataFrame | None, version: str,
                        regime: str | None) -> None:
        # 2026-10-27（t2 审计 R13 附带）：显式初始化。这三个变量只在 refit 分支
        # 内赋值，而 deploy_refit_all 分支在没有 best_iteration 时会读到未绑定
        # 的名字（UnboundLocalError 只在 _deploy_all=True 时触发——启用即崩）。
        _best_it = 0
        _tree_src = "unavailable"
        _use_test = False
        groups_tr = tr.sort_values(group_cols).groupby(group_cols).size().tolist()
        groups_va = va.sort_values(group_cols).groupby(group_cols).size().tolist()
        # 选择模型：早停/树数/校准只看 va；tst 只在训练后预测一次（P0-2）
        art_sel = lgb_model.train(tr, va, dict(params), f"{version}_sel", model_dir,
                                  groups_train=groups_tr, groups_valid=groups_va,
                                  test_df=tst, **_fit_kw)
        # P0-2：把"诚实样本外"打在日志里——避免下游/人再拿 ic_valid 当 OOS 引用
        if art_sel.metrics.get("ic_test") is not None:
            logger.info("模型 %s 诚实样本外（test 段，未参与训练/早停/校准）: "
                        "IC=%.4f ICIR=%.2f 天数=%d",
                        version, art_sel.metrics["ic_test"],
                        art_sel.metrics.get("icir_test") or 0.0,
                        art_sel.metrics.get("test_days") or 0)
        else:
            logger.warning("模型 %s 无 held-out test 段，ic_test 不可用（只能引用 "
                           "被早停污染的 ic_valid）", version)
        art = art_sel
        if refit_full:
            terminal_it = int(art_sel.metrics.get("best_iteration") or 0)
            cv_it = int((cv_report or {}).get("best_iteration") or 0)
            _fixed = int(cfg["ml"].get("fixed_n_estimators") or 0)
            if tree_count_selection == "fixed" and _fixed >= 1:
                # 2026-10-25：容量锁死。早停 argmax 在小验证集上由噪声主导，
                # 实测科创轨被掐到 36 棵（十分位单调性 -0.103）、主轨 338 棵。
                # 容量改为在验证集上标定后写进配置（可按 profile 覆盖）。
                best_it = _fixed
                tree_count_source = "fixed_validated"
            elif tree_count_selection == "walk_forward_median" and cv_it >= 1:
                best_it = cv_it
                tree_count_source = "walk_forward_median"
            else:
                best_it = terminal_it
                tree_count_source = "seed_median_terminal" \
                    if terminal_it >= 1 else "unavailable"
            if best_it >= 1:
                _best_it = best_it              # 供 deploy_refit_all 复用
                _tree_src = tree_count_source
                # 2026-10-26 新增 ml.train_on_all（生产模式）：
                #   研究模式（默认 false）：回灌只用 train+valid，test 保持不可见
                #     → 部署文件可算 ic_test_refit（有独立 holdout）。
                #   生产模式（true）：把 test 也并入训练 —— 这才是审计说的
                #     "生产阶段用截至训练时**标签已成熟**的全部数据重训"。
                #     代价：部署文件**没有独立 holdout 成绩**（test 已进训练），
                #     metrics 里标注 trained_on_test / deploy_has_independent_oos。
                _train_on_all = bool((cfg.get("ml") or {}).get("train_on_all", False))
                _use_test = bool(_train_on_all and tst is not None
                                 and not tst.empty)
                _parts = [tr, va] + ([tst] if _use_test else [])
                full_df = (pd.concat(_parts, ignore_index=True)
                           .sort_values(group_cols).reset_index(drop=True))
                if _use_test:
                    logger.info("生产模式 ml.train_on_all=true：回灌并入 test，"
                                "训练行数 %d（研究模式为 %d）",
                                len(full_df), len(tr) + len(va))
                groups_full = full_df.groupby(group_cols).size().tolist()
                final_params = dict(params)
                final_params["n_estimators"] = best_it
                final_params["early_stopping_rounds"] = None   # 固定树数，无早停
                art = lgb_model.train(full_df, va, final_params, version, model_dir,
                                      groups_train=groups_full, groups_valid=groups_va,
                                      **_fit_kw)
                # 指标沿用选择模型的指标口径：ic_test/icir_test 是 held-out test
                # 上的一次性诚实样本外；train_end 为回灌全窗口末日
                # 2026-10-26 审计 P0-3 修复：旧实现 `{**art_sel.metrics, ...}` 把**选择模型**
                # 的 ic_test/icir_test 原样继承给回灌模型 —— 但回灌用的是另一份数据
                # （train+valid）和另一个树数，预测函数已经变了。实证：最新主板登记
                # best_iteration=36 而文件实际 165 棵。继承的指标只代表选择模型。
                # 现：①显式标注来源；②对回灌文件在 test 上**真实预测一次**得 ic_test_refit。
                # 2026-10-27 04:00（Codex D2）：标签真实终点 = **实际训练样本**的 max(exit_date)。
                # 旧实现取 labeled['date'].max()（特征日，且可能含测试段）—— 不是训练标签终点。
                # 不可得时写 unknown，**不伪造日期**。
                try:
                    from aiq.ml.labels import label_exit_dates as _led
                    _ed = _led(bars_by_symbol, int(h))
                    # 2026-10-27 修正：原先用 `tr`（某个 CV 折的训练子集，样本很少）
                    # → max(exit_date) 落在 2025-06-27，比 train_end(2025-11-20) 还早
                    # 5 个月，物理上不可能。必须用**全量回灌训练帧** full_df。
                    _tr_days = set(str(x)[:10] for x in full_df['date'].unique())
                    _mx = None
                    for _s, _ser in _ed.items():
                        _hit = _ser.index[_ser.index.isin(pd.to_datetime(sorted(_tr_days)))]
                        if len(_hit):
                            _v = str(_ser.loc[_hit].max())
                            _mx = _v if _mx is None else max(_mx, _v)
                    _label_terminal = _mx or 'unknown'
                except Exception:  # noqa: BLE001
                    _label_terminal = 'unknown'
                # 2026-10-28：元数据自检——标签终点必须**晚于**特征终点。
                # 生产实证：133140 记的是 2025-06-27（比 train_end 2025-11-20
                # 早 5 个月，物理不可能，旧代码拿 CV 子集算了）。这个脏值会让
                # walk-forward 把"模型可用日"提前 5 个月 → 回测出现前视泄漏。
                _te_guard = str(full_df["date"].max())[:10]
                _lt_valid = _validated_label_terminal(_label_terminal, _te_guard)
                if _lt_valid != _label_terminal:
                    logger.error(
                        "label_terminal_date=%s <= train_end=%s（物理不可能）"
                        " → 记为 unknown，下游按 train_end+h+embargo 保守兜底",
                        _label_terminal, _te_guard)
                _label_terminal = _lt_valid
                art.metrics = {**art_sel.metrics,
                               "refit": True,
                               "refit_n_estimators": best_it,
                               "selection_best_iteration": terminal_it,
                               "cv_best_iteration": cv_it or None,
                               "refit_tree_count_source": tree_count_source,
                               # R12（2026-10-27 t2 审计）：train_on_all 时回灌**含**
                               # test，这个布尔值不能再恒为 True（消费方按它判断
                               # "部署文件是否见过 test"）。
                               "refit_excludes_test": (not _use_test),
                               "train_end_date": str(full_df["date"].max()),
                               # ---- P0-3 口径标注 ----
                               "metrics_provenance": "inherited_from_selection_model",
                               "ic_test_is_for_deployed_file": False,
                               "selection_ic_test": art_sel.metrics.get("ic_test"),
                               "selection_icir_test": art_sel.metrics.get("icir_test"),
                               "selection_n_estimators": terminal_it,
                               "deployed_n_estimators": best_it,
                               "label_terminal_date": _label_terminal,
                               "label_terminal_source": "max(exit_date) over training samples",
                               # 2026-10-27（Codex 联合验收）：`label_terminal_date`
                               # 此前**复用了 train_end_date**（特征日期），而标签
                               # 还向前覆盖约 h 个交易日。两者语义不同，分开记录。
                               # 生产模式把 test 并入训练 → 部署文件无独立 OOS
                               "trained_on_test": bool(_use_test),
                               "deploy_has_independent_oos": (not _use_test)}
                # 回灌文件在 held-out test 上的真实表现（一次性，不参与任何选择）
                # 2026-10-27（t2 审计 R12）：**train_on_all 时 test 已并入训练**，
                # 此时对 tst 再算 ic_test_refit 是**样本内**成绩——绝不能写进
                # ic_test_refit 并标 ic_test_is_for_deployed_file=True（历史上
                # 这种"假 OOS"会让 A/B 直接把部署产物的过拟合当能力）。改为：
                # 不计算，写显式字段说明，并把 flag 置 False。
                if _use_test:
                    art.metrics["ic_test_is_for_deployed_file"] = False
                    art.metrics["ic_test_refit_skipped"] = (
                        "train_on_all=True：test 段已并入回灌训练，无独立 OOS 可算")
                    art.metrics["ic_test_insample"] = None
                elif tst is not None and not tst.empty:
                    try:
                        _rc = _target_col if _target_col in tst.columns else None
                        if _rc:
                            _ti, _tir, _td = _cross_label_ic(art, tst, _rc)
                            if _ti is not None:
                                art.metrics["ic_test_refit"] = float(_ti)
                                art.metrics["icir_test_refit"] = (float(_tir) if _tir is not None else None)
                                art.metrics["ic_test_refit_days"] = int(_td or 0)
                                art.metrics["ic_test_is_for_deployed_file"] = True
                                logger.info(
                                    "模型 %s 回灌文件在 test 真实预测: IC=%.4f "
                                    "（选择模型 IC=%.4f，树数 %d vs 选择 %d）",
                                    version, _ti,
                                    art_sel.metrics.get("ic_test") or float("nan"),
                                    best_it, terminal_it)
                    except Exception as _e:  # noqa: BLE001
                        logger.warning("回灌文件 test 真实评分失败（指标仍标注为继承）: %s", _e)
                logger.info("模型 %s 回灌树数=%d（来源=%s，终端选择树数=%s）",
                            version, best_it, tree_count_source,
                            terminal_it or "NA")
                del full_df
            else:
                logger.warning("模型 %s 无 best_iteration，跳过回灌（注册选择模型）", version)
        # task-13 要点 2（口径可比）：TB 模式额外报一份"对**前向**标签"的诚实
        # 样本外 IC。前向模型自己的 ic_test 就是这个口径 → 两侧可以并列比较：
        #   forward 模型：ic_test（= 对前向标签）
        #   TB 模型     ：ic_test（对 TB 标签，仅本模式内可比）
        #                 ic_test_fwd（对前向标签，**跨模式可比**）
        # 必须放在 _register 之前——_register 会把 art.metrics 序列化进 DB。
        if _label_mode == "triple_barrier" and tst is not None and not tst.empty:
            _alt_col = ("ret_fwd_ind_neutral" if "ret_fwd_ind_neutral" in tst.columns
                        else ("ret_fwd_excess" if "ret_fwd_excess" in tst.columns
                              else None))
            if _alt_col:
                _ic, _icir, _days = _cross_label_ic(art, tst, _alt_col)
                if _ic is not None:
                    art.metrics["ic_test_fwd"] = _ic
                    art.metrics["icir_test_fwd"] = _icir
                    art.metrics["ic_test_fwd_col"] = _alt_col
                    art.metrics["ic_test_fwd_days"] = int(_days or 0)
                    logger.info("模型 %s 跨口径对照：对 %s 的 test IC=%.4f"
                                "（本模式 ic_test=%s）", version, _alt_col, _ic,
                                ("%.4f" % art.metrics["ic_test"]
                                 if art.metrics.get("ic_test") is not None else "NA"))
        # =====================================================================
        # 评估口径 / 部署口径分离（2026-10-23）
        # =====================================================================
        # 见 config_schema.MlConfig.deploy_refit_all 的完整说明。要点：
        #   评估产物（_eval）：refit 排除 test → 诚实 OOS，供 A/B 与质量门；
        #   部署产物（version）：refit 含 test → 实盘用，指标继承自 _eval 并标注。
        # 默认关闭（_deploy_all=False）时行为与改造前**逐字节一致**。
        if _deploy_all and refit_full and _best_it >= 1 \
                and tst is not None and not tst.empty:
            # 2026-10-26 修复（Codex 模型评估 P0-4，**文件覆盖缺陷**）：
            # 评估产物与部署产物的文件名都来自 `version`
            # （lgb_model.train 内部 path=model_dir/lgb_{model_version}.joblib），
            # 于是下面的部署重训会**覆盖**评估文件，两条注册记录指向同一路径
            # （审计在测试库直接观察到：..._eval 的 train_end=2025-11-04、
            # 部署 train_end=2025-12-23，但 path 完全相同）。
            # 修法：注册评估产物后立刻把它（含 seed 文件）复制到 `_eval` 专属
            # 文件名，记录改成指向新路径。
            try:
                import shutil as _sh
                from pathlib import Path as _Pth
                _src = _Pth(str(art.path))
                if _src.exists():
                    _stub = f"lgb_{version}_eval"
                    _dst = _src.with_name(_stub + _src.suffix)
                    _sh.copy2(_src, _dst)
                    art.path = str(_dst)
                    for _sd in sorted(_src.parent.glob(f"lgb_{version}_seed*.joblib")):
                        _sd2 = _sd.with_name(
                            _sd.name.replace(f"lgb_{version}_seed", f"{_stub}_seed"))
                        try:
                            _sh.copy2(_sd, _sd2)
                        except Exception:  # noqa: BLE001
                            pass
                    logger.info("评估产物已另存为 %s（防被部署产物覆盖）", _dst.name)
                else:
                    logger.warning("评估产物文件不存在，无法另存: %s", _src)
            except Exception as _e:  # noqa: BLE001
                logger.warning("评估产物另存失败（存在被覆盖风险）: %s", _e)
            _ok_eval = _register(f"{version}_eval", art, regime)
            try:
                _all_df = (pd.concat([tr, va, tst], ignore_index=True)
                           .sort_values(group_cols).reset_index(drop=True))
                _groups_all = _all_df.groupby(group_cols).size().tolist()
                _dp = dict(params)
                _dp["n_estimators"] = _best_it
                _dp["early_stopping_rounds"] = None
                # 2026-10-27（t2 审计 R13）：deploy_refit_all 的 valid_df=va 已经在
                # 训练集里（_all_df = tr + va + tst）。因此三件事必须处理：
                #   ① 早停已关（固定树数）→ 无树数选择污染；
                #   ② calibrate_prob=true 时 isotonic 会在 **训练内** 的 va 上拟合
                #      （样本内校准 → 过拟合并随部署 artifact 保存）→ 强制关闭；
                #   ③ 特征列集由 dropna_cols(_all_df) 决定，可能因 test 行加入而与
                #      评估产物（tr+va）不同 → 训练后断言/记录（见下）。
                _fit_kw_dep = {**_fit_kw, "calibrate": False}
                if _fit_kw.get("calibrate"):
                    logger.warning("deploy_refit_all：va 已在训练集内 → 部署产物"
                                   "强制关闭 isotonic 校准（避免样本内校准）")
                _art_dep = lgb_model.train(_all_df, va, _dp, version, model_dir,
                                           groups_train=_groups_all,
                                           groups_valid=groups_va,
                                           **_fit_kw_dep)
                # R13②：列集一致性检查（评估产物 metrics 的 n_features 是它训练
                # 时 dropna_cols 的列数；部署产物用含 test 的更大帧可能多/少列）。
                _dep_nf = int((_art_dep.metrics or {}).get("n_features") or 0)
                _eval_nf = int((art_sel.metrics or {}).get("n_features") or 0)
                _cols_match = (_dep_nf == _eval_nf)
                if not _cols_match:
                    logger.error(
                        "deploy_refit_all：部署产物特征列数 %d ≠ 评估产物 %d"
                        "（dropna_cols 用了含 test 的更大训练帧）——注册指标与部署"
                        "文件特征空间不一致，A/B 与质量门结论不可直接引用",
                        _dep_nf, _eval_nf)
                _art_dep.metrics = {
                    **(art_sel.metrics or {}),
                    "refit": True,
                    "refit_includes_test": True,
                    "deploy_refit_n_estimators": _best_it,
                    "deploy_refit_tree_count_source": _tree_src,
                    "eval_model_version": f"{version}_eval",
                    "metrics_source": "selection_model_terminal_holdout",
                    "metrics_note": ("指标来自评估产物（test 段完全不可见）；"
                                     "本产物训练**含** test 段，指标不可作 OOS 引用"),
                    # R13②（2026-10-27 t2 审计）：部署产物列集 vs 评估产物列集
                    # 必须一致——不一致说明"注册指标（来自评估产物）"与"部署文件
                    # 实际输入"不是同一个特征空间，DB 的 n_features/ic 对部署文件
                    # 不可直接引用。这里记录并 ERROR，不静默放过。
                    "deployed_n_features": _dep_nf,
                    "eval_n_features": _eval_nf,
                    "deployed_columns_match_eval": bool(_cols_match),
                    "train_end_date": str(_all_df["date"].max()),
                }
                logger.info("模型 %s 部署产物：含 test 全量重训（树数=%d，train_end=%s）；"
                            "评估产物 %s_eval 保留诚实 OOS（评估产物注册=%s）",
                            version, _best_it, _art_dep.metrics["train_end_date"],
                            version, _ok_eval)
                art = _art_dep
                del _all_df
            except Exception as _e:  # noqa: BLE001
                logger.warning("deploy_refit_all 训练失败（回退到排除 test 的产物）: %s", _e)
            _ok = _register(version, art, regime)
        else:
            _ok = _register(version, art, regime)
        # 多周期（2026-10-23）：把本周期在 held-out test 段上的打分交给调用方，
        # 供 multi_horizon 做"各周期分数 rank 平均 → 组合 ic_test"的验收评估。
        # 只在真的注册成功时收集（被质量门拒的周期不该进组合）。
        if collect is not None and _ok and tst is not None and not tst.empty:
            _collect_test_predictions(collect, version, art, tst, h, _target_col)

    # 1) 全量单模型（保底；neutral 推理用）。用完整 train_df/valid_df，含 f_mkt_regime。
    _train_register(train_df, valid_df, test_df, model_version, None)

    # 2) bull / bear 专门模型（P0-3，2026-10-22：默认关闭）
    # 旧实现无条件训三件套，但桶内验证集只有 37/13 个交易日（bear),bull ICIR=2.24
    # 建立在 37 天上、三件套又共用混池 CV 树数 361（各自终端早停 564/188/233，
    # bull 部署复杂度是自己最优值的 1.92 倍）——桶模型的可信度无法支撑部署。
    # 开关关闭时只训全量单模型；推理侧 ml.py 的"无对应 regime 模型 → latest_model
    # ('lgb')（regime IS NULL）"回退逻辑已存在，`regime=None` 即走到。
    # 代码路径保留（配置 ml.regime_models=true 可随时重开复核）。
    regime_models = bool(cfg["ml"].get("regime_models", False))
    if regime_models:
        regime_map = {"bull": 1.0, "bear": -1.0}
        for r_name, r_val in regime_map.items():
            tr = train_df[train_df["f_mkt_regime"] == r_val].reset_index(drop=True)
            va = valid_df[valid_df["f_mkt_regime"] == r_val].reset_index(drop=True)
            tst = (test_df[test_df["f_mkt_regime"] == r_val].reset_index(drop=True)
                   if not test_df.empty else None)
            if len(tr) < 8000 or len(va) < 2000:
                logger.warning("regime %s 样本不足（训 %d/验 %d），跳过",
                               r_name, len(tr), len(va))
                continue
            if "f_mkt_regime" in tr.columns:
                tr = tr.drop(columns=["f_mkt_regime"])
                va = va.drop(columns=["f_mkt_regime"])
                if tst is not None and "f_mkt_regime" in tst.columns:
                    tst = tst.drop(columns=["f_mkt_regime"])
            _train_register(tr, va, tst if (tst is not None and not tst.empty) else None,
                            f"{model_version}_{r_name}", r_name)
    else:
        logger.info("ml.regime_models=false：只训全量单模型（推理侧 regime=None 回退全量；"
                    "bull/bear 桶模型路径保留，重开需配置 ml.regime_models=true）")

    if not trained:
        logger.error("所有模型训练失败/被质量门拒绝，放弃本次重训：%s",
                     "；".join(rejected) or "无候选模型")
        prog("完成", 100,
             f"所有模型训练失败/被质量门拒绝，保留现有模型（{'; '.join(rejected)[:200]}）",
             status="skipped")
        return "skipped_degenerate"

    prog("完成", 100,
         f"训练完成：{','.join(trained)}"
         f"{'（分轨 profile=' + profile + '）' if profile else ''}", status="done")
    return model_version
