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


def _dropna_cols(df: pd.DataFrame) -> list[str]:
    """按样本量>阈值筛选特征列（避免全空列）。

    情绪事件类列（f_zt_*/f_lhb_*，覆盖率天然低——龙虎榜每天仅 ~30 只/全市场，
    历史 624 天约 0.35%）放宽到 0.05%：缺失=无事件（fill 0），
    否则这些列永远进不了模型。
    """
    cols = feature_columns(df)
    keep = []
    for c in cols:
        cov = df[c].notna().mean()
        if c.startswith(("f_zt_", "f_lhb_")):
            if cov >= 0.0005:
                keep.append(c)
        elif cov >= 0.5:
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


def _time_decay_weights(df: pd.DataFrame, halflife_days: int) -> np.ndarray | None:
    """样本时间衰减权重：越近的样本权重越高（半衰期 halflife_days）。"""
    if halflife_days <= 0 or "date" not in df.columns:
        return None
    dates = pd.to_datetime(df["date"])
    t_max = dates.max()
    days = (t_max - dates).dt.total_seconds() / 86400.0
    return np.exp(-np.log(2) * days / halflife_days).astype(np.float32)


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
    """XGBoost GPU 是否可用（wheel 带 CUDA + 设备可达）。"""
    try:
        import xgboost as _xgb
        if not _xgb.build_info().get("USE_CUDA"):
            return False
        import xgboost.core as _core
        return _core._pyxglib if hasattr(_core, "_pyxglib") else True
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


def train(train_df: pd.DataFrame, valid_df: pd.DataFrame,
          params: dict, model_version: str, model_dir: Path,
          target_col: str = "ret_fwd_excess", label_col: str = "y_buy",
          use_ranker: bool = False,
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
          engine: str = "auto") -> ModelArtifact:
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
    """
    if target_col not in train_df.columns:
        raise ValueError(f"训练目标列 {target_col} 不存在（需 make_labels 生成）")
    rank_group_cols = rank_group_cols or ["date"]
    # 统一按 (日期[,板块]) 排序：X 行序必须与 groups（按相同键分组的组大小）一致，
    # 否则 LambdaRank 分组错位（audit HIGH bug：features 按 symbol 循环生成，
    # 而 groups 按 date 排序，行序不一致导致分组错误）
    sort_keys = [c for c in rank_group_cols if c in train_df.columns]
    train_df = train_df.sort_values(sort_keys).reset_index(drop=True)
    valid_df = valid_df.sort_values(sort_keys).reset_index(drop=True)
    cols = _dropna_cols(train_df)
    train_x = train_df[cols]
    valid_x = valid_df[cols]

    # 缩放器只在训练集 fit（防泄漏）
    scaler = StandardScaler()
    train_x = pd.DataFrame(scaler.fit_transform(train_x), columns=cols, index=train_df.index)
    valid_x = pd.DataFrame(scaler.transform(valid_x), columns=cols, index=valid_df.index)
    # 大表内存：float32（特征已 float32，scaler 输出 float64 会翻倍）
    train_x = train_x.astype("float32")
    valid_x = valid_x.astype("float32")

    params = dict(params)
    n_estimators = params.pop("n_estimators", 1000)
    early_stop = params.pop("early_stopping_rounds", 100)
    base_seed = int(params.pop("seed", 42))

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
        y_train = train_df[target_col].astype(float)
        y_valid = valid_df[target_col].astype(float)

    # 情绪事件类列缺失=无事件：fill 0（与 _dropna_cols 的 1% 阈值配套）
    fillers = {}
    for c in cols:
        if train_x[c].isna().any():
            if c.startswith(("f_zt_", "f_lhb_")):
                fillers[c] = 0.0
            else:
                fillers[c] = float(train_x[c].mean())
    train_x = _fill(train_x, cols, fillers)
    valid_x = _fill(valid_x, cols, fillers)

    fit_extra = {"categorical_feature": categorical_feature} if categorical_feature else {}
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

    def _fit_one(p: dict, seed: int):
        """训练单个模型（lgb 或 xgb），返回 (model, pred_valid)。"""
        p = dict(p)
        p["seed"] = seed
        if use_xgb:
            xp = _xgb_params_from_lgb(p, cols)
            if xgb_device == "cuda":
                xp["device"] = "cuda"
            model = _make_xgb_model(use_ranker, xp, seed)
            if use_ranker:
                model.fit(train_x, y_train, group=groups_train,
                          eval_set=[(valid_x, y_valid)], eval_group=[groups_valid])
            else:
                model.fit(train_x, y_train,
                          eval_set=[(valid_x, y_valid)], verbose=False)
            return model, model.predict(valid_x)
        # LightGBM
        if use_ranker:
            model = lgb.LGBMRanker(
                n_estimators=n_estimators, objective="lambdarank", verbose=-1,
                early_stopping_rounds=early_stop, label_gain=list(range(5)), **p)
        else:
            model = lgb.LGBMRegressor(
                n_estimators=n_estimators, objective="regression", verbose=-1,
                early_stopping_rounds=early_stop, **p)
        if use_ranker:
            model.fit(train_x, y_train, group=groups_train,
                      eval_X=valid_x, eval_y=y_valid, eval_group=[groups_valid],
                      eval_metric="ndcg",
                      callbacks=[lgb.log_evaluation(period=200)], **fit_extra)
        else:
            model.fit(train_x, y_train, eval_X=valid_x, eval_y=y_valid,
                      eval_metric="mae",
                      callbacks=[lgb.log_evaluation(period=200)], **fit_extra)
        return model, model.predict(valid_x)

    models: list = []
    pred_avg: np.ndarray | None = None
    for si in range(n_seeds):
        model, pred = _fit_one(params, base_seed + si)
        models.append(model)
        pred_avg = pred if pred_avg is None else pred_avg + pred
    # blend 模式：同时训练 XGBoost（GPU 若可用），推理取两引擎均值（结合 LGB+XGB）
    xgb_model = None
    _lgb_avg = pred_avg / n_seeds
    if engine == "blend":
        try:
            xb = _xgb_params_from_lgb(params, cols)
            if _gpu_available():
                xb["device"] = "cuda"
            bpred = None
            xm_final = None
            for si in range(n_seeds):
                xm, xp = _fit_one({**params, "seed": base_seed + si}, base_seed + si)
                xm_final = xm
                bpred = xp if bpred is None else bpred + xp
            xgb_model = xm_final
            pred_avg = (_lgb_avg + bpred / n_seeds) / 2.0
            logger.info("blend: LightGBM + XGBoost 集成完成（n_seeds=%d）", n_seeds)
        except Exception as e:  # noqa: BLE001
            logger.warning("blend XGBoost 训练失败（回退纯 LGB）: %s", e)
            xgb_model = None
            pred_avg = _lgb_avg
    else:
        pred_avg = _lgb_avg

    mae = float(mean_absolute_error(y_valid, pred_avg))
    # 验证集逐日 rank IC / ICIR（用训练目标超额收益，P1-5）
    ic_valid = icir_valid = ic_days = None
    if target_col in valid_df.columns:
        vdf = pd.DataFrame({"date": valid_df["date"], "pred": pred_avg,
                            "tgt": valid_df[target_col].astype(float)}).dropna()
        ics = []
        for _, g in vdf.groupby("date"):
            if len(g) < 10:
                continue
            ic, _ = spearmanr(g["pred"], g["tgt"])
            if not np.isnan(ic):
                ics.append(ic)
        if ics:
            ic_days = len(ics)
            ic_valid = float(np.mean(ics))
            std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
            icir_valid = ic_valid / std if std > 1e-12 else 0.0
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
                     "objective": "lambdarank" if use_ranker else "regression",
                     "degenerate": degenerate, "n_distinct_pred": n_distinct,
                     "std_pred": std_pred, "ic_valid": ic_valid,
                     "icir_valid": icir_valid, "ic_days": ic_days,
                     "n_seeds": n_seeds,
                     "engine": "blend" if xgb_model is not None else (
                         "xgboost" if use_xgb else "lightgbm")}
    if hasattr(models[0], "best_iteration_"):
        metrics["best_iteration"] = int(models[0].best_iteration_)

    # 二分类 AUC（在标签可用时）
    mask = valid_df[label_col].notna()
    if mask.sum() > 10:
        try:
            metrics["auc_y_buy"] = float(roc_auc_score(valid_df.loc[mask, label_col],
                                                        pred_avg[mask]))
        except ValueError as e:
            logger.warning("AUC 计算失败（可能单类）: %s", e)

    # P1 OOS 概率校准（isotonic）：分数 → P(买入后正收益)
    calibrator = None
    if calibrate:
        try:
            from sklearn.isotonic import IsotonicRegression
            cmask = valid_df[label_col].notna()
            if int(cmask.sum()) >= 50:
                cal = IsotonicRegression(out_of_bounds="clip")
                cal.fit(pred_avg[cmask], valid_df.loc[cmask, label_col].astype(float))
                calibrator = cal
                metrics["calibrated"] = True
            else:
                metrics["calibrated"] = False
        except Exception as e:  # noqa: BLE001
            logger.warning("概率校准失败（跳过）: %s", e)
            metrics["calibrated"] = False

    if save_artifact:
        model_dir.mkdir(parents=True, exist_ok=True)
        for si, model in enumerate(models):
            path = model_dir / (f"lgb_{model_version}.joblib" if si == 0
                                else f"lgb_{model_version}_seed{si}.joblib")
            joblib.dump({"model": model, "cols": cols, "scaler": scaler,
                         "fillers": fillers,
                         "feature_version": train_df.attrs.get("feature_version", ""),
                         "seed": si, "calibrator": calibrator if si == 0 else None,
                         "n_seeds": n_seeds,
                         "engine": "blend" if xgb_model is not None else (
                             "xgboost" if use_xgb else "lightgbm"),
                         "xgb_model": xgb_model if si == 0 else None}, path)
        path = model_dir / f"lgb_{model_version}.joblib"
    else:
        path = ""

    logger.info("模型 %s 训练完成: MAE=%.4f n_seeds=%d metrics=%s",
                model_version, mae, n_seeds, metrics)
    return ModelArtifact(model_version=model_version, path=str(path), metrics=metrics)


_PRED_CACHE: dict = {}


def predict(model_path: str | Path, features: pd.DataFrame) -> pd.Series:
    """推理：特征 → 前向收益预测分。

    多 seed 集成（P1）：主 artifact 同目录存在 lgb_<ver>_seed*.joblib 时
    加载全部取均值；artifact 带校准器时输出映射为买入概率。
    列容错：模型训练列集与输入列集取交集，缺失列警告跳过。
    """
    model_path = str(model_path)
    art = joblib.load(model_path)
    model, cols, scaler, fillers = art["model"], art["cols"], art["scaler"], art["fillers"]
    missing = [c for c in cols if c not in features.columns]
    if missing:
        logger.warning("模型需要但输入缺失 %d 列（已跳过）: %s", len(missing),
                       ",".join(missing[:10]))
        cols = [c for c in cols if c in features.columns]
    x = features[cols]
    x = pd.DataFrame(scaler.transform(x), columns=cols, index=features.index).astype("float32")
    x = _fill(x, cols, fillers)

    n_seeds = int(art.get("n_seeds", 1) or 1)
    base = Path(model_path)
    engine = str(art.get("engine", "lightgbm"))
    pred = model.predict(x)
    if n_seeds > 1:
        for si in range(1, n_seeds):
            sp = base.with_name(f"{base.stem}_seed{si}.joblib")
            if not sp.exists():
                continue
            try:
                sart = joblib.load(sp)
                pred = pred + sart["model"].predict(x)
            except Exception as e:  # noqa: BLE001
                logger.warning("seed %d 模型加载/预测失败（跳过该 seed）: %s", si, e)
        pred = pred / n_seeds
    # 双引擎集成（blend）：XGBoost 分数与 LightGBM 平均（P：结合 LGB+XGB）
    xm = art.get("xgb_model")
    if xm is not None:
        try:
            pred = (pred + xm.predict(x)) / 2.0
        except Exception as e:  # noqa: BLE001
            logger.warning("blend XGBoost 推理失败（回退纯 LGB）: %s", e)
    out = pd.Series(pred, index=features.index)
    # P1 概率校准（isotonic）
    cal = art.get("calibrator")
    if cal is not None:
        try:
            out = pd.Series(cal.predict(pred), index=features.index)
        except Exception as e:  # noqa: BLE001
            logger.warning("校准器应用失败（回退原始分）: %s", e)
    return out
