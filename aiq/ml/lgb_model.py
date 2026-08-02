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
    """按样本量>阈值筛选特征列（避免全空列）。"""
    cols = feature_columns(df)
    keep = [c for c in cols if df[c].notna().mean() >= 0.5]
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


def train(train_df: pd.DataFrame, valid_df: pd.DataFrame,
          params: dict, model_version: str, model_dir: Path,
          target_col: str = "ret_fwd_excess", label_col: str = "y_buy",
          use_ranker: bool = False,
          groups_train: list[int] | None = None,
          groups_valid: list[int] | None = None,
          rank_group_cols: list[str] | None = None,
          save_artifact: bool = True,
          categorical_feature: list[str] | None = None,
          rank_target_col: str | None = None) -> ModelArtifact:
    """训练 LGBM（回归或排序目标）预测前向收益，输出模型文件并注册元信息。

    use_ranker=True 时用 LGBMRanker（LambdaRank），groups 为按 (日期[,板块]) 排序的组大小，
    直接优化"候选池排序"这一目标。

    target_col 默认 ret_fwd_excess（超额收益，剥离市场 beta）；排序目标同样用
    超额收益的组内百分位，与"横截面选股"目标一致。
    rank_group_cols: 组内排名用的列（默认 ["date"]；传 ["date","board"] 实现板块内排名）。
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

    params = dict(params)
    n_estimators = params.pop("n_estimators", 1000)
    early_stop = params.pop("early_stopping_rounds", 100)

    import lightgbm as lgb
    if use_ranker:
        if not groups_train or not groups_valid:
            raise ValueError("排序目标需要提供 groups_train/groups_valid（按日期分组）")
        # LambdaRank 需要整数相关度标签：组内（按日/板块）超额收益百分位 → 0-4 级
        rank_col = rank_target_col or target_col   # P1-8：可改用风险调整收益
        def _grades(df: pd.DataFrame) -> pd.Series:
            pct = df.groupby(sort_keys)[rank_col].rank(pct=True)
            return (pct * 5).astype(int).clip(0, 4).reset_index(drop=True)
        y_train = _grades(train_df)
        y_valid = _grades(valid_df)
        model = lgb.LGBMRanker(
            n_estimators=n_estimators, objective="lambdarank", verbose=-1,
            early_stopping_rounds=early_stop, label_gain=list(range(5)), **params)
    else:
        y_train = train_df[target_col].astype(float)
        y_valid = valid_df[target_col].astype(float)
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators, objective="regression", verbose=-1,
            early_stopping_rounds=early_stop, **params)

    fillers = {c: float(train_x[c].mean()) for c in cols if train_x[c].isna().any()}
    train_x = _fill(train_x, cols, fillers)
    valid_x = _fill(valid_x, cols, fillers)

    fit_extra = {"categorical_feature": categorical_feature} if categorical_feature else {}
    if use_ranker:
        model.fit(train_x, y_train, group=groups_train,
                  eval_X=valid_x, eval_y=y_valid, eval_group=[groups_valid],
                  eval_metric="ndcg",
                  callbacks=[lgb.log_evaluation(period=200)], **fit_extra)
    else:
        model.fit(train_x, y_train, eval_X=valid_x, eval_y=y_valid,
                  eval_metric="mae",
                  callbacks=[lgb.log_evaluation(period=200)], **fit_extra)

    pred = model.predict(valid_x)
    mae = float(mean_absolute_error(y_valid, pred))
    # 验证集逐日 rank IC / ICIR（用训练目标超额收益，P1-5）
    ic_valid = icir_valid = ic_days = None
    if target_col in valid_df.columns:
        vdf = pd.DataFrame({"date": valid_df["date"], "pred": pred,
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
    n_distinct = int(pd.Series(pred).nunique())
    std_pred = float(np.std(pred))
    degenerate = (n_distinct < max(10, int(len(pred) * 0.005)) or std_pred < 1e-12
                  or (ic_valid is not None and ic_valid <= 0))
    if degenerate:
        logger.warning("模型 %s 输出退化: 不同预测分 %d/%d, std=%.2e, IC=%.3f",
                       model_version, n_distinct, len(pred), std_pred,
                       ic_valid if ic_valid is not None else float("nan"))
    metrics: dict = {"mae": mae, "n_features": len(cols),
                     "train_end_date": str(train_df["date"].max()),
                     "objective": "lambdarank" if use_ranker else "regression",
                     "degenerate": degenerate, "n_distinct_pred": n_distinct,
                     "std_pred": std_pred, "ic_valid": ic_valid,
                     "icir_valid": icir_valid, "ic_days": ic_days}
    if hasattr(model, "best_iteration_"):
        metrics["best_iteration"] = int(model.best_iteration_)

    # 二分类 AUC（在标签可用时）
    mask = valid_df[label_col].notna()
    if mask.sum() > 10:
        try:
            metrics["auc_y_buy"] = float(roc_auc_score(valid_df.loc[mask, label_col], pred[mask]))
        except ValueError as e:
            logger.warning("AUC 计算失败（可能单类）: %s", e)

    if save_artifact:
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / f"lgb_{model_version}.joblib"
        joblib.dump({"model": model, "cols": cols, "scaler": scaler, "fillers": fillers,
                     "feature_version": train_df.attrs.get("feature_version", "")}, path)
    else:
        path = ""

    logger.info("模型 %s 训练完成: MAE=%.4f metrics=%s", model_version, mae, metrics)
    return ModelArtifact(model_version=model_version, path=str(path), metrics=metrics)


def predict(model_path: str | Path, features: pd.DataFrame) -> pd.Series:
    """推理：特征 → 前向收益预测分。

    列容错：模型训练列集与输入列集取交集（不同版本模型特征不同），
    缺失列警告并跳过（walk-forward 回测中多模型混用时必要）。
    """
    art = joblib.load(model_path)
    model, cols, scaler, fillers = art["model"], art["cols"], art["scaler"], art["fillers"]
    missing = [c for c in cols if c not in features.columns]
    if missing:
        logger.warning("模型需要但输入缺失 %d 列（已跳过）: %s", len(missing),
                       ",".join(missing[:10]))
        cols = [c for c in cols if c in features.columns]
    x = features[cols]
    x = pd.DataFrame(scaler.transform(x), columns=cols, index=features.index)
    x = _fill(x, cols, fillers)
    return pd.Series(model.predict(x), index=features.index)
