"""Optuna 超参调优（接入训练管线，P1-2.6）。

从 scripts/tune_optuna.py 抽取为可调用函数：run_training 在
ml.tune.enabled=true 时先调优（目标 = 走前验证集 OOS 秩相关 IC），
把最优参数合并进本次训练。默认关闭（调参耗时，每周手动跑脚本即可）。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


def tune_params(cfg: dict, store, n_trials: int = 20, n_estimators: int = 300,
                max_symbols: int = 800, seed: int = 42) -> dict:
    """贝叶斯搜索 LightGBM 超参（目标：验证集 OOS rank IC）。

    返回最佳参数 dict（不含 n_estimators/early_stopping_rounds/seed——
    由训练主流程控制）。数据不足/失败时返回 {}（调用方忽略）。
    """
    import optuna
    from aiq.data.sqlite_store import SqliteStore
    from aiq.features.pipeline import compute_features_bulk
    from aiq.ml import lgb_model, registry
    from aiq.ml.labels import make_labels

    dv = registry.current_data_version()
    h = int(cfg["ml"]["label_h"])
    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? "
        "GROUP BY symbol HAVING COUNT(*)>900", (dv,))][:max_symbols]
    if len(symbols) < 50:
        logger.warning("调参样本不足，跳过")
        return {}

    bars_by_symbol = {}
    for sym in symbols:
        rows = store.load_bars(sym, dv)
        if len(rows) < 100:
            continue
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df.sort_values("trade_date")
    if len(bars_by_symbol) < 50:
        return {}
    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])

    features = compute_features_bulk(bars_by_symbol, {}, "tune",
                                     index_bars=index_bars)
    if features.empty:
        return {}
    labeled = make_labels(features, bars_by_symbol, h, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd"].notna()].reset_index(drop=True)
    dates = sorted(labeled["date"].unique())
    if len(dates) < 60:
        return {}
    cut = int(len(dates) * 0.8)
    train_df = labeled[labeled["date"].isin(set(dates[:max(cut - h, 1)]))]
    valid_df = labeled[labeled["date"].isin(set(dates[cut + h:]))]
    cols = lgb_model._dropna_cols(train_df)  # noqa: SLF001
    tx = train_df[cols].copy()
    vx = valid_df[cols].copy()
    fillers = {c: float(tx[c].mean()) for c in cols if tx[c].isna().any()}
    for c, fv in fillers.items():
        tx[c] = tx[c].fillna(fv)
        vx[c] = vx[c].fillna(fv)
    yt = train_df["ret_fwd"].astype(float)
    yv = valid_df["ret_fwd"].astype(float)

    def objective(trial):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-4, 1.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-4, 1.0, log=True),
        }
        import lightgbm as lgb
        model = lgb.LGBMRegressor(n_estimators=n_estimators, objective="regression",
                                  verbose=-1, seed=seed, **p)
        model.fit(tx, yt)
        pred = model.predict(vx)
        return float(spearmanr(pred, yv).statistic)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=max(3, int(n_trials)),
                   show_progress_bar=False)
    best = dict(study.best_params)
    logger.info("Optuna 调参完成: %d 轮，最佳 IC=%.4f，参数=%s",
                n_trials, study.best_value, best)
    return best
