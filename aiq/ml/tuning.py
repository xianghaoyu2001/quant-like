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
    cols = lgb_model.dropna_cols(train_df)  # noqa: SLF001
    tx = train_df[cols].copy()
    vx = valid_df[cols].copy()
    fillers = {c: float(tx[c].mean()) for c in cols if tx[c].isna().any()}
    for c, fv in fillers.items():
        tx[c] = tx[c].fillna(fv)
        vx[c] = vx[c].fillna(fv)
    # P（2026-08-13 目标对齐修复）：调参目标与生产训练一致——旧实现用 ret_fwd
    # （绝对收益），而 lgb_model.train 默认 target_col=ret_fwd_excess（超额收益，
    # 剥离市场 beta）且 winsorize ±3σ。目标错位 → 调参最优参数在生产目标下不最优。
    if "ret_fwd_excess" in train_df.columns:
        tgt = "ret_fwd_excess"
    else:
        tgt = "ret_fwd"
    yt = train_df[tgt].astype(float)
    yv = valid_df[tgt].astype(float)
    _mu = float(np.nanmean(yt))
    _sd = float(np.nanstd(yt)) or 1.0
    yt = np.clip(yt, _mu - 3 * _sd, _mu + 3 * _sd)
    yv = np.clip(yv, _mu - 3 * _sd, _mu + 3 * _sd)

    # P（2026-08-09 用户方向）：Ray Tune + Optuna TPE（贝叶斯采样）——参数靠
    # 搜索不靠直觉。Ray Windows trial 路径 bug 根治：trial 目录默认名含全部
    # 参数键值对（超 260 字符路径限制）——用 trial_name_creator/
    # trial_dirname_creator 生成短名（trial_<id>）。搜索空间大幅扩展：
    # lambda 0.01~1000（log，覆盖 qlib 最优 205/581 量级）、max_depth 4~10。
    import ray
    from ray import tune
    from ray.tune.search.optuna import OptunaSearch
    from optuna.samplers import TPESampler

    # Ray 根治：大对象（特征表 ~370MB）入 object store（闭包捕获超 95MB 阈值）
    ray.init(ignore_reinit_error=True, log_to_driver=False)
    _data_ref = ray.put({"tx": tx, "yt": yt, "vx": vx, "yv": yv})

    def objective(config):
        p = dict(config)
        _d = ray.get(_data_ref)
        import lightgbm as lgb
        # P（2026-08-13 参数漂移修复）：调参必须与生产训练同配置——旧实现
        # n_estimators=300 且无早停，而生产用 n_estimators=3000 +
        # early_stopping_rounds=300。lr 与树数是耦合的（小 lr 需更多树），
        # 用 300 棵无早停搜出的最优 lr 在 3000 棵树上必然过拟合（此前
        # "调参结果在全量训练退化 cv IC≈0" 的根因）。加早停 + 用生产树数。
        model = lgb.LGBMRegressor(n_estimators=n_estimators, objective="regression",
                                  verbose=-1, seed=seed,
                                  early_stopping_rounds=100, **p)
        model.fit(_d["tx"], _d["yt"], eval_set=[(_d["vx"], _d["yv"])])
        pred = model.predict(_d["vx"])
        return {"rank_ic": float(spearmanr(pred, _d["yv"]).statistic)}

    def _short_name(trial):
        return f"trial_{trial.trial_id}"

    # P（2026-08-09 第二轮）：首轮搜索结果（lr 0.0067/min_child 810/采样 0.55）
    # 在全量训练退化（cv IC≈0）——TPE 边界偏好 + 子样本过拟合。修正空间：
    # lr 0.01~0.1（排除超低值——慢学习+早停=欠拟合）、min_child 50~300
    # （排除 810 过度平滑）、采样 0.7~0.95（排除低采样弱学习）、
    # num_leaves 16~128、lambda 0.1~300（排除极端）。
    search_space = {
        "learning_rate": tune.loguniform(0.01, 0.1),
        "num_leaves": tune.randint(16, 128),
        "max_depth": tune.randint(5, 9),
        "min_child_samples": tune.randint(50, 300),
        "feature_fraction": tune.uniform(0.7, 0.95),
        "bagging_fraction": tune.uniform(0.7, 0.95),
        "lambda_l1": tune.loguniform(0.1, 300.0),
        "lambda_l2": tune.loguniform(0.1, 300.0),
    }
    algo = OptunaSearch(sampler=TPESampler(seed=seed),
                        metric="rank_ic", mode="max")
    tuner = tune.Tuner(
        tune.with_parameters(objective),
        param_space=search_space,
        tune_config=tune.TuneConfig(
            search_alg=algo, num_samples=max(3, int(n_trials)),
            max_concurrent_trials=2,
            trial_name_creator=_short_name,
            trial_dirname_creator=_short_name),
        run_config=tune.RunConfig(
            name="aiq_lgb_tune", verbose=0,
            storage_path=str(Path(cfg["paths"]["data_dir"]) / "ray_results")),
    )
    results = tuner.fit()
    best_res = results.get_best_result(metric="rank_ic", mode="max")
    best = dict(best_res.config)
    logger.info("Ray Tune 调参完成: %d 轮，最佳 IC=%.4f，参数=%s",
                n_trials, best_res.metrics.get("rank_ic", 0.0), best)
    return best
