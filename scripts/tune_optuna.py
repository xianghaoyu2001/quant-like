"""Optuna 超参调优（走前验证目标）。

对 LightGBM 超参做贝叶斯搜索，目标 = 最近一个走前 fold 的 OOS 秩相关（IC）。
运行：python scripts/tune_optuna.py [--n-trials 20]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from aiq.config import load_config  # noqa: E402
from aiq.data.sqlite_store import SqliteStore  # noqa: E402
from aiq.features.pipeline import compute_features_bulk  # noqa: E402
from aiq.ml import lgb_model, registry  # noqa: E402
from aiq.ml.labels import make_labels  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args()

    import optuna
    cfg = load_config()
    store = SqliteStore(pathlib.Path(cfg["paths"]["data_dir"]) / cfg["paths"]["db_file"])
    dv = registry.current_data_version()
    h = cfg["ml"]["label_h"]

    symbols = [r["symbol"] for r in store.query(
        "SELECT symbol FROM daily_bar WHERE data_version=? GROUP BY symbol HAVING COUNT(*)>900",
        (dv,))[:800]]
    bars_by_symbol = {}
    for sym in symbols:
        rows = store.load_bars(sym, dv)
        df = pd.DataFrame(rows)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        bars_by_symbol[sym] = df.sort_values("trade_date")
    idx_rows = store.load_bars("000300", dv)
    index_bars = pd.DataFrame(idx_rows) if len(idx_rows) > 100 else None
    if index_bars is not None:
        index_bars["trade_date"] = pd.to_datetime(index_bars["trade_date"])
    features = compute_features_bulk(bars_by_symbol, {}, "tune", index_bars=index_bars)
    labeled = make_labels(features, bars_by_symbol, h, cfg["ml"]["label_threshold"])
    labeled = labeled[labeled["ret_fwd"].notna()].reset_index(drop=True)
    dates = sorted(labeled["date"].unique())
    cut = int(len(dates) * 0.8)
    train_df = labeled[labeled["date"].isin(set(dates[:max(cut - h, 1)]))]
    valid_df = labeled[labeled["date"].isin(set(dates[cut + h:]))]
    cols = lgb_model._dropna_cols(train_df)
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
        model = lgb.LGBMRegressor(n_estimators=args.n_estimators, objective="regression",
                                  verbose=-1, **p)
        model.fit(tx, yt)
        pred = model.predict(vx)
        ic = float(spearmanr(pred, yv).statistic)
        return ic

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)
    print("\n最佳 IC:", round(study.best_value, 4))
    print("最佳参数:", study.best_params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
