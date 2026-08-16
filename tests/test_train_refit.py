"""M1 回归（2026-08-16）：训练管线全量回灌重训（refit_full）。

旧行为缺陷：最终注册模型 = 80% 窗口的选择模型（train_end 落后部署日一整年，
最近 20% 数据只用于早停选树数、从未参与训练）。修复后：选择模型确定
best_iteration → 固定树数在 train+valid 全窗口重训 → 注册回灌模型；
metrics 沿用选择模型的验证集口径（诚实 OOS）并标记 refit=true。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aiq.data.sqlite_store import SqliteStore

DATA_VERSION = "v1"

_DATES = pd.bdate_range("2025-01-02", periods=260).strftime("%Y-%m-%d").tolist()


def _sine_bars() -> dict[str, pd.DataFrame]:
    """16 只 × 260 日：正弦收益路径（相位分散）——近期收益特征可预测前向收益。"""
    out: dict[str, pd.DataFrame] = {}
    rng = np.random.default_rng(11)
    for i in range(16):
        sym = f"6001{i:02d}"
        period = 8 + i
        rets = 0.03 * np.sin(2 * np.pi * np.arange(len(_DATES)) / period + i) \
            + rng.normal(0, 0.002, len(_DATES))
        price = 20 * np.cumprod(1 + rets)
        out[sym] = pd.DataFrame({
            "symbol": sym, "trade_date": _DATES,
            "open": price * 0.999, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": rng.uniform(1e6, 5e6, len(_DATES)),
            "amount": None,
            "limit_up": price * 1.1, "limit_down": price * 0.9, "suspended": 0,
        })
    # 指数（市场状态特征输入）
    idx_ret = 0.004 * np.sin(2 * np.pi * np.arange(len(_DATES)) / 30)
    idx = 4000 * np.cumprod(1 + idx_ret)
    out["000300"] = pd.DataFrame({
        "symbol": "000300", "trade_date": _DATES,
        "open": idx * 0.999, "high": idx * 1.005, "low": idx * 0.995,
        "close": idx, "volume": 1e9, "amount": None,
        "limit_up": None, "limit_down": None, "suspended": 0,
    })
    return out


@pytest.fixture
def train_store(tmp_path) -> SqliteStore:
    store = SqliteStore(tmp_path / "test.db")
    bars = _sine_bars()
    for df in bars.values():
        store.upsert_bars(df.to_dict("records"), DATA_VERSION)
    for sym in [s for s in bars if s != "000300"]:
        store.execute(
            "INSERT INTO instrument(symbol, name, board, is_st, status) "
            "VALUES(?,?,?,?,?)", (sym, f"股{sym}", sym[:3], 0, "active"))
    return store


def _cfg(tmp_path) -> dict:
    return {
        "paths": {"data_dir": str(tmp_path), "db_file": "test.db"},
        "ml": {
            "label_h": 5, "label_threshold": 0.03,
            "train_years": 5, "train_min_bars": 100, "min_bars": 50,
            "history_min_bars": 50, "n_seeds": 1,
            "sample_decay_halflife_days": 0,
            "calibrate_prob": False, "monotone_caps": False,
            "engine": "lightgbm", "use_ranker": False, "cv_folds": 2,
            "ensemble": [], "auto_ensemble_k": 1,
            "refit_full": True,
            "tune": {"enabled": False},
            "lgb_params": {
                "n_estimators": 200, "learning_rate": 0.1, "num_leaves": 15,
                "min_child_samples": 10, "feature_fraction": 0.9,
                "bagging_fraction": 0.9, "bagging_freq": 1,
                "lambda_l1": 0.1, "lambda_l2": 0.1,
                "early_stopping_rounds": 50, "seed": 42,
            },
        },
        "backtest": {
            "commission_rate": 0.00025, "stamp_tax_rate": 0.0005,
            "slippage": 0.001,
        },
    }


def test_run_training_refits_on_full_window(train_store, tmp_path):
    from aiq.pipeline.train import run_training
    ver = run_training(_cfg(tmp_path))
    assert ver not in ("skipped_degenerate", None)
    assert not ver.startswith("skipped")

    row = train_store.query_one(
        "SELECT * FROM model_registry WHERE model_version=?", (ver,))
    assert row is not None and row["regime"] is None
    m = json.loads(row["metrics_json"])
    assert m.get("refit") is True
    assert int(m.get("refit_n_estimators") or 0) >= 1

    # 回灌模型 train_end 落在验证段（80% 边界之后），不再是滞后一年的选择模型
    dates = _DATES
    cut = int(len(dates) * 0.8)
    assert row["train_end_date"] >= dates[cut]

    # 回灌模型文件与选择模型文件都存在
    models_dir = tmp_path / "models"
    assert (models_dir / f"lgb_{ver}.joblib").exists()
    assert (models_dir / f"lgb_{ver}_sel.joblib").exists()

    # 回灌模型可用（predict 不炸）
    from aiq.ml.lgb_model import predict
    feats = pd.DataFrame([{"symbol": "600100", "f_ret_1": 0.01, "f_ret_5": 0.02,
                           "f_volatility_20": 0.01}])
    scores = predict(str(models_dir / f"lgb_{ver}.joblib"), feats)
    assert len(scores) == 1


def test_train_fixed_trees_without_early_stop(tmp_path):
    """回灌调用的训练形态：固定 n_estimators、无早停——不炸且树数生效。"""
    from aiq.ml.lgb_model import train
    rng = np.random.default_rng(5)
    rows = []
    for d in pd.bdate_range("2024-01-02", periods=30).strftime("%Y-%m-%d"):
        for i in range(30):
            x = rng.normal(0, 1)
            rows.append({"date": d, "symbol": f"S{i}", "f_ret_1": x,
                         "ret_fwd_excess": x + rng.normal(0, 0.1), "y_buy": 0.0})
    df = pd.DataFrame(rows)
    params = {"n_estimators": 7, "learning_rate": 0.1, "num_leaves": 4,
              "min_child_samples": 5, "seed": 42, "early_stopping_rounds": None}
    art = train(df, df, params, "refit_probe", tmp_path, use_ranker=False)
    import joblib
    payload = joblib.load(tmp_path / "lgb_refit_probe.joblib")
    assert payload["model"].n_estimators == 7
    # 无早停时 best_iteration_ 为 0/None（非正数）——不影响回灌逻辑
    assert not art.metrics.get("best_iteration")
