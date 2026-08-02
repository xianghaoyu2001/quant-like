"""IC 评估超额收益 + ICIR 测试（P0-7）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.pipeline.auto import compute_ic, should_retrain


def _seed_ic_data(store, n_days: int = 30, n_stocks: int = 40,
                  flip_half: bool = False) -> None:
    """构造预测分与截面收益排序相关的数据。

    flip_half=True 时后 15 天预测方向反转（IC 均值小、波动大，测 ICIR 触发）。
    """
    rng = np.random.default_rng(42)
    dv = "v1"
    dates = pd.bdate_range("2024-01-02", periods=n_days + 6).strftime("%Y-%m-%d").tolist()
    syms = [f"600{100 + i}" for i in range(n_stocks)]
    ret = np.linspace(0.001, 0.01, n_stocks)     # 高分股收益更高
    bars = []
    preds = []
    for j, d in enumerate(dates):
        for i, s in enumerate(syms):
            close = 10.0 * (1 + ret[i]) ** (j + 1)
            bars.append({"symbol": s, "trade_date": d, "open": close, "high": close,
                         "low": close, "close": close, "volume": 1000, "amount": None,
                         "limit_up": close * 1.1, "limit_down": close * 0.9,
                         "suspended": 0})
        if j < n_days:
            sign = -1.0 if (flip_half and j >= n_days // 2) else 1.0
            for i, s in enumerate(syms):
                preds.append({"symbol": s, "date": d, "model_version": "m1",
                              "score": float(ret[i] * sign + rng.normal(0, 0.001)),
                              "rank": 0})
    store.upsert_bars(bars, dv)
    store.executemany(
        "INSERT INTO prediction(symbol, date, model_version, score, rank) "
        "VALUES(?,?,?,?,?)",
        [(p["symbol"], p["date"], p["model_version"], p["score"], 0) for p in preds])


def _register(store, model_version: str = "m1") -> None:
    from aiq.common.timezone import now
    store.register_model({
        "model_version": model_version, "kind": "lgb", "path": "models/lgb_m1.joblib",
        "trained_at": now().isoformat(), "params_json": "{}", "metrics_json": "{}",
        "train_end_date": "2024-03-01",
    })


def test_ic_structure(store):
    _seed_ic_data(store)
    ic = compute_ic(store, "m1")
    assert ic is not None
    assert set(ic) == {"ic_mean", "ic_std", "icir", "n_days"}
    assert ic["ic_mean"] > 0.5                  # 预测与收益排序正相关
    assert ic["icir"] > 0.5
    assert ic["n_days"] >= 20


def test_icir_low_triggers_retrain(store, tmp_path):
    """IC 均值尚可但 ICIR 低（方向不稳）时触发自训练。"""
    _seed_ic_data(store, flip_half=True)
    _register(store)
    cfg = {"ml": {"label_h": 5, "ic_retrain_threshold": 0.02,
                  "icir_retrain_threshold": 0.15}}
    need, reason = should_retrain(store, cfg)
    assert need is True
    assert "ICIR" in reason


def test_ic_good_no_retrain(store, tmp_path):
    _seed_ic_data(store)
    _register(store)
    cfg = {"ml": {"label_h": 5, "ic_retrain_threshold": 0.02,
                  "icir_retrain_threshold": 0.15}}
    need, reason = should_retrain(store, cfg)
    assert need is False
    assert "正常" in reason
