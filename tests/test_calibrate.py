"""信号聚合权重校准测试（P1-9）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.ml import registry
from scripts.calibrate_weights import calibrate


def _seed(store, n_days: int = 30, n_stocks: int = 40) -> None:
    """30 日行情 + 信号：ml_score 与收益正相关，news_score 与收益无关。"""
    rng = np.random.default_rng(7)
    dv = "v1"
    # 日期落在 calibrate 的 now()-days 窗口内
    dates = pd.bdate_range(end=pd.Timestamp("today").normalize(),
                           periods=n_days + 6).strftime("%Y-%m-%d").tolist()
    syms = [f"600{i:03d}" for i in range(n_stocks)]
    ret = np.linspace(0.001, 0.01, n_stocks)      # 固定截面排序：高分股收益更高
    bars = []
    for j, d in enumerate(dates):
        for i, s in enumerate(syms):
            close = 10.0 * (1 + ret[i]) ** (j + 1)
            bars.append({"symbol": s, "trade_date": d, "open": close, "high": close,
                         "low": close, "close": close, "volume": 1000, "amount": None,
                         "limit_up": close * 1.1, "limit_down": close * 0.9,
                         "suspended": 0})
    store.upsert_bars(bars, dv)
    sigs = []
    verdicts = []
    for j in range(n_days):
        d = dates[j]
        for i, s in enumerate(syms):
            sigs.append({"cycle_id": f"c{j}", "ts": f"{d} 10:00", "symbol": s,
                         "ml_score": float(ret[i] + rng.normal(0, 0.001)),
                         "news_score": float(rng.normal(0, 0.5))})
        # 每日前 5 只给 agent 裁定 buy
        for i, s in enumerate(syms[:5]):
            verdicts.append({"cycle_id": f"c{j}", "symbol": s,
                             "action": "buy", "conviction": 0.8})
    store.executemany(
        "INSERT INTO signal(cycle_id, ts, symbol, ml_score, news_score, final_score, action) "
        "VALUES(?,?,?,?,?,?,?)",
        [(s["cycle_id"], s["ts"], s["symbol"], s["ml_score"], s["news_score"],
          0.5, "hold") for s in sigs])
    store.executemany(
        "INSERT INTO agent_verdict(cycle_id, ts, symbol, action, conviction) "
        "VALUES(?,?,?,?,?)",
        [(v["cycle_id"], "2024-01-01 10:00", v["symbol"], v["action"], v["conviction"])
         for v in verdicts])


def test_calibrate_ic_and_weights(store):
    _seed(store)
    cfg = {"ml": {"label_h": 5}, "paths": {"data_dir": ""}}
    res = calibrate(store, cfg, days=60, label_h=5)
    assert res is not None
    assert res["n_signals"] > 0
    # ml 分量与收益正相关 → IC 显著为正；news 随机 → IC≈0
    assert res["ic"]["ml_score"] > 0.3
    assert abs(res["ic"]["news_score"]) < 0.15
    # 建议权重：ml 占比最高（C8：IC≤0 分量从权重表剔除，不会保底复活）
    assert res["weights"].get("ml_score", 0.0) > 0.5
    assert res["weights"].get("ml_score", 0.0) > res["weights"].get("news_score", 0.0)
