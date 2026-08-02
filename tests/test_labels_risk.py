"""标签波动率调整测试（P1-8）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.ml.labels import make_labels


def _input(n_stocks: int = 10):
    """50 日 × n_stocks 股：价格递增 1%/日 + 个股异质波动。"""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-02", periods=50).strftime("%Y-%m-%d").tolist()
    bars = {}
    for i in range(n_stocks):
        sym = f"600{i:03d}"
        price = 10 * np.cumprod(1 + rng.normal(0.001, 0.015, len(dates)))
        bars[sym] = pd.DataFrame({
            "trade_date": dates, "close": price,
            "symbol": sym, "open": price, "high": price, "low": price,
        })
    feats = pd.DataFrame([
        {"symbol": sym, "date": d} for d in dates[10:] for sym in bars
    ])
    return feats, bars


def test_labels_add_risk_adjusted_columns():
    feats, bars = _input()
    out = make_labels(feats, bars, 5, 0.03)
    assert "ret_vol20" in out.columns
    assert "ret_fwd_risk_adj" in out.columns
    assert "y_buy_q" in out.columns
    # 前 20 日波动率为 NaN（窗口不足）
    early = out[out["date"] == "2024-01-16"]   # bars 第 10 个交易日，vol 窗口不足
    assert early["ret_vol20"].isna().all()
    # 后续波动率有值且为正
    late = out[out["date"] == "2024-03-01"]
    assert late["ret_vol20"].notna().all()
    assert (late["ret_vol20"] > 0).all()
    # risk_adj = ret / vol（近似，波动率小时收益被放大）
    m = out["ret_vol20"].notna() & out["ret_fwd"].notna()
    assert np.allclose(out.loc[m, "ret_fwd_risk_adj"],
                       out.loc[m, "ret_fwd"] / out.loc[m, "ret_vol20"], atol=1e-10)


def test_y_buy_q_is_cross_sectional_top20():
    feats, bars = _input()
    out = make_labels(feats, bars, 5, 0.03)
    pos = out[out["y_buy_q"] == 1.0]
    valid = out[out["y_buy_q"].notna()]
    assert 0.15 < len(pos) / len(valid) < 0.25   # 有效行中 ≈20% 正类
