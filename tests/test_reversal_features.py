"""2026-10-29 F 阶段新增特征回归：5 日日内收益 / 行业相对反转 / 非对称负冲击。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _bars(n=90):
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    rng = np.random.default_rng(7)
    close = 10.0 + np.cumsum(rng.normal(0, 0.05, n))
    open_ = close * (1 + rng.normal(0, 0.01, n))
    return pd.DataFrame({
        "trade_date": dates, "open": open_, "high": np.maximum(open_, close) * 1.01,
        "low": np.minimum(open_, close) * 0.99, "close": close,
        "volume": 1e6, "amount": 1e7, "limit_up": 0.0, "limit_down": 0.0, "suspended": 0,
    })


def test_intraday_5_matches_manual():
    from aiq.features.technical import features_bulk
    bars = _bars(90)
    out = features_bulk(bars)
    assert "f_intraday_5" in out.columns
    manual = np.log(bars['close'] / bars['open']).rolling(5, min_periods=3).sum()
    got = out['f_intraday_5'].values[-1]
    expect = manual.values[-1]
    assert np.isfinite(got) and np.isclose(got, expect, rtol=1e-9)


def test_industry_momentum_includes_5d():
    from aiq.features.pipeline import build_industry_momentum
    n = 80
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    bars = {}
    for sym, drift in (("600001", 0.001), ("000001", 0.002)):
        close = 10.0 * np.cumprod(1 + np.full(n, drift))
        bars[sym] = pd.DataFrame({"trade_date": dates, "close": close})
    ind_map = {"600001": "A", "000001": "B"}
    mom = build_industry_momentum(bars, ind_map)
    last = sorted(mom.keys())[-1]
    vals = mom[last]["A"]
    assert "f_ind_mom_5" in vals and "f_ind_mom_20" in vals
    assert np.isclose(vals["f_ind_mom_5"], (1 + 0.001) ** 5 - 1, rtol=1e-6)


def test_add_reversal_cs_formula():
    from aiq.features.pipeline import _add_reversal_cs
    df = pd.DataFrame({
        "f_ret_5": [0.10, -0.05],
        "f_ind_mom_5": [0.02, 0.01],
        "f_volatility_20": [0.02, 0.01],
    })
    out = _add_reversal_cs(df.copy())
    rel = np.array([0.08, -0.06])
    assert np.allclose(out['f_rev5_indrel'].values, -rel)
    den = np.array([0.02, 0.01]) * np.sqrt(5.0)
    assert np.allclose(out['f_rev5_indrel_z'].values, -rel / den)
    assert np.allclose(out['f_revneg5_indrel'].values, np.maximum(-rel, 0) / den)


def test_add_reversal_cs_missing_cols_is_nan():
    from aiq.features.pipeline import _add_reversal_cs
    out = _add_reversal_cs(pd.DataFrame({"a": [1.0]}))
    for c in ("f_rev5_indrel", "f_rev5_indrel_z", "f_revneg5_indrel"):
        assert c in out.columns and out[c].isna().all()
