"""标签：前向收益窗口正确，且标签列绝不进入特征。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aiq.ml.labels import make_labels


def _fixture():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2024-01-02", periods=120)
    price = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(dates)))
    bars = pd.DataFrame({"trade_date": [d.strftime("%Y-%m-%d") for d in dates],
                         "close": price, "open": price * 0.999})
    feats = pd.DataFrame({
        "symbol": ["X"] * 80,
        "date": [d.strftime("%Y-%m-%d") for d in dates[20:100]],
        "f_momentum": rng.normal(0, 1, 80),
    })
    return feats, {"X": bars}


def test_labels_use_forward_window():
    feats, bars = _fixture()
    labeled = make_labels(feats, bars, h=5, threshold=0.03)
    # 手动核对一条：ret = close[t+1+5]/open[t+1] - 1（T+1 开盘入场，Codex P1 修复）
    i = 10
    row = labeled.iloc[i]
    t = pd.Timestamp(row["date"])
    b = bars["X"].set_index("trade_date")
    open_t1 = float(b["open"].shift(-1).loc[t.strftime("%Y-%m-%d")])
    close_exit = float(b["close"].shift(-6).loc[t.strftime("%Y-%m-%d")])
    expected = close_exit / open_t1 - 1
    assert np.isclose(row["ret_fwd"], expected)


def test_label_columns_not_in_features():
    feats, bars = _fixture()
    labeled = make_labels(feats, bars, h=5, threshold=0.03)
    feature_cols = [c for c in labeled.columns if c.startswith("f_")]
    assert "ret_fwd" not in feature_cols
    assert "y_buy" not in feature_cols


def test_label_threshold():
    feats, bars = _fixture()
    labeled = make_labels(feats, bars, h=5, threshold=0.03)
    valid = labeled[labeled["ret_fwd"].notna()]
    assert ((valid["y_buy"] == 1) == (valid["ret_fwd"] > 0.03)).all()
