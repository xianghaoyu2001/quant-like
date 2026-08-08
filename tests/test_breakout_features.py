"""突破/量价特征测试（扩展版 technical.py）：f_breakout_20 等真实生成。"""

from __future__ import annotations

import pandas as pd

from aiq.features.technical import features_bulk


def _bars(closes: list[float], volumes: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame({
        "trade_date": pd.bdate_range("2024-01-02", periods=n),
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": volumes if volumes is not None else [1e6] * n,
    })


def test_breakout_columns_exist():
    """扩展特征列真实存在于输出。"""
    out = features_bulk(_bars([100.0 + i for i in range(80)]))
    for c in ("f_breakout_20", "f_high_20d_dist", "f_low_20d_dist", "f_vol_ratio_5"):
        assert c in out.columns, f"缺少特征列 {c}"


def test_breakout_signal_on_new_high_with_volume():
    """创 20 日新高（不含当日）且 5 日量比 > 1 → 突破信号 1.0。"""
    closes = [100.0 + i for i in range(80)]          # 持续上行
    vols = [1e6] * 79 + [5e6]                        # 末日放量
    out = features_bulk(_bars(closes, vols))
    last = out.iloc[-1]
    assert last["f_breakout_20"] == 1.0
    assert last["f_vol_ratio_5"] > 1.0
    assert last["f_high_20d_dist"] <= 0.0            # 距 20 日高 ≤ 0（新高附近）


def test_no_breakout_in_downtrend():
    """持续下跌：收盘 < 前 20 日高 → 全程无突破信号。"""
    closes = [200.0 - i for i in range(80)]
    vols = [5e6] + [1e6] * 79                        # 放量也只可能是下跌放量
    out = features_bulk(_bars(closes, vols))
    assert (out["f_breakout_20"] == 0.0).all()


def test_no_breakout_new_high_without_volume():
    """新高但量比不足（≤1）→ 无突破信号（量价共振才计突破）。"""
    closes = [100.0 + i for i in range(80)]
    vols = [1e6] * 80                                # 缩量新高
    out = features_bulk(_bars(closes, vols))
    last = out.iloc[-1]
    assert last["f_vol_ratio_5"] <= 1.0
    assert last["f_breakout_20"] == 0.0
